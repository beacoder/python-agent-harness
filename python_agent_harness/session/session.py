"""Session: the runtime hub wiring tools, plan mode.

The session implements the ToolContext-facing API (sub-agents,
questions) and the agent-loop-facing API (client, calibrator, plan
mode, auto-save, notifications).  The TUI layer subclasses it to
provide interactive confirmations.
"""

from __future__ import annotations

import contextlib
import os
import threading
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from ..core.models import AgentMode
from ..core.planmode import PlanMode
from ..core.subagent import run_subagent
from ..core.token_estimator import TokenCalibrator
from ..core.tool_runner import is_injected_media_message
from ..io.diffrender import sanitize_for_display
from ..io.persistence import SessionPersistence, escape_role_headers
from ..llm.client import Client, LLMClient, model_family
from ..mcp.config import MCPConfig
from ..mcp.manager import MCPManager
from ..prompts import RESERVED_AGENT_NAME, _tool_excluded, discover_agents, index_skills
from ..session import config
from ..tools import Registry, ToolContext
from ..tools.base import PendingToolResult, resolve_path
from ..tools.filesystem import cleanup_spooled_files, sweep_stale_spooled_files
from ..tools.mcp import mcp_tools_from_manager
from .eventsink import EventSink
from .hooks import HookRunner

if TYPE_CHECKING:
    from ..tools.base import ToolRuntime


def find_skill_dirs(project_dir: str, configured: config.PathsArg = None) -> list[str]:
    """Locate the skill directories, in search order.

    Every existing directory in *configured* (``paths.skill_paths`` in the
    config file) is used, in the order given; when none exists, fall back
    to the project's own ``skills/`` directory.  No path outside the
    project is discovered implicitly, and configured entries are
    ``~``-expanded and made absolute.
    """
    dirs = [d for d in config.resolve_dirs(configured) if os.path.isdir(d)]
    if dirs:
        return dirs
    cand = os.path.join(project_dir, "skills")
    return [cand] if os.path.isdir(cand) else []


def find_context_dirs(project_dir: str, configured: config.PathsArg = None) -> list[str]:
    """Locate the context directories, in search order.

    Every existing directory in *configured* (``paths.context_paths`` in
    the config file) is used, in the order given; when none exists, fall
    back to the project's own ``contexts/`` directory.  No path outside
    the project is discovered implicitly, and configured entries are
    ``~``-expanded and made absolute.
    """
    dirs = [d for d in config.resolve_dirs(configured) if os.path.isdir(d)]
    if dirs:
        return dirs
    cand = os.path.join(project_dir, "contexts")
    return [cand] if os.path.isdir(cand) else []


class Session:
    """One interactive agent session (a "buffer" in elisp terms)."""

    def __init__(
        self,
        project_dir: str,
        client: LLMClient,
        model: str,
        system_prompt: str | None = None,
        subagent_system_prompt: str | None = None,
        temperature: float = config.TEMPERATURE,
        max_tokens: int | None = config.MAX_TOKENS,
        reasoning_effort: str | None = None,
        stream: bool = True,
        supports_image_input: bool = False,
        reasoning_replay: bool = False,
        subagent_client: LLMClient | None = None,
        subagent_temperature: float | None = None,
        subagent_max_tokens: int | None = None,
        subagent_reasoning_effort: str | None = None,
        subagent_stream: bool | None = None,
        subagent_supports_image_input: bool | None = None,
        subagent_reasoning_replay: bool | None = None,
        tool_names: list[str] | None = None,
        registry: Registry | None = None,
        context_paths: config.PathsArg = None,
        skill_paths: config.PathsArg = None,
        agent_paths: config.PathsArg = None,
        command_paths: config.PathsArg = None,
        mcp: MCPConfig | None = None,
        mcp_manager: MCPManager | None = None,
        model_profiles: dict[str, dict] | None = None,
        default_agent: str | None = None,
        llm_settings: dict | None = None,
        config_path: str | None = None,
    ) -> None:
        self.project_dir = project_dir
        self.client = client
        self.model = model
        self.system_prompt = system_prompt
        self.subagent_system_prompt = subagent_system_prompt
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort
        self.stream = stream
        self.supports_image_input = supports_image_input
        self.reasoning_replay = reasoning_replay
        self.tools_enabled = True
        self.alive = True
        # Materialized once: these are re-read on every /agent, /help and
        # completion, so a one-shot iterable must not be stored as given.
        self._configured_context_paths = tuple(config.as_dirs(context_paths))
        self._configured_skill_paths = tuple(config.as_dirs(skill_paths))
        self._configured_agent_paths = tuple(config.as_dirs(agent_paths))
        self._configured_command_paths = tuple(config.as_dirs(command_paths))
        # Config file path (None = default resolution) — /model re-reads
        # the ``models`` section from it on every invocation
        self.config_path = config_path
        # Compaction's user-prompt replay cap, loaded once here so a
        # malformed ``compaction`` section surfaces at session start,
        # not mid-run when the auto-compaction fires (like max_nudges).
        self.compaction_keep_prompts = config.load_compaction_keep_prompts(config_path)
        # Sub-agent LLM: a dedicated client (base_url/api_key/model/
        # timeout) and per-request options when a different LLM is
        # configured for sub-agents (mirrors gptel-agent-harness-
        # subagent-model); every unset option inherits the
        # main agent's value.  The sub-agent loop never uses this
        # client directly — each Agent tool invocation clones it
        # (see run_subagent) so concurrent sub-agents never share a
        # Client's pool/abort state.
        self.subagent_client = subagent_client or client
        # Explicit subagent_llm overrides (None = inherit the main
        # value).  Kept so switch_model can re-derive the inherited
        # ones: a profile switch changes the main model, and a stale
        # inherited value (e.g. reasoning_effort="medium" left over
        # from the previous model) would be sent to the new backend.
        self._subagent_overrides = {
            "temperature": subagent_temperature,
            "max_tokens": subagent_max_tokens,
            "reasoning_effort": subagent_reasoning_effort,
            "stream": subagent_stream,
            "supports_image_input": subagent_supports_image_input,
            "reasoning_replay": subagent_reasoning_replay,
        }
        self._apply_subagent_inheritance()

        self.registry = registry or Registry()
        # MCP (Model Context Protocol) integration: an optional adapter
        # around the official SDK (requires the `mcp` extra).  The MCP
        # manager owns the server connections and one-time tool
        # discovery; its tools are registered into the SAME registry as
        # built-ins, so the agent loop never knows MCP exists.
        self.mcp_manager = mcp_manager if mcp_manager is not None else MCPManager(mcp)
        self.mcp_errors: list[tuple[str, str]] = []
        self.calibrator = TokenCalibrator()
        self.plan_mode = PlanMode(project_dir)
        self.tool_ctx = ToolContext(self)
        # Collect spool files stranded by a run that died without unwinding.
        sweep_stale_spooled_files()
        self._tool_diffs: dict[str, str] = {}
        self._tool_diffs_lock = threading.Lock()
        # thread-local: sub-agents each execute tools in their own
        # background thread; the "currently executing call" that
        # Edit/Write attach their diff to must be per-thread, or
        # concurrent sub-agents would clobber each other's diff slot
        self._active_call = threading.local()
        # serializes interactive prompts (Question tool, PlanExit
        # confirmation): the TUI can only ask one question at a time
        self._interactive_lock = threading.Lock()
        # dedicated per-invocation sub-agent clients (see run_subagent):
        # concurrent sub-agents each run on their own Client clone, so
        # one sub-agent's connection failure / abort can never tear
        # down a sibling's in-flight request on a shared client.  The
        # active clones are tracked so cancel()/close() can reach them.
        self._subagent_clients_lock = threading.Lock()
        self._active_subagent_clients: list[LLMClient] = []
        # guards _skill_index_cache: parallel readonly tool threads
        # (e.g. multiple Skill calls in one round) can hit the lazy
        # cache build simultaneously — double-checked locking prevents
        # redundant filesystem scans and the data race on the cache tuple
        self._skill_index_lock = threading.Lock()
        # NOTE: the store does NOT record ``default_agent`` here: the
        # store's agent must reflect the agent actually applied, and
        # only a successful switch_agent() can guarantee that (a typo'd
        # default_agent is reported as a startup warning and the session
        # keeps the built-in prompt).  cli.make_session applies the
        # default_agent right after construction, which sets it.
        self.store = SessionPersistence(
            project_dir=project_dir,
            model=model,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            tool_names=tool_names or config.DEFAULT_TOOLS,
        )

        self.context_ratio: float | None = None
        self.compacting = False
        self.todos: list[dict] = []
        self.pending_user_prompts: list[str] = []
        self._save_error: str | None = None
        # auto_save debounce state (see config.AUTO_SAVE_*): the last
        # successful save's wall time and conversation length
        self._last_save_at: float | None = None
        self._last_save_len: int = 0
        self.last_messages: list = []
        self.cancel_event = threading.Event()
        self.model_profiles: dict[str, dict] = model_profiles or {}
        # Resolved main llm settings (base for /model switching): a
        # model profile's unset keys inherit these values, so switching
        # between profiles never drifts settings from earlier switches.
        self.llm_settings: dict = dict(llm_settings) if llm_settings else {}
        # Default agent name: when set, the session starts with this
        # agent's prompt instead of the built-in default (agent.md).
        # ``/agent default`` restores the built-in, not this setting.
        self.default_agent = default_agent
        # Non-fatal startup warnings (e.g. a default_agent that could not
        # be applied); the TUI renders these in its banner so they are
        # visible inside the interface rather than on stderr.
        self.startup_warnings: list[str] = []
        # Original system prompt assembled at session start — used by
        # /agent default to restore the original agent.md prompt.
        self._default_system_prompt = system_prompt
        # Tool exclusions from the active agent profile's
        # ``exclude_tools`` frontmatter (substrings or glob patterns).
        # The built-in default agent excludes nothing; switch_agent
        # replaces this tuple when a custom agent is activated.
        self._agent_excluded_tools: tuple[str, ...] = ()
        # Monotonic cancel identity: cancel() bumps this counter, so a
        # worker from a cancelled run can tell it was cancelled even
        # after the next run clears the shared event.
        self.cancel_generation = 0
        # Monotonic run identity: bumped when a new top-level run starts
        # (tui._start_agent).  A worker whose captured value no longer
        # matches is stale — superseded by a newer run — and must never
        # touch shared state.  Unlike cancel_generation this is NOT
        # bumped by cancel(): a cancelled run with no successor still
        # owns the session and may salvage its partial history.
        self.run_generation = 0
        # Cumulative token usage of the current run (main + sub-agents;
        # sub-agent tokens spend the same API key).  Reset by
        # Controller.submit at the start of each run; the JSONL driver
        # reads it for the result line.  ``_lock`` serializes updates
        # from concurrent sub-agent loops.
        self.usage_totals: dict = {
            "input": 0,
            "output": 0,
            "cached": 0,
            "rounds": 0,
            "_lock": threading.Lock(),
        }
        self._skill_dirs: list[str] = self._find_skill_dirs()
        self._skill_index_cache: tuple[tuple[str, ...], dict[str, tuple[str, str]]] | None = None

        # Per-run event channel to the view (see eventsink.py); the
        # controller swaps in a fresh sink per run.
        self._event_sink = EventSink()
        # shell-command hooks (see session/hooks.py); none until the entry point
        # installs the configured ones (cli.make_session)
        self.install_hooks([])
        # Per-thread run identity for event emission, tagged by
        # ``AgentLoop`` (see ``mark_emit_generation``).  Lets the
        # dispatch below drop events from a superseded run instead of
        # misattributing them to the current one.
        self._emit_local = threading.local()

    # ------------------------------------------------------------------
    # shell-command hooks (see session/hooks.py)
    # ------------------------------------------------------------------
    def install_hooks(self, hooks: list) -> None:
        """Replace the session's hooks with HOOKS (a list of ``hooks.Hook``).

        Failures go to ``log``; Ctrl-C (the cancel flag) stops running
        hooks; a running hook is announced as ``hook_running`` (label,
        then None) for the status bar.
        """
        self.hooks = HookRunner(
            hooks,
            lambda: self.project_dir,
            self.log,
            self.cancel_event.is_set,
            lambda label: self.notify("hook_running", label),
        )

    # ------------------------------------------------------------------
    # emission fencing
    # ------------------------------------------------------------------
    def mark_emit_generation(self, generation: int) -> None:
        """Tag the CALLING thread as emitting for run *generation*.

        Called by ``AgentLoop`` as it is constructed — on the thread
        that will run it, so the main worker and each sub-agent thread
        each record the generation of the run they belong to.
        """
        self._emit_local.run_gen = generation

    def _emit_superseded(self) -> bool:
        """Whether the calling thread's run has been superseded.

        A thread tagged by ``mark_emit_generation`` belongs to exactly
        one top-level run; once a newer run bumps ``run_generation``
        that thread is stale.  This is the same condition
        ``AgentLoop._is_stale`` uses to stop a superseded worker from
        touching shared state — and the live view IS shared state: a
        detached sub-agent thread that outlives its run would
        otherwise have its events attributed to the NEXT run (stamped
        with that run's correlation id).

        Untagged threads (the TUI, slash commands, tests calling the
        session directly) are never fenced.
        """
        local = getattr(self, "_emit_local", None)
        generation = getattr(local, "run_gen", None)
        return generation is not None and generation != self.run_generation

    # ------------------------------------------------------------------
    # notifications
    # ------------------------------------------------------------------
    # Dispatchers delegate to the per-run EventSink; the generation
    # gate still fences stragglers from superseded runs.

    def notify(self, kind: str, data: Any = None) -> None:
        if self._emit_superseded():
            return
        self._event_sink.notify(kind, data)

    def log(self, msg: str) -> None:
        if self._emit_superseded():
            return
        self._event_sink.log(msg)

    def confirm(self, prompt: str) -> bool:
        if self._emit_superseded():
            # A superseded run must not block on a human: it is
            # unwinding, and its prompt would surface inside the NEXT
            # run's stream.  Answer "no" — a dead run must never act
            # as if the user consented.
            return False
        with self._interactive_lock:
            return self._event_sink.confirm(prompt)

    def ask_questions(self, questions: list[dict]) -> str:
        if self._emit_superseded():
            # See confirm(): never block a superseded run on an answer
            # the host would be delivering for a different run.
            return "Unanswered"
        with self._interactive_lock:
            return self._event_sink.ask(questions)

    def delta(self, text: str) -> None:
        """Stream an answer chunk to the view (fenced like notify)."""
        if self._emit_superseded():
            return
        self._event_sink.delta(text)

    def reasoning_delta(self, text: str) -> None:
        """Stream a reasoning chunk to the view (fenced like notify)."""
        if self._emit_superseded():
            return
        self._event_sink.reasoning_delta(text)

    # ------------------------------------------------------------------
    # callback-slot shims
    # ------------------------------------------------------------------
    # The six slots now live on the EventSink; these properties keep
    # the old access pattern working by routing through the sink.

    @property
    def on_delta(self) -> Callable[[str], None] | None:
        return self._event_sink.on_delta

    @on_delta.setter
    def on_delta(self, value: Callable[[str], None] | None) -> None:
        self._event_sink.on_delta = value

    @property
    def on_reasoning_delta(self) -> Callable[[str], None] | None:
        return self._event_sink.on_reasoning_delta

    @on_reasoning_delta.setter
    def on_reasoning_delta(self, value: Callable[[str], None] | None) -> None:
        self._event_sink.on_reasoning_delta = value

    @property
    def log_fn(self) -> Callable[[str], None] | None:
        return self._event_sink.log_fn

    @log_fn.setter
    def log_fn(self, value: Callable[[str], None] | None) -> None:
        self._event_sink.log_fn = value

    @property
    def notify_fn(self) -> Callable[[str, Any], None] | None:
        return self._event_sink.notify_fn

    @notify_fn.setter
    def notify_fn(self, value: Callable[[str, Any], None] | None) -> None:
        self._event_sink.notify_fn = value

    @property
    def confirm_fn(self) -> Callable[[str], bool] | None:
        return self._event_sink.confirm_fn

    @confirm_fn.setter
    def confirm_fn(self, value: Callable[[str], bool] | None) -> None:
        self._event_sink.confirm_fn = value

    @property
    def ask_fn(self) -> Callable[[list[dict]], str] | None:
        return self._event_sink.ask_fn

    @ask_fn.setter
    def ask_fn(self, value: Callable[[list[dict]], str] | None) -> None:
        self._event_sink.ask_fn = value

    # ------------------------------------------------------------------
    # tools
    # ------------------------------------------------------------------
    def tool_specs(self, exclude: tuple[str, ...] = ()) -> list:
        """Tool specs exposed to the model.

        ``exclude`` drops tools by name (e.g. one-shot/interactive tools
        for sub-agent runs).  The active agent profile's own
        ``exclude_tools`` frontmatter is applied on top: an entry
        matches a tool by exact name, glob pattern (``mcp__git__*``),
        or ``__``-delimited prefix (``mcp__git`` hides
        ``mcp__git__list_repos`` but ``Write`` does NOT hide
        ``TodoWrite``).
        """
        excluded = set(exclude)
        specs = self.registry.specs()
        patterns = self._agent_excluded_tools
        if not patterns:
            return [spec for spec in specs if spec.name not in excluded]
        return [
            spec
            for spec in specs
            if spec.name not in excluded and not any(_tool_excluded(p, spec.name) for p in patterns)
        ]

    def execute_tool(
        self, name: str, args: dict[str, Any], call_id: str | None = None
    ) -> str | PendingToolResult:
        """Execute a tool.

        ``call_id`` (when given) lets Edit/Write attach a unified diff
        for the TUI to render; retrieve it afterwards with
        ``take_diff(call_id)``.
        """
        # plan-mode guard: only the plan file is writable.  MCP tools
        # are blocked too — the harness cannot verify what an external
        # server's tool does (the README example config alone exposes
        # write_file/create_directory), so plan mode stays read-only
        # by refusing every mcp__ tool.
        if self.plan_mode.is_plan and (
            name in ("Write", "Edit", "Bash") or name.startswith("mcp__")
        ):
            blocked = self._plan_blocked(name, args)
            if blocked:
                return blocked

        self._active_call.call_id = call_id
        try:
            result = self.registry.execute(name, args, self.tool_ctx)
        finally:
            self._active_call.call_id = None

        self.notify("tool")
        return result

    def record_diff(self, diff_text: str) -> None:
        """Attach a unified diff to the tool call currently executing.

        Sanitized for display: file content read with
        ``errors="surrogateescape"`` (non-UTF-8 files) carries lone
        surrogates that a terminal cannot encode.
        """
        call_id = getattr(self._active_call, "call_id", None)
        if call_id and diff_text:
            with self._tool_diffs_lock:
                self._tool_diffs[call_id] = sanitize_for_display(diff_text)

    def take_diff(self, call_id: str) -> str | None:
        """Pop and return the diff recorded for CALL_ID, if any."""
        with self._tool_diffs_lock:
            return self._tool_diffs.pop(call_id, None)

    def _plan_blocked(self, name: str, args: dict[str, Any]) -> str | None:
        if name.startswith("mcp__"):
            return (
                "Error: blocked by plan mode (read-only phase); "
                "MCP tools are disabled — they may modify external state — "
                "use Read/Glob/Grep for read-only access"
            )
        if name == "Bash":
            return (
                "Error: blocked by plan mode (read-only phase); "
                "Bash is disabled — use Read/Glob/Grep for read-only access"
            )
        if name == "Edit" and args.get("old_str") is None and args.get("diff") is not False:
            # diff/patch mode: the `path` argument is NOT enough — the
            # patch applies to the paths inside the diff itself, and the
            # Python applier honors absolute `+++` targets.
            content = args.get("new_str")
            if isinstance(content, str) and content.strip():
                return self._plan_diff_verdict(args)
            # contentless diff call: Edit rejects a missing/invalid
            # new_str before any patch engine runs, so the plain path
            # check below is sufficient
        path = self._tool_path(name, args)
        if path and path != self.plan_mode.plan_file:
            return (
                "Error: blocked by plan mode (read-only phase); only the plan file may be modified"
            )
        return None

    def _plan_diff_verdict(self, args: dict[str, Any]) -> str | None:
        """Allow an Edit diff only when every section targets the plan file.

        Resolution mirrors the Edit backends (same cwd/fallback rules,
        same helpers as the built-in Python applier), so the sections
        approved here are exactly the files the backend would write.  A
        diff that cannot be parsed into file sections is refused (fail
        closed): an unverifiable patch must never reach a patch engine.
        """
        from ..tools.diffapply import diff_targets
        from ..tools.edit import _patch_cwd, _strip_diff_fence

        plan_file = self.plan_mode.plan_file
        raw = str(args.get("path", ""))
        path = resolve_path(raw, self.project_dir)
        cwd = _patch_cwd(raw, path)
        text = str(args.get("new_str"))
        text = text if text.endswith("\n") else text + "\n"
        targets = diff_targets(_strip_diff_fence(text), cwd, path if os.path.isfile(path) else None)
        if plan_file and targets is not None and all(target == plan_file for target in targets):
            return None
        return (
            "Error: blocked by plan mode (read-only phase); "
            "diff/patch mode cannot target files other than the plan "
            "file — use string replacement (old_str/new_str) instead"
        )

    def _tool_path(self, name: str, args: dict[str, Any]) -> str | None:
        if name in ("Write", "Edit"):
            return resolve_path(str(args.get("path", "")), self.project_dir)
        return None

    # ------------------------------------------------------------------
    # MCP (optional; requires the `mcp` extra)
    # ------------------------------------------------------------------
    def connect_mcp(self) -> list[tuple[str, str]]:
        """Connect the configured MCP servers and register their tools.

        Call once when the session starts: discovery happens ONCE (not
        per turn) and the resulting tools are ordinary registry tools
        from then on.  Failures are per-server and non-fatal — the
        session keeps working with the servers that did connect.  The
        returned ``[(server, error)]`` list covers BOTH connect and
        tool-discovery failures (so they reach the startup banner); it
        is also stored in ``self.mcp_errors`` and logged.
        """
        if not self.mcp_manager.config.servers:
            return []
        failures = self.mcp_manager.connect_all()
        discovered = self.mcp_manager.discover_tools()
        for tool in mcp_tools_from_manager(self.mcp_manager):
            self.registry.register(tool)
        self.mcp_errors = list(failures) + [e for e in self.mcp_manager.errors if e not in failures]
        for server, err in self.mcp_errors:
            self.log(f"MCP: [{server}] {err}")
        if discovered:
            self.log(
                f"MCP: registered {len(discovered)} tool(s) from "
                f"{len(self.mcp_manager.connected)} server(s)"
            )
        # Rebuild so the servers' instructions (and tools) land where
        # the built-in tool instructions live: the prompt was assembled
        # at construction, before any server connected.
        self._rebuild_system_prompt()
        self.notify("mcp")
        return self.mcp_errors

    def _apply_mcp_instructions(self) -> None:
        """Append the MCP servers' instructions to an already-rendered
        prompt — only for the snapshot path (``switch_agent("default")``),
        whose ``{{TOOL_INSTRUCTIONS}}`` was resolved before any server
        connected.  Rebuild paths get the blocks inline via
        ``load_agent_prompt`` and must not call this (duplicates).
        """
        from ..prompts import assemble_mcp_instructions

        block = assemble_mcp_instructions(self.mcp_manager.server_instructions())
        if block:
            prompt = self.system_prompt
            self.system_prompt = block if not prompt else prompt.rstrip() + "\n\n" + block
        self.store.system_prompt = self.system_prompt

    # ------------------------------------------------------------------
    # ToolContext-facing API
    # ------------------------------------------------------------------
    def update_todos(self, todos: list[dict]) -> None:
        """Store TODOS so the pinned TUI panel shows the current list.

        Normalizes model-supplied items at the boundary: the panel and
        row-cap math on the main render thread do ``todo.get(...)``
        every frame, so anything that is not a {content, status}-like
        dict would crash the TUI there (outside every worker-side tool
        containment).  Non-dict items and missing "content" become a
        deterministic string form instead.
        """
        normalized: list[dict] = []
        if isinstance(todos, (list, tuple)):
            for t in todos:
                if isinstance(t, dict):
                    item = dict(t)
                    # coerce non-str fields: the panel renders them on the
                    # main thread every frame
                    if "content" in item and not isinstance(item["content"], str):
                        item["content"] = str(item["content"])
                    if "status" in item and not isinstance(item["status"], str):
                        item["status"] = str(item["status"])
                    normalized.append(item)
                else:
                    normalized.append({"content": repr(t), "status": ""})
        self.todos = normalized
        self.notify("todos")

    def clear_todos(self) -> None:
        """Drop the todo list (e.g. session cleared or restored)."""
        self.todos = []
        self.notify("todos")

    def find_skill(self, name: str) -> str | None:
        """Resolve a skill by its frontmatter ``name`` (opencode-style).

        The skill index is built from every ``SKILL.md`` under the skill
        directory, keyed by the ``name`` in each file's frontmatter —
        the same names advertised in the system prompt — so directory
        names never matter and path-traversal inputs are inert (lookup
        is a plain dict hit against scanned paths only).
        """
        if not self._skill_dirs:
            return None
        index = self._skill_index()
        hit = index.get(name)
        return hit[0] if hit else None

    def _skill_index(self) -> dict[str, tuple[str, str]]:
        """Return the cached name -> (path, description) skill index.

        Thread-safe via double-checked locking: parallel readonly tool
        threads (e.g. multiple Skill calls in one round) can reach the
        lazy cache build simultaneously — the lock ensures only one
        thread scans the filesystem and writes the cache tuple.
        """
        key = tuple(self._skill_dirs)
        if self._skill_index_cache is None or self._skill_index_cache[0] != key:
            with self._skill_index_lock:
                if self._skill_index_cache is None or self._skill_index_cache[0] != key:
                    self._skill_index_cache = (key, index_skills(key))
        return self._skill_index_cache[1]

    def _find_skill_dirs(self) -> list[str]:
        return find_skill_dirs(self.project_dir, self._configured_skill_paths)

    def run_subagent(self, description: str, prompt: str) -> str:
        """Run a delegated sub-agent task.

        The sub-agent has no TodoWrite (parent-only), so it can never
        touch the parent's todo list.

        Each invocation runs on a DEDICATED client, cloned from the
        configured sub-agent client: concurrent Agent tool calls share
        this session, and a shared Client would race — ``_reset_http``
        / ``abort`` swap and close the underlying httpx pool and
        ``_aborted`` is per-request state, so one sub-agent's
        connection failure (or a Ctrl-C) would tear down a sibling's
        in-flight request.  The clone is tracked for cancel/close and
        released when the sub-agent finishes.
        """
        client, owned = self._new_subagent_client()
        if owned:
            with self._subagent_clients_lock:
                self._active_subagent_clients.append(client)
        try:
            return run_subagent(self, description, prompt, client=client)
        finally:
            if owned:
                with self._subagent_clients_lock:
                    if client in self._active_subagent_clients:
                        self._active_subagent_clients.remove(client)
                client.close()

    def _new_subagent_client(self) -> tuple[Any, bool]:
        """A dedicated Client for one sub-agent invocation.

        Real Clients are cloned (fresh httpx pool, own ``_aborted``
        flag, same endpoint/credentials/log).  A non-Client
        ``subagent_client`` (a test double) is passed through
        untouched — the isolation concern does not apply to it, and
        custom clients keep working as-is.
        """
        base = self.subagent_client
        if isinstance(base, Client):
            return base.clone(), True
        return base, False

    def plan_exit(self) -> str:
        """PlanExit tool implementation.

        Asks the user to approve the plan→build switch through a y/n
        confirmation UI (rendered like the Question tool's choice list,
        but keyed with y/n instead of numbers).  The TUI hook decides
        the exact look; the session only interprets the boolean answer.
        """
        if not self.plan_mode.is_plan:
            return "Not in plan mode; PlanExit has no effect.  Continue as normal."
        approved = self.confirm(
            f"Plan at {self.plan_mode.plan_file} is complete. "
            "Switch to build agent and start implementing?"
        )
        if approved:
            self.switch_to_build()
            msg = config.PLAN_EXIT_APPROVED_MESSAGE.replace("%s", self.plan_mode.plan_file or "")
            self.pending_user_prompts.append(msg)
            return (
                "User approved switching to build agent.  You are now in "
                "build mode; proceed to execute the approved plan."
            )
        return (
            "User rejected switching to build.  Remain in plan mode: keep "
            "planning and refining the plan file, and do NOT edit any other files."
        )

    # ------------------------------------------------------------------
    # mode switching
    # ------------------------------------------------------------------
    def switch_to_build(self) -> None:
        self.plan_mode.set_mode(AgentMode.BUILD, self._mode_prompts())
        self.registry.unregister("PlanExit")
        self._rebuild_system_prompt()

    def switch_to_plan(self) -> None:
        from ..tools import PlanExit

        self.plan_mode.set_mode(AgentMode.PLAN, self._mode_prompts())
        self.registry.register(PlanExit())
        self._rebuild_system_prompt()

    def _rebuild_system_prompt(self) -> None:
        """Re-resolve ``{{TOOL_INSTRUCTIONS}}`` in the active system prompt.

        The prompt is built once at session construction (or agent
        switch) with the registry's tool instructions baked in.  Plan
        mode registers/unregisters PlanExit, which changes the
        instruction set — without a rebuild the model would see
        instructions for tools it cannot call (or miss ones it can).
        """
        from ..prompts import (
            assemble_agent_prompt,
            discover_agents,
            load_agent_prompt,
        )

        name = self.store.agent
        mcp_instructions = self.mcp_manager.server_instructions()
        if name is None:
            agent_prompt = load_agent_prompt(
                config.DEFAULT_AGENT_PROMPT_FILE,
                skill_dirs=self._skill_dirs,
                tool_instructions=self.registry.tool_instructions(),
                mcp_instructions=mcp_instructions,
            )
            if agent_prompt is None:
                self.system_prompt = self._default_system_prompt
            else:
                self.system_prompt = assemble_agent_prompt(
                    self.project_dir,
                    agent_prompt,
                    context_paths=self._configured_context_paths,
                )
        else:
            prompt_file = discover_agents(self._configured_agent_paths).get(name)
            if prompt_file is None:
                return
            agent_prompt = load_agent_prompt(
                prompt_file,
                skill_dirs=self._skill_dirs,
                tool_instructions=self.registry.tool_instructions(),
                excluded_tools=self._agent_excluded_tools,
                mcp_instructions=mcp_instructions,
            )
            if agent_prompt is None:
                return
            self.system_prompt = assemble_agent_prompt(
                self.project_dir,
                agent_prompt,
                context_paths=self._configured_context_paths,
            )
        self.store.system_prompt = self.system_prompt

    def _mode_prompts(self) -> dict[str, str]:
        from ..prompts import read_prompt_file

        return {
            "plan": read_prompt_file("plan.md"),
            "plan-mode": read_prompt_file("plan-mode.md"),
            "build-switch": read_prompt_file("build-switch.md"),
        }

    # ------------------------------------------------------------------
    # session persistence hooks
    # ------------------------------------------------------------------
    def remember_user_text(self, messages: list) -> None:
        """Remember the last real user message for session-title generation.

        Skips harness-injected messages (nudges, the post-compaction
        resume message, plan/build-switch reminders, queued mode prompts
        — flagged ``injected``; the content check also covers restored
        sessions, where the flag is lost) so a title is never generated
        from "Review the original user request and the Task Completion
        Rules…" or a mode-switch reminder.
        """
        injected = {config.NUDGE_MESSAGE, config.RESUME_MESSAGE}
        for m in reversed(messages):
            if (
                m.role == "user"
                and not m.injected
                and m.text() not in injected
                and not m.text().startswith(config.HOOK_CONTEXT_HEADER)
            ):
                self.store.remember_first_user_message(m.text())
                break

    def auto_save(self, messages: list, system: str | None) -> None:
        if not config.AUTO_SAVE_SESSION:
            return
        # Debounce the full-conversation rewrite: auto_save runs after
        # every round, but the file only needs refreshing when enough time
        # has passed AND the conversation grew (counted before the
        # expensive _conversation_text serialization).
        now = time.monotonic()
        # getattr: test doubles built via __new__ skip __init__ and never
        # set the debounce state; treat a missing state as "never saved".
        last = getattr(self, "_last_save_at", None)
        if last is not None:
            elapsed = now - last
            grew = (
                len(messages) - getattr(self, "_last_save_len", 0)
                >= config.AUTO_SAVE_MIN_GROWTH_MSGS
            )
            if elapsed < config.AUTO_SAVE_MIN_INTERVAL and not grew:
                return
        self._do_save(messages)

    def flush_auto_save(self, messages: list) -> None:
        """Save immediately, bypassing the auto_save debounce.

        Called at run end / cancel / compaction, where the conversation
        must reach the session file regardless of the debounce window.
        """
        if not config.AUTO_SAVE_SESSION:
            return
        self._do_save(messages)

    def _do_save(self, messages: list) -> None:
        text = self._conversation_text(messages)
        # retry once: transient failures (NFS hiccup, brief lock) clear
        # on the second attempt; permanent ones (disk full, read-only)
        # fail again and leave a persistent, visible error state instead
        # of silently dropping the session
        for attempt in (1, 2):
            try:
                self.store.save(text)
                self._save_error = None
                self._last_save_at = time.monotonic()
                self._last_save_len = len(messages)
                return
            except (OSError, UnicodeError) as e:
                # UnicodeError too: a save failure must never escape into
                # the agent loop (it unwound the run and lost the turn).
                # The writer uses surrogateescape now, so this is a
                # defensive net rather than the primary fix.
                self._save_error = str(e)
                if attempt == 1:
                    time.sleep(0.2)
        self.log(f"auto-save failed: {self._save_error}")
        self.notify("save-error")

    def generate_session_title(self) -> None:
        """Generate a title from the first real user message (title.md).

        Mirrors gptel-agent-harness--generate-session-title: one-shot per
        session (guarded by store.title / title_pending); on success the
        session file is renamed to <title>_<TS>.md.

        The client keeps reasoning out of ``content``, so ``text()`` is
        the title alone.  The session temperature is passed so the title
        request matches the buffer settings instead of the API default.
        """
        store = self.store
        claim = store.begin_title_request()
        if claim is None:
            return
        generation, first = claim
        try:
            from ..core.models import Message as Msg
            from ..prompts import read_prompt_file

            system = read_prompt_file("title.md")
            resp, _ = self.client.chat_sync(
                [Msg(role="user", content=first)],
                system=system,
                temperature=self.temperature,
            )
            title = resp.text()
            if title:
                store.apply_title(title, generation)
                if self.store.title:
                    self.log(f"session titled — {self.store.title}")
        except Exception as e:  # noqa: BLE001 - title failure is non-fatal
            self.log(f"title generation failed: {e}")
        finally:
            store.clear_title_pending(generation)

    def _conversation_text(self, messages: list) -> str:
        parts: list[str] = []
        for m in messages:
            # a tool's media follow-up is not a user turn: its tool
            # message is dropped on restore, so persisting the media
            # alone would leave a stray user message
            if is_injected_media_message(m):
                continue
            # escaped: a body line that looks like a `**role**: ` block
            # header would otherwise split the message on restore
            body = escape_role_headers(m.text())
            if m.role == "assistant" and m.tool_calls:
                calls = ", ".join(tc.name for tc in m.tool_calls)
                body = (body + f"\n[tool calls: {calls}]").strip()
            if body:
                parts.append(f"**{m.role}**: {body}")
        return "\n\n".join(parts)

    def _clear_session_state(self) -> None:
        """Drop all per-conversation state (shared by /new and /restore)."""
        self.run_generation += 1
        self.last_messages = []
        self.clear_todos()
        self.context_ratio = None
        self.pending_user_prompts = []
        self._last_save_at = None
        self._last_save_len = 0
        self._save_error = None
        with self._tool_diffs_lock:
            self._tool_diffs.clear()
        self.store.clear_conversation_state()
        self._reset_plan_mode()

    def clear_conversation(self) -> None:
        """Wipe the conversation without starting a new session file.

        Internal: the /restore path replaces the conversation this way
        before repointing the store at the restored file.
        """
        self._clear_session_state()

    def reset_conversation(self) -> str | None:
        """Save the current conversation, then clear all state for a new session.

        Returns the saved file, or None when nothing was (or could be) saved.
        Process-level resources (client, MCP, registry, hooks) are kept.
        """
        flushed = bool(self.last_messages) and config.AUTO_SAVE_SESSION
        if flushed:
            self.flush_auto_save(self.last_messages)
        # an older file from an earlier save may exist even when this flush failed
        save_ok = flushed and self._save_error is None
        self._clear_session_state()
        # read after the clear: it waits out an in-flight title rename
        path = self.store.file_path
        self.store.reset()
        return path if save_ok and path and os.path.exists(path) else None

    def _reset_plan_mode(self) -> None:
        self.plan_mode.cleanup_plan_file()
        self.plan_mode.mode = AgentMode.BUILD
        self.plan_mode.pending_prompts = []
        self.registry.unregister("PlanExit")

    def close(self) -> None:
        self.cancel()
        self.alive = False
        cleanup_spooled_files()
        # MCP server connections + event-loop thread (no-op when no MCP
        # servers are configured or none connected)
        self.mcp_manager.close_all()
        with contextlib.suppress(Exception):  # best effort
            self.client.close()
        if self.subagent_client is not self.client:
            with contextlib.suppress(Exception):  # best effort
                self.subagent_client.close()
        # defensive: sub-agent workers close their own clones in
        # run_subagent's finally; close any stragglers (e.g. a worker
        # still winding down after cancel) so no pool leaks
        with self._subagent_clients_lock:
            strays = list(self._active_subagent_clients)
            self._active_subagent_clients.clear()
        for c in strays:
            with contextlib.suppress(Exception):  # best effort
                c.close()

    def cancel(self) -> None:
        """Cancel the in-flight agent run (Ctrl-C).

        Sets the cancel event (checked by the agent loop) and aborts the
        active HTTP stream so a blocking read unblocks immediately.  The
        loop turns this into a clean stop, not an error.

        The generation counter makes the cancellation stick to the run
        that was active: a stale worker finishing late (e.g. after a
        long tool call) stays cancelled even once the next run clears
        the shared event, so it can never clobber the new run's state.
        """
        self.cancel_event.set()
        self.cancel_generation += 1
        # A sub-agent streams on its own client when a separate LLM is
        # configured, so abort every pool (see Client.abort for why
        # close() alone is not enough): the main client, the shared
        # sub-agent client, and each per-invocation sub-agent clone.
        clients = [self.client]
        if self.subagent_client is not self.client:
            clients.append(self.subagent_client)
        with self._subagent_clients_lock:
            clients.extend(self._active_subagent_clients)
        for c in clients:
            with contextlib.suppress(Exception):  # best effort
                c.abort()

    # ------------------------------------------------------------------
    # model switching
    # ------------------------------------------------------------------
    def _apply_subagent_inheritance(self) -> None:
        """Re-derive the sub-agent per-request options from the main ones.

        Every option the config left unset inherits the main agent's
        value, so it must be recomputed whenever the main values change
        (see switch_model) — otherwise the sub-agent keeps sending the
        previous model's options.
        """
        overrides = self._subagent_overrides
        self.subagent_temperature = (
            self.temperature if overrides["temperature"] is None else overrides["temperature"]
        )
        self.subagent_max_tokens = (
            self.max_tokens if overrides["max_tokens"] is None else overrides["max_tokens"]
        )
        self.subagent_reasoning_effort = (
            self.reasoning_effort
            if overrides["reasoning_effort"] is None
            else overrides["reasoning_effort"]
        )
        self.subagent_stream = self.stream if overrides["stream"] is None else overrides["stream"]
        self.subagent_supports_image_input = (
            self.supports_image_input
            if overrides["supports_image_input"] is None
            else overrides["supports_image_input"]
        )
        self.subagent_reasoning_replay = (
            self.reasoning_replay
            if overrides["reasoning_replay"] is None
            else overrides["reasoning_replay"]
        )

    def switch_model(self, name: str) -> tuple[bool, str]:
        """Switch to a named LLM profile.

        Model-specific settings take precedence over the main ``llm``
        config; keys the profile leaves unset inherit the main ``llm``
        settings as resolved at session start (so switching between
        profiles never drifts values from earlier switches).  The
        pseudo-profile ``default`` restores those original main ``llm``
        settings, so the model active at session start stays reachable
        after any number of switches.  The client and session are
        updated in place.  Returns (success, message).
        """
        if name == "default":
            profile = None
        elif not self.model_profiles or name not in self.model_profiles:
            available = (
                ", ".join(sorted(["default", *self.model_profiles.keys()]))
                if self.model_profiles
                else "default"
            )
            return False, f"unknown model: {name} (available: {available})"
        else:
            profile = self.model_profiles[name]
        # Effective settings: the main llm config resolved at session
        # start, overlaid with the profile's set (not None) keys; unset
        # keys fall back to the current session values.
        previous_model = self.model
        merged = dict(self.llm_settings)
        current = {
            "base_url": self.client.base_url,
            "api_key": self.client.api_key,
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "timeout": self.client.timeout,
            "reasoning_effort": self.reasoning_effort,
            "stream": self.stream,
            "supports_image_input": self.supports_image_input,
            "reasoning_replay": self.reasoning_replay,
        }
        for key, val in current.items():
            merged.setdefault(key, val)
        if profile is not None:
            for key in (
                "base_url",
                "api_key",
                "model",
                "temperature",
                "max_tokens",
                "timeout",
                "reasoning_effort",
                "stream",
                "supports_image_input",
                "reasoning_replay",
            ):
                if key in profile and profile[key] is not None:
                    merged[key] = profile[key]
        self.client.base_url = str(merged["base_url"]).rstrip("/")
        self.client.api_key = merged["api_key"]
        self.client.model = merged["model"]
        self.model = merged["model"]
        self.store.model = merged["model"]
        # the calibration factor is tokenizer-specific: a factor tuned
        # to the previous model must not skew estimates for the new one
        self.calibrator.reset()
        self.temperature = merged["temperature"]
        self.max_tokens = merged["max_tokens"]
        self.client.set_timeout(merged["timeout"])
        self.reasoning_effort = merged["reasoning_effort"]
        self.stream = merged["stream"]
        self.supports_image_input = merged["supports_image_input"]
        self.reasoning_replay = merged["reasoning_replay"]
        # the sub-agent inherits these unless subagent_llm overrode them
        self._apply_subagent_inheritance()
        # earlier reasoning belongs to the previous model family: replay restarts
        if model_family(self.model) != model_family(previous_model):
            for m in self.last_messages:
                m.reasoning = None
                m.reasoning_field = None
        return True, f"switched to {name} ({self.model})"

    def switch_agent(self, name: str) -> tuple[bool, str]:
        """Switch the main agent's system prompt to a named agent.

        Agent prompt files are discovered from the bundled
        ``prompts/agents/`` directory plus the configured agents directory
        (``paths.agent_paths``, whose files override bundled names); see
        ``python_agent_harness.prompts.discover_agents``.
        The pseudo-name ``default`` restores the original system prompt
        saved at session construction.  Returns (success, message).
        """
        if name == RESERVED_AGENT_NAME:
            self.system_prompt = self._default_system_prompt
            self._apply_mcp_instructions()
            self.store.agent = None
            self._agent_excluded_tools = ()
            return True, "switched to default agent"

        agents = discover_agents(self._configured_agent_paths)
        prompt_file = agents.get(name)
        if prompt_file is None:
            available = ", ".join(sorted([RESERVED_AGENT_NAME, *agents.keys()]))
            return False, f"unknown agent: {name} (available: {available})"
        from ..prompts import agent_exclude_tools, assemble_agent_prompt, load_agent_prompt

        new_exclusions = agent_exclude_tools(prompt_file)
        tool_instructions = self.registry.tool_instructions()
        agent_prompt = load_agent_prompt(
            prompt_file,
            skill_dirs=self._skill_dirs,
            tool_instructions=tool_instructions,
            excluded_tools=new_exclusions,
            mcp_instructions=self.mcp_manager.server_instructions(),
        )
        if agent_prompt is None:
            return False, f"agent {name}: prompt file not found or empty: {prompt_file}"
        self.system_prompt = assemble_agent_prompt(
            self.project_dir,
            agent_prompt,
            context_paths=self._configured_context_paths,
        )
        self.store.system_prompt = self.system_prompt
        self.store.agent = name
        self._agent_excluded_tools = new_exclusions
        return True, f"switched to {name}"

    # ------------------------------------------------------------------
    # direct commands: compact / summary (no agent loop)
    # ------------------------------------------------------------------
    def compact_conversation(self) -> tuple[bool, str]:
        """Compact the current conversation in place.

        Mirrors gptel-agent-harness-commands-compact-buffer: the whole
        conversation is sent as the user message with the compact prompt
        as system (tools/stream disabled); on success the conversation is
        replaced by the summary frame followed by the most recent real
        user prompts (nudges and other harness-injected messages
        excluded; the replay cap comes from ``compaction.keep_prompts``),
        so the actual requests survive the compaction.  The automatic
        path (``AgentLoop.compact``) does the same and resumes the run;
        the manual command just replaces the history and waits for the
        next user message.
        """
        from ..prompts import compact_summary, compacted_messages, user_prompt_texts

        messages = self.last_messages or []
        if not messages:
            return False, "Nothing to compact."
        if self.compacting:
            # no bump here: it would make the in-flight compaction discard itself
            return False, "Compaction already in progress."
        # a cancelled worker's salvaged history must not clobber the result
        self.run_generation += 1
        generation = self.run_generation
        self.compacting = True
        try:
            conversation = self._conversation_text(messages)
            summary = compact_summary(self.client, conversation)
            if not summary:
                return False, "Compaction failed: empty summary."
            if self.run_generation != generation:
                return False, "Compaction discarded: the session was reset."
            # The summary is part of the user turn (the original system
            # prompt is passed separately and stays untouched), matching
            # the elisp flow where the compacted summary is plain buffer
            # text sent as the user prompt.
            self.last_messages = compacted_messages(
                summary, user_prompt_texts(messages, self.compaction_keep_prompts)
            )
            self.flush_auto_save(self.last_messages)
            self.notify("compact")
            return True, "Session compacted successfully."
        except Exception as e:  # noqa: BLE001 - compaction failure is non-fatal
            self.log(f"compaction failed: {e}")
            return False, f"Compaction failed: {e}"
        finally:
            self.compacting = False

    def summarize_conversation(self) -> str:
        """Append a summary of the conversation (tools disabled).

        Mirrors gptel-agent-harness-commands-summary: the conversation
        text is sent with the summary prompt, and the result is appended
        as an assistant message plus a session save.
        """
        from ..core.models import Message as Msg
        from ..prompts import read_prompt_file

        messages = self.last_messages or []
        if not messages:
            return "Nothing to summarize."
        # a cancelled worker's salvaged history must not clobber the summary
        self.run_generation += 1
        generation = self.run_generation
        conversation = self._conversation_text(messages)
        system = read_prompt_file("summary.md")
        try:
            resp, _ = self.client.chat_sync([Msg(role="user", content=conversation)], system=system)
            summary = resp.text()
        except Exception as e:  # noqa: BLE001
            return f"Summary failed: {e}"
        if not summary:
            return "Summary failed: empty response."
        if self.run_generation != generation:
            return "Summary discarded: the session was reset."
        self.last_messages.append(Msg(role="assistant", content=summary))
        self.flush_auto_save(self.last_messages)
        return "Summary appended."


if TYPE_CHECKING:
    # static conformance: Session must satisfy the ToolRuntime interface
    # that ToolContext proxies to (it is passed as ``ToolContext(self)``).
    # pyright fails here if Session ever drifts from that surface — e.g.
    # a renamed run_subagent — instead of the mismatch surfacing only as
    # a runtime AttributeError inside a tool.
    def _assert_session_is_tool_runtime(s: Session) -> ToolRuntime:
        return s
