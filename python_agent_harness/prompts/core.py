"""Prompt loading and assembly.

Ported from gptel-agent-harness.el: loads bundled prompt files
(agent/subagent/commands/custom agents), strips YAML frontmatter, discovers skills
for the {{SKILLS}} placeholder, assembles the effective system prompt
from project context files + task-completion rules + agent prompt, and
provides the compaction flow helpers (summarize the conversation with
the compact prompt and rebuild the history with every user prompt
preserved verbatim), shared by the in-loop compaction and the manual
/compact command.
"""

from __future__ import annotations

import fnmatch
import os
import re
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..core.models import Message, is_injected_media_message
from ..session import config

PROMPTS_DIR = Path(__file__).parent
AGENTS_DIR = PROMPTS_DIR / "agents"
# Reserved pseudo-name that restores the built-in agent (prompts/agent.md);
# custom agent files cannot claim it (see discover_agents).
RESERVED_AGENT_NAME = "default"


def read_prompt_file(name: str) -> str:
    """Read a prompt file.

    ``name`` is either relative to the packaged prompts directory or an
    absolute path (a custom command configured outside the package, see
    ``paths.command_paths``).
    """
    path = Path(os.path.expanduser(name))
    if not path.is_absolute():
        path = PROMPTS_DIR / path
    return path.read_text(encoding="utf-8")


_FRONTMATTER_RE = re.compile(r"\A---\r?\n.*?\r?\n---\r?\n?", re.DOTALL)
_SKILLS_PLACEHOLDER_RE = re.compile(r"\{\{\s*SKILLS\s*\}\}")
_TOOL_INSTRUCTIONS_PLACEHOLDER_RE = re.compile(r"\{\{\s*TOOL_INSTRUCTIONS\s*\}\}")
_TOOL_USAGE_POLICY_FILE = PROMPTS_DIR / "tool-usage-policy.md"
_SKILLS_FALLBACK = (
    "Invoke with a skill name and optional args; the tool reports an "
    "error if no matching skill is found."
)


def strip_frontmatter(text: str) -> str:
    """Strip a leading YAML frontmatter block (--- ... ---) if present."""
    return _FRONTMATTER_RE.sub("", text, count=1)


def _parse_skill_frontmatter(skill_file: Path) -> tuple[str, str] | None:
    """Extract (name, description) from a SKILL.md frontmatter block."""
    try:
        text = skill_file.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    m = re.match(r"\A---\n(.*?\n)---\n?", text, re.DOTALL)
    if not m:
        return None
    name = desc = ""
    for line in m.group(1).splitlines():
        if line.startswith("name:"):
            name = line[len("name:") :].strip()
        elif line.startswith("description:"):
            desc = line[len("description:") :].strip()
    if name:
        return (name, desc)
    return None


def _dir_paths(dirs: config.PathsArg) -> list[Path]:
    """Normalize a directory setting to a list of Paths (see config.as_dirs)."""
    return [Path(d) for d in config.as_dirs(dirs)]


def _index_one_skill_dir(root: Path) -> dict[str, tuple[str, str]]:
    """Index the ``SKILL.md`` files under a single *root* directory."""
    if not root.is_dir():
        return {}
    skills: dict[str, tuple[str, str]] = {}
    visited: set[str] = set()
    found: list[tuple[str, str, str]] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
        real = os.path.realpath(dirpath)
        if real in visited:
            dirnames[:] = []
            continue
        visited.add(real)
        dirnames[:] = [
            d for d in dirnames if os.path.realpath(os.path.join(dirpath, d)) not in visited
        ]
        if "SKILL.md" not in filenames:
            continue
        path = os.path.realpath(os.path.join(dirpath, "SKILL.md"))
        parsed = _parse_skill_frontmatter(Path(path))
        if parsed:
            name, desc = parsed
            found.append((path, name, desc))
    # os.walk yields directories in arbitrary order, so resolve duplicate
    # names by path explicitly: sort first, then insert, and the last file
    # in sorted-path order wins (deterministic, like opencode's overwrite).
    for path, name, desc in sorted(found):
        skills[name] = (path, desc)
    return skills


def index_skills(
    skill_dirs: config.PathsArg,
) -> dict[str, tuple[str, str]]:
    """Index skills by their frontmatter ``name``.

    Mirrors opencode's skill service: recursively scan each directory in
    *skill_dirs* for ``SKILL.md`` files (following symlinks), parse each
    file's YAML frontmatter, and return a mapping of frontmatter ``name``
    to ``(path, description)``.  Files without a frontmatter ``name`` are
    skipped, so the advertised listing and the lookup index always agree
    on the same names.

    *skill_dirs* may be a single directory or a list of them.  Within one
    directory duplicate names keep the last file in sorted-path order
    (deterministic, like opencode's overwrite); across directories the
    earlier directory wins, so a configured dir shadows a later one.
    """
    merged: dict[str, tuple[str, str]] = {}
    for root in _dir_paths(skill_dirs):
        merged = {**_index_one_skill_dir(root), **merged}
    return dict(sorted(merged.items()))


def discover_skills(skill_dirs: config.PathsArg) -> str:
    """Build a skill listing from one or more skill directories.

    Recursively indexes ``SKILL.md`` files by their frontmatter
    name/description (same index the Skill tool resolves against).
    Returns a formatted listing string, or the static fallback if no
    skills are found.
    """
    skills = index_skills(skill_dirs)
    if not skills:
        return _SKILLS_FALLBACK
    lines = ["<available-skills>"]
    for name, (_, desc) in skills.items():
        lines.append("  <skill>")
        lines.append(f"    <name>{name}</name>")
        lines.append(f"    <description>{desc}</description>")
        lines.append("  </skill>")
    lines.append("</available-skills>")
    return "\n".join(lines)


def _tool_excluded(pattern: str, name: str) -> bool:
    """True when *pattern* excludes tool *name*.

    Canonical tool-exclusion matcher, shared by prompt assembly here and
    by runtime tool-spec filtering in ``session.tool_specs`` (which
    imports this function).  A pattern matches when it is the exact tool
    name, a glob pattern (``mcp__git__*``), or a prefix delimited by
    ``__`` (``mcp__git`` hides ``mcp__git__list_repos`` but ``Write``
    does NOT hide ``TodoWrite``).
    """
    if "*" in pattern:
        return fnmatch.fnmatchcase(name, pattern)
    if pattern == name:
        return True
    return name.startswith(pattern + "__")


def assemble_tool_instructions(
    tool_instructions: dict[str, str] | None,
    excluded: tuple[str, ...] = (),
) -> str:
    """Assemble per-tool instruction blocks from a registry.

    *tool_instructions* is ``{tool_name: instructions_text}`` as returned
    by ``Registry.tool_instructions()``.  Each tool with non-empty
    instructions is rendered as a ``<tool name="...">`` block, in the
    dict's insertion order (which mirrors registration order).

    *excluded* drops tools by name or pattern (exact name, glob
    ``mcp__git__*``, or ``__``-delimited prefix ``mcp__git``) via the
    shared ``_tool_excluded`` matcher, the same one ``session.tool_specs``
    uses for runtime filtering, so the prompt only documents the tools
    the model can actually call.

    Returns an empty string when no tools have instructions (the
    placeholder is removed cleanly).
    """
    if not tool_instructions:
        return ""
    blocks: list[str] = []
    for name, text in tool_instructions.items():
        if any(_tool_excluded(p, name) for p in excluded):
            continue
        blocks.append(f'<tool name="{name}">\n{text.rstrip()}\n</tool>')
    return "\n\n".join(blocks)


def assemble_mcp_instructions(instructions: dict[str, str]) -> str:
    """Render ``{server_name: instructions}`` (from
    ``MCPManager.server_instructions()``) as one block per server;
    empty string when nothing was contributed."""
    blocks = [
        f'<mcp_server name="{name}">\n{text.strip()}\n</mcp_server>'
        for name, text in sorted(instructions.items())
    ]
    return "\n\n".join(blocks)


def inject_tool_guidance(
    text: str,
    skill_dirs: config.PathsArg = None,
    tool_instructions: dict[str, str] | None = None,
    excluded_tools: tuple[str, ...] = (),
    mcp_instructions: dict[str, str] | None = None,
) -> str:
    """Append the shared tool-usage-policy fragment and resolve the
    ``{{TOOL_INSTRUCTIONS}}`` / ``{{SKILLS}}`` placeholders in *text*.

    TUI slash commands call this directly because their prompt is
    already-loaded text (``${path}`` and ``$ARGUMENTS`` substituted by
    ``SessionCommand.prepare``), not a file path.

    ``{{TOOL_INSTRUCTIONS}}`` resolves to the built-in tools' blocks
    followed by the MCP servers' instruction blocks (*mcp_instructions*
    is ``{server_name: text}`` from ``MCPManager.server_instructions()``).
    It is resolved before ``{{SKILLS}}``: a tool's
    instructions may itself contain ``{{SKILLS}}`` (the Skill tool does),
    so the skills placeholder is resolved last to catch it wherever it
    appears.
    """
    try:
        fragment = _TOOL_USAGE_POLICY_FILE.read_text(encoding="utf-8").strip()
    except OSError:
        fragment = ""
    if fragment:
        text = text.rstrip() + "\n\n" + fragment
    tool_blocks = assemble_tool_instructions(tool_instructions, excluded_tools)
    mcp_blocks = assemble_mcp_instructions(mcp_instructions or {})
    guidance = "\n\n".join(block for block in (tool_blocks, mcp_blocks) if block)
    # Use a lambda replacement to avoid re.sub interpreting backslashes
    # in tool instruction text (e.g. regex examples like \s, \w) as
    # escape sequences.
    text = _TOOL_INSTRUCTIONS_PLACEHOLDER_RE.sub(lambda _: guidance, text)
    skills_text = discover_skills(skill_dirs)
    text = _SKILLS_PLACEHOLDER_RE.sub(lambda _: skills_text, text)
    return text.strip()


def load_agent_prompt(
    path: Path | str | None,
    skill_dirs: config.PathsArg = None,
    tool_instructions: dict[str, str] | None = None,
    excluded_tools: tuple[str, ...] = (),
    mcp_instructions: dict[str, str] | None = None,
) -> str | None:
    """Load an opencode-style agent prompt file, or None if unavailable.

    Strips the YAML frontmatter header (name/description/exclude_tools) since
    that metadata isn't part of the prompt text, then injects the tool
    guidance (tool-usage-policy fragment, per-tool instruction blocks,
    skills listing — see ``inject_tool_guidance``) so switching profiles
    never silently drops it.

    Missing files, unreadable files, and empty files all resolve to None
    so callers can fall back cleanly to no system prompt.
    """
    if not path:
        return None
    p = Path(path)
    try:
        text = p.read_text(encoding="utf-8")
    except OSError:
        return None
    text = strip_frontmatter(text)
    if not text.strip():
        return None
    text = inject_tool_guidance(
        text, skill_dirs, tool_instructions, excluded_tools, mcp_instructions
    )
    return text or None


def _git_toplevel(directory: str) -> str:
    """Return the git worktree root for *directory*.

    Mirrors opencode's git.repo.discover: walk up for ``.git``, then
    run ``git rev-parse --show-toplevel``.  Falls back to the nearest
    ``.git`` parent when git itself is unusable, and to *directory*
    when no repository is found (so AGENTS.md lookup still works in
    non-git projects, bounded by the project directory).
    """
    d = Path(directory).resolve()
    for parent in [d, *d.parents]:
        if (parent / ".git").exists():
            try:
                proc = subprocess.run(
                    ["git", "rev-parse", "--show-toplevel"],
                    cwd=str(parent),
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                if proc.returncode == 0 and proc.stdout.strip():
                    return proc.stdout.strip()
            except (OSError, subprocess.SubprocessError):
                pass
            return str(parent)
    return str(d)


def _find_up(filename: str, start: Path, stop: Path) -> list[str]:
    """Every *filename* from *start* up to and including *stop*.

    Mirrors opencode's ``FileSystem.findUp``: collect EVERY match along
    the way, not just the nearest one, and stop after *stop* (or at the
    filesystem root, whichever comes first).
    """
    matches: list[str] = []
    current = start
    while True:
        candidate = current / filename
        if candidate.is_file():
            matches.append(str(candidate))
        if current == stop:
            break
        parent = current.parent
        if parent == current:
            break
        current = parent
    return matches


def find_agents_md_files(project_dir: str) -> list[str]:
    """Locate the project's ``AGENTS.md`` files, nearest first.

    Collects EVERY ``AGENTS.md`` walking up from *project_dir* to the
    git worktree root (mirrors opencode's ``Instruction.systemPaths``),
    so running the agent in a subdirectory still picks up the repo-root
    instructions.

    ``AGENTS.md`` is the ONLY recognized file: there is no user-global
    instruction file and no ``CLAUDE.md``/``CONTEXT.md`` fallback, so a
    project without an ``AGENTS.md`` gets nothing injected.  The walk
    only ever goes upward, bounded by the git worktree root (or
    *project_dir* outside a repo), so it neither escapes into unrelated
    parent directories nor discovers files in subdirectories.
    """
    start = Path(project_dir).resolve()
    stop = Path(_git_toplevel(project_dir)).resolve()
    if not start.is_relative_to(stop):
        # git reported a worktree root that is not an ancestor of the
        # resolved project dir (differently-spelled paths — symlinked or
        # automounted checkouts).  Without this guard _find_up would walk
        # to the filesystem root looking for `stop` and pick up AGENTS.md
        # files from unrelated ancestors.
        stop = start
    return _find_up("AGENTS.md", start, stop)


def load_context_files(
    context_dirs: config.PathsArg,
    extra_files: list[str] | None = None,
) -> str | None:
    """Format *extra_files* plus every file in *context_dirs* as context.

    Returns a string like:
        Request context:

        In file `/path/to/project/AGENTS.md`:

        <file contents>

        In file `/path/to/project/contexts/README.md`:

        <file contents>

    *extra_files* are individual files outside the context directory
    (the project's ``AGENTS.md`` files) and come first, in the order
    given; the context directories' own files follow, directory by
    directory in the order given, each sorted by name.
    They are read and rendered identically: an ``In file `path`:``
    header is the only delimiter, and contents are NOT wrapped in a code
    fence (a fence would be closed early by any file containing one).

    Unreadable and empty files are skipped, and a file reachable both
    ways (a *context_dirs* entry that also holds a discovered ``AGENTS.md``) is
    rendered once.  Returns None when there is nothing to inject.
    """
    paths: list[Path] = []
    seen: set[Path] = set()

    def _add(path: Path) -> None:
        resolved = path.resolve()
        if resolved in seen:
            return
        seen.add(resolved)
        paths.append(path)

    for extra in extra_files or []:
        _add(Path(extra))
    for d in _dir_paths(context_dirs):
        if d.is_dir():
            for child in sorted(d.iterdir()):
                if child.is_file():
                    _add(child)
    blocks: list[str] = []
    for path in paths:
        try:
            content = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if not content.strip():
            continue
        blocks.append(f"In file `{path}`:\n\n{content.rstrip()}")
    if not blocks:
        return None
    return "Request context:\n\n" + "\n\n".join(blocks)


def load_task_completion_rules() -> str | None:
    """Load ``prompts/task-completion-rules.md``, or None if unavailable.

    These rules are injected automatically into the main agent and
    session-command system prompts, so the model never stops before the
    task is fully completed and verified.  Sub-agents are intentionally
    excluded: they get ONLY their own prompt (subagent.md) with no
    extra context injected.
    """
    p = Path(__file__).parent / "task-completion-rules.md"
    try:
        text = p.read_text(encoding="utf-8")
    except OSError:
        return None
    text = text.strip()
    return text or None


def assemble_agent_prompt(
    project_dir: str,
    agent_prompt: str | None,
    include_context: bool = True,
    context_paths: config.PathsArg = None,
) -> str | None:
    """Assemble the effective system prompt for an agent run.

    Order: [project context files, AGENTS.md first] ->
    task-completion-rules.md -> the actual agent prompt.  The completion
    rules are always the LAST context piece, immediately before the
    agent prompt, so they read as global ground rules rather than part
    of the task instructions.

    ``include_context=False`` drops the context section (rules are still
    included).  This function is NOT used for sub-agents: their system
    prompt is their own prompt file (subagent.md) only, with no context
    files and no task-completion rules (see ``cli.make_session`` and
    ``subagent._subagent_system_prompt``).  ``context_paths`` overrides
    the default context directory discovery.

    *agent_prompt* is already fully resolved (tool guidance injected and
    ``{{SKILLS}}`` substituted by ``load_agent_prompt``); this function
    only layers context and rules around it.
    Returns None if every part is empty/missing.
    """
    parts: list[str] = []
    if include_context:
        # lazy import: harness imports this module at call time
        from ..session.session import find_context_dirs

        # the project's AGENTS.md files are just context files that live
        # outside the context directory — same block format, same section
        context_block = load_context_files(
            find_context_dirs(project_dir, context_paths),
            extra_files=find_agents_md_files(project_dir),
        )
        if context_block:
            parts.append(context_block)
    rules = load_task_completion_rules()
    if rules:
        parts.append(rules)
    if agent_prompt:
        parts.append(agent_prompt)
    return "\n\n".join(parts) if parts else None


def _message_text(msg: object) -> str:
    """Plain text of a Message object or an OpenAI-style dict."""
    text = getattr(msg, "text", None)
    if callable(text):
        result = text()
        if isinstance(result, str):
            return result
    if not isinstance(msg, dict):
        return ""
    content = msg.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            p.get("text", "")
            for p in content
            if isinstance(p, dict) and isinstance(p.get("text"), str)
        )
    return ""


def _message_role(msg: object) -> str | None:
    """Role of a Message object or an OpenAI-style dict."""
    if isinstance(msg, dict):
        return msg.get("role")
    return getattr(msg, "role", None)


def _is_plan_exit_notice(text: str) -> bool:
    """True for the plan-exit approval notice (PLAN_EXIT_APPROVED_MESSAGE
    with the plan file path substituted in)."""
    template = config.PLAN_EXIT_APPROVED_MESSAGE
    if "%s" not in template:
        return text == template
    prefix, suffix = template.split("%s", 1)
    return text.startswith(prefix) and text.endswith(suffix)


def _is_mode_reminder_text(text: str) -> bool:
    """True for harness-injected plan/build mode reminders.

    Content-based: the plan.md / plan-mode.md / build-switch.md prompts
    all start with the <system-reminder> tag, and the plan-exit approval
    notice has a fixed format.
    """
    from ..io.text_filter import is_mode_reminder_text

    return is_mode_reminder_text(text)


def user_prompt_texts(messages: list, keep: int | None = None) -> list[str]:
    """Every user prompt in *messages*, oldest first.

    Used by the compaction flows to rebuild the conversation after a
    summary: the compacted frame is followed by the prompts, so the
    actual requests survive compaction.

    *keep* caps the replay to the most recent prompts (call sites load
    the cap from the config file; ``None`` falls back to
    ``config.COMPACTION_KEEP_PROMPTS``).  ``0`` (or negative) disables
    the cap -- the summary may compress away early constraints (paths,
    formats, "don't touch X") that only the verbatim prompt preserves.
    The cap applies AFTER the filters below, so the kept batch is
    always real user requests, and the latest mode-reminder batch is
    kept whole (never split by the cut).

    Accepts Message objects or OpenAI-style dicts.  Excludes:
    - nudges (the completion-supervision message — never user input)
    - previously compacted summary frames: harness artifacts that the
      new summary supersedes (the content check also covers restored
      sessions, where the ``injected`` flag is lost)

    Plan/build-mode reminders are KEPT, but only the most recent batch:
    they carry the current mode context (read-only plan phase, the plan
    file path, "execute the approved plan"), so dropping them at
    compaction would leave the model unsure whether it is planning or
    building — yet replaying every historical reminder would feed it
    stale, possibly contradictory mode instructions after a /plan ->
    /build switch.  Each mode switch injects its reminders as one
    contiguous batch, so the last batch IS the current mode state.
    (``remember_user_text`` excludes reminders for title generation —
    a different purpose, so the filters differ.)
    """
    # Harness-injected one-liners replayed verbatim on every compaction
    # would accumulate: the completion nudge, and the resume message the
    # automatic compaction appends (a bare "keep going" carries no task
    # content — the summary already covers the progress it refers to).
    injected = {config.NUDGE_MESSAGE, config.RESUME_MESSAGE}
    is_reminder: list[bool] = []
    last_reminder = -1
    for msg in messages:
        if _message_role(msg) != "user":
            is_reminder.append(False)
            continue
        text = _message_text(msg)
        rem = bool(text) and _is_mode_reminder_text(text)
        is_reminder.append(rem)
        if rem:
            last_reminder = len(is_reminder) - 1
    if last_reminder >= 0:
        batch_start = last_reminder
        while batch_start > 0 and is_reminder[batch_start - 1]:
            batch_start -= 1
    else:
        batch_start = -1
    prompts: list[str] = []
    prompts_are_reminders: list[bool] = []
    for i, msg in enumerate(messages):
        if _message_role(msg) != "user":
            continue
        # tool media (and its eviction note) is not a user request; its
        # data-URL images must never be replayed as placeholder text
        if isinstance(msg, Message) and is_injected_media_message(msg):
            continue
        text = _message_text(msg)
        if not text or text in injected:
            continue
        if text.startswith(config.COMPACT_HEADER):
            continue
        # agent.start hook context: per-turn harness context, not a
        # user request (the hook supplies fresh context next turn)
        if text.startswith(config.HOOK_CONTEXT_HEADER):
            continue
        if is_reminder[i] and not (batch_start <= i <= last_reminder):
            continue
        prompts.append(text)
        prompts_are_reminders.append(bool(is_reminder[i]))
    if keep is None:
        keep = config.COMPACTION_KEEP_PROMPTS
    if keep > 0 and len(prompts) > keep:
        start = len(prompts) - keep
        # never split the latest mode-reminder batch: a real prompt can
        # follow it (the plan approval, then the user's next request), so
        # the cut can land inside the batch and leave partial mode context
        while start > 0 and prompts_are_reminders[start - 1]:
            start -= 1
        prompts = prompts[start:]
    return prompts


def compact_summary(
    client: Any,
    conversation: str,
    cancel_check: Callable[[], bool] | None = None,
) -> str | None:
    """Ask the model to summarize *conversation* using the compact prompt.

    Shared by the in-loop compaction (``AgentLoop.compact``) and the
    manual /compact command (``Session.compact_conversation``).
    Returns the summary text (answer only, no reasoning), or None when
    the response carries no text.  Client exceptions propagate to the
    caller, which owns the failure handling (log/notify/status message).
    """
    system = read_prompt_file("compact.md")
    kwargs: dict[str, Any] = {}
    if cancel_check is not None:
        kwargs["cancel_check"] = cancel_check
    resp, _ = client.chat_sync(
        [Message(role="user", content=conversation)],
        system=system,
        **kwargs,
    )
    summary = resp.text()
    return summary or None


def compacted_messages(summary: str, prompts: list[str], resume: bool = False) -> list[Message]:
    """The post-compaction history: the summary frame as a user message
    followed by every preserved user prompt, oldest first.

    The summary lives in the user turn (the system prompt is passed
    separately and stays untouched); *prompts* are the real user
    requests (see ``user_prompt_texts``) that survive compaction,
    capped to the most recent ones by the caller.

    *resume* appends ``config.RESUME_MESSAGE`` (flagged ``injected``, so
    the TUI and the filters skip it) after the prompts: without it the
    rebuilt history ends with a bare user request and the model may redo
    work the summary already records.  Only the automatic in-loop
    compaction passes it — the manual /compact command waits for the
    next user message instead.
    """
    frame = (config.COMPACT_HEADER + summary + config.COMPACT_SEPARATOR).strip()
    messages = [
        Message(role="user", content=frame),
        *[Message(role="user", content=p) for p in prompts],
    ]
    if resume:
        messages.append(Message(role="user", content=config.RESUME_MESSAGE, injected=True))
    return messages


# ---- custom agent discovery -----------------------------------------------
# Agent prompt files (``*.md``) live in the bundled ``prompts/agents/``
# directory and, when configured, in ``paths.agent_paths`` (configured
# names override bundled ones).  See ``discover_agents`` for the naming
# and ``exclude_tools`` rules.


def _agent_frontmatter(path: Path) -> dict[str, Any]:
    """Parse the YAML frontmatter of an agent prompt file.

    Supports ``name:`` (string) and ``exclude_tools:`` (a YAML list —
    either block form with ``- item`` lines or inline ``[a, b]``).
    Unknown keys are ignored; a missing or unreadable frontmatter
    yields an empty dict.
    """
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return {}
    m = _FRONTMATTER_RE.match(text)
    if not m:
        return {}
    data: dict[str, Any] = {}
    lines = m.group(0).splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("name:"):
            data["name"] = line[len("name:") :].strip()
        elif line.startswith("exclude_tools:"):
            rest = line[len("exclude_tools:") :].strip()
            tools: list[str] = []
            if rest.startswith("[") and rest.endswith("]"):
                tools = [
                    item.strip().strip("'\"") for item in rest[1:-1].split(",") if item.strip()
                ]
            else:
                j = i + 1
                while j < len(lines) and lines[j].lstrip().startswith("- "):
                    tools.append(lines[j].lstrip()[2:].strip().strip("'\""))
                    j += 1
                i = j - 1
            data["exclude_tools"] = tools
        i += 1
    return data


def _agent_name_from_file(path: Path) -> str:
    """Derive agent name from a file: frontmatter ``name:`` if present,
    otherwise the file stem (lowercased, non-alphanumerics → ``-``)."""
    name = _agent_frontmatter(path).get("name", "")
    if name:
        return name
    base = path.stem.lower()
    base = re.sub(r"[^a-z0-9]+", "-", base)
    return base.strip("-")


def agent_exclude_tools(path: Path | str) -> tuple[str, ...]:
    """Tool name substrings/patterns the agent profile excludes.

    Reads the ``exclude_tools:`` frontmatter list of an agent prompt
    file.  An entry matches a tool by exact name, glob pattern
    (``mcp__git__*``), or ``__``-delimited prefix (``mcp__git`` hides
    ``mcp__git__list_repos``); matching happens in
    ``Session.tool_specs``.  Returns an empty tuple when the key is
    absent.
    """
    return tuple(_agent_frontmatter(Path(path)).get("exclude_tools", ()))


def _scan_agents_dir(directory: Path) -> dict[str, str]:
    """Map agent name → resolved prompt path for the ``*.md`` files in
    *directory*.  Files without a valid name are skipped, as is a file
    claiming the reserved name ``default``.  A missing directory yields
    an empty dict.
    """
    if not directory.is_dir():
        return {}
    agents: dict[str, str] = {}
    for f in sorted(directory.glob("*.md")):
        name = _agent_name_from_file(f)
        if not name or name == RESERVED_AGENT_NAME:
            continue
        agents[name] = str(f.resolve())
    return agents


def discover_agents(
    agents_dirs: config.PathsArg = None,
) -> dict[str, str]:
    """Discover custom agents from the bundled and the configured directories.

    Returns a dict mapping agent name → absolute path to the prompt
    file.  Files without a valid name are skipped.  The built-in
    ``default`` agent is NOT included here — callers add it separately.
    A file claiming the reserved name ``default`` (via stem or
    frontmatter) is skipped: the built-in agent always wins.

    The bundled ``prompts/agents/`` profiles are always discovered.  When
    *agents_dirs* is set (``paths.agent_paths`` in the config file), its
    files are layered on top: a configured agent overrides a bundled one
    of the same name.  *agents_dirs* may be a single directory or a list;
    with a list, an earlier directory wins over a later one.  A missing
    configured directory contributes nothing.
    """
    agents = _scan_agents_dir(AGENTS_DIR)
    seen: set[str] = set()
    for d in config.resolve_dirs(agents_dirs):
        for name, path in _scan_agents_dir(Path(d)).items():
            if name not in seen:
                seen.add(name)
                agents[name] = path
    return agents
