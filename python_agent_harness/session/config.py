"""Configuration defaults for python-agent-harness."""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Iterable
from pathlib import Path

from ..io.paths import msys_to_native
from ..mcp.config import MCPConfig

# XDG_DATA_HOME / XDG_CONFIG_HOME override on every platform.
if sys.platform == "win32":
    _DATA_HOME = Path(
        os.environ.get("XDG_DATA_HOME")
        or os.environ.get("LOCALAPPDATA")
        or Path.home() / "AppData" / "Local"
    )
    _CONFIG_HOME = Path(
        os.environ.get("XDG_CONFIG_HOME")
        or os.environ.get("APPDATA")
        or Path.home() / "AppData" / "Roaming"
    )
else:
    _DATA_HOME = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    _CONFIG_HOME = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))

# ---- context management -------------------------------------------------
CONTEXT_TRIGGER = 0.80

# Entries are matched in order (first match wins): put more specific
# patterns before general ones.
CONTEXT_WINDOWS: list[tuple[str, int]] = [
    ("gpt-5-mini", 128_000),
    ("gpt-5", 400_000),
    ("gpt-oss-120b", 128_000),
    ("claude", 200_000),
    ("deepseek-v3", 128_000),
    ("deepseek-v4", 1_000_000),
    ("qwen3.5", 131_072),
    ("qwen3.6", 262_144),
    ("qwen3.8", 262_144),
    ("qwen3", 131_072),
    ("glm-5.2", 1_000_000),
    ("glm-5.1", 128_000),
    ("kimi-k2.7", 256_000),
    ("kimi", 128_000),
]
DEFAULT_CONTEXT_WINDOW = 128_000

# ---- completion supervision ----------------------------------------------
# Nudges per tool round; the budget resets on every tool round (see
# AgentLoop._handle_tool), so the effective cap is MAX_NUDGES x tool rounds.
MAX_NUDGES = 1
NUDGE_MESSAGE = (
    "Review the original user request and the Task Completion Rules in the context. "
    "Verify whether all completion criteria are satisfied. "
    "If all criteria are already satisfied and verified, finish the task normally. "
    "Otherwise, continue working and make the necessary tool calls. "
    "Do not stop until the rules are fully met."
)

# ---- tool media -------------------------------------------------------------
# Budget for images returned by tools, applied per round and to the whole
# history (oldest tool images are evicted first): every image is re-sent on
# each request, and providers cap request size and image count.  Each image
# is separately capped at 20 MiB where it is loaded (MAX_IMAGE_SIZE).
# Counted in raw bytes but sent as base64 (x4/3): 32 MiB is ~43 MB on the
# wire, which must stay under the provider's request limit with the text.
TOOL_IMAGE_MAX_COUNT = 8
TOOL_IMAGE_MAX_BYTES = 32 * 1024 * 1024

# ---- compaction -----------------------------------------------------------
COMPACT_HEADER = "**[Compacted Summary]**\n\n"
# Prefix of the harness-injected message carrying agent.start hook
# context (see Controller._run_worker).  Matched by content too, so a
# restored session (where the ``injected`` flag is lost) still keeps it
# out of title generation and compaction's user-prompt replay.
HOOK_CONTEXT_HEADER = (
    "[context from agent.start hooks — added by the harness, not typed by the user]\n"
)
COMPACT_SEPARATOR = "\n\n---\n\n**[Context compacted]**\n\n---\n\n"
# Appended after the summary frame + preserved prompts on the AUTOMATIC
# path only (AgentLoop -> ContextManager.compact).  The rebuilt history
# ends with the original user request, and a bare request reads as "start
# here", so the model tends to redo work the summary already records.  The
# manual /compact command does NOT inject it: it replaces the history and
# waits for the next user message.
RESUME_MESSAGE = (
    "Compaction just finished; the summary above records the work already done. "
    "Do not repeat completed steps or re-run finished tool calls. "
    "Review which parts of the request above are already done "
    "and continue with the unfinished ones."
)
# Cap on how many of the most recent user prompts the compacted history
# replays (older ones drop; the summary carries their intent).  0 keeps
# every prompt -- the summary may compress away early constraints only
# the verbatim prompt preserves.  Configured via ``compaction.keep_prompts``.
COMPACTION_KEEP_PROMPTS = 5

# ---- token calibration ----------------------------------------------------
CALIBRATION_MIN = 0.5
CALIBRATION_MAX = 3.0
# learn the factor on an image round only while the (flat, uncalibrated)
# image guess is at most this share of the estimate, bounding how much
# image-guess error leaks into the text factor
CALIBRATION_MAX_IMAGE_SHARE = 0.2

# ---- sessions ---------------------------------------------------------------
SESSION_DIR = _DATA_HOME
SESSION_SUBDIR = "python-agent-harness/sessions"
AUTO_SAVE_SESSION = True
# auto_save is called after every round; the full-conversation rewrite is
# debounced so a long run does not rewrite the whole file each round.
# A save is skipped while fewer than AUTO_SAVE_MIN_INTERVAL seconds have
# passed since the last one AND the message count has not grown by
# AUTO_SAVE_MIN_GROWTH_MSGS.  flush_auto_save() bypasses the debounce
# (run end, cancel, compaction).
AUTO_SAVE_MIN_INTERVAL = 2.0
AUTO_SAVE_MIN_GROWTH_MSGS = 8

# ---- LLM interaction logs ---------------------------------------------------
# Read at import time (like the OPENAI_* vars): the env var must be set
# before the process starts.  LLM_LOG_DIR only redirects the file location,
# so without this toggle it was dead code — the log could never be enabled
# short of editing this file.
LLM_LOG_ENABLED = os.environ.get("LLM_LOG_ENABLED", "").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)

# ---- plan mode ---------------------------------------------------------------
PLAN_FILE_NAME = "PLAN.md"
PLAN_MODE_SUBAGENT_REMINDER = """<system-reminder>
Plan mode is active for this session — you are in a READ-ONLY phase.
STRICTLY FORBIDDEN: ANY file edits, modifications, or system changes,
except writing to the plan file below.  You may ONLY observe, analyze,
and plan.  This ABSOLUTE CONSTRAINT overrides ALL other instructions,
including any subagent role instructions you have been given.

Plan file: %s
</system-reminder>"""

PLAN_EXIT_APPROVED_MESSAGE = (
    "The plan at %s has been approved, you can now edit files. Execute the plan"
)

# PlanExit asks the user with the same choice UI as the Question tool:
# option[0] approves the switch to build mode, anything else rejects it.
PLAN_EXIT_OPTIONS = (
    "yes, switch to build",
    "no, stay in plan",
)

# ---- tools -------------------------------------------------------------------
DEFAULT_TOOLS: list[str] = [
    "Agent",
    "TodoWrite",
    "Glob",
    "Grep",
    "Read",
    "Edit",
    "Write",
    "Bash",
    "Skill",
    "Question",
]

# ---- tool output limits --------------------------------------------------------
# Shared cap for tool results.  Bash truncates output to a head+tail at
# this size; Read/Glob/Grep spill larger results to a temp file.  One
# definition, used by all tools, so the limits never drift apart.
MAX_OUTPUT_CHARS = 20_000

# ---- Bash tool timeout --------------------------------------------------------
# Silence-based timeout: a command that produces no output for this
# long (seconds) is killed (SIGTERM, then SIGKILL after 2s) and
# reported as timed out, so a build that keeps printing is never
# affected.  None disables the check.
# Git Bash on Windows has higher fork/exec and pipe overhead, so give it more room.
BASH_TIMEOUT_SILENCE: float | None = 180.0 if sys.platform == "win32" else 120.0
# Optional absolute wall-clock cap (seconds): no command may run longer
# than this regardless of output.  None disables the cap (default).
BASH_TIMEOUT_MAX: float | None = None

# Environment variables removed from every Bash command's environment
# (case-insensitive fnmatch patterns over the variable NAME): a single
# `printenv` would otherwise put API keys and cloud credentials into the
# model's context and the provider's logs.  ``bash.env_passthrough`` and
# variables whose value is an existing absolute path or a trivial flag
# (0/1/true/false/...) are kept regardless.  A denylist, not an
# allowlist: commands keep PATH, toolchain, proxy and SSH-agent settings.
BASH_ENV_SECRET_PATTERNS: tuple[str, ...] = (
    "*API_KEY*",
    "*APIKEY*",
    "*_KEY",
    "*PRIVATE_KEY*",
    "*SECRET*",
    "*TOKEN",
    "*PASSWORD*",
    "*PASSWD*",
    "*_PASS",
    "*_PWD",
    "*_PAT",
    "*CREDENTIAL*",
    "*COOKIE*",
)

# Names that match a secret pattern above but never hold a secret
# (public keys are public by definition); checked first.
BASH_ENV_NOT_SECRET_PATTERNS: tuple[str, ...] = ("*PUBLIC_KEY*", "*PUBKEY*")

# ---- LLM client ----------------------------------------------------------------
DEFAULT_BASE_URL = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
DEFAULT_MODEL = os.environ.get("OPENAI_MODEL", "gpt-5-mini")
MAX_TOKENS: int | None = None  # use None to avoid write tool failure
TEMPERATURE = 0.0

# ---- API retry / backoff -------------------------------------------------------
# Transient API failures (HTTP 429 / 5xx, connection errors) are retried
# with exponential backoff + jitter instead of killing the run.  The
# per-request attempt budget and delay bounds live here; a Client
# instance can override them per call.
API_RETRY_MAX = 3  # max attempts per request (initial + retries)
API_RETRY_BASE_DELAY = 1.0  # base backoff in seconds, doubled per attempt
API_RETRY_MAX_DELAY = 30.0  # per-attempt backoff cap in seconds

# Per-profile wall-clock budget (seconds) for the /model listing's health
# probes: the total budget is ``MODEL_HEALTH_TIMEOUT_PER_PROFILE *
# len(profiles)``, since every profile is probed in parallel and a longer
# list may wait proportionally longer.  Ctrl-C stops the wait and keeps
# the results already checked.
MODEL_HEALTH_TIMEOUT_PER_PROFILE = 3.0

# HTTP status codes that should trigger auth-refresh (key re-read from
# config/env) instead of being retried as transient errors.  401 is
# always included; some API gateways return 502 when the backend token
# has expired, so the client refreshes the key instead of pointlessly
# retrying the same expired credential.
AUTH_REFRESH_STATUS_CODES: list[int] = [401, 502]

# ---- tool execution ----------------------------------------------------------
SUBAGENT_MAX_ROUNDS = 60
# Tool execution: sync tools run ONE AT A TIME in model-emitted order,
# async tools are dispatched in line and awaited in call order (gptel
# parity — see ToolRunner.run_tools).
# Tools a sub-agent must NOT see or call: it runs autonomously as a
# one-shot task inside the parent's tool round, so it cannot spawn
# further sub-agents (Agent), ask the user questions (Question), nor
# end in a plan/build handoff (PlanExit).  TodoWrite is also parent-only:
# a sub-agent is a single delegated task — progress tracking belongs to
# the parent, and the sub-agent must never clobber the parent's list.
SUBAGENT_EXCLUDED_TOOLS = ("Agent", "Question", "PlanExit", "TodoWrite")

# ---- TUI preview limits -------------------------------------------------------
TOOL_RESULT_PREVIEW_LINES = 5
TOOL_RESULT_PREVIEW_CHARS = 500  # max chars of that preview (long single lines)

# Per-argument value cap for a tool call the user expanded: the full
# command/payload is shown, but a runaway (e.g. a 200KB argument) is
# still trimmed so one row cannot flood the panel.
TOOL_EXPANDED_ARG_CHARS = 4000

# ---- default agent prompts -----------------------------------------------------
# Ported system prompts (opencode-style) for the main agent and sub-agents,
# bundled with the package (prompts/agent.md, prompts/subagent.md).
# Missing files are tolerated: callers fall back to no system prompt.
PROMPTS_DIR = Path(__file__).parents[1] / "prompts"
DEFAULT_AGENT_PROMPT_FILE = PROMPTS_DIR / "agent.md"
DEFAULT_SUBAGENT_PROMPT_FILE = PROMPTS_DIR / "subagent.md"

# ---- configuration file ---------------------------------------------------------
CONFIG_DIR = _CONFIG_HOME / "python-agent-harness"
CONFIG_FILE = CONFIG_DIR / "config.json"

DEFAULT_LLM: dict = {
    "base_url": "https://api.openai.com/v1",
    "api_key": None,
    "model": "gpt-5-mini",
    "temperature": TEMPERATURE,
    "max_tokens": MAX_TOKENS,
    "timeout": 600.0,
    "reasoning_effort": None,
    "stream": True,
    "supports_image_input": False,
    "reasoning_replay": False,
}

# One directory or several; the config file accepts a string or a list.
PathsArg = str | os.PathLike | Iterable[str | os.PathLike] | None

# Each value is a tuple of absolute directories; empty = unset.
DEFAULT_PATHS: dict = {
    "context_paths": (),
    "skill_paths": (),
    "agent_paths": (),
    "command_paths": (),
}

# Sub-agent LLM overrides: every key defaults to None, meaning "inherit
# the main LLM setting" (mirrors gptel-agent-harness-subagent-model).
DEFAULT_SUBAGENT_LLM: dict = {
    "profile": None,
    "base_url": None,
    "api_key": None,
    "model": None,
    "temperature": None,
    "max_tokens": None,
    "timeout": None,
    "reasoning_effort": None,
    "stream": None,
    "supports_image_input": None,
    "reasoning_replay": None,
}

CONFIG_TEMPLATE_FILE = Path(__file__).parent / "config_template.json"
CONFIG_PATH_PLACEHOLDER = "__CONFIG_PATH__"


def render_config_template(path: str | os.PathLike) -> str:
    """Render the ``config --init`` template for *path*.

    Read on demand, not at import: a missing data file must not make the
    whole package unimportable — only ``config --init`` needs it.
    """
    template = CONFIG_TEMPLATE_FILE.read_text(encoding="utf-8")
    escaped = json.dumps(str(path))[1:-1]
    return template.replace(CONFIG_PATH_PLACEHOLDER, escaped)


_ENV_OVERRIDES = {
    "base_url": "OPENAI_BASE_URL",
    "api_key": "OPENAI_API_KEY",
    "model": "OPENAI_MODEL",
}

_SUBAGENT_ENV_OVERRIDES = {
    "base_url": "OPENAI_SUBAGENT_BASE_URL",
    "api_key": "OPENAI_SUBAGENT_API_KEY",
    "model": "OPENAI_SUBAGENT_MODEL",
}


def _config_path(path: str | os.PathLike | None = None) -> Path:
    """Resolve the config file path: explicit arg > $PYTHON_AGENT_HARNESS_CONFIG > default."""
    if path:
        return Path(msys_to_native(os.fspath(path))).expanduser()
    env = os.environ.get("PYTHON_AGENT_HARNESS_CONFIG")
    if env:
        return Path(msys_to_native(env)).expanduser()
    return CONFIG_FILE


def _read_config(path: str | os.PathLike | None = None) -> dict:
    """Read and parse the config file; ``{}`` when it does not exist.

    Raises ValueError on unreadable/invalid JSON so config errors
    surface at session start.  Callers that tolerate a broken file
    (e.g. `load_paths_config`) catch it and fall back to defaults.
    """
    cfg_path = _config_path(path)
    if not cfg_path.exists():
        return {}
    try:
        with open(cfg_path, "rb") as f:
            data = json.load(f)
    except Exception as e:  # noqa: BLE001
        raise ValueError(f"cannot read config file {cfg_path}: {e}") from e
    if not isinstance(data, dict):
        raise ValueError(f"config file {cfg_path}: top level must be an object")
    return data


def _object_section(data: dict, key: str, path: str | os.PathLike | None = None) -> dict:
    """Return section ``key`` of ``data``, requiring it to be an object.

    Absent and null both mean "unset" (``{}``).  Any other value raises
    ValueError, including the falsy ones: ``"llm": []`` must not be
    mistaken for "no llm section", because it would silently drop the
    user's endpoint and key and re-resolve them from the defaults plus
    environment instead of reporting the broken file.
    """
    section = data.get(key)
    if section is None:
        return {}
    if not isinstance(section, dict):
        raise ValueError(f"config file {_config_path(path)}: {key} must be an object")
    return section


def load_llm_config(path: str | os.PathLike | None = None) -> dict:
    """Resolve LLM settings: code defaults < config file < environment.

    The config file is JSON with an ``llm`` object (see ``config_template.json``).
    Environment variables still win if set, so existing setups keep working.
    """
    settings = dict(DEFAULT_LLM)
    data = _read_config(path)
    llm = _object_section(data, "llm", path)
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
        if key in llm and llm[key] is not None:
            settings[key] = llm[key]
    for key, env in _ENV_OVERRIDES.items():
        val = os.environ.get(env)
        if val:
            settings[key] = val
    return settings


def load_subagent_overrides(path: str | os.PathLike | None = None) -> dict:
    """Return only the sub-agent settings the config explicitly sets.

    Same precedence as `load_subagent_llm_config`, but keys left unset
    are absent instead of resolved against the main settings.  Callers
    that must keep inheriting the main value *at use time* (the
    per-request options, which follow a /model switch) need this: a
    value resolved once at session start would pin the previous
    model's setting.
    """
    overrides = dict(DEFAULT_SUBAGENT_LLM)
    data = _read_config(path)
    sub = _object_section(data, "subagent_llm", path)
    for key in DEFAULT_SUBAGENT_LLM:
        if key in sub and sub[key] is not None:
            overrides[key] = sub[key]
    profile_name = overrides.get("profile")
    if profile_name:
        models = data.get("models") or {}
        if not isinstance(models, dict):
            raise ValueError(f"config file {_config_path(path)}: models must be an object")
        profile = models.get(profile_name)
        if not isinstance(profile, dict):
            raise ValueError(
                f"config file {_config_path(path)}: subagent_llm.profile references "
                f"unknown models profile {profile_name!r}"
            )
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
                overrides[key] = profile[key]
    for key, env in _SUBAGENT_ENV_OVERRIDES.items():
        val = os.environ.get(env)
        if val:
            overrides[key] = val
    overrides.pop("profile", None)
    return {k: v for k, v in overrides.items() if v is not None}


def load_subagent_llm_config(
    path: str | os.PathLike | None = None,
    main: dict | None = None,
) -> dict:
    """Resolve sub-agent LLM settings; unset keys inherit ``main``.

    Mirrors gptel-agent-harness-subagent-model: sub-agents
    (the Agent tool) use their own LLM when configured, otherwise the
    main agent's.  Precedence: ``main`` settings < config file
    ``subagent_llm`` object < referenced ``models`` profile (when
    ``subagent_llm.profile`` is set) < OPENAI_SUBAGENT_* environment
    variables.  A referenced profile's keys win over explicit
    ``subagent_llm`` keys; keys the profile leaves unset still inherit
    the main settings.

    Returns a fully resolved settings dict (same keys as
    `load_llm_config`) that callers can use to build a sub-agent
    Client; when no override is set anywhere it equals ``main``.
    """
    main = dict(main) if main else dict(DEFAULT_LLM)
    main.update(load_subagent_overrides(path))
    return main


def _load_limits(
    section_name: str, path: str | os.PathLike | None = None
) -> tuple[int | None, float | None]:
    """Load ``(max_rounds, timeout)`` from a config file section.

    Shared by the ``headless`` and ``serve`` sections, which carry the
    same two keys with the same semantics.  A missing file/section or
    unreadable JSON yields ``(None, None)``; a malformed section
    (including a non-object such as ``[]``) or non-numeric value raises
    ValueError so config errors surface at session start.  Values <= 0
    disable the respective budget (same as null/absent).
    """
    try:
        data = _read_config(path)
    except ValueError:
        return (None, None)
    section = _object_section(data, section_name, path)

    def _numeric(key: str) -> float | None:
        val = section.get(key)
        if val is None:
            return None
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValueError(
                f"config file {_config_path(path)}: {section_name}.{key} must be a number"
            )
        return float(val) if val > 0 else None

    rounds = _numeric("max_rounds")
    timeout = _numeric("timeout")
    return (int(rounds) if rounds is not None else None, timeout)


def load_headless_limits(path: str | os.PathLike | None = None) -> tuple[int | None, float | None]:
    """Load unattended-run limits from the config file's ``headless`` object.

    Returns ``(max_rounds, timeout)``: server-side defaults for the
    round budget and wall-clock limit of headless runs.  See
    ``_load_limits`` for the shared parsing contract.
    """
    return _load_limits("headless", path)


def load_max_nudges(path: str | os.PathLike | None = None) -> int:
    """Nudges per tool round from the config file's ``supervision`` object.

    ``0`` disables supervision.  A missing file/section or unreadable JSON
    yields ``MAX_NUDGES``; a malformed section or a non-integer value raises
    ValueError so config errors surface at session start.
    """
    try:
        data = _read_config(path)
    except ValueError:
        return MAX_NUDGES
    section = _object_section(data, "supervision", path)
    val = section.get("max_nudges")
    if val is None:
        return MAX_NUDGES
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(
            f"config file {_config_path(path)}: supervision.max_nudges must be an integer"
        )
    if val < 0:
        raise ValueError(
            f"config file {_config_path(path)}: supervision.max_nudges must not be negative"
        )
    return val


def load_compaction_keep_prompts(path: str | os.PathLike | None = None) -> int:
    """Prompt-replay cap from the config file's ``compaction`` object.

    ``compaction.keep_prompts`` caps how many of the most recent user
    prompts survive compaction; ``0`` keeps every prompt.  A missing
    file/section or unreadable JSON yields ``COMPACTION_KEEP_PROMPTS``;
    a malformed section, non-integer, or negative value raises
    ValueError so config errors surface at session start.
    """
    try:
        data = _read_config(path)
    except ValueError:
        return COMPACTION_KEEP_PROMPTS
    section = _object_section(data, "compaction", path)
    val = section.get("keep_prompts")
    if val is None:
        return COMPACTION_KEEP_PROMPTS
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(
            f"config file {_config_path(path)}: compaction.keep_prompts must be an integer"
        )
    if val < 0:
        raise ValueError(
            f"config file {_config_path(path)}: compaction.keep_prompts must not be negative"
        )
    return val


def load_serve_limits(path: str | os.PathLike | None = None) -> tuple[int | None, float | None]:
    """Load per-run limits from the config file's ``serve`` object.

    Returns ``(max_rounds, timeout)``: server-side defaults for the
    round budget and wall-clock limit of EACH run served by the
    resident ``serve`` protocol (the process is resident, so every
    ``submit`` gets a fresh budget — this is not a process-lifetime
    cap).

    The point of enforcing it here rather than taking it off the wire
    is trust: ``serve`` sandboxes untrusted agent code on behalf of a
    host, and the host must not be able to raise its own ceiling.
    Unset = unlimited, matching ``headless`` and the interactive TUI.
    See ``_load_limits`` for the shared parsing contract.
    """
    return _load_limits("serve", path)


def expand_paths(value: object) -> tuple[str, ...]:
    """Normalize a ``paths.*`` config value to a tuple of absolute dirs.

    Accepts a single string or a list of strings (``~`` expanded, relative
    paths resolved against the cwd).  Blank entries and non-string items
    are dropped, so a malformed value degrades to "unset" rather than
    raising.  Order is preserved: earlier directories win where the
    consumer layers them.
    """
    if isinstance(value, str):
        items: list[object] = [value]
    elif isinstance(value, (list, tuple)):
        items = list(value)
    else:
        return ()
    return tuple(
        os.path.abspath(os.path.expanduser(msys_to_native(item.strip())))
        for item in items
        if isinstance(item, str) and item.strip()
    )


def as_dirs(value: PathsArg) -> list[str]:
    """Normalize a path setting to a list of directories.

    The runtime counterpart of ``expand_paths``: accepts a single path or
    any iterable of paths, so a ``paths.*`` value can be passed straight
    through whether the config file gave a string or a list.  No
    expansion or absolutization — callers that need it use
    ``resolve_dirs``.
    """
    if not value:
        return []
    if isinstance(value, (str, os.PathLike)):
        return [os.fspath(value)]
    return [os.fspath(p) for p in value if p]


def resolve_dirs(value: PathsArg) -> list[str]:
    """``as_dirs`` plus ``~`` expansion and absolutization (relative to the cwd)."""
    return [os.path.abspath(os.path.expanduser(msys_to_native(d))) for d in as_dirs(value)]


# Pre-list key names: no longer read, only reported (see legacy_paths_warnings).
LEGACY_PATHS_KEYS = {
    "context_path": "context_paths",
    "skill_path": "skill_paths",
    "agent_path": "agent_paths",
    "command_path": "command_paths",
}


def legacy_paths_warnings(path: str | os.PathLike | None = None) -> list[str]:
    """Warnings for ``paths.*`` keys still using a pre-list name.

    Only non-null values are reported: a null legacy key (as written by an
    older ``config --init``) has no effect either way.
    """
    try:
        data = _read_config(path)
    except ValueError:
        return []
    paths = data.get("paths")
    if not isinstance(paths, dict):
        return []
    return [
        f"paths.{old} is no longer supported and is ignored; rename it to paths.{new}"
        for old, new in LEGACY_PATHS_KEYS.items()
        if paths.get(old) is not None
    ]


def load_paths_config(path: str | os.PathLike | None = None) -> dict:
    """Load paths settings from the config file.

    Returns a dict with ``context_paths``, ``skill_paths``, ``agent_paths``,
    and ``command_paths`` keys, each a tuple of absolute directories (empty
    when unset).  A value may be a single string or a list of strings; see
    ``expand_paths``.  An empty tuple means "use default discovery logic"
    (for ``agent_paths``/``command_paths``: the bundled ``prompts/``
    directories only, since those are merged rather than replaced).
    """
    settings = dict(DEFAULT_PATHS)
    try:
        data = _read_config(path)
    except ValueError:
        return settings
    paths = data.get("paths") or {}
    if not isinstance(paths, dict):
        return settings
    for key in ("context_paths", "skill_paths", "agent_paths", "command_paths"):
        settings[key] = expand_paths(paths.get(key))
    return settings


def load_bash_env_passthrough(path: str | os.PathLike | None = None) -> frozenset[str]:
    """Names from ``bash.env_passthrough``: secret-looking environment
    variables the user explicitly lets Bash commands see (e.g. GH_TOKEN
    for `gh`).

    Fails closed: a missing/broken file or a malformed section yields
    an empty set, so secrets stay stripped.
    """
    try:
        data = _read_config(path)
    except ValueError:
        return frozenset()
    section = data.get("bash")
    if not isinstance(section, dict):
        return frozenset()
    names = section.get("env_passthrough")
    if not isinstance(names, list):
        return frozenset()
    return frozenset(n.strip().upper() for n in names if isinstance(n, str) and n.strip())


def load_hooks(path: str | os.PathLike | None = None) -> list:
    """The validated ``hooks`` section (a list of ``hooks.Hook``).

    Unlike most loaders this never falls back to a default: a broken
    file or a malformed entry raises ValueError, so a configured guard
    stops the session instead of being silently dropped.
    """
    from .hooks import parse_hooks  # lazy: keep config import-light

    section = _read_config(path).get("hooks")
    try:
        return parse_hooks(section)
    except ValueError as e:
        raise ValueError(f"config file {_config_path(path)}: {e}") from e


def load_mcp_config(path: str | os.PathLike | None = None) -> MCPConfig:
    """Load MCP server settings from the config file's ``mcp`` object.

    Returns an ``MCPConfig`` (empty when the file has no ``mcp``
    section or it has no servers).  Malformed server entries raise
    ValueError so config errors surface at session start.  The optional
    ``mcp`` SDK is only needed when servers are actually configured and
    connected — reading the config never requires it.
    """
    data = _read_config(path)
    section = data.get("mcp") or {}
    if not isinstance(section, dict):
        raise ValueError(f"config file {_config_path(path)}: mcp must be an object")
    return MCPConfig.from_dict(section.get("servers"))


def load_models_config(path: str | os.PathLike | None = None) -> dict[str, dict]:
    """Load named LLM profiles from the config file's ``models`` object.

    Returns a dict mapping profile names to their LLM settings dicts.
    Each profile is a partial set of DEFAULT_LLM keys (base_url, api_key,
    model, etc.); unset keys inherit the main ``llm`` settings when the
    profile is applied.  An empty dict when the file has no ``models``
    section or it is empty.
    """
    data = _read_config(path)
    section = data.get("models") or {}
    if not isinstance(section, dict):
        raise ValueError(f"config file {_config_path(path)}: models must be an object")
    profiles: dict[str, dict] = {}
    for name, val in section.items():
        if name.startswith("_"):
            continue
        if not isinstance(val, dict):
            raise ValueError(f"config file {_config_path(path)}: models.{name} must be an object")
        profiles[name] = val
    return profiles


def load_default_agent(path: str | os.PathLike | None = None) -> str | None:
    """Load the default agent name from the config file's ``default_agent`` key.

    Returns the agent name (str) when set, or None when unset (meaning
    use the built-in ``default`` agent, i.e. ``prompts/agent.md``).
    """
    data = _read_config(path)
    val = data.get("default_agent")
    if val is None:
        return None
    if not isinstance(val, str) or not val.strip():
        raise ValueError(
            f"config file {_config_path(path)}: default_agent must be a non-empty string"
        )
    return val.strip()


def mask_secret(value: str | None) -> str:
    return "****" if value else "(unset)"


def _match_context_window(model: str) -> int | None:
    """Match model name against CONTEXT_WINDOWS entries (substring match)."""
    lowered = model.lower()
    for pattern, size in CONTEXT_WINDOWS:
        if pattern.lower() in lowered:
            return size
    return None


def load_context_windows_config(
    path: str | os.PathLike | None = None,
) -> list[tuple[str, int]]:
    """Load per-model context-window overrides from the config file.

    Reads the ``context_windows`` object: a mapping of model names or
    substrings (matched in file order, first match wins) to token
    counts.  Keys starting with ``_`` are comments and skipped.  A
    missing file, missing section, or unreadable JSON yields ``[]``
    (callers fall back to the built-in table); a malformed section or
    non-integer size raises ValueError so config errors surface.
    """
    try:
        data = _read_config(path)
    except ValueError:
        return []
    section = data.get("context_windows") or {}
    if not isinstance(section, dict):
        raise ValueError(f"config file {_config_path(path)}: context_windows must be an object")
    entries: list[tuple[str, int]] = []
    for pattern, size in section.items():
        if pattern.startswith("_"):
            continue
        if isinstance(size, bool) or not isinstance(size, int):
            raise ValueError(
                f"config file {_config_path(path)}: context_windows.{pattern} must be an integer"
            )
        if size <= 0:
            raise ValueError(
                f"config file {_config_path(path)}: context_windows.{pattern} must be positive"
            )
        entries.append((pattern, size))
    return entries


def get_context_window_for_model(
    model: str,
    config_path: str | os.PathLike | None = None,
) -> int:
    """Get the context window for MODEL: config-file overrides, then
    the built-in table, then the default.

    Every lookup is a case-insensitive substring match, first match wins.

    Args:
        model: The model ID to look up (e.g. "deepseek-v4-flash")
        config_path: Optional path to the config file; defaults to the
            standard config location (config.json).

    Returns:
        The context window size as an integer.
    """
    lowered = model.lower()
    for pattern, size in load_context_windows_config(config_path):
        if pattern.lower() in lowered:
            return size
    matched = _match_context_window(model)
    if matched is not None:
        return matched
    return DEFAULT_CONTEXT_WINDOW
