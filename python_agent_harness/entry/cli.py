"""CLI entry points: interactive TUI session and configuration.

Commands:
  run                      interactive TUI agent session (default)
  headless [prompt]        non-interactive: submit one prompt, print the result
                           (--json emits the run as JSON lines instead)
  serve                    resident JSONL server over stdin/stdout: submit
                           runs repeatedly, answer mid-run questions, cancel
  config [--init]          show effective LLM config / write a template file

Custom commands (prompts/commands/*.md, or paths.command_paths) — like init, review,
sessions, restore and summary/explain — are TUI slash commands only;
they are NOT registered as CLI subcommands.

Configuration (LLM etc.) is read from a JSON file, by default
from the OS config directory; see `config --init`.
"""

from __future__ import annotations

import argparse
import contextlib
import os
import sys

from ..io.paths import msys_to_native, store_redirected_path
from ..llm.client import Client
from ..prompts import RESERVED_AGENT_NAME
from ..session import config
from ..session.session import Session
from ..tools import default_registry


def make_session(
    project_dir: str,
    config_path: str | None = None,
    model: str | None = None,
    stream: bool | None = None,
) -> Session:
    """Create a Session from config file + env (no env required).

    The system prompt defaults to the ported main-agent prompt
    (config.DEFAULT_AGENT_PROMPT_FILE); the sub-agent prompt always
    defaults to config.DEFAULT_SUBAGENT_PROMPT_FILE.  Either default
    falls back to no system prompt if its file is unavailable.
    """
    settings = config.load_llm_config(config_path)
    paths = config.load_paths_config(config_path)
    mcp_config = config.load_mcp_config(config_path)
    # validated before anything is built: an invalid hooks section stops
    # startup (a configured guard must never be silently dropped)
    hook_specs = config.load_hooks(config_path)
    model = model or settings["model"]
    # resolve sub-agent overrides against the EFFECTIVE main settings, so
    # a CLI/caller model override is inherited when subagent_llm leaves
    # model unset
    settings["model"] = model
    # Overrides only, never resolved values: a per-request option must
    # stay "unset = inherit the main value at use time".  A value pinned
    # here would keep a later /model switch sending the previous model's
    # reasoning_effort, which the new backend rejects.
    subagent_overrides = config.load_subagent_overrides(config_path)
    subagent_settings = dict(settings)
    subagent_settings.update(subagent_overrides)
    client = Client(
        base_url=settings["base_url"],
        api_key=settings["api_key"],
        model=model,
        timeout=settings["timeout"],
        config_path=config_path,
    )
    # A separate client only when a different LLM is configured (mirrors
    # gptel-agent-harness-subagent-model); otherwise it shares the main one.
    subagent_client = None
    if any(
        subagent_settings[k] != settings[k] for k in ("base_url", "api_key", "model", "timeout")
    ):
        subagent_client = Client(
            base_url=subagent_settings["base_url"],
            api_key=subagent_settings["api_key"],
            model=subagent_settings["model"],
            timeout=subagent_settings["timeout"],
            config_path=config_path,
        )
        # keep every request of this session (main + sub-agents) in the
        # same LLM log file — the TUI advertises the main client's log
        # path, and a separate sub-agent log would fragment debugging
        subagent_client.log_path = client.log_path
    from ..prompts import assemble_agent_prompt, load_agent_prompt
    from ..session.session import find_skill_dirs

    abs_project = os.path.abspath(os.path.expanduser(msys_to_native(project_dir)))
    skill_dirs = find_skill_dirs(abs_project, paths.get("skill_paths"))
    registry = default_registry()
    tool_instructions = registry.tool_instructions()
    system_prompt = assemble_agent_prompt(
        abs_project,
        load_agent_prompt(
            config.DEFAULT_AGENT_PROMPT_FILE,
            skill_dirs=skill_dirs,
            tool_instructions=tool_instructions,
        ),
        context_paths=paths.get("context_paths"),
    )
    # Sub-agents get ONLY their own prompt: no parent project context, no
    # task-completion rules, and no tools they cannot use.
    subagent_system_prompt = load_agent_prompt(
        config.DEFAULT_SUBAGENT_PROMPT_FILE,
        skill_dirs=skill_dirs,
        tool_instructions=tool_instructions,
        excluded_tools=config.SUBAGENT_EXCLUDED_TOOLS,
    )
    # The CLI --no-stream flag wins over the config file for the whole
    # session, sub-agents included.
    effective_stream = settings["stream"] if stream is None else stream
    model_profiles = config.load_models_config(config_path)
    default_agent = config.load_default_agent(config_path)
    # Base settings for /model switching: a profile's unset keys inherit
    # these rather than values drifted by earlier switches.
    llm_settings = dict(settings)
    llm_settings["stream"] = effective_stream
    session = Session(
        project_dir=abs_project,
        client=client,
        model=model,
        system_prompt=system_prompt,
        subagent_system_prompt=subagent_system_prompt,
        temperature=settings["temperature"],
        max_tokens=settings["max_tokens"],
        reasoning_effort=settings["reasoning_effort"],
        stream=effective_stream,
        supports_image_input=settings["supports_image_input"],
        reasoning_replay=settings["reasoning_replay"],
        subagent_client=subagent_client,
        subagent_temperature=subagent_overrides.get("temperature"),
        subagent_max_tokens=subagent_overrides.get("max_tokens"),
        subagent_reasoning_effort=subagent_overrides.get("reasoning_effort"),
        subagent_stream=(
            effective_stream if stream is not None else subagent_overrides.get("stream")
        ),
        subagent_supports_image_input=subagent_overrides.get("supports_image_input"),
        subagent_reasoning_replay=subagent_overrides.get("reasoning_replay"),
        registry=registry,
        context_paths=paths.get("context_paths"),
        skill_paths=paths.get("skill_paths"),
        agent_paths=paths.get("agent_paths"),
        command_paths=paths.get("command_paths"),
        mcp=mcp_config,
        model_profiles=model_profiles,
        default_agent=default_agent,
        llm_settings=llm_settings,
        config_path=config_path,
    )
    session.install_hooks(hook_specs)
    session.startup_warnings.extend(config.legacy_paths_warnings(config_path))
    if default_agent and default_agent != RESERVED_AGENT_NAME:
        ok, msg = session.switch_agent(default_agent)
        if not ok:
            # A typo'd/missing default_agent must not silently start the
            # session with the built-in prompt — record the config error
            # so the TUI can surface it (see Tui.run).
            session.startup_warnings.append(f"default_agent: {msg}")
    return session


def make_session_with_mcp(
    project_dir: str,
    config_path: str | None = None,
    model: str | None = None,
    stream: bool | None = None,
) -> Session:
    """Create a Session and connect its configured MCP servers.

    Wraps ``make_session``: the session's MCP servers are connected and
    their tools registered before the session is returned (discovery
    happens once, at session start).  Per-server failures are recorded
    as startup warnings (rendered by the TUI banner) and never prevent
    the session from running — the agent keeps working with the
    built-in tools.
    """
    session = make_session(project_dir, config_path=config_path, model=model, stream=stream)
    for server, err in session.connect_mcp():
        session.startup_warnings.append(f"MCP [{server}]: {err}")
    return session


def cmd_run(args: argparse.Namespace) -> int:
    project_dir = getattr(args, "project", None) or os.getcwd()
    session = make_session_with_mcp(
        project_dir,
        config_path=args.config,
        stream=False if getattr(args, "no_stream", False) else None,
    )
    try:
        from ..tui import Tui

        Tui(session).run()
        return 0
    finally:
        session.close()


def _resolve_budgets(
    args: argparse.Namespace, cfg_limits: tuple[int | None, float | None]
) -> tuple[int | None, float | None]:
    """Resolve ``(max_rounds, timeout)`` for an unattended run.

    Precedence: an explicit CLI flag wins over the config file's
    section default, which wins over unlimited.  A flag of 0/negative
    is an explicit "disable", so it overrides a configured budget
    rather than falling back to it.  Shared by ``headless`` and
    ``serve``, whose budget flags are identical.
    """
    cfg_max_rounds, cfg_timeout = cfg_limits
    max_rounds = getattr(args, "max_rounds", None)
    if max_rounds is None:
        max_rounds = cfg_max_rounds
    elif max_rounds <= 0:
        max_rounds = None
    timeout = getattr(args, "timeout", None)
    if timeout is None:
        timeout = cfg_timeout
    elif timeout <= 0:
        timeout = None
    return max_rounds, timeout


def cmd_headless(args: argparse.Namespace) -> int:
    project_dir = getattr(args, "project", None) or os.getcwd()
    session = make_session_with_mcp(
        project_dir,
        config_path=args.config,
        stream=False if getattr(args, "no_stream", False) else None,
    )
    try:
        from .headless import run_headless, run_headless_jsonl

        prompt = getattr(args, "prompt", None)
        if prompt is None:
            prompt = sys.stdin.read()
        runner = run_headless_jsonl if getattr(args, "json", False) else run_headless
        max_rounds, timeout = _resolve_budgets(args, config.load_headless_limits(args.config))
        return runner(
            session,
            prompt,
            restore=getattr(args, "restore", None),
            model=getattr(args, "model", None),
            run_id=getattr(args, "run_id", None),
            max_rounds=max_rounds,
            timeout=timeout,
        )
    finally:
        session.close()


def cmd_serve(args: argparse.Namespace) -> int:
    project_dir = getattr(args, "project", None) or os.getcwd()
    session = make_session_with_mcp(
        project_dir,
        config_path=args.config,
        stream=False if getattr(args, "no_stream", False) else None,
    )
    try:
        from .server import run_serve

        max_rounds, timeout = _resolve_budgets(args, config.load_serve_limits(args.config))
        return run_serve(
            session,
            answer_timeout=float(getattr(args, "answer_timeout", 0.0) or 0.0),
            max_rounds=max_rounds,
            timeout=timeout,
        )
    finally:
        session.close()


def _print_store_location(path: os.PathLike[str]) -> None:
    """Point a Microsoft Store Python user at the file Explorer can open."""
    real = store_redirected_path(path)
    if real is not None:
        print(f"  (Microsoft Store Python: Windows stores this file at {real})")


def cmd_config(args: argparse.Namespace) -> int:
    path = config._config_path(args.path or getattr(args, "config", None))
    if args.init:
        # 0o700 dir / 0o600 file: the config holds the API key, so it must
        # not be group/world-readable (mode applies to a NEW leaf dir only;
        # an existing directory keeps its permissions).
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        template = config.render_config_template(path)
        try:
            # O_EXCL: create-only, atomically -- no exists()/write race, and
            # a pre-planted symlink at PATH is refused instead of followed.
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            print(f"config already exists: {path} (delete it first to overwrite)")
            _print_store_location(path)
            return 1
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(template)
        print(f"wrote config template: {path}")
        _print_store_location(path)
        return 0
    settings = config.load_llm_config(path)
    subagent_settings = config.load_subagent_llm_config(path, main=settings)
    paths = config.load_paths_config(path)
    mcp_config = config.load_mcp_config(path)
    print(f"config file: {path}")
    _print_store_location(path)
    if not path.exists():
        print("(file does not exist yet — run `python-agent-harness config --init` to create it)")
    for key in ("base_url", "model"):
        print(f"{key}: {settings[key]}")
    print(f"api_key: {config.mask_secret(settings['api_key'])}")
    print(f"temperature: {settings['temperature']}")
    print(f"max_tokens: {settings['max_tokens']}")
    print(f"reasoning_effort: {settings['reasoning_effort']}")
    print(f"stream: {settings['stream']}")
    print(f"supports_image_input: {settings['supports_image_input']}")
    print(f"reasoning_replay: {settings['reasoning_replay']}")
    print(f"timeout: {settings['timeout']}")
    for key, unset in (
        ("context_paths", "(default: <project>/contexts)"),
        ("skill_paths", "(default: <project>/skills)"),
        ("agent_paths", "(unset: bundled prompts/agents only)"),
        ("command_paths", "(unset: bundled prompts/commands only)"),
    ):
        dirs = paths[key]
        print(f"{key}: {', '.join(dirs) if dirs else unset}")
    for warning in config.legacy_paths_warnings(path):
        print(f"warning: {warning}")
    if mcp_config.servers:
        for name, server in mcp_config.servers.items():
            status = "enabled" if server.enabled else "disabled"
            target = (
                f"command={server.command} {' '.join(server.args)}"
                if server.transport == "stdio"
                else f"url={server.url}"
            )
            print(
                f"mcp server {name}: {status}, transport={server.transport}, "
                f"{target}, parallel={server.parallel}"
            )
    else:
        print('mcp: (none configured — add an "mcp" section to the config file)')
    try:
        hooks = config.load_hooks(path)
    except ValueError as e:
        print(f"hooks: INVALID — {e}")
    else:
        if hooks:
            print("hooks:")
            for h in hooks:
                matcher = f" [{h.matcher.pattern}]" if h.matcher else ""
                flags = ", fail_closed" if h.fail_closed else ""
                print(f"  {h.event}{matcher}: {h.command} (timeout={h.timeout:g}s{flags})")
        else:
            print('hooks: (none configured — add a "hooks" section to the config file)')
    print(
        "subagent_llm: (inherits main)"
        if subagent_settings == settings
        else f"subagent_llm: model={subagent_settings['model']} "
        f"base_url={subagent_settings['base_url']} "
        f"api_key={config.mask_secret(subagent_settings['api_key'])} "
        f"temperature={subagent_settings['temperature']} "
        f"max_tokens={subagent_settings['max_tokens']} "
        f"reasoning_effort={subagent_settings['reasoning_effort']} "
        f"stream={subagent_settings['stream']} "
        f"supports_image_input={subagent_settings['supports_image_input']} "
        f"reasoning_replay={subagent_settings['reasoning_replay']} "
        f"timeout={subagent_settings['timeout']}"
    )
    model_profiles = config.load_models_config(path)
    if model_profiles:
        print("models:")
        for name, profile in sorted(model_profiles.items()):
            model_name = profile.get("model", "(inherited)")
            base_url = profile.get("base_url", "(inherited)")
            print(f"  {name}: model={model_name}, base_url={base_url}")
    else:
        print("models: (none configured — add a 'models' section to use /model)")
    context_windows = config.load_context_windows_config(path)
    if context_windows:
        print("context_windows:")
        for pattern, size in context_windows:
            print(f"  {pattern}: {size}")
    else:
        print("context_windows: (none configured — built-in table in config.py applies)")
    default_agent = config.load_default_agent(path)
    print(f"default_agent: {default_agent or '(default: agent.md)'}")
    print(f"supervision.max_nudges: {config.load_max_nudges(path)}")
    print(f"compaction.keep_prompts: {config.load_compaction_keep_prompts(path)}")
    max_rounds, timeout = config.load_headless_limits(path)
    if max_rounds is None and timeout is None:
        print(
            "headless: (unlimited — set headless.max_rounds/timeout or use --max-rounds/--timeout)"
        )
    else:
        print(
            f"headless: max_rounds={max_rounds or '(unlimited)'}, timeout={timeout or '(unlimited)'}s"
        )
    serve_rounds, serve_timeout = config.load_serve_limits(path)
    if serve_rounds is None and serve_timeout is None:
        print("serve: (unlimited — set serve.max_rounds/timeout or use --max-rounds/--timeout)")
    else:
        print(
            f"serve: max_rounds={serve_rounds or '(unlimited)'}, "
            f"timeout={serve_timeout or '(unlimited)'}s (per run)"
        )
    return 0


def _add_config_arg(parser: argparse.ArgumentParser, suppress: bool = False) -> None:
    parser.add_argument(
        "--config",
        metavar="PATH",
        default=argparse.SUPPRESS if suppress else None,
        help="path to config.json (default: OS config dir / python-agent-harness / config.json)",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python-agent-harness",
        description="Python agent execution harness (gptel-agent-harness port)",
    )
    _add_config_arg(parser)
    sub = parser.add_subparsers(dest="command")

    p_run = sub.add_parser("run", help="interactive TUI agent session")
    _add_config_arg(p_run, suppress=True)
    p_run.add_argument(
        "--no-stream",
        action="store_true",
        help="disable streaming (one-shot responses; overrides config file)",
    )
    p_run.add_argument(
        "--project",
        metavar="DIR",
        help="project directory (default: cwd)",
    )

    p_headless = sub.add_parser(
        "headless",
        help="run without the TUI: submit one prompt and print the result",
    )
    _add_config_arg(p_headless, suppress=True)
    p_headless.add_argument(
        "--no-stream",
        action="store_true",
        help="disable streaming (one-shot responses; overrides config file)",
    )
    p_headless.add_argument(
        "prompt",
        nargs="?",
        help="prompt to run (default: read from stdin)",
    )
    p_headless.add_argument(
        "--project",
        metavar="DIR",
        help="project directory (default: cwd)",
    )
    p_headless.add_argument(
        "--restore",
        metavar="SPEC",
        nargs="?",
        const="",
        help="continue a saved session: file path, title substring, or "
        "the most recent (default with no SPEC)",
    )
    p_headless.add_argument(
        "--model",
        metavar="NAME",
        help="model to use: a profile from the 'models' config section, "
        "or a raw model name on the configured endpoint",
    )
    p_headless.add_argument(
        "--json",
        action="store_true",
        help="emit the run as JSON lines on stdout (start/delta/notify/log/"
        "result events) for programmatic driving; diagnostics stay on stderr",
    )
    p_headless.add_argument(
        "--run-id",
        metavar="ID",
        default=None,
        help="correlation id echoed on every --json line (e.g. the controller's exec id)",
    )
    p_headless.add_argument(
        "--max-rounds",
        metavar="N",
        type=int,
        default=None,
        help="cap the run at N LLM rounds (unattended budget; default: config "
        "headless.max_rounds, else unlimited)",
    )
    p_headless.add_argument(
        "--timeout",
        metavar="SECONDS",
        type=float,
        default=None,
        help="wall-clock limit for the run in seconds (unattended budget; "
        "default: config headless.timeout, else unlimited)",
    )

    p_config = sub.add_parser("config", help="show effective LLM config or write a template file")
    p_config.add_argument("--init", action="store_true", help="write a config template")
    p_config.add_argument(
        "--path",
        "--config",
        dest="path",
        metavar="PATH",
        help="config file path",
    )
    p_config.set_defaults(func=cmd_config)

    p_serve = sub.add_parser(
        "serve",
        help="resident JSONL server: multiple runs per process, mid-run Q&A",
    )
    _add_config_arg(p_serve, suppress=True)
    p_serve.add_argument(
        "--no-stream",
        action="store_true",
        help="disable streaming (one-shot responses; overrides config file)",
    )
    p_serve.add_argument(
        "--project",
        metavar="DIR",
        help="project directory (default: cwd)",
    )
    p_serve.add_argument(
        "--answer-timeout",
        metavar="SECONDS",
        type=float,
        default=0.0,
        help="give up waiting for a host answer after N seconds (0 = wait "
        'forever, the default; the host can answer via {"op": "answer"})',
    )
    p_serve.add_argument(
        "--max-rounds",
        metavar="N",
        type=int,
        default=None,
        help="cap EACH run at N LLM rounds (per-submit budget, not a "
        "process cap; default: config serve.max_rounds, else unlimited)",
    )
    p_serve.add_argument(
        "--timeout",
        metavar="SECONDS",
        type=float,
        default=None,
        help="wall-clock limit for EACH run in seconds (per-submit budget, "
        "cooperative — checked between rounds, does not interrupt a run "
        "blocked on a mid-run question; default: config serve.timeout, else "
        "unlimited)",
    )
    return parser


def _utf8_stdio() -> None:
    """Switch the std streams to UTF-8 on Windows.

    A redirected stream there uses the ANSI code page (cp1252, ...), so
    headless/serve -- which write JSON with ``ensure_ascii=False`` to a
    pipe by design -- hit UnicodeEncodeError on the first non-cp1252
    character.  A console stream is already UTF-8 and left alone, as
    are POSIX platforms, so behaviour there is unchanged.
    """
    if sys.platform != "win32":
        return
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None or (stream.encoding or "").lower() in ("utf-8", "utf8"):
            continue
        # keep each stream's error handler (stderr: backslashreplace);
        # reconfigure would otherwise reset it to strict
        with contextlib.suppress(ValueError, OSError):  # e.g. stdin already read
            reconfigure(encoding="utf-8", errors=stream.errors)


def main(argv: list[str] | None = None) -> int:
    _utf8_stdio()
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command in (None, "run"):
        return cmd_run(args)
    if args.command == "headless":
        return cmd_headless(args)
    if args.command == "serve":
        return cmd_serve(args)
    if args.command == "config":
        return cmd_config(args)
    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
