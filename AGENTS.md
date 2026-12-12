# AGENTS.md

A terminal coding agent (mini-OpenCode) in Python. Python >= 3.11.

Runtime deps are deliberately minimal — `rich`, `httpx`, `certifi`, `prompt_toolkit`
(the README says "three" and omits `certifi`; `pyproject.toml` is authoritative).
`mcp` and `dev` are optional extras. Keep the core dependency list small.

## Commands

Everything runs from the repo-local `venv/` (already present; `make setup` recreates it).

```sh
make test                                  # pip install -e . + full suite
venv/bin/python -m unittest discover -t . -s tests -v
venv/bin/ruff check .                      # lint (covers tests/ and benchmarks/)
venv/bin/ruff format --check .             # formatting gate
venv/bin/pyright                           # type check
venv/bin/python -m coverage run -m unittest discover -t . -s tests && venv/bin/python -m coverage report
```

**`-t .` is mandatory** on `discover`. Without it, `tests/io` and `tests/mcp` are
imported as top-level `io` / `mcp` and shadow the stdlib and the MCP SDK —
you get `ModuleNotFoundError: No module named 'io.test_paths'; 'io' is not a package`.

Single module / single case (no `-t` — `unittest` rejects it outside `discover`):

```sh
venv/bin/python -m unittest tests.core.test_agent_fsm
venv/bin/python -m unittest tests.core.test_token_estimator.TestTokenizer.test_payload_tokens
venv/bin/python -m unittest discover -t . -s tests -k test_payload_tokens
```

## Gates that block CI

- `ruff check .` and `ruff format --check .` — line length 100, `select = E,F,I,B,UP,SIM`, `E501` ignored (formatter owns it).
- `pyright` — **`include = ["python_agent_harness"]` only. `tests/` is NOT type-checked.** A type error in a test file passes CI.
- Coverage `fail_under = 95` (90 on Windows), enforced by `coverage report` alone. New production code needs tests.
- Matrix: every job runs on Linux/macOS/Windows; the **test** job also spans Python 3.11/3.12/3.13
  (lint, typecheck, package and audit pin 3.12). Windows-only code paths are exercised in CI, so
  guard them with `sys.platform` checks rather than assuming POSIX.

## Architecture

`python_agent_harness/` — `tests/` mirrors its subpackage layout (`tests/core/`, `tests/tools/`, …),
though not file-for-file: a package's tests are grouped by concern, not by module.

| Package | Role |
|---|---|
| `core/` | FSM (`agent.py`), tool dispatch (`tool_runner.py`), messages (`models.py`), compaction, sub-agents |
| `entry/` | `cli.py` (argparse: `run`/`headless`/`serve`/`config`), `controller.py`, `view.py` (View Protocol), `headless.py`, `server.py` |
| `session/` | `session.py` (the model), `config.py` (all defaults + loaders), `hooks.py`, `commands.py` |
| `tools/` | One module per tool + `base.py` (Tool ABC, Registry, ToolContext) |
| `tui/` | Rich rendering, prompt_toolkit input, mouse, stdin watch |
| `llm/` | `client.py` — `LLMClient` Protocol + OpenAI-compatible `Client` |
| `prompts/` | Markdown prompt assets shipped as package data, plus `core.py` assembly |
| `io/`, `mcp/` | Paths/image loading/persistence; optional MCP client |

### The FSM (`core/agent.py`)

`WAIT -> TOOL -> TRET -> WAIT`, with `SUPERVISE -> WAIT|DONE`, and `ERRS`/`ABRT` terminal.
Routing lives in the `TRANSITIONS` table of predicates over `self.info` — add a state by
adding a table entry, not by editing the driver loop.

Invariants that must not break (pinned by `tests/test_invariants.py`):

- Every tool call gets **exactly one** terminal result. No orphans, no duplicates.
- Results are **delivered in model-emitted order**, regardless of execution order.
- A cancelled run never mutates shared session state; `salvage_messages()` truncates to the
  last complete tool round so the next turn never sees a dangling tool call.
- Terminal states have no outgoing transition.

### Tool contract (`tools/base.py`)

Subclass `Tool`, set `name`, `description`, `parameters` (JSON schema), `instructions`
(injected into the system prompt), and implement `run(args, ctx) -> str | PendingToolResult`.
Register in `default_registry()` in `tools/__init__.py`.

- `is_readonly = True` (only `Read`, `Glob`, `Grep`, `Skill`) means the runner may dispatch the
  whole round concurrently. Do not set it on anything with side effects.
- Return `PendingToolResult` for async work (`Bash`, `Agent`, MCP tools): spawn, return the
  handle, call `deliver()` later. First delivery wins.
- `run` may raise — `Registry.execute` converts it to an error string. Never let a tool crash the loop.
- Platform variants (`edit_mac`/`edit_win`, `glob_mac`/`glob_win`, `grep_mac`/`grep_win`,
  `bash_win`) register under the **same tool name**; callers stay platform-independent.
- `ToolContext` proxies to a `ToolRuntime` Protocol. Test doubles implement every member and
  assert conformance with `x: ToolRuntime = FakeThing()`.

### Other contracts

- `LLMClient` (`llm/client.py`) is a Protocol. Test doubles must satisfy it — see the
  `_fake_client_is_llm_client: LLMClient = FakeClient([])` static assertion in
  `tests/support/agent_test_utils.py`. A signature change to `Client` surfaces there.
- `View` (`entry/view.py`) is a structural Protocol (`on_delta`/`on_notify`/`on_log`/
  `confirm`/`ask`/`run`); the TUI and headless are both views. A view wraps the `Session` in a
  `Controller` and talks only to that — no view file references `self.session`.
- Sub-agents get their **own** system prompt (`prompts/subagent.md`) and never inherit the parent's
  context or task-completion rules. `SUBAGENT_EXCLUDED_TOOLS` (`Agent`, `Question`, `PlanExit`,
  `TodoWrite`) is enforced twice: filtered from the spec list and refused in the runner.
- Plan mode blocks `Write`/`Edit`/`Bash` and every `mcp__*` tool except the per-session plan file.

## Testing conventions

- **`unittest`, not pytest.** No pytest config, no `conftest.py`, no pytest fixtures — plain
  `TestCase` classes with `setUp`/`tearDown` (18 files use them; none use `setUpClass`).
  A stray `.pytest_cache/` is leftover, not a signal.
- `tests/__init__.py` is load-bearing: it points `PYTHON_AGENT_HARNESS_CONFIG` at a
  nonexistent path and redirects `TMPDIR` to a throwaway dir, so the suite never reads the
  developer's real config/API key or deletes their spool files.
- Import `tests.support.session_sandbox` and `tests.support.plan_cleanup` **for side effects**
  (`# noqa: F401,E402`) in any module that builds a `Session` or can create a plan file.
  They redirect `SESSION_DIR` and clean up `/tmp/python-agent-plans-*`.
- `tests/support/` holds shared doubles, not tests (no `test_` prefix, so discovery skips it):
  `FakeClient`/`RecordingSession` (scripted responses), `fake_openai_server` (real HTTP,
  streaming/retry/status-queue), `fake_mcp_server` (raw JSON-RPC over stdio, no SDK needed),
  `tui_test_utils.make_tui()`.
- Most test modules start with `sys.path.insert(0, str(Path(__file__).resolve().parents[2]))`
  so a direct `-m unittest tests.x.y` invocation works. Keep that line.
- Platform-specific tests use `@unittest.skipUnless`/`skipIf` on `sys.platform`, `os.name`,
  or `shutil.which(...)`. `tests.support.symlink_or_skip` handles Windows symlink privileges.
- `tests/test_invariants.py` (seeded randomized property tests) and `tests/test_scenarios.py`
  (end-to-end FSM scenarios) are the cross-cutting suites — extend them when changing the loop.
  `tests/core/test_tool_rounds.py` is the suite for dispatch semantics: it asserts execution
  order, peak concurrency (`max_active`), the `MAX_PARALLEL_READONLY` cap, and delivery order.
- MCP integration tests skip when the `mcp` extra is absent (`HAS_MCP_SDK`); the unit tests
  never need the SDK.

## Conventions

- **Docstrings are dense and explain *why*.** This repo deliberately documents rejected
  alternatives, platform quirks, and invariants in module/function docstrings. Match that
  style — a terse one-liner where the surrounding code has a paragraph of rationale is the
  outlier here.
- `from __future__ import annotations` at the top of nearly every module (59 of 67 in the package).
- `pyproject.toml` `[tool.ruff]` is the single source of formatting truth; there is no
  `.editorconfig` or pre-commit config.
- **Version lives in two places** and must be bumped together: `pyproject.toml` `version` and
  `python_agent_harness/__init__.py` `__version__`.
- Prompt assets are **package data**. Adding a new subdirectory under `prompts/` requires a
  matching entry in `[tool.setuptools.package-data]` or it will be missing from the wheel
  (CI's `package` job asserts `prompts/agent.md` ships).
- Config precedence: code defaults < config file < `OPENAI_*` / `OPENAI_SUBAGENT_*` env vars.
  `--config PATH` or `PYTHON_AGENT_HARNESS_CONFIG` selects the file.
- `Bash` and hooks run through a scrubbed environment: names matching
  `BASH_ENV_SECRET_PATTERNS` are stripped unless listed in `bash.env_passthrough`. Never
  widen this casually — `printenv` would otherwise leak keys into the model's context.
- Oversized tool output is spilled to a temp file (`filesystem._spool`) with a preview, never
  silently truncated. `MAX_OUTPUT_CHARS = 20_000`, `READ_SIZE_LIMIT = 400 KB`.

## Windows

Native Windows is supported **through Git Bash only** — PowerShell and cmd.exe are not
supported shells (`tools/bash_win.py`: "Git Bash only (no PowerShell/cmd fallback)"; hooks report
`GIT_BASH_REQUIRED` when it is missing). MSYS paths (`/d/workspace`) are translated to
`D:/workspace` by `io/paths.msys_to_native`. Windows has no GNU `patch`, no `tree`, and no
compatible `find`, hence the `*_win` tool variants and the pure-Python diff applier in
`tools/diffapply.py` (`EditWin` subclasses `EditMac` to reuse it).

## Not covered by CI

`benchmarks/swe-bench-lite/` is linted by ruff but not type-checked or tested; it needs Docker
and runs locally. `docs/serve-protocol.md` is the wire spec for `serve` mode — update it when
changing `entry/server.py` message shapes. The wire version constant is `PROTOCOL_VERSION` in
`entry/headless.py` (not `server.py`); bump it when a change is not backward compatible.
