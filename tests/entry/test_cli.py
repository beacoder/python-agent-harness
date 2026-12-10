"""Tests for cli.make_session's default agent-prompt wiring."""

from __future__ import annotations

import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root

from python_agent_harness.entry import cli
from python_agent_harness.io.paths import msys_to_native
from python_agent_harness.session import config
from tests.support import (
    plan_cleanup,  # noqa: F401,E402  (side-effect: auto-remove /tmp plan dirs)
    session_sandbox,  # noqa: F401,E402  (side-effect: redirect SESSION_DIR)
)


class TestMakeSessionPromptDefaults(unittest.TestCase):
    ENV_KEYS = [
        "OPENAI_BASE_URL",
        "OPENAI_API_KEY",
        "OPENAI_MODEL",
        "OPENAI_SUBAGENT_BASE_URL",
        "OPENAI_SUBAGENT_API_KEY",
        "OPENAI_SUBAGENT_MODEL",
    ]

    def setUp(self):
        self._saved_env = {k: os.environ.get(k) for k in self.ENV_KEYS}
        for k in self.ENV_KEYS:
            os.environ.pop(k, None)
        self._tmp = tempfile.TemporaryDirectory()
        self._cfg_dir = tempfile.TemporaryDirectory()
        # point config file resolution at an empty dir so no real
        # api key / base_url leaks into these tests
        self._config_path = str(Path(self._cfg_dir.name) / "config.toml")

    def tearDown(self):
        self._tmp.cleanup()
        self._cfg_dir.cleanup()
        for k, v in self._saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def test_defaults_to_main_agent_prompt_when_system_not_given(self):
        session = cli.make_session(self._tmp.name, config_path=self._config_path)
        try:
            from python_agent_harness.tools import default_registry

            ti = default_registry().tool_instructions()
            main = _load(
                config.DEFAULT_AGENT_PROMPT_FILE,
                project_dir=self._tmp.name,
                tool_instructions=ti,
            )
            self.assertIn(main, session.system_prompt)  # agent prompt present
            self.assertIn("Task Completion Rules", session.system_prompt)  # rules injected
            self.assertLess(  # rules are the last context piece, before the prompt
                session.system_prompt.index("Task Completion Rules"),
                session.system_prompt.index(main[:20]),
            )
        finally:
            session.close()

    def test_legacy_paths_key_becomes_startup_warning(self):
        """A pre-rename paths key is surfaced in the TUI banner, not dropped silently."""
        Path(self._config_path).write_text(
            '{"paths": {"skill_path": "/somewhere"}}', encoding="utf-8"
        )
        session = cli.make_session(self._tmp.name, config_path=self._config_path)
        try:
            self.assertTrue(
                any("paths.skill_path" in w for w in session.startup_warnings),
                session.startup_warnings,
            )
        finally:
            session.close()

    def test_subagent_prompt_always_loaded(self):
        """Sub-agents get ONLY their own system prompt — no parent
        context and no task-completion rules."""
        session = cli.make_session(
            self._tmp.name,
            config_path=self._config_path,
        )
        try:
            from python_agent_harness.tools import default_registry

            ti = default_registry().tool_instructions()
            expected = _load(
                config.DEFAULT_SUBAGENT_PROMPT_FILE,
                project_dir=self._tmp.name,
                tool_instructions=ti,
                excluded_tools=config.SUBAGENT_EXCLUDED_TOOLS,
            )
            self.assertEqual(session.subagent_system_prompt, expected)
            self.assertNotIn("Task Completion Rules", session.subagent_system_prompt)
            self.assertNotIn("Request context:", session.subagent_system_prompt)
        finally:
            session.close()

    def test_main_and_subagent_prompts_differ(self):
        session = cli.make_session(self._tmp.name, config_path=self._config_path)
        try:
            self.assertIsNotNone(session.system_prompt)
            self.assertIsNotNone(session.subagent_system_prompt)
            self.assertNotEqual(session.system_prompt, session.subagent_system_prompt)
        finally:
            session.close()

    def test_context_dir_files_prepended_to_system_prompt(self):
        """Files in a contexts/ dir are prepended to system_prompt."""
        import unittest.mock as mock

        ctx_dir = Path(self._tmp.name) / "contexts"
        ctx_dir.mkdir()
        (ctx_dir / "notes.md").write_text("# My Notes\nHello world\n", encoding="utf-8")
        with mock.patch(
            "python_agent_harness.session.session.find_context_dirs",
            return_value=[str(ctx_dir)],
        ):
            session = cli.make_session(self._tmp.name, config_path=self._config_path)
        try:
            self.assertIn("Request context:", session.system_prompt)
            self.assertIn("In file `", session.system_prompt)
            self.assertIn("# My Notes", session.system_prompt)
            self.assertIn("Hello world", session.system_prompt)
        finally:
            session.close()

    def test_no_context_dir_no_prefix(self):
        """Without a contexts/ dir, system_prompt has no context prefix."""
        import unittest.mock as mock

        with mock.patch(
            "python_agent_harness.session.session.find_context_dirs",
            return_value=[],
        ):
            session = cli.make_session(self._tmp.name, config_path=self._config_path)
        try:
            self.assertNotIn("Request context:", session.system_prompt)
        finally:
            session.close()

    def test_stream_defaults_true(self):
        """Streaming is the default unless the config file says otherwise."""
        session = cli.make_session(self._tmp.name, config_path=self._config_path)
        try:
            self.assertIs(session.stream, True)
        finally:
            session.close()

    def test_stream_false_from_config_file(self):
        """A config file with stream=false must reach the session."""
        cfg_path = Path(self._cfg_dir.name) / "config.toml"
        cfg_path.write_text('{"llm": {"stream": false}}', encoding="utf-8")
        session = cli.make_session(self._tmp.name, config_path=str(cfg_path))
        try:
            self.assertIs(session.stream, False)
        finally:
            session.close()

    def test_stream_param_overrides_config_file(self):
        """make_session's stream kwarg (--no-stream) beats the config file."""
        cfg_path = Path(self._cfg_dir.name) / "config.toml"
        cfg_path.write_text('{"llm": {"stream": true}}', encoding="utf-8")
        session = cli.make_session(self._tmp.name, config_path=str(cfg_path), stream=False)
        try:
            self.assertIs(session.stream, False)
        finally:
            session.close()

    def test_no_stream_flag_applies_to_subagents_too(self):
        """--no-stream is a session-wide flag: it must beat an explicit
        subagent_llm.stream config as well, mirroring the main agent's
        precedence (CLI flag > config file)."""
        cfg_path = Path(self._cfg_dir.name) / "config.toml"
        cfg_path.write_text(
            '{"llm": {"stream": true}, "subagent_llm": {"model": "sub-m", "stream": true}}',
            encoding="utf-8",
        )
        session = cli.make_session(self._tmp.name, config_path=str(cfg_path), stream=False)
        try:
            self.assertIs(session.stream, False)
            self.assertIs(session.subagent_stream, False)
        finally:
            session.close()

    def test_subagent_stream_inherits_main_without_cli_flag(self):
        """Without --no-stream, an unset subagent_llm.stream inherits the
        main config value."""
        cfg_path = Path(self._cfg_dir.name) / "config.toml"
        cfg_path.write_text(
            '{"llm": {"stream": false}, "subagent_llm": {"model": "sub-m"}}',
            encoding="utf-8",
        )
        session = cli.make_session(self._tmp.name, config_path=str(cfg_path))
        try:
            self.assertIs(session.stream, False)
            self.assertIs(session.subagent_stream, False)
        finally:
            session.close()

    def test_subagent_llm_inherits_main_client_by_default(self):
        """Without subagent_llm overrides, the sub-agent shares the
        main client (mirrors gptel-agent-harness: nil model overrides
        inherit the main agent's)."""
        session = cli.make_session(self._tmp.name, config_path=self._config_path)
        try:
            self.assertIs(session.subagent_client, session.client)
            self.assertIs(session.subagent_temperature, session.temperature)
            self.assertIs(session.subagent_max_tokens, session.max_tokens)
            self.assertIs(session.subagent_reasoning_effort, session.reasoning_effort)
            self.assertIs(session.subagent_stream, session.stream)
            self.assertIs(session.subagent_reasoning_replay, session.reasoning_replay)
        finally:
            session.close()

    def test_subagent_llm_separate_client_from_config_file(self):
        """A subagent_llm block with a different model/base_url creates
        a dedicated sub-agent client; unset per-request options inherit
        the main settings."""
        cfg_path = Path(self._cfg_dir.name) / "config.toml"
        cfg_path.write_text(
            '{"llm": {"base_url": "https://main.example/v1",'
            ' "api_key": "sk-main", "model": "main-model",'
            ' "reasoning_effort": "high", "reasoning_replay": true},'
            ' "subagent_llm": {"base_url": "https://sub.example/v1",'
            ' "api_key": "sk-sub", "model": "cheap-model"}}',
            encoding="utf-8",
        )
        session = cli.make_session(self._tmp.name, config_path=str(cfg_path))
        try:
            self.assertIsNot(session.subagent_client, session.client)
            self.assertEqual(session.client.model, "main-model")
            self.assertEqual(session.client.base_url, "https://main.example/v1")
            self.assertEqual(session.subagent_client.model, "cheap-model")
            self.assertEqual(session.subagent_client.base_url, "https://sub.example/v1")
            self.assertEqual(session.subagent_client.api_key, "sk-sub")
            # per-request options unset in subagent_llm inherit main
            self.assertEqual(session.subagent_reasoning_effort, "high")
            self.assertIs(session.subagent_reasoning_replay, True)
            self.assertIs(session.subagent_stream, session.stream)
        finally:
            session.close()

    def test_subagent_llm_env_override(self):
        """OPENAI_SUBAGENT_* env vars win over the config file for the
        sub-agent LLM."""
        import unittest.mock as mock

        cfg_path = Path(self._cfg_dir.name) / "config.toml"
        cfg_path.write_text(
            '{"llm": {"model": "main-model"}, "subagent_llm": {"model": "file-sub"}}',
            encoding="utf-8",
        )
        with mock.patch.dict(os.environ, {"OPENAI_SUBAGENT_MODEL": "env-sub"}, clear=False):
            session = cli.make_session(self._tmp.name, config_path=str(cfg_path))
        try:
            self.assertEqual(session.subagent_client.model, "env-sub")
        finally:
            session.close()

    def test_subagent_llm_profile_from_models_section(self):
        """subagent_llm.profile reuses a models profile: the dedicated
        sub-agent client is built from the profile's settings, and the
        main client keeps the main llm settings."""
        cfg_path = Path(self._cfg_dir.name) / "config.toml"
        cfg_path.write_text(
            '{"llm": {"base_url": "https://main.example/v1",'
            ' "api_key": "sk-main", "model": "main-model"},'
            ' "models": {"cheap": {"base_url": "https://cheap.example/v1",'
            ' "api_key": "sk-cheap", "model": "cheap-model"}},'
            ' "subagent_llm": {"profile": "cheap"}}',
            encoding="utf-8",
        )
        session = cli.make_session(self._tmp.name, config_path=str(cfg_path))
        try:
            self.assertEqual(session.client.model, "main-model")
            self.assertEqual(session.client.base_url, "https://main.example/v1")
            self.assertIsNotNone(session.subagent_client)
            self.assertEqual(session.subagent_client.model, "cheap-model")
            self.assertEqual(session.subagent_client.base_url, "https://cheap.example/v1")
            self.assertEqual(session.subagent_client.api_key, "sk-cheap")
        finally:
            session.close()

    def test_custom_commands_not_cli_subcommands(self):
        """Custom commands (e.g. explain) are TUI slash commands only —
        no CLI subcommand is registered for any of them.

        They must still resolve as SessionCommands so the TUI /explain
        keeps working (via commands.find_command).
        """
        from python_agent_harness.session.commands import (
            find_command,
            load_custom_commands,
        )

        parser = cli.build_parser()
        subparsers = next(a for a in parser._actions if a.__class__.__name__ == "_SubParsersAction")
        for cmd in load_custom_commands():
            self.assertNotIn(cmd.name, subparsers.choices)
        self.assertIn("run", subparsers.choices)
        self.assertNotIn("review", subparsers.choices)
        self.assertNotIn("init", subparsers.choices)
        self.assertNotIn("sessions", subparsers.choices)
        self.assertNotIn("restore", subparsers.choices)
        cmd = find_command("explain")
        self.assertIsNotNone(cmd)
        self.assertEqual(cmd.name, "explain")


class TestMsysPathTranslation(unittest.TestCase):
    """Git Bash passes /c/Users/... paths; the CLI must resolve them natively."""

    def test_project_dir_accepts_msys_drive_path(self):
        with tempfile.TemporaryDirectory() as d:
            msys = "/" + d[0].lower() + d[2:].replace("\\", "/")
            session = cli.make_session(msys, stream=False)
        self.assertEqual(session.project_dir, os.path.abspath(msys_to_native(msys)))


class TestCommandToolAvailability(unittest.TestCase):
    """Tool availability per command type.

    - init/review: all tools except PlanExit (allow_planexit=False)
    - custom commands: all tools, incl. PlanExit (allow_planexit=True)
    - compact/summary: no tools (chat_sync without tools — covered by
      session/client; nothing to configure here)
    """

    def test_init_and_review_forbid_planexit(self):
        from python_agent_harness.session.commands import (
            initialize_command,
            review_command,
        )

        self.assertFalse(initialize_command().allow_planexit)
        self.assertFalse(review_command().allow_planexit)

    def test_custom_commands_allow_planexit(self):
        from python_agent_harness.session.commands import (
            find_command,
            load_custom_commands,
        )

        customs = load_custom_commands()
        self.assertTrue(customs)  # explain.md etc. bundled
        for c in customs:
            self.assertTrue(c.allow_planexit, c.name)
        self.assertTrue(find_command("explain").allow_planexit)

    def test_hide_planexit_noop_without_registry(self):
        """Registries without PlanExit are untouched."""
        from python_agent_harness.session.commands import hide_planexit

        self.assertIsNone(hide_planexit(None))

        class NoPlanExit:
            def get(self, name: str) -> Any:
                return None

        self.assertIsNone(hide_planexit(NoPlanExit()))

    def test_hide_planexit_removes_and_restores(self):
        from python_agent_harness.session.commands import hide_planexit
        from python_agent_harness.session.session import Session
        from python_agent_harness.tools import default_registry

        # The client is irrelevant to PlanExit registry manipulation, but
        # Session.close() now calls client.close() unconditionally (the
        # LLMClient protocol guarantees it), so use a stub that answers
        # the lifecycle calls instead of a bare object().
        class StubClient:
            def close(self) -> None:
                pass

            def abort(self) -> None:
                pass

        s = Session(
            project_dir="/tmp",
            client=StubClient(),
            model="m",
            registry=default_registry(),
        )
        try:
            s.switch_to_plan()  # registers PlanExit
            self.assertIsNotNone(s.registry.get("PlanExit"))

            restore = hide_planexit(s.registry)
            self.assertIsNotNone(restore)
            self.assertIsNone(s.registry.get("PlanExit"))

            restore()
            self.assertIsNotNone(s.registry.get("PlanExit"))
        finally:
            s.close()


class TestCliEntryPoints(unittest.TestCase):
    """main()/cmd_run(): TUI startup and exit-path handling, with the
    heavy dependencies (Tui, make_session) mocked out so the tests are
    fast and never start a real TUI."""

    def test_main_run_starts_tui_and_closes_session(self):
        import unittest.mock as mock

        session = mock.Mock()
        with (
            mock.patch(
                "python_agent_harness.entry.cli.make_session_with_mcp", return_value=session
            ) as ms,
            mock.patch("python_agent_harness.tui.Tui") as tui_cls,
        ):
            rc = cli.main(["run", "--project", "/tmp/proj"])
        self.assertEqual(rc, 0)
        ms.assert_called_once()
        self.assertEqual(ms.call_args.args[0], "/tmp/proj")
        tui_cls.assert_called_once_with(session)
        tui_cls.return_value.run.assert_called_once()
        session.close.assert_called_once()

    def test_main_no_command_defaults_to_run(self):
        """With no subcommand, main() dispatches to cmd_run and the
        project defaults to the current directory (the run subparser
        attrs are absent when argv is empty, so cmd_run must not touch
        args.project blindly)."""
        import unittest.mock as mock

        session = mock.Mock()
        with (
            mock.patch(
                "python_agent_harness.entry.cli.make_session_with_mcp", return_value=session
            ) as ms,
            mock.patch("python_agent_harness.tui.Tui") as tui_cls,
        ):
            rc = cli.main([])
        self.assertEqual(rc, 0)
        self.assertEqual(ms.call_args.args[0], os.getcwd())
        tui_cls.return_value.run.assert_called_once()
        session.close.assert_called_once()

    def test_run_no_stream_flag_forwarded(self):
        """--no-stream on run must reach make_session as stream=False."""
        import unittest.mock as mock

        with (
            mock.patch("python_agent_harness.entry.cli.make_session_with_mcp") as ms,
            mock.patch("python_agent_harness.tui.Tui"),
        ):
            rc = cli.main(["run", "--project", "/tmp/proj", "--no-stream"])
        self.assertEqual(rc, 0)
        self.assertIs(ms.call_args.kwargs["stream"], False)

    def test_main_unknown_command_prints_help_and_returns_1(self):
        """An unhandled command must print the parser help and exit 1
        (argparse normally rejects unknown subcommands before this)."""
        import argparse
        import unittest.mock as mock

        parser = mock.Mock()
        parser.parse_args.return_value = argparse.Namespace(command="bogus")
        with mock.patch.object(cli, "build_parser", return_value=parser):
            rc = cli.main([])
        self.assertEqual(rc, 1)
        parser.print_help.assert_called_once()

    def test_module_main_calls_sys_exit(self):
        """`python -m python_agent_harness.entry.cli` must call sys.exit(main()).
        The module is executed as __main__ with main() stubbed out so no
        session or TUI machinery runs; the exit code is the stub's."""
        src = (
            Path(__import__("python_agent_harness").__file__)
            .parent.joinpath("__main__.py")
            .read_text(encoding="utf-8")
        )
        # stub the module's own main so nothing real is started
        src = src.replace("sys.exit(main())", "sys.exit(__test_main__())")
        calls = []

        def __test_main__(argv=None):
            calls.append(argv)
            return 7

        ns = {
            "__name__": "__main__",
            "__file__": str(
                Path(__import__("python_agent_harness").__file__).parent / "__main__.py"
            ),
            "__package__": "python_agent_harness",
            "__test_main__": __test_main__,
        }
        with self.assertRaises(SystemExit) as cm:
            exec(
                compile(
                    src,
                    str(Path(__import__("python_agent_harness").__file__).parent / "__main__.py"),
                    "exec",
                ),
                ns,
            )
        self.assertEqual(cm.exception.code, 7)
        self.assertEqual(calls, [None])


def _load(path, project_dir=None, with_context=False, tool_instructions=None, excluded_tools=()):
    from python_agent_harness.prompts import load_agent_prompt, load_context_files
    from python_agent_harness.session.session import find_context_dirs, find_skill_dirs

    skill_dirs = find_skill_dirs(project_dir) if project_dir else None
    prompt = load_agent_prompt(
        path,
        skill_dirs=skill_dirs,
        tool_instructions=tool_instructions,
        excluded_tools=excluded_tools,
    )
    if with_context:
        context_dirs = find_context_dirs(project_dir) if project_dir else None
        context_block = load_context_files(context_dirs)
        if context_block and prompt:
            return context_block + "\n\n" + prompt
        if context_block:
            return context_block
    return prompt


class TestServeBudgetResolution(unittest.TestCase):
    """``serve`` budget precedence: CLI flag > config serve section >
    unlimited, with a flag of 0/negative meaning "explicitly disable"
    rather than "fall back to config"."""

    def _config(self, body: str) -> str:
        fd, path = tempfile.mkstemp(suffix=".json")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(body)
        self.addCleanup(os.unlink, path)
        return path

    def _run_serve_kwargs(self, argv: list[str]) -> dict:
        """Parse ARGV, invoke cmd_serve, return run_serve's kwargs."""
        args = cli.build_parser().parse_args(argv)
        captured: dict = {}

        def fake_run_serve(session, **kwargs):
            captured.update(kwargs)
            return 0

        fake_session = mock.Mock()
        with (
            mock.patch.object(cli, "make_session_with_mcp", return_value=fake_session),
            mock.patch("python_agent_harness.entry.server.run_serve", fake_run_serve),
        ):
            rc = cli.cmd_serve(args)
        self.assertEqual(rc, 0)
        return captured

    def test_unlimited_with_no_flags_and_no_config(self):
        kwargs = self._run_serve_kwargs(["serve", "--config", "/no/such/config.json"])
        self.assertIsNone(kwargs["max_rounds"])
        self.assertIsNone(kwargs["timeout"])

    def test_config_section_applies(self):
        path = self._config('{"serve": {"max_rounds": 40, "timeout": 900}}')
        kwargs = self._run_serve_kwargs(["serve", "--config", path])
        self.assertEqual(kwargs["max_rounds"], 40)
        self.assertEqual(kwargs["timeout"], 900.0)

    def test_flags_override_config(self):
        path = self._config('{"serve": {"max_rounds": 40, "timeout": 900}}')
        kwargs = self._run_serve_kwargs(
            ["serve", "--config", path, "--max-rounds", "7", "--timeout", "12.5"]
        )
        self.assertEqual(kwargs["max_rounds"], 7)
        self.assertEqual(kwargs["timeout"], 12.5)

    def test_zero_flag_disables_a_configured_budget(self):
        """0 is an explicit opt-out, not "unset"."""
        path = self._config('{"serve": {"max_rounds": 40, "timeout": 900}}')
        kwargs = self._run_serve_kwargs(
            ["serve", "--config", path, "--max-rounds", "0", "--timeout", "0"]
        )
        self.assertIsNone(kwargs["max_rounds"])
        self.assertIsNone(kwargs["timeout"])

    def test_serve_reads_its_own_section_not_headless(self):
        path = self._config('{"headless": {"max_rounds": 3, "timeout": 30}}')
        kwargs = self._run_serve_kwargs(["serve", "--config", path])
        self.assertIsNone(kwargs["max_rounds"])
        self.assertIsNone(kwargs["timeout"])

    def test_config_command_reports_both_sections(self):
        """`config` must surface the knob, or nobody discovers it."""
        import io
        from contextlib import redirect_stdout

        path = self._config(
            '{"headless": {"max_rounds": 3, "timeout": 30},'
            ' "serve": {"max_rounds": 40, "timeout": 900}}'
        )
        args = cli.build_parser().parse_args(["config", "--path", path])
        buf = io.StringIO()
        with redirect_stdout(buf):
            cli.cmd_config(args)
        out = buf.getvalue()
        self.assertIn("headless: max_rounds=3, timeout=30.0s", out)
        self.assertIn("serve: max_rounds=40, timeout=900.0s (per run)", out)

    def test_config_command_reports_image_input_and_reasoning_replay(self):
        import io
        from contextlib import redirect_stdout

        path = self._config(
            '{"llm": {"supports_image_input": true, "reasoning_replay": true},'
            ' "subagent_llm": {"supports_image_input": false, "reasoning_replay": false}}'
        )
        args = cli.build_parser().parse_args(["config", "--path", path])
        buf = io.StringIO()
        with redirect_stdout(buf):
            cli.cmd_config(args)
        out = buf.getvalue()
        self.assertIn("supports_image_input: True", out)
        self.assertIn("reasoning_replay: True", out)
        # subagent_llm line
        self.assertIn("supports_image_input=False", out)
        self.assertIn("reasoning_replay=False", out)

    def test_config_command_reports_unlimited(self):
        args = cli.build_parser().parse_args(["config", "--path", "/no/such/config.json"])
        import io
        from contextlib import redirect_stdout

        buf = io.StringIO()
        with redirect_stdout(buf):
            cli.cmd_config(args)
        out = buf.getvalue()
        self.assertIn("headless: (unlimited", out)
        self.assertIn("serve: (unlimited", out)

    def test_config_command_warns_on_legacy_paths_keys(self):
        import io
        from contextlib import redirect_stdout

        path = self._config('{"paths": {"skill_path": "~/skills", "agent_path": null}}')
        args = cli.build_parser().parse_args(["config", "--path", path])
        buf = io.StringIO()
        with redirect_stdout(buf):
            cli.cmd_config(args)
        out = buf.getvalue()
        self.assertIn("warning: paths.skill_path is no longer supported", out)
        self.assertNotIn("paths.agent_path ", out)  # null legacy key: no effect, no warning

    def _config_output(self, argv, real):
        from contextlib import redirect_stdout

        args = cli.build_parser().parse_args(argv)
        buf = io.StringIO()
        with (
            mock.patch.object(cli, "store_redirected_path", return_value=real) as srp,
            redirect_stdout(buf),
        ):
            rc = cli.cmd_config(args)
        return rc, buf.getvalue(), srp

    def test_config_prints_store_python_location(self):
        real = Path("C:/Users/u/AppData/Local/Packages/PSF.Python/LocalCache/Roaming/c.json")
        with tempfile.TemporaryDirectory() as d:
            p = str(Path(d) / "config.json")
            for argv in (["config", "--init", "--path", p], ["config", "--init", "--path", p]):
                rc, out, srp = self._config_output(argv, real)  # write, then already-exists
                self.assertIn(f"Microsoft Store Python: Windows stores this file at {real}", out)
                srp.assert_called_once_with(Path(p))
            self.assertEqual(rc, 1)
            _, out, _ = self._config_output(["config", "--path", p], real)
            self.assertIn(f"Windows stores this file at {real}", out)

    def test_config_no_store_note_for_regular_python(self):
        with tempfile.TemporaryDirectory() as d:
            p = str(Path(d) / "config.json")
            for argv in (["config", "--init", "--path", p], ["config", "--path", p]):
                rc, out, _ = self._config_output(argv, None)
                self.assertEqual(rc, 0)
                self.assertNotIn("Microsoft Store", out)


class TestUtf8Stdio(unittest.TestCase):
    """_utf8_stdio(): Windows pipes get UTF-8, everything else is untouched."""

    @staticmethod
    def _pipe(encoding: str, errors: str = "strict") -> io.TextIOWrapper:
        return io.TextIOWrapper(io.BytesIO(), encoding=encoding, errors=errors)

    def _streams(self, encoding: str):
        return (
            self._pipe(encoding),
            self._pipe(encoding),
            self._pipe(encoding, errors="backslashreplace"),
        )

    def _run(self, platform: str, streams) -> None:
        stdin, stdout, stderr = streams
        with (
            mock.patch.object(sys, "platform", platform),
            mock.patch.object(sys, "stdin", stdin),
            mock.patch.object(sys, "stdout", stdout),
            mock.patch.object(sys, "stderr", stderr),
        ):
            cli._utf8_stdio()

    def test_windows_pipe_switched_to_utf8_keeping_error_handler(self):
        streams = self._streams("cp1252")
        self._run("win32", streams)
        self.assertEqual([s.encoding for s in streams], ["utf-8"] * 3)
        self.assertEqual([s.errors for s in streams], ["strict", "strict", "backslashreplace"])
        stdout = streams[1]
        stdout.write("✓ 日本 →\n")  # raised UnicodeEncodeError under cp1252
        stdout.flush()
        raw = stdout.buffer
        assert isinstance(raw, io.BytesIO)
        # text mode translates "\n" to os.linesep on write (cp1252 pipes were
        # created with newline=None, so this is platform-dependent)
        expected = "✓ 日本 →\n".replace("\n", os.linesep).encode()
        self.assertEqual(raw.getvalue(), expected)

    def test_posix_streams_untouched(self):
        for platform in ("linux", "darwin"):
            with self.subTest(platform=platform):
                streams = self._streams("latin-1")
                self._run(platform, streams)
                self.assertEqual([s.encoding for s in streams], ["latin-1"] * 3)

    def test_windows_utf8_stream_not_reconfigured(self):
        stream = mock.Mock(encoding="UTF-8")
        self._run("win32", (stream, stream, stream))
        stream.reconfigure.assert_not_called()

    def test_windows_tolerates_missing_or_replaced_streams(self):
        # pythonw has None streams; test harnesses substitute StringIO
        self._run("win32", (None, io.StringIO(), io.StringIO()))

    def test_windows_reconfigure_failure_is_ignored(self):
        stream = mock.Mock(encoding="cp1252", errors="strict")
        stream.reconfigure.side_effect = io.UnsupportedOperation
        self._run("win32", (stream, stream, stream))
        self.assertEqual(stream.reconfigure.call_count, 3)

    def test_main_applies_it_before_dispatch(self):
        with (
            mock.patch.object(cli, "_utf8_stdio") as utf8,
            mock.patch.object(cli, "cmd_config", return_value=0),
        ):
            self.assertEqual(cli.main(["config"]), 0)
        utf8.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
