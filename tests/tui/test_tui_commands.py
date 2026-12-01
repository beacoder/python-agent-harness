"""TUI slash-command tests (/init /review /explain, /sessions, /restore,
/model) — dispatch, argument parsing, session listing and model switching."""

import os
import sys
import tempfile
import unittest
import unittest.mock as mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root

from python_agent_harness.core.models import Message
from python_agent_harness.io.persistence import find_session_by_title
from tests.support import plan_cleanup  # noqa: F401,E402  (side-effect: auto-remove /tmp plan dirs)
from tests.support.tui_test_utils import make_tui


class TestTuiCommands(unittest.TestCase):
    # ------------------------------------------------------------------
    # slash commands (/init /review /explain)
    # ------------------------------------------------------------------
    def test_slash_command_args_parsing(self):
        """Arg parsing matches the CLI signatures: [project] first, then
        the command's argument; a lone non-directory token is the
        argument (so `/review main` reviews the branch, not a project)."""
        tui, _ = make_tui()
        self.assertEqual(tui._command_args("init", ""), (None, None))
        self.assertEqual(tui._command_args("init", "myproj"), ("myproj", None))
        self.assertEqual(
            tui._command_args("init", 'myproj --extra "focus CI"'),
            ("myproj", "focus CI"),
        )
        self.assertEqual(tui._command_args("init", "--extra x"), (None, "x"))
        self.assertEqual(tui._command_args("review", ""), (None, None))
        self.assertEqual(tui._command_args("review", "main"), (None, "main"))
        self.assertEqual(tui._command_args("review", "abc123"), (None, "abc123"))
        self.assertEqual(tui._command_args("explain", "client.py"), (None, "client.py"))
        self.assertEqual(
            tui._command_args("explain", "the retry logic"),
            (None, "the retry logic"),
        )
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(tui._command_args("review", d), (d, None))
            self.assertEqual(tui._command_args("explain", d), (d, None))
            self.assertEqual(tui._command_args("review", f"{d} main"), (d, "main"))

    def test_slash_dispatch_runs_command_in_session(self):
        """/init, /review and /explain run their SessionCommand in the
        current session: the command prompt becomes the run's system
        prompt and the kickoff message is the user text."""
        tui, _ = make_tui()
        captured = {}

        def fake_start(text, system=None, restore=None):
            captured["text"] = text
            captured["system"] = system
            captured["restore"] = restore

        with mock.patch.object(tui, "_start_agent", side_effect=fake_start):
            self.assertFalse(tui._handle_slash("/init"))
            self.assertIn("AGENTS.md", captured["text"].text())
            self.assertIn("Create or update", captured["system"])

            tui._handle_slash("/review main")
            self.assertIn("Review the requested code changes", captured["text"].text())
            self.assertIn("code reviewer", captured["system"])
            self.assertIn("main", captured["system"])  # $ARGUMENTS substituted

            tui._handle_slash("/explain client.py")
            self.assertIn("instructions", captured["text"].text())  # custom kickoff
            self.assertIn("client.py", captured["system"])
            self.assertIn("explain", captured["system"])

    def test_slash_command_kickoff_anchored_when_history_exists(self):
        """Mid-conversation the generic kickoff would read as a
        continuation of the previous (already finished) task, so the
        command names itself and marks the earlier messages as
        background context.  An empty conversation keeps the original
        kickoff (fresh-session semantics)."""
        tui, _ = make_tui()  # make_tui starts with a non-empty conversation
        captured = {}

        def fake_start(text, system=None, restore=None):
            captured["text"] = text

        with mock.patch.object(tui, "_start_agent", side_effect=fake_start):
            tui._handle_slash("/explain client.py")
        self.assertIn("NEW /explain request: client.py", captured["text"].text())
        self.assertIn("background context", captured["text"].text())
        self.assertIn(
            "Proceed with the task described in your instructions.", captured["text"].text()
        )

        # empty conversation: kickoff stays the plain generic message
        tui.conversation_history = []
        tui.session.last_messages = []
        with mock.patch.object(tui, "_start_agent", side_effect=fake_start):
            tui._handle_slash("/explain client.py")
        self.assertEqual(
            captured["text"].text().strip(),
            "Proceed with the task described in your instructions.",
        )

    def test_slash_command_kickoff_anchored_without_target(self):
        """The anchor names the command even when the command has no
        arguments (the target is described in the prompt instead)."""
        tui, _ = make_tui()
        tui.conversation_history = [Message(role="user", content="old task")]
        captured = {}

        def fake_start(text, system=None, restore=None):
            captured["text"] = text

        with mock.patch.object(tui, "_start_agent", side_effect=fake_start):
            tui._handle_slash("/review")
        self.assertIn("NEW /review request", captured["text"].text())
        self.assertNotIn("NEW /review request:", captured["text"].text())

    def test_slash_command_project_borrowed_and_restored(self):
        """A project given to a slash command borrows the session's
        project dir for the run (tool cwd) and restores it afterwards."""
        tui, _ = make_tui()
        with tempfile.TemporaryDirectory() as d:

            def fake_start(text, system=None, restore=None):
                self.assertEqual(tui.session.project_dir, os.path.abspath(d))
                restore()  # simulate the run finishing

            with mock.patch.object(tui, "_start_agent", side_effect=fake_start):
                tui._handle_slash(f"/init {d}")
        self.assertEqual(tui.session.project_dir, "/tmp/fakeproj")

    def test_slash_command_defaults_to_session_project(self):
        """Without a project the command runs in the session's project."""
        tui, _ = make_tui()
        captured = {}

        def fake_start(text, system=None, restore=None):
            captured["text"] = text
            captured["restore"] = restore

        with mock.patch.object(tui, "_start_agent", side_effect=fake_start):
            tui._handle_slash("/init")
        self.assertIn("/tmp/fakeproj", captured["text"].text())
        self.assertIsNone(captured["restore"])

    def test_slash_init_hides_planexit_in_plan_mode(self):
        """/init runs with every tool except PlanExit: the tool is
        hidden for the run (sub-agents share the session registry, so
        they are covered too) and restored when the run finishes."""
        tui, _ = make_tui()
        tui.session.switch_to_plan()
        self.assertIsNotNone(tui.session.registry.get("PlanExit"))

        captured = {}

        def fake_start(text, system=None, restore=None):
            captured["restore"] = restore
            self.assertIsNone(tui.session.registry.get("PlanExit"))
            restore()  # simulate the run finishing

        with mock.patch.object(tui, "_start_agent", side_effect=fake_start):
            tui._handle_slash("/init")
        self.assertIsNotNone(captured["restore"])
        self.assertIsNotNone(tui.session.registry.get("PlanExit"))

    def test_slash_command_keeps_planexit_for_custom(self):
        """Custom commands (/explain) may use all tools, incl. PlanExit."""
        tui, _ = make_tui()
        tui.session.switch_to_plan()
        captured = {}

        def fake_start(text, system=None, restore=None):
            captured["restore"] = restore
            self.assertIsNotNone(tui.session.registry.get("PlanExit"))

        with mock.patch.object(tui, "_start_agent", side_effect=fake_start):
            tui._handle_slash("/explain client.py")
        self.assertIsNone(captured["restore"])
        self.assertIsNotNone(tui.session.registry.get("PlanExit"))

    def test_explain_requires_target(self):
        tui, buf = make_tui()
        with mock.patch.object(tui, "_start_agent") as start:
            tui._handle_slash("/explain")
        start.assert_not_called()
        self.assertIn("needs a target", buf.getvalue())

    def test_arbitrary_custom_command_dispatches(self):
        """Any custom command (not just /explain) is routed through
        _run_slash_command: a temp commands dir with a fresh .md file
        must dispatch, not fall through to 'unknown command'."""
        import tempfile
        from pathlib import Path

        import python_agent_harness.prompts as prompts_pkg
        from python_agent_harness.prompts import core as prompts_mod
        from python_agent_harness.session import commands as commands_mod

        tui, buf = make_tui()
        captured = {}

        def fake_start(text, system=None, restore=None):
            captured["text"] = text
            captured["system"] = system

        with tempfile.TemporaryDirectory() as d:
            prompts_dir = Path(d) / "prompts"
            cmds_dir = prompts_dir / "commands"
            cmds_dir.mkdir(parents=True)
            (cmds_dir / "custom_test.md").write_text(
                "You are a custom command test.", encoding="utf-8"
            )
            with (
                mock.patch.object(commands_mod, "COMMANDS_DIR", cmds_dir),
                mock.patch.object(commands_mod, "PROMPTS_DIR", prompts_dir),
                # read_prompt_file resolves against prompts.PROMPTS_DIR,
                # so the temp commands dir must be visible there too.
                mock.patch.object(prompts_mod, "PROMPTS_DIR", prompts_dir),
                mock.patch.object(prompts_pkg, "PROMPTS_DIR", prompts_dir),
                mock.patch.object(tui, "_start_agent", side_effect=fake_start),
            ):
                self.assertFalse(tui._handle_slash("/custom-test"))
        self.assertIn("custom-test", captured["text"].text())
        self.assertIn("You are a custom command test.", captured["system"])
        self.assertNotIn("unknown command", buf.getvalue())

    def test_unknown_slash_command(self):
        tui, buf = make_tui()
        self.assertFalse(tui._handle_slash("/bogus"))
        self.assertIn("unknown command", buf.getvalue())

    def test_slash_command_system_prompt_gets_tool_guidance(self):
        """Like agent prompts, the command's system prompt gets the
        tool-usage-policy fragment with the per-tool instruction
        blocks and the skills listing (inject_tool_guidance), so a
        command running with the full toolset actually sees the tool
        guidance."""
        tui, _ = make_tui()
        captured = {}

        def fake_start(text, system=None, restore=None):
            captured["system"] = system

        with mock.patch.object(tui, "_start_agent", side_effect=fake_start):
            tui._handle_slash("/explain client.py")
        system = captured["system"]
        # the command's own prompt text is preserved
        self.assertIn("explain the code", system)
        # tool-usage-policy fragment appended
        self.assertIn("# Tool usage policy", system)
        self.assertIn("# Tool usage instructions", system)
        # per-tool instruction blocks present (registered tools only)
        self.assertIn('<tool name="Read">', system)
        self.assertIn('<tool name="Skill">', system)
        # skills placeholder inside the Skill tool's instructions resolved
        self.assertNotIn("{{SKILLS}}", system)
        self.assertNotIn("{{TOOL_INSTRUCTIONS}}", system)

    def test_help_lists_command_slashes(self):
        tui, buf = make_tui()
        tui._handle_slash("/help")
        out = buf.getvalue()
        for s in ("/init", "/review", "/explain", "/new"):
            self.assertIn(s, out)
        # bracket usage text must not be swallowed by rich markup
        for s in (
            "/init [project] [--extra TEXT]       create/update AGENTS.md",
            "/review [project] [commit|branch|PR] review code changes",
            "/explain [project] [target]",
            "/restore [path | title | --latest | latest]   restore a saved session",
            "/new                                 save this session and start a new one",
        ):
            self.assertIn(s, out)

    def test_configured_paths_reach_agent_and_help(self):
        """paths.agent_path / paths.command_path (threaded through the
        Session as explicit args, like context_path/skill_path) drive the
        /agent listing, the /help custom block and Tab completion, layered
        on top of the bundled agents/commands."""
        from python_agent_harness.tui.input import SlashCompleter

        with tempfile.TemporaryDirectory() as d:
            agents_dir = Path(d) / "agents"
            cmds_dir = Path(d) / "cmds"
            agents_dir.mkdir()
            cmds_dir.mkdir()
            (agents_dir / "external-reviewer.md").write_text(
                "---\nname: external-reviewer\n---\nYou are external.\n", encoding="utf-8"
            )
            (cmds_dir / "ext-cmd.md").write_text("Explain ${path}.", encoding="utf-8")

            tui, buf = make_tui()
            tui.session._configured_agent_path = str(agents_dir)
            with mock.patch("builtins.input", return_value=""):
                tui._handle_slash("/agent")
            out = buf.getvalue()
            self.assertIn("external-reviewer", out)
            # bundled agents stay available (merge, not replace)
            self.assertIn("reviewer", out.replace("external-reviewer", ""))

            # Session.switch_agent resolves names in both directories
            ok, msg = tui.session.switch_agent("external-reviewer")
            self.assertTrue(ok, msg)
            ok, msg = tui.session.switch_agent("reviewer")  # bundled → still found
            self.assertTrue(ok, msg)

            tui, buf = make_tui()
            tui.session._configured_command_path = str(cmds_dir)
            tui._handle_slash("/help")
            help_out = buf.getvalue()
            self.assertIn("/ext-cmd", help_out)
            # bundled commands stay available (merge, not replace)
            self.assertIn("/explain", help_out)

            completer = SlashCompleter(lambda: d, lambda: tui.session._configured_command_path)
            commands = completer._slash_commands()
            self.assertIn("/ext-cmd", commands)
            self.assertIn("/explain", commands)
            self.assertIn("/explain", SlashCompleter(lambda: d)._slash_commands())

    def test_configured_command_overrides_builtin_slash(self):
        """A configured command file replaces the builtin slash command of
        the same name: /review runs the configured prompt instead of the
        builtin review, and /help lists the name once plus a note."""
        with tempfile.TemporaryDirectory() as d:
            cmds_dir = Path(d) / "cmds"
            cmds_dir.mkdir()
            (cmds_dir / "review.md").write_text("MY REVIEW PROMPT", encoding="utf-8")
            tui, buf = make_tui()
            tui.session._configured_command_path = str(cmds_dir)
            captured = {}

            def fake_start(text, system=None, restore=None):
                captured["system"] = system
                captured["text"] = text

            with mock.patch.object(tui, "_start_agent", side_effect=fake_start):
                self.assertFalse(tui._handle_slash("/review"))
            self.assertIn("MY REVIEW PROMPT", captured["system"])
            self.assertNotIn("unknown command", buf.getvalue())

            # a structural builtin is replaceable too (e.g. /help.md)
            (cmds_dir / "help.md").write_text("MY HELP PROMPT", encoding="utf-8")
            with mock.patch.object(tui, "_start_agent", side_effect=fake_start):
                tui._handle_slash("/help")
            self.assertIn("MY HELP PROMPT", captured["system"])

            # ... while the plain /help still reports the override
            (cmds_dir / "help.md").unlink()
            tui, buf = make_tui()
            tui.session._configured_command_path = str(cmds_dir)
            tui._handle_slash("/help")
            help_out = buf.getvalue()
        self.assertIn("overrides builtin: review.md", help_out)
        # listed once, in the custom line, not in the builtin block
        self.assertEqual(help_out.count("/review"), 1)
        self.assertIn("/review\n", help_out)
        # the builtin usage line no longer applies to the replaced command
        self.assertNotIn("review code changes", help_out)

    def test_help_reports_unoverridable_command_file(self):
        """``exit`` is the one builtin a command file may not shadow; /help
        reports the ignored file instead of dropping it silently."""
        with tempfile.TemporaryDirectory() as d:
            cmds_dir = Path(d) / "cmds"
            cmds_dir.mkdir()
            (cmds_dir / "exit.md").write_text("shadow exit", encoding="utf-8")
            tui, buf = make_tui()
            tui.session._configured_command_path = str(cmds_dir)
            tui._handle_slash("/help")
            help_out = buf.getvalue()
        self.assertIn("ignored (cannot override): exit.md", help_out)
        # /exit still quits
        tui, _ = make_tui()
        tui.session._configured_command_path = str(cmds_dir)
        self.assertTrue(tui._handle_slash("/exit"))

    # ------------------------------------------------------------------
    # remaining slash commands
    # ------------------------------------------------------------------
    def test_exit_slash(self):
        tui, _ = make_tui()
        self.assertTrue(tui._handle_slash("/exit"))

    def test_plan_and_build_slashes(self):
        tui, buf = make_tui()
        self.assertFalse(tui._handle_slash("/plan"))
        self.assertEqual(tui.session.plan_mode.mode.value, "plan")
        self.assertIn("Plan mode", buf.getvalue())
        self.assertFalse(tui._handle_slash("/build"))
        self.assertEqual(tui.session.plan_mode.mode.value, "build")
        self.assertIn("Build mode", buf.getvalue())

    def test_save_slash(self):
        tui, buf = make_tui()
        with mock.patch.object(tui.session.store, "save", return_value="/tmp/x.md"):
            self.assertFalse(tui._handle_slash("/save"))
        self.assertIn("saved: /tmp/x.md", buf.getvalue())

    def test_compact_and_summary_slashes_dispatch(self):
        tui, _ = make_tui()
        with (
            mock.patch.object(tui, "_run_compact") as c,
            mock.patch.object(tui, "_run_summary") as s,
        ):
            tui._handle_slash("/compact")
            tui._handle_slash("/summary")
        c.assert_called_once_with()
        s.assert_called_once_with()

    def test_compact_resets_round_start_but_keeps_round_times(self):
        """/compact shrinks the conversation, so a leftover round_start
        would make the compacted summary render as empty.  The round times
        are kept: the replacement history preserves the original user
        prompts, and with them their round separators."""
        tui, _ = make_tui()
        tui.session.last_messages = [Message(role="user", content=f"msg {i}") for i in range(10)]
        tui.round_start = 8
        tui._round_times = [1.0, 2.0]
        tui.stream_text = "LEFTOVER"
        tui._expanded_tools.add("stale-tool-id")

        def fake_compact():
            # what a successful compaction leaves in last_messages
            tui.session.last_messages = [
                Message(role="user", content="**[Compacted Summary]** short")
            ]
            return True, "Session compacted successfully."

        with mock.patch.object(tui._controller, "compact_conversation", fake_compact):
            tui._run_compact()

        self.assertEqual(tui.round_start, 0)
        self.assertEqual(tui._round_times, [1.0, 2.0])
        self.assertEqual(tui.stream_text, "")
        self.assertEqual(tui._expanded_tools, set())
        self.assertEqual(len(tui._build_history_rows()), 1)

    def test_sessions_and_restore_slashes_dispatch(self):
        tui, _ = make_tui()
        with (
            mock.patch.object(tui, "_run_sessions") as s,
            mock.patch.object(tui, "_run_restore") as r,
        ):
            tui._handle_slash("/sessions")
            tui._handle_slash("/restore foo.md")
        s.assert_called_once_with()
        r.assert_called_once_with("foo.md")

    def test_new_slash_dispatch(self):
        tui, _ = make_tui()
        with mock.patch.object(tui, "_run_new_session") as n:
            self.assertFalse(tui._handle_slash("/new"))
        n.assert_called_once_with()

    def test_new_slash_saves_and_starts_fresh_session(self):
        """/new saves the outgoing conversation, then drops every piece of
        per-session state: history, todos, round boundary, round times,
        stream buffer and the store's file/title pointers."""
        tui, buf = make_tui()
        tui.round_start = 3
        tui.round_user_text = "hello agent"
        tui._round_times = [1700000000.0]
        tui.stream_text = "partial"
        tui.session.context_ratio = 0.9
        tui.session.pending_user_prompts = ["queued"]
        tui.session._last_save_len = 3
        tui.session._last_save_at = 123.0
        gen = tui.session.run_generation
        before = set(tui.session.store.list_sessions())

        self.assertFalse(tui._handle_slash("/new"))

        out = buf.getvalue()
        self.assertIn("new session", out)
        self.assertIn("previous saved:", out)
        # the outgoing conversation reached a new file and is restorable
        added = set(tui.session.store.list_sessions()) - before
        self.assertEqual(len(added), 1)
        with open(added.pop(), encoding="utf-8") as fh:
            self.assertIn("hello agent", fh.read())
        # ... while the store now points at no file: the next save is new
        self.assertIsNone(tui.session.store.file_path)
        self.assertIsNone(tui.session.store.title)
        self.assertEqual(tui.session.store.round_times, [])
        self.assertEqual(tui.session.run_generation, gen + 1)
        self.assertEqual(tui.conversation_history, [])
        self.assertEqual(tui.session.last_messages, [])
        self.assertEqual(tui.session.todos, [])
        self.assertIsNone(tui.session.context_ratio)
        self.assertEqual(tui.session.pending_user_prompts, [])
        self.assertIsNone(tui.session._last_save_at)
        self.assertEqual(tui.session._last_save_len, 0)
        self.assertEqual(tui.round_start, 0)
        self.assertEqual(tui.round_user_text, "")
        self.assertEqual(tui._round_times, [])
        self.assertEqual(tui.stream_text, "")
        self.assertTrue(tui._history_dirty)

    def test_new_slash_on_empty_session_reports_no_save(self):
        """With nothing to save, /new still resets and says so plainly."""
        tui, buf = make_tui()
        tui.session.last_messages = []
        tui.conversation_history = []
        self.assertFalse(tui._handle_slash("/new"))
        out = buf.getvalue()
        self.assertIn("new session", out)
        self.assertNotIn("previous saved:", out)
        self.assertNotIn("could NOT be saved", out)

    def test_new_slash_reports_failed_save(self):
        """A failed save must be reported: the conversation is dropped
        either way, so silence would let the user believe /restore can
        still reach it."""
        tui, buf = make_tui()
        with mock.patch.object(tui.session.store, "save", side_effect=OSError("disk full")):
            self.assertFalse(tui._handle_slash("/new"))
        out = buf.getvalue()
        self.assertIn("new session", out)
        self.assertIn("could NOT be saved", out)
        self.assertNotIn("previous saved:", out)
        # the reset still happened: the session is usable, not wedged
        self.assertEqual(tui.session.last_messages, [])
        self.assertIsNone(tui.session.store.file_path)

    def test_new_slash_reports_failed_save_despite_older_file(self):
        """An earlier save leaves the file on disk; a failing final flush
        must still be reported, not shown as "previous saved"."""
        tui, buf = make_tui()
        self.assertTrue(tui.session.store.save("**user**: earlier"))
        with (
            mock.patch.object(tui.session.store, "save", side_effect=OSError("disk full")),
            mock.patch("python_agent_harness.session.session.time.sleep"),
        ):
            tui._handle_slash("/new")
        out = buf.getvalue()
        self.assertIn("could NOT be saved", out)
        self.assertNotIn("previous saved:", out)

    def test_new_slash_with_autosave_disabled_is_not_a_failure(self):
        """With auto-save off nothing is expected to be written, so /new
        must not report a save failure, nor an earlier /save's file as
        the saved conversation."""
        from python_agent_harness.session import config

        tui, buf = make_tui()
        self.assertTrue(tui.session.store.save("**user**: earlier manual save"))
        with mock.patch.object(config, "AUTO_SAVE_SESSION", False):
            self.assertFalse(tui._handle_slash("/new"))
        out = buf.getvalue()
        self.assertIn("new session", out)
        self.assertIn("auto-save is off", out)
        self.assertNotIn("could NOT be saved", out)
        self.assertNotIn("previous saved:", out)
        self.assertEqual(tui.session.last_messages, [])

    def test_new_slash_resets_plan_mode(self):
        """/new returns plan mode to build and drops the plan file, so the
        new session does not inherit the previous one's read-only mode."""
        tui, _ = make_tui()
        tui._handle_slash("/plan")
        self.assertEqual(tui.session.plan_mode.mode.value, "plan")
        plan_file = tui.session.plan_mode.plan_file
        self.assertTrue(os.path.exists(plan_file))
        tui._handle_slash("/new")
        self.assertEqual(tui.session.plan_mode.mode.value, "build")
        self.assertIsNone(tui.session.plan_mode.plan_file)
        self.assertFalse(os.path.exists(plan_file))
        self.assertIsNone(tui.session.registry.get("PlanExit"))

    def test_new_slash_next_save_creates_a_new_file(self):
        """/new repoints the store, so the next save writes a NEW session
        file instead of overwriting the one just closed."""
        tui, _ = make_tui()
        before = set(tui.session.store.list_sessions())
        tui._handle_slash("/new")
        closed = set(tui.session.store.list_sessions()) - before
        self.assertEqual(len(closed), 1)
        second = tui.session.store.save("**user**: second session")
        self.assertTrue(second and os.path.exists(second))
        self.assertNotIn(second, closed)
        self.assertEqual(len(set(tui.session.store.list_sessions()) - before), 2)

    def test_split_args_unbalanced_quote_falls_back(self):
        """An unterminated quote falls back to whitespace splitting."""
        tui, _ = make_tui()
        self.assertEqual(tui._split_args('unterminated "quote'), ["unterminated", '"quote'])

    def test_command_args_init_invalid_returns_none(self):
        """/init with a non-project token after the project is invalid."""
        tui, _ = make_tui()
        self.assertEqual(tui._command_args("init", "proj --extra"), ("proj", None))
        self.assertEqual(tui._command_args("init", "a b"), (None, None))

    def test_run_slash_command_unknown(self):
        """A slash command with no registered SessionCommand is reported."""
        tui, buf = make_tui()
        with mock.patch("python_agent_harness.tui.commands.find_command", return_value=None):
            tui._run_slash_command("bogus", "")
        self.assertIn("unknown command: /bogus", buf.getvalue())

    def test_planexit_restore_idempotent_with_prev_restore(self):
        """The planexit-restore wrapper undoes the project borrow first
        and ignores repeat invocations."""
        tui, _ = make_tui()
        with tempfile.TemporaryDirectory() as d:
            tui.session.switch_to_plan()
            seen = []

            def fake_start(text, system=None, restore=None):
                restore()
                restore()  # second call must be a no-op
                seen.append(tui.session.project_dir)

            with mock.patch.object(tui, "_start_agent", side_effect=fake_start):
                tui._handle_slash(f"/init {d}")
        self.assertEqual(tui.session.project_dir, "/tmp/fakeproj")
        self.assertEqual(seen, ["/tmp/fakeproj"])
        self.assertIsNotNone(tui.session.registry.get("PlanExit"))

    # ------------------------------------------------------------------
    # /sessions
    # ------------------------------------------------------------------
    def test_run_sessions_empty(self):
        tui, buf = make_tui()
        with mock.patch(
            "python_agent_harness.tui.commands.SessionPersistence.list_sessions", return_value=[]
        ):
            tui._run_sessions()
        self.assertIn("no saved sessions", buf.getvalue())

    def test_run_sessions_lists_metadata(self):
        tui, buf = make_tui()
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "my session_250101120000.md")
            with open(path, "w", encoding="utf-8") as f:
                f.write(
                    "**user**: hello\n\n;; Local Variables:\n"
                    ";; python-agent-harness--model: gpt-4\n"
                    ";; python-agent-harness--project-dir: /tmp/p\n"
                    ";; End:\n"
                )
            with mock.patch(
                "python_agent_harness.tui.commands.SessionPersistence.list_sessions",
                return_value=[path],
            ):
                tui._run_sessions()
        out = buf.getvalue()
        self.assertIn("my session_250101120000.md", out)
        self.assertIn("gpt-4", out)
        self.assertIn("/tmp/p", out)
        # the console may wrap the line, so allow whitespace/newline
        self.assertRegex(out, r"1\s+messages")

    def test_run_sessions_skips_unreadable_files(self):
        tui, buf = make_tui()
        with mock.patch(
            "python_agent_harness.tui.commands.SessionPersistence.list_sessions",
            return_value=["/nonexistent/session.md"],
        ):
            tui._run_sessions()  # must not raise
        self.assertEqual(buf.getvalue(), "")

    def test_run_sessions_reads_a_session_with_raw_bytes(self):
        """A saved session can carry lone surrogates (the tools read
        non-UTF-8 files with surrogateescape and the writer mirrors it).
        A strict decode raised UnicodeDecodeError — not an OSError — so one
        such file aborted the whole listing."""
        tui, buf = make_tui()
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "raw_250101120000.md")
            with open(path, "wb") as f:
                f.write(b"**user**: caf\xe9\n\n;; Local Variables:\n;; End:\n")
            with mock.patch(
                "python_agent_harness.tui.commands.SessionPersistence.list_sessions",
                return_value=[path],
            ):
                tui._run_sessions()  # must not raise
        self.assertIn("raw_250101120000.md", buf.getvalue())

    # ------------------------------------------------------------------
    # /restore paths
    # ------------------------------------------------------------------
    def test_restore_no_session_found(self):
        """/restore with nothing to restore prints the yellow hint."""
        tui, buf = make_tui()
        with mock.patch(
            "python_agent_harness.tui.commands.SessionPersistence.latest_session",
            return_value=None,
        ):
            tui._run_restore("")
        self.assertIn("no session found", buf.getvalue())

    def test_restore_latest_session(self):
        """/restore --latest and /restore latest both load the most recent
        session file (same code branch, two accepted spellings)."""
        tui, buf = make_tui()
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "session.md")
            with open(path, "w", encoding="utf-8") as f:
                f.write("**user**: hello\n\n**assistant**: hi")
            for arg in ("--latest", "latest"):
                buf.truncate(0)
                with mock.patch(
                    "python_agent_harness.tui.commands.SessionPersistence.latest_session",
                    return_value=path,
                ) as latest:
                    tui._run_restore(arg)
                latest.assert_called_once_with()
                out = buf.getvalue()
                self.assertIn("restored:", out)
                self.assertIn("session.md", out)
                self.assertEqual([m.text() for m in tui.session.last_messages], ["hello", "hi"])

    def test_restore_drops_stale_title_request(self):
        """/restore replaces the session, so a title request still in
        flight for the session being replaced must not rename the
        restored session's file when it returns.

        The saved file must live in the session directory: apply_title
        renames within it, and a file elsewhere would make the rename
        fail with OSError (silently) and mask the bug.
        """
        import threading

        tui, _ = make_tui()
        tui.session.last_messages = [Message(role="user", content="saved question")]
        path = tui.session.store.save("**user**: saved question")
        self.assertTrue(path and os.path.exists(path))
        tui.session.store.remember_first_user_message("current question")

        started, release = threading.Event(), threading.Event()

        class _Resp:
            def text_without_reasoning(self):
                return "Stale-Title"

        def chat_sync(*a, **k):
            started.set()
            release.wait(5)
            return _Resp(), None

        tui.session.client.chat_sync = chat_sync
        worker = threading.Thread(target=tui.session.generate_session_title, daemon=True)
        worker.start()
        self.assertTrue(started.wait(5))

        tui._run_restore(path)
        release.set()
        worker.join(5)

        self.assertEqual(tui.session.store.file_path, path)
        self.assertNotEqual(tui.session.store.title, "Stale-Title")

    def test_restore_drops_replaced_session_state(self):
        """/restore must not carry the replaced session's queued prompts,
        plan mode, context ratio or save error into the restored one."""
        tui, _ = make_tui()
        path = tui.session.store.save("**user**: RESTORED QUESTION")
        tui.session.switch_to_plan()
        tui.session.pending_user_prompts = ["queued for the old session"]
        tui.session.context_ratio = 0.9
        tui.session._save_error = "disk full"

        tui._run_restore(path)

        self.assertEqual(tui.session.pending_user_prompts, [])
        self.assertEqual(tui.session.plan_mode.mode.value, "build")
        self.assertIsNone(tui.session.registry.get("PlanExit"))
        self.assertIsNone(tui.session.context_ratio)
        self.assertIsNone(tui.session._save_error)
        self.assertEqual(tui.session.todos, [])
        self.assertEqual([m.text() for m in tui.session.last_messages], ["RESTORED QUESTION"])
        self.assertEqual(tui.session.store.file_path, path)

    def test_restore_resets_round_state(self):
        """/restore replaces the conversation, so the TUI's per-round state
        must be dropped: a leftover round_start makes the live panel render
        the restored conversation as empty, and a leftover stream buffer or
        expanded-tool set would be shown as if it belonged to it."""
        tui, _ = make_tui()
        tui.stream_text = "LEFTOVER STREAM"
        tui.round_start = 3
        tui.round_user_text = "OLD ROUND"
        tui._run_start = 123.0
        tui._expanded_tools.add("stale-tool-id")

        tui.session.last_messages = [
            Message(role="user", content="RESTORED QUESTION"),
            Message(role="assistant", content="RESTORED ANSWER"),
        ]
        path = tui.session.store.save(
            "**user**: RESTORED QUESTION\n\n**assistant**: RESTORED ANSWER"
        )
        tui._run_restore(path)

        self.assertEqual(tui.round_start, 0)
        self.assertEqual(tui.stream_text, "")
        self.assertEqual(tui.round_user_text, "")
        self.assertIsNone(tui._run_start)
        self.assertEqual(tui._expanded_tools, set())
        # the restored conversation is actually rendered
        self.assertEqual(len(tui._build_history_rows()), 2)

    def test_restore_resolved_path_not_a_file(self):
        """A resolved path that is not a file reports an error."""
        tui, buf = make_tui()
        with mock.patch(
            "python_agent_harness.tui.commands.SessionPersistence.latest_session",
            return_value="/nonexistent/session.md",
        ):
            tui._run_restore("--latest")
        self.assertIn("file not found", buf.getvalue())

    def test_restore_unreadable_file(self):
        tui, buf = make_tui()
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "session.md")
            with open(path, "w", encoding="utf-8") as f:
                f.write("**user**: hello")
            with mock.patch("builtins.open", side_effect=OSError("denied")):
                tui._run_restore(path)
        self.assertIn("cannot read", buf.getvalue())

    def test_restore_by_title_match(self):
        """A non-path /restore arg matches session filenames/titles, and a
        title-bearing filename sets the store title."""
        tui, buf = make_tui()
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "my session_250101120000.md")
            with open(path, "w", encoding="utf-8") as f:
                f.write("**user**: hello\n\n**assistant**: hi")
            with mock.patch(
                "python_agent_harness.tui.commands.SessionPersistence.list_sessions",
                return_value=[path],
            ):
                tui._run_restore("MY SESSION")
        self.assertIn("restored:", buf.getvalue())
        self.assertEqual(tui.session.store.title, "my session")

    # ------------------------------------------------------------------
    # /restore: agent + model restoration
    # ------------------------------------------------------------------
    def test_restore_applies_saved_agent(self):
        """A session saved under a custom agent switches back to it on
        restore, silently: the status bar reports the agent, so no extra
        "switched to" line is printed."""
        tui, buf = make_tui()
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "session.md")
            with open(path, "w", encoding="utf-8") as f:
                f.write(
                    "**user**: hi\n\n**assistant**: hello\n\n;; Local Variables:\n"
                    ";; python-agent-harness--model: fake\n"
                    ";; python-agent-harness--agent: 'reviewer'\n"
                    ";; End:\n"
                )
            tui._run_restore(path)
        out = buf.getvalue()
        self.assertNotIn("switched", out)
        self.assertNotIn("agent=reviewer", out)
        self.assertIn("code reviewer", tui.session.system_prompt)
        self.assertEqual(tui.session.store.agent, "reviewer")

    def test_restore_without_agent_metadata_keeps_current(self):
        """Old session files (no agent metadata) restore cleanly: the
        active agent stays untouched and no warning is printed."""
        tui, buf = make_tui()
        tui.session.store.agent = "reviewer"
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "old.md")
            with open(path, "w", encoding="utf-8") as f:
                f.write(
                    "**user**: hi\n\n;; Local Variables:\n"
                    ";; python-agent-harness--model: fake\n"
                    ";; End:\n"
                )
            tui._run_restore(path)
        out = buf.getvalue()
        self.assertNotIn("switched", out)
        self.assertNotIn("warning", out)
        self.assertEqual(tui.session.store.agent, "reviewer")

    def test_restore_unknown_agent_warns_and_keeps_current(self):
        """An agent name that no longer exists produces a warning, leaves
        the current agent active, and the history is still restored."""
        tui, buf = make_tui()
        before_prompt = tui.session.system_prompt
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "session.md")
            with open(path, "w", encoding="utf-8") as f:
                f.write(
                    "**user**: hi\n\n;; Local Variables:\n"
                    ";; python-agent-harness--model: fake\n"
                    ";; python-agent-harness--agent: 'no-such-agent'\n"
                    ";; End:\n"
                )
            tui._run_restore(path)
        out = buf.getvalue()
        self.assertIn("warning: unknown agent", out)
        self.assertEqual(tui.session.system_prompt, before_prompt)
        # conversation history restored regardless
        self.assertEqual([m.text() for m in tui.session.last_messages], ["hi"])
        self.assertIn("restored:", out)

    def test_restore_model_via_matching_profile(self):
        """A saved raw model name matching a profile's model field switches
        through the profile (fixing base_url etc. together with the name)."""
        tui, buf = make_tui()
        tui.session.llm_settings = {"model": "start-model", "stream": True}
        tui.session.model_profiles = {"deepseek": {"model": "ds-chat", "base_url": "https://ds/v1"}}
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "session.md")
            with open(path, "w", encoding="utf-8") as f:
                f.write(
                    "**user**: hi\n\n;; Local Variables:\n"
                    ";; python-agent-harness--model: 'ds-chat'\n"
                    ";; End:\n"
                )
            tui._run_restore(path)
        self.assertEqual(tui.session.model, "ds-chat")
        self.assertEqual(tui.session.client.model, "ds-chat")
        self.assertEqual(tui.session.client.base_url, "https://ds/v1")
        self.assertNotIn("switched", buf.getvalue())

    def test_restore_default_model_via_pseudo_profile(self):
        """A saved model equal to the session-start default restores the
        original llm settings through the ``default`` pseudo-profile,
        even after the current session drifted to another profile."""
        tui, buf = make_tui()
        tui.session.llm_settings = {"model": "start-model", "stream": True}
        tui.session.model_profiles = {"other": {"model": "other-model", "base_url": "https://o/v1"}}
        tui.session.switch_model("other")
        self.assertEqual(tui.session.model, "other-model")
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "session.md")
            with open(path, "w", encoding="utf-8") as f:
                f.write(
                    "**user**: hi\n\n;; Local Variables:\n"
                    ";; python-agent-harness--model: 'start-model'\n"
                    ";; End:\n"
                )
            tui._run_restore(path)
        self.assertEqual(tui.session.model, "start-model")
        self.assertNotIn("switched", buf.getvalue())

    def test_restore_model_without_match_keeps_current(self):
        """A saved model with no profile-name or profile-model match warns
        and keeps the current model; the history is still restored."""
        tui, buf = make_tui()
        tui.session.llm_settings = {"model": "start-model", "stream": True}
        tui.session.model_profiles = {}
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "session.md")
            with open(path, "w", encoding="utf-8") as f:
                f.write(
                    "**user**: hi\n\n;; Local Variables:\n"
                    ";; python-agent-harness--model: 'mystery-model'\n"
                    ";; End:\n"
                )
            tui._run_restore(path)
        out = buf.getvalue()
        self.assertIn("no matching profile", out)
        self.assertEqual(tui.session.model, "fake")  # make_tui's model
        self.assertEqual([m.text() for m in tui.session.last_messages], ["hi"])

    def test_restore_saved_agent_and_model_together(self):
        """Full save/restore round trip: agent and model from the saved
        metadata are both applied on top of the restored history."""
        tui, buf = make_tui()
        tui.session.llm_settings = {"model": "start-model", "stream": True}
        tui.session.model_profiles = {"glm": {"model": "glm-5.2", "base_url": "https://glm/v1"}}
        # simulate a saved session: save with active agent + profile model
        tui.session.switch_agent("reviewer")
        tui.session.switch_model("glm")
        saved_text = tui.session._conversation_text(tui.session.last_messages)
        saved_meta = tui.session.store.metadata_block()
        self.assertIn("python-agent-harness--agent: 'reviewer'", saved_meta)
        # fresh session, restore from the saved text
        tui2, buf2 = make_tui()
        tui2.session.llm_settings = {"model": "start-model", "stream": True}
        tui2.session.model_profiles = dict(tui.session.model_profiles)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "session.md")
            with open(path, "w", encoding="utf-8") as f:
                f.write(saved_text + "\n\n" + saved_meta + "\n")
            tui2._run_restore(path)
        self.assertIn("code reviewer", tui2.session.system_prompt)
        self.assertEqual(tui2.session.model, "glm-5.2")
        self.assertEqual(tui2.session.client.base_url, "https://glm/v1")
        out = buf2.getvalue()
        self.assertNotIn("switched", out)
        self.assertNotIn("agent=reviewer", out)
        self.assertIn("restored:", out)

    def test_restore_drops_system_and_tool_blocks(self):
        """``**system**:`` and ``**tool**:`` blocks in a saved body are
        dropped: a restored system message would duplicate the live
        prompt, a restored tool message would be API-invalid."""
        tui, buf = make_tui()
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "session.md")
            with open(path, "w", encoding="utf-8") as f:
                f.write(
                    "**system**: stale prompt\n\n"
                    "**user**: hi\n\n"
                    "**tool**: stale tool output\n\n"
                    "**assistant**: hello"
                )
            tui._run_restore(path)
        roles = [m.role for m in tui.session.last_messages]
        self.assertEqual(roles, ["user", "assistant"])

    def test_restore_switches_input_history_to_saved_project(self):
        """/restore of a session saved under another project points the
        prompt session's Up/Down recall at that project's history file
        (session + default buffer), not the startup project's."""
        from python_agent_harness.tui.input import _history_path

        tui, buf = make_tui()
        startup_project = str(tui._controller.project_dir)
        saved_project = "/some/other/project"
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "session.md")
            with open(path, "w", encoding="utf-8") as f:
                f.write(
                    "**user**: hi\n\n;; Local Variables:\n"
                    f";; python-agent-harness--project-dir: {saved_project!r}\n"
                    ";; End:\n"
                )
            tui._run_restore(path)
        expected = _history_path(saved_project)
        self.assertEqual(tui.prompt_session.history.filename, expected)
        self.assertEqual(tui.prompt_session.default_buffer.history.filename, expected)
        self.assertNotEqual(expected, _history_path(startup_project))

    def test_new_after_restore_switches_input_history_back(self):
        """/new starts a session in the startup project, so Up/Down recall
        must leave the restored project's history."""
        from python_agent_harness.tui.input import _history_path

        tui, _ = make_tui()
        startup_project = str(tui._controller.project_dir)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "session.md")
            with open(path, "w", encoding="utf-8") as f:
                f.write(
                    "**user**: hi\n\n;; Local Variables:\n"
                    ";; python-agent-harness--project-dir: '/some/other/project'\n"
                    ";; End:\n"
                )
            tui._run_restore(path)
        tui._handle_slash("/new")
        expected = _history_path(startup_project)
        self.assertEqual(tui.prompt_session.history.filename, expected)
        self.assertEqual(tui.prompt_session.default_buffer.history.filename, expected)

    def test_restore_without_project_metadata_keeps_input_history(self):
        """A session file without project metadata (old format) leaves
        the prompt session's input history untouched."""
        tui, buf = make_tui()
        before = tui.prompt_session.history.filename
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "session.md")
            with open(path, "w", encoding="utf-8") as f:
                f.write("**user**: hi\n\n;; Local Variables:\n;; End:\n")
            tui._run_restore(path)
        self.assertEqual(tui.prompt_session.history.filename, before)
        self.assertEqual(tui.prompt_session.default_buffer.history.filename, before)

    def test_find_session_by_title(self):
        """Title lookup: exact basename, .md-less, substring and
        derived-title matches; unmatched queries return None."""
        with tempfile.TemporaryDirectory() as d:
            dash = os.path.join(d, "fix-bugs_250101000000.md")
            spaced = os.path.join(d, "Add feature_250101000001.md")
            for f in (dash, spaced):
                open(f, "w", encoding="utf-8").close()
            files = [dash, spaced]
            with mock.patch(
                "python_agent_harness.tui.commands.SessionPersistence.list_sessions",
                return_value=files,
            ):
                # exact basename match (with and without .md)
                self.assertEqual(
                    find_session_by_title("Add feature_250101000001.md"),
                    spaced,
                )
                self.assertEqual(find_session_by_title("add feature_250101000001"), spaced)
                # filename substring match
                self.assertEqual(find_session_by_title("fix-bugs"), dash)
                self.assertEqual(find_session_by_title("feature"), spaced)
                # derived-title match (dashes -> spaces)
                self.assertEqual(find_session_by_title("fix bugs"), dash)
                self.assertIsNone(find_session_by_title("nothing here"))

    # ------------------------------------------------------------------
    # /model paths
    # ------------------------------------------------------------------
    def test_model_list_always_includes_default(self):
        """The numbered list always shows ``default`` first followed by
        every profile, so the count stays stable across switches and
        the original model stays selectable."""
        tui, buf = make_tui()
        tui.session.model_profiles = {
            "deepseek": {"model": "deepseek-chat"},
            "glm": {"model": "glm-5.2"},
        }
        tui.session.model = "glm-5.2"  # current model IS a profile
        names = tui._model_list_names()
        self.assertEqual(names, ["default", "deepseek", "glm"])
        # current model NOT in profiles -> same stable list
        tui.session.model = "elsewhere-model"
        names = tui._model_list_names()
        self.assertEqual(names, ["default", "deepseek", "glm"])

    def test_model_numbered_selection_matches_list(self):
        """``/model N`` picks the same entry the numbered list showed:
        ``1`` is always ``default``, then profiles in order."""
        tui, buf = make_tui()
        profiles = {
            "deepseek": {"model": "deepseek-chat"},
            "glm": {"model": "glm-5.2"},
        }
        tui.session.model_profiles = dict(profiles)
        tui.session.llm_settings = {"model": "gpt-5-mini", "base_url": "https://default"}
        tui.session.model = "glm-5.2"  # current IS a profile (index 3)
        with mock.patch(
            "python_agent_harness.tui.commands.config.load_models_config", return_value=profiles
        ):
            # 1 == default: switches back to the original model
            with mock.patch.object(tui, "_model_switch_by_name") as switch:
                tui._run_model_command("1")
            switch.assert_called_once_with("default")
            buf.truncate(0)
            with mock.patch.object(tui, "_model_switch_by_name") as switch:
                tui._run_model_command("2")
            switch.assert_called_once_with("deepseek")
            buf.truncate(0)
            with mock.patch.object(tui, "_model_switch_by_name") as switch:
                tui._run_model_command("3")
            switch.assert_called_once_with("glm")
            buf.truncate(0)
            # back on the default model: 1 == default -> already using
            tui.session.model = "gpt-5-mini"
            with mock.patch.object(tui, "_model_switch_by_name") as switch:
                tui._run_model_command("1")
            switch.assert_not_called()
            self.assertIn("Already using this model", buf.getvalue())
            buf.truncate(0)
            with mock.patch.object(tui, "_model_switch_by_name") as switch:
                tui._run_model_command("2")
            switch.assert_called_once_with("deepseek")

    def test_model_interactive_selection_can_switch_back_to_default(self):
        """The interactive selection can switch back to the original
        default model after switching to a profile."""
        tui, buf = make_tui()
        profiles = {"deepseek": {"model": "deepseek-chat"}}
        tui.session.model_profiles = dict(profiles)
        tui.session.llm_settings = {"model": "gpt-5-mini", "base_url": "https://default"}
        tui.session.model = "deepseek-chat"
        with (
            mock.patch("builtins.input", return_value="1"),
            mock.patch(
                "python_agent_harness.tui.commands.config.load_models_config", return_value=profiles
            ),
            mock.patch.object(tui, "_model_switch_by_name") as switch,
        ):
            tui._run_model_command("")
        switch.assert_called_once_with("default")

    def test_model_switch_by_name(self):
        """``/model <name>`` switches via the session without printing a
        confirmation: the input prompt's "model >" prefix already shows
        the active model."""
        tui, buf = make_tui()
        profiles = {"deepseek": {"model": "deepseek-chat"}}
        tui.session.model_profiles = dict(profiles)
        with (
            mock.patch(
                "python_agent_harness.tui.commands.config.load_models_config", return_value=profiles
            ),
            mock.patch.object(tui.session, "switch_model", return_value=(True, "switched")) as sw,
        ):
            tui._run_model_command("deepseek")
        sw.assert_called_once_with("deepseek")
        self.assertNotIn("switched", buf.getvalue())

    def test_model_reloads_profiles_from_config_each_call(self):
        """``/model`` re-reads the config file on every call, so a
        profile added mid-session shows up and is switchable without
        restarting, and ``default`` stays available with none set."""
        tui, buf = make_tui()
        # no profiles configured: default is still listed
        with (
            mock.patch(
                "python_agent_harness.tui.commands.config.load_models_config", return_value={}
            ),
            mock.patch("builtins.input", return_value=""),
        ):
            tui._run_model_command("")
        self.assertIn("default", buf.getvalue())
        self.assertIn("none configured", buf.getvalue())
        buf.truncate(0)
        # profile added to the config file mid-session -> visible next call
        new_profiles = {"new": {"model": "new-model", "base_url": "https://new/v1"}}
        with (
            mock.patch(
                "python_agent_harness.tui.commands.config.load_models_config",
                return_value=new_profiles,
            ),
            mock.patch("builtins.input", return_value=""),
        ):
            tui._run_model_command("")
        self.assertIn("new", buf.getvalue())
        buf.truncate(0)
        # and switchable by name immediately
        with mock.patch(
            "python_agent_harness.tui.commands.config.load_models_config", return_value=new_profiles
        ):
            tui._run_model_command("new")
        self.assertEqual(tui.session.model, "new-model")
        self.assertEqual(tui.session.client.base_url, "https://new/v1")


class TestTuiCommandsExtra(unittest.TestCase):
    """Remaining branches: /model + /agent interactive flows, /help with
    no custom commands, kickoff attachments, image placeholders,
    _run_with_status terminal modes, agent listing/switching, and the
    /restore warning paths."""

    # ------------------------------------------------------------------
    # slash dispatch
    # ------------------------------------------------------------------
    def test_slash_dispatch_routes_model_and_agent(self):
        tui, _ = make_tui()
        with (
            mock.patch.object(tui, "_run_model_command") as model,
            mock.patch.object(tui, "_run_agent_command") as agent,
        ):
            self.assertFalse(tui._handle_slash("/model deepseek"))
            model.assert_called_once_with("deepseek")
            self.assertFalse(tui._handle_slash("/agent planner"))
            agent.assert_called_once_with("planner")

    def test_help_without_custom_commands(self):
        """With no custom commands the help omits the custom block —
        exercising the empty-custom branch of the listing."""
        tui, buf = make_tui()
        with mock.patch(
            "python_agent_harness.session.commands.load_custom_commands", return_value=[]
        ):
            tui._handle_slash("/help")
        out = buf.getvalue()
        self.assertIn("/sessions", out)
        self.assertIn("Ctrl-D or /exit quits.", out)

    # ------------------------------------------------------------------
    # kickoff attachments + image placeholders
    # ------------------------------------------------------------------
    def test_kickoff_attachments_and_reference_errors(self):
        """@file references in the kickoff become message parts; failed
        references are reported but the run still proceeds."""
        from python_agent_harness.core.models import TextPart

        tui, buf = make_tui()
        tui.conversation_history = []
        tui.session.last_messages = []
        captured = {}

        def fake_start(text, system=None, restore=None):
            captured["text"] = text

        attached = TextPart(text="[attached file contents]")
        bad = mock.Mock()
        bad.path = "missing.png"
        bad.message = "no such file"
        with (
            mock.patch(
                "python_agent_harness.tui.commands.parse_at_references",
                return_value=("do the task", [mock.Mock(part=attached)], [bad]),
            ),
            mock.patch.object(tui, "_start_agent", side_effect=fake_start),
        ):
            tui._run_slash_command("init", "")
        self.assertIn("@missing.png: no such file", buf.getvalue())
        content = captured["text"].content
        self.assertIsInstance(content, list)
        self.assertEqual(content[0].text, "do the task")
        self.assertIs(content[-1], attached)

    def test_conversation_text_image_placeholder(self):
        """Messages with image parts get a placeholder line recording the
        image count and sources (so a saved session shows what was
        attached)."""
        from python_agent_harness.core.models import ImagePart, TextPart

        tui, _ = make_tui()
        tui.session.last_messages = [
            Message(
                role="user",
                content=[
                    TextPart(text="look at this"),
                    ImagePart(data=b"x", path="/tmp/shot.png"),
                    ImagePart(url="https://example.com/i.png"),
                ],
            ),
        ]
        text = tui._conversation_text()
        self.assertIn("2 image", text)
        self.assertIn("/tmp/shot.png", text)
        self.assertIn("https://example.com/i.png", text)
        self.assertIn("look at this", text)

    # ------------------------------------------------------------------
    # _run_with_status: terminal modes
    # ------------------------------------------------------------------
    def test_run_with_status_dumb_terminal_loop(self):
        """In a dumb terminal the status bar is printed per poll instead
        of using rich's Live region."""
        import threading
        import time as _time

        from rich.console import Console

        tui, buf = make_tui()
        done = threading.Event()

        def worker() -> None:
            _time.sleep(0.15)
            done.set()

        with mock.patch.object(
            Console, "is_dumb_terminal", new_callable=mock.PropertyMock, return_value=True
        ):
            tui._run_with_status(worker, status_text=" ⏳ working", cancel_message="cancelled")
        self.assertTrue(done.is_set())
        self.assertFalse(tui.agent_running)
        # spinner ticks don't reprint an unchanged status line
        self.assertEqual(buf.getvalue().count("working"), 1)

    def test_run_with_status_dumb_terminal_reprints_on_change(self):
        import threading

        from rich.console import Console

        tui, buf = make_tui()
        changed = threading.Event()

        def worker() -> None:
            with tui.lock:
                tui.status = " ⏳ phase two"
            tui._data_event.set()
            changed.wait(2)

        def wait(timeout=None):
            changed.set()
            return True

        with (
            mock.patch.object(
                Console, "is_dumb_terminal", new_callable=mock.PropertyMock, return_value=True
            ),
            mock.patch.object(tui._data_event, "wait", side_effect=wait),
        ):
            tui._run_with_status(worker, status_text=" ⏳ phase one", cancel_message="x")
        out = buf.getvalue()
        self.assertEqual(out.count("phase two"), 1)
        self.assertEqual(tui.status, "")

    def test_run_with_status_keyboard_interrupt_reports_cancel(self):
        import time as _time

        tui, buf = make_tui()

        def worker() -> None:
            _time.sleep(0.3)

        with mock.patch.object(tui._data_event, "wait", side_effect=KeyboardInterrupt):
            tui._run_with_status(worker, status_text="x", cancel_message="aborted!")
        self.assertIn("aborted!", buf.getvalue())
        self.assertFalse(tui.agent_running)

    def test_refresh_model_profiles_reports_bad_config(self):
        tui, buf = make_tui()
        tui.session.model_profiles = {"keep": {"model": "m"}}
        with mock.patch(
            "python_agent_harness.tui.commands.config.load_models_config",
            side_effect=ValueError("bad config"),
        ):
            tui._refresh_model_profiles()
        self.assertIn("bad config", buf.getvalue())
        self.assertEqual(tui.session.model_profiles, {"keep": {"model": "m"}})

    def test_model_switch_by_name_failure_reported(self):
        tui, buf = make_tui()
        with mock.patch.object(
            tui.session, "switch_model", return_value=(False, "no such profile")
        ):
            tui._model_switch_by_name("nope")
        self.assertIn("no such profile", buf.getvalue())

    # ------------------------------------------------------------------
    # /model interactive flows
    # ------------------------------------------------------------------
    def _set_default_model(self, tui) -> None:
        profiles: dict = {}
        tui.session.model_profiles = dict(profiles)
        tui.session.llm_settings = {"model": "gpt-5-mini", "base_url": "https://default"}
        tui.session.model = "gpt-5-mini"

    def test_model_interactive_already_default(self):
        tui, buf = make_tui()
        self._set_default_model(tui)
        with (
            mock.patch(
                "python_agent_harness.tui.commands.config.load_models_config", return_value={}
            ),
            mock.patch("builtins.input", return_value="1"),
        ):
            tui._run_model_command("")
        self.assertIn("Already using this model", buf.getvalue())

    def test_model_interactive_invalid_number(self):
        tui, buf = make_tui()
        self._set_default_model(tui)
        with (
            mock.patch(
                "python_agent_harness.tui.commands.config.load_models_config", return_value={}
            ),
            mock.patch("builtins.input", return_value="99"),
        ):
            tui._run_model_command("")
        self.assertIn("Invalid selection: 99", buf.getvalue())

    def test_model_interactive_name_switches(self):
        tui, buf = make_tui()
        self._set_default_model(tui)
        with (
            mock.patch(
                "python_agent_harness.tui.commands.config.load_models_config", return_value={}
            ),
            mock.patch("builtins.input", return_value="some-model"),
            mock.patch.object(tui, "_model_switch_by_name") as switch,
        ):
            tui._run_model_command("")
        switch.assert_called_once_with("some-model")

    def test_model_interactive_eof_is_silent(self):
        tui, buf = make_tui()
        self._set_default_model(tui)
        with (
            mock.patch(
                "python_agent_harness.tui.commands.config.load_models_config", return_value={}
            ),
            mock.patch("builtins.input", side_effect=EOFError),
        ):
            tui._run_model_command("")  # must not raise
        self.assertNotIn("cancelled", buf.getvalue())

    def test_model_interactive_keyboard_interrupt_cancels(self):
        tui, buf = make_tui()
        self._set_default_model(tui)
        with (
            mock.patch(
                "python_agent_harness.tui.commands.config.load_models_config", return_value={}
            ),
            mock.patch("builtins.input", side_effect=KeyboardInterrupt),
        ):
            tui._run_model_command("")
        self.assertIn("cancelled", buf.getvalue())

    def test_model_numeric_arg_out_of_range(self):
        tui, buf = make_tui()
        self._set_default_model(tui)
        with mock.patch(
            "python_agent_harness.tui.commands.config.load_models_config", return_value={}
        ):
            tui._run_model_command("99")
        self.assertIn("Invalid selection: 99", buf.getvalue())

    # ------------------------------------------------------------------
    # /summary fallback
    # ------------------------------------------------------------------
    def test_summary_with_contentless_last_message_prints_status(self):
        tui, buf = make_tui()
        with mock.patch.object(
            tui.session, "summarize_conversation", return_value="Summary appended."
        ):
            tui.session.last_messages = [Message(role="assistant", content="")]
            tui._run_summary()
        self.assertIn("Summary appended.", buf.getvalue())

    # ------------------------------------------------------------------
    # /agent command
    # ------------------------------------------------------------------
    def test_refresh_agent_profiles_discovers(self):
        tui, _ = make_tui()
        with mock.patch(
            "python_agent_harness.tui.commands.discover_agents",
            return_value={"planner": "/p/planner.md"},
        ):
            tui._refresh_agent_profiles()
        self.assertEqual(tui._discovered_agents, {"planner": "/p/planner.md"})
        self.assertEqual(tui._agent_list_names(), ["default", "planner"])

    def test_agent_switch_by_name_success_and_failure(self):
        """A successful switch prints nothing (the status bar shows the
        active agent); a failure still reports the reason."""
        tui, buf = make_tui()
        with mock.patch.object(tui.session, "switch_agent", return_value=(True, "agent ok")):
            tui._agent_switch_by_name("planner")
        self.assertNotIn("agent ok", buf.getvalue())
        buf.truncate(0)
        with mock.patch.object(tui.session, "switch_agent", return_value=(False, "no agent")):
            tui._agent_switch_by_name("nope")
        self.assertIn("no agent", buf.getvalue())

    def test_agent_switch_reports_agent_switched(self):
        """A successful switch emits ``agent-switched`` (so the render
        loop wakes and the bar redraws) without touching the idle status
        -- the generic notify branch would turn it into " running"; a
        failed switch emits nothing."""
        tui, _ = make_tui()
        tui._data_event.clear()
        with (
            mock.patch.object(tui, "_on_notify") as notify,
            mock.patch.object(tui.session, "switch_agent", return_value=(True, "ok")),
        ):
            tui._agent_switch_by_name("planner")
        notify.assert_called_once_with("agent-switched")

        tui2, _ = make_tui()
        tui2._data_event.clear()
        tui2.status = " idle"
        tui2._on_notify("agent-switched")
        self.assertEqual(tui2.status, " idle")
        self.assertTrue(tui2._data_event.is_set())

        with (
            mock.patch.object(tui, "_on_notify") as notify,
            mock.patch.object(tui.session, "switch_agent", return_value=(False, "nope")),
        ):
            tui._agent_switch_by_name("planner")
        notify.assert_not_called()

    def test_agent_command_lists_without_agents(self):
        tui, buf = make_tui()
        with (
            mock.patch("python_agent_harness.tui.commands.discover_agents", return_value={}),
            mock.patch("builtins.input", return_value=""),
        ):
            tui._run_agent_command("")
        out = buf.getvalue()
        self.assertIn("Available agent profiles", out)
        self.assertIn("none found", out)

    def test_agent_command_lists_without_active_marker(self):
        """/agent lists profiles without an active marker (the status
        bar already shows the active agent, and /model has no marker)."""
        tui, buf = make_tui()
        with (
            mock.patch(
                "python_agent_harness.tui.commands.discover_agents",
                return_value={"planner": "/p/planner.md"},
            ),
            mock.patch("builtins.input", return_value=""),
        ):
            tui._run_agent_command("")
        out = buf.getvalue()
        self.assertIn("1) default — agent.md", out)
        self.assertIn("2) planner — /p/planner.md", out)
        self.assertNotIn("← active", out)

        buf.truncate(0)
        tui.session.store.agent = "planner"
        with (
            mock.patch(
                "python_agent_harness.tui.commands.discover_agents",
                return_value={"planner": "/p/planner.md"},
            ),
            mock.patch("builtins.input", return_value=""),
        ):
            tui._run_agent_command("")
        out = buf.getvalue()
        self.assertIn("1) default — agent.md", out)
        self.assertIn("2) planner — /p/planner.md", out)
        self.assertNotIn("← active", out)

    def test_agent_command_warns_when_active_file_vanished(self):
        """An active agent whose prompt file disappeared is reported
        instead of silently listing nothing as active."""
        tui, buf = make_tui()
        tui.session.store.agent = "gone"
        with (
            mock.patch("python_agent_harness.tui.commands.discover_agents", return_value={}),
            mock.patch("builtins.input", return_value=""),
        ):
            tui._run_agent_command("")
        self.assertIn("active agent gone no longer found on disk", buf.getvalue())

    def test_agent_command_interactive_number(self):
        tui, buf = make_tui()
        with (
            mock.patch(
                "python_agent_harness.tui.commands.discover_agents",
                return_value={"planner": "/p/planner.md"},
            ),
            mock.patch("builtins.input", return_value="2"),
            mock.patch.object(tui, "_agent_switch_by_name") as switch,
        ):
            tui._run_agent_command("")
        switch.assert_called_once_with("planner")

    def test_agent_command_interactive_invalid_number(self):
        tui, buf = make_tui()
        with (
            mock.patch("python_agent_harness.tui.commands.discover_agents", return_value={}),
            mock.patch("builtins.input", return_value="9"),
        ):
            tui._run_agent_command("")
        self.assertIn("Invalid selection: 9", buf.getvalue())

    def test_agent_command_interactive_name(self):
        tui, buf = make_tui()
        with (
            mock.patch("python_agent_harness.tui.commands.discover_agents", return_value={}),
            mock.patch("builtins.input", return_value="planner"),
            mock.patch.object(tui, "_agent_switch_by_name") as switch,
        ):
            tui._run_agent_command("")
        switch.assert_called_once_with("planner")

    def test_agent_command_interactive_eof_and_interrupt(self):
        tui, buf = make_tui()
        with (
            mock.patch("python_agent_harness.tui.commands.discover_agents", return_value={}),
            mock.patch("builtins.input", side_effect=EOFError),
        ):
            tui._run_agent_command("")  # silent
        with (
            mock.patch("python_agent_harness.tui.commands.discover_agents", return_value={}),
            mock.patch("builtins.input", side_effect=KeyboardInterrupt),
        ):
            tui._run_agent_command("")
        self.assertIn("cancelled", buf.getvalue())

    def test_agent_command_numeric_and_named_arg(self):
        tui, buf = make_tui()
        with (
            mock.patch(
                "python_agent_harness.tui.commands.discover_agents",
                return_value={"planner": "/p/planner.md"},
            ),
            mock.patch.object(tui, "_agent_switch_by_name") as switch,
        ):
            tui._run_agent_command("1")
        switch.assert_called_once_with("default")
        switch.reset_mock()
        with mock.patch(
            "python_agent_harness.tui.commands.discover_agents",
            return_value={"planner": "/p/planner.md"},
        ):
            tui._run_agent_command("99")
        self.assertIn("Invalid selection: 99", buf.getvalue())
        buf.truncate(0)
        with (
            mock.patch(
                "python_agent_harness.tui.commands.discover_agents",
                return_value={"planner": "/p/planner.md"},
            ),
            mock.patch.object(tui, "_agent_switch_by_name") as switch,
        ):
            tui._run_agent_command("planner")
        switch.assert_called_once_with("planner")

    def test_agent_unicode_digit_selection_not_treated_as_number(self):
        """'²'.isdigit() is True but int('²') raises ValueError: a
        superscript-digit argument must fall through to the name path
        ("unknown agent") instead of crashing the command loop."""
        tui, buf = make_tui()
        with mock.patch("python_agent_harness.tui.commands.discover_agents", return_value={}):
            tui._run_agent_command("²")
        self.assertIn("unknown agent: ²", buf.getvalue())
        buf.truncate(0)
        with (
            mock.patch("python_agent_harness.tui.commands.discover_agents", return_value={}),
            mock.patch("builtins.input", return_value="²"),
        ):
            tui._run_agent_command("")
        self.assertIn("unknown agent: ²", buf.getvalue())

    def test_model_unicode_digit_selection_not_treated_as_number(self):
        """Same int()/isdigit() mismatch for /model arguments."""
        tui, buf = make_tui()
        with mock.patch(
            "python_agent_harness.tui.commands.config.load_models_config", return_value={}
        ):
            tui._run_model_command("²")
        self.assertIn("unknown model: ²", buf.getvalue())

    # ------------------------------------------------------------------
    # /restore warning paths
    # ------------------------------------------------------------------
    def test_restore_bad_round_times_metadata_tolerated(self):
        tui, buf = make_tui()
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "session.md")
            with open(path, "w", encoding="utf-8") as f:
                f.write(
                    "**user**: hello\n\n;; Local Variables:\n"
                    ";; python-agent-harness--round-times: not-a-number\n"
                    ";; End:\n"
                )
            tui._run_restore(path)
        self.assertIn("restored:", buf.getvalue())
        self.assertEqual(tui._round_times, [])

    def test_restore_agent_switch_exception_warns(self):
        tui, buf = make_tui()
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "session.md")
            with open(path, "w", encoding="utf-8") as f:
                f.write(
                    "**user**: hello\n\n;; Local Variables:\n"
                    ";; python-agent-harness--agent: planner\n"
                    ";; End:\n"
                )
            with mock.patch.object(tui.session, "switch_agent", side_effect=RuntimeError("boom")):
                tui._run_restore(path)
        self.assertIn("could not restore agent: boom", buf.getvalue())

    def test_restore_model_switch_exception_warns(self):
        tui, buf = make_tui()
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "session.md")
            with open(path, "w", encoding="utf-8") as f:
                f.write(
                    "**user**: hello\n\n;; Local Variables:\n"
                    ";; python-agent-harness--model: other-model\n"
                    ";; End:\n"
                )
            with mock.patch.object(tui.session, "switch_model", side_effect=RuntimeError("boom")):
                tui._run_restore(path)
        self.assertIn("could not restore model: boom", buf.getvalue())


class TestModelHealthProbe(unittest.TestCase):
    """``/model`` health probes must target each profile's own model."""

    def _tui(self):
        tui, buf = make_tui()
        tui.session.llm_settings = {
            "model": "gpt-5-mini",
            "base_url": "https://default/v1/",
            "api_key": "default-key",
        }
        tui.session.model_profiles = {
            "deepseek": {"model": "deepseek-chat", "base_url": "https://ds/v1"},
            "inherit": {"model": "other-model"},
            "nomodel": {"base_url": "https://nm/v1"},
        }
        return tui, buf

    def test_resolve_default(self):
        tui, _ = self._tui()
        self.assertEqual(
            tui._resolve_profile_endpoint("default"),
            ("https://default/v1", "default-key", "gpt-5-mini"),
        )

    def test_resolve_profile_overrides_and_inherits(self):
        tui, _ = self._tui()
        self.assertEqual(
            tui._resolve_profile_endpoint("deepseek"),
            ("https://ds/v1", "default-key", "deepseek-chat"),
        )
        self.assertEqual(
            tui._resolve_profile_endpoint("inherit"),
            ("https://default/v1", "default-key", "other-model"),
        )
        # profile without a model inherits the main llm model
        self.assertEqual(tui._resolve_profile_endpoint("nomodel")[2], "gpt-5-mini")

    def test_resolve_falls_back_to_session_model(self):
        tui, _ = make_tui()
        tui.session.llm_settings = {}
        self.assertEqual(
            tui._resolve_profile_endpoint("default"),
            ("http://127.0.0.1:1/v1", "x", "fake"),
        )

    def test_probe_uses_each_profiles_model(self):
        tui, _ = self._tui()
        probed: list[tuple[str, str]] = []

        def fake_check(client_self, timeout=15.0):
            probed.append((client_self.base_url, client_self.model))
            return client_self.model != "other-model", "x"

        with mock.patch("python_agent_harness.llm.client.Client.check_health", fake_check):
            res = tui._probe_model_availability(["default", "deepseek", "inherit"])
        self.assertCountEqual(
            probed,
            [
                ("https://default/v1", "gpt-5-mini"),
                ("https://ds/v1", "deepseek-chat"),
                ("https://default/v1", "other-model"),
            ],
        )
        self.assertTrue(res["default"][0])
        self.assertTrue(res["deepseek"][0])
        self.assertFalse(res["inherit"][0])

    def test_probe_missing_base_url_or_model(self):
        tui, _ = make_tui()
        tui.session.llm_settings = {"base_url": "", "model": "m"}
        tui.session.client.base_url = ""
        self.assertEqual(
            tui._probe_model_availability(["default"]), {"default": (False, "no base_url")}
        )
        tui.session.llm_settings = {"base_url": "https://x/v1", "model": ""}
        tui.session.model = ""
        self.assertEqual(
            tui._probe_model_availability(["default"]), {"default": (False, "no model")}
        )

    def test_probe_deadline_scales_with_profile_count(self):
        """Budget is ``per-profile × count`` and all probes share it, so a
        hung backend is reported as ``timeout`` once it expires."""
        import threading
        import time

        tui, _ = self._tui()
        release = threading.Event()

        def hang(client_self, timeout=15.0):
            release.wait(5)
            return True, "ok"

        with (
            mock.patch(
                "python_agent_harness.tui.commands.config.MODEL_HEALTH_TIMEOUT_PER_PROFILE", 0.1
            ),
            mock.patch("python_agent_harness.llm.client.Client.check_health", hang),
        ):
            start = time.monotonic()
            res = tui._probe_model_availability(["default", "deepseek", "inherit"])
            elapsed = time.monotonic() - start
        release.set()
        # 3 profiles × 0.1s: bounded by the scaled budget, not by count × RTT
        self.assertLess(elapsed, 1.0)
        self.assertEqual(set(res.values()), {(False, "timeout")})

    def test_probe_keeps_partial_results_in_into(self):
        """A caller interrupted by Ctrl-C keeps the probes that finished."""
        import threading
        import time

        tui, _ = self._tui()
        release = threading.Event()

        def check(client_self, timeout=15.0):
            if client_self.model == "deepseek-chat":
                return True, "ok"
            release.wait(5)
            return False, "slow"

        from python_agent_harness.tui.commands import _ProbeResults

        partial = _ProbeResults()
        with mock.patch("python_agent_harness.llm.client.Client.check_health", check):
            t = threading.Thread(
                target=tui._probe_model_availability,
                args=(["default", "deepseek", "inherit"], partial),
                daemon=True,
            )
            t.start()
            # read while the other probes are still blocked, as the
            # cancelled listing does
            deadline = time.monotonic() + 5
            while "deepseek" not in partial.snapshot() and time.monotonic() < deadline:
                time.sleep(0.01)
            snapshot = partial.snapshot()
        release.set()
        t.join(timeout=5)
        self.assertEqual(snapshot, {"deepseek": (True, "ok")})
        # once the probes finish, the collector holds every result
        self.assertEqual(partial.snapshot()["deepseek"], (True, "ok"))
        self.assertEqual(set(partial.snapshot()), {"default", "deepseek", "inherit"})
        self.assertEqual(len(partial), 3)

    def test_probe_passes_scaled_timeout_to_check_health(self):
        tui, _ = self._tui()
        seen: list[float] = []

        def record(client_self, timeout=15.0):
            seen.append(timeout)
            return True, "ok"

        with (
            mock.patch(
                "python_agent_harness.tui.commands.config.MODEL_HEALTH_TIMEOUT_PER_PROFILE", 3.0
            ),
            mock.patch("python_agent_harness.llm.client.Client.check_health", record),
        ):
            tui._probe_model_availability(["default", "deepseek"])
        self.assertEqual(seen, [6.0, 6.0])

    def test_model_list_shows_health_status(self):
        tui, buf = self._tui()
        profiles = dict(tui.session.model_profiles)
        health = {
            "default": (True, "ok"),
            "deepseek": (False, "HTTP 404: model not found"),
            "inherit": (True, "ok"),
            "nomodel": (True, "ok"),
        }
        with (
            mock.patch(
                "python_agent_harness.tui.commands.config.load_models_config",
                return_value=profiles,
            ),
            mock.patch.object(tui, "_probe_model_availability", return_value=health),
            mock.patch.object(tui, "_run_with_status", wraps=tui._run_with_status) as rws,
            mock.patch("builtins.input", return_value=""),
        ):
            tui._run_model_command("")
        out = buf.getvalue()
        # the progress tip goes to the status bar, not into the listing
        self.assertEqual(
            rws.call_args.kwargs["status_text"],
            " ⏳ Checking health of 4 profile(s) (up to 12s, Ctrl-C to cancel)...",
        )
        listing = out[out.index("Available model profiles") :]
        self.assertNotIn("Checking health", listing)
        self.assertEqual(tui.status, " idle")  # pre-probe status restored
        self.assertIn("✗ HTTP 404: model not found", out)
        self.assertIn("deepseek-chat @ https://ds/v1", out)

    def test_model_list_health_cancelled_keeps_checked_rows(self):
        """Ctrl-C stops the wait, but the profiles already probed keep their
        health column — even when the worker finishes while rows print."""
        import threading

        tui, buf = self._tui()
        profiles = dict(tui.session.model_profiles)
        tui.status = " auto-save failed"
        release = threading.Event()
        finished = threading.Event()

        def slow_probe(names, into=None):
            assert into is not None
            into.record("default", (True, "ok"))  # finished before the Ctrl-C
            release.wait(5)  # the remaining probes are still in flight
            finished.set()
            for n in names:
                into.record(n, (False, "late"))
            return into.snapshot()

        real_print = tui.console.print

        def print_and_release(renderable="", *args, **kwargs):
            # let the worker finish after the Ctrl-C but before the listing
            # snapshots the results
            if "health check cancelled" not in str(renderable):
                release.set()
                finished.wait(5)
            real_print(renderable, *args, **kwargs)

        with (
            mock.patch(
                "python_agent_harness.tui.commands.config.load_models_config",
                return_value=profiles,
            ),
            mock.patch.object(tui, "_probe_model_availability", side_effect=slow_probe),
            mock.patch.object(tui._data_event, "wait", side_effect=KeyboardInterrupt),
            mock.patch.object(tui.console, "print", side_effect=print_and_release),
            mock.patch("builtins.input", return_value=""),
        ):
            tui._run_model_command("")
        out = buf.getvalue()
        self.assertTrue(finished.is_set())
        self.assertIn("health check cancelled", out)
        self.assertIn("1 of 4 profile(s) checked before the cancel", out)
        self.assertIn("✓", out)  # the probe that finished is kept
        self.assertIn("deepseek-chat @ https://ds/v1\n", out)
        self.assertNotIn("✗", out)  # unprobed rows carry no status
        self.assertEqual(tui.status, " auto-save failed")

    def test_model_list_health_cancelled_before_any_result(self):
        """Ctrl-C before a single probe answered: no health column at all,
        and the note says so."""
        import threading

        tui, buf = self._tui()
        release = threading.Event()

        def slow_probe(names, into=None):
            release.wait(5)  # still in flight when the Ctrl-C arrives
            return {}

        with (
            mock.patch(
                "python_agent_harness.tui.commands.config.load_models_config",
                return_value=dict(tui.session.model_profiles),
            ),
            mock.patch.object(tui, "_probe_model_availability", side_effect=slow_probe),
            mock.patch.object(tui._data_event, "wait", side_effect=KeyboardInterrupt),
            mock.patch("builtins.input", return_value=""),
        ):
            tui._run_model_command("")
        release.set()
        out = buf.getvalue()
        self.assertIn("0 of 4 profile(s) checked before the cancel", out)
        self.assertIn("deepseek-chat @ https://ds/v1\n", out)
        self.assertNotIn("✓", out)
        self.assertNotIn("✗", out)

    def test_cancelled_probes_are_aborted(self):
        """Ctrl-C must abort the probe clients, not leave them parked in
        recv until their timeout: threads cannot be killed, sockets can.

        The probe-specific ``abort_probe`` is used (not ``abort``): it skips
        the pool rebuild that would cost a CA-bundle load per profile."""
        import threading
        import time

        tui, _ = self._tui()
        release = threading.Event()

        def hang(client_self, timeout=15.0):
            release.wait(5)
            return False, "slow"

        def run_and_cancel(worker, **kwargs):
            t = threading.Thread(target=worker, daemon=True)
            t.start()
            time.sleep(0.3)  # every probe has created (and tracked) its client
            return True  # as if _run_with_status caught KeyboardInterrupt

        with (
            mock.patch(
                "python_agent_harness.tui.commands.config.load_models_config",
                return_value=dict(tui.session.model_profiles),
            ),
            mock.patch("python_agent_harness.llm.client.Client.check_health", hang),
            mock.patch("python_agent_harness.llm.client.Client.abort") as abort,
            mock.patch("python_agent_harness.llm.client.Client.abort_probe") as abort_probe,
            mock.patch.object(tui, "_run_with_status", side_effect=run_and_cancel),
            mock.patch("builtins.input", return_value=""),
        ):
            tui._run_model_command("")
        release.set()
        # one abort per profile, all after the cancel
        self.assertEqual(abort_probe.call_count, 4)
        abort.assert_not_called()  # no pool rebuild on the cancel path

    def test_probe_results_untrack_finished_clients(self):
        """Only in-flight probes are aborted: a finished one must not be
        re-aborted (the client is closed right after it untracks)."""
        from python_agent_harness.tui.commands import _ProbeResults

        r = _ProbeResults()
        client = mock.Mock()
        r.track(client)
        r.untrack(client)
        r.abort_all()
        client.abort_probe.assert_not_called()
        # a fresh run: this collector has not been aborted yet
        r = _ProbeResults()
        r.track(client)
        r.abort_all()
        client.abort_probe.assert_called_once_with()
        # untracking an unknown client is a no-op, not an error
        r.untrack(mock.Mock())

    def test_probe_tracked_after_cancel_is_aborted_at_once(self):
        """A probe that starts after the cancel must not run to its timeout:
        tracking it raises the abort immediately (the slot would otherwise
        be published too late for abort_all to reach)."""
        from python_agent_harness.tui.commands import _ProbeResults

        r = _ProbeResults()
        first, late = mock.Mock(), mock.Mock()
        r.track(first)
        r.abort_all()
        first.abort_probe.assert_called_once_with()
        r.track(late)
        late.abort_probe.assert_called_once_with()
        first.abort_probe.assert_called_once_with()  # the earlier abort is not repeated
        r.untrack(late)  # it is still tracked, so it can still be dropped

    def test_cancelled_note_omitted_when_all_profiles_answered(self):
        """A Ctrl-C that lands after the last probe finished must not claim
        that some profiles are left unprobed."""
        tui, buf = self._tui()
        health = {n: (True, "ok") for n in ("default", "deepseek", "inherit", "nomodel")}

        def run_then_cancel(worker, **kwargs):
            worker()  # every probe completed before the interrupt landed
            return True

        with (
            mock.patch(
                "python_agent_harness.tui.commands.config.load_models_config",
                return_value=dict(tui.session.model_profiles),
            ),
            mock.patch.object(tui, "_probe_model_availability", return_value=health),
            mock.patch.object(tui, "_run_with_status", side_effect=run_then_cancel),
            mock.patch("builtins.input", return_value=""),
        ):
            tui._run_model_command("")
        out = buf.getvalue()
        self.assertNotIn("before the cancel", out)
        self.assertNotIn("unprobed", out)
        self.assertIn("✓", out)  # the completed results are still shown

    def test_model_list_status_bar_is_transient_and_restored(self):
        """The progress bar is erased afterwards (no frozen frame left
        above the listing) and the previous status comes back."""
        from rich.live import Live

        tui, _ = self._tui()
        profiles = dict(tui.session.model_profiles)
        tui.status = " error: boom"
        with (
            mock.patch(
                "python_agent_harness.tui.commands.config.load_models_config",
                return_value=profiles,
            ),
            mock.patch.object(tui, "_probe_model_availability", return_value={}),
            mock.patch("python_agent_harness.tui.commands.Live", wraps=Live) as live,
            mock.patch("builtins.input", return_value=""),
        ):
            tui._run_model_command("")
        self.assertTrue(live.call_args.kwargs["transient"])
        self.assertEqual(tui.status, " error: boom")

    def test_status_set_during_probe_is_not_overwritten(self):
        """A background ``_on_log`` (e.g. an MCP error) that lands while
        the probe runs survives the restore."""
        tui, _ = self._tui()
        tui.status = " done"

        def probe(names, into=None):
            tui._on_log("MCP: [srv] crashed")
            return {}

        with (
            mock.patch(
                "python_agent_harness.tui.commands.config.load_models_config",
                return_value=dict(tui.session.model_profiles),
            ),
            mock.patch.object(tui, "_probe_model_availability", side_effect=probe),
            mock.patch("builtins.input", return_value=""),
        ):
            tui._run_model_command("")
        self.assertEqual(tui.status, " MCP: [srv] crashed")

    def test_probe_exception_is_reported_in_row(self):
        """Exceptions outside httpx.HTTPError (InvalidURL, a missing CA
        file in Client()) are reported, not left to kill the thread."""
        import httpx

        tui, _ = self._tui()
        with mock.patch(
            "python_agent_harness.llm.client.Client.check_health",
            side_effect=httpx.InvalidURL("bad"),
        ):
            res = tui._probe_model_availability(["deepseek"])
        self.assertEqual(res, {"deepseek": (False, "error: InvalidURL")})
        tui.session.client.verify = "/nonexistent/ca.pem"
        res = tui._probe_model_availability(["deepseek"])
        self.assertEqual(res, {"deepseek": (False, "error: FileNotFoundError")})


class TestSessionCommandSequences(unittest.TestCase):
    """Multi-command sequences: /new -> /restore -> /clear and similar
    transitions that exercise the interaction between session reset,
    store reset, and TUI display state."""

    def test_new_then_restore_then_clear(self):
        """/new saves and starts fresh; /restore replaces the session;
        /clear then wipes it — each step must leave consistent state."""
        tui, _ = make_tui()
        gen0 = tui.session.run_generation

        tui._handle_slash("/new")
        self.assertIsNone(tui.session.store.file_path)
        self.assertEqual(tui.session.run_generation, gen0 + 1)
        self.assertEqual(tui.session.last_messages, [])
        self.assertEqual(tui.stream_text, "")
        self.assertEqual(tui._round_times, [])

        tui.session.last_messages = [Message(role="user", content="restored q")]
        path = tui.session.store.save("**user**: restored q")
        self.assertTrue(path and os.path.exists(path))
        tui._run_restore(path)
        self.assertEqual(tui.session.run_generation, gen0 + 2)
        self.assertEqual([m.text() for m in tui.session.last_messages], ["restored q"])
        self.assertEqual(tui.session.store.file_path, path)

        gen_before_clear = tui.session.run_generation
        tui._handle_slash("/clear")
        self.assertEqual(tui.session.run_generation, gen_before_clear + 1)
        self.assertEqual(tui.session.last_messages, [])
        self.assertEqual(tui.conversation_history, [])
        self.assertEqual(tui.stream_text, "")
        self.assertEqual(tui._round_times, [])
        self.assertEqual(tui.round_start, 0)
        self.assertTrue(tui._history_dirty)
        self.assertEqual(tui.session.store.file_path, path)

    def test_new_then_clear(self):
        """/new then /clear on the empty new session: no crash, no
        phantom save, state stays clean."""
        tui, _ = make_tui()
        tui._handle_slash("/new")
        self.assertIsNone(tui.session.store.file_path)

        tui._handle_slash("/clear")
        self.assertEqual(tui.session.last_messages, [])
        self.assertEqual(tui.conversation_history, [])
        self.assertIsNone(tui.session.store.file_path)
        self.assertEqual(tui.stream_text, "")

    def test_clear_then_new(self):
        """/clear then /new: clearing drops the conversation without
        saving, then /new on the empty session creates nothing."""
        tui, _ = make_tui()
        before = set(tui.session.store.list_sessions())

        tui._handle_slash("/clear")
        self.assertEqual(tui.session.last_messages, [])
        self.assertEqual(set(tui.session.store.list_sessions()), before)

        tui._handle_slash("/new")
        self.assertIsNone(tui.session.store.file_path)
        self.assertEqual(tui.session.last_messages, [])
        self.assertEqual(set(tui.session.store.list_sessions()), before)

    def test_new_then_new(self):
        """/new then /new again: the second /new has nothing to save
        and must not crash or create a phantom file."""
        tui, _ = make_tui()
        before = set(tui.session.store.list_sessions())

        tui._handle_slash("/new")
        saved1 = set(tui.session.store.list_sessions()) - before
        self.assertEqual(len(saved1), 1)

        tui._handle_slash("/new")
        saved2 = set(tui.session.store.list_sessions()) - before
        self.assertEqual(len(saved2), 1)
        self.assertIsNone(tui.session.store.file_path)
        self.assertEqual(tui.session.last_messages, [])

    def test_restore_then_new(self):
        """/restore then /new: the restored session is saved by /new
        (it has messages), and the store is repointed to no file."""
        tui, _ = make_tui()
        tui._handle_slash("/new")
        self.assertIsNone(tui.session.store.file_path)

        tui.session.last_messages = [Message(role="user", content="temp")]
        path = tui.session.store.save("**user**: temp")
        tui._run_restore(path)

        tui._handle_slash("/new")
        self.assertIsNone(tui.session.store.file_path)
        self.assertEqual(tui.session.last_messages, [])
        self.assertTrue(os.path.exists(path))

    def test_clear_then_restore(self):
        """/clear then /restore: clearing drops the conversation, then
        restore brings back a saved session — the store must point at
        the restored file, not the cleared one."""
        tui, _ = make_tui()
        tui._handle_slash("/new")
        tui.session.last_messages = [Message(role="user", content="to restore")]
        path = tui.session.store.save("**user**: to restore")

        tui._handle_slash("/clear")
        self.assertEqual(tui.session.last_messages, [])

        tui._run_restore(path)
        self.assertEqual(tui.session.store.file_path, path)
        self.assertEqual([m.text() for m in tui.session.last_messages], ["to restore"])

    def test_new_restore_clear_new(self):
        """/new -> /restore -> /clear -> /new: full cycle.  After /clear
        the store still points at the restored file; the final /new has
        an empty conversation so nothing is saved, but state is clean."""
        tui, _ = make_tui()
        tui._handle_slash("/new")
        tui.session.last_messages = [Message(role="user", content="cycle")]
        path = tui.session.store.save("**user**: cycle")

        tui._run_restore(path)
        tui._handle_slash("/clear")
        self.assertEqual(tui.session.store.file_path, path)

        before = set(tui.session.store.list_sessions())
        tui._handle_slash("/new")
        self.assertIsNone(tui.session.store.file_path)
        self.assertEqual(tui.session.last_messages, [])
        self.assertEqual(set(tui.session.store.list_sessions()), before)


if __name__ == "__main__":
    unittest.main()
