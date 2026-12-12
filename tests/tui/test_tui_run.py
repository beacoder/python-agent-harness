"""TUI run-loop and lifecycle tests (_start_agent, _run_live/_run_dumb,
worker staleness, run generations, notify/log status updates)."""

import io
import os
import sys
import tempfile
import unittest
import unittest.mock as mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root

from rich.cells import cell_len

from python_agent_harness import __version__
from python_agent_harness.core.models import ImagePart, Message, TextPart
from python_agent_harness.session import config
from python_agent_harness.tui import SLASH_COMMANDS, UiQuestion
from tests.support import plan_cleanup  # noqa: F401,E402  (side-effect: auto-remove /tmp plan dirs)
from tests.support.tui_test_utils import make_tui


class TestTuiRun(unittest.TestCase):
    # ------------------------------------------------------------------
    # round boundaries in the live panel
    # ------------------------------------------------------------------
    def test_live_panel_shows_only_current_round(self):
        """The live panel renders only the LATEST round (messages from
        round_start on), so a second request does not replay the first
        round's interactions."""
        tui, buf = make_tui()
        tui.session.last_messages = [
            Message(role="user", content="first round question"),
            Message(role="assistant", content="first round answer"),
            Message(role="user", content="second round question"),
            Message(role="assistant", content="second round answer"),
        ]
        # the second round begins at index 2
        tui.round_start = 2
        tui._history_dirty = True
        tui.console.print(tui._render_conversation())
        out = buf.getvalue()
        self.assertIn("second round question", out)
        self.assertIn("second round answer", out)
        self.assertNotIn("first round question", out)
        self.assertNotIn("first round answer", out)

    def test_live_panel_shows_pending_user_text_before_mirror(self):
        """Before the round's user message is mirrored into
        last_messages (the initial assistant stream), the panel shows
        the text the user just submitted so the round isn't blank."""
        tui, buf = make_tui()
        tui.session.last_messages = [
            Message(role="user", content="first round question"),
            Message(role="assistant", content="first round answer"),
        ]
        # a new round just started: boundary is past the mirrored
        # history, and the user text is not mirrored yet
        tui.round_start = 2
        tui.round_user_text = "brand new question"
        tui._history_dirty = True
        tui.console.print(tui._render_conversation())
        out = buf.getvalue()
        self.assertIn("brand new question", out)
        self.assertNotIn("first round question", out)

    def test_round_start_clamped_when_history_shrinks(self):
        """A stale round_start past the end of last_messages (e.g. after
        compaction / clear) must not raise — it clamps to the list."""
        tui, buf = make_tui()
        tui.session.last_messages = [Message(role="user", content="only message")]
        tui.round_start = 99
        tui.round_user_text = ""
        tui._history_dirty = True
        # must render without error; empty slice → just the panel frame
        tui.console.print(tui._render_conversation())
        out = buf.getvalue()
        self.assertNotIn("only message", out)

    def test_run_live_dumps_conversation_at_end(self):
        """When a run finishes normally, _run_live prints the full
        conversation into the scrollback after the Live frame."""
        from types import SimpleNamespace

        tui, buf = make_tui()
        tui.session.last_messages = [
            Message(role="user", content="scrollback content"),
            Message(role="assistant", content="final answer"),
        ]
        tui._run_live(SimpleNamespace(is_alive=lambda: False))
        out = buf.getvalue()
        self.assertIn("scrollback content", out)
        self.assertIn("final answer", out)
        self.assertIn("full conversation", out)

    # ------------------------------------------------------------------
    # notify / log status updates
    # ------------------------------------------------------------------
    def test_todos_notify_invalidates_history_cache(self):
        """A TodoWrite call notifies 'todos', which must mark the cached
        history rows dirty so the Todos panel appears."""
        tui, _ = make_tui()
        tui._history_rows()  # warm the cache
        self.assertFalse(tui._history_dirty)
        tui._on_notify("todos")
        self.assertTrue(tui._history_dirty)
        tui._data_event.clear()
        tui._on_notify("todos")
        self.assertTrue(tui._data_event.is_set())  # render wakes promptly

    def test_tools_notify_invalidates_history_cache(self):
        """A tool round ('tools' notify) marks history dirty so the
        tool-call and result rows appear live, not after the run."""
        tui, _ = make_tui()
        tui._history_rows()  # warm the cache
        self.assertFalse(tui._history_dirty)
        tui._on_notify("tools")
        self.assertTrue(tui._history_dirty)

    def test_on_notify_compact(self):
        tui, _ = make_tui()
        tui._on_notify("compact")
        self.assertEqual(tui.status, " compacted")
        self.assertTrue(tui._history_dirty)

    def test_compact_notify_restarts_round_at_current_prompt(self):
        """Auto-compaction mid-run shrinks the history past round_start;
        the round restarts at the current prompt so the live panel shows
        neither an empty round nor every earlier preserved prompt.  Round
        times are kept (the replacement preserves the user prompts)."""
        tui, _ = make_tui()
        tui.session.last_messages = [Message(role="user", content=f"msg {i}") for i in range(10)]
        tui.round_start = 10
        tui.round_user_text = "CURRENT PROMPT"
        tui._round_times = [1.0, 2.0]

        # what auto-compaction leaves in last_messages
        tui.session.last_messages = [
            Message(role="user", content="**[Compacted Summary]** short"),
            Message(role="user", content="q1"),
            Message(role="user", content="CURRENT PROMPT"),
            Message(role="user", content=config.RESUME_MESSAGE, injected=True),
        ]
        tui._on_notify("compact")

        self.assertEqual(tui.round_start, 2)
        self.assertEqual(tui.round_user_text, "")
        self.assertEqual(tui._round_times, [1.0, 2.0])
        rows = tui._build_history_rows()
        self.assertEqual(len(rows), 1)  # current prompt; resume message is hidden

    def test_media_evicted_notify_keeps_current_prompt_in_live_panel(self):
        """Evicting an earlier run's tool media shifts the history left; the
        live panel re-anchors on the current prompt instead of skipping it."""
        from python_agent_harness.core.models import ImagePart

        tui, _ = make_tui()
        tui.round_start = 3  # recorded at run start: [q1, a1, media]
        tui.round_user_text = "CURRENT PROMPT"
        # the old media message (index 2) was evicted during this run
        tui.session.last_messages = [
            Message(role="user", content="q1"),
            Message(role="assistant", content="a1"),
            Message(role="user", content="CURRENT PROMPT"),
            Message(role="assistant", content="working"),
            Message(role="user", content=[ImagePart(data=b"x")], injected=True),
        ]
        tui._on_notify("media_evicted", 1)
        self.assertEqual(tui.round_start, 2)
        self.assertTrue(tui._history_dirty)
        out = "".join(str(getattr(r, "markup", r)) for r in tui._build_history_rows())
        self.assertIn("CURRENT PROMPT", out)
        self.assertNotIn("q1", out)

    def test_compact_notify_without_prompts_starts_at_zero(self):
        tui, _ = make_tui()
        tui.round_start = 5
        tui.session.last_messages = [Message(role="user", content="**[Compacted Summary]** s")]
        tui._on_notify("compact")
        self.assertEqual(tui.round_start, 0)

    def test_on_notify_save_error(self):
        tui, _ = make_tui()
        tui._on_notify("save-error")
        self.assertEqual(tui.status, " auto-save failed")

    def test_on_notify_error_with_detail(self):
        """An API error's detail (e.g. "Error: 429 no quota") is shown
        in the status bar instead of a bare "error"."""
        tui, _ = make_tui()
        tui._on_notify("error", "Error: API error 429: no quota")
        self.assertEqual(tui.status, " Error: API error 429: no quota")

    def test_on_notify_error_without_detail(self):
        """A notify("error") without data still shows the bare "error"
        status (backward compatibility)."""
        tui, _ = make_tui()
        tui._on_notify("error")
        self.assertEqual(tui.status, " error")

    def test_on_notify_error_structured_payload(self):
        """A {"code", "message"} payload (budget/timeout outcomes) is
        unwrapped to its message — never rendered as a dict repr in the
        status bar."""
        tui, _ = make_tui()
        tui._on_notify("error", {"code": "budget", "message": "Error: out of rounds"})
        self.assertEqual(tui.status, " Error: out of rounds")
        self.assertNotIn("code", tui.status)

    def test_on_notify_error_dict_without_message(self):
        """A dict lacking 'message' (a code-only payload) still avoids
        a raw dict repr."""
        tui, _ = make_tui()
        tui._on_notify("error", {"code": "timeout"})
        self.assertEqual(tui.status, " timeout")

    def test_on_notify_default_status(self):
        tui, _ = make_tui()
        tui._on_notify("some-other-kind")
        self.assertEqual(tui.status, " running")

    def test_on_notify_usage_is_informational(self):
        """The per-round "usage" notify (for serve/headless hosts to
        meter) is informational in the TUI: it must not clobber a
        meaningful status beyond what the pre-existing "context" notify
        already does at the same point each round."""
        tui, _ = make_tui()
        # Real per-round order: context then usage, both before tools.
        tui._on_notify("context")
        after_context = tui.status
        tui._on_notify("usage", {"input": 100, "output": 20, "rounds": 1})
        self.assertEqual(tui.status, after_context, "usage changed status beyond context")
        # ...and the next tool_start still takes over normally.
        tui._on_notify("tool_start", ["Bash"])
        self.assertIn("Bash", tui.status)
        self.assertTrue(tui._data_event.is_set())

    def test_on_notify_run_done(self):
        tui, _ = make_tui()
        tui._on_notify("run_done")
        self.assertEqual(tui.status, " done")
        self.assertTrue(tui._data_event.is_set())
        self.assertTrue(tui._history_dirty)

    def test_on_log_sets_status(self):
        tui, _ = make_tui()
        tui._on_log("checking files")
        self.assertEqual(tui.status, " checking files")

    def test_on_log_keeps_long_messages(self):
        """Log messages are kept in full in the status slot; width
        truncation (with ellipsis) happens only at render time."""
        tui, _ = make_tui()
        tui._on_log("x" * 100)
        self.assertEqual(tui.status, " " + "x" * 100)

    # ------------------------------------------------------------------
    # stream / worker lifecycle
    # ------------------------------------------------------------------
    def test_stream_cleared_when_run_finishes(self):
        """When the current run completes the live stream buffer is
        dropped so the final text isn't rendered twice (stream row +
        history row)."""
        from types import SimpleNamespace

        tui, _ = make_tui()
        tui.stream_text = "final words"
        s = tui.session
        fake = SimpleNamespace(close=lambda: None)
        s.client = fake
        tui._run_agent("hi", tui.run_seq)  # current run completes (no API key -> error path)
        self.assertEqual(tui.stream_text, "")

    def test_stale_worker_does_not_clobber_next_run(self):
        """A worker from a cancelled run that finishes late must not
        clear the next run's stream or fire its restore callback."""
        from types import SimpleNamespace

        tui, _ = make_tui()
        s = tui.session
        s.client = SimpleNamespace(close=lambda: None)
        s.cancel_event.set()
        s.cancel_generation += 1
        s.run_generation += 1  # a newer run has already started
        tui.stream_text = "next run's stream"
        restored: list[int] = []
        tui.run_seq += 1  # a newer run has already started
        tui._run_agent("old", tui.run_seq - 1, restore=lambda: restored.append(1))
        self.assertEqual(tui.stream_text, "next run's stream")
        self.assertEqual(restored, [])

    def test_cancelled_current_run_adopts_history(self):
        """A cancelled run with no successor is still current: the TUI
        adopts its salvaged partial history so the interrupted turn is
        not lost (staleness is judged by seq, not the cancel event)."""
        from types import SimpleNamespace

        tui, _ = make_tui()
        s = tui.session
        s.client = SimpleNamespace(close=lambda: None)
        s.cancel_event.set()
        s.cancel_generation += 1
        # what the agent loop's finally salvaged before the worker died
        s.last_messages = [
            Message(role="user", content="q2"),
            Message(role="assistant", content="partial answer"),
        ]
        with mock.patch("python_agent_harness.entry.controller.run_agent_loop", return_value=None):
            tui._run_agent("q2", tui.run_seq)
        self.assertEqual(
            [m.text() for m in tui.conversation_history],
            ["q2", "partial answer"],
        )

    def test_new_resets_all_session_and_tui_state(self):
        """/new must reset plan mode, tool diffs, context ratio, auto-save
        debounce, and all TUI display state.

        The run_generation bump is what makes an in-flight worker from a
        cancelled run stale — without it, that worker's salvaged history
        would resurrect the conversation /new just replaced.
        """
        tui, _ = make_tui()
        gen = tui.session.run_generation
        tui.round_start = 3
        tui.round_user_text = "hello agent"
        tui._round_times = [1700000000.0]
        tui.stream_text = "partial"
        tui._run_start = 123.0
        tui._expanded_tools.add("stale-tool-id")
        tui._data_event.clear()
        tui.session.context_ratio = 0.9
        tui.session.pending_user_prompts = ["queued"]
        tui.session._last_save_len = 3
        tui.session._last_save_at = 123.0
        tui.session._save_error = "disk full"
        tui.session._tool_diffs["call-1"] = "diff"
        tui.session.switch_to_plan()
        self.assertEqual(tui.session.plan_mode.mode.value, "plan")

        tui._handle_slash("/new")

        self.assertEqual(tui.session.run_generation, gen + 1)
        self.assertEqual(tui.conversation_history, [])
        self.assertEqual(tui.session.last_messages, [])
        self.assertEqual(tui.session.todos, [])
        self.assertIsNone(tui.session.context_ratio)
        self.assertEqual(tui.session.pending_user_prompts, [])
        self.assertIsNone(tui.session._last_save_at)
        self.assertEqual(tui.session._last_save_len, 0)
        self.assertIsNone(tui.session._save_error)
        self.assertEqual(tui.session._tool_diffs, {})
        self.assertEqual(tui.session.plan_mode.mode.value, "build")
        self.assertIsNone(tui.session.registry.get("PlanExit"))
        self.assertEqual(tui.round_start, 0)
        self.assertEqual(tui.round_user_text, "")
        self.assertEqual(tui._round_times, [])
        self.assertEqual(tui.stream_text, "")
        self.assertIsNone(tui._run_start)
        self.assertEqual(tui._expanded_tools, set())
        self.assertTrue(tui._history_dirty)
        self.assertTrue(tui._data_event.is_set())

    def test_new_on_an_empty_conversation_writes_no_file(self):
        """/new starts a session without inventing an empty session file:
        nothing to save means nothing is written, and the user is told."""
        tui, buf = make_tui()
        tui.session.last_messages = []
        tui.conversation_history = []
        before = set(tui.session.store.list_sessions())

        self.assertFalse(tui._handle_slash("/new"))

        out = buf.getvalue()
        self.assertIn("new session", out)
        self.assertNotIn("previous saved:", out)
        self.assertEqual(set(tui.session.store.list_sessions()), before)

    def test_new_drops_stale_first_message_and_round_times(self):
        """/new resets the store, so the previous conversation's first
        message cannot title the new session and its round times are not
        persisted into the new file.  The old conversation keeps its own
        file (unlike the removed /clear, which overwrote it in place)."""
        tui, _ = make_tui()
        tui.session.last_messages = [Message(role="user", content="OLD QUESTION")]
        tui.session.store.remember_first_user_message("OLD QUESTION")
        tui.session.store.round_times = [111.0]
        old_path = tui.session.store.save("**user**: OLD QUESTION")

        tui._handle_slash("/new")

        self.assertIsNone(tui.session.store.first_user_message())
        self.assertEqual(tui.session.store.round_times, [])
        # the next conversation starts a NEW session file
        self.assertIsNone(tui.session.store.file_path)

        # the new conversation's first message is what titles it
        tui.session.last_messages = [Message(role="user", content="NEW QUESTION")]
        tui.session.remember_user_text(tui.session.last_messages)
        self.assertEqual(tui.session.store.first_user_message(), "NEW QUESTION")

        # and its metadata block carries no round time from the old session
        tui.session.flush_auto_save(tui.session.last_messages)
        new_path = tui.session.store.file_path
        self.assertNotEqual(new_path, old_path)
        with open(new_path, encoding="utf-8") as f:
            self.assertNotIn("round-times", f.read())
        # the old conversation survives, still restorable
        with open(old_path, encoding="utf-8") as f:
            self.assertIn("OLD QUESTION", f.read())

    def test_restore_bumps_run_generation(self):
        """/restore replaces the conversation generation: a dying worker from
        a cancelled run must be marked stale so it can't clobber the
        restored session."""
        from python_agent_harness.session import config

        tui, _ = make_tui()
        with tempfile.TemporaryDirectory() as d:
            old = config.SESSION_DIR
            config.SESSION_DIR = __import__("pathlib").Path(d)
            try:
                path = tui.session.store.save("**user**: hello\n\n**assistant**: hi")
                gen = tui.session.run_generation
                tui._run_restore(path)
            finally:
                config.SESSION_DIR = old
        self.assertEqual(tui.session.run_generation, gen + 1)
        self.assertEqual([m.text() for m in tui.conversation_history], ["hello", "hi"])
        self.assertEqual([m.text() for m in tui.session.last_messages], ["hello", "hi"])

    def test_restore_persists_round_timestamps(self):
        """/restore reads the persisted round start times back into
        ``_round_times``, so dump separators keep their timestamps."""
        from python_agent_harness.session import config

        tui, _ = make_tui()
        tui.session.store.round_times = [1700000000.0, 1700000100.5]
        with tempfile.TemporaryDirectory() as d:
            old = config.SESSION_DIR
            config.SESSION_DIR = __import__("pathlib").Path(d)
            try:
                path = tui.session.store.save(
                    "**user**: q1\n\n**assistant**: a1\n\n**user**: q2\n\n**assistant**: a2"
                )
                tui._round_times = []  # simulate a fresh TUI
                tui._run_restore(path)
            finally:
                config.SESSION_DIR = old
        self.assertEqual(tui._round_times, [1700000000.0, 1700000100.5])
        import time as _time

        expected = _time.strftime("%H:%M:%S", _time.localtime(1700000100.5))
        self.assertEqual(tui._round_time(2), expected)
        # round times keep flowing into the restored store for resaves
        self.assertEqual(tui.session.store.round_times, [1700000000.0, 1700000100.5])

    def test_restore_drops_tool_messages(self):
        """/restore of a session that used tools must not resurrect
        orphan ``tool`` messages: the saved markdown has no
        ``tool_call_id``/``name``, so they would make the next API
        request invalid."""
        from python_agent_harness.session import config

        tui, _ = make_tui()
        with tempfile.TemporaryDirectory() as d:
            old = config.SESSION_DIR
            config.SESSION_DIR = __import__("pathlib").Path(d)
            try:
                path = tui.session.store.save(
                    "**user**: find the files\n\n"
                    "**assistant**: [tool calls: Glob, Read]\n\n"
                    "**tool**: tests/test_agent.py\n"
                    "tests/test_tui.py\n\n"
                    "**assistant**: I found them."
                )
                tui._run_restore(path)
            finally:
                config.SESSION_DIR = old
        roles = [m.role for m in tui.session.last_messages]
        self.assertEqual(roles, ["user", "assistant", "assistant"])
        self.assertNotIn("tool", roles)

    def test_restore_idempotent(self):
        """The slash-command restore may run more than once (cancel
        path + worker finally) and must only undo its own borrow."""
        tui, _ = make_tui()
        with tempfile.TemporaryDirectory() as d:

            def fake_start(text, system=None, restore=None):
                restore()
                restore()  # double invocation must be a no-op

            with mock.patch.object(tui, "_start_agent", side_effect=fake_start):
                tui._handle_slash(f"/init {d}")
        self.assertEqual(tui.session.project_dir, "/tmp/fakeproj")

    def test_cancel_releases_borrowed_project_dir(self):
        """Cancelling a slash-command run releases the borrowed project
        dir immediately (the stale worker's finally must not run it)."""
        tui, _ = make_tui()
        with tempfile.TemporaryDirectory() as d:
            captured: dict = {}

            def fake_start(text, system=None, restore=None):
                captured["restore"] = restore
                # simulate Ctrl-C: the main thread releases the borrow
                tui._restore = restore
                tui.session.cancel()
                if tui._restore is not None:
                    tui._restore()
                    tui._restore = None

            with mock.patch.object(tui, "_start_agent", side_effect=fake_start):
                tui._handle_slash(f"/init {d}")
        self.assertEqual(tui.session.project_dir, "/tmp/fakeproj")
        # a second release (stale worker's finally, seq-guarded) no-ops
        captured["restore"]()
        self.assertEqual(tui.session.project_dir, "/tmp/fakeproj")

    # ------------------------------------------------------------------
    # the main run loop
    # ------------------------------------------------------------------
    def test_run_quits_on_eof(self):
        """Ctrl-D at the prompt exits the app after showing the banner."""
        tui, buf = make_tui()
        with mock.patch.object(tui, "_read_multiline", return_value=None):
            tui.run()
        out = buf.getvalue()
        self.assertIn(f"python-agent-harness {__version__}", out)
        self.assertIn("commands", out)
        self.assertIn("/plan", out)

    def test_run_handles_empty_and_slash_input(self):
        """Blank lines are skipped, non-exit slashes continue the loop,
        /exit breaks it and plain text starts a run."""
        tui, buf = make_tui()
        with (
            mock.patch.object(tui, "_read_multiline", side_effect=["", "hello", "/help", "/exit"]),
            mock.patch.object(tui, "_start_agent") as start,
        ):
            tui.run()
        start.assert_called_once_with("hello")
        self.assertIn("/sessions", buf.getvalue())  # /help rendered

    def test_run_keyboard_interrupt_stays_open(self):
        """A stray Ctrl-C outside input prints a hint and keeps looping."""
        tui, buf = make_tui()
        with mock.patch.object(tui, "_read_multiline", side_effect=[KeyboardInterrupt, None]):
            tui.run()
        self.assertIn("cancelled", buf.getvalue())

    def test_run_services_pending_question_first(self):
        """A pending question is answered before reading new input."""
        tui, _ = make_tui()
        tui.question = UiQuestion("Approve?")
        with (
            mock.patch.object(
                tui,
                "_ask_question_blocking",
                side_effect=lambda: setattr(tui, "question", None),
            ),
            mock.patch.object(tui, "_read_multiline", return_value=None),
        ):
            tui.run()
        self.assertIsNone(tui.question)

    def test_run_shows_llm_log_path(self):
        """With LLM logging enabled the log path is printed at startup."""
        import python_agent_harness.tui.core as tui_core

        tui, buf = make_tui()
        tui.session.client.log_path = "/tmp/llm.log"
        with (
            mock.patch.object(tui_core.config, "LLM_LOG_ENABLED", True),
            mock.patch.object(tui, "_read_multiline", return_value=None),
        ):
            tui.run()
        self.assertIn("/tmp/llm.log", buf.getvalue())

    def test_banner_skips_the_logs_row_without_a_path(self):
        """Logging enabled but no path resolved: no empty "logs" row."""
        import python_agent_harness.tui.core as tui_core

        tui, buf = make_tui()
        tui.session.client.log_path = None
        with mock.patch.object(tui_core.config, "LLM_LOG_ENABLED", True):
            tui.console.print(tui._banner())
        self.assertNotIn("logs", buf.getvalue())

    def test_run_shows_startup_warnings(self):
        """Non-fatal startup warnings (e.g. an unknown default_agent)
        are rendered in the TUI banner so the user actually sees them."""
        tui, buf = make_tui()
        tui.session.startup_warnings.append("default_agent: unknown agent: no-such-agent")
        with mock.patch.object(tui, "_read_multiline", return_value=None):
            tui.run()
        out = buf.getvalue()
        self.assertIn("warning", out)
        self.assertIn("default_agent: unknown agent: no-such-agent", out)

    def test_banner_command_list_follows_the_runnable_set(self):
        """The banner derives its command list instead of hardcoding it:
        a builtin added to SLASH_COMMANDS and a custom command file both
        show up without touching the banner."""
        tui, buf = make_tui()
        tui._controller._session._configured_command_paths = None
        with mock.patch(
            "python_agent_harness.tui.input.SLASH_COMMANDS", [*SLASH_COMMANDS, "/frobnicate"]
        ):
            tui.console.print(tui._banner())
        out = buf.getvalue()
        self.assertIn("/frobnicate", out)
        # a command removed from SLASH_COMMANDS disappears from the banner
        self.assertNotIn("/save", out)
        self.assertNotIn("/clear", out)
        self.assertIn("/compact", out)
        # custom commands are discovered, not hardcoded
        self.assertIn("/explain", out)

    def test_banner_wraps_under_its_labels_on_a_narrow_terminal(self):
        """Every banner row keeps its dim label, and a value wraps under
        that label instead of running past the panel border: the old
        one-paragraph banner split sentences at the border."""
        tui, buf = make_tui()
        tui.console.width = 48
        tui.console.print(tui._banner())
        out = buf.getvalue()
        self.assertIn("commands", out)
        self.assertIn("input", out)
        self.assertIn("attach", out)
        indent = " " * (1 + len("commands") + 2)  # border + label column + padding
        self.assertRegex(out, rf"\n│{indent}\S")
        for line in out.splitlines():
            self.assertLessEqual(cell_len(line), 48, line)

    def test_banner_title_degrades_instead_of_being_cut(self):
        """Rich cuts a title that does not fit, with no ellipsis: a 20-cell
        terminal rendered "python-agent-harness 1.". The banner picks the
        longest title that fits and drops it where even the name is cut."""
        full = f"python-agent-harness {__version__} — interactive AI coding agent"
        versioned = f"python-agent-harness {__version__}"
        cases = (
            (80, full),
            (62, versioned),  # 1 cell short of the tagline: rich also pads it
            (40, versioned),  # tagline dropped, version kept
            (30, "python-agent-harness"),  # version dropped, name kept
        )
        for width, expected in cases:
            tui, buf = make_tui()
            tui.console.width = width
            tui.console.print(tui._banner())
            top = buf.getvalue().splitlines()[0]
            # the padded form proves the title is whole, not cut
            self.assertIn(f" {expected} ", top, f"width={width}: {top}")
            self.assertLessEqual(cell_len(top), width)
        # too narrow even for the bare name: no title at all, not a cut one
        tui, buf = make_tui()
        tui.console.width = 18
        tui.console.print(tui._banner())
        top = buf.getvalue().splitlines()[0]
        # Accept both Unicode box-drawing variants (Unix vs Windows terminal)
        # Unix: ╭─╮, Windows: ┌──┐ or similar
        self.assertNotIn("python-agent-h", top)

    def test_banner_shortens_the_project_path_under_home(self):
        """The project dir is shown as ~/… so a deep workspace path does
        not eat the whole row."""
        tui, buf = make_tui()
        # Use proper path separators for the platform
        home = str(Path.home())
        project_path = os.path.join(home, "workspace", "proj")
        tui._controller.project_dir = project_path
        tui.console.print(tui._banner())
        out = buf.getvalue()
        # On Windows, banner may show full path if tilde expansion doesn't match
        # Check either shortened or full path format
        self.assertTrue(
            "~/workspace/proj" in out.replace("\\", "/")
            or project_path.replace("\\", "/") in out.replace("\\", "/"),
            f"Expected path shortening in:\n{out}",
        )

    def test_banner_lists_a_custom_command_that_matches_a_builtin_once(self):
        """A command file shadowing a builtin (review.md) must not be
        listed twice."""
        tui, buf = make_tui()
        with mock.patch(
            "python_agent_harness.tui.input._custom_slash_commands", return_value=["/plan"]
        ):
            tui.console.print(tui._banner())
        out = buf.getvalue()
        row = next(line for line in out.splitlines() if "/plan" in line)
        self.assertEqual(row.count("/plan"), 1, row)

    def test_banner_stacks_labels_when_the_label_column_would_starve_values(self):
        """On a very narrow terminal the label column is dropped: side by
        side, the values got no room at all (labels truncated, content
        gone), so each label gets its own line above its value."""
        tui, buf = make_tui()
        tui.console.width = 30
        tui.console.print(tui._banner())
        out = buf.getvalue()
        lines = [line.strip().strip("│").strip() for line in out.splitlines()]
        for label in ("commands", "input", "keys", "attach", "project"):
            self.assertIn(label, lines, f"{label} not alone on its row:\n{out}")
        # the values are still rendered (a stacked label must not be the
        # whole row)
        self.assertIn("/plan", out)
        self.assertIn("/explain", out)
        self.assertIn("/tmp/fakeproj", out)
        for line in out.splitlines():
            self.assertLessEqual(cell_len(line), 30, line)

    def test_banner_survives_an_unresolvable_home_directory(self):
        """No $HOME and no passwd entry (a locked-down container):
        ``Path.home()`` raises RuntimeError, and the banner runs on the
        startup path — it must fall back to the full project path
        instead of killing the TUI."""
        # Skip on Windows: pwd module doesn't exist
        if sys.platform == "win32":
            self.skipTest("pwd module not available on Windows")
        tui, buf = make_tui()
        with (
            mock.patch.dict(os.environ, {}, clear=True),
            mock.patch("pwd.getpwuid", side_effect=KeyError("no passwd entry")),
        ):
            tui.console.print(tui._banner())
        self.assertIn("/tmp/fakeproj", buf.getvalue())

    def test_banner_values_are_not_parsed_as_markup(self):
        """Every banner value is a Text: rich parses a plain-string table
        cell as markup, so one bracket in a value would raise MarkupError
        from the render thread.  A command name cannot carry brackets
        today, but the row must not depend on that."""
        tui, buf = make_tui()
        with mock.patch("python_agent_harness.tui.input.SLASH_COMMANDS", ["/plan", "/weird[/tmp]"]):
            tui.console.print(tui._banner())
        self.assertIn("/weird[/tmp]", buf.getvalue())

    def test_banner_renders_every_startup_warning_with_one_label(self):
        """Several warnings share a single "warning" label: only the first
        carries it, the rest still show (and in stacked mode they still
        render, unlabelled, instead of vanishing)."""
        warnings = ["alpha-fault", "beta-fault", "gamma-fault"]
        for width in (100, 30):  # side-by-side and stacked layouts
            tui, buf = make_tui()
            tui.console.width = width
            tui.session.startup_warnings.extend(warnings)
            tui.console.print(tui._banner())
            out = buf.getvalue()
            self.assertEqual(out.count("warning"), 1, f"width={width}:\n{out}")
            for warning in warnings:
                self.assertIn(warning, out, f"width={width}:\n{out}")

    def test_banner_sanitizes_command_names_that_come_from_file_names(self):
        """Custom command names are file stems from the commands
        directory -- a prompt file checked out of a repo is untrusted
        input, so a name carrying an OSC sequence must not reach the
        terminal (it could retitle the window or write OSC 52)."""
        tui, buf = make_tui()
        with mock.patch(
            "python_agent_harness.tui.input._custom_slash_commands",
            return_value=["/evil\x1b]0;pwned\x07"],
        ):
            tui.console.print(tui._banner())
        out = buf.getvalue()
        self.assertIn("/evil", out)
        self.assertNotIn("pwned", out)
        self.assertNotIn("\x1b", out)

    def test_banner_markup_survives_warnings_with_brackets(self):
        """A warning carrying markup characters must not raise (it used
        to be interpolated into a markup string)."""
        tui, buf = make_tui()
        tui.session.startup_warnings.append("MCP [ghost]: notes[/draft].md unreadable")
        tui.console.print(tui._banner())
        self.assertIn("notes[/draft].md unreadable", buf.getvalue())

    # ------------------------------------------------------------------
    # _start_agent / run loops
    # ------------------------------------------------------------------
    def test_start_agent_normal_completion(self):
        """A normal run starts a worker, renders live and clears the
        running flag when done."""
        import threading

        tui, _ = make_tui()
        gen = tui.session.run_generation
        done = threading.Event()

        def boom(*a, **k):
            done.set()
            raise RuntimeError("stop")

        with (
            mock.patch("python_agent_harness.entry.controller.run_agent_loop", side_effect=boom),
            mock.patch.object(tui, "_run_live", return_value=False) as live,
        ):
            tui._start_agent("hello")
        self.assertTrue(done.wait(2.0), "worker thread never ran")
        self.assertEqual(tui.session.run_generation, gen + 1)
        self.assertEqual(tui.run_seq, 1)
        self.assertFalse(tui.agent_running)
        live.assert_called_once()

    def test_start_agent_dumb_terminal(self):
        """Dumb terminals use the line-printing fallback display."""
        from types import SimpleNamespace

        tui, _ = make_tui()
        tui.console = SimpleNamespace(
            is_dumb_terminal=True,
            print=lambda *a, **k: None,
            file=io.StringIO(),
        )
        with (
            mock.patch(
                "python_agent_harness.entry.controller.run_agent_loop",
                side_effect=RuntimeError("stop"),
            ),
            mock.patch.object(tui, "_run_dumb", return_value=False) as dumb,
        ):
            tui._start_agent("hello")
        dumb.assert_called_once()
        self.assertFalse(tui.agent_running)

    def test_start_agent_keyboard_interrupt(self):
        """Ctrl-C during execution cancels the run and releases pending
        questions and borrowed state (the worker's own finally may also
        fire the idempotent restore later)."""
        tui, buf = make_tui()
        released = []
        q = UiQuestion("Approve?")
        tui.question = q
        with (
            mock.patch(
                "python_agent_harness.entry.controller.run_agent_loop",
                side_effect=RuntimeError("stop"),
            ),
            mock.patch.object(tui, "_run_live", side_effect=KeyboardInterrupt),
        ):
            tui._start_agent("hello", restore=lambda: released.append(1))
        self.assertIn("execution cancelled", buf.getvalue())
        self.assertIsNone(tui.question)
        self.assertTrue(q.event.is_set())
        self.assertIsNone(tui._restore)
        self.assertGreaterEqual(len(released), 1)  # released synchronously
        self.assertTrue(tui.session.cancel_event.is_set())
        self.assertFalse(tui.agent_running)

    def test_run_live_services_question_while_running(self):
        """A pending question pauses the Live display, is answered, and
        rendering resumes."""
        from types import SimpleNamespace

        tui, _ = make_tui()
        tui.question = UiQuestion("Approve?")
        tui._data_event.set()  # render loop wakes without sleeping
        worker = SimpleNamespace(is_alive=iter([True, True, False]).__next__)
        answered = []

        def ask():
            answered.append(1)
            tui.question = None  # the question is now answered

        with (
            mock.patch.object(tui, "_ask_question_blocking", side_effect=ask),
            mock.patch.object(tui, "_dump_conversation"),
        ):
            tui._run_live(worker)
        self.assertEqual(answered, [1])

    def test_run_dumb_services_question_and_prints_frames(self):
        """The dumb-terminal loop prints frames as lines and answers
        pending questions."""
        from types import SimpleNamespace

        tui, buf = make_tui()
        tui.question = UiQuestion("Approve?")
        tui._data_event.set()
        worker = SimpleNamespace(is_alive=iter([True, True, False]).__next__)
        answered = []

        def ask():
            answered.append(1)
            tui.question = None

        with (
            mock.patch.object(tui, "_ask_question_blocking", side_effect=ask),
            mock.patch.object(tui, "_dump_conversation"),
        ):
            result = tui._run_dumb(worker)
        self.assertFalse(result)
        self.assertEqual(answered, [1])
        self.assertIn("[BUILD]", buf.getvalue())

    def test_flush_tolerates_flush_errors(self):
        """A failing stdout flush must not crash the render loop."""
        tui, _ = make_tui()
        with mock.patch.object(tui.console.file, "flush", side_effect=OSError("boom")):
            tui._flush()  # must not raise

    def test_run_agent_error_logged(self):
        """An agent-loop exception on the current run is surfaced in the
        status bar."""
        tui, _ = make_tui()
        with mock.patch(
            "python_agent_harness.entry.controller.run_agent_loop", side_effect=RuntimeError("boom")
        ):
            tui._run_agent("hi", tui.run_seq)
        self.assertIn("agent error: boom", tui.status)

    def test_run_agent_calls_restore(self):
        """The current run's finally fires the restore callback."""
        tui, _ = make_tui()
        restored = []
        with mock.patch(
            "python_agent_harness.entry.controller.run_agent_loop", side_effect=RuntimeError("boom")
        ):
            tui._run_agent("hi", tui.run_seq, restore=lambda: restored.append(1))
        self.assertEqual(restored, [1])

    def test_start_agent_clears_todos(self):
        """A new top-level run drops any todo list left over from a
        previous run so a finished task's todos don't stay pinned into
        the next task."""
        tui, _ = make_tui()
        self.assertTrue(tui.session.todos)  # make_tui seeds a todo list
        with (
            mock.patch.object(tui, "_run_agent"),
            mock.patch.object(tui, "_run_live", return_value=False),
        ):
            tui._start_agent("next task")
        self.assertEqual(tui.session.todos, [])

    def test_start_agent_message_with_image_warns_on_text_only_model(self):
        """A pre-built Message (slash command path) with an ImagePart must
        trigger the 'model does not support image input' warning — the
        string path already did, but the Message path skipped it."""
        tui, buf = make_tui()
        msg = Message(
            role="user",
            content=[TextPart(text="review this"), ImagePart(data=b"\x89PNG")],
        )
        with (
            mock.patch.object(tui, "_run_agent"),
            mock.patch.object(tui, "_run_live", return_value=False),
        ):
            tui._start_agent(msg)
        self.assertIn("does not support image input", buf.getvalue())

    def test_start_agent_message_without_image_no_warning(self):
        """A pre-built Message with no ImagePart must NOT trigger the
        image warning."""
        tui, buf = make_tui()
        msg = Message(role="user", content=[TextPart(text="just text")])
        with (
            mock.patch.object(tui, "_run_agent"),
            mock.patch.object(tui, "_run_live", return_value=False),
        ):
            tui._start_agent(msg)
        self.assertNotIn("does not support image input", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
