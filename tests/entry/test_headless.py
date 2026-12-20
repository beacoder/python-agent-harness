"""Tests for headless mode: HeadlessView and the CLI --headless path."""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import threading
import unittest
import unittest.mock as mock
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root

from python_agent_harness.core.models import Message
from python_agent_harness.entry import cli
from python_agent_harness.entry.controller import RunHandle
from python_agent_harness.entry.headless import (
    HeadlessView,
    JsonlView,
    final_answer_text,
    restore_session,
    run_headless,
    run_headless_jsonl,
    signal_canceller,
    usage_snapshot,
)
from python_agent_harness.entry.view import FilteredDeltaStream
from python_agent_harness.io.text_filter import strip_final_check
from tests.support import (
    plan_cleanup,  # noqa: F401,E402  (side-effect: auto-remove /tmp plan dirs)
    session_sandbox,  # noqa: F401,E402  (side-effect: redirect SESSION_DIR)
)


class TestHeadlessView(unittest.TestCase):
    def test_deltas_ignored(self):
        out = io.StringIO()
        err = io.StringIO()
        view = HeadlessView(out=out, err=err)
        view.on_delta("hello ")
        view.on_delta("world")
        self.assertEqual(out.getvalue(), "")

    def test_notify_tool_start_to_err(self):
        out = io.StringIO()
        err = io.StringIO()
        view = HeadlessView(out=out, err=err)
        view.on_notify("tool_start", ["Read", "Grep"])
        self.assertIn("Read, Grep", err.getvalue())

    def test_notify_tool_start_without_names(self):
        err = io.StringIO()
        view = HeadlessView(err=err)
        view.on_notify("tool_start", None)
        self.assertIn("[tools: tools]", err.getvalue())

    def test_notify_run_done_to_err(self):
        err = io.StringIO()
        view = HeadlessView(err=err)
        view.on_notify("run_done")
        self.assertIn("[done]", err.getvalue())

    def test_on_log_to_err(self):
        err = io.StringIO()
        view = HeadlessView(err=err)
        view.on_log("compacting")
        self.assertIn("[log: compacting]", err.getvalue())

    def test_notify_error_to_err(self):
        out = io.StringIO()
        err = io.StringIO()
        view = HeadlessView(out=out, err=err)
        view.on_notify("error", "no quota")
        self.assertIn("no quota", err.getvalue())

    def test_confirm_auto_approves(self):
        view = HeadlessView()
        self.assertTrue(view.confirm("switch to build?"))

    def test_ask_returns_unanswered(self):
        view = HeadlessView()
        self.assertEqual(view.ask([{"question": "pick one"}]), "Unanswered")

    def test_run_is_noop(self):
        view = HeadlessView()
        self.assertIsNone(view.run())


class TestFinalAnswerText(unittest.TestCase):
    def test_strips_final_check_block(self):
        session = mock.Mock()
        session.last_messages = [
            Message(role="user", content="hi"),
            Message(
                role="assistant",
                content="The answer is 4.\n\n[FINAL CHECK]\n- Goal: g\n- Status: SUCCESS\n- Evidence: e",
            ),
        ]
        self.assertEqual(final_answer_text(session), "The answer is 4.")

    def test_answer_is_content_not_reasoning(self):
        """Content is answer-only; reasoning text inside it is not removed."""
        session = mock.Mock()
        session.last_messages = [
            Message(role="assistant", content="So 2 is the answer, as 2 is even.", reasoning="2"),
        ]
        self.assertEqual(final_answer_text(session), "So 2 is the answer, as 2 is even.")

    def test_skips_check_only_trailing_message(self):
        session = mock.Mock()
        session.last_messages = [
            Message(role="user", content="hi"),
            Message(role="assistant", content="Hello! How can I help you today?"),
            Message(
                role="assistant",
                content="[FINAL CHECK]\n- Goal: g\n- Status: SUCCESS\n- Evidence: e",
            ),
        ]
        self.assertEqual(final_answer_text(session), "Hello! How can I help you today?")

    def test_empty_when_all_assistant_messages_check_only(self):
        session = mock.Mock()
        session.last_messages = [
            Message(
                role="assistant",
                content="[FINAL CHECK]\n- Goal: g\n- Status: SUCCESS\n- Evidence: e",
            ),
        ]
        self.assertEqual(final_answer_text(session), "")

    def test_empty_when_no_assistant_message(self):
        session = mock.Mock()
        session.last_messages = [Message(role="user", content="hi")]
        self.assertEqual(final_answer_text(session), "")

    def test_never_reports_a_previous_runs_answer(self):
        """Regression: history persists across runs (serve) and restored
        sessions, so a run that ended without answering (cancelled, or
        died) used to report the PREVIOUS run's answer as its own.  The
        scan stops at this run's prompt."""
        session = mock.Mock()
        session.last_messages = [
            Message(role="user", content="first"),
            Message(role="assistant", content="ANSWER OF RUN 1"),
            Message(role="user", content="second"),  # this run: no answer yet
        ]
        self.assertEqual(final_answer_text(session), "")

    def test_injected_messages_are_not_the_run_boundary(self):
        """Nudges / plan reminders / mid-run prompts are ``injected``:
        the run's answer before such a message still counts."""
        session = mock.Mock()
        session.last_messages = [
            Message(role="user", content="old"),
            Message(role="assistant", content="old answer"),
            Message(role="user", content="task"),
            Message(role="assistant", content="this run's answer"),
            Message(role="user", content="keep going", injected=True),
        ]
        self.assertEqual(final_answer_text(session), "this run's answer")

    def test_empty_when_history_empty(self):
        session = mock.Mock()
        session.last_messages = []
        self.assertEqual(final_answer_text(session), "")


class TestRunHeadless(unittest.TestCase):
    def _fake_handle(self, worker: threading.Thread) -> RunHandle:
        worker.start()
        return RunHandle(
            worker=worker,
            seq=1,
            display_text="hi",
            warnings=[],
        )

    def test_submits_and_joins_worker(self):
        import unittest.mock as mock

        session = mock.Mock()
        session.last_messages = []
        worker = threading.Thread(target=lambda: None)
        handle = self._fake_handle(worker)
        with mock.patch("python_agent_harness.entry.headless.Controller") as ctrl_cls:
            ctrl = ctrl_cls.return_value
            ctrl.submit.return_value = handle
            rc = run_headless(session, "hello")
        self.assertEqual(rc, 0)
        ctrl_cls.assert_called_once_with(session)
        ctrl.attach_view.assert_called_once()
        ctrl.submit.assert_called_once_with("hello", max_rounds=None, timeout=None)
        self.assertFalse(worker.is_alive())  # join() completed

    def test_warnings_printed_to_err(self):
        import unittest.mock as mock

        session = mock.Mock()
        session.last_messages = []
        worker = threading.Thread(target=lambda: None)
        handle = self._fake_handle(worker)
        handle.warnings = ["model x does not support image input"]
        err = io.StringIO()
        with mock.patch("python_agent_harness.entry.headless.Controller") as ctrl_cls:
            ctrl = ctrl_cls.return_value
            ctrl.submit.return_value = handle
            rc = run_headless(session, "hi", err=err)
        self.assertEqual(rc, 0)
        self.assertIn("model x does not support image input", err.getvalue())

    def test_returns_1_when_agent_error_notified(self):
        """An "error" notification during the run must yield exit code 1
        so CI can detect a failed agent run."""
        import unittest.mock as mock

        session = mock.Mock()
        session.last_messages = []
        worker = threading.Thread(target=lambda: None)
        handle = self._fake_handle(worker)
        err = io.StringIO()
        fake_view = mock.Mock()
        fake_view.errors = ["no quota"]
        fake_view.err = err
        with (
            mock.patch("python_agent_harness.entry.headless.Controller") as ctrl_cls,
            mock.patch("python_agent_harness.entry.headless.HeadlessView", return_value=fake_view),
        ):
            ctrl = ctrl_cls.return_value
            ctrl.submit.return_value = handle
            rc = run_headless(session, "hi", err=err)
        self.assertEqual(rc, 1)

    def test_final_answer_written_to_out(self):
        session = mock.Mock()
        session.last_messages = [
            Message(
                role="assistant",
                content="Done.\n\n[FINAL CHECK]\n- Goal: g\n- Status: SUCCESS\n- Evidence: e",
            ),
        ]
        worker = threading.Thread(target=lambda: None)
        handle = self._fake_handle(worker)
        out = io.StringIO()
        with mock.patch("python_agent_harness.entry.headless.Controller") as ctrl_cls:
            ctrl = ctrl_cls.return_value
            ctrl.submit.return_value = handle
            rc = run_headless(session, "hi", out=out)
        self.assertEqual(rc, 0)
        self.assertEqual(out.getvalue(), "Done.\n")

    def test_model_profile_switch(self):
        import unittest.mock as mock

        session = mock.Mock()
        session.last_messages = []
        worker = threading.Thread(target=lambda: None)
        handle = self._fake_handle(worker)
        with (
            mock.patch("python_agent_harness.entry.headless.Controller") as ctrl_cls,
            mock.patch("python_agent_harness.entry.headless.HeadlessView") as view_cls,
        ):
            ctrl = ctrl_cls.return_value
            ctrl.submit.return_value = handle
            ctrl.switch_model.return_value = (True, "switched to fast (m-fast)")
            view = view_cls.return_value
            view.errors = []
            rc = run_headless(session, "hi", model="fast")
        self.assertEqual(rc, 0)
        ctrl.switch_model.assert_called_once_with("fast")

    def test_model_raw_name_fallback(self):
        import unittest.mock as mock

        session = mock.Mock()
        session.last_messages = []
        worker = threading.Thread(target=lambda: None)
        handle = self._fake_handle(worker)
        err = io.StringIO()
        with (
            mock.patch("python_agent_harness.entry.headless.Controller") as ctrl_cls,
            mock.patch("python_agent_harness.entry.headless.HeadlessView") as view_cls,
        ):
            ctrl = ctrl_cls.return_value
            ctrl.submit.return_value = handle
            ctrl.switch_model.return_value = (False, "unknown model: x")
            view = view_cls.return_value
            view.errors = []
            view.err = err
            rc = run_headless(session, "hi", model="raw-model-name", err=err)
        self.assertEqual(rc, 0)
        self.assertEqual(ctrl.client.model, "raw-model-name")
        self.assertEqual(ctrl.model, "raw-model-name")
        self.assertIn("using model name directly", err.getvalue())


class TestRestoreSession(unittest.TestCase):
    def _write_session(self, d: str, name: str = "my-session") -> str:

        from python_agent_harness.io.persistence import SessionPersistence

        store = SessionPersistence(
            project_dir=d,
            model="gpt-x",
            agent="default",
        )
        store.file_path = os.path.join(d, f"{name}.md")
        body = "**user**: hello\n\n**assistant**: hi there\n"
        path = store.save(body)
        assert path is not None
        return path

    def _fake_controller(self):
        import unittest.mock as mock

        ctrl = mock.Mock()
        ctrl.model = "gpt-x"
        ctrl.llm_settings = {"model": "gpt-x"}
        ctrl.model_profiles = {}
        ctrl.run_generation = 0
        ctrl.switch_agent.return_value = (True, "agent ok")
        ctrl.switch_model.return_value = (True, "model ok")
        return ctrl

    def test_restore_by_path(self):
        import tempfile

        with tempfile.TemporaryDirectory() as d:
            path = self._write_session(d)
            ctrl = self._fake_controller()
            err = io.StringIO()
            ok = restore_session(ctrl, path, err)
        self.assertTrue(ok)
        self.assertEqual(ctrl.store.file_path, path)
        self.assertEqual(len(ctrl.last_messages), 2)
        self.assertIn("restored:", err.getvalue())
        # clears todos/plan mode/queued prompts and bumps run_generation
        ctrl.clear_conversation.assert_called_once()

    def test_restore_reads_a_session_with_raw_bytes(self):
        """A saved session may carry lone surrogates (the tools read
        non-UTF-8 files with surrogateescape and the writer now mirrors
        that).  A strict decode raised UnicodeDecodeError here — not an
        OSError, so it escaped the caller entirely."""
        import tempfile

        with tempfile.TemporaryDirectory() as d:
            from python_agent_harness.io.persistence import SessionPersistence

            store = SessionPersistence(project_dir=d, model="gpt-x", agent="default")
            store.file_path = os.path.join(d, "raw_260101120000.md")
            # written through the real save path, which now uses
            # surrogateescape — exercising both directions together
            path = store.save("**user**: caf\udce9 byte\n")
            assert path is not None
            with open(path, "rb") as f:
                self.assertIn(b"\xe9", f.read())  # raw byte on disk
            ctrl = self._fake_controller()
            err = io.StringIO()
            ok = restore_session(ctrl, path, err)
        self.assertTrue(ok)
        self.assertEqual(len(ctrl.last_messages), 1)

    def test_restore_latest(self):
        from python_agent_harness.io.persistence import session_dir

        d = str(session_dir())
        session_dir().mkdir(parents=True, exist_ok=True)
        path = self._write_session(d, name="latest-copy")
        try:
            ctrl = self._fake_controller()
            err = io.StringIO()
            ok = restore_session(ctrl, "", err)
            self.assertTrue(ok)
            self.assertIn("latest-copy.md", ctrl.store.file_path)
        finally:
            os.unlink(path)

    def test_restore_missing_returns_false(self):
        from python_agent_harness.io.persistence import session_dir

        if session_dir().is_dir():
            for f in session_dir().glob("*.md"):
                f.unlink()
        ctrl = self._fake_controller()
        err = io.StringIO()
        ok = restore_session(ctrl, "", err)
        self.assertFalse(ok)
        self.assertIn("no session found", err.getvalue())

    def test_restore_switches_agent_and_model(self):
        import tempfile

        with tempfile.TemporaryDirectory() as d:
            path = self._write_session(d)
            ctrl = self._fake_controller()
            ctrl.model = "gpt-other"
            ctrl.llm_settings = {"model": "gpt-other"}
            ctrl.switch_agent.return_value = (True, "agent ok")
            ctrl.switch_model.return_value = (True, "model ok")
            err = io.StringIO()
            ok = restore_session(ctrl, path, err)
        self.assertTrue(ok)
        ctrl.switch_agent.assert_called_once_with("default")
        ctrl.switch_model.assert_called_once_with("gpt-x")

    def test_restore_by_title_substring(self):
        import tempfile

        with tempfile.TemporaryDirectory() as d:
            path = self._write_session(d, name="my session_250101120000")
            ctrl = self._fake_controller()
            err = io.StringIO()
            with mock.patch(
                "python_agent_harness.io.persistence.find_session_by_title", return_value=path
            ) as find:
                ok = restore_session(ctrl, "MY SESSION", err)
        self.assertTrue(ok)
        find.assert_called_once_with("MY SESSION")
        self.assertEqual(ctrl.store.title, "my session")

    def test_restore_agent_failure_resets_to_default(self):
        import tempfile

        with tempfile.TemporaryDirectory() as d:
            from python_agent_harness.io.persistence import SessionPersistence

            store = SessionPersistence(project_dir=d, model="gpt-x", agent="ghost")
            store.file_path = os.path.join(d, "ghost-session.md")
            path = store.save("**user**: hi\n\n**assistant**: yo\n")
            ctrl = self._fake_controller()
            ctrl.switch_agent.side_effect = [(False, "no such agent: ghost"), (True, "agent ok")]
            err = io.StringIO()
            ok = restore_session(ctrl, path, err)
        self.assertTrue(ok)
        self.assertEqual(
            ctrl.switch_agent.call_args_list,
            [mock.call("ghost"), mock.call("default")],
        )
        self.assertIn("warning: no such agent: ghost", err.getvalue())

    def test_restore_default_model_via_pseudo_profile(self):
        import tempfile

        with tempfile.TemporaryDirectory() as d:
            path = self._write_session(d)  # saved model gpt-x
            ctrl = self._fake_controller()
            ctrl.model = "drifted-model"
            ctrl.llm_settings = {"model": "gpt-x"}
            err = io.StringIO()
            ok = restore_session(ctrl, path, err)
        self.assertTrue(ok)
        ctrl.switch_model.assert_called_once_with("default")

    def test_restore_model_via_matching_profile(self):
        import tempfile

        with tempfile.TemporaryDirectory() as d:
            path = self._write_session(d)  # saved model gpt-x
            ctrl = self._fake_controller()
            ctrl.model = "m1"
            ctrl.llm_settings = {"model": "other"}
            ctrl.model_profiles = {"prof": {"model": "gpt-x"}}
            ctrl.switch_model.side_effect = [(False, "unknown model"), (True, "switched")]
            err = io.StringIO()
            ok = restore_session(ctrl, path, err)
        self.assertTrue(ok)
        self.assertEqual(
            ctrl.switch_model.call_args_list,
            [mock.call("gpt-x"), mock.call("prof")],
        )

    def test_restore_model_without_profile_warns(self):
        import tempfile

        with tempfile.TemporaryDirectory() as d:
            path = self._write_session(d)  # saved model gpt-x
            ctrl = self._fake_controller()
            ctrl.model = "m1"
            ctrl.llm_settings = {"model": "other"}
            ctrl.model_profiles = {}
            ctrl.switch_model.side_effect = [(False, "unknown model")]
            err = io.StringIO()
            ok = restore_session(ctrl, path, err)
        self.assertTrue(ok)
        self.assertIn("has no matching profile", err.getvalue())

    def test_empty_prompt_rejected_before_submit(self):
        for prompt in ("", "  \n"):
            session = mock.Mock()
            err = io.StringIO()
            with mock.patch("python_agent_harness.entry.headless.Controller") as ctrl_cls:
                rc = run_headless(session, prompt, err=err)
            self.assertEqual(rc, 1)
            ctrl_cls.return_value.submit.assert_not_called()
            self.assertIn("non-empty prompt", err.getvalue())

    def test_restore_failure_exit_code(self):
        session = mock.Mock()
        session.last_messages = []
        with mock.patch("python_agent_harness.entry.headless.restore_session", return_value=False):
            rc = run_headless(session, "hi", restore="nope")
        self.assertEqual(rc, 1)

    def test_restore_sets_the_history_the_next_run_sends(self):
        """restore_session must replace ``conversation_history`` (what
        Controller.submit sends), not only ``last_messages`` (what views
        render).  Setting only the latter made --restore runs send just
        the new prompt, and the follow-up save overwrote the restored
        session file with that single turn."""
        with tempfile.TemporaryDirectory() as d:
            path = self._write_session(d)
            ctrl = self._fake_controller()
            ok = restore_session(ctrl, path, io.StringIO())
        self.assertTrue(ok)
        self.assertEqual([m.text() for m in ctrl.conversation_history], ["hello", "hi there"])

    def test_headless_restore_sends_saved_history_to_the_model(self):
        """End to end: a real Controller + Session; the first request
        after --restore carries the saved turns before the new prompt."""
        from tests.support.agent_test_utils import FakeClient, RecordingSession

        with tempfile.TemporaryDirectory() as d:
            session = RecordingSession(project_dir=d)
            path = self._write_session(d)
            client = FakeClient([("answer", None), ("title", None)])
            session.client = client
            rc = run_headless(
                session, "follow-up", out=io.StringIO(), err=io.StringIO(), restore=path
            )
        self.assertEqual(rc, 0)
        sent = [(m["role"], m["content"]) for m in client.calls[0]]
        self.assertEqual(
            sent,
            [("user", "hello"), ("assistant", "hi there"), ("user", "follow-up")],
        )

    def test_unreadable_session_file_fails_cleanly(self):
        """An OSError reading the session file is reported, not raised."""
        with tempfile.TemporaryDirectory() as d:
            path = self._write_session(d)
            err = io.StringIO()
            with mock.patch(
                "python_agent_harness.entry.restore.open",
                side_effect=OSError("denied"),
                create=True,
            ):
                ok = restore_session(self._fake_controller(), path, err)
        self.assertFalse(ok)
        self.assertIn("cannot read", err.getvalue())


class TestUsageSnapshot(unittest.TestCase):
    """headless.usage_snapshot: shared by the headless and serve result lines."""

    def test_no_totals_is_none(self):
        self.assertIsNone(usage_snapshot(SimpleNamespace()))
        self.assertIsNone(usage_snapshot(SimpleNamespace(usage_totals=None)))

    def test_copies_numeric_totals_and_ignores_the_rest(self):
        totals = {"input": 12, "output": 3.0, "rounds": True, "_lock": threading.Lock()}
        self.assertEqual(
            usage_snapshot(SimpleNamespace(usage_totals=totals)),
            {"input": 12, "output": 3, "rounds": 0, "cached": 0, "cache_hit_pct": 0.0},
        )

    def test_missing_lock_and_keys_default_to_zero(self):
        self.assertEqual(
            usage_snapshot(SimpleNamespace(usage_totals={})),
            {"input": 0, "output": 0, "rounds": 0, "cached": 0, "cache_hit_pct": None},
        )

    def test_cache_hit_pct_computed_from_totals(self):
        """The percentage is computed from the snapshot totals."""
        totals = {"input": 500, "output": 42, "cached": 400, "rounds": 3}
        self.assertEqual(
            usage_snapshot(SimpleNamespace(usage_totals=totals))["cache_hit_pct"],
            80.0,
        )

    def _lines(self, out: io.StringIO) -> list[dict]:
        import json

        return [json.loads(line) for line in out.getvalue().splitlines() if line]

    def test_events_emitted_as_json_lines(self):
        import json

        out = io.StringIO()
        err = io.StringIO()
        view = JsonlView(out=out, err=err)
        view.emit_start("do it", ["w1"])
        view.on_delta("hello ")
        view.on_notify("tool_start", ["Read"])
        view.on_notify("error", "no quota")
        view.on_log("warming up")
        view.emit_result("Done.")
        lines = [json.loads(line) for line in out.getvalue().splitlines() if line]
        self.assertEqual(
            lines[0],
            {"seq": 1, "protocol": 1, "type": "start", "prompt": "do it", "warnings": ["w1"]},
        )
        # "hello " streams as "hello": the delta filter holds trailing
        # whitespace (strip_final_check would rstrip it away if a
        # [FINAL CHECK] block followed) and releases it at the message
        # boundary below.
        self.assertEqual(lines[1], {"seq": 2, "protocol": 1, "type": "delta", "text": "hello"})
        self.assertEqual(lines[2], {"seq": 3, "protocol": 1, "type": "delta", "text": " "})
        self.assertEqual(
            lines[3],
            {"seq": 4, "protocol": 1, "type": "notify", "kind": "tool_start", "data": ["Read"]},
        )
        self.assertEqual(
            lines[4],
            {"seq": 5, "protocol": 1, "type": "notify", "kind": "error", "data": "no quota"},
        )
        self.assertEqual(
            lines[5], {"seq": 6, "protocol": 1, "type": "log", "message": "warming up"}
        )
        # the error seen during the run is reported on the result line,
        # structured as {"code", "message"} with a flat mirror list
        self.assertEqual(
            lines[6],
            {
                "seq": 7,
                "protocol": 1,
                "type": "result",
                "answer": "Done.",
                "errors": [{"code": "unknown", "message": "no quota"}],
                "error_messages": ["no quota"],
                "cancelled": False,
            },
        )
        # each line is compact single-line JSON: no embedded newlines
        self.assertTrue(all("\n" not in line for line in out.getvalue().splitlines()))

    def test_delta_stream_filters_final_check_block(self):
        """The [FINAL CHECK] block never reaches the delta stream, not even
        as a half-streamed prefix: the tail is withheld until the block is
        ruled out, so concatenated deltas equal the filtered answer."""
        out = io.StringIO()
        view = JsonlView(out=out)
        view.emit_start("p", [])
        view.on_delta("Done. ")
        view.on_delta("\n\n[FINAL")
        view.on_delta(" CHECK]\n- Goal: g\n- Status: SUCCESS\n- Evidence: e")
        view.emit_result("Done.")
        lines = self._lines(out)
        deltas = [line["text"] for line in lines if line["type"] == "delta"]
        # exactly what the TUI shows -- no "[FINAL" fragment leaks out
        self.assertEqual("".join(deltas), "Done.")
        full = "Done. \n\n[FINAL CHECK]\n- Goal: g\n- Status: SUCCESS\n- Evidence: e"
        self.assertEqual("".join(deltas), strip_final_check(full))

    def test_reasoning_streams_as_delta_events(self):
        """Wire format unchanged: reasoning chunks ride `delta` events
        ahead of the answer, as before the reasoning channel split."""
        out = io.StringIO()
        view = JsonlView(out=out)
        view.emit_start("p", [])
        view.on_reasoning_delta("thinking... ")
        view.on_delta("answer")
        view.emit_result("answer")
        lines = self._lines(out)
        deltas = [line["text"] for line in lines if line["type"] == "delta"]
        self.assertEqual("".join(deltas), "thinking... answer")
        self.assertEqual(lines[-1]["type"], "result")

    def test_delta_stream_releases_tail_when_block_ruled_out(self):
        """A header that never completes into a block is real content and
        must still be streamed (released when the message ends)."""
        out = io.StringIO()
        view = JsonlView(out=out)
        view.emit_start("p", [])
        view.on_delta("see the ")
        view.on_delta("[final check] section")
        view.emit_result("x")
        lines = self._lines(out)
        deltas = [line["text"] for line in lines if line["type"] == "delta"]
        self.assertEqual("".join(deltas), "see the [final check] section")

    def test_delta_stream_holds_only_ambiguous_tail(self):
        """Ordinary prose streams through unheld: a bracket that cannot
        start a header is not mistaken for a block in flight."""
        out = io.StringIO()
        view = JsonlView(out=out)
        view.emit_start("p", [])
        view.on_delta("line one\n")
        view.on_delta("see [1] and [2] here")
        lines = self._lines(out)
        deltas = [line["text"] for line in lines if line["type"] == "delta"]
        self.assertEqual("".join(deltas), "line one\nsee [1] and [2] here")

    def test_delta_stream_resets_on_tool_start_and_retry(self):
        """A message boundary starts a fresh filtered stream: the next
        message's [FINAL CHECK] must not be confused with the previous
        message's already-emitted text."""
        out = io.StringIO()
        view = JsonlView(out=out)
        view.emit_start("p", [])
        view.on_delta("First answer.")
        view.on_notify("tool_start", ["Bash"])
        view.on_delta(
            "Second answer.\n\n[FINAL CHECK]\n- Goal: g\n- Status: SUCCESS\n- Evidence: e"
        )
        view.emit_result("x")
        lines = self._lines(out)
        deltas = [line["text"] for line in lines if line["type"] == "delta"]
        self.assertEqual("".join(deltas), "First answer.Second answer.")

    def test_delta_stream_retry_discards_partial(self):
        out = io.StringIO()
        view = JsonlView(out=out)
        view.emit_start("p", [])
        view.on_delta("partial ")
        view.on_notify("retry")
        view.on_delta("fresh start")
        view.emit_result("x")
        lines = self._lines(out)
        deltas = [line["text"] for line in lines if line["type"] == "delta"]
        self.assertEqual("".join(deltas), "partial fresh start")

    def test_delta_stream_parity_holds_for_every_chunk_split(self):
        """The invariant: concatenating the emitted chunks equals
        strip_final_check over the whole message, whatever the network
        chose as chunk boundaries.  Checked exhaustively for every single
        split point plus the char-by-char worst case, because the leak
        this guards against only appears at specific boundaries (a
        half-streamed header, a decoration run before one)."""
        messages = [
            "Done. \n\n[FINAL CHECK]\n- Goal: g\n- Status: SUCCESS\n- Evidence: e",
            "A.\n\n**[FINAL CHECK]**\n- **Goal**: g\n- **Status**: s\n- **Evidence**: e",
            "A.\n\n## Final Check\nGoal: g\nStatus: s\nEvidence: e",
            "a\n\n> **[FINAL CHECK]**\n> Goal: g\n> Status: s\n> Evidence: e",
            "a\n\n> \n[FINAL CHECK]\nGoal: g\nStatus: s\nEvidence: e",
            "s**[FINAL CHECK]**Goal: g Status: s Evidence: e",
            "[FINAL CHECK]\n- Goal: g\n- Status: s\n- Evidence: e",  # check-only
            "see the [final check] section",  # header that never completes
            "let me do the final check now",
            "line one\nsee [1] and [2] here",
            "use 2 * 3 and a_b and #1 in prose",
        ]
        for msg in messages:
            want = strip_final_check(msg)
            # every single split point, and one chunk per character
            splits = [[i] for i in range(1, len(msg))] + [list(range(1, len(msg)))]
            for cuts in [[]] + splits:
                stream = FilteredDeltaStream()
                parts, prev = [], 0
                for cut in cuts:
                    parts.append(msg[prev:cut])
                    prev = cut
                parts.append(msg[prev:])
                got = "".join(stream.feed(p) for p in parts) + stream.flush()
                with self.subTest(msg=msg[:30], cuts=cuts[:3]):
                    self.assertEqual(got, want)

    def test_events_before_start_are_buffered_behind_start_line(self):
        """The worker starts before emit_start runs, so early events must
        be buffered and flushed after start — start is always first."""
        import json

        out = io.StringIO()
        view = JsonlView(out=out)
        # simulate the race: events arrive before emit_start
        view.on_delta("early ")
        view.on_notify("tool_start", ["Bash"])
        view.emit_start("go", [])
        view.on_delta("live")
        view.emit_result("ok")
        lines = [json.loads(line) for line in out.getvalue().splitlines() if line]
        self.assertEqual(lines[0]["type"], "start")
        # trailing whitespace is held by the delta filter and released at
        # the tool_start boundary, so "early " arrives as two deltas --
        # buffering preserves their order behind the start line
        self.assertEqual(lines[1], {"seq": 2, "protocol": 1, "type": "delta", "text": "early"})
        self.assertEqual(lines[2], {"seq": 3, "protocol": 1, "type": "delta", "text": " "})
        self.assertEqual(
            lines[3],
            {"seq": 4, "protocol": 1, "type": "notify", "kind": "tool_start", "data": ["Bash"]},
        )
        self.assertEqual(lines[4], {"seq": 5, "protocol": 1, "type": "delta", "text": "live"})
        self.assertEqual(lines[-1]["type"], "result")

    def test_concurrent_emit_and_start_never_corrupts_stream(self):
        """A worker hammering _emit while emit_start swaps the buffer to
        live mode must not raise (None.append race) and every line must
        stay valid JSON with start first."""
        import json

        for _ in range(20):  # the race is timing-dependent: hammer it
            out = io.StringIO()
            view = JsonlView(out=out)
            errors: list[BaseException] = []

            def worker(view=view, errors=errors) -> None:
                try:
                    for i in range(200):
                        view.on_delta(f"d{i}")
                except BaseException as exc:  # noqa: BLE001 - recorded below
                    errors.append(exc)

            t = threading.Thread(target=worker)
            t.start()
            view.emit_start("go", [])
            t.join()
            view.emit_result("ok")
            self.assertEqual(errors, [])
            lines = [json.loads(line) for line in out.getvalue().splitlines() if line]
            self.assertEqual(lines[0]["type"], "start")
            self.assertEqual(lines[-1]["type"], "result")
            self.assertEqual(len(lines), 202)  # start + 200 deltas + result

    def test_error_notified_recorded_and_echoed_to_err(self):
        out = io.StringIO()
        err = io.StringIO()
        view = JsonlView(out=out, err=err)
        view.on_notify("error", "no quota")
        self.assertEqual(view.errors, ["no quota"])  # parent HeadlessView behavior
        self.assertIn("[error: no quota]", err.getvalue())

    def test_non_error_notify_not_echoed_to_err(self):
        out = io.StringIO()
        err = io.StringIO()
        view = JsonlView(out=out, err=err)
        view.on_notify("tool_start", ["Read"])
        self.assertEqual(err.getvalue(), "")

    def test_deltas_recorded_but_errors_only_from_notify(self):
        out = io.StringIO()
        view = JsonlView(out=out)
        view.on_delta("text")
        self.assertEqual(view.errors, [])

    def test_confirm_auto_approves_and_ask_unanswered(self):
        view = JsonlView()
        self.assertTrue(view.confirm("switch to build?"))
        self.assertEqual(view.ask([{"question": "pick one"}]), "Unanswered")

    def test_run_is_noop(self):
        self.assertIsNone(JsonlView().run())


class TestRunHeadlessJsonl(unittest.TestCase):
    def _fake_handle(self, worker: threading.Thread) -> RunHandle:
        worker.start()
        return RunHandle(
            worker=worker,
            seq=1,
            display_text="hi",
            warnings=[],
        )

    def test_emits_start_and_result_lines(self):
        import json
        import unittest.mock as mock

        session = mock.Mock()
        session.last_messages = [
            Message(
                role="assistant",
                content="Done.\n\n[FINAL CHECK]\n- Goal: g\n- Status: SUCCESS\n- Evidence: e",
            ),
        ]
        session.cancel_event = threading.Event()
        session.model = "m-test"
        session.usage_totals = {"input": 0, "output": 0, "rounds": 0}
        worker = threading.Thread(target=lambda: None)
        handle = self._fake_handle(worker)
        out = io.StringIO()
        with mock.patch("python_agent_harness.entry.headless.Controller") as ctrl_cls:
            ctrl = ctrl_cls.return_value
            ctrl.submit.return_value = handle
            rc = run_headless_jsonl(session, "hello", out=out)
        self.assertEqual(rc, 0)
        lines = [json.loads(line) for line in out.getvalue().splitlines() if line]
        self.assertEqual(
            lines[0],
            {
                "seq": 1,
                "protocol": 1,
                "type": "start",
                "prompt": "hello",
                "warnings": [],
            },
        )
        self.assertEqual(
            lines[-1],
            {
                "seq": 2,
                "protocol": 1,
                "type": "result",
                "answer": "Done.",
                "errors": [],
                "error_messages": [],
                "cancelled": False,
                "usage": {"input": 0, "output": 0, "rounds": 0, "cached": 0, "cache_hit_pct": None},
                "model": "m-test",
            },
        )
        ctrl.submit.assert_called_once_with("hello", max_rounds=None, timeout=None)

    def test_submit_warnings_on_start_line(self):
        import json
        import unittest.mock as mock

        session = mock.Mock()
        session.last_messages = []
        worker = threading.Thread(target=lambda: None)
        handle = self._fake_handle(worker)
        handle.warnings = ["model x does not support image input"]
        out = io.StringIO()
        with mock.patch("python_agent_harness.entry.headless.Controller") as ctrl_cls:
            ctrl_cls.return_value.submit.return_value = handle
            rc = run_headless_jsonl(session, "hi", out=out)
        self.assertEqual(rc, 0)
        start = json.loads(out.getvalue().splitlines()[0])
        self.assertEqual(start["warnings"], ["model x does not support image input"])

    def test_returns_1_when_error_notified(self):
        """An "error" notification during the run must yield exit code 1."""
        import json
        import unittest.mock as mock

        session = mock.Mock()
        session.last_messages = []
        worker = threading.Thread(target=lambda: None)
        handle = self._fake_handle(worker)
        out = io.StringIO()
        err = io.StringIO()

        real_view = JsonlView(out=out, err=err)

        with (
            mock.patch("python_agent_harness.entry.headless.Controller") as ctrl_cls,
            mock.patch("python_agent_harness.entry.headless.JsonlView", return_value=real_view),
        ):
            ctrl_cls.return_value.submit.return_value = handle
            # inject the error the way the agent loop would
            real_view.on_notify("error", "no quota")
            rc = run_headless_jsonl(session, "hi", out=out, err=err)
        self.assertEqual(rc, 1)
        lines = [json.loads(line) for line in out.getvalue().splitlines() if line]
        # the pre-start error event is buffered behind the start line
        notify_idx = next(i for i, line in enumerate(lines) if line["type"] == "notify")
        self.assertEqual(lines[notify_idx]["kind"], "error")
        result = lines[-1]
        self.assertEqual(result["type"], "result")
        self.assertEqual(result["error_messages"], ["no quota"])
        self.assertEqual(result["errors"], [{"code": "unknown", "message": "no quota"}])

    def test_empty_prompt_emits_result_line(self):
        import json
        import unittest.mock as mock

        session = mock.Mock()
        session.last_messages = []
        session.cancel_event = threading.Event()
        session.model = "m-test"
        session.usage_totals = {"input": 0, "output": 0, "rounds": 0}
        out = io.StringIO()
        with mock.patch("python_agent_harness.entry.headless.Controller") as ctrl_cls:
            rc = run_headless_jsonl(session, " ", out=out, err=io.StringIO())
        self.assertEqual(rc, 1)
        ctrl_cls.return_value.submit.assert_not_called()
        lines = [json.loads(line) for line in out.getvalue().splitlines() if line]
        # result is the only line (no start), like a restore failure
        self.assertEqual(len(lines), 1)
        self.assertEqual(lines[0]["type"], "result")
        self.assertEqual(
            lines[0]["errors"],
            [{"code": "protocol", "message": "submit requires a non-empty prompt"}],
        )

    def test_restore_failure_emits_result_line(self):
        import json
        import unittest.mock as mock

        session = mock.Mock()
        session.last_messages = []
        session.cancel_event = threading.Event()
        session.model = "m-test"
        session.usage_totals = {"input": 0, "output": 0, "rounds": 0}
        out = io.StringIO()
        err = io.StringIO()
        with (
            mock.patch("python_agent_harness.entry.headless.Controller") as ctrl_cls,
            mock.patch(
                "python_agent_harness.entry.headless.restore_session",
                return_value=False,
            ) as restore,
        ):
            ctrl_cls.return_value.attach_view.return_value = None
            rc = run_headless_jsonl(session, "hi", out=out, err=err, restore="nope")
        self.assertEqual(rc, 1)
        restore.assert_called_once()
        lines = [json.loads(line) for line in out.getvalue().splitlines() if line]
        # result is the only line (no start), with the failure reason
        self.assertEqual(len(lines), 1)
        self.assertEqual(
            lines[0],
            {
                "seq": 1,
                "protocol": 1,
                "type": "result",
                "answer": "",
                "errors": [{"code": "restore", "message": "restore failed"}],
                "error_messages": ["restore failed"],
                "cancelled": False,
                "usage": {"input": 0, "output": 0, "rounds": 0, "cached": 0, "cache_hit_pct": None},
                "model": "m-test",
            },
        )

    def test_jsonl_model_selection_applied(self):
        session = mock.Mock()
        session.last_messages = []
        worker = threading.Thread(target=lambda: None)
        handle = self._fake_handle(worker)
        out = io.StringIO()
        with (
            mock.patch("python_agent_harness.entry.headless.Controller") as ctrl_cls,
            mock.patch("python_agent_harness.entry.headless._select_model") as select,
        ):
            ctrl_cls.return_value.submit.return_value = handle
            rc = run_headless_jsonl(session, "hi", model="fast", out=out)
        self.assertEqual(rc, 0)
        select.assert_called_once()
        self.assertEqual(select.call_args.args[1], "fast")


class TestCliHeadless(unittest.TestCase):
    def test_headless_flag_routes_to_run_headless(self):
        import unittest.mock as mock

        session = mock.Mock()
        with (
            mock.patch(
                "python_agent_harness.entry.cli.make_session_with_mcp", return_value=session
            ),
            mock.patch("python_agent_harness.entry.headless.run_headless") as rh,
        ):
            rc = cli.main(["headless", "fix it", "--project", "/tmp/proj"])
        self.assertEqual(rc, rh.return_value)
        rh.assert_called_once()
        self.assertEqual(rh.call_args.args[0], session)
        self.assertEqual(rh.call_args.args[1], "fix it")
        session.close.assert_called_once()

    def test_headless_reads_prompt_from_stdin(self):
        import unittest.mock as mock

        session = mock.Mock()
        with (
            mock.patch(
                "python_agent_harness.entry.cli.make_session_with_mcp", return_value=session
            ),
            mock.patch("python_agent_harness.entry.headless.run_headless") as rh,
            mock.patch("sys.stdin", io.StringIO("from stdin")),
        ):
            rc = cli.main(["headless", "--project", "/tmp/proj"])
        self.assertEqual(rc, rh.return_value)
        self.assertEqual(rh.call_args.args[1], "from stdin")
        session.close.assert_called_once()

    def test_headless_closes_session_on_error(self):
        import unittest.mock as mock

        session = mock.Mock()
        with (
            mock.patch(
                "python_agent_harness.entry.cli.make_session_with_mcp", return_value=session
            ),
            mock.patch(
                "python_agent_harness.entry.headless.run_headless",
                side_effect=RuntimeError("boom"),
            ),
            self.assertRaises(RuntimeError),
        ):
            cli.main(["headless", "x", "--project", "/tmp/proj"])
        session.close.assert_called_once()

    def test_headless_model_flag_passed_through(self):
        import unittest.mock as mock

        session = mock.Mock()
        with (
            mock.patch(
                "python_agent_harness.entry.cli.make_session_with_mcp", return_value=session
            ),
            mock.patch("python_agent_harness.entry.headless.run_headless") as rh,
        ):
            cli.main(["headless", "hi", "--model", "fast"])
        self.assertEqual(rh.call_args.kwargs["model"], "fast")

    def test_headless_restore_flag_passed_through(self):
        import unittest.mock as mock

        session = mock.Mock()
        with (
            mock.patch(
                "python_agent_harness.entry.cli.make_session_with_mcp", return_value=session
            ),
            mock.patch("python_agent_harness.entry.headless.run_headless") as rh,
        ):
            cli.main(["headless", "fix it", "--restore", "my-session"])
        self.assertEqual(rh.call_args.kwargs["restore"], "my-session")

    def test_headless_bare_restore_defaults_to_latest(self):
        import unittest.mock as mock

        session = mock.Mock()
        with (
            mock.patch(
                "python_agent_harness.entry.cli.make_session_with_mcp", return_value=session
            ),
            mock.patch("python_agent_harness.entry.headless.run_headless") as rh,
        ):
            cli.main(["headless", "fix it", "--restore"])
        self.assertEqual(rh.call_args.kwargs["restore"], "")

    def test_headless_json_flag_routes_to_run_headless_jsonl(self):
        import unittest.mock as mock

        session = mock.Mock()
        with (
            mock.patch(
                "python_agent_harness.entry.cli.make_session_with_mcp", return_value=session
            ),
            mock.patch("python_agent_harness.entry.headless.run_headless_jsonl") as rhj,
            mock.patch("python_agent_harness.entry.headless.run_headless") as rh,
        ):
            rc = cli.main(["headless", "fix it", "--json"])
        self.assertEqual(rc, rhj.return_value)
        rhj.assert_called_once()
        self.assertEqual(rhj.call_args.args[1], "fix it")
        rh.assert_not_called()  # plain runner must not run too
        session.close.assert_called_once()

    def test_headless_without_json_flag_keeps_plain_runner(self):
        import unittest.mock as mock

        session = mock.Mock()
        with (
            mock.patch(
                "python_agent_harness.entry.cli.make_session_with_mcp", return_value=session
            ),
            mock.patch("python_agent_harness.entry.headless.run_headless_jsonl") as rhj,
            mock.patch("python_agent_harness.entry.headless.run_headless") as rh,
        ):
            cli.main(["headless", "fix it"])
        rh.assert_called_once()
        rhj.assert_not_called()

    def test_parser_has_json_flag(self):
        parser = cli.build_parser()
        args = parser.parse_args(["headless", "p", "--json"])
        self.assertTrue(args.json)
        args = parser.parse_args(["headless", "p"])
        self.assertFalse(args.json)

    def test_parser_has_headless_and_prompt(self):
        parser = cli.build_parser()
        args = parser.parse_args(["headless", "p", "--project", "/tmp/proj"])
        self.assertEqual(args.command, "headless")
        self.assertEqual(args.prompt, "p")
        self.assertEqual(args.project, "/tmp/proj")


class TestProtocolHardening(unittest.TestCase):
    """--json exec-protocol hardening: seq/run_id correlation, usage and
    model on every result line, graceful signal cancel, run budgets."""

    def _session(self) -> mock.Mock:
        s = mock.Mock()
        s.last_messages = []
        s.cancel_event = threading.Event()
        s.model = "m-test"
        s.usage_totals = {"input": 120, "output": 45, "rounds": 2}
        return s

    def test_seq_monotonic_across_all_lines(self):
        out = io.StringIO()
        view = JsonlView(out=out)
        view.on_delta("a")
        view.on_log("l")
        view.emit_start("p", [])
        view.on_delta("b")
        view.emit_result("done")
        seqs = [json.loads(line)["seq"] for line in out.getvalue().splitlines() if line]
        self.assertEqual(seqs, [1, 2, 3, 4, 5])

    def test_run_id_echoed_on_every_line(self):
        out = io.StringIO()
        view = JsonlView(out=out, run_id="exec-42")
        view.emit_start("p", [])
        view.on_notify("tool_start", ["Read"])
        view.emit_result("done")
        lines = [json.loads(line) for line in out.getvalue().splitlines() if line]
        self.assertTrue(lines)
        self.assertTrue(all(line["run_id"] == "exec-42" for line in lines))

    def test_no_run_id_field_when_unset(self):
        out = io.StringIO()
        view = JsonlView(out=out)
        view.emit_start("p", [])
        lines = [json.loads(line) for line in out.getvalue().splitlines() if line]
        self.assertNotIn("run_id", lines[0])

    def test_result_line_carries_usage_model_cancelled(self):
        session = self._session()
        session.last_messages = [Message(role="assistant", content="done")]
        worker = threading.Thread(target=lambda: None)
        worker.start()
        handle = RunHandle(worker=worker, seq=1, display_text="hi", warnings=[])
        out = io.StringIO()
        with mock.patch("python_agent_harness.entry.headless.Controller") as ctrl_cls:
            ctrl_cls.return_value.submit.return_value = handle
            rc = run_headless_jsonl(session, "hi", out=out)
        self.assertEqual(rc, 0)
        result = json.loads(out.getvalue().splitlines()[-1])
        self.assertEqual(
            result["usage"],
            {"input": 120, "output": 45, "rounds": 2, "cached": 0, "cache_hit_pct": 0.0},
        )
        self.assertEqual(result["model"], "m-test")
        self.assertIs(result["cancelled"], False)

    def test_result_line_with_lone_surrogate_still_written(self):
        """A restored session can carry a lone surrogate; the answer is
        JSON-encoded with ensure_ascii=False and written to the driver's
        stdout, where the encode raised UnicodeEncodeError — the run ended
        with a `start` line and no terminal `result` line, hanging the
        driver.  The sink must sanitize."""
        session = self._session()
        session.last_messages = [Message(role="assistant", content="caf\udce9 done")]
        worker = threading.Thread(target=lambda: None)
        worker.start()
        handle = RunHandle(worker=worker, seq=1, display_text="hi", warnings=[])
        with (
            tempfile.TemporaryDirectory() as d,
            open(os.path.join(d, "out.jsonl"), "w", encoding="utf-8", errors="strict") as out,
            mock.patch("python_agent_harness.entry.headless.Controller") as ctrl_cls,
        ):
            path = os.path.join(d, "out.jsonl")
            ctrl_cls.return_value.submit.return_value = handle
            rc = run_headless_jsonl(session, "hi", out=out)
            with open(path, encoding="utf-8") as fh:
                lines = [json.loads(x) for x in fh.read().splitlines() if x]
        self.assertEqual(rc, 0)
        self.assertEqual(lines[-1]["type"], "result")
        self.assertEqual(lines[-1]["answer"], "caf\ufffd done")

    def test_plain_headless_surrogate_answer_still_written(self):
        """run_headless prints the answer verbatim on a strict-UTF-8
        stdout; the write used to raise and lose the result entirely."""
        session = self._session()
        session.last_messages = [Message(role="assistant", content="caf\udce9 done")]
        worker = threading.Thread(target=lambda: None)
        worker.start()
        handle = RunHandle(worker=worker, seq=1, display_text="hi", warnings=[])
        with (
            tempfile.TemporaryDirectory() as d,
            open(os.path.join(d, "out.txt"), "w", encoding="utf-8", errors="strict") as out,
            mock.patch("python_agent_harness.entry.headless.Controller") as ctrl_cls,
        ):
            path = os.path.join(d, "out.txt")
            ctrl_cls.return_value.submit.return_value = handle
            rc = run_headless(session, "hi", out=out)
            with open(path, encoding="utf-8") as fh:
                data = fh.read()
        self.assertEqual(rc, 0)
        self.assertEqual(data, "caf\ufffd done\n")

    def test_final_answer_text_sanitizes_surrogates(self):
        session = self._session()
        session.last_messages = [
            Message(role="user", content="q"),
            Message(role="assistant", content="caf\udce9 done"),
        ]
        self.assertEqual(final_answer_text(session), "caf\ufffd done")

    def test_usage_read_after_submit_swaps_totals(self):
        """submit() replaces session.usage_totals with a fresh dict; the
        result line must snapshot the CURRENT totals (the ones the run
        actually bumped), not the pre-submit reference (always zeros)."""
        session = self._session()
        session.last_messages = [Message(role="assistant", content="done")]
        worker = threading.Thread(target=lambda: None)
        worker.start()
        handle = RunHandle(worker=worker, seq=1, display_text="hi", warnings=[])

        def swap_totals(prompt, **kwargs):
            # emulate Controller.submit: the run bumps a NEW dict
            session.usage_totals = {"input": 500, "output": 42, "rounds": 3}
            return handle

        out = io.StringIO()
        with mock.patch("python_agent_harness.entry.headless.Controller") as ctrl_cls:
            ctrl_cls.return_value.submit.side_effect = swap_totals
            rc = run_headless_jsonl(session, "hi", out=out)
        self.assertEqual(rc, 0)
        result = json.loads(out.getvalue().splitlines()[-1])
        self.assertEqual(
            result["usage"],
            {"input": 500, "output": 42, "rounds": 3, "cached": 0, "cache_hit_pct": 0.0},
        )

    def test_cancel_produces_result_line_and_exit_1(self):
        session = self._session()
        session.cancel_event.set()
        worker = threading.Thread(target=lambda: None)
        worker.start()
        handle = RunHandle(worker=worker, seq=1, display_text="hi", warnings=[])
        out = io.StringIO()
        with mock.patch("python_agent_harness.entry.headless.Controller") as ctrl_cls:
            ctrl_cls.return_value.submit.return_value = handle
            rc = run_headless_jsonl(session, "hi", out=out)
        self.assertEqual(rc, 1)
        result = json.loads(out.getvalue().splitlines()[-1])
        self.assertIs(result["cancelled"], True)
        self.assertEqual(result["errors"], [])

    def test_budget_params_passed_to_submit(self):
        session = self._session()
        worker = threading.Thread(target=lambda: None)
        worker.start()
        handle = RunHandle(worker=worker, seq=1, display_text="hi", warnings=[])
        out = io.StringIO()
        with mock.patch("python_agent_harness.entry.headless.Controller") as ctrl_cls:
            ctrl_cls.return_value.submit.return_value = handle
            rc = run_headless_jsonl(session, "hi", out=out, max_rounds=7, timeout=120.0)
        self.assertEqual(rc, 0)
        ctrl_cls.return_value.submit.assert_called_once_with("hi", max_rounds=7, timeout=120.0)

    def test_signal_handler_cancels_and_restores(self):
        import signal as signal_mod

        class _Cancellable:
            def __init__(self) -> None:
                self.cancel_event = threading.Event()

            def cancel(self) -> None:
                self.cancel_event.set()

        session = _Cancellable()
        delivered: list[int] = []
        orig_int = signal_mod.getsignal(signal_mod.SIGINT)
        orig_term = signal_mod.getsignal(signal_mod.SIGTERM)
        self.addCleanup(signal_mod.signal, signal_mod.SIGINT, orig_int)
        self.addCleanup(signal_mod.signal, signal_mod.SIGTERM, orig_term)
        canceller = signal_canceller(session)
        with canceller:
            for sig in (signal_mod.SIGINT, signal_mod.SIGTERM):
                handler = signal_mod.getsignal(sig)
                # the installed handler IS the canceller's: invoke it the
                # way the OS would deliver the signal
                self.assertTrue(callable(handler))
                handler(sig, None)
                delivered.append(sig)
            self.assertTrue(session.cancel_event.is_set())
        # previous handlers restored on exit
        self.assertIs(signal_mod.getsignal(signal_mod.SIGINT), orig_int)
        self.assertIs(signal_mod.getsignal(signal_mod.SIGTERM), orig_term)
        self.assertEqual(delivered, [signal_mod.SIGINT, signal_mod.SIGTERM])

    def test_signal_canceller_noop_outside_main_thread(self):
        session = self._session()
        errors: list[BaseException] = []
        done = threading.Event()

        def run() -> None:
            try:
                with signal_canceller(session):
                    pass  # ValueError from signal.signal is swallowed
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)
            finally:
                done.set()

        t = threading.Thread(target=run)
        t.start()
        t.join(timeout=5)
        self.assertTrue(done.is_set())
        self.assertEqual(errors, [])

    def test_plain_runner_reports_cancelled(self):
        session = self._session()
        session.cancel_event.set()
        worker = threading.Thread(target=lambda: None)
        worker.start()
        handle = RunHandle(worker=worker, seq=1, display_text="hi", warnings=[])
        err = io.StringIO()
        out = io.StringIO()
        with mock.patch("python_agent_harness.entry.headless.Controller") as ctrl_cls:
            ctrl_cls.return_value.submit.return_value = handle
            rc = run_headless(session, "hi", out=out, err=err)
        self.assertEqual(rc, 1)
        self.assertIn("[cancelled]", err.getvalue())

    def test_plain_runner_budget_params_passed(self):
        session = self._session()
        worker = threading.Thread(target=lambda: None)
        worker.start()
        handle = RunHandle(worker=worker, seq=1, display_text="hi", warnings=[])
        with mock.patch("python_agent_harness.entry.headless.Controller") as ctrl_cls:
            ctrl_cls.return_value.submit.return_value = handle
            rc = run_headless(session, "hi", max_rounds=3, timeout=10.0)
        self.assertEqual(rc, 0)
        ctrl_cls.return_value.submit.assert_called_once_with("hi", max_rounds=3, timeout=10.0)


class TestCliBudgetFlags(unittest.TestCase):
    """CLI plumbing for the unattended-run budget flags."""

    def test_parser_accepts_budget_and_run_id_flags(self):
        parser = cli.build_parser()
        args = parser.parse_args(
            ["headless", "p", "--max-rounds", "25", "--timeout", "300.5", "--run-id", "exec-9"]
        )
        self.assertEqual(args.max_rounds, 25)
        self.assertEqual(args.timeout, 300.5)
        self.assertEqual(args.run_id, "exec-9")

    def test_budget_flags_default_to_none(self):
        parser = cli.build_parser()
        args = parser.parse_args(["headless", "p"])
        self.assertIsNone(args.max_rounds)
        self.assertIsNone(args.timeout)
        self.assertIsNone(args.run_id)

    def test_flags_passed_to_jsonl_runner(self):
        session = mock.Mock()
        with (
            mock.patch(
                "python_agent_harness.entry.cli.make_session_with_mcp", return_value=session
            ),
            mock.patch("python_agent_harness.entry.headless.run_headless_jsonl") as rhj,
        ):
            cli.main(
                [
                    "headless",
                    "hi",
                    "--json",
                    "--max-rounds",
                    "7",
                    "--timeout",
                    "120",
                    "--run-id",
                    "exec-1",
                ]
            )
        self.assertEqual(rhj.call_args.kwargs["max_rounds"], 7)
        self.assertEqual(rhj.call_args.kwargs["timeout"], 120.0)
        self.assertEqual(rhj.call_args.kwargs["run_id"], "exec-1")

    def test_flags_passed_to_plain_runner(self):
        session = mock.Mock()
        with (
            mock.patch(
                "python_agent_harness.entry.cli.make_session_with_mcp", return_value=session
            ),
            mock.patch("python_agent_harness.entry.headless.run_headless") as rh,
        ):
            cli.main(["headless", "hi", "--max-rounds", "7"])
        self.assertEqual(rh.call_args.kwargs["max_rounds"], 7)

    def test_config_defaults_used_when_flags_unset(self):
        session = mock.Mock()
        with (
            mock.patch(
                "python_agent_harness.entry.cli.make_session_with_mcp", return_value=session
            ),
            mock.patch("python_agent_harness.entry.headless.run_headless") as rh,
            mock.patch(
                "python_agent_harness.session.config.load_headless_limits",
                return_value=(15, 90.0),
            ),
        ):
            cli.main(["headless", "hi"])
        self.assertEqual(rh.call_args.kwargs["max_rounds"], 15)
        self.assertEqual(rh.call_args.kwargs["timeout"], 90.0)

    def test_flag_zero_disables_config_budget(self):
        session = mock.Mock()
        with (
            mock.patch(
                "python_agent_harness.entry.cli.make_session_with_mcp", return_value=session
            ),
            mock.patch("python_agent_harness.entry.headless.run_headless") as rh,
            mock.patch(
                "python_agent_harness.session.config.load_headless_limits",
                return_value=(15, 90.0),
            ),
        ):
            cli.main(["headless", "hi", "--max-rounds", "0", "--timeout", "0"])
        self.assertIsNone(rh.call_args.kwargs["max_rounds"])
        self.assertIsNone(rh.call_args.kwargs["timeout"])


class TestStructuredErrors(unittest.TestCase):
    """The wire error taxonomy: message-text classification and the
    structured ``errors`` / ``error_messages`` result pairing."""

    def test_message_text_classification(self):
        from python_agent_harness.entry.headless import _as_error

        cases = {
            "Error: round budget exhausted before the run finished": "budget",
            "Error: run exceeded the 90s wall-clock limit": "timeout",
            "restore failed": "restore",
            "run produced no answer": "no_answer",
            "Error: API error 429: no quota": "unknown",
        }
        for message, code in cases.items():
            with self.subTest(message=message):
                self.assertEqual(_as_error(message), {"code": code, "message": message})

    def test_dict_forms(self):
        from python_agent_harness.entry.headless import _as_error

        # canonical form
        self.assertEqual(
            _as_error({"code": "budget", "message": "x"}),
            {"code": "budget", "message": "x"},
        )
        # flat {"error": "msg"} keeps its text (no silent empty message)
        self.assertEqual(_as_error({"error": "boom"}), {"code": "unknown", "message": "boom"})
        # nested {"error": {...}} unwraps
        self.assertEqual(
            _as_error({"error": {"code": "timeout", "message": "late"}}),
            {"code": "timeout", "message": "late"},
        )
        # an out-of-table code degrades to "unknown", message intact
        self.assertEqual(
            _as_error({"code": "weird", "message": "m"}), {"code": "unknown", "message": "m"}
        )

    def test_structured_errors_mirror(self):
        from python_agent_harness.entry.headless import _structured_errors

        self.assertEqual(_structured_errors(None), [])
        self.assertEqual(_structured_errors([]), [])
        structured = _structured_errors(["restore failed", "no quota"])
        self.assertEqual(
            structured,
            [
                {"code": "restore", "message": "restore failed"},
                {"code": "unknown", "message": "no quota"},
            ],
        )
        self.assertEqual([e["message"] for e in structured], ["restore failed", "no quota"])

    def test_result_line_carries_protocol_and_mirrors(self):
        out = io.StringIO()
        view = JsonlView(out=out)
        view.emit_start("p", [])
        view.on_notify("error", "Error: run exceeded the 10s wall-clock limit")
        view.emit_result("partial")
        lines = [json.loads(line) for line in out.getvalue().splitlines() if line]
        self.assertTrue(all(line["protocol"] == 1 for line in lines))
        result = lines[-1]
        message = "Error: run exceeded the 10s wall-clock limit"
        self.assertEqual(result["errors"], [{"code": "timeout", "message": message}])
        self.assertEqual(result["error_messages"], [message])


if __name__ == "__main__":
    unittest.main()
