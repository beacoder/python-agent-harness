"""Extra Controller tests: submit with only failed @file references,
the attachment path of _build_user_message, and the staleness/restore
guards of _run_worker."""

from __future__ import annotations

import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root

import tests  # noqa: F401,E402  (side-effect: hermetic config, see tests/__init__.py)
from python_agent_harness.core.models import Message, TextPart
from python_agent_harness.entry.controller import Controller


class FakeSession:
    """Minimal session surface used by the tested Controller paths."""

    def __init__(self) -> None:
        self.project_dir = "/tmp"
        self.run_generation = 0
        self.last_messages: list[Message] = []
        self.cancel_event = threading.Event()
        self.llm_settings: dict = {}
        self.model_profiles: dict = {}
        self.client = mock.Mock()
        self.model = "test-model"
        self.supports_image_input = False
        self.system_prompt = "you are a fake session"
        self.store = mock.Mock()

    def clear_todos(self) -> None:
        pass

    def notify(self, kind: str, data=None) -> None:
        pass

    def log(self, msg: str) -> None:
        pass


class TestSubmitWithoutContent(unittest.TestCase):
    def test_only_failed_references_returns_none(self):
        """The guard fires when parsing left nothing to send: no
        attachments, empty cleaned text, errors present (the parser's
        contract that drives this branch)."""
        from python_agent_harness.io.attachments import AttachmentError

        ctrl = Controller(FakeSession())
        err = AttachmentError("missing.txt", "file not found: missing.txt")
        with mock.patch(
            "python_agent_harness.entry.message_builder.parse_at_references",
            return_value=("", [], [err]),
        ):
            handle = ctrl.submit("@missing.txt")
        self.assertIsNone(handle)

    def test_failed_reference_keeps_token_in_text(self):
        """A failed @file reference is kept verbatim in the message (so
        the user sees what failed) and the error rides on the handle."""
        ctrl = Controller(FakeSession())
        msg, display, errors, _ = ctrl._build_user_message("@missing.txt")
        self.assertIn("@missing.txt", display)
        self.assertEqual(len(errors), 1)
        self.assertIn("missing.txt", errors[0].path)


class TestBuildUserMessage(unittest.TestCase):
    def test_attachment_only_produces_multimodal_message(self):
        ctrl = Controller(FakeSession())
        with tempfile.TemporaryDirectory() as d:
            ctrl.session.project_dir = d
            with open(os.path.join(d, "notes.txt"), "w") as f:
                f.write("content\n")
            msg, display, errors, warnings = ctrl._build_user_message("@notes.txt")
        self.assertEqual(errors, [])
        self.assertIsInstance(msg.content, list)
        self.assertIsInstance(msg.content[0], TextPart)
        # text attachments keep the path as display text (context for
        # the inlined content); images would show a placeholder instead
        self.assertEqual(display, "notes.txt")

    def test_text_plus_attachment_keeps_text_and_parts(self):
        ctrl = Controller(FakeSession())
        with tempfile.TemporaryDirectory() as d:
            ctrl.session.project_dir = d
            with open(os.path.join(d, "data.csv"), "w") as f:
                f.write("a,b\n")
            msg, display, _, _ = ctrl._build_user_message("look at @data.csv please")
        self.assertIsInstance(msg.content, list)
        assert isinstance(msg.content, list)
        self.assertIn("look at", msg.content[0].text)
        self.assertTrue(display.startswith("look at"))

    def test_message_input_passes_through(self):
        ctrl = Controller(FakeSession())
        original = Message(role="user", content="already built")
        msg, display, errors, warnings = ctrl._build_user_message(original)
        self.assertIs(msg, original)
        self.assertEqual(display, "already built")
        self.assertEqual(errors, [])
        self.assertEqual(warnings, [])

    def test_message_with_empty_text_uses_attachment_placeholder(self):
        ctrl = Controller(FakeSession())
        empty = Message(role="user", content="")
        _, display, _, _ = ctrl._build_user_message(empty)
        self.assertEqual(display, "(attachment)")


class TestRunWorkerGuards(unittest.TestCase):
    def _ctrl(self, session: FakeSession) -> Controller:
        return Controller(session)

    def test_skips_history_adoption_when_no_messages(self):
        """last_messages empty -> the salvaged-history adoption is
        skipped (the arc that guards the assignment)."""
        session = FakeSession()
        session.run_generation = 1
        session.last_messages = []
        ctrl = self._ctrl(session)
        with mock.patch("python_agent_harness.entry.controller.run_agent_loop") as loop:
            ctrl._run_worker(Message(role="user", content="hi"), seq=1, system=None, restore=None)
        loop.assert_called_once()  # no exception path
        self.assertEqual(session.run_generation, 1)
        self.assertEqual(len(ctrl.conversation_history), 1)
        self.assertEqual(ctrl.conversation_history[0].role, "user")  # no adoption

    def test_restore_callback_runs_when_current(self):
        session = FakeSession()
        session.run_generation = 1
        session.last_messages = [Message(role="assistant", content="done")]
        ctrl = self._ctrl(session)
        restore = mock.Mock()
        with mock.patch("python_agent_harness.entry.controller.run_agent_loop") as loop:
            ctrl._run_worker(
                Message(role="user", content="hi"), seq=1, system=None, restore=restore
            )
        loop.assert_called_once()  # no exception path
        restore.assert_called_once()
        # adoption ran: the (mocked) loop's last_messages replaced history
        self.assertEqual(ctrl.conversation_history[0].role, "assistant")

    def test_stale_worker_skips_adoption_and_restore(self):
        """A worker whose seq no longer matches must not adopt history
        nor run the restore callback."""
        session = FakeSession()
        session.run_generation = 2  # a newer run started
        session.last_messages = [Message(role="assistant", content="stale")]
        ctrl = self._ctrl(session)
        restore = mock.Mock()
        with mock.patch("python_agent_harness.entry.controller.run_agent_loop") as loop:
            ctrl._run_worker(
                Message(role="user", content="hi"), seq=1, system=None, restore=restore
            )
        loop.assert_called_once()  # no exception path
        restore.assert_not_called()
        self.assertEqual(len(ctrl.conversation_history), 1)  # only the user msg
        self.assertEqual(ctrl.conversation_history[0].role, "user")  # no adoption


class ViewWiringTests(unittest.TestCase):
    """attach_view / detach_view must cover the SAME callback set.

    Exercises the real Controller: the serve tests drive a controller
    double, so a typo'd attribute name here (``notify_func`` for
    ``notify_fn``) would silently leave a run's view wired and let a
    straggler emit into the next run's stream.
    """

    CALLBACKS = ("on_delta", "on_reasoning_delta", "notify_fn", "log_fn", "confirm_fn", "ask_fn")

    def _view(self):
        view = mock.Mock()
        view.on_delta = mock.Mock(name="on_delta")
        view.on_notify = mock.Mock(name="on_notify")
        view.on_log = mock.Mock(name="on_log")
        view.confirm = mock.Mock(name="confirm")
        view.ask = mock.Mock(name="ask")
        return view

    def test_attach_wires_every_callback(self):
        session = FakeSession()
        for name in self.CALLBACKS:
            setattr(session, name, None)
        controller = Controller(session)  # type: ignore[arg-type]
        view = self._view()
        controller.attach_view(view)
        self.assertIs(session.on_delta, view.on_delta)
        self.assertIs(session.on_reasoning_delta, view.on_reasoning_delta)
        self.assertIs(session.notify_fn, view.on_notify)
        self.assertIs(session.log_fn, view.on_log)
        self.assertIs(session.confirm_fn, view.confirm)
        self.assertIs(session.ask_fn, view.ask)

    def test_detach_unwires_every_callback_attach_sets(self):
        """The two must stay in lockstep: anything attach wires,
        detach must clear, or a straggler keeps a live channel."""
        session = FakeSession()
        for name in self.CALLBACKS:
            setattr(session, name, None)
        controller = Controller(session)  # type: ignore[arg-type]
        controller.attach_view(self._view())
        wired = [n for n in self.CALLBACKS if getattr(session, n) is not None]
        self.assertEqual(sorted(wired), sorted(self.CALLBACKS), "attach_view changed shape")

        controller.detach_view()
        still_wired = [n for n in self.CALLBACKS if getattr(session, n) is not None]
        self.assertEqual(still_wired, [], f"detach_view left {still_wired} wired")

    def test_detach_is_idempotent(self):
        session = FakeSession()
        for name in self.CALLBACKS:
            setattr(session, name, None)
        controller = Controller(session)  # type: ignore[arg-type]
        controller.detach_view()
        controller.detach_view()
        for name in self.CALLBACKS:
            self.assertIsNone(getattr(session, name))


class TestControllerSwitchModel(unittest.TestCase):
    def test_switch_drops_reasoning_from_next_run_history(self):
        """The next run starts from conversation_history, so a family
        switch clears its reasoning too; other switches leave it."""
        session = mock.Mock()
        session.model = "deepseek-chat"
        ctrl = Controller(session)
        msg = Message(role="assistant", content="answer", reasoning="old thinking")
        ctrl.conversation_history = [Message(role="user", content="q"), msg]
        session.switch_model.return_value = (False, "unknown model")
        self.assertFalse(ctrl.switch_model("nope")[0])
        self.assertEqual(msg.reasoning, "old thinking")
        models = {"reasoner": "deepseek-reasoner", "glm": "glm-4.7"}

        def switch(name):
            session.model = models[name]
            return True, "switched"

        session.switch_model.side_effect = switch
        # same family (deepseek-chat -> deepseek-reasoner): kept
        self.assertEqual(ctrl.switch_model("reasoner"), (True, "switched"))
        self.assertEqual(msg.reasoning, "old thinking")
        self.assertEqual(ctrl.switch_model("glm"), (True, "switched"))
        self.assertIsNone(msg.reasoning)
        self.assertEqual(msg.content, "answer")


if __name__ == "__main__":
    unittest.main()
