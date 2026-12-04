"""Ctrl-C byte watcher tests: pty terminals deliver Ctrl-C on stdin."""

from __future__ import annotations

import sys
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root

import tests  # noqa: F401,E402  (side-effect: hermetic config, see tests/__init__.py)
from python_agent_harness.tui import stdin_watch


class TestCtrlCWatcherFeed(unittest.TestCase):
    def _watcher(self):
        calls = {"cancel": 0, "text": []}
        watcher = stdin_watch.CtrlCWatcher(
            lambda: calls.__setitem__("cancel", calls["cancel"] + 1),
            lambda text: calls["text"].append(text),
        )
        return watcher, calls

    def test_ctrl_c_byte_cancels(self):
        watcher, calls = self._watcher()
        self.assertTrue(watcher.feed(b"\x03"))
        self.assertEqual(calls["cancel"], 1)
        self.assertEqual(calls["text"], [])

    def test_plain_text_is_kept_not_cancelled(self):
        watcher, calls = self._watcher()
        self.assertFalse(watcher.feed(b"hello"))
        self.assertEqual(calls["cancel"], 0)
        self.assertEqual(calls["text"], ["hello"])

    def test_text_and_ctrl_c_in_one_chunk(self):
        watcher, calls = self._watcher()
        self.assertTrue(watcher.feed(b"ab\x03"))
        self.assertEqual(calls["cancel"], 1)
        self.assertEqual(calls["text"], ["ab"])

    def test_control_bytes_other_than_ctrl_c_are_dropped(self):
        watcher, calls = self._watcher()
        self.assertFalse(watcher.feed(b"\x1b[A"))
        self.assertEqual(calls["cancel"], 0)
        self.assertEqual(calls["text"], [])

    def test_escape_sequences_are_stripped_not_replayed(self):
        """Arrow keys belong to the prompt: no literal "[A" in the replay."""
        watcher, calls = self._watcher()
        self.assertFalse(watcher.feed(b"\x1b[Ahello"))
        self.assertEqual(calls["cancel"], 0)
        self.assertEqual(calls["text"], ["hello"])

    def test_partial_escape_tail_is_carried_to_the_next_chunk(self):
        """An ESC tail must not become text before its sequence completes.

        The tail is carried, so the surrounding text is delivered per
        chunk -- the consumer concatenates (mouse.split's contract).
        """
        watcher, calls = self._watcher()
        self.assertFalse(watcher.feed(b"ok\x1b["))
        self.assertEqual(calls["text"], ["ok"])
        self.assertFalse(watcher.feed(b"Ax"))
        self.assertEqual(calls["text"][-1], "x")

    def test_utf8_character_cut_by_a_read_boundary_survives(self):
        """A multi-byte character split across reads must not be mojibake."""
        watcher, calls = self._watcher()
        char = "é".encode()  # 0xC3 0xA9
        self.assertFalse(watcher.feed(char[:1]))
        self.assertEqual(calls["text"], [])
        self.assertFalse(watcher.feed(char[1:]))
        self.assertEqual(calls["text"], ["é"])

    def test_ctrl_c_inside_a_partial_sequence_still_cancels(self):
        """A cancel byte is acted on even mid-sequence/carry."""
        watcher, calls = self._watcher()
        self.assertTrue(watcher.feed(b"\x1b[\x03"))
        self.assertEqual(calls["cancel"], 1)

    def test_pause_stops_reading_and_resume_restarts_it(self):
        """A question prompt owns stdin; the reader must not race it."""
        watcher, calls = self._watcher()
        blocked = threading.Event()
        gate = threading.Event()
        state = {"phase": "before-pause"}

        def fake_pending(fd: int) -> int:
            if state["phase"] == "before-pause":
                # parked inside the read window when pause() is requested:
                # the re-check after the probe must keep the reader out
                blocked.set()
                gate.wait(2.0)
                state["phase"] = "paused"
                return 1
            return 1 if state["phase"] == "resumed" else 0

        with (
            mock.patch.object(stdin_watch, "_pending_bytes", side_effect=fake_pending),
            mock.patch.object(stdin_watch.os, "read", return_value=b"x") as reader,
        ):
            watcher.start()
            self.assertTrue(blocked.wait(2.0), "reader must reach the probe")
            watcher.pause()
            gate.set()
            time.sleep(0.1)
            self.assertFalse(reader.called, "paused reader must not read")
            watcher.resume()
            state["phase"] = "resumed"
            for _ in range(200):
                if reader.called:
                    break
                time.sleep(0.01)
            watcher.stop()
        self.assertTrue(reader.called)
        self.assertEqual(calls["text"][-1], "x")

    def test_stop_joins_the_reader_thread(self):
        """stop() must not return leaving the reader alive (keystroke theft)."""
        watcher, _ = self._watcher()
        with mock.patch.object(stdin_watch, "_pending_bytes", return_value=0):
            watcher.start()
            watcher.stop()
        self.assertIsNone(watcher._thread)

    def test_no_text_callback_is_allowed(self):
        calls = []
        watcher = stdin_watch.CtrlCWatcher(lambda: calls.append("cancel"))
        self.assertFalse(watcher.feed(b"xyz"))
        self.assertTrue(watcher.feed(b"\x03"))
        self.assertEqual(calls, ["cancel"])

    def test_stop_is_idempotent(self):
        watcher, _ = self._watcher()
        watcher.stop()
        watcher.stop()

    def test_stop_ends_the_reader_promptly(self):
        """A lingering reader would swallow the next prompt's first keystroke."""
        watcher, _ = self._watcher()
        with mock.patch.object(stdin_watch, "_pending_bytes", return_value=0):
            watcher.start()
            time.sleep(0.1)
            watcher.stop()  # joins: the reader must already be gone here
        self.assertFalse(bool(watcher._thread), "reader must exit on stop()")

    def test_waiting_bytes_are_read_and_ctrl_c_cancels(self):
        watcher, calls = self._watcher()
        pending = [3, 0]
        with (
            mock.patch.object(
                stdin_watch,
                "_pending_bytes",
                side_effect=lambda fd: pending.pop(0) if pending else 0,
            ),
            mock.patch.object(stdin_watch.os, "read", return_value=b"\x03"),
        ):
            watcher.start()
            for _ in range(200):
                if calls["cancel"]:
                    break
                time.sleep(0.01)
            watcher.stop()
        self.assertEqual(calls["cancel"], 1)

    def test_unpeekable_stdin_falls_back_to_a_blocking_read(self):
        watcher, _ = self._watcher()
        pending = [-1]
        with (
            mock.patch.object(
                stdin_watch,
                "_pending_bytes",
                side_effect=lambda fd: pending.pop(0) if pending else 0,
            ),
            mock.patch.object(stdin_watch.os, "read", return_value=b"") as reader,
        ):
            watcher.start()
            for _ in range(200):
                if reader.called:
                    break
                time.sleep(0.01)
            watcher.stop()
        self.assertTrue(reader.called)
        self.assertFalse(bool(watcher._thread))


class TestTuiCancelsOnCtrlCByte(unittest.TestCase):
    """The run loop must cancel when the byte watcher sees Ctrl-C."""

    def test_stdin_ctrl_c_cancels_the_run_and_reports_it(self):
        from tests.support.tui_test_utils import make_tui

        tui, buf = make_tui()
        cancel = mock.MagicMock()
        tui._controller.cancel = cancel
        reads = [b"\x03", b""]

        def fake_read(fd, size):
            return reads.pop(0) if reads else b""

        patch_flag = mock.patch("python_agent_harness.tui.core.needs_byte_watch", return_value=True)
        patch_read = mock.patch.object(stdin_watch.os, "read", side_effect=fake_read)
        with patch_flag, patch_read:
            watcher = tui._start_ctrl_c_watch()
            for _ in range(200):  # the reader runs in a thread
                if tui._stdin_cancel:
                    break
                time.sleep(0.01)
            self.assertTrue(tui._stdin_cancel, "0x03 must request a cancel")
            self.assertTrue(cancel.called, "the run must be cancelled")
            tui._stop_ctrl_c_watch(watcher)
        self.assertIn("execution cancelled", buf.getvalue())
        self.assertFalse(tui._stdin_cancel, "flag must reset after the run")

    def test_watch_is_skipped_off_the_pty_case(self):
        from tests.support.tui_test_utils import make_tui

        tui, _ = make_tui()
        with mock.patch("python_agent_harness.tui.core.needs_byte_watch", return_value=False):
            self.assertIsNone(tui._start_ctrl_c_watch())
        self.assertFalse(tui._stdin_cancel)

    def test_pause_and_resume_are_no_ops_without_a_watcher(self):
        """POSIX: no watcher exists; a mid-run question must not crash."""
        from tests.support.tui_test_utils import make_tui

        tui, _ = make_tui()
        tui._pause_ctrl_c_watch(None)
        tui._resume_ctrl_c_watch(None)


class TestNeedsByteWatch(unittest.TestCase):
    def test_posix_path_is_a_strict_no_op(self):
        """Legacy behaviour: no thread, no stdin read, no cancel reported."""
        from tests.support.tui_test_utils import make_tui

        tui, _ = make_tui()
        before = threading.active_count()
        with (
            mock.patch("python_agent_harness.tui.core.needs_byte_watch", return_value=False),
            mock.patch.object(
                stdin_watch.os,
                "read",
                side_effect=AssertionError("stdin must not be read on POSIX"),
            ),
        ):
            watcher = tui._start_ctrl_c_watch()
            self.assertIsNone(watcher)
            self.assertEqual(threading.active_count(), before, "no reader thread")
            self.assertFalse(tui._stdin_cancel)
            self.assertFalse(tui._stop_ctrl_c_watch(watcher))

    def test_posix_never_needs_it(self):
        """POSIX Ctrl-C is a signal, and the mouse reader owns stdin."""
        with mock.patch.object(sys, "platform", "linux"):
            self.assertFalse(stdin_watch.needs_byte_watch())

    def test_windows_without_a_console_needs_it(self):
        """A pty (Git Bash / mintty) has no console input mode to query."""
        fake = mock.MagicMock()
        fake.GetConsoleMode.return_value = 0  # no console
        with (
            mock.patch.object(sys, "platform", "win32"),
            mock.patch("ctypes.windll", create=True, new=mock.MagicMock(kernel32=fake)),
        ):
            self.assertTrue(stdin_watch.needs_byte_watch())

    def test_windows_console_does_not_need_it(self):
        """A real console raises KeyboardInterrupt, already handled."""
        fake = mock.MagicMock()
        fake.GetConsoleMode.return_value = 1  # success: a console exists
        with (
            mock.patch.object(sys, "platform", "win32"),
            mock.patch("ctypes.windll", create=True, new=mock.MagicMock(kernel32=fake)),
        ):
            self.assertFalse(stdin_watch.needs_byte_watch())


if __name__ == "__main__":
    unittest.main()
