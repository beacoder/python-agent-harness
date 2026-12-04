"""Ctrl-C for terminals that deliver it as a byte instead of an event.

A Windows console turns Ctrl-C into a control event, which CPython raises
as ``KeyboardInterrupt``.  A pty (mintty / Git Bash, where the user runs
the TUI) instead writes ``0x03`` to stdin.  While a run is in flight
nothing reads stdin -- the mouse reader is POSIX-only -- so that byte
would sit unread and the run could not be cancelled.
"""

from __future__ import annotations

import os
import sys
import threading
from collections.abc import Callable

from .mouse import split as _split_input

CTRL_C = 0x03
_READ_SIZE = 64
_POLL_INTERVAL = 0.05
_JOIN_TIMEOUT = 1.0


def _pending_bytes(fd: int) -> int:
    """Bytes waiting on a pipe: 0 none, >0 count, -1 cannot ask.

    Polling instead of blocking lets ``stop()`` end the reader promptly;
    a reader still blocked in ``os.read`` would linger and swallow the
    first keystroke of the next prompt.
    """
    try:
        import ctypes
        import msvcrt
        from ctypes import wintypes

        available = wintypes.DWORD()
        handle = msvcrt.get_osfhandle(fd)  # pyright: ignore[reportAttributeAccessIssue]
        ok = ctypes.windll.kernel32.PeekNamedPipe(  # pyright: ignore[reportAttributeAccessIssue]
            handle, None, 0, None, ctypes.byref(available), None
        )
        return available.value if ok else -1
    except Exception:  # noqa: BLE001 - a probe must never break the TUI
        return -1


def needs_byte_watch() -> bool:
    """True when Ctrl-C can only arrive as a byte on stdin.

    Only Windows needs this: POSIX Ctrl-C is a signal, and the POSIX mouse
    reader already consumes stdin during a run.  Opening a console input
    buffer in cooked mode would block until Enter, so a console keeps
    using the ``KeyboardInterrupt`` path.
    """
    if sys.platform != "win32":
        return False
    try:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.windll.kernel32
        kernel32.GetStdHandle.restype = wintypes.HANDLE
        mode = wintypes.DWORD()
        handle = kernel32.GetStdHandle(-10)  # STD_INPUT_HANDLE
        return not kernel32.GetConsoleMode(handle, ctypes.byref(mode))
    except Exception:  # noqa: BLE001 - a probe must never break the TUI
        return False


class CtrlCWatcher:
    """Read stdin in a daemon thread: ``0x03`` cancels, other bytes are kept.

    Bytes that are not Ctrl-C are handed to ``on_text`` so typing during a
    run is not lost -- the same contract the mouse reader gives on POSIX,
    where the text becomes the next prompt's default.  Chunks are decoded
    through ``mouse.split`` so complete escape sequences (arrow keys, other
    CSI/SS3) are stripped rather than replayed as literal ``[A`` text, and
    a multi-byte UTF-8 character cut by a read boundary is carried to the
    next chunk instead of being decoded as mojibake.

    ``pause()``/``resume()`` fence the reader around an in-run question:
    the question prompt owns stdin, and a Ctrl-C typed *to the prompt*
    must cancel the input, not the run.
    """

    def __init__(
        self,
        on_cancel: Callable[[], None],
        on_text: Callable[[str], None] | None = None,
    ) -> None:
        self._on_cancel = on_cancel
        self._on_text = on_text
        self._stop = threading.Event()
        self._paused = threading.Event()
        self._thread: threading.Thread | None = None
        self._carry = b""

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self, join: bool = True) -> None:
        """Signal the reader to exit; by default wait for it to finish.

        Joining guarantees the reader cannot outlive the run and steal a
        keystroke from the input prompt that starts right after (the same
        guarantee ``MouseSession.disable`` gives its reader).  It also
        means every byte read before ``stop()`` has been fed, so a Ctrl-C
        that raced the shutdown is recorded, not lost.
        """
        self._stop.set()
        thread = self._thread
        self._thread = None
        if join and thread is not None and thread.is_alive():
            thread.join(timeout=_JOIN_TIMEOUT)

    def pause(self) -> None:
        """Suspend reading until ``resume()``; buffered bytes wait.

        ``_loop`` drains a final read before parking on the event, so
        nothing typed just before a question is lost.
        """
        self._paused.set()

    def resume(self) -> None:
        self._paused.clear()

    def feed(self, data: bytes) -> bool:
        """Handle one chunk; True when it asked for a cancel."""
        # Ctrl-C is meaningful even inside an incomplete sequence/carry:
        # feeding 0x03 straight through keeps the cancel immediate.
        cancelled = CTRL_C in data
        events, carry, text = _split_input(self._carry + data)
        self._carry = carry
        if text and self._on_text is not None:
            self._on_text(text)
        if cancelled:
            self._on_cancel()
        return cancelled

    def _loop(self) -> None:
        fd = 0
        while not self._stop.is_set():
            if self._paused.is_set():
                self._paused.wait(_POLL_INTERVAL)  # interruptible: resume() returns fast
                continue
            pending = _pending_bytes(fd)
            if pending == 0:
                self._stop.wait(_POLL_INTERVAL)  # interruptible: stop() returns fast
                continue
            if self._paused.is_set():
                # pause() landed between the probes: do not start a read
                # the question prompt is about to own
                continue
            size = _READ_SIZE if pending < 0 else min(pending, _READ_SIZE)
            try:
                data = os.read(fd, size)
            except (OSError, ValueError):
                return
            if not data:
                return  # EOF
            self.feed(data)
