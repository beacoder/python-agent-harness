"""Windows Bash tool: Git Bash first, then PowerShell, then cmd.exe.

Same name, parameters, async contract and head+tail output bound as the
POSIX ``Bash``, which needs ``select`` on pipes, process groups and
``/bin/sh``.  Here a reader thread blocks on the pipe while the
deliverer polls cancel/timeouts, and the process tree is killed via
``winproc.ProcessTree``.
"""

from __future__ import annotations

import contextlib
import subprocess
import threading
import time
from collections import deque

from .base import PendingToolResult, ToolContext
from .bash import (
    _DRAIN_GRACE,
    _MAX_OUTPUT,
    _READ_CHUNK,
    _TAIL_LINES,
    BASH_TIMEOUT_MAX,
    BASH_TIMEOUT_SILENCE,
    _append_exit_code,
    _assemble_truncated,
    _env_passthrough,
    _timeout_message,
    scrubbed_env,
)
from .bash import Bash as _BashPosix
from .winproc import OutputDecoder, ProcessTree, find_shell, shell_args

_POLL_INTERVAL = 0.02  # seconds between cancel/exit checks
_KILL_GRACE = 2.0  # seconds between CTRL_BREAK and the forced tree kill

# Dialect notes appended to the instructions when Git Bash is unavailable:
# the model defaults to bash, so it must be told what it actually has.
_SHELL_NOTES = {
    "PowerShell": (
        "\n**Shell note:** Commands run in PowerShell, not bash. Unix "
        "utilities (`grep`, `find`, `sed`, `awk`, `cat`) are NOT available — "
        "use `Select-String`, `Get-ChildItem -Recurse`, `Get-Content` etc. "
        "Chain with `;` (use `&&` only on PowerShell 7). Environment "
        "variables are `$env:NAME`.\n"
    ),
    "cmd.exe": (
        "\n**Shell note:** Commands run in cmd.exe, not bash. Unix "
        "utilities (`grep`, `find`, `sed`, `awk`, `cat`) are NOT available — "
        "use `findstr`, `dir /s /b`, `type` etc. Chain with `&&` or `&`. "
        "Environment variables are `%NAME%`.\n"
    ),
}


def _kill_tree_graceful(tree: ProcessTree, proc: subprocess.Popen) -> None:
    """CTRL_BREAK, then kill the whole tree once the shell exits or the
    grace period ends (a timed-out command leaves nothing behind)."""
    tree.interrupt()
    with contextlib.suppress(subprocess.TimeoutExpired):
        proc.wait(timeout=_KILL_GRACE)
    tree.kill()


class _OutputCollector:
    """Head+tail bounded output, fed by a reader thread (same invariants
    as the POSIX ``_collect_output``)."""

    def __init__(self, stream) -> None:
        self._stream = stream
        self._decoder = OutputDecoder()
        self._head: list[str] = []
        self._head_len = 0
        self._tail: deque[str] = deque(maxlen=_TAIL_LINES)
        self._pending_line = ""
        self._total = 0
        self._lock = threading.Lock()
        self._eof = threading.Event()
        self.last_output = time.monotonic()
        self._thread = threading.Thread(target=self._read, daemon=True)

    def start(self) -> None:
        self._thread.start()

    @property
    def eof(self) -> bool:
        return self._eof.is_set()

    def wait(self, timeout: float) -> bool:
        """Block up to TIMEOUT seconds for EOF; True if it arrived."""
        return self._eof.wait(timeout)

    def _read(self) -> None:
        # raw: BufferedReader.read(n) waits for n bytes, stalling on a trickle
        try:
            while True:
                raw = self._stream.raw.read(_READ_CHUNK)
                if not raw:
                    self._ingest(self._decoder.decode(b"", final=True))
                    break
                self._ingest(self._decoder.decode(raw))
        except OSError:
            pass  # pipe closed under us (e.g. after a kill)
        finally:
            self._eof.set()

    def _ingest(self, chunk: str) -> None:
        with self._lock:
            self.last_output = time.monotonic()
            self._total += len(chunk)
            if self._head_len < _MAX_OUTPUT:
                take = chunk[: _MAX_OUTPUT - self._head_len]
                self._head.append(take)
                self._head_len += len(take)
            parts = chunk.split("\n")
            parts[0] = self._pending_line + parts[0]
            self._pending_line = parts.pop()
            for line in parts:
                if len(line) > _MAX_OUTPUT:
                    line = line[:_MAX_OUTPUT]
                self._tail.append(line)

    def snapshot(self) -> str:
        """The collected text, truncated to the cap if it overflowed."""
        with self._lock:
            tail = deque(self._tail)
            pending = self._pending_line
            if pending:
                if len(pending) > _MAX_OUTPUT:
                    pending = pending[:_MAX_OUTPUT]
                tail.append(pending)
            head_text = "".join(self._head)
            if self._total > _MAX_OUTPUT:
                return _assemble_truncated(head_text, tail)
            return head_text


def _collect(proc: subprocess.Popen, cancel: threading.Event | None) -> tuple[str, str]:
    """(text, status), same contract as the POSIX collector.

    After the shell exits the pipe is drained for ``_DRAIN_GRACE`` only:
    a detached child holding it open leaves just the daemon reader behind.
    """
    stdout = proc.stdout
    if stdout is None:  # unreachable (stdout=PIPE), kept for the type checker
        return "", "ok"
    collector = _OutputCollector(stdout)
    collector.start()
    start = time.monotonic()
    drain_until: float | None = None
    while True:
        if cancel is not None and cancel.is_set():
            return collector.snapshot(), "cancelled"
        now = time.monotonic()
        if not collector.eof:
            if (
                BASH_TIMEOUT_SILENCE is not None
                and now - collector.last_output >= BASH_TIMEOUT_SILENCE
            ):
                return collector.snapshot(), "timeout_silence"
            if BASH_TIMEOUT_MAX is not None and now - start >= BASH_TIMEOUT_MAX:
                return collector.snapshot(), "timeout_max"
            if proc.poll() is not None:
                if drain_until is None:
                    drain_until = now + _DRAIN_GRACE
                elif now >= drain_until:
                    break  # pipe held open by a detached child; deliver what we have
        else:
            break
        collector.wait(_POLL_INTERVAL)
    return collector.snapshot(), "ok"


class BashWin(_BashPosix):
    """Bash tool for Windows: Git Bash > PowerShell > cmd.exe."""

    def __init__(self) -> None:
        self._shell = find_shell()
        self._apply_shell_note()

    def _apply_shell_note(self) -> None:
        """(Re)build description/instructions for the current shell."""
        label = self._shell[0]
        self.description = (
            f"Execute a shell command in {label}. Returns stdout followed by "
            "'Exit code: N' (N is the command's exit status). "
            + self._timeout_note
            + "A session cancel (Ctrl-C) kills the command and its child "
            "processes. "
            "Secret-looking environment variables (API keys, tokens, passwords) "
            "are removed from the command's environment."
        )
        self.instructions = _BashPosix.instructions
        if label in _SHELL_NOTES:
            self.instructions += _SHELL_NOTES[label]

    def _execute(self, command: str, ctx: ToolContext) -> str | PendingToolResult:
        cancel = ctx.cancel_event
        if cancel is not None and cancel.is_set():
            return "Error: Bash command cancelled."
        env = scrubbed_env(passthrough=_env_passthrough(ctx))
        # own process group: a console Ctrl-C must not reach the child;
        # getattr because the flag is Windows-only
        creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        try:
            proc = subprocess.Popen(
                shell_args(self._shell, command),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                cwd=ctx.cwd,
                env=env,
                creationflags=creationflags,
            )
        except OSError as e:
            return f"Error: {e}"

        tree = ProcessTree(proc)
        pending = PendingToolResult()

        def deliverer() -> None:
            """Collect, kill if needed, deliver.  The kill happens in the
            thread that saw the condition, so no watcher race can leave
            the tree alive (see the POSIX tool)."""
            try:
                out, status = _collect(proc, cancel)
            except Exception as e:  # noqa: BLE001 - delivered as an error string
                # no reader left to see cancel/timeouts: nothing may outlive it
                with contextlib.suppress(Exception):
                    tree.kill()
                out = f"Error: Bash failed — {e}"
            else:
                if status == "cancelled":
                    tree.kill()
                    out = "Error: Bash command cancelled."
                elif status == "timeout_silence":
                    _kill_tree_graceful(tree, proc)
                    out = _timeout_message(out, silence=True)
                elif status == "timeout_max":
                    _kill_tree_graceful(tree, proc)
                    out = _timeout_message(out, silence=False)
                elif status == "ok":
                    out = _append_exit_code(out, proc)
            pending.deliver(out)
            with contextlib.suppress(Exception):
                if proc.stdout is not None:
                    proc.stdout.close()
            with contextlib.suppress(Exception):
                proc.wait(timeout=2)  # reap (bounded; never wedges)
            tree.close()

        threading.Thread(target=deliverer, daemon=True).start()
        return pending
