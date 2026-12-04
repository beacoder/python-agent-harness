"""Windows process helpers shared by ``BashWin`` and the hook runner:
shell detection and quoting, process-tree kill, and output decoding.

Off Windows they degrade to no-ops / POSIX defaults, so the module
imports and is testable everywhere.
"""

from __future__ import annotations

import base64
import codecs
import contextlib
import os
import shutil
import signal
import subprocess
import sys
from pathlib import PureWindowsPath

_IS_WIN = sys.platform == "win32"

if sys.platform == "win32":  # pragma: no cover - Windows only
    import ctypes
    from ctypes import wintypes

    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _k32.CreateJobObjectW.argtypes = (wintypes.LPVOID, wintypes.LPCWSTR)
    _k32.CreateJobObjectW.restype = wintypes.HANDLE
    _k32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    _k32.OpenProcess.restype = wintypes.HANDLE
    _k32.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
    _k32.AssignProcessToJobObject.restype = wintypes.BOOL
    _k32.TerminateJobObject.argtypes = (wintypes.HANDLE, wintypes.UINT)
    _k32.TerminateJobObject.restype = wintypes.BOOL
    _k32.CloseHandle.argtypes = (wintypes.HANDLE,)
    _k32.CloseHandle.restype = wintypes.BOOL
    _k32.GetConsoleOutputCP.restype = wintypes.UINT
    _k32.GetOEMCP.restype = wintypes.UINT

    _PROCESS_TERMINATE = 0x0001
    _PROCESS_SET_QUOTA = 0x0100


# ---------------------------------------------------------------------------
# shell detection
# ---------------------------------------------------------------------------
def _is_wsl_launcher(path: str) -> bool:
    """True for the WSL ``bash.exe`` (System32 / WindowsApps).

    It runs the command in a Linux VM: different paths, no scrubbed env,
    and out of reach of the Windows tree kill.
    """
    norm = path.replace("/", "\\").lower()
    system_root = (os.environ.get("SYSTEMROOT") or r"C:\Windows").replace("/", "\\").lower()
    return norm.startswith(system_root.rstrip("\\") + "\\") or "\\windowsapps\\" in norm


def _git_bash() -> str | None:
    """Git for Windows' ``bin\\bash.exe``, or None.

    The installer's default PATH entry is ``<Git>\\cmd`` (git.exe only),
    so bash is located relative to git.exe, then in the standard install
    roots.
    """
    on_path = shutil.which("bash")
    if on_path and not _is_wsl_launcher(on_path):
        return on_path
    roots: list[PureWindowsPath] = []
    git = shutil.which("git")
    if git:
        # <Git>\cmd\git.exe, <Git>\bin\git.exe, <Git>\mingw64\bin\git.exe
        roots += list(PureWindowsPath(git).parents)[1:3]
    for env in ("ProgramFiles", "ProgramW6432", "ProgramFiles(x86)"):
        if base := os.environ.get(env):
            roots.append(PureWindowsPath(base) / "Git")
    if local := os.environ.get("LOCALAPPDATA"):
        roots.append(PureWindowsPath(local) / "Programs" / "Git")
    for root in roots:
        candidate = str(root / "bin" / "bash.exe")
        if os.path.isfile(candidate):
            return candidate
    return None


def find_shell() -> tuple[str, list[str]]:
    """(label, argv prefix): Git Bash > pwsh > powershell > cmd.exe."""
    bash = _git_bash() if _IS_WIN else shutil.which("bash")
    if bash:
        return "git bash", [bash, "-c"]
    pwsh = shutil.which("pwsh") or shutil.which("powershell")
    if pwsh:
        return "PowerShell", [pwsh, "-NoProfile", "-NonInteractive", "-EncodedCommand"]
    if _IS_WIN:
        return "cmd.exe", [os.environ.get("COMSPEC") or "cmd.exe", "/d", "/s", "/c"]
    return "sh", ["/bin/sh", "-c"]


def shell_args(shell: tuple[str, list[str]], command: str) -> str | list[str]:
    """Popen ``args`` running COMMAND in SHELL.

    cmd.exe ignores C-runtime quoting: with ``/s /c "<cmd>"`` it strips
    exactly the outer quotes, so the command goes in as a raw string
    (Popen passes strings to CreateProcess unchanged).  PowerShell gets
    base64 UTF-16LE, which needs no quoting at all.
    """
    label, prefix = shell
    if label == "cmd.exe":
        return subprocess.list2cmdline(prefix) + f' "{command}"'
    if label == "PowerShell":
        return [*prefix, base64.b64encode(command.encode("utf-16-le")).decode("ascii")]
    return [*prefix, command]


# ---------------------------------------------------------------------------
# process tree control
# ---------------------------------------------------------------------------
def _taskkill(pid: int, force: bool) -> None:
    """``taskkill /T`` PID's tree.  Best effort, never raises."""
    args = ["taskkill"]
    if force:
        args.append("/F")
    args += ["/T", "/PID", str(pid)]
    with contextlib.suppress(OSError, subprocess.SubprocessError):
        subprocess.run(
            args,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )


def _ctrl_break(pid: int) -> None:
    """CTRL_BREAK to PID's process group; fails silently without a
    shared console (the forced kill that follows still runs)."""
    sig = getattr(signal, "CTRL_BREAK_EVENT", None)
    if sig is None:
        return
    with contextlib.suppress(OSError):
        os.kill(pid, sig)


def _create_job(pid: int) -> int | None:
    """A new Job Object holding PID, or None (non-Windows / any failure).

    Unlike ``taskkill /T``, a job also reaches children whose parent has
    exited.  No KILL_ON_JOB_CLOSE: like the POSIX tool, a command that
    completed normally may leave intended background processes running.
    Children spawned before the assignment (a few ms) escape the job.
    """
    if sys.platform == "win32":  # pragma: no cover - Windows only
        job = _k32.CreateJobObjectW(None, None)
        if not job:
            return None
        handle = _k32.OpenProcess(_PROCESS_SET_QUOTA | _PROCESS_TERMINATE, False, pid)
        if not handle:
            _k32.CloseHandle(job)
            return None
        try:
            ok = _k32.AssignProcessToJobObject(job, handle)
        finally:
            _k32.CloseHandle(handle)
        if not ok:
            _k32.CloseHandle(job)
            return None
        return int(job)
    return None


def _terminate_job(job: int) -> None:
    if sys.platform == "win32":  # pragma: no cover - Windows only
        _k32.TerminateJobObject(job, 1)


def _close_job(job: int) -> None:
    if sys.platform == "win32":  # pragma: no cover - Windows only
        _k32.CloseHandle(job)


class ProcessTree:
    """Kill handle for a spawned shell and all of its descendants."""

    def __init__(self, proc: subprocess.Popen) -> None:
        self.pid = proc.pid
        self._proc = proc
        self._job = _create_job(proc.pid)

    def interrupt(self) -> None:
        """Graceful stop request (CTRL_BREAK to the process group)."""
        _ctrl_break(self.pid)

    def kill(self) -> None:
        """Immediate kill of the whole tree, detached children included."""
        if self._job is not None:
            with contextlib.suppress(OSError):
                _terminate_job(self._job)
        _taskkill(self.pid, force=True)
        with contextlib.suppress(Exception):
            self._proc.kill()

    def close(self) -> None:
        """Release the job handle (does not kill anything)."""
        if self._job is not None:
            with contextlib.suppress(OSError):
                _close_job(self._job)
            self._job = None


# ---------------------------------------------------------------------------
# output decoding
# ---------------------------------------------------------------------------
def console_codec() -> str | None:
    """Codec of the console output code page; None if UTF-8 or unknown.

    cmd.exe and most native tools write this code page, not UTF-8.
    """
    if sys.platform == "win32":  # pragma: no cover - Windows only
        cp = _k32.GetConsoleOutputCP() or _k32.GetOEMCP()
        if not cp or cp == 65001:
            return None
        name = f"cp{cp}"
        try:
            codecs.lookup(name)
        except LookupError:
            return None
        return name
    return None


class OutputDecoder:
    """Incremental decoder: strict UTF-8 until the first invalid byte,
    then FALLBACK (default: the console code page) for the rest of the
    stream; without a fallback, UTF-8 with replacement."""

    def __init__(self, fallback: str | None = None, *, use_console: bool = True) -> None:
        self._utf8 = codecs.getincrementaldecoder("utf-8")("strict")
        self._fallback = fallback if fallback or not use_console else console_codec()
        self._alt: codecs.IncrementalDecoder | None = None

    def decode(self, data: bytes, final: bool = False) -> str:
        if self._alt is not None:
            return self._alt.decode(data, final)
        pending, _ = self._utf8.getstate()
        try:
            return self._utf8.decode(data, final)
        except UnicodeDecodeError:
            if self._fallback:
                self._alt = codecs.getincrementaldecoder(self._fallback)("replace")
            else:
                self._alt = codecs.getincrementaldecoder("utf-8")("replace")
            return self._alt.decode(pending + data, final)


def decode_output(data: bytes, fallback: str | None = None) -> str:
    """One-shot form of ``OutputDecoder``."""
    return OutputDecoder(fallback).decode(data, final=True)
