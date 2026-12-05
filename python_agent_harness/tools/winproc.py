"""Windows helpers: Git Bash detection, process-tree kill, output
decoding.  Degrade to no-ops off Windows.

Git Bash is the only shell used on Windows; PowerShell and cmd.exe are
not supported.  ``find_bash`` returns None when Git for Windows is
missing, and callers report ``GIT_BASH_REQUIRED``.
"""

from __future__ import annotations

import codecs
import contextlib
import os
import shutil
import signal
import subprocess
import sys
from pathlib import PureWindowsPath

_IS_WIN = sys.platform == "win32"

# Message when no Git Bash is available where one is required.
GIT_BASH_REQUIRED = (
    "Git Bash not found. On Windows commands run in Git Bash only "
    "(PowerShell and cmd.exe are not supported). Install Git for Windows "
    "(https://git-scm.com/download/win) and make sure bash.exe is reachable "
    "(next to git.exe on PATH, or in the standard install location)."
)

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
    """True for the WSL bash.exe stub (System32 / WindowsApps), which runs
    commands in a Linux VM, out of reach of the tree kill."""
    norm = path.replace("/", "\\").lower()
    system_root = (os.environ.get("SYSTEMROOT") or r"C:\Windows").replace("/", "\\").lower()
    return norm.startswith(system_root.rstrip("\\") + "\\") or "\\windowsapps\\" in norm


def _git_bash() -> str | None:
    """Git for Windows' bash.exe, or None: found next to git.exe (PATH only
    carries <Git>/cmd) and then in the standard install roots."""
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


def find_bash() -> str | None:
    """bash.exe to run commands with, or None.

    Windows: Git Bash only.  POSIX: ``bash``, else ``sh``."""
    bash = _git_bash() if _IS_WIN else shutil.which("bash") or shutil.which("sh")
    return bash or None


def shell_argv(command: str) -> list[str] | None:
    """Popen argv running COMMAND in bash, or None if bash is missing."""
    bash = find_bash()
    return None if bash is None else [bash, "-c", command]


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
    """A Job Object holding PID, or None.  Reaches children whose parent
    already exited; no KILL_ON_JOB_CLOSE, so intended background
    processes survive a normal exit."""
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
    """Codec of the console output code page; None if UTF-8 or unknown."""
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
