"""Path normalization shared by the tools and @file attachments."""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path, PureWindowsPath

_IS_WIN = sys.platform == "win32"


def is_windows() -> bool:
    """Whether Windows path rules apply (call-time, so patchable in tests)."""
    return _IS_WIN


_MSYS_DRIVE_RE = re.compile(r"^/([A-Za-z])(?=/|$)")


def msys_to_native(path: str) -> str:
    """``/c/Users/x`` -> ``C:/Users/x`` on Windows; unchanged elsewhere."""
    if not _IS_WIN:
        return path
    m = _MSYS_DRIVE_RE.match(path)
    if not m:
        return path
    # "C:" alone is drive-relative; the root needs the slash.
    return f"{m.group(1).upper()}:{path[m.end() :] or '/'}"


# JSON already interpreted single-backslash escapes ("\t"->TAB, etc.).
# In a *path* those control chars are never intended; map them back.
# Only path-valued args are repaired -- file content may have real tabs.
_CTRL_TO_ESCAPE = {
    "\b": "b",
    "\t": "t",
    "\n": "n",
    "\f": "f",
    "\r": "r",
}


def repair_path_escapes(path: str) -> str:
    """Restore control chars in a path back to their backslash escapes.

    ``"C:\\temp"`` (one backslash) parses to ``C:<TAB>emp``; this restores
    ``C:\\temp``.  Windows only: POSIX filenames may legally contain tabs.
    """
    if not _IS_WIN:
        return path
    if not any(c in path for c in _CTRL_TO_ESCAPE):
        return path
    return "".join("\\" + _CTRL_TO_ESCAPE[c] if c in _CTRL_TO_ESCAPE else c for c in path)


def _package_family_name() -> str | None:  # pragma: no cover - Windows only
    """The MSIX package family of this process (Microsoft Store Python),
    or None for a regular install."""
    if sys.platform != "win32":
        return None
    import ctypes
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32")
    get_name = getattr(k32, "GetCurrentPackageFamilyName", None)  # Windows 8+
    if get_name is None:
        return None
    get_name.argtypes = (ctypes.POINTER(wintypes.UINT), wintypes.LPWSTR)
    get_name.restype = wintypes.LONG
    length = wintypes.UINT(0)
    # ERROR_INSUFFICIENT_BUFFER (122) means packaged; an unpackaged
    # process gets APPMODEL_ERROR_NO_PACKAGE (15700)
    if get_name(ctypes.byref(length), None) != 122:
        return None
    buf = ctypes.create_unicode_buffer(length.value)
    if get_name(ctypes.byref(length), buf) != 0:
        return None
    return buf.value or None


def store_redirected_path(path: str | os.PathLike[str]) -> Path | None:
    """Where Windows really keeps *path* for a Microsoft Store Python, or None.

    Store Python runs as a packaged app: files it creates under
    ``%USERPROFILE%\\AppData`` are redirected to
    ``%LOCALAPPDATA%\\Packages\\<family>\\LocalCache\\...``.  The app itself
    still sees them at the original path, but Explorer and other programs
    do not.  Only an existing redirected copy is reported, so a regular
    install, or a Store build that does not redirect, gets None.
    """
    family = _package_family_name()
    local = os.environ.get("LOCALAPPDATA")
    if not family or not local:
        return None
    # PureWindowsPath: case-insensitive, and testable off Windows
    appdata = PureWindowsPath(local).parent
    try:
        rel = PureWindowsPath(os.path.abspath(path)).relative_to(appdata)
    except ValueError:
        return None  # outside AppData: not redirected
    real = Path(local, "Packages", family, "LocalCache", *rel.parts)
    return real if real.exists() else None
