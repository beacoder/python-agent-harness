"""Path normalization shared by the tools and @file attachments."""

from __future__ import annotations

import re
import sys

_IS_WIN = sys.platform == "win32"

_MSYS_DRIVE_RE = re.compile(r"^/([A-Za-z])(?=/|$)")


def msys_to_native(path: str) -> str:
    """``/c/Users/x`` -> ``C:/Users/x`` on Windows; unchanged elsewhere.

    Git Bash prints MSYS paths, which the model feeds back to the file
    tools.  A real single-letter top-level directory is rare enough that
    the drive reading wins.
    """
    if not _IS_WIN:
        return path
    m = _MSYS_DRIVE_RE.match(path)
    if not m:
        return path
    # "C:" alone is drive-RELATIVE on Windows; the root needs the slash
    return f"{m.group(1).upper()}:{path[m.end() :] or '/'}"
