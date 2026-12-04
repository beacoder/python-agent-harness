"""Windows Grep tool: ``git grep -P``, then rg/grep, then pure Python.

Git for Windows has PCRE2, so the base ``-P`` git path works.  The macOS
ERE translation must not be used: its ``\\b`` -> ``[[:<:]]`` is BSD-only
and Git for Windows' GNU regex rejects it.  Stock Windows has neither
``rg`` nor ``grep`` on PATH, hence the pure-Python last resort.
"""

from __future__ import annotations

import fnmatch
import os
import re
import shutil
import time

from .filesystem import _spool
from .grep import Grep

_MAX_COUNT = 1000  # matches per file, as --max-count=1000 in the CLI backends
_TIME_LIMIT = 60.0  # seconds, as the CLI backends' subprocess timeout
_BINARY_PROBE = 8192  # bytes checked for NUL to skip binary files


def _expand_braces(pattern: str) -> list[str]:
    """``*.{ts,tsx}`` -> ``["*.ts", "*.tsx"]`` (rg/git glob syntax)."""
    m = re.search(r"\{([^{}]*)\}", pattern)
    if not m:
        return [pattern]
    head, tail = pattern[: m.start()], pattern[m.end() :]
    out: list[str] = []
    for alt in m.group(1).split(","):
        out += _expand_braces(head + alt + tail)
    return out


def _iter_files(path: str, deadline: float):
    """Files under PATH (or PATH itself), hidden entries and symlink
    loops skipped.  Stops yielding at DEADLINE."""
    if os.path.isfile(path):
        yield path
        return
    seen: set[str] = set()
    for dirpath, dirnames, filenames in os.walk(path, followlinks=True):
        if time.monotonic() >= deadline:
            return
        real = os.path.realpath(dirpath)
        if real in seen:
            dirnames.clear()
            continue
        seen.add(real)
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        for name in sorted(filenames):
            if not name.startswith("."):
                yield os.path.join(dirpath, name)


def _search_file(path: str, rx: re.Pattern[str], context: int, shown: str) -> list[str]:
    """grep-style lines for one file (``:`` matches, ``-`` context,
    ``--`` between non-adjacent groups); empty for binary/unreadable."""
    try:
        with open(path, "rb") as f:
            if b"\0" in f.read(_BINARY_PROBE):
                return []
        with open(path, encoding="utf-8", errors="replace") as f:
            lines = f.read().splitlines()
    except OSError:
        return []
    hits = []
    for i, line in enumerate(lines):
        if rx.search(line):
            hits.append(i)
            if len(hits) >= _MAX_COUNT:
                break
    if not hits:
        return []
    hit_set = set(hits)
    out: list[str] = []
    last = -2
    for i in hits:
        lo, hi = max(0, i - context), min(len(lines) - 1, i + context)
        if out and lo > last + 1:
            out.append("--")
        for j in range(max(lo, last + 1), hi + 1):
            sep = ":" if j in hit_set else "-"
            out.append(f"{shown}{sep}{j + 1}{sep}{lines[j]}")
        last = max(last, hi)
    return out


def python_grep(regex: str, path: str, glob: str | None, context: int | None) -> str:
    """Pure-Python grep over PATH; same output contract as the CLI backends."""
    try:
        rx = re.compile(regex)
    except re.error as e:
        return f"Error: invalid regex {regex!r}: {e}"
    globs = [g.lower() for g in _expand_braces(glob)] if glob else None
    deadline = time.monotonic() + _TIME_LIMIT
    out: list[str] = []
    timed_out = False
    for file in _iter_files(path, deadline):
        if time.monotonic() >= deadline:
            timed_out = True
            break
        if globs and not any(fnmatch.fnmatchcase(os.path.basename(file).lower(), g) for g in globs):
            continue
        shown = file.replace(os.sep, "/")
        out += _search_file(file, rx, context or 0, shown)
    text = "\n".join(out) + ("\n" if out else "")
    if timed_out or time.monotonic() >= deadline:
        text += f"\n[search stopped after {_TIME_LIMIT:.0f}s; results are incomplete]\n"
    return _spool(text, "grep")


class GrepWin(Grep):
    def _fallback_rg_grep(
        self, regex: str, path: str, glob: str | None, context: int | None
    ) -> str:
        if shutil.which("rg") or shutil.which("grep"):
            return super()._fallback_rg_grep(regex, path, glob, context)
        return python_grep(regex, path, glob, context)
