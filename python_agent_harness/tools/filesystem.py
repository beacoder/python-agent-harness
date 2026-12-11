"""Filesystem tool helpers and compatibility re-exports.

This module hosts the SHARED helper machinery for the filesystem
tools — atomic file replacement (``atomic_write_text``), spooling
oversized tool results to temp files (`gptel-agent--truncate-buffer`
parity), git-root detection, and the ``natnump`` predicate — and
re-exports the tool classes that live in per-tool modules (`read.py`,
`glob.py`, `grep.py`, `edit.py`, `write.py`),
so existing imports such as ``from .tools.filesystem import Read``
keep working.

The helpers must stay defined HERE (not in a separate ``_common``
module): tests monkey-patch ``filesystem._spool_dir`` and read
``filesystem.MAX_OUTPUT`` / ``SPOOL_LINES`` / ``READ_SIZE_LIMIT`` off
this module's namespace, and the helper functions resolve them through
their defining module's globals.

NOTE: these filesystem tools are intentionally SYNCHRONOUS.  Only Bash
and Agent are `:async t` in gptel-agent; sync tools run one at a time in
the model-emitted order.  Do NOT be tempted to port every tool to async
for parallelism: tools can depend on one another's side effects within a
single round (e.g. Write then Read/Edit the same path, or Edit then
Grep the just-changed file).  Running them concurrently would introduce
read-after-write races and non-deterministic results.  Keep filesystem
tools synchronous so ordering — and therefore correctness — is preserved.

Oversized Glob/Grep results are spilled to a temp file (mirroring
`gptel-agent--truncate-buffer` in gptel-agent-tools.el): the tool
result then carries a short preview plus the temp-file path, so the
full output remains readable via the Read tool.
"""

from __future__ import annotations

import atexit
import contextlib
import os
import shutil  # noqa: F401  (mock target for tests)
import stat
import subprocess  # noqa: F401  (mock target for tests)
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import TypeGuard

from ..session.config import MAX_OUTPUT_CHARS as MAX_OUTPUT

SPOOL_LINES = 50  # preview lines kept when results are spilled
READ_SIZE_LIMIT = 400 * 1024  # whole-file reads above this are refused
# (mirrors gptel-agent-read-file-size-threshold)

# Prefix every spool file carries, so a later run can recognise files a
# previous, uncleanly-exited run left behind.
SPOOL_PREFIX = "python-agent-harness-"

# A spool file is read within the run that created it, so one older than this
# cannot belong to a live session.
SPOOL_MAX_AGE_S = 24 * 60 * 60

_spooled_files: list[str] = []  # temp files created by _spool, cleaned
# up by cleanup_spooled_files on session close
_spooled_files_lock = threading.Lock()  # guards _spooled_files across
# parallel readonly tool threads (Glob/Grep/Read can _spool concurrently)


def _truncate(text: str, label: str = "output") -> str:
    """In-memory truncation fallback (used when spooling to disk fails)."""
    if len(text) > MAX_OUTPUT:
        return text[:MAX_OUTPUT] + f"\n... [truncated {label}]"
    return text


def _spool_dir() -> str:
    """Reliable temp dir for spilled results (first candidate set, else /tmp)."""
    for d in (
        os.environ.get("TMPDIR"),
        os.environ.get("TMP"),
        os.environ.get("TEMP"),
        tempfile.gettempdir(),
    ):
        if d:
            return os.path.abspath(d)
    return "/tmp"


def _line_count(text: str) -> int:
    """Line count matching the Read tool (universal newlines: \\n, \\r, \\r\\n)."""
    n = text.count("\n")
    if "\r" in text:  # rare; skips two extra full scans in the common case
        n += text.count("\r") - text.count("\r\n")
    if text and not text.endswith(("\n", "\r")):
        n += 1
    return n


def _preview_lines(text: str, max_lines: int) -> tuple[int, str]:
    """Line count and first *max_lines* lines, scanning only a bounded head.

    The preview is capped at MAX_OUTPUT so one huge line cannot defeat the
    spool.
    """
    head = text[: 2 * MAX_OUTPUT]
    lines = head.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    if lines[-1] == "":
        lines.pop()
    # Head ended before line max_lines+1: the last kept line may be cut off.
    cut = len(head) < len(text) and len(lines) <= max_lines
    preview = "\n".join(lines[:max_lines])
    if cut or len(preview) > MAX_OUTPUT:
        preview = preview[:MAX_OUTPUT] + "\n... [preview truncated]"
    return _line_count(text), preview


def _spool(text: str, label: str) -> str:
    """Spill oversized tool output to a temp file; return a preview.

    Mirrors `gptel-agent--truncate-buffer': when TEXT exceeds
    MAX_OUTPUT chars the full content is written to a temp file and the
    returned string becomes a header (size + path), the first
    SPOOL_LINES lines, and a footer telling the agent to Read the file.
    Falls back to in-memory truncation if the temp file cannot be
    written."""
    if len(text) <= MAX_OUTPUT:
        return text
    stamp = time.strftime("%Y%m%d-%H%M%S")
    try:
        fd, temp_file = tempfile.mkstemp(
            prefix=f"{SPOOL_PREFIX}{label}-{stamp}-",
            suffix=".txt",
            dir=_spool_dir(),
        )
    except OSError:
        return _truncate(text, label)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
    except BaseException:
        # The file exists on disk but was never tracked (tracking happens
        # after a successful write), so cleanup_spooled_files could never
        # remove it.  Unlink before propagating to the in-memory fallback:
        # a failed spool must not leave an orphan in TMPDIR — worst case a
        # large, secret-bearing partial write surviving the session.
        with contextlib.suppress(OSError):
            os.unlink(temp_file)
        if isinstance(sys.exc_info()[1], OSError):
            # ordinary write failure (ENOSPC, quota, ...): fall back to
            # in-memory truncation as before
            return _truncate(text, label)
        raise
    with _spooled_files_lock:
        _spooled_files.append(temp_file)
    n_lines, preview = _preview_lines(text, SPOOL_LINES)
    return (
        f"{label} results too large ({len(text)} chars, {n_lines} lines) "
        f"for context window.\n"
        f"Stored in: {temp_file}\n\n"
        f"First {SPOOL_LINES} lines:\n\n"
        f"{preview}\n\n"
        f'[Use Read tool with file_path="{temp_file}" to view full results]'
    )


def _remove_tracked(paths: list[str]) -> None:
    for path in paths:
        try:
            if os.path.exists(path):
                os.remove(path)
        except OSError:
            pass


def cleanup_spooled_files() -> None:
    """Delete all tracked spooled temp files (best effort).

    Mirrors ``PlanMode.cleanup_plan_file``: called from
    ``Session.close`` so oversized tool results do not accumulate
    in the temp dir.  Files already removed (e.g. by a restored
    session) are skipped.
    """
    with _spooled_files_lock:
        paths = _spooled_files[:]
        _spooled_files.clear()
    _remove_tracked(paths)


def _cleanup_at_exit() -> None:
    """``atexit`` wrapper: never block interpreter shutdown.

    A daemon tool thread can still hold ``_spooled_files_lock`` when the
    interpreter exits (a Bash/Agent worker mid-``_spool``).  ``threading.Lock``
    is not reentrant and daemon threads are frozen, not joined, at shutdown, so
    a plain ``cleanup_spooled_files()`` would block forever and hang the
    process.  Skip the tracked-file pass in that case: the age-based sweep on
    the next start collects those files anyway.
    """
    if not _spooled_files_lock.acquire(timeout=1.0):
        return
    try:
        paths = _spooled_files[:]
        _spooled_files.clear()
    finally:
        _spooled_files_lock.release()
    _remove_tracked(paths)


def sweep_stale_spooled_files(max_age_s: float = SPOOL_MAX_AGE_S) -> int:
    """Delete spool files left behind by earlier, uncleanly-exited runs.

    ``cleanup_spooled_files`` only knows the files THIS process created, so a
    SIGKILL, an OOM kill or a crash strands every spool file it had written.
    This sweeps the spool dir by name and age instead, which needs no
    bookkeeping from the dead process.

    Returns the number of files removed.  Never raises: a sweep failure must
    not stop a session from starting.
    """
    removed = 0
    try:
        directory = _spool_dir()
        cutoff = time.time() - max_age_s
        with os.scandir(directory) as entries:
            for entry in entries:
                if not entry.name.startswith(SPOOL_PREFIX):
                    continue
                try:
                    # one stat: is_file() would stat again
                    st = entry.stat(follow_symlinks=False)
                    if not stat.S_ISREG(st.st_mode) or st.st_mtime > cutoff:
                        continue
                    os.remove(entry.path)
                    removed += 1
                except OSError:
                    continue  # raced with another sweep, or not ours to remove
    except OSError:
        return removed
    return removed


atexit.register(_cleanup_at_exit)


def _natnump(n: object) -> TypeGuard[int]:
    """True for a non-negative integer (Emacs `natnump' semantics)."""
    return isinstance(n, int) and not isinstance(n, bool) and n >= 0


def _git_root(path: str) -> str | None:
    d = Path(path).resolve()
    for parent in [d, *d.parents]:
        # .git is a directory in a normal clone and a file in worktrees
        # / submodules; exists() covers both.
        if (parent / ".git").exists():
            return str(parent)
    return None


def atomic_write_text(path: str, content: str) -> None:
    """Replace PATH's contents with CONTENT atomically.

    THE single write path for every tool that rewrites a file (``Edit``,
    ``Write``, and the pure-Python diff applier), so the three
    callers cannot drift apart.  It lives in this module with the other
    shared helpers, and the three callers import it LAZILY (inside the
    method that writes) rather than at module level, because this module
    re-imports ``edit``/``write``/``diffapply`` at its bottom
    for the compatibility re-exports: a module-level import here would
    close the cycle on a half-initialised module (``tools/__init__``
    loads ``edit`` first, whose import of this module would then ask the
    half-initialised ``edit`` for ``Edit``).

    A plain ``open(path, "w")`` TRUNCATES the file before writing, so a
    write that fails partway through -- ENOSPC, a quota, an I/O error,
    the process being killed -- left the file empty and the user's
    content unrecoverable while the tool returned a tidy "Error: ..."
    string.  Instead the new content goes to a sibling temp file which is
    then renamed over the target, mirroring the tmp-write + ``os.replace``
    discipline in ``SessionPersistence.save``.  ``os.replace`` is atomic:
    a reader sees either the complete old file or the complete new one,
    and ANY failure before it leaves PATH untouched.  The temp file is
    removed on the error path.

    Deliberate details:

    - ``errors="surrogateescape"`` and ``newline=""`` match the tools'
      read side, so invalid UTF-8 bytes (Latin-1, GBK, ...) round-trip
      and the content is written byte-for-byte instead of having "\\n"
      translated to ``os.linesep``.
    - The temp name carries a random suffix rather than a fixed ".tmp":
      concurrent sub-agents can edit the same path, and a shared name
      would let one writer rename the other's half-written file into
      place.
    - An existing file's permission bits are copied onto the
      replacement, so editing an executable script does not drop its
      ``+x``.  A file that does not exist yet keeps the umask-derived
      permissions a plain ``open(path, "w")`` would have produced.  Only
      the "no such file" case is tolerated: any other stat/chmod failure
      propagates rather than silently shipping the wrong mode.

    There is deliberately no ``fsync``: the failures this guards against
    are process-level (a failed write, a kill, Ctrl-C), and in all of
    them the rename never happens.  Surviving a power loss in the window
    between write and rename would need an fsync here and on the parent
    directory, which ``SessionPersistence.save`` does not do either.

    Consequences of replacing the file rather than rewriting it in place,
    all inherent to the atomic-replace approach:

    - PATH must already be symlink-resolved.  ``os.replace`` onto a
      symlink overwrites the LINK with a regular file, where an in-place
      write would have followed it.  Every caller resolves the real path
      first (``Edit``/``Write`` via ``os.path.realpath`` on
      entry, ``_apply_section`` on its resolved target).
    - Hard links are broken: the new content lands on a new inode, so
      other links to the old inode keep the old content.
    - Owner/group, ACLs, SELinux labels and chattr flags are NOT carried
      over (only the mode bits are).  This matters mainly for an agent
      running as root over files owned by someone else.
    - On a crash between the write and the rename the temp file survives
      as ``<name>.<hex>.tmp``; the original is still intact, but the
      stray file is visible to Glob/Grep and to ``git status``.

    Raises OSError on failure.  Note this needs write permission on the
    DIRECTORY, not just on the file -- the one behavioural difference
    from a truncating in-place write (GNU ``patch``, used by ``Edit``'s
    diff mode, has always had the same requirement).
    """
    try:
        mode: int | None = stat.S_IMODE(os.stat(path).st_mode)
    except FileNotFoundError:
        mode = None  # brand-new file: keep the umask default from write_text
    tmp = f"{path}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        Path(tmp).write_text(content, encoding="utf-8", errors="surrogateescape", newline="")
        if mode is not None:
            os.chmod(tmp, mode)
        os.replace(tmp, path)
    except OSError:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


# ---------------------------------------------------------------------------
# tool classes live in per-tool modules; re-exported here so existing
# `from .tools.filesystem import ...` imports (tests included) keep working.
# The imports sit at the BOTTOM on purpose: the per-tool modules import the
# shared helpers from this module, so the helpers above must be defined
# before those modules are loaded (this is the fixed import order — do not
# move these imports to the top of the file).
# ---------------------------------------------------------------------------
# isort: off
from .edit import Edit, _fix_patch_headers, _strip_diff_fence  # noqa: E402
from .glob import GlobTool, _git_glob_results  # noqa: E402
from .glob_mac import GlobMac  # noqa: E402
from .grep import Grep, _grep_out  # noqa: E402
from .grep_mac import GrepMac  # noqa: E402
from .read import Read  # noqa: E402
from .write import Write  # noqa: E402
# isort: on

__all__ = [
    "Edit",
    "GlobMac",
    "GlobTool",
    "Grep",
    "GrepMac",
    "Read",
    "Write",
    "MAX_OUTPUT",
    "READ_SIZE_LIMIT",
    "SPOOL_LINES",
    "SPOOL_MAX_AGE_S",
    "SPOOL_PREFIX",
    "atomic_write_text",
    "cleanup_spooled_files",
    "sweep_stale_spooled_files",
    "_fix_patch_headers",
    "_git_glob_results",
    "_git_root",
    "_grep_out",
    "_natnump",
    "_spool",
    "_spool_dir",
    "_spooled_files",
    "_spooled_files_lock",
    "_strip_diff_fence",
    "_truncate",
]
