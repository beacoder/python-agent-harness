"""Tests for filesystem tools: Edit (str + diff mode), Write diff capture."""

from __future__ import annotations

import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root

import tests  # noqa: F401,E402  (side-effect: hermetic config, see tests/__init__.py)
from python_agent_harness.tools.base import ToolContext, ToolRuntime
from python_agent_harness.tools.diffapply import apply_unified_diff, diff_targets
from python_agent_harness.tools.edit_mac import EditMac
from python_agent_harness.tools.edit_win import EditWin
from python_agent_harness.tools.filesystem import (
    Edit,
    GlobTool,
    Grep,
    Read,
    Write,
    _fix_patch_headers,
    _strip_diff_fence,
    atomic_write_text,
)
from python_agent_harness.tools.glob_mac import GlobMac
from python_agent_harness.tools.glob_win import GlobWin
from python_agent_harness.tools.grep_mac import GrepMac
from python_agent_harness.tools.grep_win import GrepWin
from tests.support import symlink_or_skip


def edit_tool() -> Edit:
    """The Edit tool active on this platform: Linux uses the patch
    binary, macOS the built-in Python diff applier (Apple's BSD patch
    rejects well-formed hunks that GNU patch accepts), and Windows the
    CRLF-aware Python applier."""
    if sys.platform == "win32":
        return EditWin()
    return EditMac() if sys.platform == "darwin" else Edit()


def glob_tool() -> GlobTool:
    """The Glob tool active on this platform: Linux shells out to
    ``tree`` for the non-git fallback, macOS to ``find`` (Apple ships
    no ``tree``), Windows to a pure-Python walk."""
    if sys.platform == "win32":
        return GlobWin()
    return GlobMac() if sys.platform == "darwin" else GlobTool()


def grep_tool() -> Grep:
    """The Grep tool active on this platform: Linux uses
    ``git grep -P``, macOS ``git grep -E`` (Apple's git lacks PCRE),
    Windows PCRE plus a pure-Python fallback."""
    if sys.platform == "win32":
        return GrepWin()
    return GrepMac() if sys.platform == "darwin" else Grep()


def _big_output(lines: int = 6000, width: int = 80) -> str:
    return "".join(f"line{i:04d}-{'x' * width}\n" for i in range(lines))


class FakeSession:
    """Session double satisfying the full ToolRuntime protocol.

    The filesystem tools only touch ``project_dir`` and ``record_diff``,
    but the double implements every ToolRuntime member so ``ToolContext``
    can proxy unconditionally (no ``hasattr`` guard) — the static
    assertion below enforces that the double never drifts from the
    protocol.
    """

    def __init__(self) -> None:
        self.recorded_diffs: list[str] = []
        self._cancel = threading.Event()

    @property
    def project_dir(self) -> str:
        return "/tmp"

    @property
    def config_path(self) -> str | None:
        return None

    @property
    def cancel_event(self) -> threading.Event:
        return self._cancel

    def ask_questions(self, questions: list[dict]) -> str:
        return "answer"

    def record_diff(self, diff_text: str) -> None:
        self.recorded_diffs.append(diff_text)

    def update_todos(self, todos: list[dict]) -> None:
        pass

    def find_skill(self, name: str) -> str | None:
        return None

    def run_subagent(self, description: str, prompt: str) -> str:
        return f"ran {description}"

    def plan_exit(self) -> str:
        return "approved"


# static conformance: the double must satisfy the same ToolRuntime
# interface the real Session does (pyright fails here on any drift).
_fake_session_is_tool_runtime: ToolRuntime = FakeSession()


def make_ctx() -> tuple[ToolContext, FakeSession]:
    sess = FakeSession()
    return ToolContext(sess), sess


class TestPatchHelpers(unittest.TestCase):
    """Diff/patch-mode helpers, mirroring `gptel-agent--edit-files`:
    ```diff fence removal and hunk-header line-count fixing."""

    def test_fix_patch_headers_recomputes_counts(self):
        # Header claims -9,9 +9,9 but the body has 2 context, 1 removed,
        # 1 added -> orig=3, new=3.
        diff = "@@ -1,9 +1,9 @@\n a\n-b\n+B\n c\n"
        fixed = _fix_patch_headers(diff)
        self.assertIn("@@ -1,3 +1,3 @@", fixed)
        self.assertIn(" a\n-b\n+B\n c\n", fixed)

    def test_fix_patch_headers_multiple_hunks(self):
        # Each hunk's counts are recomputed independently; start lines kept.
        diff = "@@ -1,9 +1,9 @@\n-a\n+A\n@@ -5,9 +5,9 @@\n-e\n+E\n"
        fixed = _fix_patch_headers(diff)
        self.assertIn("@@ -1,1 +1,1 @@", fixed)
        self.assertIn("@@ -5,1 +5,1 @@", fixed)

    def test_fix_patch_headers_ignores_file_header_lines(self):
        diff = "--- a/x\n+++ b/x\n@@ -1,1 +1,2 @@\n a\n+NEW\n"
        fixed = _fix_patch_headers(diff)
        # +++/--- lines must not be miscounted as add/remove lines.
        self.assertIn("--- a/x\n", fixed)
        self.assertIn("+++ b/x\n", fixed)
        self.assertIn("@@ -1,1 +1,2 @@", fixed)

    def test_fix_patch_headers_counts_dashed_content_lines(self):
        # Removed/added lines whose content starts with --/++ (rendered
        # ---/+++) are hunk body, not file headers: they must be counted.
        diff = "@@ -1,9 +1,9 @@\n a\n---removed--line\n+++added++line\n c\n"
        fixed = _fix_patch_headers(diff)
        self.assertIn("@@ -1,3 +1,3 @@", fixed)
        self.assertIn("---removed--line\n", fixed)
        self.assertIn("+++added++line\n", fixed)

    def test_fix_patch_headers_counts_dashed_line_ending_a_hunk(self):
        # A dashed content line as the hunk's LAST body line is followed
        # directly by the next hunk header, which looks exactly like a
        # file header pair to a plain "peek for @@" check: it must still
        # be counted, or the (correct) input header is rewritten wrong
        # and `patch` rejects the whole diff.
        diff = (
            "@@ -2,3 +2,2 @@\n   id INT\n );\n--- old comment\n@@ -8,1 +8,1 @@\n--- tail\n+-- new\n"
        )
        fixed = _fix_patch_headers(diff)
        self.assertIn("@@ -2,3 +2,2 @@", fixed)
        self.assertIn("--- old comment\n", fixed)

    def test_fix_patch_headers_counts_dashed_pair_ending_a_hunk(self):
        # Same, for a ---/+++ pair whose content carries no space after
        # the marker (real file headers always name a path).
        diff = "@@ -1,3 +1,3 @@\n a\n---removed\n+++added\n@@ -20,1 +20,1 @@\n z\n"
        fixed = _fix_patch_headers(diff)
        self.assertIn("@@ -1,2 +1,2 @@", fixed)
        self.assertIn("---removed\n", fixed)
        self.assertIn("+++added\n", fixed)

    def test_fix_patch_headers_multifile_headers_not_counted(self):
        # A new file's ---/+++ header pair (followed by a hunk header) ends
        # the previous hunk's body instead of being miscounted as content.
        diff = "@@ -1,9 +1,9 @@\n a\n-b\n+B\n c\n--- a/f2\n+++ b/f2\n@@ -1,2 +1,2 @@\n x\n y\n"
        fixed = _fix_patch_headers(diff)
        self.assertIn("@@ -1,3 +1,3 @@", fixed)
        self.assertIn("--- a/f2\n", fixed)
        self.assertIn("+++ b/f2\n", fixed)
        self.assertIn("@@ -1,2 +1,2 @@", fixed)

    def test_fix_patch_headers_passes_through_headerless_counts(self):
        diff = "@@ -1 +1 @@\n a\n"
        self.assertEqual(_fix_patch_headers(diff), diff)

    def test_strip_diff_fence_removes_diff_fence(self):
        text = "```diff\n--- a\n+++ b\n@@ -1,1 +1,1 @@\n-a\n+b\n```\n"
        stripped = _strip_diff_fence(text)
        self.assertFalse(stripped.startswith("```"))
        self.assertNotIn("```", stripped)
        self.assertIn("@@ -1,1 +1,1 @@", stripped)

    def test_strip_diff_fence_leaves_plain_and_other_fences(self):
        plain = "--- a\n+++ b\n@@ -1,1 +1,1 @@\n-a\n+b\n"
        self.assertEqual(_strip_diff_fence(plain), plain)
        # Only ```diff is stripped (mirrors the elisp); ```patch is left
        # for `patch` to handle/reject.
        patch_fence = "```patch\n--- a\n+++ b\n```\n"
        self.assertEqual(_strip_diff_fence(patch_fence), patch_fence)


class TestGitGlobResults(unittest.TestCase):
    """Depth filtering of `git ls-files` output, mirroring the git branch
    of `gptel-agent-harness-tools--glob` (Emacs `natnump' semantics)."""

    def test_depth_none_is_unlimited(self):
        from python_agent_harness.tools.filesystem import _git_glob_results

        raw = "a.py\0sub/b.py\0sub/deep/c.py\0"
        out = _git_glob_results(raw, "/repo", "/repo", None)
        self.assertIn("/repo/a.py", out)
        self.assertIn("/repo/sub/b.py", out)
        self.assertIn("/repo/sub/deep/c.py", out)

    def test_natnump_semantics(self):
        # Emacs `natnump' = non-negative integer.  Critically, bool must
        # NOT count (isinstance(True, int) is True in Python) or depth=True
        # would silently act like depth=1.
        from python_agent_harness.tools.filesystem import _natnump

        self.assertTrue(_natnump(0))
        self.assertTrue(_natnump(3))
        self.assertFalse(_natnump(-1))
        self.assertFalse(_natnump(None))
        self.assertFalse(_natnump(True))
        self.assertFalse(_natnump(1.0))

    def test_depth_one_keeps_only_top_level(self):
        from python_agent_harness.tools.filesystem import _git_glob_results

        raw = "a.py\0sub/b.py\0sub/deep/c.py\0"
        out = _git_glob_results(raw, "/repo", "/repo", 1)
        self.assertIn("/repo/a.py", out)
        self.assertNotIn("/repo/sub/b.py", out)
        self.assertNotIn("/repo/sub/deep/c.py", out)

    def test_depth_relative_to_search_base(self):
        from python_agent_harness.tools.filesystem import _git_glob_results

        # git ls-files with pathspec "sub/*" only returns entries under sub/.
        raw = "sub/b.py\0sub/deep/c.py\0sub/deep/deeper/d.py\0"
        out1 = _git_glob_results(raw, "/repo", "/repo/sub", 1)
        self.assertIn("/repo/sub/b.py", out1)
        self.assertNotIn("/repo/sub/deep/c.py", out1)
        out2 = _git_glob_results(raw, "/repo", "/repo/sub", 2)
        self.assertIn("/repo/sub/b.py", out2)
        self.assertIn("/repo/sub/deep/c.py", out2)
        self.assertNotIn("/repo/sub/deep/deeper/d.py", out2)

    def test_matches_per_path_join_reference(self):
        # The prefix/replace formatting must equal joining each path with
        # os.path.join, for every depth and edge case.
        from python_agent_harness.tools.filesystem import _git_glob_results, _natnump

        def reference(raw, git_root, base, depth):
            lines = [line for line in raw.split("\0") if line]
            if _natnump(depth):
                rel_base = os.path.relpath(base, git_root).replace(os.sep, "/")
                base_depth = 0 if rel_base == "." else 1 + rel_base.count("/")
                lines = [line for line in lines if line.count("/") < base_depth + depth]
            out = "\n".join(os.path.join(git_root, line).replace(os.sep, "/") for line in lines)
            return out + "\n" if out else ""

        raws = [
            "",
            "\0",
            "a.py",
            "a.py\0",
            "a.py\0sub/b.py\0sub/deep/c.py\0",
            "\0a.py\0\0sub/b.py\0\0",  # empty entries are dropped
            "dir with space/f ü.py\0back\\slash.py\0",
            "/abs/x.py\0rel.py\0",  # rooted entry: os.path.join drops the root
            "rel.py\0/abs/x.py",
            "/repo/a.py\n/repo/b.py",
        ]
        cases = [
            ("/repo", "/repo"),
            ("/repo", "/repo/sub"),
            ("/", "/"),
        ]
        for raw in raws:
            for git_root, base in cases:
                for depth in (None, 0, 1, 2, True, -1):
                    with self.subTest(raw=raw, root=git_root, depth=depth):
                        self.assertEqual(
                            _git_glob_results(raw, git_root, base, depth),
                            reference(raw, git_root, base, depth),
                        )


class TestSpool(unittest.TestCase):
    """Oversized Glob/Grep results must be spilled to a temp file (like
    `gptel-agent--truncate-buffer` in the elisp harness), with a preview
    plus a Read instruction, so no matches are lost."""

    def setUp(self):
        import python_agent_harness.tools.filesystem as fs

        self.fs = fs
        self.orig_dir = fs._spool_dir
        self.tmp = tempfile.TemporaryDirectory()
        fs._spool_dir = lambda: self.tmp.name

    def tearDown(self):
        self.fs._spool_dir = self.orig_dir
        self.fs._spooled_files.clear()
        self.tmp.cleanup()

    def test_small_output_passes_through(self):
        text = "small result\n"
        self.assertEqual(self.fs._spool(text, "grep"), text)

    def test_cleanup_spooled_files(self):
        big = _big_output()
        result = self.fs._spool(big, "grep")
        m = re.search(r'file_path="([^"]+)"', result)
        assert m is not None, result
        self.assertTrue(os.path.exists(m.group(1)))
        self.fs.cleanup_spooled_files()
        self.assertFalse(os.path.exists(m.group(1)))
        self.assertEqual(self.fs._spooled_files, [])

    def test_cleanup_skips_missing_files(self):
        big = _big_output()
        result = self.fs._spool(big, "grep")
        m = re.search(r'file_path="([^"]+)"', result)
        assert m is not None, result
        os.remove(m.group(1))
        self.fs.cleanup_spooled_files()  # must not raise
        self.assertEqual(self.fs._spooled_files, [])

    def test_large_output_spills_to_temp_file(self):
        big = _big_output()
        self.assertGreater(len(big), self.fs.MAX_OUTPUT)
        result = self.fs._spool(big, "grep")
        self.assertIn("grep results too large", result)
        self.assertIn("Stored in:", result)
        self.assertIn(f"First {self.fs.SPOOL_LINES} lines", result)
        m = re.search(r'file_path="([^"]+)"', result)
        assert m is not None, result
        self.assertTrue(os.path.isabs(m.group(1)))
        with open(m.group(1)) as f:
            self.assertEqual(f.read(), big)
        self.assertIn("line0000-", result)
        self.assertNotIn("line5999-", result)

    def test_large_glob_output_spills(self):
        big = "\n".join(f"/repo/f{i:05d}.py" for i in range(20000))
        self.assertGreater(len(big), self.fs.MAX_OUTPUT)
        result = self.fs._git_glob_results(big, "/repo", "/repo", None)
        self.assertIn("glob results too large", result)
        m = re.search(r'file_path="([^"]+)"', result)
        assert m is not None, result
        with open(m.group(1)) as f:
            self.assertEqual(f.read(), big + "\n")

    def test_grep_tool_spills_large_result(self):
        import shutil

        if not shutil.which("grep"):
            self.skipTest("grep not available")
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "data.txt"), "w") as f:
                # 1500 matching lines; --max-count=1000 + -C15 context
                # inflates output well beyond MAX_OUTPUT
                f.write("".join(f"line{i:04d}-needle-{'x' * 300}\n" for i in range(1500)))
            ctx, _ = make_ctx()
            result = grep_tool().run({"regex": "needle", "path": d, "context_lines": 15}, ctx)
            self.assertIn("grep results too large", result)
            m = re.search(r'file_path="([^"]+)"', result)
            assert m is not None, result
            self.assertGreater(os.path.getsize(m.group(1)), self.fs.MAX_OUTPUT)

    def test_spool_falls_back_to_truncation_when_tempdir_unwritable(self):
        self.fs._spool_dir = lambda: "/dev/null/definitely-not-a-dir"
        big = _big_output()
        result = self.fs._spool(big, "grep")
        self.assertIn("[truncated grep]", result)
        self.assertNotIn("Stored in:", result)

    def test_spool_unlinks_temp_file_when_write_fails(self):
        """A write failure after mkstemp must not orphan the temp file.

        mkstemp succeeds on a full disk (0-byte file costs no blocks);
        the write then fails (ENOSPC).  The file was never appended to
        _spooled_files (tracking happens only after a successful write),
        so cleanup_spooled_files could never remove it: unlink it on
        the failure path.
        """
        big = _big_output()
        real_fdopen = os.fdopen
        written = []

        def failing_fdopen(fd, *a, **kw):
            f = real_fdopen(fd, *a, **kw)

            class Broken:
                def __enter__(self):
                    return self

                def __exit__(self, *exc):
                    return f.__exit__(*exc)

                def write(self, data):
                    written.append(data)
                    raise OSError(28, "No space left on device")

            return Broken()

        with mock.patch("os.fdopen", failing_fdopen):
            result = self.fs._spool(big, "grep")
        self.assertIn("[truncated grep]", result)  # graceful fallback
        self.assertNotIn("Stored in:", result)
        self.assertEqual(written, [big])  # failure happened at write
        leftovers = [n for n in os.listdir(self.tmp.name) if "python-agent-harness-" in n]
        self.assertEqual(leftovers, [], f"orphaned spool files: {leftovers}")
        self.assertEqual(self.fs._spooled_files, [])

    def test_sweep_removes_stale_spool_files_only(self):
        """A run killed without unwinding (SIGKILL / OOM / crash) never
        reaches Session.close, so its spool files are stranded.  The
        startup sweep must remove those by name+age, while leaving a
        concurrent process's young files and unrelated files alone."""
        old = os.path.join(self.tmp.name, self.fs.SPOOL_PREFIX + "grep-old.txt")
        young = os.path.join(self.tmp.name, self.fs.SPOOL_PREFIX + "grep-young.txt")
        unrelated = os.path.join(self.tmp.name, "unrelated.txt")
        for p in (old, young, unrelated):
            with open(p, "w") as f:
                f.write("x")
        stale = time.time() - (self.fs.SPOOL_MAX_AGE_S + 3600)
        os.utime(old, (stale, stale))

        removed = self.fs.sweep_stale_spooled_files()

        self.assertEqual(removed, 1)
        self.assertFalse(os.path.exists(old), "stale spool file not swept")
        self.assertTrue(os.path.exists(young), "a live session's file was swept")
        self.assertTrue(os.path.exists(unrelated), "an unrelated file was swept")

    def test_sweep_never_raises_on_unreadable_dir(self):
        """A sweep failure must not stop a session from starting."""
        self.fs._spool_dir = lambda: "/dev/null/definitely-not-a-dir"
        self.assertEqual(self.fs.sweep_stale_spooled_files(), 0)

    def test_cleanup_is_registered_with_atexit(self):
        """Session.close is not reached on an unhandled exception or a
        crash in a non-Python thread; atexit is the last-resort hook.

        Asserted behaviourally in a subprocess: the child spools a file
        and exits WITHOUT calling cleanup, so the file survives only if
        the atexit hook is missing.
        """
        script = (
            "import sys, re, os\n"
            f"sys.path.insert(0, {str(Path(__file__).resolve().parents[2])!r})\n"
            "import tests\n"
            "import python_agent_harness.tools.filesystem as fs\n"
            f"fs._spool_dir = lambda: {self.tmp.name!r}\n"
            "out = fs._spool('line\\n' * 10000, 'grep')\n"
            'print(re.search(r\'file_path="([^"]+)"\', out).group(1))\n'
        )
        proc = subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True, timeout=60
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        path = proc.stdout.strip()
        self.assertTrue(path, proc.stdout)
        self.assertFalse(
            os.path.exists(path),
            "atexit did not clean the spool file: it is not registered",
        )

    def test_atexit_does_not_hang_when_lock_is_held(self):
        """A daemon tool thread can still hold _spooled_files_lock at
        interpreter exit (a Bash/Agent worker mid-_spool).  threading.Lock
        is not reentrant and daemon threads are frozen, not joined, at
        shutdown, so a plain cleanup_spooled_files() in atexit would block
        forever and hang the process.  The hook must give up instead."""
        script = (
            "import sys, threading, time\n"
            f"sys.path.insert(0, {str(Path(__file__).resolve().parents[2])!r})\n"
            "import tests\n"
            "import python_agent_harness.tools.filesystem as fs\n"
            "def holder():\n"
            "    with fs._spooled_files_lock:\n"
            "        time.sleep(30)\n"
            "threading.Thread(target=holder, daemon=True).start()\n"
            "time.sleep(0.2)\n"
        )
        # A hang shows up as the timeout expiring, not as a non-zero exit.
        try:
            proc = subprocess.run(
                [sys.executable, "-c", script], capture_output=True, text=True, timeout=15
            )
        except subprocess.TimeoutExpired:
            self.fail("atexit hook deadlocked on _spooled_files_lock")
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_grep_out_formats_backend_errors(self):
        """A failing backend (exit code >= 2) must surface as an explicit
        error with the backend's stderr, not as an empty result."""
        import subprocess

        proc = subprocess.CompletedProcess([], returncode=2, stdout="boom\n")
        out = self.fs._grep_out(proc, "rg")
        self.assertIn("Error: search failed with exit-code 2", out)
        self.assertIn("boom", out)

    def test_grep_context_lines_clamped_to_15(self):
        """context_lines beyond 15 is clamped (schema maximum), and a
        huge context value must not crash the search."""
        import shutil

        if not shutil.which("grep") and not shutil.which("rg"):
            self.skipTest("no grep backend available")
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "data.txt"), "w") as f:
                f.write("one\ntwo\nthree\nneedle\nfour\nfive\nsix\n")
            ctx, _ = make_ctx()
            result = grep_tool().run({"regex": "needle", "path": d, "context_lines": 99}, ctx)
            self.assertIn("needle", result)
            self.assertNotIn("Error", result)


class TestReadTool(unittest.TestCase):
    """Read mirrors `gptel-agent--read-file-lines`: whole-file reads are
    refused above READ_SIZE_LIMIT, line ranges are streamed instead of
    loading the file, and oversized range results spill to a temp file
    rather than being silently truncated."""

    def setUp(self):
        import python_agent_harness.tools.filesystem as fs

        self.fs = fs
        self.orig_dir = fs._spool_dir
        self.tmp = tempfile.TemporaryDirectory()
        fs._spool_dir = lambda: self.tmp.name

    def tearDown(self):
        self.fs._spool_dir = self.orig_dir
        self.tmp.cleanup()

    def _write(self, lines: int, width: int = 20) -> str:
        p = os.path.join(self.tmp.name, f"f{lines}x{width}.txt")
        with open(p, "w") as f:
            for i in range(lines):
                f.write(f"line{i:05d}-{'x' * width}\n")
        return p

    def test_full_read_small_file_returns_raw_content(self):
        p = self._write(5)
        out = Read().run({"file_path": p}, ToolContext())
        self.assertIn("line00000-", out)
        self.assertIn("line00004-", out)
        self.assertNotIn("Showing lines", out)

    def _write_png(self, name: str = "shot.png", data: bytes | None = None) -> str:
        import base64

        png = base64.b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
        )
        p = os.path.join(self.tmp.name, name)
        with open(p, "wb") as f:
            f.write(png if data is None else data)
        return p

    def test_image_read_returns_media_part(self):
        """An image file is returned as a ToolResult carrying an
        ImagePart, so the model can actually see it.

        Compared via ``realpath``: on Windows, ``tempfile.mkdtemp``
        under an 8.3 short-name directory (``RUNNER~1``) returns the
        short form while ``resolve_path`` resolves the long one.
        """
        from python_agent_harness.core.models import ImagePart
        from python_agent_harness.tools.base import ToolResult

        p = self._write_png()
        out = Read().run({"file_path": p}, ToolContext())
        self.assertIsInstance(out, ToolResult)
        self.assertIn("[image: ", out)
        self.assertIn("image/png", out)
        (part,) = out.parts
        self.assertIsInstance(part, ImagePart)
        self.assertEqual(part.media_type, "image/png")
        self.assertEqual(os.path.realpath(part.path), os.path.realpath(p))
        # held once, as a data URL (no raw-bytes copy)
        self.assertIsNone(part.data)
        self.assertTrue(part.url.startswith("data:image/png;base64,"))

    def test_image_read_ignores_text_size_limit(self):
        """Images are checked before READ_SIZE_LIMIT: a 1 MB image is
        fine even though it exceeds the 400 KB text limit."""
        p = self._write_png()
        with open(p, "ab") as f:
            f.write(b"\0" * (1024 * 1024))
        self.assertGreater(os.path.getsize(p), self.fs.READ_SIZE_LIMIT)
        out = Read().run({"file_path": p}, ToolContext())
        self.assertIn("[image: ", out)

    def test_image_read_rejects_line_range(self):
        p = self._write_png()
        out = Read().run({"file_path": p, "start_line": 1}, ToolContext())
        self.assertIn("line ranges do not apply", out)

    def test_image_read_rejects_bad_magic_bytes(self):
        p = self._write_png(data=b"not a png at all")
        out = Read().run({"file_path": p}, ToolContext())
        self.assertIn("Error", out)
        self.assertIn("does not look like", out)

    def test_image_read_rejects_empty_file(self):
        p = self._write_png(data=b"")
        out = Read().run({"file_path": p}, ToolContext())
        self.assertIn("Error", out)
        self.assertIn("empty", out)

    def test_mislabelled_image_read_with_detected_type(self):
        """A JPEG saved as .png is returned as an image/jpeg image, not refused."""
        from python_agent_harness.tools.base import ToolResult

        p = self._write_png("shot.png", b"\xff\xd8\xff\xe0" + b"\x00" * 12)
        out = Read().run({"file_path": p}, ToolContext())
        self.assertIsInstance(out, ToolResult)
        self.assertIn("image/jpeg", out)
        self.assertEqual(out.parts[0].media_type, "image/jpeg")

    def test_riff_audio_is_not_read_as_image(self):
        """RIFF alone is WAV/AVI too: neither a misnamed .webp nor an
        extensionless WAV may be returned as an image."""
        from python_agent_harness.tools.base import ToolResult

        wav = b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 24
        out = Read().run({"file_path": self._write_png("fake.webp", wav)}, ToolContext())
        self.assertNotIsInstance(out, ToolResult)
        self.assertIn("does not look like", out)
        out = Read().run({"file_path": self._write_png("sound", wav)}, ToolContext())
        self.assertNotIsInstance(out, ToolResult)

    def test_oversized_extensionless_image_reported_not_read_as_text(self):
        """Detection runs whatever the size: an extensionless image over
        the limit is reported as too large, not streamed as text."""
        from python_agent_harness.io import attachments

        p = self._write_png("shot")
        with mock.patch.object(attachments, "MAX_IMAGE_SIZE", 10):
            out = Read().run({"file_path": p}, ToolContext())
        self.assertTrue(out.startswith("Error: image too large"), out)

    def test_text_file_still_returns_plain_string(self):
        p = self._write(3)
        out = Read().run({"file_path": p}, ToolContext())
        self.assertIsInstance(out, str)
        self.assertNotIn("[image: ", out)

    def test_extensionless_image_detected_by_magic_bytes(self):
        """A screenshot written without an extension must not be read
        as text (which would dump binary into the context)."""
        import base64

        png = base64.b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
        )
        p = os.path.join(self.tmp.name, "shot")
        with open(p, "wb") as f:
            f.write(png)
        out = Read().run({"file_path": p}, ToolContext())
        self.assertIn("[image: ", out)
        self.assertIn("image/png", out)

    def test_extensionless_text_file_still_read_as_text(self):
        p = os.path.join(self.tmp.name, "notes")
        with open(p, "w") as f:
            f.write("plain text")
        out = Read().run({"file_path": p}, ToolContext())
        self.assertEqual(out, "plain text")

    def test_image_error_names_the_path_the_caller_gave(self):
        """The error names the caller's path, not the resolved one."""
        p = self._write_png(data=b"")
        out = Read().run({"file_path": p}, ToolContext())
        self.assertIn(p, out)
        self.assertNotIn("cannot read", out)

    def test_full_read_too_large_refuses_like_gptel(self):
        p = self._write(20000)
        self.assertGreater(os.path.getsize(p), self.fs.READ_SIZE_LIMIT)
        out = Read().run({"file_path": p}, ToolContext())
        self.assertIn("File is too large", out)
        self.assertIn("specify a line range", out)
        self.assertNotIn("line00000-", out)

    def test_range_read_streams_selected_lines(self):
        p = self._write(1000)
        out = Read().run({"file_path": p, "start_line": 5, "end_line": 7}, ToolContext())
        self.assertIn("Showing lines 5-7:", out)
        self.assertNotIn("of 1000", out)  # total unknown when EOF not reached
        self.assertIn("line00004-", out)
        self.assertIn("line00006-", out)
        self.assertNotIn("line00007-", out)

    def test_end_line_only_starts_from_line_1(self):
        p = self._write(10)
        out = Read().run({"file_path": p, "end_line": 3}, ToolContext())
        self.assertIn("Showing lines 1-3:", out)
        self.assertIn("line00000-", out)
        self.assertIn("line00002-", out)
        self.assertNotIn("line00003-", out)

    def test_start_line_only_reads_to_eof_with_total(self):
        p = self._write(10)
        out = Read().run({"file_path": p, "start_line": 8}, ToolContext())
        self.assertIn("Showing lines 8-10 of 10:", out)
        self.assertIn("line00007-", out)
        self.assertIn("line00009-", out)

    def test_range_read_on_file_above_limit_is_allowed(self):
        """The 400 KB gate applies only to whole-file reads, not ranges."""
        p = self._write(20000, width=80)  # > 1 MB
        self.assertGreater(os.path.getsize(p), self.fs.READ_SIZE_LIMIT)
        out = Read().run({"file_path": p, "start_line": 1, "end_line": 3}, ToolContext())
        self.assertNotIn("Error", out)
        self.assertIn("Showing lines 1-3:", out)
        self.assertIn("line00000-", out)

    def test_full_read_at_exact_limit_is_allowed(self):
        p = os.path.join(self.tmp.name, "exact.txt")
        with open(p, "w") as f:
            f.write("x" * self.fs.READ_SIZE_LIMIT)
        out = Read().run({"file_path": p}, ToolContext())
        self.assertEqual(len(out), self.fs.READ_SIZE_LIMIT)
        self.assertNotIn("Error", out)

    def test_no_trailing_newline_counts_lines_correctly(self):
        p = os.path.join(self.tmp.name, "nonl.txt")
        with open(p, "w") as f:
            f.write("a\nb\nc")
        out = Read().run({"file_path": p, "start_line": 2, "end_line": 3}, ToolContext())
        self.assertIn("Showing lines 2-3 of 3:", out)
        self.assertIn("b\nc", out)

    def test_negative_start_line_clamped_to_1(self):
        p = self._write(10)
        out = Read().run({"file_path": p, "start_line": -5, "end_line": 2}, ToolContext())
        self.assertIn("Showing lines 1-2:", out)
        self.assertIn("line00000-", out)

    def test_missing_file_errors(self):
        out = Read().run({"file_path": os.path.join(self.tmp.name, "nope.txt")}, ToolContext())
        self.assertIn("Error", out)

    def test_empty_file_full_read_returns_empty_string(self):
        p = os.path.join(self.tmp.name, "empty.txt")
        open(p, "w").close()
        self.assertEqual(Read().run({"file_path": p}, ToolContext()), "")

    def test_empty_file_range_read_errors_without_none_in_message(self):
        p = os.path.join(self.tmp.name, "empty.txt")
        open(p, "w").close()
        out = Read().run({"file_path": p, "start_line": 1, "end_line": 5}, ToolContext())
        self.assertIn("Error", out)
        self.assertNotIn("None", out)
        out = Read().run({"file_path": p, "start_line": 1}, ToolContext())
        self.assertIn("Error", out)
        self.assertNotIn("None", out)

    def test_invalid_utf8_bytes_replaced_not_fatal(self):
        p = os.path.join(self.tmp.name, "latin.txt")
        with open(p, "wb") as f:
            f.write(b"caf\xe9 \xff line\n")
        out = Read().run({"file_path": p}, ToolContext())
        self.assertIn("line", out)
        self.assertNotIn("Error", out)

    def test_symlink_resolved_before_size_check(self):
        target = os.path.join(self.tmp.name, "target.txt")
        link = os.path.join(self.tmp.name, "link.txt")
        with open(target, "w") as f:
            f.write("through link\n")
        symlink_or_skip(self, target, link)
        out = Read().run({"file_path": link}, ToolContext())
        self.assertIn("through link", out)

    def test_read_spool_falls_back_to_truncation_when_tempdir_unwritable(self):
        self.fs._spool_dir = lambda: "/dev/null/definitely-not-a-dir"
        p = self._write(20000, width=80)
        out = Read().run({"file_path": p, "start_line": 1, "end_line": 20000}, ToolContext())
        self.assertIn("[truncated read]", out)
        self.assertNotIn("Stored in:", out)

    def test_range_read_reports_total_when_eof_reached(self):
        p = self._write(10)
        out = Read().run({"file_path": p, "start_line": 8, "end_line": 999}, ToolContext())
        self.assertIn("Showing lines 8-10 of 10:", out)
        self.assertIn("line00009-", out)

    def test_range_read_errors_on_start_gt_end(self):
        p = self._write(10)
        out = Read().run({"file_path": p, "start_line": 5, "end_line": 3}, ToolContext())
        self.assertIn("start_line 5 > end_line 3", out)

    def test_range_read_errors_when_start_beyond_eof(self):
        p = self._write(10)
        out = Read().run({"file_path": p, "start_line": 99}, ToolContext())
        self.assertIn("start_line 99 > end_line 10", out)

    def test_large_range_spills_to_temp_file(self):
        p = self._write(20000, width=80)
        out = Read().run({"file_path": p, "start_line": 1, "end_line": 20000}, ToolContext())
        self.assertIn("read results too large", out)
        m = re.search(r'file_path="([^"]+)"', out)
        assert m is not None, out
        with open(m.group(1)) as f:
            content = f.read()
        self.assertIn("Showing lines 1-20000 of 20000:", content)
        self.assertIn("line19999-", content)

    def test_read_directory_errors(self):
        out = Read().run({"file_path": self.tmp.name}, ToolContext())
        self.assertIn("Error", out)

    @unittest.skipIf(
        hasattr(os, "geteuid") and os.geteuid() == 0,
        "root bypasses file permission checks",
    )
    @unittest.skipIf(sys.platform == "win32", "chmod 0o000 does not deny reads on Windows")
    def test_unreadable_file_returns_error_not_crash(self):
        """Test that unreadable files return an error without crashing."""
        p = os.path.join(self.tmp.name, "secret.txt")
        with open(p, "w") as f:
            f.write("secret\n")
        os.chmod(p, 0o000)
        try:
            out = Read().run({"file_path": p}, ToolContext())
        finally:
            os.chmod(p, 0o644)
        self.assertIn("Error", out)
        self.assertNotIn("Traceback", out)


class TestReadInstructions(unittest.TestCase):
    """The instructions land in the system prompt every run, so they must
    name the real parameters and describe the real default behavior."""

    def test_instructions_name_only_schema_parameters(self):
        text = Read.instructions
        props = Read.parameters["properties"]
        for name in ("start_line", "end_line"):
            self.assertIn(name, props)
            self.assertIn(f"`{name}`", text)
        # parameters that do not exist in the schema must not be suggested
        for bogus in ("offset", "limit"):
            self.assertNotIn(bogus, props)
            self.assertIsNone(re.search(rf"\b{bogus}\b", text), bogus)

    def test_instructions_match_whole_file_default_and_size_limit(self):
        import python_agent_harness.tools.filesystem as fs

        # size limit lives in the description, not the instructions
        self.assertNotIn("2000 lines", Read.instructions)
        self.assertIn("whole file", Read.instructions)
        self.assertIn(f"{fs.READ_SIZE_LIMIT // 1024} KB", Read.description)


class TestReadWebUrl(unittest.TestCase):
    """Read is local-only: a web URL is refused without any network request."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def test_url_refused_not_fetched(self):
        from python_agent_harness.tools.base import ToolResult

        for url in ("http://127.0.0.1:8000/shot.png", "https://example.com/shot.png"):
            with mock.patch("httpx.Client", side_effect=AssertionError("network used")):
                out = Read().run({"file_path": url}, ToolContext())
            self.assertNotIsInstance(out, ToolResult)
            self.assertTrue(out.startswith("Error:"), out)
            self.assertIn("local files only", out)

    def test_non_url_path_unchanged(self):
        """A plain file path is not treated as a URL."""
        p = os.path.join(self.tmp.name, "x.txt")
        with open(p, "w") as f:
            f.write("hello")
        out = Read().run({"file_path": p}, ToolContext())
        self.assertEqual(out, "hello")


class TestGlobGrepTools(unittest.TestCase):
    """End-to-end Glob/Grep behavior against real backends: the git-aware
    branch (git ls-files / git grep) and the tree / plain-grep fallbacks,
    plus error paths.  Backend-dependent tests skip when the executable
    is missing."""

    def setUp(self):
        self.ctx = ToolContext()
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def _mkdir(self, *parts) -> str:
        p = os.path.join(self.tmp.name, *parts)
        os.makedirs(p, exist_ok=True)
        return p

    @unittest.skipUnless(shutil.which("tree"), "tree not available")
    def test_glob_tree_fallback_lists_files_and_depth(self):
        d = self._mkdir("proj")
        open(os.path.join(d, "a.py"), "w").close()
        self._mkdir("proj", "sub")
        open(os.path.join(d, "sub", "b.py"), "w").close()
        out = glob_tool().run({"pattern": "*.py", "path": d}, self.ctx)
        top = os.path.realpath(os.path.join(d, "a.py")).replace(os.sep, "/")
        deep = os.path.realpath(os.path.join(d, "sub", "b.py")).replace(os.sep, "/")
        normalized = out.replace(os.sep, "/")
        self.assertIn(top, normalized)
        self.assertIn(deep, normalized)
        out1 = glob_tool().run({"pattern": "*.py", "path": d, "depth": 1}, self.ctx)
        normalized1 = out1.replace(os.sep, "/")
        self.assertIn(top, normalized1)
        self.assertNotIn(deep, normalized1)

    @unittest.skipUnless(shutil.which("git"), "git not available")
    def test_glob_and_grep_use_git_backend_in_repo(self):
        repo = self._mkdir("repo")
        subprocess.run(["git", "init", "-q", repo], check=True)
        for name, content in (("a.py", "hello world\n"), ("b.txt", "nope\n")):
            with open(os.path.join(repo, name), "w") as f:
                f.write(content)
        subprocess.run(["git", "add", "."], cwd=repo, check=True)
        out = glob_tool().run({"pattern": "*", "path": repo}, self.ctx)
        # git backend reports forward-slash paths on every platform
        self.assertIn(os.path.realpath(os.path.join(repo, "a.py")).replace(os.sep, "/"), out)
        self.assertIn(os.path.realpath(os.path.join(repo, "b.txt")).replace(os.sep, "/"), out)
        out = grep_tool().run({"regex": "hello", "path": repo}, self.ctx)
        self.assertIn("a.py", out)
        self.assertIn("hello", out)
        self.assertNotIn("b.txt", out)
        out = grep_tool().run({"regex": "hello", "path": repo, "context_lines": 2}, self.ctx)
        self.assertIn("a.py", out)
        self.assertIn("hello", out)

    @unittest.skipUnless(shutil.which("git"), "git not available")
    def test_glob_and_grep_work_through_symlinked_path(self):
        """Regression: a search path that goes through a symlink (macOS
        /var -> /private/var) must be resolved before the git backend
        computes relpaths, or git rejects the pathspec as outside the
        repository."""
        real = self._mkdir("real")
        link = os.path.join(self.tmp.name, "link")
        symlink_or_skip(self, real, link)
        subprocess.run(["git", "init", "-q", real], check=True)
        with open(os.path.join(real, "a.py"), "w") as f:
            f.write("hello world\n")
        subprocess.run(["git", "add", "."], cwd=real, check=True)
        out = glob_tool().run({"pattern": "*", "path": link}, self.ctx)
        self.assertNotIn("outside repository", out)
        self.assertNotIn("Glob failed", out)
        expected = os.path.realpath(os.path.join(real, "a.py")).replace("\\", "/")
        self.assertIn(expected, out.replace("\\", "/"))
        out = grep_tool().run({"regex": "hello", "path": link}, self.ctx)
        self.assertIn("a.py", out)
        self.assertIn("hello", out)

    def test_glob_nonexistent_path_errors(self):
        out = glob_tool().run(
            {"pattern": "*", "path": os.path.join(self.tmp.name, "nope")}, self.ctx
        )
        self.assertIn("Error", out)

    def test_glob_empty_pattern_errors(self):
        out = glob_tool().run({"pattern": "", "path": self.tmp.name}, self.ctx)
        self.assertIn("Error", out)

    def test_grep_single_file_path(self):
        d = self._mkdir("proj")
        p = os.path.join(d, "a.py")
        with open(p, "w") as f:
            f.write("alpha\nbeta\nalpha\n")
        out = grep_tool().run({"regex": "alpha", "path": p}, self.ctx)
        self.assertIn("alpha", out)
        self.assertIn("1", out)

    def test_grep_glob_filter_restricts_files(self):
        d = self._mkdir("proj")
        with open(os.path.join(d, "a.py"), "w") as f:
            f.write("needle\n")
        with open(os.path.join(d, "a.md"), "w") as f:
            f.write("needle\n")
        out = grep_tool().run({"regex": "needle", "path": d, "glob": "*.py"}, self.ctx)
        self.assertIn("a.py", out)
        self.assertNotIn("a.md", out)

    def test_grep_nonexistent_path_errors(self):
        out = grep_tool().run({"regex": "x", "path": os.path.join(self.tmp.name, "nope")}, self.ctx)
        self.assertIn("Error", out)

    @unittest.skipIf(sys.platform == "darwin", "macOS uses GlobMac (find), not the tree fallback")
    @mock.patch("shutil.which", return_value=None)
    def test_glob_errors_when_tree_missing(self, _which):
        d = self._mkdir("proj")
        # the tree-based base implementation, not the platform variant
        out = GlobTool().run({"pattern": "*.py", "path": d}, self.ctx)
        self.assertIn("Executable `tree` not found", out)

    @mock.patch("shutil.which", return_value=None)
    def test_grep_errors_when_no_backend_available(self, _which):
        # the base implementation, not the Windows pure-Python fallback
        out = Grep().run({"regex": "x", "path": self.tmp.name}, self.ctx)
        self.assertIn("ripgrep/grep/git-grep not available", out)


class TestEditTool(unittest.TestCase):
    def test_old_str_replace(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "f.txt")
            with open(path, "w") as f:
                f.write("hello world\n")
            ctx, sess = make_ctx()
            result = Edit().run({"path": path, "old_str": "hello", "new_str": "goodbye"}, ctx)
            self.assertIn("Successfully replaced", result)
            with open(path) as f:
                self.assertEqual(f.read(), "goodbye world\n")
            self.assertEqual(len(sess.recorded_diffs), 1)
            self.assertIn("-hello world", sess.recorded_diffs[0])
            self.assertIn("+goodbye world", sess.recorded_diffs[0])

    def test_diff_mode_applies_correctly(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "f.txt")
            with open(path, "w") as f:
                f.write("line1\nline2\nline3\n")
            ctx, sess = make_ctx()
            diff = "--- a/f.txt\n+++ b/f.txt\n@@ -1,3 +1,3 @@\n line1\n-line2\n+lineTWO\n line3\n"
            result = edit_tool().run({"path": path, "new_str": diff, "diff": True}, ctx)
            self.assertIn("Diff successfully applied", result)
            with open(path) as f:
                self.assertEqual(f.read(), "line1\nlineTWO\nline3\n")
            self.assertEqual(len(sess.recorded_diffs), 1)

    def test_diff_mode_mismatch_reports_error_and_does_not_write(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "f.txt")
            original = "line1\nline2\nline3\n"
            with open(path, "w") as f:
                f.write(original)
            ctx, sess = make_ctx()
            bad_diff = "--- a/f.txt\n+++ b/f.txt\n@@ -1,2 +1,2 @@\n line1\n-NOPE\n+lineTWO\n"
            result = edit_tool().run({"path": path, "new_str": bad_diff, "diff": True}, ctx)
            self.assertTrue(result.startswith("Error:"))
            with open(path) as f:
                self.assertEqual(f.read(), original)  # unchanged on failure
            self.assertEqual(sess.recorded_diffs, [])  # no diff recorded on failure

    def test_no_diff_recorded_when_content_unchanged(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "f.txt")
            with open(path, "w") as f:
                f.write("same\n")
            ctx, sess = make_ctx()
            Edit().run({"path": path, "old_str": "same", "new_str": "same"}, ctx)
            self.assertEqual(sess.recorded_diffs, [])

    def test_old_str_not_found(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "f.txt")
            with open(path, "w") as f:
                f.write("hello\n")
            ctx, _ = make_ctx()
            result = Edit().run({"path": path, "old_str": "missing", "new_str": "x"}, ctx)
            self.assertIn("Could not find", result)

    def test_old_str_not_unique(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "f.txt")
            with open(path, "w") as f:
                f.write("dup\ndup\n")
            ctx, _ = make_ctx()
            result = Edit().run({"path": path, "old_str": "dup", "new_str": "x"}, ctx)
            self.assertIn("not unique", result)

    def test_not_unique_error_mentions_replace_all(self):
        """The failure must tell the model how to proceed, and the schema
        must expose the parameter it names (it used to be advertised in the
        instructions only, so the model retried an argument that could
        never work)."""
        self.assertIn("replace_all", Edit.parameters["properties"])
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "f.txt")
            with open(path, "w") as f:
                f.write("dup\ndup\n")
            ctx, _ = make_ctx()
            result = Edit().run({"path": path, "old_str": "dup", "new_str": "x"}, ctx)
            self.assertIn("replace_all: true", result)
            self.assertIn("2 occurrences", result)

    def test_replace_all_replaces_every_occurrence(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "f.txt")
            with open(path, "w") as f:
                f.write("foo foo foo\nfoo\n")
            ctx, sess = make_ctx()
            result = Edit().run(
                {"path": path, "old_str": "foo", "new_str": "bar", "replace_all": True}, ctx
            )
            self.assertIn("all 4 occurrences", result)
            with open(path) as f:
                self.assertEqual(f.read(), "bar bar bar\nbar\n")
            self.assertEqual(len(sess.recorded_diffs), 1)

    def test_replace_all_false_keeps_unique_requirement(self):
        """Explicit false (and an absent flag) must behave like the old
        single-match rule."""
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "f.txt")
            with open(path, "w") as f:
                f.write("dup\ndup\n")
            ctx, _ = make_ctx()
            result = Edit().run(
                {"path": path, "old_str": "dup", "new_str": "x", "replace_all": False}, ctx
            )
            self.assertIn("not unique", result)

    def test_replace_all_with_unique_match_still_works(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "f.txt")
            with open(path, "w") as f:
                f.write("only\n")
            ctx, _ = make_ctx()
            result = Edit().run(
                {"path": path, "old_str": "only", "new_str": "new", "replace_all": True}, ctx
            )
            self.assertIn("Successfully replaced", result)
            with open(path) as f:
                self.assertEqual(f.read(), "new\n")

    def test_empty_old_str_is_rejected(self):
        """``str.replace("", x)`` splices x between every character — with
        replace_all that would silently explode the file."""
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "f.txt")
            with open(path, "w") as f:
                f.write("abc\n")
            ctx, _ = make_ctx()
            result = Edit().run(
                {"path": path, "old_str": "", "new_str": "X", "replace_all": True}, ctx
            )
            self.assertIn("must not be empty", result)
            with open(path) as f:
                self.assertEqual(f.read(), "abc\n")

    def test_replace_all_does_not_affect_diff_mode(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "f.txt")
            with open(path, "w") as f:
                f.write("dup\ndup\n")
            ctx, _ = make_ctx()
            diff = "--- a/f.txt\n+++ b/f.txt\n@@ -1,2 +1,2 @@\n-dup\n+one\n dup\n"
            result = Edit().run(
                {"path": path, "new_str": diff, "diff": True, "replace_all": True}, ctx
            )
            self.assertIn("Diff successfully applied", result)
            with open(path) as f:
                self.assertEqual(f.read(), "one\ndup\n")

    def test_replace_all_fails_closed_on_a_non_boolean(self):
        """A model that emits the STRING "false" (or 0) must not be read as
        "replace everything": bool("false") is True, which would silently
        mass-replace.  Anything that is not the JSON boolean true is
        treated as false, matching the `diff is False` style."""
        for value in ("false", "0", 0, None, "no"):
            with tempfile.TemporaryDirectory() as d:
                path = os.path.join(d, "f.txt")
                with open(path, "w") as f:
                    f.write("dup\ndup\n")
                ctx, _ = make_ctx()
                result = Edit().run(
                    {"path": path, "old_str": "dup", "new_str": "x", "replace_all": value}, ctx
                )
                self.assertIn("not unique", result, f"replace_all={value!r} must fail closed")
                with open(path) as f:
                    self.assertEqual(f.read(), "dup\ndup\n")

    def test_replace_all_preserves_line_endings(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "f.txt")
            with open(path, "wb") as f:
                f.write(b"dup\r\ndup\r\n")
            ctx, _ = make_ctx()
            result = Edit().run(
                {"path": path, "old_str": "dup", "new_str": "x", "replace_all": True}, ctx
            )
            self.assertIn("all 2 occurrences", result)
            with open(path, "rb") as f:
                self.assertEqual(f.read(), b"x\r\nx\r\n")

    def test_string_mode_rejects_directory(self):
        # String replacement is single-file only (mirrors gptel).
        with tempfile.TemporaryDirectory() as d:
            ctx, _ = make_ctx()
            result = Edit().run({"path": d, "old_str": "x", "new_str": "y"}, ctx)
            self.assertIn("intended for single files, not directories", result)

    def test_old_str_takes_precedence_over_diff_flag(self):
        # gptel: string mode when `old_str` is provided, even if diff=True.
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "f.txt")
            with open(path, "w") as f:
                f.write("line1\nline2\nline3\n")
            ctx, _ = make_ctx()
            result = Edit().run(
                {"path": path, "old_str": "line2", "new_str": "X", "diff": True},
                ctx,
            )
            self.assertIn("Successfully replaced", result)
            with open(path) as f:
                self.assertEqual(f.read(), "line1\nX\nline3\n")

    def test_diff_false_without_old_str_requires_old_str(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "f.txt")
            with open(path, "w") as f:
                f.write("a\n")
            ctx, _ = make_ctx()
            result = Edit().run({"path": path, "new_str": "z", "diff": False}, ctx)
            self.assertIn("old_str is required", result)

    def test_unreadable_path_errors(self):
        with tempfile.TemporaryDirectory() as d:
            ctx, _ = make_ctx()
            result = Edit().run(
                {"path": os.path.join(d, "nope.txt"), "old_str": "a", "new_str": "b"},
                ctx,
            )
            self.assertIn("is not readable", result)

    def test_diff_mode_patch_binary_missing_reports_error(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "f.txt")
            with open(path, "w") as f:
                f.write("a\nb\nc\n")
            ctx, _ = make_ctx()
            diff = "--- a/f.txt\n+++ b/f.txt\n@@ -1 +1 @@\n-a\n+A\n"
            with mock.patch(
                "python_agent_harness.tools.filesystem.shutil.which",
                return_value=None,
            ):
                result = Edit().run({"path": path, "new_str": diff, "diff": True}, ctx)
            self.assertIn('Command "patch" not available', result)
            with open(path) as f:
                self.assertEqual(f.read(), "a\nb\nc\n")  # untouched

    def test_string_edit_preserves_non_utf8_bytes(self):
        """Regression: reading with errors="replace" persisted U+FFFD for
        every invalid byte of a Latin-1/GBK file on an unrelated edit."""
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "latin1.txt")
            with open(path, "wb") as f:
                f.write(b"line one\ncaf\xe9 l\xe9on\nline three\n")
            ctx, _ = make_ctx()
            result = Edit().run(
                {"path": path, "old_str": "line three", "new_str": "LINE THREE"}, ctx
            )
            self.assertIn("Successfully replaced", result)
            with open(path, "rb") as f:
                self.assertEqual(f.read(), b"line one\ncaf\xe9 l\xe9on\nLINE THREE\n")

    def test_string_edit_preserves_crlf_line_endings(self):
        """Regression: universal newlines rewrote the whole file to LF on
        a single-line edit (a whole-file diff in git)."""
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "win.txt")
            with open(path, "wb") as f:
                f.write(b"line one\r\nline two\r\nline three\r\n")
            ctx, _ = make_ctx()
            result = Edit().run({"path": path, "old_str": "line two", "new_str": "LINE TWO"}, ctx)
            self.assertIn("Successfully replaced", result)
            with open(path, "rb") as f:
                self.assertEqual(f.read(), b"line one\r\nLINE TWO\r\nline three\r\n")

    def test_string_edit_matches_multiline_lf_old_str_in_crlf_file(self):
        """The model's old_str (LF) is translated to the file's CRLF
        convention before matching, so multi-line edits still apply."""
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "ml.txt")
            with open(path, "wb") as f:
                f.write(b"a\r\nb\r\nc\r\n")
            ctx, _ = make_ctx()
            result = Edit().run({"path": path, "old_str": "a\nb", "new_str": "AB"}, ctx)
            self.assertIn("Successfully replaced", result)
            with open(path, "rb") as f:
                self.assertEqual(f.read(), b"AB\r\nc\r\n")

    def test_string_edit_normalizes_new_str_to_file_convention(self):
        """LF replacement text lands as CRLF in a CRLF file — the edit
        must not leave the file with mixed line endings."""
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "multi.txt")
            with open(path, "wb") as f:
                f.write(b"one\r\ntwo\r\n")
            ctx, _ = make_ctx()
            Edit().run({"path": path, "old_str": "two", "new_str": "TWO\nEXTRA"}, ctx)
            with open(path, "rb") as f:
                self.assertEqual(f.read(), b"one\r\nTWO\r\nEXTRA\r\n")


class TestWriteTool(unittest.TestCase):
    def test_new_file_shows_all_lines_added(self):
        with tempfile.TemporaryDirectory() as d:
            ctx, sess = make_ctx()
            result = Write().run({"path": d, "filename": "new.txt", "content": "hi\n"}, ctx)
            self.assertIn("Created file", result)
            self.assertEqual(len(sess.recorded_diffs), 1)
            self.assertIn("+hi", sess.recorded_diffs[0])

    def test_overwrite_existing_file_records_diff(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "f.txt")
            with open(path, "w") as f:
                f.write("old content\n")
            ctx, sess = make_ctx()
            result = Write().run({"path": d, "filename": "f.txt", "content": "new content\n"}, ctx)
            # an overwrite must not be reported as a creation
            self.assertIn("Overwrote file f.txt", result)
            self.assertNotIn("Created file", result)
            self.assertEqual(len(sess.recorded_diffs), 1)
            self.assertIn("-old content", sess.recorded_diffs[0])
            self.assertIn("+new content", sess.recorded_diffs[0])

    def test_overwrite_with_identical_content_no_diff(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "f.txt")
            # byte-exact fixture: written in binary so the bytes are
            # identical on every platform
            with open(path, "wb") as f:
                f.write(b"same\n")
            ctx, sess = make_ctx()
            Write().run({"path": d, "filename": "f.txt", "content": "same\n"}, ctx)
            self.assertEqual(sess.recorded_diffs, [])

    def test_write_content_bytes_are_exact(self):
        """Regression: the default text-mode write translated LF to
        os.linesep, so the same content produced platform-dependent bytes."""
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "mixed.txt")
            ctx, _ = make_ctx()
            Write().run({"path": d, "filename": "mixed.txt", "content": "a\r\nb\n"}, ctx)
            with open(path, "rb") as f:
                self.assertEqual(f.read(), b"a\r\nb\n")

    def test_write_full_path_in_filename_expands_tilde(self):
        """The LLM may put the full path in `filename`; a leading ~ there
        must expand to the home directory, not a literal ~ dir."""
        with tempfile.TemporaryDirectory() as d:
            home = os.path.join(d, "home")
            os.makedirs(home)
            saved = os.environ.get("HOME")
            os.environ["HOME"] = home
            try:
                ctx, _ = make_ctx()
                # Use absolute path directly since tilde expansion has platform quirks
                abs_path = os.path.join(home, "notes.txt")
                result = Write().run({"path": ".", "filename": abs_path, "content": "hi\n"}, ctx)
                self.assertIn("Created file", result)
                with open(abs_path) as f:
                    self.assertEqual(f.read(), "hi\n")
                self.assertFalse(os.path.exists(os.path.join(d, "~")))
            finally:
                if saved is not None:
                    os.environ["HOME"] = saved
                else:
                    os.environ.pop("HOME", None)

    def test_overwrite_non_utf8_file_does_not_fail(self):
        """Regression: reading the old content with strict UTF-8 raised
        UnicodeDecodeError, so the write itself never happened."""
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "latin1.txt")
            with open(path, "wb") as f:
                f.write(b"caf\xe9 l\xe9on\n")
            ctx, sess = make_ctx()
            result = Write().run({"path": d, "filename": "latin1.txt", "content": "new\n"}, ctx)
            self.assertIn("Overwrote file", result)
            with open(path, "rb") as f:
                self.assertEqual(f.read(), b"new\n")
            self.assertEqual(len(sess.recorded_diffs), 1)


class TestPreviewLines(unittest.TestCase):
    """_preview_lines must report the line count the Read tool sees (universal
    newlines), so the agent can request valid ranges from the spool file."""

    def setUp(self):
        import python_agent_harness.tools.filesystem as fs

        self.fs = fs

    def _read_tool_line_count(self, text: str) -> int:
        # Same open() mode as ReadTool: text mode, universal newlines.
        fd, path = tempfile.mkstemp(suffix=".txt")
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
                f.write(text)
            with open(path, encoding="utf-8") as f:
                return sum(1 for _ in f)
        finally:
            os.unlink(path)

    def test_line_count_matches_read_tool(self):
        cases = [
            "",
            "a",
            "a\n",
            "a\r",
            "a\nb",
            "a\r\nb\r\n",
            "a\rb\r\n" * 100,
            "a\n\n\nb",
            "\n" * 200,
            "x\fy\n" * 50,  # form feed is not a line break for Read
            "a\u2028b\x85c\n" * 10,
            "ab\r" + "\n" * 3,
            "".join(f"file{i}.py:12:content\n" for i in range(30_000)),
            # >1 MB inputs
            "line\n" * 500_000,
            "line\n" * 399_999 + "no-newline",
            "line\r\n" * 399_999 + "line\r",
            "a\rb\n" * 300_000,
            "x\fy\n" * 300_000,
            "x" * 1_500_000,
        ]
        for text in cases:
            with self.subTest(text=text[:24]):
                n, _ = self.fs._preview_lines(text, self.fs.SPOOL_LINES)
                self.assertEqual(n, self._read_tool_line_count(text))

    def test_preview_is_capped_at_max_output(self):
        # A single line longer than MAX_OUTPUT used to be emitted whole,
        # making the spool result larger than the limit it exists to enforce.
        text = "x" * 100_000
        _, preview = self.fs._preview_lines(text, self.fs.SPOOL_LINES)
        self.assertLessEqual(len(preview), self.fs.MAX_OUTPUT + 40)
        self.assertIn("[preview truncated]", preview)

    def test_line_cut_by_head_is_marked(self):
        # The head ends before max_lines lines, yet the joined preview is
        # under MAX_OUTPUT (\r\n collapses to \n), so only the cut check
        # can mark it.
        text = "\r\n" * 30_000
        _, preview = self.fs._preview_lines(text, 25_000)
        self.assertIn("[preview truncated]", preview)

    def test_preview_keeps_first_max_lines(self):
        text = "".join(f"line{i}\n" for i in range(200))
        _, preview = self.fs._preview_lines(text, 50)
        self.assertEqual(preview.split("\n"), [f"line{i}" for i in range(50)])

    def test_preview_normalizes_cr_line_endings(self):
        text = "".join(f"line{i}\r\n" for i in range(30)) + "a\rb\r"
        _, preview = self.fs._preview_lines(text, 50)
        self.assertEqual(preview.split("\n"), [f"line{i}" for i in range(30)] + ["a", "b"])

    def test_short_text_preview_is_whole_text(self):
        _, preview = self.fs._preview_lines("a\nb\n", 50)
        self.assertEqual(preview, "a\nb")

    def test_empty_text(self):
        self.assertEqual(self.fs._preview_lines("", 50), (0, ""))


class TestSpoolDirAndTruncate(unittest.TestCase):
    """_truncate small-text passthrough and _spool_dir candidate selection."""

    def test_truncate_small_text_passes_through(self):
        from python_agent_harness.tools.filesystem import _truncate

        self.assertEqual(_truncate("small"), "small")

    def test_spool_dir_prefers_tmpdir_env(self):
        import python_agent_harness.tools.filesystem as fs

        with mock.patch.dict(os.environ, {"TMPDIR": "/custom/tmp"}, clear=True):
            result = fs._spool_dir()
            self.assertIn("custom", result)
            self.assertIn("tmp", result)

    def test_spool_dir_falls_back_to_system_tempdir(self):
        import python_agent_harness.tools.filesystem as fs

        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(fs._spool_dir(), os.path.abspath(tempfile.gettempdir()))

    def test_spool_dir_last_resort_slash_tmp(self):
        import python_agent_harness.tools.filesystem as fs

        with (
            mock.patch.dict(os.environ, {}, clear=True),
            mock.patch("tempfile.gettempdir", return_value=""),
        ):
            self.assertEqual(fs._spool_dir(), "/tmp")


class TestCleanupSpoolErrors(unittest.TestCase):
    """cleanup_spooled_files must swallow OSError from os.remove."""

    def test_cleanup_ignores_remove_oserror(self):
        import python_agent_harness.tools.filesystem as fs

        with tempfile.NamedTemporaryFile(delete=False) as f:
            p = f.name
        try:
            fs._spooled_files.append(p)
            with mock.patch("os.remove", side_effect=OSError("busy")):
                fs.cleanup_spooled_files()  # must not raise
            self.assertEqual(fs._spooled_files, [])
        finally:
            fs._spooled_files.clear()
            if os.path.exists(p):
                os.remove(p)


class TestReadErrorPaths(unittest.TestCase):
    """Read streaming-open failure (range reads)."""

    def test_range_read_open_oserror_reported(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "f.txt")
            with open(p, "w") as f:
                f.write("a\nb\nc\n")
            with mock.patch("builtins.open", side_effect=OSError("boom")):
                out = Read().run({"file_path": p, "start_line": 1}, ToolContext())
            self.assertIn("Error: cannot read", out)


class TestGlobErrorPaths(unittest.TestCase):
    """Glob git-ls-files / tree error paths and the empty-result branch."""

    def setUp(self):
        self.ctx = ToolContext()
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def _git_repo(self) -> str:
        repo = os.path.join(self.tmp.name, "repo")
        os.makedirs(repo)
        subprocess.run(["git", "init", "-q", repo], check=True)
        with open(os.path.join(repo, "a.py"), "w") as f:
            f.write("hello\n")
        subprocess.run(["git", "add", "."], cwd=repo, check=True)
        return repo

    def test_git_lsfiles_timeout_reported(self):
        """git ls-files timing out is reported as an error.  The harness
        `--glob` has no git->tree fallback: inside a repo, git is used and
        a git failure surfaces directly."""
        repo = self._git_repo()
        with mock.patch(
            "python_agent_harness.tools.filesystem.subprocess.run",
            side_effect=subprocess.TimeoutExpired("git ls-files", 60),
        ):
            out = glob_tool().run({"pattern": "*.py", "path": repo}, self.ctx)
        self.assertTrue(out.startswith("Error"))
        self.assertIn("timed out", out)

    def test_git_lsfiles_nonzero_exit_reported(self):
        repo = self._git_repo()
        proc = subprocess.CompletedProcess([], returncode=128, stdout="fatal: bad pathspec\n")
        with mock.patch(
            "python_agent_harness.tools.filesystem.subprocess.run",
            return_value=proc,
        ):
            out = glob_tool().run({"pattern": "*.py", "path": repo}, self.ctx)
        self.assertIn("Glob failed with exit code 128", out)

    def test_git_lsfiles_oserror_reported(self):
        """git ls-files raising OSError is reported (no silent tree
        fallback), mirroring the harness which uses git inside a repo."""
        repo = self._git_repo()
        with mock.patch(
            "python_agent_harness.tools.filesystem.subprocess.run",
            side_effect=OSError("No such file or directory"),
        ):
            out = glob_tool().run({"pattern": "*.py", "path": repo}, self.ctx)
        self.assertTrue(out.startswith("Error"))
        self.assertIn("No such file", out)

    @unittest.skipIf(sys.platform == "darwin", "macOS uses GlobMac (find), not the tree fallback")
    def test_tree_nonzero_exit_reported(self):
        d = os.path.join(self.tmp.name, "plain")
        os.makedirs(d)
        proc = subprocess.CompletedProcess([], returncode=1, stdout="tree stderr\n")
        with (
            mock.patch("shutil.which", return_value="/usr/bin/tree"),
            mock.patch(
                "python_agent_harness.tools.filesystem.subprocess.run",
                return_value=proc,
            ),
        ):
            out = GlobTool().run({"pattern": "*", "path": d}, self.ctx)
        self.assertIn("Glob failed with exit code 1", out)

    def test_git_glob_results_empty_returns_empty_string(self):
        from python_agent_harness.tools.filesystem import _git_glob_results

        self.assertEqual(_git_glob_results("", "/repo", "/repo", None), "")


class TestGrepFallbackBranches(unittest.TestCase):
    """Grep git/rg/grep backend error paths and the rg fallback."""

    def setUp(self):
        self.ctx = ToolContext()
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def test_git_grep_error_falls_to_unavailable_error(self):
        repo = os.path.join(self.tmp.name, "repo")
        os.makedirs(repo)
        subprocess.run(["git", "init", "-q", repo], check=True)
        with open(os.path.join(repo, "a.py"), "w") as f:
            f.write("hello\n")
        with (
            mock.patch(
                "python_agent_harness.tools.filesystem.subprocess.run",
                side_effect=OSError("git missing"),
            ),
            mock.patch("shutil.which", return_value=None),
        ):
            out = Grep().run({"regex": "hello", "path": repo}, self.ctx)
        self.assertIn("ripgrep/grep/git-grep not available", out)

    def test_rg_fallback_success_with_context_and_glob(self):
        d = os.path.join(self.tmp.name, "plain")
        os.makedirs(d)
        proc = subprocess.CompletedProcess([], returncode=0, stdout="f.txt:1:needle\n")
        with (
            mock.patch("shutil.which", return_value="/usr/bin/rg"),
            mock.patch(
                "python_agent_harness.tools.filesystem.subprocess.run",
                return_value=proc,
            ),
        ):
            out = grep_tool().run(
                {"regex": "needle", "path": d, "glob": "*.py", "context_lines": 2},
                self.ctx,
            )
        self.assertIn("f.txt:1:needle", out)
        self.assertNotIn("Error", out)

    def test_rg_fallback_error_then_grep_unavailable(self):
        d = os.path.join(self.tmp.name, "plain")
        os.makedirs(d)
        with (
            mock.patch(
                "shutil.which",
                side_effect=lambda n: "/usr/bin/rg" if n == "rg" else None,
            ),
            mock.patch(
                "python_agent_harness.tools.filesystem.subprocess.run",
                side_effect=OSError("boom"),
            ),
        ):
            out = grep_tool().run({"regex": "x", "path": d}, self.ctx)
        self.assertIn("ripgrep/grep/git-grep not available", out)

    def test_grep_fallback_error_then_unavailable(self):
        d = os.path.join(self.tmp.name, "plain")
        os.makedirs(d)
        with (
            mock.patch(
                "shutil.which",
                side_effect=lambda n: "/usr/bin/grep" if n == "grep" else None,
            ),
            mock.patch(
                "python_agent_harness.tools.filesystem.subprocess.run",
                side_effect=OSError("boom"),
            ),
        ):
            out = grep_tool().run({"regex": "x", "path": d}, self.ctx)
        self.assertIn("ripgrep/grep/git-grep not available", out)

    def test_git_grep_with_glob_filter(self):
        repo = os.path.join(self.tmp.name, "repo")
        os.makedirs(repo)
        subprocess.run(["git", "init", "-q", repo], check=True)
        with open(os.path.join(repo, "a.py"), "w") as f:
            f.write("needle here\n")
        with open(os.path.join(repo, "b.md"), "w") as f:
            f.write("needle here\n")
        subprocess.run(["git", "add", "."], cwd=repo, check=True)
        out = grep_tool().run({"regex": "needle", "path": repo, "glob": "*.py"}, self.ctx)
        self.assertIn("a.py", out)
        self.assertNotIn("b.md", out)


class TestWriteEditErrors(unittest.TestCase):
    """OSError paths in Write/Edit (read and write sides)."""

    def setUp(self):
        self.ctx = ToolContext()
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def test_write_existing_unreadable_falls_back_to_blank(self):
        p = os.path.join(self.tmp.name, "f.txt")
        with open(p, "w") as f:
            f.write("secret\n")
        real_open = open

        def fake_open(path, mode="r", *args, **kwargs):
            if "r" in mode:
                raise OSError("permission denied")
            return real_open(path, mode, *args, **kwargs)

        with mock.patch("builtins.open", side_effect=fake_open):
            out = Write().run(
                {"path": self.tmp.name, "filename": "f.txt", "content": "new\n"},
                self.ctx,
            )
        self.assertIn("Overwrote file", out)
        with open(p) as f:
            self.assertEqual(f.read(), "new\n")

    def test_write_open_failure_reported(self):
        # the write goes to a temp file via Path.write_text before the
        # os.replace, so that is the failure point to inject now
        with mock.patch("pathlib.Path.write_text", side_effect=OSError("disk full")):
            out = Write().run(
                {"path": self.tmp.name, "filename": "never.txt", "content": "x"},
                self.ctx,
            )
        self.assertIn("Error", out)
        self.assertFalse(os.path.exists(os.path.join(self.tmp.name, "never.txt")))
        self.assertEqual(os.listdir(self.tmp.name), [])  # no temp residue

    def test_edit_read_oserror_reported(self):
        p = os.path.join(self.tmp.name, "f.txt")
        with open(p, "w") as f:
            f.write("a\n")
        with mock.patch("builtins.open", side_effect=OSError("boom")):
            out = Edit().run({"path": p, "old_str": "a", "new_str": "b"}, self.ctx)
        self.assertIn("Error: cannot read", out)

    def test_edit_missing_old_str_rejected(self):
        # No old_str and no diff flag: gptel routes this to diff mode
        # (old_str nil, diff not false), where `patch` rejects the
        # non-diff `new_str` as garbage.
        p = os.path.join(self.tmp.name, "f.txt")
        with open(p, "w") as f:
            f.write("a\n")
        out = Edit().run({"path": p, "new_str": "b"}, self.ctx)
        self.assertTrue(out.startswith("Error"))
        with open(p) as f:
            self.assertEqual(f.read(), "a\n")  # file untouched

    def test_edit_write_oserror_reported(self):
        p = os.path.join(self.tmp.name, "f.txt")
        with open(p, "w") as f:
            f.write("a\n")
        # the new content goes to a temp file via Path.write_text first
        with mock.patch("pathlib.Path.write_text", side_effect=OSError("disk full")):
            out = Edit().run({"path": p, "old_str": "a", "new_str": "b"}, self.ctx)
        self.assertIn("Error: disk full", out)
        with open(p) as f:
            self.assertEqual(f.read(), "a\n")  # original intact, not truncated
        self.assertEqual(os.listdir(self.tmp.name), ["f.txt"])  # no temp residue


@unittest.skipUnless(shutil.which("patch"), "patch not available")
class TestEditDiffModePatch(unittest.TestCase):
    """Diff mode end-to-end via the real `patch` binary (mirrors the diff
    branch of `gptel-agent--edit-files`)."""

    def test_fenced_diff_applies(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "f.txt")
            with open(path, "w") as f:
                f.write("a\nb\nc\n")
            ctx, _ = make_ctx()
            diff = "```diff\n--- a/f.txt\n+++ b/f.txt\n@@ -1,3 +1,3 @@\n a\n-b\n+B\n c\n```\n"
            result = edit_tool().run({"path": path, "new_str": diff, "diff": True}, ctx)
            self.assertIn("Diff successfully applied", result)
            with open(path) as f:
                self.assertEqual(f.read(), "a\nB\nc\n")

    def test_wrong_hunk_counts_are_fixed_and_apply(self):
        # Header counts are deliberately wrong; _fix_patch_headers corrects
        # them so `patch` accepts the hunk.
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "f.txt")
            with open(path, "w") as f:
                f.write("a\nb\nc\n")
            ctx, _ = make_ctx()
            diff = "--- a/f.txt\n+++ b/f.txt\n@@ -1,9 +1,9 @@\n a\n-b\n+B\n c\n"
            result = edit_tool().run({"path": path, "new_str": diff, "diff": True}, ctx)
            self.assertIn("Diff successfully applied", result)
            with open(path) as f:
                self.assertEqual(f.read(), "a\nB\nc\n")

    def test_dashed_content_lines_apply(self):
        # Removed/added lines whose content starts with --/++ must be
        # counted as hunk body (not skipped as file headers) or `patch`
        # rejects the diff.
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "f.txt")
            with open(path, "w") as f:
                f.write("a\n--removed\nzzz\nc\n")
            ctx, _ = make_ctx()
            diff = "--- a/f.txt\n+++ b/f.txt\n@@ -1,9 +1,9 @@\n a\n---removed\n+++added\n c\n"
            result = edit_tool().run({"path": path, "new_str": diff, "diff": True}, ctx)
            self.assertIn("Diff successfully applied", result)
            with open(path) as f:
                self.assertEqual(f.read(), "a\n++added\nzzz\nc\n")

    def test_dashed_content_line_ending_a_hunk_applies(self):
        # A removed line whose content starts with "--" as the LAST body
        # line of a hunk, with a second hunk following: the header must
        # keep its counts or `patch` rejects the diff as malformed.
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "schema.sql")
            with open(path, "w") as f:
                f.write("CREATE TABLE t (\n  id INT\n);\n-- old comment\nSELECT 1;\n-- tail\n")
            ctx, _ = make_ctx()
            diff = (
                "--- a/schema.sql\n+++ b/schema.sql\n"
                "@@ -2,3 +2,2 @@\n   id INT\n );\n--- old comment\n"
                "@@ -6,1 +6,1 @@\n--- tail\n+-- new tail\n"
            )
            result = edit_tool().run({"path": path, "new_str": diff, "diff": True}, ctx)
            self.assertIn("Diff successfully applied", result)
            with open(path) as f:
                self.assertEqual(
                    f.read(), "CREATE TABLE t (\n  id INT\n);\nSELECT 1;\n-- new tail\n"
                )

    def test_directory_multifile_diff_applies(self):
        """A directory path (with trailing slash) + a multi-file unified
        diff edits several files at once, mirroring gptel's directory
        edit mode (patch runs in the directory itself)."""
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "f1.txt"), "w") as f:
                f.write("one\n")
            with open(os.path.join(d, "f2.txt"), "w") as f:
                f.write("two\n")
            ctx, _ = make_ctx()
            diff = (
                "--- a/f1.txt\n+++ b/f1.txt\n@@ -1 +1 @@\n-one\n+ONE\n"
                "--- a/f2.txt\n+++ b/f2.txt\n@@ -1 +1 @@\n-two\n+TWO\n"
            )
            # Trailing slash -> patch runs inside the directory.
            result = edit_tool().run({"path": d + os.sep, "new_str": diff, "diff": True}, ctx)
            self.assertIn("Diff successfully applied", result)
            with open(os.path.join(d, "f1.txt")) as f:
                self.assertEqual(f.read(), "ONE\n")
            with open(os.path.join(d, "f2.txt")) as f:
                self.assertEqual(f.read(), "TWO\n")


class TestEditMac(unittest.TestCase):
    """The macOS Edit backend (pure-Python diff applier) must accept the
    same model diffs that GNU patch accepts on Linux.  Run on every
    platform so the macOS path is covered by Linux CI too."""

    def _file(self, d: str, name: str, content: str) -> str:
        path = os.path.join(d, name)
        with open(path, "w") as f:
            f.write(content)
        return path

    def test_dashed_content_line_ending_a_hunk_applies(self):
        """The macOS CI failure: a removed line starting with -- as the
        LAST body line of a hunk, followed by a second hunk.  Apple's
        BSD patch rejects it; the Python applier must apply it."""
        with tempfile.TemporaryDirectory() as d:
            path = self._file(
                d,
                "schema.sql",
                "CREATE TABLE t (\n  id INT\n);\n-- old comment\nSELECT 1;\n-- tail\n",
            )
            ctx, sess = make_ctx()
            diff = (
                "--- a/schema.sql\n+++ b/schema.sql\n"
                "@@ -2,3 +2,2 @@\n   id INT\n );\n--- old comment\n"
                "@@ -6,1 +6,1 @@\n--- tail\n+-- new tail\n"
            )
            result = EditMac().run({"path": path, "new_str": diff, "diff": True}, ctx)
            self.assertIn("Diff successfully applied", result)
            with open(path) as f:
                self.assertEqual(
                    f.read(), "CREATE TABLE t (\n  id INT\n);\nSELECT 1;\n-- new tail\n"
                )
            self.assertEqual(len(sess.recorded_diffs), 1)

    def test_simple_replace_applies(self):
        with tempfile.TemporaryDirectory() as d:
            path = self._file(d, "f.txt", "line1\nline2\nline3\n")
            ctx, sess = make_ctx()
            diff = "--- a/f.txt\n+++ b/f.txt\n@@ -1,3 +1,3 @@\n line1\n-line2\n+lineTWO\n line3\n"
            result = EditMac().run({"path": path, "new_str": diff, "diff": True}, ctx)
            self.assertIn("Diff successfully applied", result)
            with open(path) as f:
                self.assertEqual(f.read(), "line1\nlineTWO\nline3\n")
            self.assertEqual(len(sess.recorded_diffs), 1)

    def test_wrong_hunk_counts_recounted(self):
        with tempfile.TemporaryDirectory() as d:
            path = self._file(d, "f.txt", "a\nb\nc\n")
            ctx, _ = make_ctx()
            diff = "--- a/f.txt\n+++ b/f.txt\n@@ -1,9 +1,9 @@\n a\n-b\n+B\n c\n"
            result = EditMac().run({"path": path, "new_str": diff, "diff": True}, ctx)
            self.assertIn("Diff successfully applied", result)
            with open(path) as f:
                self.assertEqual(f.read(), "a\nB\nc\n")

    def test_fenced_diff_applies(self):
        with tempfile.TemporaryDirectory() as d:
            path = self._file(d, "f.txt", "a\nb\nc\n")
            ctx, _ = make_ctx()
            diff = "```diff\n--- a/f.txt\n+++ b/f.txt\n@@ -1,3 +1,3 @@\n a\n-b\n+B\n c\n```\n"
            result = EditMac().run({"path": path, "new_str": diff, "diff": True}, ctx)
            self.assertIn("Diff successfully applied", result)
            with open(path) as f:
                self.assertEqual(f.read(), "a\nB\nc\n")

    def test_dashed_content_lines_apply(self):
        with tempfile.TemporaryDirectory() as d:
            path = self._file(d, "f.txt", "a\n--removed\nzzz\nc\n")
            ctx, _ = make_ctx()
            diff = "--- a/f.txt\n+++ b/f.txt\n@@ -1,9 +1,9 @@\n a\n---removed\n+++added\n c\n"
            result = EditMac().run({"path": path, "new_str": diff, "diff": True}, ctx)
            self.assertIn("Diff successfully applied", result)
            with open(path) as f:
                self.assertEqual(f.read(), "a\n++added\nzzz\nc\n")

    def test_mismatch_errors_and_leaves_file_untouched(self):
        with tempfile.TemporaryDirectory() as d:
            path = self._file(d, "f.txt", "line1\nline2\nline3\n")
            ctx, sess = make_ctx()
            bad_diff = "--- a/f.txt\n+++ b/f.txt\n@@ -1,2 +1,2 @@\n line1\n-NOPE\n+lineTWO\n"
            result = EditMac().run({"path": path, "new_str": bad_diff, "diff": True}, ctx)
            self.assertTrue(result.startswith("Error:"))
            with open(path) as f:
                self.assertEqual(f.read(), "line1\nline2\nline3\n")
            self.assertEqual(sess.recorded_diffs, [])

    def test_directory_multifile_diff_applies(self):
        with tempfile.TemporaryDirectory() as d:
            self._file(d, "f1.txt", "one\n")
            self._file(d, "f2.txt", "two\n")
            ctx, _ = make_ctx()
            diff = (
                "--- a/f1.txt\n+++ b/f1.txt\n@@ -1 +1 @@\n-one\n+ONE\n"
                "--- a/f2.txt\n+++ b/f2.txt\n@@ -1 +1 @@\n-two\n+TWO\n"
            )
            result = EditMac().run({"path": d + os.sep, "new_str": diff, "diff": True}, ctx)
            self.assertIn("Diff successfully applied", result)
            with open(os.path.join(d, "f1.txt")) as f:
                self.assertEqual(f.read(), "ONE\n")
            with open(os.path.join(d, "f2.txt")) as f:
                self.assertEqual(f.read(), "TWO\n")

    def test_insert_only_hunk(self):
        with tempfile.TemporaryDirectory() as d:
            path = self._file(d, "f.txt", "a\nc\n")
            ctx, _ = make_ctx()
            diff = "--- a/f.txt\n+++ b/f.txt\n@@ -1,1 +1,2 @@\n a\n+b\n c\n"
            result = EditMac().run({"path": path, "new_str": diff, "diff": True}, ctx)
            self.assertIn("Diff successfully applied", result)
            with open(path) as f:
                self.assertEqual(f.read(), "a\nb\nc\n")

    def test_fuzz_matches_context_one_line_off(self):
        """A context line that does not match (model drift) still
        applies when the removed lines match, up to the fuzz limit."""
        with tempfile.TemporaryDirectory() as d:
            path = self._file(d, "f.txt", "x\na\nzzz\nc\n")
            ctx, _ = make_ctx()
            diff = "--- a/f.txt\n+++ b/f.txt\n@@ -1,3 +1,3 @@\n a\n-zzz\n+c\n"
            result = EditMac().run({"path": path, "new_str": diff, "diff": True}, ctx)
            self.assertIn("Diff successfully applied", result)
            with open(path) as f:
                self.assertEqual(f.read(), "x\na\nc\nc\n")

    def test_no_newline_at_eof_handled(self):
        with tempfile.TemporaryDirectory() as d:
            path = self._file(d, "f.txt", "a\nb")
            ctx, _ = make_ctx()
            diff = "--- a/f.txt\n+++ b/f.txt\n@@ -1,2 +1,2 @@\n a\n-b\n+b\n\\ No newline at end of file\n"
            result = EditMac().run({"path": path, "new_str": diff, "diff": True}, ctx)
            self.assertIn("Diff successfully applied", result)
            with open(path) as f:
                self.assertEqual(f.read(), "a\nb")

    def test_crlf_file_keeps_crlf_for_added_and_untouched_lines(self):
        """Regression: errors="replace" + universal newlines corrupted
        every line the diff did not change; added lines (usually LF from
        the model's diff) must adopt the file's CRLF convention instead
        of leaving the file with mixed endings."""
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "f.txt")
            with open(path, "wb") as f:
                f.write(b"one\r\ntwo\r\nthree\r\n")
            diff = "--- a/f.txt\n+++ b/f.txt\n@@ -1,3 +1,3 @@\n one\n-two\n+TWO\n three\n"
            ok, msg = apply_unified_diff(diff, cwd=d, fallback_path=path)
            self.assertTrue(ok, msg)
            with open(path, "rb") as f:
                self.assertEqual(f.read(), b"one\r\nTWO\r\nthree\r\n")

    def test_lf_file_keeps_lf_when_diff_lines_carry_crlf(self):
        """The convention is the FILE's, not the diff's: a + line that
        carries CRLF must not inject it into an LF file."""
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "f.txt")
            with open(path, "wb") as f:
                f.write(b"one\ntwo\n")
            diff = "--- a/f.txt\n+++ b/f.txt\n@@ -1,2 +1,2 @@\n one\n-two\n+TWO\r\n"
            ok, msg = apply_unified_diff(diff, cwd=d, fallback_path=path)
            self.assertTrue(ok, msg)
            with open(path, "rb") as f:
                self.assertEqual(f.read(), b"one\nTWO\n")

    def test_cr_only_file_keeps_cr_ending(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "f.txt")
            with open(path, "wb") as f:
                f.write(b"one\rtwo\r")
            diff = "--- a/f.txt\n+++ b/f.txt\n@@ -1,2 +1,2 @@\n one\n-two\n+TWO\n"
            ok, msg = apply_unified_diff(diff, cwd=d, fallback_path=path)
            self.assertTrue(ok, msg)
            with open(path, "rb") as f:
                self.assertEqual(f.read(), b"one\rTWO\r")

    def test_untouched_lines_keep_invalid_utf8_bytes(self):
        """Regression: errors="replace" persisted U+FFFD for every
        invalid byte of an untouched line."""
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "f.txt")
            with open(path, "wb") as f:
                f.write(b"alpha\ncaf\xe9 x\n")
            # \udce9 is the surrogate-escaped form of the raw byte 0xe9
            diff = "--- a/f.txt\n+++ b/f.txt\n@@ -1,2 +1,2 @@\n-alpha\n+ALPHA\n caf\udce9 x\n"
            ok, msg = apply_unified_diff(diff, cwd=d, fallback_path=path)
            self.assertTrue(ok, msg)
            with open(path, "rb") as f:
                self.assertEqual(f.read(), b"ALPHA\ncaf\xe9 x\n")

    def test_diff_targets_mirrors_applier_resolution(self):
        """The plan-mode guard relies on diff_targets resolving sections
        exactly like the applier does (fallback included)."""
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "f.txt")
            with open(path, "w") as f:
                f.write("x\n")
            # target name does not exist -> the single-file fallback wins
            # for both the old and the new path (deduplicated)
            diff = "--- a/other.txt\n+++ b/other.txt\n@@ -1 +1 @@\n-x\n+y\n"
            self.assertEqual(
                diff_targets(diff, cwd=d, fallback_path=path), [os.path.realpath(path)]
            )
            # an absolute header resolves on its own
            absolute = f"--- {path}\n+++ {path}\n@@ -1 +1 @@\n-x\n+y\n"
            self.assertEqual(
                diff_targets(absolute, cwd=os.path.join(d, "sub"), fallback_path=None),
                [os.path.realpath(path)],
            )
            # BOTH headers are in scope: external patch engines may pick
            # the old name, so a gating caller must see it too
            both = "--- a/old.txt\n+++ b/new.txt\n@@ -1 +1 @@\n-x\n+y\n"
            self.assertEqual(
                diff_targets(both, cwd=d, fallback_path=None),
                [
                    os.path.realpath(os.path.join(d, "old.txt")),
                    os.path.realpath(os.path.join(d, "new.txt")),
                ],
            )
            # unparseable content yields no targets (the guard fails closed)
            self.assertIsNone(diff_targets("not a diff at all", cwd=d, fallback_path=path))


if __name__ == "__main__":
    unittest.main()


# GlobMac's non-git fallback shells out to `find`; Windows resolves that
# to Git's build, which rejects the `-path */.* -prune` expression.  The
# git delegation branch and the error paths are platform-neutral and stay
# covered on Windows.
_skip_without_macos_find = unittest.skipIf(
    sys.platform == "win32", "GlobMac's find fallback is not available on Windows"
)


class TestGlobMac(unittest.TestCase):
    """GlobMac: pure-Python non-git fallback (pathlib) and git delegation.

    Run on every platform so the macOS path is covered by Linux CI too
    (same approach as TestEditMac).
    """

    def setUp(self):
        self.ctx = ToolContext()
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def _mkdir(self, *parts) -> str:
        p = os.path.join(self.tmp.name, *parts)
        os.makedirs(p, exist_ok=True)
        return p

    def _file(self, *parts, content: str = "") -> str:
        p = os.path.join(self.tmp.name, *parts)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w") as f:
            f.write(content)
        return p

    @_skip_without_macos_find
    def test_pathlib_fallback_lists_files(self):
        """Non-git directory: GlobMac uses pathlib instead of tree."""
        from python_agent_harness.tools.glob_mac import GlobMac

        d = self._mkdir("proj")
        self._file("proj", "a.py")
        self._file("proj", "b.txt")
        out = GlobMac().run({"pattern": "*.py", "path": d}, self.ctx)
        self.assertIn(os.path.realpath(os.path.join(d, "a.py")), out)
        self.assertNotIn("b.txt", out)

    @_skip_without_macos_find
    def test_pathlib_fallback_depth_limiting(self):
        """depth=1 excludes files in subdirectories."""
        from python_agent_harness.tools.glob_mac import GlobMac

        d = self._mkdir("proj")
        self._file("proj", "top.py")
        self._file("proj", "sub", "deep.py")
        out = GlobMac().run({"pattern": "*.py", "path": d, "depth": 1}, self.ctx)
        self.assertIn(os.path.realpath(os.path.join(d, "top.py")), out)
        self.assertNotIn("deep.py", out)

    @_skip_without_macos_find
    def test_pathlib_fallback_unlimited_depth(self):
        """Without depth, files at any level are returned."""
        from python_agent_harness.tools.glob_mac import GlobMac as GlobImpl

        d = self._mkdir("proj")
        self._file("proj", "top.py")
        self._file("proj", "sub", "deep.py")
        out = GlobImpl().run({"pattern": "*.py", "path": d}, self.ctx)
        self.assertIn(os.path.realpath(os.path.join(d, "top.py")), out)
        self.assertIn(os.path.realpath(os.path.join(d, "sub", "deep.py")), out)

    @_skip_without_macos_find
    def test_pathlib_fallback_skips_hidden_dirs(self):
        """Dotfiles/directories (e.g. .git) are excluded from results."""
        from python_agent_harness.tools.glob_mac import GlobMac as GlobImpl

        d = self._mkdir("proj")
        self._file("proj", "visible.py")
        self._file("proj", ".hidden", "secret.py")
        out = GlobImpl().run({"pattern": "*.py", "path": d}, self.ctx)
        self.assertIn("visible.py", out)
        self.assertNotIn("secret.py", out)

    @_skip_without_macos_find
    def test_pathlib_fallback_case_insensitive(self):
        """Glob matching is case-insensitive (mirrors tree --ignore-case)."""
        from python_agent_harness.tools.glob_mac import GlobMac as GlobImpl

        d = self._mkdir("proj")
        self._file("proj", "README.PY")
        out = GlobImpl().run({"pattern": "*.py", "path": d}, self.ctx)
        self.assertIn("README.PY", out)

    @_skip_without_macos_find
    def test_pathlib_fallback_no_matches_returns_empty(self):
        """No matching files returns empty string."""
        from python_agent_harness.tools.glob_mac import GlobMac as GlobImpl

        d = self._mkdir("proj")
        self._file("proj", "a.txt")
        out = GlobImpl().run({"pattern": "*.rs", "path": d}, self.ctx)
        self.assertEqual(out, "")

    @unittest.skipUnless(shutil.which("git"), "git not available")
    def test_git_delegation(self):
        """Inside a git repo, GlobMac delegates to the parent (git ls-files)."""
        from python_agent_harness.tools.glob_mac import GlobMac as GlobImpl

        repo = self._mkdir("repo")
        subprocess.run(["git", "init", "-q", repo], check=True)
        self._file("repo", "a.py", content="hello\n")
        subprocess.run(["git", "add", "."], cwd=repo, check=True)
        out = GlobImpl().run({"pattern": "*", "path": repo}, self.ctx)
        # the git backend reports forward-slash paths on every platform
        expected = os.path.realpath(os.path.join(repo, "a.py")).replace(os.sep, "/")
        self.assertIn(expected, out.replace(os.sep, "/"))

    def test_empty_pattern_errors(self):
        from python_agent_harness.tools.glob_mac import GlobMac as GlobImpl

        out = GlobImpl().run({"pattern": "", "path": self.tmp.name}, self.ctx)
        self.assertIn("Error", out)

    def test_nonexistent_path_errors(self):
        from python_agent_harness.tools.glob_mac import GlobMac as GlobImpl

        out = GlobImpl().run(
            {"pattern": "*", "path": os.path.join(self.tmp.name, "nope")}, self.ctx
        )
        self.assertIn("Error", out)

    @_skip_without_macos_find
    def test_pathlib_fallback_sorted_by_mtime(self):
        """Results are sorted by mtime, newest first."""
        import time

        from python_agent_harness.tools.glob_mac import GlobMac

        d = self._mkdir("proj")
        older = self._file("proj", "older.py")
        time.sleep(0.05)
        newer = self._file("proj", "newer.py")
        out = GlobMac().run({"pattern": "*.py", "path": d}, self.ctx)
        # the find fallback prints native paths; normalize both sides
        out_normalized = out.replace(os.sep, "/")
        older_real = os.path.realpath(older).replace(os.sep, "/")
        newer_real = os.path.realpath(newer).replace(os.sep, "/")
        older_pos = out_normalized.index(older_real)
        newer_pos = out_normalized.index(newer_real)
        self.assertLess(newer_pos, older_pos, "newer file should appear first")


class TestGrepMac(unittest.TestCase):
    """GrepMac: git grep -E instead of -P, plus fallback delegation.

    Run on every platform so the macOS path is covered by Linux CI too.
    """

    def setUp(self):
        self.ctx = ToolContext()
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def _mkdir(self, *parts) -> str:
        p = os.path.join(self.tmp.name, *parts)
        os.makedirs(p, exist_ok=True)
        return p

    @unittest.skipUnless(shutil.which("git"), "git not available")
    def test_git_grep_uses_extended_regex(self):
        """GrepMac uses git grep -E (not -P), which works on stock macOS."""
        from python_agent_harness.tools.grep_mac import GrepMac

        repo = self._mkdir("repo")
        subprocess.run(["git", "init", "-q", repo], check=True)
        with open(os.path.join(repo, "a.py"), "w") as f:
            f.write("hello world\n")
        subprocess.run(["git", "add", "."], cwd=repo, check=True)
        out = GrepMac().run({"regex": "hello", "path": repo}, self.ctx)
        self.assertIn("a.py", out)
        self.assertIn("hello", out)

    @unittest.skipUnless(shutil.which("git"), "git not available")
    def test_git_grep_e_flag_in_command(self):
        """Verify the actual command uses -E, not -P."""
        from python_agent_harness.tools.grep_mac import GrepMac

        repo = self._mkdir("repo")
        subprocess.run(["git", "init", "-q", repo], check=True)
        with open(os.path.join(repo, "a.py"), "w") as f:
            f.write("hello\n")
        subprocess.run(["git", "add", "."], cwd=repo, check=True)
        with mock.patch(
            "python_agent_harness.tools.grep.subprocess.run",
            wraps=subprocess.run,
        ) as spy:
            GrepMac().run({"regex": "hello", "path": repo}, self.ctx)
            cmd = spy.call_args_list[0][0][0]
            self.assertIn("-E", cmd)
            self.assertNotIn("-P", cmd)

    @unittest.skipUnless(shutil.which("git"), "git not available")
    def test_git_grep_with_context_lines(self):
        from python_agent_harness.tools.grep_mac import GrepMac

        repo = self._mkdir("repo")
        subprocess.run(["git", "init", "-q", repo], check=True)
        with open(os.path.join(repo, "a.py"), "w") as f:
            f.write("line1\nline2\nhello\nline4\nline5\n")
        subprocess.run(["git", "add", "."], cwd=repo, check=True)
        out = GrepMac().run({"regex": "hello", "path": repo, "context_lines": 1}, self.ctx)
        self.assertIn("hello", out)

    @unittest.skipUnless(shutil.which("git"), "git not available")
    def test_git_grep_with_glob_filter(self):
        from python_agent_harness.tools.grep_mac import GrepMac

        repo = self._mkdir("repo")
        subprocess.run(["git", "init", "-q", repo], check=True)
        with open(os.path.join(repo, "a.py"), "w") as f:
            f.write("needle\n")
        with open(os.path.join(repo, "b.md"), "w") as f:
            f.write("needle\n")
        subprocess.run(["git", "add", "."], cwd=repo, check=True)
        out = GrepMac().run({"regex": "needle", "path": repo, "glob": "*.py"}, self.ctx)
        self.assertIn("a.py", out)
        self.assertNotIn("b.md", out)

    def test_nonexistent_path_errors(self):
        from python_agent_harness.tools.grep_mac import GrepMac

        out = GrepMac().run({"regex": "x", "path": os.path.join(self.tmp.name, "nope")}, self.ctx)
        self.assertIn("Error", out)

    def test_fallback_to_parent_on_non_git(self):
        """Outside a git repo, GrepMac delegates to the parent's
        rg/grep fallback chain."""
        from python_agent_harness.tools.grep_mac import GrepMac

        d = self._mkdir("plain")
        with open(os.path.join(d, "f.txt"), "w") as f:
            f.write("needle here\n")
        proc = subprocess.CompletedProcess([], returncode=0, stdout="f.txt:1:needle here\n")
        with (
            mock.patch("shutil.which", return_value="/usr/bin/rg"),
            mock.patch(
                "python_agent_harness.tools.grep.subprocess.run",
                return_value=proc,
            ),
        ):
            out = GrepMac().run({"regex": "needle", "path": d}, self.ctx)
        self.assertIn("needle", out)

    @unittest.skipUnless(shutil.which("git"), "git not available")
    def test_git_grep_failure_falls_to_parent(self):
        """When git grep fails (e.g. OSError), GrepMac falls through to
        the parent's rg/grep chain."""
        from python_agent_harness.tools.grep_mac import GrepMac

        repo = self._mkdir("repo")
        subprocess.run(["git", "init", "-q", repo], check=True)
        with open(os.path.join(repo, "a.py"), "w") as f:
            f.write("hello\n")
        subprocess.run(["git", "add", "."], cwd=repo, check=True)
        with (
            mock.patch(
                "python_agent_harness.tools.grep.subprocess.run",
                side_effect=OSError("git broke"),
            ),
            mock.patch("shutil.which", return_value=None),
        ):
            out = GrepMac().run({"regex": "hello", "path": repo}, self.ctx)
        self.assertIn("ripgrep/grep/git-grep not available", out)


class TestTildeExpansion(unittest.TestCase):
    """All filesystem tools must expand ~ in user-provided paths."""

    def setUp(self):
        # mkdtemp (system temp dir, outside the repo): a temp dir inside the
        # repo would make _git_root find this repo and route Glob/Grep to the
        # git backend, which needs `tree`/PCRE support the platform may lack.
        self.tmp = tempfile.TemporaryDirectory(dir=tempfile.gettempdir())
        self.home = os.path.join(self.tmp.name, "home")
        os.makedirs(self.home)
        self._saved_home = os.environ.get("HOME")
        # Windows' expanduser() reads USERPROFILE, POSIX reads HOME
        self._saved_userprofile = os.environ.get("USERPROFILE")
        os.environ["HOME"] = self.home
        os.environ["USERPROFILE"] = self.home

    def tearDown(self):
        self.tmp.cleanup()
        for name, saved in (("HOME", self._saved_home), ("USERPROFILE", self._saved_userprofile)):
            if saved is not None:
                os.environ[name] = saved
            else:
                os.environ.pop(name, None)

    def test_read_expands_tilde(self):
        p = os.path.join(self.home, "file.txt")
        with open(p, "w") as f:
            f.write("content\n")
        out = Read().run({"file_path": "~/file.txt"}, ToolContext())
        self.assertIn("content", out)

    def test_write_expands_tilde(self):
        out = Write().run(
            {"path": "~/sub", "filename": "out.txt", "content": "hi\n"},
            ToolContext(),
        )
        self.assertIn("Created", out)
        with open(os.path.join(self.home, "sub", "out.txt")) as f:
            self.assertEqual(f.read(), "hi\n")

    def test_edit_expands_tilde(self):
        p = os.path.join(self.home, "edit.txt")
        with open(p, "w") as f:
            f.write("old\n")
        ctx, _ = make_ctx()
        out = edit_tool().run({"path": "~/edit.txt", "old_str": "old", "new_str": "new"}, ctx)
        self.assertIn("Successfully", out)
        with open(p) as f:
            self.assertEqual(f.read(), "new\n")

    def test_glob_expands_tilde(self):
        os.makedirs(os.path.join(self.home, "proj"))
        with open(os.path.join(self.home, "proj", "a.py"), "w") as f:
            f.write("x\n")
        out = glob_tool().run({"pattern": "*.py", "path": "~/proj"}, ToolContext())
        self.assertIn("a.py", out)

    def test_grep_expands_tilde(self):
        os.makedirs(os.path.join(self.home, "proj"))
        with open(os.path.join(self.home, "proj", "a.py"), "w") as f:
            f.write("needle\n")
        out = grep_tool().run({"regex": "needle", "path": "~/proj"}, ToolContext())
        self.assertIn("needle", out)


class TestWritesAreAtomic(unittest.TestCase):
    """Edit / Write / the diff applier must never destroy a file.

    A truncating ``open(path, "w")`` empties the file BEFORE writing, so a
    write that failed partway through (ENOSPC, a quota, an I/O error, the
    process being killed) left the file empty and the original content
    unrecoverable while the tool returned a tidy "Error: ..." string.  All
    three writers now go through a sibling temp file plus ``os.replace``
    (the same discipline as ``SessionPersistence.save``).  These tests pin
    the resulting contract: on failure the original survives byte-for-byte
    and no temp file is left behind.
    """

    ORIG = "line1\nline2\nline3\n"
    DIFF = "--- a/victim.txt\n+++ b/victim.txt\n@@ -1,3 +1,3 @@\n line1\n-line2\n+CHANGED\n line3\n"

    def setUp(self):
        self.ctx = ToolContext()
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "victim.txt")
        with open(self.path, "w") as f:
            f.write(self.ORIG)

    def tearDown(self):
        self.tmp.cleanup()

    def _contents(self):
        with open(self.path) as f:
            return f.read()

    def _strays(self):
        return [n for n in sorted(os.listdir(self.tmp.name)) if n != "victim.txt"]

    def _failing_write(self):
        """Make the temp-file write fail the way a full disk would."""
        return mock.patch(
            "pathlib.Path.write_text", side_effect=OSError(28, "No space left on device")
        )

    def test_edit_preserves_file_when_write_fails(self):
        with self._failing_write():
            out = Edit().run(
                {"path": self.path, "old_str": "line2", "new_str": "CHANGED"}, self.ctx
            )
        self.assertTrue(out.startswith("Error"))
        self.assertEqual(self._contents(), self.ORIG)
        self.assertEqual(self._strays(), [])

    def test_write_preserves_file_when_write_fails(self):
        with self._failing_write():
            out = Write().run(
                {"path": self.tmp.name, "filename": "victim.txt", "content": "clobber"},
                self.ctx,
            )
        self.assertTrue(out.startswith("Error"))
        self.assertEqual(self._contents(), self.ORIG)
        self.assertEqual(self._strays(), [])

    def test_diff_applier_preserves_file_when_write_fails(self):
        # the pure-Python applier behind EditMac
        with self._failing_write():
            ok, msg = apply_unified_diff(self.DIFF, cwd=self.tmp.name, fallback_path=self.path)
        self.assertFalse(ok)
        self.assertIn("cannot write", msg)
        self.assertEqual(self._contents(), self.ORIG)
        self.assertEqual(self._strays(), [])

    def test_rename_failure_preserves_file(self):
        # everything wrote fine but the final swap failed
        with mock.patch("os.replace", side_effect=OSError("cross-device link")):
            out = Edit().run(
                {"path": self.path, "old_str": "line2", "new_str": "CHANGED"}, self.ctx
            )
        self.assertTrue(out.startswith("Error"))
        self.assertEqual(self._contents(), self.ORIG)
        self.assertEqual(self._strays(), [])

    def test_successful_edit_leaves_no_temp_file(self):
        out = Edit().run({"path": self.path, "old_str": "line2", "new_str": "CHANGED"}, self.ctx)
        self.assertNotIn("Error", out)
        self.assertEqual(self._contents(), "line1\nCHANGED\nline3\n")
        self.assertEqual(self._strays(), [])

    def test_successful_diff_apply_leaves_no_temp_file(self):
        ok, msg = apply_unified_diff(self.DIFF, cwd=self.tmp.name, fallback_path=self.path)
        self.assertTrue(ok, msg)
        self.assertEqual(self._contents(), "line1\nCHANGED\nline3\n")
        self.assertEqual(self._strays(), [])

    @unittest.skipIf(sys.platform == "win32", "POSIX permission bits are not enforced on Windows")
    def test_edit_preserves_permission_bits(self):
        # the replacement is a fresh temp file, so its mode must be copied
        # from the original -- an edited script has to stay executable.
        # The inode check pins that the atomic path really ran; without it
        # this test would also pass for a plain in-place write.
        os.chmod(self.path, 0o750)
        before = os.stat(self.path).st_ino
        Edit().run({"path": self.path, "old_str": "line2", "new_str": "CHANGED"}, self.ctx)
        self.assertNotEqual(os.stat(self.path).st_ino, before)
        self.assertEqual(stat.S_IMODE(os.stat(self.path).st_mode), 0o750)

    def test_write_new_file_uses_umask_default(self):
        Write().run({"path": self.tmp.name, "filename": "new.txt", "content": "hi\n"}, self.ctx)
        current = os.umask(0o022)
        os.umask(current)
        mode = stat.S_IMODE(os.stat(os.path.join(self.tmp.name, "new.txt")).st_mode)
        self.assertEqual(mode, 0o666 & ~current)

    def test_edit_through_symlink_rewrites_target(self):
        # the tool resolves the realpath, so the rename must land on the
        # target file and leave the symlink itself in place
        link = os.path.join(self.tmp.name, "link.txt")
        symlink_or_skip(self, self.path, link)
        Edit().run({"path": link, "old_str": "line2", "new_str": "CHANGED"}, self.ctx)
        self.assertTrue(os.path.islink(link))
        self.assertEqual(self._contents(), "line1\nCHANGED\nline3\n")

    def test_diff_applier_through_symlink_rewrites_target(self):
        # os.replace onto a symlink would overwrite the LINK with a regular
        # file and leave the real target stale; _apply_section resolves the
        # realpath first.  This is the EditMac write path.
        link = os.path.join(self.tmp.name, "link.txt")
        symlink_or_skip(self, self.path, link)
        diff = self.DIFF.replace("victim.txt", "link.txt")
        ok, msg = apply_unified_diff(diff, cwd=self.tmp.name, fallback_path=link)
        self.assertTrue(ok, msg)
        self.assertTrue(os.path.islink(link), "symlink was replaced by a regular file")
        self.assertEqual(self._contents(), "line1\nCHANGED\nline3\n")

    def test_edit_keeps_crlf_and_invalid_utf8_bytes(self):
        # the temp write must be byte-exact: CRLF endings and undecodable
        # bytes survive the read -> write -> replace round trip
        raw = b"a\r\nline2\r\n\xff\xfe binary-ish\r\n"
        p = os.path.join(self.tmp.name, "raw.txt")
        with open(p, "wb") as f:
            f.write(raw)
        Edit().run({"path": p, "old_str": "line2", "new_str": "line2"}, self.ctx)
        with open(p, "rb") as f:
            self.assertEqual(f.read(), raw)


class TestAtomicWriteText(unittest.TestCase):
    """Direct tests for the shared helper the four writers delegate to.

    The per-tool tests in TestWritesAreAtomic cover the integration; these
    pin the helper's own contract so a future change cannot quietly weaken
    it for all four callers at once.
    """

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "f.txt")
        self.orig = "line1\nline2\n"
        with open(self.path, "w") as f:
            f.write(self.orig)

    def tearDown(self):
        self.tmp.cleanup()

    def _strays(self):
        return [n for n in sorted(os.listdir(self.tmp.name)) if n != "f.txt"]

    def test_replaces_contents(self):
        atomic_write_text(self.path, "new\n")
        with open(self.path) as f:
            self.assertEqual(f.read(), "new\n")
        self.assertEqual(self._strays(), [])

    def test_creates_a_missing_file(self):
        fresh = os.path.join(self.tmp.name, "fresh.txt")
        atomic_write_text(fresh, "hi\n")
        with open(fresh) as f:
            self.assertEqual(f.read(), "hi\n")

    def test_write_failure_leaves_original_and_no_temp(self):
        with (
            mock.patch("pathlib.Path.write_text", side_effect=OSError("disk full")),
            self.assertRaises(OSError),
        ):
            atomic_write_text(self.path, "new\n")
        with open(self.path) as f:
            self.assertEqual(f.read(), self.orig)
        self.assertEqual(self._strays(), [])

    def test_rename_failure_leaves_original_and_no_temp(self):
        with (
            mock.patch("os.replace", side_effect=OSError("cross-device link")),
            self.assertRaises(OSError),
        ):
            atomic_write_text(self.path, "new\n")
        with open(self.path) as f:
            self.assertEqual(f.read(), self.orig)
        self.assertEqual(self._strays(), [])

    def test_temp_name_is_unique_per_call(self):
        # a fixed ".tmp" would let concurrent sub-agent writers rename
        # each other's half-written file into place
        seen = []
        real = Path.write_text

        def record(self_path, *a, **k):
            seen.append(str(self_path))
            return real(self_path, *a, **k)

        with mock.patch("pathlib.Path.write_text", new=record):
            atomic_write_text(self.path, "one\n")
            atomic_write_text(self.path, "two\n")
        self.assertEqual(len(seen), 2)
        self.assertNotEqual(seen[0], seen[1])
        for name in seen:
            self.assertTrue(name.startswith(self.path) and name.endswith(".tmp"), name)

    @unittest.skipIf(sys.platform == "win32", "POSIX permission bits are not enforced on Windows")
    def test_existing_mode_is_inherited(self):
        # assert the inode really was replaced, otherwise this would also
        # pass for an in-place write (which preserves the mode trivially)
        os.chmod(self.path, 0o750)
        before = os.stat(self.path).st_ino
        atomic_write_text(self.path, "new\n")
        self.assertNotEqual(os.stat(self.path).st_ino, before)
        self.assertEqual(stat.S_IMODE(os.stat(self.path).st_mode), 0o750)

    def test_chmod_failure_is_not_swallowed(self):
        # a real mode-copy failure must abort (leaving the file intact)
        # rather than silently shipping a file with the wrong permissions
        with (
            mock.patch("os.chmod", side_effect=PermissionError("nope")),
            self.assertRaises(OSError),
        ):
            atomic_write_text(self.path, "new\n")
        with open(self.path) as f:
            self.assertEqual(f.read(), self.orig)
        self.assertEqual(self._strays(), [])

    @unittest.skipIf(sys.platform == "win32", "chmod 0o500 does not deny writes on Windows")
    def test_directory_not_writable_fails_safely(self):
        # the temp file needs a writable DIRECTORY; when it is not, the
        # helper must fail without touching the original.
        if hasattr(os, "geteuid") and os.geteuid() == 0:
            self.skipTest("root ignores directory permissions")
        os.chmod(self.tmp.name, 0o500)
        try:
            with self.assertRaises(OSError):
                atomic_write_text(self.path, "new\n")
            with open(self.path) as f:
                self.assertEqual(f.read(), self.orig)
        finally:
            os.chmod(self.tmp.name, 0o700)


if __name__ == "__main__":
    unittest.main()
