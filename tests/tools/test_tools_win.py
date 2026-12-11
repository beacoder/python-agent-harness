"""Windows Glob/Grep/Edit variants, MSYS paths and registry selection;
host-independent (real temp dirs, mocked git/patch backends)."""

from __future__ import annotations

import contextlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root

import tests  # noqa: F401,E402  (side-effect: hermetic config, see tests/__init__.py)
from python_agent_harness.tools.base import ToolContext
from python_agent_harness.tools.edit_win import EditWin
from python_agent_harness.tools.glob_win import GlobWin
from python_agent_harness.tools.grep_win import GrepWin


class FakeSession:
    def __init__(self, project_dir: str | None = None) -> None:
        self.project_dir = project_dir or tempfile.gettempdir()
        self.recorded_diffs: list[str] = []

    def record_diff(self, diff_text: str) -> None:
        self.recorded_diffs.append(diff_text)


def _ctx(session: FakeSession | None = None) -> ToolContext:
    return ToolContext(session or FakeSession())


def _fwd(*parts: str) -> str:
    """os.path.join with forward slashes (the tools' output form)."""
    return os.path.join(*parts).replace(os.sep, "/")


def _fwd_real(*parts: str) -> str:
    """Like ``_fwd``, for a path the tool realpath'ed (runners hand out
    TEMP in 8.3 short form; Grep keeps plain ``_fwd``)."""
    return _fwd(os.path.realpath(os.path.join(*parts)))


class TestGlobWinWalk(unittest.TestCase):
    def _tree(self, d: str) -> None:
        os.makedirs(os.path.join(d, "src", "deep"))
        os.makedirs(os.path.join(d, ".git"))
        os.makedirs(os.path.join(d, ".hidden"))
        for rel in (
            "a.py",
            "src/b.py",
            "src/deep/c.py",
            "src/notes.txt",
            ".git/config",
            ".hidden/x.py",
        ):
            with open(os.path.join(d, rel), "w") as f:
                f.write("x")

    def test_matches_recursive(self):
        with tempfile.TemporaryDirectory() as d:
            self._tree(d)
            with mock.patch("python_agent_harness.tools.glob_win._git_root", return_value=None):
                out = GlobWin().run({"pattern": "*.py", "path": d}, _ctx())
        self.assertIn(_fwd_real(d, "a.py"), out)
        self.assertIn(_fwd_real(d, "src", "b.py"), out)
        self.assertIn(_fwd_real(d, "src", "deep", "c.py"), out)
        self.assertNotIn("notes.txt", out)
        self.assertNotIn("\\", out)

    def test_hidden_dirs_pruned(self):
        with tempfile.TemporaryDirectory() as d:
            self._tree(d)
            with mock.patch("python_agent_harness.tools.glob_win._git_root", return_value=None):
                out = GlobWin().run({"pattern": "*.py", "path": d}, _ctx())
        self.assertNotIn(".git", out)
        self.assertNotIn(".hidden", out)

    def test_hidden_files_skipped(self):
        with tempfile.TemporaryDirectory() as d:
            for name in ("a.py", ".secret.py"):
                with open(os.path.join(d, name), "w") as f:
                    f.write("x")
            with mock.patch("python_agent_harness.tools.glob_win._git_root", return_value=None):
                out = GlobWin().run({"pattern": "*.py", "path": d}, _ctx())
        self.assertIn("a.py", out)
        self.assertNotIn(".secret.py", out)

    @unittest.skipUnless(hasattr(os, "symlink"), "needs symlinks")
    def test_symlink_loop_visited_once(self):
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "sub"))
            with open(os.path.join(d, "sub", "a.py"), "w") as f:
                f.write("x")
            try:
                os.symlink(d, os.path.join(d, "sub", "loop"), target_is_directory=True)
            except OSError:
                self.skipTest("symlink creation not permitted")
            with mock.patch("python_agent_harness.tools.glob_win._git_root", return_value=None):
                out = GlobWin().run({"pattern": "*.py", "path": d}, _ctx())
        self.assertEqual(out.count("a.py"), 1)

    def test_time_limit_reports_incomplete(self):
        from python_agent_harness.tools import glob_win

        with tempfile.TemporaryDirectory() as d:
            self._tree(d)
            with (
                mock.patch.object(glob_win, "_git_root", return_value=None),
                mock.patch.object(glob_win, "_TIME_LIMIT", 0.0),
            ):
                out = GlobWin().run({"pattern": "*.py", "path": d}, _ctx())
        self.assertIn("results are incomplete", out)

    def test_depth_excludes_files_at_exact_depth(self):
        # depth=2 keeps depths 0 and 1, like the git path
        with tempfile.TemporaryDirectory() as d:
            self._tree(d)
            with mock.patch("python_agent_harness.tools.glob_win._git_root", return_value=None):
                out = GlobWin().run({"pattern": "*.py", "path": d, "depth": 2}, _ctx())
        self.assertIn(_fwd_real(d, "a.py"), out)
        self.assertIn(_fwd_real(d, "src", "b.py"), out)
        self.assertNotIn(_fwd_real(d, "src", "deep", "c.py"), out)

    def test_depth_1_only_top_level(self):
        with tempfile.TemporaryDirectory() as d:
            self._tree(d)
            with mock.patch("python_agent_harness.tools.glob_win._git_root", return_value=None):
                out = GlobWin().run({"pattern": "*.py", "path": d, "depth": 1}, _ctx())
        self.assertIn(_fwd_real(d, "a.py"), out)
        self.assertNotIn(_fwd_real(d, "src", "b.py"), out)

    def test_case_insensitive_match(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "FOO.PY"), "w") as f:
                f.write("x")
            with mock.patch("python_agent_harness.tools.glob_win._git_root", return_value=None):
                out = GlobWin().run({"pattern": "*.py", "path": d}, _ctx())
        self.assertIn("FOO.PY", out)

    def test_no_matches_returns_empty(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "a.py"), "w") as f:
                f.write("x")
            with mock.patch("python_agent_harness.tools.glob_win._git_root", return_value=None):
                out = GlobWin().run({"pattern": "*.txt", "path": d}, _ctx())
        self.assertEqual(out, "")

    def test_empty_pattern_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            out = GlobWin().run({"pattern": "", "path": d}, _ctx())
        self.assertIn("Error", out)

    def test_unreadable_path_rejected(self):
        out = GlobWin().run({"pattern": "*.py", "path": "/nonexistent-dir-xyz"}, _ctx())
        self.assertIn("Error", out)

    def test_git_path_delegates_to_parent(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "a.py"), "w") as f:
                f.write("x")
            with (
                mock.patch("python_agent_harness.tools.glob_win._git_root", return_value=d),
                mock.patch(
                    "python_agent_harness.tools.glob.GlobTool.run",
                    return_value="git-path",
                ) as parent,
            ):
                out = GlobWin().run({"pattern": "*.py", "path": d}, _ctx())
        self.assertEqual(out, "git-path")
        parent.assert_called_once()


class TestGrepWinGit(unittest.TestCase):
    def test_uses_pcre_flag_and_untranslated_regex(self):
        # untranslated: the macOS \\b -> [[:<:]] breaks Git for Windows' regex
        ok = SimpleNamespace(returncode=0, stdout="a.py:1:42\n", stderr="")
        with (
            tempfile.TemporaryDirectory() as d,
            mock.patch("python_agent_harness.tools.grep._git_root", return_value=d),
            mock.patch("python_agent_harness.tools.grep.subprocess.run", return_value=ok) as run,
        ):
            out = GrepWin().run({"regex": r"\bfoo\d+", "path": d}, _ctx())
        cmd = run.call_args.args[0]
        self.assertIn("-P", cmd)
        self.assertNotIn("-E", cmd)
        self.assertEqual(cmd[cmd.index("-e") + 1], r"\bfoo\d+")
        self.assertEqual(out, "a.py:1:42\n")

    def test_git_failure_falls_back(self):
        with (
            tempfile.TemporaryDirectory() as d,
            mock.patch("python_agent_harness.tools.grep._git_root", return_value=d),
            mock.patch(
                "python_agent_harness.tools.grep.subprocess.run",
                side_effect=OSError("git exploded"),
            ),
            mock.patch.object(GrepWin, "_fallback_rg_grep", return_value="fb") as fb,
        ):
            out = GrepWin().run({"regex": r"\d+", "path": d}, _ctx())
        self.assertEqual(out, "fb")
        self.assertEqual(fb.call_args.args[0], r"\d+")

    def test_rg_or_grep_used_when_available(self):
        from python_agent_harness.tools import grep_win
        from python_agent_harness.tools.grep import Grep

        with (
            mock.patch.object(grep_win.shutil, "which", return_value="/usr/bin/rg"),
            mock.patch.object(Grep, "_fallback_rg_grep", return_value="cli") as cli,
        ):
            out = GrepWin()._fallback_rg_grep("x", "/p", None, None)
        self.assertEqual(out, "cli")
        cli.assert_called_once()

    def test_python_fallback_when_no_cli(self):
        from python_agent_harness.tools import grep_win

        with (
            mock.patch.object(grep_win.shutil, "which", return_value=None),
            tempfile.TemporaryDirectory() as d,
        ):
            with open(os.path.join(d, "a.py"), "w") as f:
                f.write("foo 12\nbar\n")
            out = GrepWin()._fallback_rg_grep(r"\bfoo\s\d+", d, None, None)
        self.assertEqual(out, f"{_fwd(d, 'a.py')}:1:foo 12\n")


class TestPythonGrep(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.d = self._tmp.name
        files = {
            "a.py": "x\nhit one\ny\nz\nw\nhit two\n",
            "b.ts": "hit ts\n",
            "c.txt": "hit txt\n",
            ".hidden/h.py": "hit hidden\n",
            "sub/d.tsx": "hit tsx\n",
        }
        for rel, text in files.items():
            os.makedirs(os.path.dirname(os.path.join(self.d, rel)), exist_ok=True)
            with open(os.path.join(self.d, rel), "w", encoding="utf-8") as f:
                f.write(text)
        with open(os.path.join(self.d, "bin.dat"), "wb") as f:
            f.write(b"hit\0binary")

    def grep(self, regex: str, glob: str | None = None, context: int | None = None, path=None):
        from python_agent_harness.tools.grep_win import python_grep

        return python_grep(regex, path or self.d, glob, context)

    def test_matches_skip_hidden_and_binary(self):
        out = self.grep("hit")
        self.assertIn(f"{_fwd(self.d, 'a.py')}:2:hit one", out)
        self.assertIn(f"{_fwd(self.d, 'a.py')}:6:hit two", out)
        self.assertIn("c.txt:1:hit txt", out)
        self.assertNotIn("hidden", out)
        self.assertNotIn("bin.dat", out)

    def test_brace_glob(self):
        out = self.grep("hit", glob="*.{ts,tsx}")
        self.assertIn("b.ts:1:", out)
        self.assertIn("d.tsx:1:", out)
        self.assertNotIn("a.py", out)
        self.assertNotIn("c.txt", out)

    def test_context_and_separator(self):
        out = self.grep("hit", glob="*.py", context=1)
        a = _fwd(self.d, "a.py")
        self.assertEqual(
            out,
            f"{a}-1-x\n{a}:2:hit one\n{a}-3-y\n--\n{a}-5-w\n{a}:6:hit two\n",
        )

    def test_single_file_path(self):
        out = self.grep("ts", path=os.path.join(self.d, "b.ts"))
        self.assertEqual(out, f"{_fwd(self.d, 'b.ts')}:1:hit ts\n")

    def test_invalid_regex(self):
        self.assertIn("Error: invalid regex", self.grep("("))

    def test_no_match_is_empty(self):
        self.assertEqual(self.grep("nomatch-xyz"), "")

    def test_time_limit_reports_incomplete(self):
        from python_agent_harness.tools import grep_win

        with mock.patch.object(grep_win, "_TIME_LIMIT", 0.0):
            self.assertIn("results are incomplete", self.grep("hit"))

    def test_expand_braces(self):
        from python_agent_harness.tools.grep_win import _expand_braces

        self.assertEqual(_expand_braces("*.py"), ["*.py"])
        self.assertEqual(_expand_braces("*.{a,b}"), ["*.a", "*.b"])
        self.assertEqual(_expand_braces("{x,y}.{1,2}"), ["x.1", "x.2", "y.1", "y.2"])


class TestMsysPaths(unittest.TestCase):
    def _convert(self, path: str, is_win: bool = True) -> str:
        from python_agent_harness.io import paths

        with mock.patch.object(paths, "_IS_WIN", is_win):
            return paths.msys_to_native(path)

    def test_drive_paths_converted_on_windows(self):
        self.assertEqual(self._convert("/c/Users/x"), "C:/Users/x")
        self.assertEqual(self._convert("/d"), "D:/")
        self.assertEqual(self._convert("/c/"), "C:/")

    def test_other_paths_untouched(self):
        for p in ("/usr/bin", "/cc/x", "rel/c/x", "C:/x", "/tmp"):
            self.assertEqual(self._convert(p), p)

    def test_noop_off_windows(self):
        self.assertEqual(self._convert("/c/Users/x", is_win=False), "/c/Users/x")

    def test_resolve_path_uses_it(self):
        from python_agent_harness.io import paths
        from python_agent_harness.tools import base

        with (
            mock.patch.object(paths, "_IS_WIN", True),
            mock.patch.object(base.os.path, "realpath", side_effect=lambda p: p),
        ):
            # posixpath cannot see the drive; ntpath.join would drop /proj
            self.assertTrue(base.resolve_path("/c/src/a.py", "/proj").endswith("C:/src/a.py"))

    def test_attachment_resolution_uses_it(self):
        from python_agent_harness.io import attachments, paths

        with mock.patch.object(paths, "_IS_WIN", True):
            resolved = attachments._resolve_path("/c/img.png", "/proj")
        self.assertTrue(resolved.endswith("C:/img.png"), resolved)

    def test_diff_target_uses_it(self):
        from python_agent_harness.io import paths
        from python_agent_harness.tools import diffapply

        with mock.patch.object(paths, "_IS_WIN", True):
            target = diffapply._resolve_target("/c/src/a.py", "/proj", None)
        self.assertIn("C:/src/a.py", target)


class TestEditWinPatch(unittest.TestCase):
    DIFF = "--- a/f.txt\n+++ b/f.txt\n@@ -1,3 +1,3 @@\n line1\n-line2\n+lineTWO\n line3\n"

    def test_diff_mode_runs_gnu_patch_end_to_end(self):
        """Git Bash ships GNU patch; with it on PATH, diff mode uses the
        same backend as POSIX."""
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "f.txt")
            with open(path, "w") as f:
                f.write("line1\nline2\nline3\n")
            ctx = _ctx()
            result = EditWin().run({"path": path, "new_str": self.DIFF, "diff": True}, ctx)
            self.assertIn("Diff successfully applied", result)
            self.assertIn("Patch command options", result)
            with open(path) as f:
                self.assertEqual(f.read(), "line1\nlineTWO\nline3\n")

    def test_diff_mode_falls_back_to_python_applier_without_patch(self):
        """No `patch` on PATH -> the inherited pure-Python applier."""
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "f.txt")
            with open(path, "w") as f:
                f.write("line1\nline2\nline3\n")
            ctx = _ctx()
            # edit_win.shutil IS the shutil module, so this hides `patch`
            # from both the EditWin gate and the inherited Edit backend.
            with (
                mock.patch("python_agent_harness.tools.edit_win.shutil.which", return_value=None),
                mock.patch(
                    "python_agent_harness.tools.edit_mac.apply_unified_diff",
                    return_value=(True, "applied"),
                ) as applier,
            ):
                result = EditWin().run({"path": path, "new_str": self.DIFF, "diff": True}, ctx)
            self.assertIn("Diff successfully applied", result)
            self.assertIn("Python diff applier", result)
            applier.assert_called_once()

    def test_string_replace_inherited(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "f.txt")
            with open(path, "w") as f:
                f.write("hello world\n")
            result = EditWin().run({"path": path, "old_str": "hello", "new_str": "goodbye"}, _ctx())
            self.assertIn("Successfully replaced", result)
            with open(path) as f:
                self.assertEqual(f.read(), "goodbye world\n")


class TestRegistrySelection(unittest.TestCase):
    def _registry(self, platform: str):
        from python_agent_harness.tools import bash_win as bw
        from python_agent_harness.tools import default_registry

        # find_bash, not which(): which() breaks under a faked sys.platform
        patches = [mock.patch("python_agent_harness.tools.sys.platform", platform)]
        if platform == "win32":
            patches.append(mock.patch.object(bw, "find_bash", return_value="C:/Git/bin/bash.exe"))
        with contextlib.ExitStack() as stack:
            for p in patches:
                stack.enter_context(p)
            return default_registry()

    def test_win32_selects_win_variants(self):
        from python_agent_harness.tools.edit_win import EditWin
        from python_agent_harness.tools.glob_win import GlobWin
        from python_agent_harness.tools.grep_win import GrepWin

        reg = self._registry("win32")
        self.assertIsInstance(reg.get("Edit"), EditWin)
        self.assertIsInstance(reg.get("Glob"), GlobWin)
        self.assertIsInstance(reg.get("Grep"), GrepWin)

    def test_linux_selects_posix_variants(self):
        from python_agent_harness.tools.edit import Edit
        from python_agent_harness.tools.glob import GlobTool
        from python_agent_harness.tools.grep import Grep

        reg = self._registry("linux")
        self.assertIsInstance(reg.get("Edit"), Edit)
        self.assertNotIsInstance(reg.get("Edit"), EditWin)
        self.assertIsInstance(reg.get("Glob"), GlobTool)
        self.assertNotIsInstance(reg.get("Glob"), GlobWin)
        self.assertIsInstance(reg.get("Grep"), Grep)
        self.assertNotIsInstance(reg.get("Grep"), GrepWin)

    def test_macos_selects_mac_variants(self):
        from python_agent_harness.tools.edit_mac import EditMac
        from python_agent_harness.tools.glob_mac import GlobMac
        from python_agent_harness.tools.grep_mac import GrepMac

        reg = self._registry("darwin")
        self.assertIsInstance(reg.get("Edit"), EditMac)
        self.assertNotIsInstance(reg.get("Edit"), EditWin)
        self.assertIsInstance(reg.get("Glob"), GlobMac)
        self.assertNotIsInstance(reg.get("Glob"), GlobWin)
        self.assertIsInstance(reg.get("Grep"), GrepMac)
        self.assertNotIsInstance(reg.get("Grep"), GrepWin)


class TestWindowsPathArgRepair(unittest.TestCase):
    """A model writing a Windows path with single backslashes used to lose
    the call entirely ("Invalid \\escape") or, worse, have the path silently
    corrupted ("C:\\temp" -> "C:<TAB>emp").  Both are repaired before the
    tool runs; file *content* must never be touched.

    The repairs are Windows-gated, so these tests force the platform rather
    than depending on the host they run on."""

    def setUp(self):
        from python_agent_harness.core import tool_runner
        from python_agent_harness.io import paths

        patcher = mock.patch.object(tool_runner, "is_windows", return_value=True)
        patcher.start()
        self.addCleanup(patcher.stop)
        patcher = mock.patch.object(paths, "_IS_WIN", True)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_lone_backslashes_are_escaped_and_parsed(self):
        from python_agent_harness.core.tool_runner import _loads_lenient

        raw = '{"file_path": "C:' + "\\" + "Users" + "\\" + "me" + "\\" + 'a.txt"}'
        with self.assertRaises(json.JSONDecodeError):
            json.loads(raw)  # the failure being fixed
        self.assertEqual(_loads_lenient(raw), {"file_path": "C:\\Users\\me\\a.txt"})

    def test_valid_escapes_are_left_alone(self):
        from python_agent_harness.core.tool_runner import _loads_lenient

        raw = '{"content": "a\\nb\\tc", "file_path": "C:\\\\x\\\\y.txt"}'
        self.assertEqual(_loads_lenient(raw), json.loads(raw))

    def test_other_malformed_json_still_raises(self):
        from python_agent_harness.core.tool_runner import _loads_lenient

        with self.assertRaises(json.JSONDecodeError):
            _loads_lenient('{"file_path": "unterminated')

    def test_control_chars_in_path_are_restored(self):
        from python_agent_harness.io.paths import repair_path_escapes

        for seg in ("temp", "build", "new", "report", "foo"):
            with self.subTest(seg=seg):
                corrupted = json.loads('{"p": "C:' + "\\" + seg + '"}')["p"]
                self.assertNotEqual(corrupted, "C:\\" + seg)  # really corrupted
                self.assertEqual(repair_path_escapes(corrupted), "C:\\" + seg)

    def test_clean_path_is_unchanged(self):
        from python_agent_harness.io.paths import repair_path_escapes

        for path in ("C:/Users/me/a.txt", "C:\\Users\\me\\a.txt", "/tmp/a.txt", "a.txt"):
            with self.subTest(path=path):
                self.assertEqual(repair_path_escapes(path), path)

    def test_content_with_tabs_and_newlines_is_not_repaired(self):
        from python_agent_harness.core.tool_runner import _normalize_args

        args = _normalize_args({"path": ".", "filename": "a.py", "content": "x\t=\n1"})
        self.assertEqual(args["content"], "x\t=\n1")


class TestPosixBehaviourUnchanged(unittest.TestCase):
    """The Windows repairs must be inert off Windows: a POSIX filename may
    legally contain a tab or newline, and a lone backslash is a real
    character, so neither may be rewritten."""

    def test_repair_is_a_noop_off_windows(self):
        from python_agent_harness.io import paths

        with mock.patch.object(paths, "_IS_WIN", False):
            for path in ("/tmp/a\tb.txt", "/tmp/a\nb.txt", "/tmp/a\\b.txt", "C:\\temp"):
                with self.subTest(path=path):
                    self.assertEqual(paths.repair_path_escapes(path), path)

    def test_lenient_parse_does_not_second_guess_off_windows(self):
        from python_agent_harness.core import tool_runner

        raw = '{"file_path": "C:' + "\\" + 'Users"}'
        with (
            mock.patch.object(tool_runner, "is_windows", return_value=False),
            self.assertRaises(json.JSONDecodeError),
        ):
            tool_runner._loads_lenient(raw)

    def test_lenient_parse_repairs_on_windows(self):
        from python_agent_harness.core import tool_runner

        raw = '{"file_path": "C:' + "\\" + 'Users"}'
        with mock.patch.object(tool_runner, "is_windows", return_value=True):
            self.assertEqual(tool_runner._loads_lenient(raw), {"file_path": "C:\\Users"})

    def test_arg_normalization_is_a_noop_off_windows(self):
        from python_agent_harness.core import tool_runner

        cases = [
            ("Read", {"file_path": "a.txt"}),
            ("Edit", {"path": "a.txt", "old_str": "x", "new_str": "y"}),
            ("Write", {"path": "d", "filename": "a.txt", "content": "x"}),
        ]
        with mock.patch.object(tool_runner, "is_windows", return_value=False):
            for name, args in cases:
                with self.subTest(name=name, args=args):
                    self.assertEqual(tool_runner._normalize_args(args), args)


class TestLenientParseEdgeCases(unittest.TestCase):
    """Regressions found in review: "\\u" is only an escape with 4 hex digits."""

    def setUp(self):
        from python_agent_harness.core import tool_runner

        patcher = mock.patch.object(tool_runner, "is_windows", return_value=True)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.runner = tool_runner

    def test_lowercase_u_segments_are_repaired(self):
        """C:\\users and C:\\update are lone backslashes, not unicode escapes."""
        for seg in ("users", "update", "Users", "OAM", "data"):
            with self.subTest(seg=seg):
                raw = '{"file_path": "C:' + "\\" + seg + "\\" + 'a.txt"}'
                got = self.runner._loads_lenient(raw)["file_path"]
                self.assertEqual(got, "C:\\" + seg + "\\a.txt")

    def test_real_unicode_escape_is_preserved(self):
        raw = '{"file_path": "caf' + "\\" + 'u00e9.txt"}'
        self.assertEqual(self.runner._loads_lenient(raw)["file_path"], "caf\u00e9.txt")


if __name__ == "__main__":
    unittest.main()
