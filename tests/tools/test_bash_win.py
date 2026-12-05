"""Windows Bash tool and winproc tests; host-independent (the shell is
pinned and Windows APIs are mocked)."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root

import tests  # noqa: F401,E402  (side-effect: hermetic config, see tests/__init__.py)
from python_agent_harness.tools import bash_win as bw
from python_agent_harness.tools import winproc as wp
from python_agent_harness.tools.base import PendingToolResult, ToolContext


class FakeSession:
    def __init__(self, project_dir: str | None = None) -> None:
        self.project_dir = project_dir or tempfile.gettempdir()
        self._cancel = threading.Event()

    @property
    def cancel_event(self) -> threading.Event:
        return self._cancel


def _ctx(session: FakeSession | None = None) -> ToolContext:
    return ToolContext(session or FakeSession())


# the bash BashWin would really use (rejects the WSL stub on CI runners)
_REAL_BASH = wp.find_bash()
_NEEDS_BASH = unittest.skipUnless(
    _REAL_BASH is not None and not wp._is_wsl_launcher(_REAL_BASH),
    f"needs Git Bash; find_bash() found {_REAL_BASH!r} on this host",
)


def _win_tool(bash: str | None = _REAL_BASH) -> bw.BashWin:
    tool = bw.BashWin()
    tool._bash = bash
    tool._apply_shell_note()
    return tool


class TestRealBashPin(unittest.TestCase):
    """The run tests use the bash ``find_bash()`` resolves (never the
    WSL stub on GitHub's Windows runners)."""

    def test_resolved_bash_is_not_the_wsl_launcher(self):
        if _REAL_BASH is None:
            self.skipTest("no bash on this host")
        self.assertFalse(wp._is_wsl_launcher(_REAL_BASH))
        self.assertTrue(os.path.isabs(_REAL_BASH))

    def test_win_tool_defaults_to_the_resolved_bash(self):
        self.assertEqual(_win_tool()._bash, _REAL_BASH)


class TestFindBash(unittest.TestCase):
    def _which(self, table: dict[str, str | None]):
        return mock.patch.object(wp.shutil, "which", side_effect=lambda n: table.get(n))

    def test_bash_preferred_off_windows(self):
        with self._which({"bash": "/bin/bash"}), mock.patch.object(wp, "_IS_WIN", False):
            self.assertEqual(wp.find_bash(), "/bin/bash")

    def test_sh_when_bash_missing_off_windows(self):
        with self._which({"sh": "/bin/sh"}), mock.patch.object(wp, "_IS_WIN", False):
            self.assertEqual(wp.find_bash(), "/bin/sh")

    def test_none_off_windows(self):
        with self._which({}), mock.patch.object(wp, "_IS_WIN", False):
            self.assertIsNone(wp.find_bash())

    def test_windows_uses_git_bash_lookup(self):
        with (
            mock.patch.object(wp, "_IS_WIN", True),
            mock.patch.object(wp, "_git_bash", return_value=r"C:\Git\bin\bash.exe"),
        ):
            self.assertEqual(wp.find_bash(), r"C:\Git\bin\bash.exe")

    def test_windows_never_falls_back_to_powershell_or_cmd(self):
        """No Git Bash means no shell -- never a different one."""
        with (
            self._which(
                {
                    "pwsh": r"C:\Program Files\PowerShell\7\pwsh.exe",
                    "powershell": r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe",
                }
            ),
            mock.patch.object(wp, "_IS_WIN", True),
            mock.patch.object(wp, "_git_bash", return_value=None),
            mock.patch.dict(os.environ, {"COMSPEC": r"C:\Windows\system32\cmd.exe"}),
        ):
            self.assertIsNone(wp.find_bash())


class TestShellArgv(unittest.TestCase):
    def test_bash_argv(self):
        with mock.patch.object(wp, "find_bash", return_value="/bin/bash"):
            self.assertEqual(wp.shell_argv('echo "a b"'), ["/bin/bash", "-c", 'echo "a b"'])

    def test_none_without_bash(self):
        with mock.patch.object(wp, "find_bash", return_value=None):
            self.assertIsNone(wp.shell_argv("echo hi"))


class TestGitBashDetection(unittest.TestCase):
    """WSL's bash.exe must never be mistaken for Git Bash."""

    def setUp(self) -> None:
        env = {"SYSTEMROOT": r"C:\Windows", "ProgramFiles": r"C:\Program Files"}
        patcher = mock.patch.dict(os.environ, env)
        patcher.start()
        self.addCleanup(patcher.stop)
        for name in ("ProgramW6432", "ProgramFiles(x86)", "LOCALAPPDATA"):
            os.environ.pop(name, None)

    def test_wsl_launchers_detected(self):
        self.assertTrue(wp._is_wsl_launcher(r"C:\Windows\System32\bash.exe"))
        self.assertTrue(wp._is_wsl_launcher("c:/windows/system32/bash.exe"))
        self.assertTrue(
            wp._is_wsl_launcher(r"C:\Users\u\AppData\Local\Microsoft\WindowsApps\bash.exe")
        )
        self.assertFalse(wp._is_wsl_launcher(r"C:\Program Files\Git\bin\bash.exe"))
        self.assertFalse(wp._is_wsl_launcher("/usr/bin/bash"))

    def test_git_bash_on_path_accepted(self):
        git_bash = r"C:\Program Files\Git\bin\bash.exe"
        with mock.patch.object(wp.shutil, "which", side_effect=lambda n: git_bash):
            self.assertEqual(wp._git_bash(), git_bash)

    def test_wsl_on_path_rejected_and_git_bash_found_from_git_exe(self):
        expected = r"D:\Tools\Git\bin\bash.exe"
        which = {"bash": r"C:\Windows\System32\bash.exe", "git": r"D:\Tools\Git\cmd\git.exe"}
        with (
            mock.patch.object(wp.shutil, "which", side_effect=lambda n: which.get(n)),
            mock.patch.object(wp.os.path, "isfile", side_effect=lambda p: p == expected),
        ):
            self.assertEqual(wp._git_bash(), expected)

    def test_mingw64_git_exe_layout(self):
        expected = r"D:\Git\bin\bash.exe"
        which = {"git": r"D:\Git\mingw64\bin\git.exe"}
        with (
            mock.patch.object(wp.shutil, "which", side_effect=lambda n: which.get(n)),
            mock.patch.object(wp.os.path, "isfile", side_effect=lambda p: p == expected),
        ):
            self.assertEqual(wp._git_bash(), expected)

    def test_standard_install_root(self):
        expected = r"C:\Program Files\Git\bin\bash.exe"
        with (
            mock.patch.object(wp.shutil, "which", return_value=None),
            mock.patch.object(wp.os.path, "isfile", side_effect=lambda p: p == expected),
        ):
            self.assertEqual(wp._git_bash(), expected)

    def test_none_when_only_wsl(self):
        with (
            mock.patch.object(
                wp.shutil,
                "which",
                side_effect=lambda n: r"C:\Windows\System32\bash.exe" if n == "bash" else None,
            ),
            mock.patch.object(wp.os.path, "isfile", return_value=False),
        ):
            self.assertIsNone(wp._git_bash())


class TestOutputDecoder(unittest.TestCase):
    def test_utf8_passthrough_across_chunks(self):
        dec = wp.OutputDecoder("cp850")
        data = "héllo".encode()
        self.assertEqual(dec.decode(data[:2]) + dec.decode(data[2:], final=True), "héllo")

    def test_switches_to_console_codepage_on_invalid_utf8(self):
        dec = wp.OutputDecoder("cp850")
        self.assertEqual(dec.decode(b"ok "), "ok ")
        self.assertEqual(dec.decode("Größe".encode("cp850")), "Größe")
        # stays on the fallback for the rest of the stream
        self.assertEqual(dec.decode("é".encode("cp850"), final=True), "é")

    def test_split_utf8_prefix_kept_on_switch(self):
        dec = wp.OutputDecoder("latin-1")
        self.assertEqual(dec.decode(b"\xc3"), "")  # incomplete UTF-8, buffered
        self.assertEqual(dec.decode(b"\xff", final=True), "\xc3\xff")

    def test_no_fallback_replaces(self):
        dec = wp.OutputDecoder(None, use_console=False)
        self.assertEqual(dec.decode(b"a\xffb", final=True), "a\ufffdb")

    def test_one_shot(self):
        self.assertEqual(wp.decode_output("ä".encode("cp1252"), "cp1252"), "ä")
        self.assertEqual(wp.decode_output("ä".encode()), "ä")

    def test_no_console_codec_off_windows(self):
        if sys.platform != "win32":
            self.assertIsNone(wp.console_codec())


class TestProcessTree(unittest.TestCase):
    def _tree(self) -> wp.ProcessTree:
        with mock.patch.object(wp, "_create_job", return_value=None):
            return wp.ProcessTree(SimpleNamespace(pid=42, kill=mock.Mock()))  # type: ignore[arg-type]

    def test_kill_without_job_uses_forced_taskkill(self):
        tree = self._tree()
        with mock.patch.object(wp, "_taskkill") as tk:
            tree.kill()
        tk.assert_called_once_with(42, force=True)
        tree._proc.kill.assert_called_once_with()

    def test_kill_terminates_job_then_taskkill(self):
        tree = self._tree()
        tree._job = 99
        calls: list[str] = []
        with (
            mock.patch.object(wp, "_terminate_job", side_effect=lambda j: calls.append(f"job{j}")),
            mock.patch.object(wp, "_taskkill", side_effect=lambda p, force: calls.append("tk")),
        ):
            tree.kill()
        self.assertEqual(calls, ["job99", "tk"])

    def test_close_releases_job_once(self):
        tree = self._tree()
        tree._job = 99
        with mock.patch.object(wp, "_close_job") as close:
            tree.close()
            tree.close()
        close.assert_called_once_with(99)

    def test_interrupt_sends_ctrl_break(self):
        tree = self._tree()
        with mock.patch.object(wp, "_ctrl_break") as cb:
            tree.interrupt()
        cb.assert_called_once_with(42)

    def test_ctrl_break_noop_off_windows(self):
        with mock.patch.object(wp.signal, "CTRL_BREAK_EVENT", None, create=True):
            wp._ctrl_break(42)  # must not raise

    def test_ctrl_break_failure_swallowed(self):
        with (
            mock.patch.object(wp.signal, "CTRL_BREAK_EVENT", 1, create=True),
            mock.patch.object(wp.os, "kill", side_effect=OSError("no console")),
        ):
            wp._ctrl_break(42)

    def test_no_job_off_windows(self):
        if sys.platform != "win32":
            self.assertIsNone(wp._create_job(1))


class TestShellNotes(unittest.TestCase):
    def test_git_bash_keeps_posix_instructions(self):
        tool = _win_tool("C:/Git/bin/bash.exe")
        self.assertNotIn("Shell note", tool.instructions)
        self.assertIn("Git Bash", tool.description)

    def test_missing_git_bash_note(self):
        tool = _win_tool(None)  # no Git Bash resolved
        self.assertIn("Shell note", tool.instructions)
        self.assertIn("git-scm.com/download/win", tool.instructions)
        self.assertIn("not installed", tool.description)


class TestTaskkill(unittest.TestCase):
    def test_graceful_args(self):
        with mock.patch.object(wp.subprocess, "run") as run:
            wp._taskkill(42, force=False)
        self.assertEqual(run.call_args.args[0], ["taskkill", "/T", "/PID", "42"])

    def test_forced_args(self):
        with mock.patch.object(wp.subprocess, "run") as run:
            wp._taskkill(42, force=True)
        self.assertEqual(run.call_args.args[0], ["taskkill", "/F", "/T", "/PID", "42"])

    def test_failure_swallowed(self):
        with mock.patch.object(wp.subprocess, "run", side_effect=OSError("no taskkill")):
            wp._taskkill(42, force=True)  # must not raise

    def test_kill_tree_graceful_interrupts_then_kills(self):
        tree = mock.Mock()
        proc = SimpleNamespace(wait=mock.Mock(side_effect=subprocess.TimeoutExpired("x", 1)))
        bw._kill_tree_graceful(tree, proc)  # type: ignore[arg-type]
        self.assertEqual([c[0] for c in tree.method_calls], ["interrupt", "kill"])

    def test_kill_tree_graceful_kills_even_when_shell_exited(self):
        # a timed-out command must not leave background children behind
        tree = mock.Mock()
        proc = SimpleNamespace(wait=mock.Mock(return_value=0))
        bw._kill_tree_graceful(tree, proc)  # type: ignore[arg-type]
        self.assertEqual([c[0] for c in tree.method_calls], ["interrupt", "kill"])


class TestOutputCollector(unittest.TestCase):
    def _collector(self, data: bytes) -> bw._OutputCollector:
        stream = mock.Mock()
        stream.raw.read.side_effect = [data, b""]
        c = bw._OutputCollector(stream)
        c.start()
        self.assertTrue(c.wait(2))
        return c

    def test_small_output_verbatim(self):
        c = self._collector(b"hello\nworld\n")
        self.assertEqual(c.snapshot(), "hello\nworld\n")

    def test_large_output_truncated_head_and_tail(self):
        data = ("\n".join(str(i) for i in range(10000)) + "\n").encode()
        c = self._collector(data)
        out = c.snapshot()
        self.assertIn("[truncated", out)
        self.assertLess(len(out), bw._MAX_OUTPUT + 300)
        self.assertTrue(out.startswith("0\n1\n"))
        self.assertTrue(out.rstrip().endswith("9999"))

    def test_single_giant_line_bounded(self):
        c = self._collector(b"a" * 100000)
        out = c.snapshot()
        self.assertIn("[truncated", out)
        self.assertLess(len(out), bw._MAX_OUTPUT + 300)

    def test_pipe_error_sets_eof(self):
        stream = mock.Mock()
        stream.raw.read.side_effect = OSError("broken pipe")
        c = bw._OutputCollector(stream)
        c.start()
        self.assertTrue(c.wait(2))
        self.assertEqual(c.snapshot(), "")


class TestBashWinRun(unittest.TestCase):
    def test_cancel_preset_skips_spawn(self):
        sess = FakeSession()
        sess._cancel.set()
        result = _win_tool().run({"command": "sleep 30"}, _ctx(sess))
        self.assertEqual(result, "Error: Bash command cancelled.")

    def test_popen_gets_devnull_stdin_and_merged_stderr(self):
        fake = mock.Mock()
        fake.pid = 4242
        fake.stdout = mock.Mock()
        fake.stdout.raw.read.side_effect = [b"hi\n", b""]
        fake.poll.return_value = 0
        fake.wait.return_value = 0
        tool = _win_tool("C:/Git/bin/bash.exe")
        with mock.patch.object(bw.subprocess, "Popen", return_value=fake) as popen:
            result = tool.run({"command": "echo hi"}, _ctx())
        self.assertIsInstance(result, PendingToolResult)
        self.assertEqual(result.wait(), "hi\nExit code: 0")
        args = popen.call_args.args[0]
        self.assertEqual(args, ["C:/Git/bin/bash.exe", "-c", "echo hi"])
        kwargs = popen.call_args.kwargs
        self.assertIs(kwargs["stdin"], subprocess.DEVNULL)
        self.assertIs(kwargs["stdout"], subprocess.PIPE)
        self.assertIs(kwargs["stderr"], subprocess.STDOUT)

    def test_missing_git_bash_reports_install_hint_without_spawning(self):
        tool = _win_tool(None)  # no Git Bash resolved
        with mock.patch.object(bw.subprocess, "Popen") as popen:
            result = tool.run({"command": "echo hi"}, _ctx())
        popen.assert_not_called()
        self.assertIsInstance(result, str)
        self.assertIn("Git Bash not found", result)
        self.assertIn("PowerShell and cmd.exe are not supported", result)
        self.assertIn("git-scm.com/download/win", result)

    def test_popen_oserror_reported(self):
        with mock.patch.object(bw.subprocess, "Popen", side_effect=OSError("no shell")):
            result = _win_tool("C:/Git/bin/bash.exe").run({"command": "echo hi"}, _ctx())
        self.assertIn("Error:", result)

    @_NEEDS_BASH
    def test_nonzero_exit_code_reported(self):
        result = _win_tool().run({"command": "exit 3"}, _ctx())
        self.assertTrue(result.wait().endswith("Exit code: 3"))

    @_NEEDS_BASH
    def test_cancel_kills_tree_and_reports(self):
        with tempfile.TemporaryDirectory(prefix="pah-win-kill-") as d:
            pidfile = os.path.join(d, "pid")
            sess = FakeSession()
            real_kill = wp.ProcessTree.kill
            with mock.patch.object(
                wp.ProcessTree, "kill", autospec=True, side_effect=real_kill
            ) as tk:
                # forward slashes: bash would eat Windows backslashes
                cmd = f"echo $$ > '{pidfile.replace(os.sep, '/')}'; sleep 30"
                result = _win_tool().run({"command": cmd}, _ctx(sess))
                deadline = time.monotonic() + 3
                while not os.path.exists(pidfile) and time.monotonic() < deadline:
                    time.sleep(0.05)
                sess._cancel.set()
                self.assertIn("cancelled", result.wait())
            self.assertTrue(tk.called)

    @_NEEDS_BASH
    def test_silence_timeout_kills_gracefully(self):
        # _collect reads the timeout from bash_win's namespace; the
        # message comes from bash._timeout_message, which reads bash's.
        from python_agent_harness.tools import bash as bash_mod

        with (
            mock.patch.object(bw, "BASH_TIMEOUT_SILENCE", 1.2),
            mock.patch.object(bash_mod, "BASH_TIMEOUT_SILENCE", 1.2),
        ):
            result = _win_tool().run({"command": "sleep 30"}, _ctx())
            out = result.wait()
        self.assertIn("timed out", out)
        self.assertIn("no output for 1s", out)

    @_NEEDS_BASH
    def test_max_timeout_kills_gracefully(self):
        from python_agent_harness.tools import bash as bash_mod

        with (
            mock.patch.object(bw, "BASH_TIMEOUT_SILENCE", None),
            mock.patch.object(bw, "BASH_TIMEOUT_MAX", 0.5),
            mock.patch.object(bash_mod, "BASH_TIMEOUT_SILENCE", None),
            mock.patch.object(bash_mod, "BASH_TIMEOUT_MAX", 0.5),
        ):
            result = _win_tool().run({"command": "sleep 30"}, _ctx())
            out = result.wait()
        self.assertIn("timed out", out)
        self.assertIn("maximum", out)

    @_NEEDS_BASH
    def test_detached_child_holding_pipe_does_not_wedge(self):
        result = _win_tool().run({"command": "sleep 2 & echo done"}, _ctx())
        start = time.monotonic()
        out = result.wait()
        elapsed = time.monotonic() - start
        self.assertEqual(out, "done\nExit code: 0")
        self.assertLess(elapsed, 5)

    @_NEEDS_BASH
    def test_large_output_truncated_end_to_end(self):
        result = _win_tool().run({"command": "seq 1 10000"}, _ctx())
        out = result.wait()
        self.assertIn("[truncated", out)
        self.assertLess(len(out), bw._MAX_OUTPUT + 300)
        self.assertTrue(out.startswith("1\n2\n"))
        self.assertTrue(out.rstrip().endswith("Exit code: 0"))


class TestRegistrySelection(unittest.TestCase):
    def test_win32_selects_bashwin(self):
        from python_agent_harness.tools import default_registry

        # find_bash, not which(): which() breaks under a faked sys.platform
        with (
            mock.patch("python_agent_harness.tools.sys.platform", "win32"),
            mock.patch.object(bw, "find_bash", return_value="C:/Git/bin/bash.exe"),
        ):
            reg = default_registry()
        self.assertIsInstance(reg.get("Bash"), bw.BashWin)

    def test_win32_without_git_bash_still_selects_bashwin(self):
        """Missing Git Bash is a runtime error, not a silent tool swap."""
        from python_agent_harness.tools import default_registry

        with (
            mock.patch("python_agent_harness.tools.sys.platform", "win32"),
            mock.patch.object(bw, "find_bash", return_value=None),
        ):
            reg = default_registry()
        self.assertIsInstance(reg.get("Bash"), bw.BashWin)

    def test_linux_selects_posix_bash(self):
        from python_agent_harness.tools import default_registry
        from python_agent_harness.tools.bash import Bash

        with mock.patch("python_agent_harness.tools.sys.platform", "linux"):
            reg = default_registry()
        self.assertIsInstance(reg.get("Bash"), Bash)
        self.assertNotIsInstance(reg.get("Bash"), bw.BashWin)


if __name__ == "__main__":
    unittest.main()
