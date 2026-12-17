"""TUI input tests: SlashCompleter, Tab/Shift+Tab key bindings and
_read_multiline prompt handling."""

import os
import sys
import tempfile
import unittest
import unittest.mock as mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root

from tests.support import plan_cleanup  # noqa: F401,E402  (side-effect: auto-remove /tmp plan dirs)
from tests.support.tui_test_utils import make_tui


class TestTuiInput(unittest.TestCase):
    # ------------------------------------------------------------------
    # completer
    # ------------------------------------------------------------------
    def test_completer_slash_commands(self):
        from prompt_toolkit.document import Document

        from python_agent_harness.tui import SlashCompleter

        c = SlashCompleter(get_project_dir=lambda: "/tmp/fakeproj")
        completions = list(c.get_completions(Document(text="/ini", cursor_position=4), None))
        names = [x.text for x in completions]
        self.assertIn("/init", names)
        self.assertNotIn("/plan", names)
        completions = list(c.get_completions(Document(text="/", cursor_position=1), None))
        names = [x.text for x in completions]
        for cmd in ("/plan", "/build", "/init", "/review", "/exit"):
            self.assertIn(cmd, names)

    def test_completer_tilde_paths(self):
        """~/wor + Tab must complete to ~/workspace (the user's case),
        bare ~ completes to ~/, and mid-sentence ~-tokens complete too."""
        from prompt_toolkit.document import Document

        from python_agent_harness.tui import SlashCompleter

        # Create dirs in actual home so expanduser finds them
        home = os.path.expanduser("~")
        workspace_dir = os.path.join(home, "test_pah_workspace")
        workbench_dir = os.path.join(home, "test_pah_workbench")
        try:
            os.makedirs(workspace_dir, exist_ok=True)
            os.makedirs(workbench_dir, exist_ok=True)
            with mock.patch.dict(os.environ, {"HOME": home}):
                c = SlashCompleter(get_project_dir=lambda: "/tmp/fakeproj")
                completions = list(
                    c.get_completions(Document(text="~/test_pah_wor", cursor_position=13), None)
                )
                names = [x.text for x in completions]
                # Normalize path separators for cross-platform comparison
                names_normalized = [n.replace("\\", "/").lower() for n in names]
                self.assertTrue(any("kspace" in n for n in names_normalized))
                self.assertTrue(any("kbench" in n for n in names_normalized))
                # bare ~ -> the trailing slash only (home dir itself)
                completions = list(c.get_completions(Document(text="~", cursor_position=1), None))
                self.assertEqual([x.text for x in completions], ["/"])
                # mid-sentence token completes
                completions = list(
                    c.get_completions(Document(text="see ~/test_pah_wor", cursor_position=17), None)
                )
                names_normalized = [
                    n.replace("\\", "/").lower() for n in [x.text for x in completions]
                ]
                self.assertTrue(any("workspace" in n or "kspace" in n for n in names_normalized))
        finally:
            import shutil

            if os.path.exists(workspace_dir):
                shutil.rmtree(workspace_dir)
            if os.path.exists(workbench_dir):
                shutil.rmtree(workbench_dir)

    def test_completer_multiline_token(self):
        """A path on a continuation line completes too (multiline prompt)."""
        from prompt_toolkit.document import Document

        from python_agent_harness.tui import SlashCompleter

        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "docs"))
            c = SlashCompleter(get_project_dir=lambda: d)
            for text in ("explain this\ndoc", "explain this\n./doc", "/review x\ndoc"):
                names = [
                    x.text
                    for x in c.get_completions(Document(text=text, cursor_position=len(text)), None)
                ]
                self.assertEqual(names, ["s/"], text)

    def test_completer_restore_session_names(self):
        """``/restore <text>`` completes session names containing it, else paths."""
        from prompt_toolkit.document import Document

        from python_agent_harness.tui import SlashCompleter

        with (
            tempfile.TemporaryDirectory() as sessions,
            tempfile.TemporaryDirectory() as proj,
            mock.patch("python_agent_harness.io.persistence.session_dir", lambda: Path(sessions)),
        ):
            for i, name in enumerate(("proj_260101000000.md", "fix-bug_260102000000.md")):
                p = os.path.join(sessions, name)
                open(p, "w").close()
                os.utime(p, (1000 + i, 1000 + i))
            open(os.path.join(sessions, "notes.txt"), "w").close()
            os.makedirs(os.path.join(proj, "docs"))
            c = SlashCompleter(get_project_dir=lambda: proj)

            def completions(text: str):
                return list(c.get_completions(Document(text=text, cursor_position=len(text)), None))

            # empty arg: every session, newest first, replacing the arg
            got = completions("/restore ")
            self.assertEqual(
                [x.text for x in got], ["fix-bug_260102000000.md", "proj_260101000000.md"]
            )
            self.assertTrue(all(x.start_position == 0 for x in got))
            got = completions("/restore FIX")
            self.assertEqual([x.text for x in got], ["fix-bug_260102000000.md"])
            self.assertEqual(got[0].start_position, -3)
            # substring, not prefix; order stays newest first
            self.assertEqual([x.text for x in completions("/restore fix bug")], [got[0].text])
            self.assertEqual([x.text for x in completions("/restore BUG")], [got[0].text])
            self.assertEqual(
                [x.text for x in completions("/restore 2601")],
                ["fix-bug_260102000000.md", "proj_260101000000.md"],
            )
            # path-shaped / non-matching args fall back to path completion
            self.assertEqual([x.text for x in completions("/restore ./do")], ["cs/"])
            self.assertEqual([x.text for x in completions("/restore do")], ["cs/"])
            # other commands keep plain path completion
            self.assertEqual([x.text for x in completions("/review do")], ["cs/"])
            # dispatch lowercases the command and strips the argument
            self.assertEqual([x.text for x in completions("/RESTORE fix")], [got[0].text])
            self.assertEqual([x.text for x in completions("/restore  fix")], [got[0].text])
            # a session renamed mid-listing (title rename): no crash
            with mock.patch(
                "python_agent_harness.io.persistence.SessionPersistence.list_sessions",
                side_effect=FileNotFoundError,
            ):
                self.assertEqual([x.text for x in completions("/restore do")], ["cs/"])
            # a restore.md command file replaces the builtin: paths only
            with tempfile.TemporaryDirectory() as cmds:
                with open(os.path.join(cmds, "restore.md"), "w", encoding="utf-8") as fh:
                    fh.write("custom restore prompt\n")
                c2 = SlashCompleter(get_project_dir=lambda: proj, get_commands_dirs=lambda: cmds)
                text = "/restore "
                names = [
                    x.text
                    for x in c2.get_completions(
                        Document(text=text, cursor_position=len(text)), None
                    )
                ]
                self.assertEqual(names, ["docs/"])

    @unittest.skipUnless(os.sep == "\\", "MSYS drive paths are a Windows concept")
    def test_completer_msys_drive_path(self):
        """``/d/workspace`` (Git Bash spelling) completes like ``D:/workspace``."""
        from prompt_toolkit.document import Document

        from python_agent_harness.tui import SlashCompleter

        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "workspace", "proj"))
            drive, rest = os.path.splitdrive(os.path.realpath(d))
            msys = "/" + drive[0].lower() + rest.replace(os.sep, "/")
            c = SlashCompleter(get_project_dir=lambda: d)

            def texts(text: str) -> list[str]:
                return [
                    x.text
                    for x in c.get_completions(Document(text=text, cursor_position=len(text)), None)
                ]

            self.assertEqual(texts(msys + "/workspace"), ["/"])
            self.assertEqual(texts(msys + "/work"), ["space/"])
            self.assertIn("proj/", texts(msys + "/workspace/"))  # not the drive root

    def test_completer_plain_text_no_completion(self):
        """Prose and an empty prompt complete nothing."""
        from prompt_toolkit.document import Document

        from python_agent_harness.tui import SlashCompleter

        with tempfile.TemporaryDirectory() as d:
            open(os.path.join(d, "README.md"), "w").close()
            c = SlashCompleter(get_project_dir=lambda: d)
            for text in ("hello", "hello world", "fix the ", ""):
                completions = list(
                    c.get_completions(Document(text=text, cursor_position=len(text)), None)
                )
                self.assertEqual(completions, [], f"unexpected completions for {text!r}")

    def test_completer_bare_directory_name(self):
        """A bare name completes without a separator typed (bash-style)."""
        from prompt_toolkit.document import Document

        from python_agent_harness.tui import SlashCompleter

        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "docs", "sub"))
            open(os.path.join(d, "README.md"), "w").close()
            c = SlashCompleter(get_project_dir=lambda: d)

            def texts(text: str) -> list[str]:
                return [
                    x.text
                    for x in c.get_completions(Document(text=text, cursor_position=len(text)), None)
                ]

            self.assertEqual(texts("docs"), ["/"])  # completes the separator
            self.assertIn("sub/", texts("docs/"))  # then drills in
            self.assertEqual(texts("doc"), ["s/"])  # prefix: only the tail
            self.assertEqual(texts("REA"), ["DME.md"])  # files too

    def test_completer_relative_dir_resolves_against_project_not_cwd(self):
        """Relative tokens resolve against the project dir, not the cwd."""
        from prompt_toolkit.document import Document

        from python_agent_harness.tui import SlashCompleter

        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "only_in_project"))
            c = SlashCompleter(get_project_dir=lambda: d)
            self.assertNotEqual(os.path.realpath(d), os.path.realpath(os.getcwd()))
            names = [
                x.text
                for x in c.get_completions(Document(text="only_in_pro", cursor_position=11), None)
            ]
            self.assertEqual(names, ["ject/"])

    def test_completer_trailing_separator_lists_the_directory(self):
        """``docs/`` lists the directory instead of appending ``/`` again."""
        from prompt_toolkit.document import Document

        from python_agent_harness.tui import SlashCompleter

        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "docs", "sub"))
            open(os.path.join(d, "docs", "a.md"), "w").close()
            c = SlashCompleter(get_project_dir=lambda: d)
            for text in ("docs/", "./docs/", "/review docs/"):
                completions = list(
                    c.get_completions(Document(text=text, cursor_position=len(text)), None)
                )
                names = [x.text for x in completions]
                self.assertIn("a.md", names, text)
                self.assertIn("sub/", names, text)
                self.assertNotIn("/", names, f"a second separator was appended for {text!r}")

    @unittest.skipUnless(os.sep == "\\", "backslash is a separator only on Windows")
    def test_completer_windows_separator(self):
        """``docs\\`` behaves exactly like ``docs/`` (Windows)."""
        from prompt_toolkit.document import Document

        from python_agent_harness.tui import SlashCompleter

        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "docs"))
            open(os.path.join(d, "docs", "a.md"), "w").close()
            c = SlashCompleter(get_project_dir=lambda: d)
            names = [
                x.text for x in c.get_completions(Document(text="docs\\", cursor_position=5), None)
            ]
            self.assertIn("a.md", names)

    def test_completer_directories(self):
        from prompt_toolkit.document import Document

        from python_agent_harness.tui import SlashCompleter

        with tempfile.TemporaryDirectory() as d:
            os.mkdir(os.path.join(d, "alpha"))
            os.mkdir(os.path.join(d, "beta"))
            open(os.path.join(d, "file.txt"), "w").close()
            open(os.path.join(d, "alpha", "inner.py"), "w").close()
            c = SlashCompleter(get_project_dir=lambda: d)
            completions = list(c.get_completions(Document(text="/init ", cursor_position=6), None))
            names = [x.text for x in completions]
            self.assertIn("alpha/", names)  # directories get a trailing slash
            self.assertIn("beta/", names)
            self.assertIn("file.txt", names)  # files complete too (e.g. /explain)
            # partial dir prefix: only the suffix is inserted at the cursor
            completions = list(
                c.get_completions(Document(text="/init al", cursor_position=8), None)
            )
            self.assertEqual([x.text for x in completions], ["pha/"])
            # empty arg lists the project dir's own contents, not its siblings
            completions = list(c.get_completions(Document(text="/init ", cursor_position=6), None))
            self.assertIn("alpha/", [x.text for x in completions])
            # trailing slash drills into the subdirectory
            completions = list(
                c.get_completions(Document(text="/init alpha/", cursor_position=12), None)
            )
            self.assertIn("inner.py", [x.text for x in completions])

    def test_completer_absolute_path_fallback(self):
        """A /-token matching no slash command completes as an absolute
        path (and yields nothing when nothing matches)."""
        from prompt_toolkit.document import Document

        from python_agent_harness.tui import SlashCompleter

        c = SlashCompleter(get_project_dir=lambda: "/tmp/fakeproj")
        completions = list(
            c.get_completions(Document(text="/zzzz-no-such", cursor_position=13), None)
        )
        self.assertEqual(completions, [])

    def test_completer_at_is_ordinary_character(self):
        """@ no longer has special meaning: it completes as a plain path
        token (matching files that literally start with @), not as a
        file reference."""
        from prompt_toolkit.document import Document

        from python_agent_harness.tui import SlashCompleter

        with tempfile.TemporaryDirectory() as d:
            open(os.path.join(d, "screenshot.png"), "w").close()
            c = SlashCompleter(get_project_dir=lambda: d)
            # @scr matches no file (there is no file starting with @)
            completions = list(c.get_completions(Document(text="@scr", cursor_position=4), None))
            self.assertEqual(completions, [])
            # a plain token still completes as a path
            completions = list(c.get_completions(Document(text="scr", cursor_position=3), None))
            names = [x.text for x in completions]
            self.assertIn("eenshot.png", names)

    def test_completer_unlistable_directory_no_crash(self):
        """A path whose directory cannot be listed yields no completions
        instead of raising."""
        from prompt_toolkit.document import Document

        from python_agent_harness.tui import SlashCompleter

        c = SlashCompleter(get_project_dir=lambda: "/tmp/fakeproj")
        completions = list(
            c.get_completions(Document(text="/init /no/such/dir/", cursor_position=16), None)
        )
        self.assertEqual(completions, [])

    def test_tab_key_binding_completes(self):
        """Tab (c-i) must trigger completion end-to-end, and Shift+Tab
        must cycle backwards through the completion menu."""
        import asyncio

        from prompt_toolkit.history import FileHistory
        from prompt_toolkit.input import create_pipe_input
        from prompt_toolkit.output import DummyOutput

        from python_agent_harness.tui import SlashCompleter, _make_prompt_session

        async def run(text: str, keys: str) -> str:
            with tempfile.TemporaryDirectory() as d, create_pipe_input() as inp:
                c = SlashCompleter(get_project_dir=lambda: "/tmp/fakeproj")
                s = _make_prompt_session(
                    FileHistory(os.path.join(d, "hist")),
                    c,
                    input=inp,
                    output=DummyOutput(),
                )
                task = asyncio.ensure_future(s.prompt_async("> "))
                await asyncio.sleep(0.1)
                inp.send_text(text)
                await asyncio.sleep(0.2)
                inp.send_text(keys)
                await asyncio.sleep(0.3)
                inp.send_text("\x1b\r")
                return await asyncio.wait_for(task, 5)

        self.assertEqual(asyncio.run(run("/ini", "\t")), "/init")

    def test_tab_completes_a_directory_name_end_to_end(self):
        """Tab completes a bare directory name, and a second Tab drills in."""
        import asyncio

        from prompt_toolkit.history import FileHistory
        from prompt_toolkit.input import create_pipe_input
        from prompt_toolkit.output import DummyOutput

        from python_agent_harness.tui import SlashCompleter, _make_prompt_session

        async def run(proj: str, text: str, keys: str) -> str:
            with tempfile.TemporaryDirectory() as d, create_pipe_input() as inp:
                s = _make_prompt_session(
                    FileHistory(os.path.join(d, "hist")),
                    SlashCompleter(get_project_dir=lambda: proj),
                    input=inp,
                    output=DummyOutput(),
                )
                task = asyncio.ensure_future(s.prompt_async("> "))
                await asyncio.sleep(0.1)
                inp.send_text(text)
                await asyncio.sleep(0.2)
                inp.send_text(keys)
                await asyncio.sleep(0.3)
                inp.send_text("\x1b\r")
                return await asyncio.wait_for(task, 5)

        with tempfile.TemporaryDirectory() as proj:
            os.makedirs(os.path.join(proj, "docs"))
            open(os.path.join(proj, "docs", "a.md"), "w").close()
            self.assertEqual(asyncio.run(run(proj, "docs", "\t")), "docs/")
            self.assertEqual(asyncio.run(run(proj, "doc", "\t")), "docs/")
            # first Tab lists, second selects
            self.assertEqual(asyncio.run(run(proj, "docs/", "\t\t")), "docs/a.md")

    def test_tab_burst_input_completes(self):
        """Text and Tab arriving in a single input burst must still
        complete (regression: complete_while_typing's background task
        used to create the completion state first, so the Tab-triggered
        task bailed out without inserting)."""
        import asyncio

        from prompt_toolkit.history import FileHistory
        from prompt_toolkit.input import create_pipe_input
        from prompt_toolkit.output import DummyOutput

        from python_agent_harness.tui import SlashCompleter, _make_prompt_session

        async def run(burst: str) -> str:
            with tempfile.TemporaryDirectory() as d, create_pipe_input() as inp:
                c = SlashCompleter(get_project_dir=lambda: "/tmp/fakeproj")
                s = _make_prompt_session(
                    FileHistory(os.path.join(d, "hist")),
                    c,
                    input=inp,
                    output=DummyOutput(),
                )
                task = asyncio.ensure_future(s.prompt_async("> "))
                await asyncio.sleep(0.1)
                inp.send_text(burst)  # text + Tab in one chunk
                await asyncio.sleep(0.5)
                inp.send_text("\x1b\r")
                return await asyncio.wait_for(task, 5)

        self.assertEqual(asyncio.run(run("/ini\t")), "/init")

    def test_shift_tab_key_binding(self):
        """Shift+Tab (s-tab) must exist as a key binding handler."""
        from prompt_toolkit.key_binding.key_bindings import KeyBindings

        from python_agent_harness.tui import _make_key_bindings

        kb = _make_key_bindings()
        self.assertIsInstance(kb, KeyBindings)
        handlers = {b.keys: b.handler for b in kb.bindings}
        self.assertIn(("c-i",), handlers)  # Tab
        self.assertIn(("s-tab",), handlers)  # Shift+Tab

    # ------------------------------------------------------------------
    # key-binding handlers (Tab / Shift+Tab with an open completion menu)
    # ------------------------------------------------------------------
    def _kb_handlers(self):
        from python_agent_harness.tui import _make_key_bindings

        return {b.keys: b.handler for b in _make_key_bindings().bindings}

    def test_complete_handler_with_menu_cycles_forward(self):
        """Tab while a completion menu is open cycles to the next entry."""
        buffer = mock.Mock()
        buffer.complete_state = object()  # menu open
        self._kb_handlers()[("c-i",)](mock.Mock(current_buffer=buffer))
        buffer.complete_next.assert_called_once_with()
        buffer.start_completion.assert_not_called()

    def test_complete_handler_starts_menu(self):
        """Tab with no menu open starts completion with the common part."""
        buffer = mock.Mock()
        buffer.complete_state = None
        self._kb_handlers()[("c-i",)](mock.Mock(current_buffer=buffer))
        buffer.start_completion.assert_called_once_with(insert_common_part=True)

    def test_complete_backward_handler_cycles(self):
        """Shift+Tab while a menu is open cycles to the previous entry."""
        buffer = mock.Mock()
        buffer.complete_state = object()
        self._kb_handlers()[("s-tab",)](mock.Mock(current_buffer=buffer))
        buffer.complete_previous.assert_called_once_with()
        buffer.start_completion.assert_not_called()

    def test_complete_backward_handler_starts_menu(self):
        """Shift+Tab with no menu open starts completion selecting the first."""
        buffer = mock.Mock()
        buffer.complete_state = None
        self._kb_handlers()[("s-tab",)](mock.Mock(current_buffer=buffer))
        buffer.start_completion.assert_called_once_with(select_first=True)

    # ------------------------------------------------------------------
    # _read_multiline
    # ------------------------------------------------------------------
    def test_read_multiline_eof_quits(self):
        tui, _ = make_tui()
        with mock.patch.object(tui.prompt_session, "prompt", side_effect=EOFError):
            self.assertIsNone(tui._read_multiline())

    def test_read_multiline_interrupt_cancels_input(self):
        tui, buf = make_tui()
        with mock.patch.object(tui.prompt_session, "prompt", side_effect=KeyboardInterrupt):
            self.assertEqual(tui._read_multiline(), "")
        self.assertIn("input cancelled", buf.getvalue())

    def test_read_multiline_uses_styled_prompt(self):
        """The input prompt is a styled FormattedText carrying the short
        model name (no org prefix), not a bare '> '."""
        from prompt_toolkit.formatted_text import FormattedText

        tui, _ = make_tui()
        tui.session.model = "deepseek-ai/deepseek-flash-v4"
        with mock.patch.object(tui.prompt_session, "prompt", return_value="hello") as m:
            self.assertEqual(tui._read_multiline(), "hello")
        prompt = m.call_args.args[0]
        self.assertIsInstance(prompt, FormattedText)
        plain = "".join(text for _, text in prompt)
        self.assertIn("deepseek-flash-v4", plain)  # short model name
        self.assertNotIn("deepseek-ai/", plain)  # org prefix stripped
        self.assertTrue(plain.endswith("> "))

    def test_read_multiline_uses_styled_prompt_with_title(self):
        """When a session title is available, the input prompt shows the
        short model name plus the dimmed title in parentheses, truncated
        to 20 chars."""
        from prompt_toolkit.formatted_text import FormattedText

        tui, _ = make_tui()
        tui.session.model = "deepseek-ai/deepseek-flash-v4"
        tui.session.store.title = "A very long session title that exceeds twenty chars"
        with mock.patch.object(tui.prompt_session, "prompt", return_value="hello") as m:
            self.assertEqual(tui._read_multiline(), "hello")
        prompt = m.call_args.args[0]
        self.assertIsInstance(prompt, FormattedText)
        plain = "".join(text for _, text in prompt)
        self.assertIn("deepseek-flash-v4", plain)  # short model name
        self.assertNotIn("deepseek-ai/", plain)  # org prefix stripped
        # title present, truncated to 20 chars, wrapped in parens
        self.assertIn("(A very long session )", plain)
        self.assertNotIn("exceeds twenty chars", plain)
        self.assertTrue(plain.endswith("> "))
        # the title fragment is rendered dim
        styles = [style for style, _ in prompt]
        self.assertIn("dim", styles)


class TestPasteFallsBackToDefault(unittest.TestCase):
    """The custom BracketedPaste binding was removed along with the
    clipboard-image feature; pasting is handled by prompt_toolkit's
    default handler (inserts text with normalised line endings)."""

    def test_no_custom_bracketed_paste_binding(self):
        from prompt_toolkit.keys import Keys

        from python_agent_harness.tui import _make_key_bindings

        kb = _make_key_bindings()
        for b in kb.bindings:
            self.assertNotIn(Keys.BracketedPaste, b.keys)


if __name__ == "__main__":
    unittest.main()
