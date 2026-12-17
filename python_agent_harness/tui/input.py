"""Input handling: SlashCompleter, UiQuestion, key bindings, and the
InputMixin that provides prompt reading and question blocking.
"""

from __future__ import annotations

import os
import re
import threading
from collections.abc import Callable, Iterable
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

from prompt_toolkit import PromptSession
from prompt_toolkit.completion import Completer, Completion
from prompt_toolkit.formatted_text import FormattedText
from prompt_toolkit.history import FileHistory
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.patch_stdout import patch_stdout
from rich.console import Console
from rich.text import Text

from ..io.paths import msys_to_native
from ..session import config
from ..session.config import PathsArg
from .render import sanitize_terminal

# "/" everywhere; "\" is a separator only on Windows (a filename char on POSIX)
_PATH_SEPARATORS = ("/", "\\") if os.sep == "\\" else ("/",)


def _ends_with_separator(text: str) -> bool:
    """True for a directory-shaped token (``docs/``, ``docs\\``, ``~/``)."""
    return text.endswith(_PATH_SEPARATORS)


def _last_token(text: str) -> str:
    """Whitespace-delimited token at the cursor (newlines count)."""
    return re.split(r"[ \t\n]", text)[-1] if text else ""


def _option_label(opt: Any) -> str:
    """Coerce a Question-tool option to its display label.

    Models occasionally send dicts ({"label": ..., "description": ...})
    despite the string-only schema; accept both so a non-string option
    can never crash the main render thread with rich's
    ``TypeError: Only str or Text can be appended to Text``.
    """
    if isinstance(opt, str):
        return opt
    if isinstance(opt, dict):
        label = opt.get("label", opt.get("name", opt.get("value")))
        if label is not None:
            return str(label)
        return repr(opt)
    return str(opt)


@contextmanager
def _safe_patch_stdout():
    """patch_stdout that degrades to a no-op when the terminal output
    cannot be created (e.g. headless CI without a console).

    ``patch_stdout`` fails in ``__enter__``: StdoutProxy reads
    ``app_session.output``, which triggers ``create_output`` and raises
    when no console is available.  We force output creation up front;
    if it fails, skip patching (the body's own exceptions still
    propagate normally).
    """
    try:
        from prompt_toolkit.application.current import get_app_session

        _ = get_app_session().output
    except Exception:
        yield
        return
    with patch_stdout():
        yield


if TYPE_CHECKING:
    from ..entry.controller import Controller

SLASH_COMMANDS = [
    "/plan",
    "/build",
    "/init",
    "/review",
    "/compact",
    "/summary",
    "/sessions",
    "/restore",
    "/new",
    "/model",
    "/agent",
    "/help",
    "/exit",
]
# NOTE: custom commands (/explain, ...) are NOT listed here: they are
# discovered from the prompts/commands/ directories at runtime, see
# _custom_slash_commands.


def _custom_slash_commands(commands_dirs: PathsArg = None) -> list[str]:
    from ..session.commands import load_custom_commands

    return sorted(f"/{c.name}" for c in load_custom_commands(commands_dirs))


def _history_path(project_dir: str | None = None) -> str:
    """Input-history file for a project directory.

    History is keyed by project, not by session: all sessions of the
    same project share one history file, so Up/Down recall carries
    over between sessions of that project. Without a project dir
    (tests, bare Tui construction) a shared fallback file is used.
    """
    d = config.SESSION_DIR / "python-agent-harness"
    d.mkdir(parents=True, exist_ok=True)
    if project_dir:
        name = os.path.basename(os.path.normpath(project_dir)) or "root"
        return str(d / f"input_history_{name}")
    return str(d / "input_history")


def _make_key_bindings() -> KeyBindings:
    """Esc+Enter (or Alt+Enter) submits; plain Enter inserts a newline.

    Tab triggers completion explicitly (first Tab inserts the common
    part / opens the menu, further Tabs cycle), Shift+Tab cycles
    backwards — prompt_toolkit's defaults don't reliably bind Tab in
    every mode/version.
    """
    kb = KeyBindings()

    @kb.add("escape", "enter")
    def _submit(event: Any) -> None:
        event.current_buffer.validate_and_handle()

    @kb.add("c-i")
    def _complete(event: Any) -> None:
        b = event.current_buffer
        if b.complete_state:
            b.complete_next()
        else:
            b.start_completion(insert_common_part=True)

    @kb.add("s-tab")
    def _complete_backward(event: Any) -> None:
        b = event.current_buffer
        if b.complete_state:
            b.complete_previous()
        else:
            b.start_completion(select_first=True)

    return kb


def _make_prompt_session(
    history: FileHistory,
    completer: Completer,
    **kwargs: Any,
) -> PromptSession:
    """Create the TUI's input session.

    ``complete_while_typing`` is off on purpose: it races with Tab's
    ``start_completion`` (a keystroke-triggered completion can create
    the completion state just before the Tab-triggered task runs, which
    then bails out without inserting the common part).  Tab must be the
    single, deterministic trigger.

    Without a real console (headless CI, redirected stdout),
    prompt_toolkit raises while creating the default output.  The
    fallback rebuilds the session with a no-op ``DummyOutput`` so the
    TUI can still be constructed; on a real terminal the first attempt
    succeeds and the fallback is never reached.
    """
    try:
        return PromptSession(
            history=history,
            key_bindings=_make_key_bindings(),
            completer=completer,
            complete_while_typing=False,
            multiline=True,
            enable_suspend=True,
            **kwargs,
        )
    except Exception:
        from prompt_toolkit.output import DummyOutput

        return PromptSession(
            history=history,
            key_bindings=_make_key_bindings(),
            completer=completer,
            complete_while_typing=False,
            multiline=True,
            enable_suspend=False,
            output=DummyOutput(),
            **kwargs,
        )


class SlashCompleter(Completer):
    """Tab-completion for the input line.

    - ``/cmd`` completes against the slash commands; a non-matching or
      absolute-looking ``/`` token completes as a path.
    - Any other non-empty token completes as a path (``docs``, ``~/wor``,
      ``docs/``, ``docs\\``), relative to the project dir, not the cwd.
    - ``/restore <arg>`` completes session file names (newest first),
      falling back to paths.
    - Directories get a trailing ``/``; a bare directory name completes to
      ``dir/`` (bash-style).  An empty token completes nothing.
    """

    def __init__(
        self,
        get_project_dir: Callable[[], str],
        get_commands_dirs: Callable[[], PathsArg] | None = None,
    ) -> None:
        self.get_project_dir = get_project_dir
        self.get_commands_dirs = get_commands_dirs or (lambda: None)

    def _slash_commands(self) -> list[str]:
        return sorted(set(SLASH_COMMANDS + _custom_slash_commands(self.get_commands_dirs())))

    def _complete_paths(self, arg: str) -> Iterable[Completion]:
        project = self.get_project_dir() or os.getcwd()
        # Git Bash spelling "/d/x" -> "D:/x" on Windows (as the tools do)
        expanded = msys_to_native(os.path.expanduser(arg))
        if not expanded:
            directory, prefix = project, ""
        elif _ends_with_separator(expanded):
            directory, prefix = self._absolute(expanded, project), ""
        else:
            base = self._absolute(expanded, project)
            if os.path.isdir(base):
                # bare dir name (or "~"): complete the separator itself
                yield Completion(text="/", start_position=0, display=arg + "/")
                return
            directory, prefix = os.path.dirname(base), os.path.basename(base)
        try:
            entries = sorted(os.listdir(directory or "."))
        except OSError:
            return
        for name in entries:
            if not name.startswith(prefix):
                continue
            suffix = name[len(prefix) :]
            if os.path.isdir(os.path.join(directory, name)):
                suffix += "/"
                display = name + "/"
            else:
                display = name
            # start_position=0: only the missing suffix is appended
            yield Completion(text=suffix, start_position=0, display=display)

    @staticmethod
    def _looks_like_path(arg: str) -> bool:
        """Whether ARG is a file path rather than a session name."""
        return arg.startswith(("~", ".")) or any(sep in arg for sep in _PATH_SEPARATORS)

    def _completes_sessions(self, cmd: str) -> bool:
        """Whether CMD is the builtin /restore (not overridden by restore.md)."""
        if cmd.lower() != "/restore":
            return False
        from ..session.commands import find_command

        try:
            return find_command("restore", self.get_commands_dirs()) is None
        except Exception:  # noqa: BLE001
            return True

    @staticmethod
    def _complete_sessions(arg: str) -> Iterable[Completion]:
        """Session file names (newest first) containing ARG, any case."""
        from ..io.persistence import SessionPersistence

        try:
            paths = SessionPersistence.list_sessions()
        except OSError:
            # file renamed/deleted mid-listing
            return
        query = arg.strip().lower()
        for path in paths:
            name = os.path.basename(path)
            # titles read dashes as spaces ("fix bugs" -> fix-bugs_<ts>.md)
            if query in name.lower() or query in name.lower().replace("-", " "):
                yield Completion(text=name, start_position=-len(arg), display=name)

    @staticmethod
    def _absolute(path: str, project: str) -> str:
        """PATH against PROJECT unless it is already absolute."""
        return path if os.path.isabs(path) else os.path.join(project, path)

    def get_completions(self, document: Any, complete_event: Any):
        text = document.text_before_cursor
        if text.startswith("/"):
            # a slash command only exists on the first line
            first_line = text.split("\n", 1)[0]
            if " " not in first_line:
                cmds = [c for c in self._slash_commands() if c.startswith(text)]
                for cmd in cmds:
                    yield Completion(cmd, start_position=-len(text))
                if cmds:
                    return
                # not a command: complete it as a path below
            elif "\n" not in text:
                cmd, arg = text.split(" ", 1)
                if self._completes_sessions(cmd) and not self._looks_like_path(arg.lstrip()):
                    sessions = list(self._complete_sessions(arg))
                    if sessions:
                        yield from sessions
                        return
                yield from self._complete_paths(arg)
                return
        token = _last_token(text)
        if token:
            yield from self._complete_paths(token)


class UiQuestion:
    def __init__(
        self,
        prompt: str,
        multiple: bool = False,
        options: list[str] | None = None,
        custom: bool = True,
        keys: list[str] | None = None,
    ) -> None:
        self.prompt = prompt
        self.multiple = multiple
        self.options = [_option_label(o) for o in (options or [])]
        self.custom = custom
        # keyed choices (e.g. y/n confirm) instead of the numbered list
        self.keys = keys or []
        self.answer: str | None = None
        self.event = threading.Event()


def _resolve_keyed_choice(answer: str, options: list[str], keys: list[str]) -> str:
    """Map bare keys in ANSWER to the matching option label.

    Comma-separated keys pick several options (multiple select);
    non-key tokens pass through unchanged as free-text answers.
    """
    if not options or not keys or not answer.strip():
        return answer
    resolved: list[str] = []
    for part in answer.split(","):
        part = part.strip()
        if part.lower() in keys:
            resolved.append(options[keys.index(part.lower())])
            continue
        resolved.append(part)
    return ", ".join(resolved)


def _resolve_numbered_choice(answer: str, options: list[str]) -> str:
    """Map bare numbers in ANSWER (1-based) to the matching option label.

    Comma-separated numbers pick several options (multiple select);
    non-numeric tokens pass through unchanged as free-text answers;
    out-of-range numbers are kept as typed.  Empty answers stay empty.
    """
    if not options or not answer.strip():
        return answer
    resolved: list[str] = []
    for part in answer.split(","):
        part = part.strip()
        if part.isascii() and part.isdigit():
            idx = int(part)
            if 1 <= idx <= len(options):
                resolved.append(options[idx - 1])
                continue
        resolved.append(part)
    return ", ".join(resolved)


class InputMixin:
    """Input handling methods for the TUI.

    Expects the host class to provide: ``_controller``, ``console``,
    ``question``, ``prompt_session``, ``_data_event``.
    """

    if TYPE_CHECKING:
        _controller: Controller
        console: Console
        question: UiQuestion | None
        prompt_session: PromptSession
        _data_event: threading.Event

        def _render_frame(self) -> Any: ...

        def _flush(self) -> None: ...

        def _on_log(self, msg: str) -> None: ...

    def _input_prompt(self) -> FormattedText:
        """Styled input prompt: short model name + caret.

        Shows the model actually in use (the part after the last '/',
        e.g. ``deepseek-ai/deepseek-flash-v4`` → ``deepseek-flash-v4``)
        so the active model stays visible while typing.
        """
        model = self._controller.model or ""
        short = model.rsplit("/", 1)[-1] if "/" in model else model
        title = getattr(self._controller.store, "title", None)
        if title:
            title = title.strip()
            if len(title) > 20:
                title = title[:20]
            return FormattedText(
                [
                    ("bold cyan", f"{short} " if short else ""),
                    ("dim", f"({title}) "),
                    ("ansibrightblack", "> "),
                ]
            )
        return FormattedText(
            [
                ("bold cyan", f"{short} " if short else ""),
                ("ansibrightblack", "> "),
            ]
        )

    def _read_multiline(self) -> str | None:
        default = self._pending_default()
        try:
            with _safe_patch_stdout():
                text = self.prompt_session.prompt(
                    self._input_prompt(), multiline=True, default=default
                )
        except EOFError:
            return None
        except KeyboardInterrupt:
            # Ctrl-C: cancel this input, stay in the app
            self.console.print("[dim]input cancelled[/dim]")
            return ""
        return text

    def _pending_default(self) -> str:
        """Text typed during the last run, consumed once.

        Line breaks typed during the run are kept between lines, but
        stripped at the ends: pressing Enter while waiting (to "wake"
        the terminal, or to submit) would otherwise seed the prompt
        with blank lines, and leading whitespace would hide a
        ``/command`` from the slash dispatcher.
        """
        typed = getattr(self, "_typed_during_run", "")
        if typed:
            self._typed_during_run = ""
        lines = typed.split("\n")
        while lines and not lines[0].strip():
            lines.pop(0)
        if lines and lines[0].lstrip().startswith("/"):
            lines[0] = lines[0].lstrip()
        typed = "\n".join(lines).rstrip("\n")
        return typed if typed.strip() else ""

    def _ask_question_blocking(self) -> None:
        """Answer the pending question on the main thread.

        Containment boundary for the whole method: the question text is
        model-controlled, and a render/resolve crash here would kill the
        TUI from the main thread — outside every tool-containment
        try/except in the worker (the worker only blocks on
        ``q.event.wait`` in ``_ask_sync``).  On any unexpected exception
        the question is answered with an error string (the blocked
        worker unblocks and the failure reaches the model as a tool
        result instead of wedging it forever), and the message goes to
        the status bar.
        """
        q = self.question
        if q is None:
            return
        try:
            answer = self._render_and_ask(q)
        except (EOFError, KeyboardInterrupt):
            raise
        except Exception as e:  # noqa: BLE001 - containment boundary
            self.question = None
            q.answer = f"Error: question render failed — {e}"
            q.event.set()
            self._data_event.set()
            self._on_log(f"error: question render failed — {e}")
            return
        q.answer = answer
        q.event.set()
        self.question = None
        self._data_event.set()  # re-render promptly after the answer

    def _render_and_ask(self, q: UiQuestion) -> str:
        """Render the question UI and read one answer (may raise)."""
        self.console.print(self._render_frame())
        self.console.print()
        self._flush()
        # prompt/options come from the model: coerce to str so a
        # non-string "question" field can never raise rich's
        # TypeError from Text.append / concatenation on the main thread
        # ... and strip terminal control sequences (see sanitize_terminal)
        prompt_text = sanitize_terminal(str(q.prompt))
        options = q.options or []
        keys = q.keys or []
        if keys and options and len(keys) == len(options):
            # keyed choices: type the key to pick
            self.console.print(Text(prompt_text))
            for key, opt in zip(keys, options, strict=True):
                line = Text(f"  {sanitize_terminal(str(key))}) ", style="cyan")
                line.append(sanitize_terminal(str(opt)))
                self.console.print(line)
            hint = "Enter keys, comma-separated" if q.multiple else "Enter a key"
            if q.custom:
                hint += ", or type your own answer"
            self.console.print(f"[dim]{hint}[/dim]")
            prompt = "> "
        elif options:
            self.console.print(Text(prompt_text))
            for i, opt in enumerate(options, 1):
                line = Text(f"  {i}) ", style="cyan")
                line.append(sanitize_terminal(str(opt)))
                self.console.print(line)
            hint = "Enter numbers, comma-separated" if q.multiple else "Enter a number"
            if q.custom:
                hint += ", or type your own answer"
            self.console.print(f"[dim]{hint}[/dim]")
            prompt = "> "
        else:
            prompt = prompt_text + " > "
        try:
            with _safe_patch_stdout():
                answer = self.prompt_session.prompt(prompt, multiline=False)
        except (EOFError, KeyboardInterrupt):
            answer = ""
        if keys:
            return _resolve_keyed_choice(answer, options, keys)
        return _resolve_numbered_choice(answer, options)

    def _ask_sync(self, q: UiQuestion) -> str:
        """Block the worker thread until the main thread answers.

        Cancel-aware: the wait polls the session cancel event, so a
        Ctrl-C outside the answer prompt (e.g. during the render loop)
        unblocks the worker immediately instead of wedging it until a
        question is answered.  A cancelled run returns an empty answer.
        """
        self.question = q
        cancel = self._controller.cancel_event
        while not q.event.wait(0.1):
            if cancel is not None and cancel.is_set():
                return ""
        return q.answer or ""

    def _ui_confirm(self, prompt: str) -> bool:
        """PlanExit confirmation: same look as the Question tool, but a
        y/n keyed choice list instead of numbers (two choices only)."""
        q = UiQuestion(
            prompt,
            options=list(config.PLAN_EXIT_OPTIONS),
            keys=["y", "n"],
            custom=False,
        )
        answer = self._ask_sync(q).strip().lower()
        # resolved answers arrive as the option label; legacy free-text
        # (y/yes/a/1/true) keeps working for muscle memory
        return answer == config.PLAN_EXIT_OPTIONS[0].lower() or answer in (
            "y",
            "yes",
            "a",
            "true",
            "1",
        )

    def _ui_ask(self, questions: list[dict]) -> str:
        lines = []
        for q in questions:
            prompt = q.get("question", "")
            options = q.get("options") or []
            multiple = bool(q.get("multiple"))
            custom = q.get("custom", True)
            ui_q = UiQuestion(
                prompt,
                multiple=multiple,
                options=list(options),
                custom=custom,
            )
            answer = self._ask_sync(ui_q)
            if multiple:
                answer = ", ".join(a.strip() for a in answer.split(",") if a.strip())
            lines.append(f'"{prompt}" = "{answer}"')
        return "\n".join(lines) if lines else "Unanswered"
