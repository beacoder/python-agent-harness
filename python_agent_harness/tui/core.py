"""Core TUI class — the coordinator that owns shared state, the main
event loop, and session callbacks.

Rendering, input, and slash commands are mixed in from their respective
modules; this module provides the glue (``__init__``, ``run``,
``_start_agent``, the display loops and the session callbacks).  The run
lifecycle itself lives in the controller (``Controller.submit``).
"""

from __future__ import annotations

import contextlib
import threading
import time
from collections.abc import Callable
from typing import Any

from prompt_toolkit.history import FileHistory
from rich.console import Console
from rich.live import Live
from rich.text import Text

from ..core.models import Message
from ..entry.controller import Controller
from ..entry.headless import error_display_text
from ..session import config
from ..session.session import Session
from .commands import CommandMixin
from .input import InputMixin, SlashCompleter, UiQuestion, _history_path, _make_prompt_session
from .mouse import MouseSession, apply_typed
from .render import RenderMixin, safe_markup
from .stdin_watch import CtrlCWatcher, needs_byte_watch

# Unexpected UI exceptions in a row (no successful input read in
# between) after which the main loop stops recovering and re-raises.
_MAX_CONSECUTIVE_UI_ERRORS = 3


def _last_prompt_index(messages: list[Message]) -> int:
    """Index of the last real user prompt (not injected, not the compact frame), else 0."""
    frame = config.COMPACT_HEADER.strip()
    for i in range(len(messages) - 1, -1, -1):
        m = messages[i]
        if m.role == "user" and not m.injected and not m.text().startswith(frame):
            return i
    return 0


class Tui(RenderMixin, InputMixin, CommandMixin):
    """Interactive Rich TUI for the agent harness.

    Layout: conversation panel + status bar + input line.  The agent loop
    runs in a worker thread; the main thread renders with rich Live and
    services interactive questions (Question tool, PlanExit confirmation).
    """

    def __init__(self, session: Session, console: Console | None = None) -> None:
        self._controller = Controller(session)
        self.console = console or Console()
        self.stream_text = ""
        self.reasoning_text = ""
        self.lock = threading.Lock()
        self.question: UiQuestion | None = None
        self.agent_running = False
        self.status = " idle"
        self._current_tool = ""
        self._hooks_active = 0
        self._status_before_hooks = ""
        self.run_seq = 0
        self._restore: Callable[[], None] | None = None
        # Index into ``session.last_messages`` where the current round
        # begins (0 = show everything); see _start_agent.
        self.round_start = 0
        # Text the user submitted for the current round, shown as a live
        # user row until it is mirrored into ``session.last_messages``
        # (which only happens once the first assistant response lands).
        self.round_user_text = ""
        self._data_event = threading.Event()
        self._history_cache: list[Any] | None = None
        self._history_dirty = True
        # Latest usage snapshot for the status bar's Hit: gauge.
        self.usage: dict | None = None
        # wall-clock start of each round (one per user run), for the dump's
        # separators
        self._round_times: list[float] = []
        self._run_start: float | None = None
        # Discovered agent profiles (name -> prompt file path) from the
        # bundled prompts/agents/ directory plus the configured one
        # (paths.agent_paths, configured names win), refreshed on each
        # /agent call so files added at runtime are picked up.
        self._discovered_agents: dict[str, str] = {}
        # Tool calls the user expanded by clicking their ▶ row
        self._expanded_tools: set[str] = set()
        # Last rendered frame, so a mouse click can be traced back to
        # the row it landed on.
        self._last_frame: Any = None
        # Mouse session of the run in progress (None outside a run): a
        # click has to ask the terminal where the panel is on screen.
        self._mouse: MouseSession | None = None
        # Set when Ctrl-C arrived as a byte on stdin (pty terminals).
        self._stdin_cancel = False
        # Text typed while the mouse reader owned the terminal during a
        # run: replayed into the next input prompt instead of dropped.
        self._typed_during_run = ""
        self.prompt_session = _make_prompt_session(
            FileHistory(_history_path(str(self._controller.project_dir))),
            SlashCompleter(
                lambda: str(self._controller.project_dir),
                lambda: self._controller.configured_command_paths,
            ),
        )

        self._controller.attach_view(self)

    # ------------------------------------------------------------------
    # session access
    # ------------------------------------------------------------------
    @property
    def session(self) -> Session:
        """The underlying session (owned by the controller).

        Kept for direct access; new code should prefer the controller.
        """
        return self._controller._session

    @property
    def conversation_history(self) -> list[Message]:
        """The conversation as the agent loop sees it (owned by the
        controller).  Kept as a property for backward compatibility;
        new code should use ``self._controller.conversation_history``.
        """
        return self._controller.conversation_history

    @conversation_history.setter
    def conversation_history(self, value: list[Message]) -> None:
        self._controller.conversation_history = value

    # ------------------------------------------------------------------
    # View protocol (wired to the session by Controller.attach_view)
    # ------------------------------------------------------------------
    def on_delta(self, text: str) -> None:
        self._on_delta(text)

    def on_reasoning_delta(self, text: str) -> None:
        self._on_reasoning_delta(text)

    def on_notify(self, kind: str, data: Any = None) -> None:
        self._on_notify(kind, data)

    def on_log(self, msg: str) -> None:
        self._on_log(msg)

    def confirm(self, prompt: str) -> bool:
        return self._ui_confirm(prompt)

    def ask(self, questions: list[dict]) -> str:
        return self._ui_ask(questions)

    # ------------------------------------------------------------------
    # session callbacks (called from the worker thread)
    # ------------------------------------------------------------------
    def _on_delta(self, text: str) -> None:
        with self.lock:
            self.stream_text += text
            # bound the buffer so every frame's tail-slicing is
            # constant-time, no matter how long the generation runs
            if len(self.stream_text) > 100_000:
                self.stream_text = self.stream_text[-100_000:]
        # wake the render loop immediately: streaming text pushes the
        # display without waiting for the next fixed tick
        self._data_event.set()

    def _on_reasoning_delta(self, text: str) -> None:
        # own buffer so the live row can render it dim, apart from the answer
        with self.lock:
            self.reasoning_text += text
            if len(self.reasoning_text) > 100_000:
                self.reasoning_text = self.reasoning_text[-100_000:]
        self._data_event.set()

    def _on_notify(self, kind: str, data: Any = None) -> None:
        if kind == "tool_start":
            # Tool execution is starting: clear the stale stream text (the
            # assistant message is committed to messages and will appear in
            # history once delivered) and show which tools are running.
            names = data if isinstance(data, list) else []
            label = ", ".join(names) if names else "tools"
            with self.lock:
                self.stream_text = ""
                self.reasoning_text = ""
                self._current_tool = label
                self.status = f" ⏳ {label}"
                self._history_dirty = True
        elif kind == "tool_calls":
            # Arguments for the round tool_start announced, for hosting
            # UIs: the TUI shows them on its own "▶ tool: name(args)" rows.
            # Handled explicitly so the else branch below does not replace
            # tool_start's " ⏳ <names>" status with a bare " running".
            pass
        elif kind == "tool_running":
            # Per-tool notification: update the current tool name shown
            # beside the spinner as each sync tool starts executing.
            name = data if isinstance(data, str) else ""
            with self.lock:
                self._current_tool = name
                status = f" ⏳ {name}" if name else " ⏳ tools"
                if self._hooks_active:
                    # a hook label is showing: update what it restores to,
                    # so the bar never falls back to a finished tool
                    self._status_before_hooks = status
                else:
                    self.status = status
        elif kind == "hook_running":
            # a hook started (label) / ended (None): show it beside the
            # spinner, then restore what was there.  Counted, because
            # parallel readonly rounds run tool.before hooks at once.
            with self.lock:
                if isinstance(data, str) and data:
                    if self._hooks_active == 0:
                        self._status_before_hooks = self.status
                    self._hooks_active += 1
                    self.status = f" ⏳ {data}"
                elif self._hooks_active > 0:
                    self._hooks_active -= 1
                    if self._hooks_active == 0:
                        self.status = self._status_before_hooks
        elif kind == "tools":
            # tool round finished: session.last_messages now contains the
            # tool-call + result rows — rebuild the cached history so
            # they show up live instead of after the run ends
            with self.lock:
                self._current_tool = ""
                self.status = " running tools"
                self._history_dirty = True
        elif kind == "compact":
            # the shrunk history invalidates round_start; restart the round at
            # the current prompt so earlier preserved prompts stay out of the
            # live panel (round times are kept: the prompts survive)
            with self.lock:
                self.status = " compacted"
                self.round_start = _last_prompt_index(self._controller.last_messages or [])
                self.round_user_text = ""
                self._history_dirty = True
        elif kind == "media_evicted":
            # older tool media was removed from the shared history, so the
            # recorded round start may now point past the current prompt
            with self.lock:
                self.round_start = _last_prompt_index(self._controller.last_messages or [])
                self._history_dirty = True
        elif kind == "retry":
            # A connection error mid-stream: the client discarded the
            # partial response and is retrying on a fresh connection —
            # drop the partial stream text so the restarted stream
            # doesn't duplicate it on screen.
            with self.lock:
                self.stream_text = ""
                self.reasoning_text = ""
                self.status = " connection lost — retrying"
        elif kind == "todos":
            # TodoWrite updated the task list: the cached history rows
            # (which include the Todos panel) must be rebuilt
            with self.lock:
                self._history_dirty = True
        elif kind == "error":
            with self.lock:
                # the detail (e.g. "Error: 429 no quota") replaces the old
                # bare "error" so the user sees WHAT failed (the red styling
                # comes from "error" in the text).  The shared helper also
                # unwraps a structured {"code", "message"} payload.
                detail = error_display_text(data) if data else ""
                self.status = f" {detail}" if detail else " error"
        elif kind == "save-error":
            with self.lock:
                self.status = " auto-save failed"
        elif kind == "usage":
            # Latest snapshot for the Hit: gauge; status untouched so the
            # spinner text survives.
            with self.lock:
                self.usage = data if isinstance(data, dict) else None
        elif kind == "run_done":
            with self.lock:
                self.status = " done"
                self._history_dirty = True
        elif kind == "run_finished":
            # the run is done: the final assistant message is now part
            # of the conversation history, so drop the live stream
            # buffer — otherwise the same text renders twice (stream
            # row + history row) and eats the visible-row budget
            with self.lock:
                self.stream_text = ""
                self.reasoning_text = ""
                self._history_dirty = True
        elif kind == "agent-switched":
            # /agent switched the profile: the status bar reads the
            # active agent from the session store on every frame, so
            # there is nothing to refresh -- but the kind must be
            # handled explicitly, or the else branch would replace the
            # idle status with a bare " running".
            pass
        else:
            with self.lock:
                self.status = " running"
        self._data_event.set()

    def _on_log(self, msg: str) -> None:
        with self.lock:
            self.status = f" {msg}"

    # ------------------------------------------------------------------
    # main loop
    # ------------------------------------------------------------------
    def run(self) -> None:
        self.console.print(self._banner())
        self.console.print()
        consecutive_errors = 0
        while True:
            try:
                if self.question is not None:
                    self._ask_question_blocking()
                    continue
                self.console.print(self._status_bar())
                self._flush()
                text = self._read_multiline()
                consecutive_errors = 0  # input works: the app is alive
                if text is None:
                    break
                if not text.strip():
                    continue
                if text.startswith("/"):
                    if self._handle_slash(text):
                        break
                    continue
                self._start_agent(text)
            except KeyboardInterrupt:
                # stray Ctrl-C outside input/execution: stay in the app
                self.console.print("[dim]cancelled — Ctrl-D or /exit to quit[/dim]")
            except Exception as e:  # noqa: BLE001 - the TUI must survive its own bugs
                consecutive_errors += 1
                if consecutive_errors >= _MAX_CONSECUTIVE_UI_ERRORS:
                    # The failure repeats without a single successful
                    # read in between (e.g. the terminal is gone after an
                    # SSH disconnect): recovering would spin forever at
                    # full CPU, so give up the way the app used to.
                    raise
                self._recover_from_ui_error(e)

    def _recover_from_ui_error(self, error: Exception) -> None:
        """Keep the app alive after an unexpected UI exception.

        Without this any rendering/command bug (e.g. a Rich MarkupError
        on unusual text) propagated out of ``run`` and closed the TUI.
        A run whose display loop died was already cancelled and released
        by ``_start_agent`` (``_abandon_run``); here the error is only
        reported, so an error in an unrelated command never cancels or
        restores anything.
        """
        self.agent_running = False
        with contextlib.suppress(Exception):  # never let the report itself crash
            self.console.print(
                Text(f"internal error: {type(error).__name__}: {error}", style="red")
            )
            self._flush()

    def _start_agent(
        self,
        text: str | Message,
        system: str | None = None,
        restore: Callable[[], None] | None = None,
    ) -> None:
        """Run the agent loop on TEXT in a worker thread.

        The run lifecycle (message building, run generation, worker
        thread) lives in the controller; this method only prepares the
        TUI's round state and drives the display loop on the returned
        worker thread.
        """
        handle = self._controller.submit(text, system=system, restore=restore)
        for warning in handle.warnings:
            self.console.print(f"[yellow]warning: {safe_markup(warning)}[/yellow]")
        self.stream_text = ""
        self.reasoning_text = ""
        self.status = " running"
        self._current_tool = ""
        # a fresh run swaps in zeroed totals: don't show the last run's hit
        self.usage = None
        # a superseded run's "hook ended" notifies are fenced off: never
        # let a stale count pin the status bar
        self._hooks_active = 0
        # Mark where this round begins in the shared history: the live
        # panel renders only from here on (the latest round), while the
        # end-of-run dump prints the full conversation.  Captured before
        # the run so it points just past the previous round's messages —
        # the new user message will be the first mirrored row.
        self.round_start = len(self._controller.last_messages or [])
        self.round_user_text = handle.display_text
        self._round_times.append(time.time())
        self._run_start = time.time()
        # keep the persisted metadata in sync so auto-save captures
        # the round timestamps (restore reads them back)
        self._controller.store.round_times = list(self._round_times)
        self._data_event.clear()
        self._history_dirty = True
        self.run_seq = handle.seq
        self._restore = restore
        self.agent_running = True
        worker = handle.worker
        cancelled = False
        try:
            if self.console.is_dumb_terminal:
                cancelled = self._run_dumb(worker)
            else:
                cancelled = self._run_live(worker)
        except KeyboardInterrupt:
            # Ctrl-C during execution: cancel the run, keep the app open.
            # The worker is a daemon and cancel-aware; don't join it — a
            # hung HTTP read may take a while, and the UI must return to
            # the input prompt immediately.
            cancelled = True
            self._abandon_run()
            self.console.print("\n[dim]execution cancelled — add more messages or /exit[/dim]")
            self._flush()
        except Exception:
            # The display loop itself failed (a rendering bug): the run's
            # output can no longer be shown, so cancel it the same way,
            # then let the main loop report the error and keep going.
            cancelled = True
            self._abandon_run()
            raise
        finally:
            self.agent_running = False
            if not cancelled:
                self.console.print()
                self._flush()

    def _collect_typed(self, text: str) -> None:
        """Keep text typed while the mouse reader owned the terminal.

        With mouse reporting on, the run owns stdin in cbreak mode, so
        keystrokes would otherwise be read by the mouse reader and lost.
        They are buffered here and offered as the next prompt's default
        instead (see ``InputMixin._read_multiline``).
        """
        self._typed_during_run = apply_typed(self._typed_during_run, text)

    def _start_ctrl_c_watch(self) -> CtrlCWatcher | None:
        """Cancel the run on a Ctrl-C *byte* where the console sends none.

        Under a pty (Git Bash / mintty) Ctrl-C is ``0x03`` on stdin rather
        than a console event, and nothing else reads stdin during a run.
        """
        if not needs_byte_watch():
            return None
        self._stdin_cancel = False
        watcher = CtrlCWatcher(self._cancel_from_stdin, self._collect_typed)
        watcher.start()
        return watcher

    def _cancel_from_stdin(self) -> None:
        self._stdin_cancel = True
        self._controller.cancel()

    def _pause_ctrl_c_watch(self, watcher: CtrlCWatcher | None) -> None:
        # None off the pty case (POSIX): nothing to fence, prompt_toolkit
        # owns stdin anyway
        if watcher is not None:
            watcher.pause()

    def _resume_ctrl_c_watch(self, watcher: CtrlCWatcher | None) -> None:
        if watcher is not None:
            watcher.resume()

    def _stop_ctrl_c_watch(self, watcher: CtrlCWatcher | None) -> bool:
        """Stop the reader; True when a Ctrl-C byte arrived during the run."""
        if watcher is not None:
            watcher.stop()
        cancelled, self._stdin_cancel = self._stdin_cancel, False
        if cancelled:
            self.console.print("\n[dim]execution cancelled — add more messages or /exit[/dim]")
            self._flush()
        return cancelled

    def _abandon_run(self) -> None:
        """Cancel the active run and release what it holds (UI side)."""
        self._controller.cancel()
        if self.question is not None:
            # a pending question wedges the worker in its wait: the
            # run is cancelled, so release it now — it must not be
            # re-prompted after the run is over
            self.question.answer = ""
            self.question.event.set()
            self.question = None
        if self._restore is not None:
            # release state the cancelled run borrowed (e.g. a slash
            # command's project dir) now: the worker may finish late
            # (stale) and its own finally must not touch it then
            self._restore()
            self._restore = None

    def _run_live(self, worker: threading.Thread) -> bool:
        """Live-based display (real terminal). Returns True if cancelled.

        Event-driven: the render loop blocks on `_data_event` and wakes
        the moment new stream text arrives, so the text pushes the
        scroll immediately instead of waiting for a fixed tick.  The
        short timeout keeps the spinner animating between data bursts.

        While the panel is live, terminal mouse reporting is on
        (``mouse.MouseSession``) so clicking a ``▶`` tool row expands or
        collapses it.  Reporting is switched off whenever the input
        prompt needs the terminal (a pending question) and always on the
        way out, so normal text selection and typing behave as usual
        outside a run.
        """
        mouse = MouseSession(
            self.console,
            self._on_mouse_click,
            on_text=self._collect_typed,
        )
        self._mouse = mouse
        watcher = self._start_ctrl_c_watch()
        with Live(
            self._render_frame(),
            console=self.console,
            refresh_per_second=30,
            screen=False,
        ) as live:
            mouse.enable()
            try:
                while worker.is_alive():
                    if self.question is not None:
                        live.stop()
                        # prompt_toolkit owns stdin here: mouse reports
                        # would land in the answer buffer as garbage, and
                        # the byte watcher would race it for keystrokes
                        # (a Ctrl-C typed to the prompt must cancel the
                        # input, not the run)
                        mouse.disable()
                        self._pause_ctrl_c_watch(watcher)
                        self._ask_question_blocking()
                        self._resume_ctrl_c_watch(watcher)
                        mouse.enable()
                        live.start()
                        continue
                    self._data_event.wait(timeout=0.1)
                    self._data_event.clear()
                    live.update(self._render_frame())
                    self._flush()
                live.update(self._render_frame())
                self._flush()
            finally:
                mouse.disable()
                cancelled = self._stop_ctrl_c_watch(watcher)
                self._mouse = None
        # run finished: the last Live frame stays on screen, but the
        # in-place redraws never reached the scrollback — print the
        # full conversation so the user can scroll back through it
        if cancelled:
            return True
        self._dump_conversation()
        return False

    def _run_dumb(self, worker: threading.Thread) -> bool:
        """Dumb-terminal fallback: print each frame as a normal line.

        rich's Live intentionally renders nothing on dumb terminals
        (TERM unset/"dumb"), so without this the status bar and spinner
        would never appear there.  Same event-driven wakeup as `_run_live`.
        """
        self.console.print(self._render_frame())
        self._flush()
        watcher = self._start_ctrl_c_watch()
        cancelled = False
        try:
            while worker.is_alive():
                if self.question is not None:
                    self._pause_ctrl_c_watch(watcher)
                    self._ask_question_blocking()
                    self._resume_ctrl_c_watch(watcher)
                    continue
                self._data_event.wait(timeout=0.1)
                self._data_event.clear()
                self.console.print(self._render_frame())
                self._flush()
            self.console.print(self._render_frame())
            self._flush()
        finally:
            cancelled = self._stop_ctrl_c_watch(watcher)
        if cancelled:
            return True
        self._dump_conversation()
        return False

    def _flush(self) -> None:
        """Force stdout through so Live frames render in real time.

        rich's Live does not flush after each refresh, and tty stdout is
        line-buffered — without this the status bar/spinner would sit in
        the stdio buffer and only appear once the run ends (or the 8KB
        buffer fills).
        """
        with contextlib.suppress(AttributeError, OSError):
            self.console.file.flush()

    def _run_agent(
        self,
        text: str | Message,
        seq: int,
        system: str | None = None,
        restore: Callable[[], None] | None = None,
    ) -> None:
        """Worker-thread body of a run (test-compat wrapper).

        The real implementation lives in ``Controller._run_worker``;
        this method keeps the old signature so existing tests that
        call it directly (or patch ``run_agent_loop`` in this module)
        keep working.  It reconstructs the user message and delegates.
        """
        user_msg = text if isinstance(text, Message) else Message(role="user", content=text)
        self._controller._run_worker(user_msg, seq, system, restore)
