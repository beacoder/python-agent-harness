"""Application controller: the mediator between the model (``Session``)
and a ``View``.

``Controller`` owns the ``Session`` and exposes the state reads and
actions the presentation layer needs.  A view (the Rich TUI today, a
headless/CI view later) talks only to the controller — never to the
session directly — so the concrete view is swappable without touching
the model or the controller.

The controller also owns the run lifecycle: ``submit()`` parses
``@file`` references, builds the user message, bumps the run
generation, and spawns the worker thread that drives the agent loop.
A view calls ``submit(text)`` and then drives its own display loop on
the returned ``RunHandle`` (the worker thread).  This is what makes a
headless/CI view possible: it can submit runs and collect output
without the Rich TUI.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any

from ..core.agent import run_agent_loop
from ..core.models import Message, api_safe
from ..io.attachments import AttachmentError
from ..io.text_filter import strip_final_check
from ..llm.client import model_family
from ..session import config
from ..session.eventsink import EventSink
from ..session.hooks import RunStatus
from ..session.session import Session
from .message_builder import UserMessageBuilder
from .view import View


@dataclass
class RunHandle:
    """Handle to a running agent run, returned by ``Controller.submit``.

    ``worker`` is the daemon thread driving the agent loop; the view
    waits on it (``worker.is_alive()`` / ``worker.join()``) to know
    when the run finishes.  ``seq`` is the run's generation number
    (matches ``Controller.run_generation`` at submit time); a view can
    use it to detect staleness.  ``display_text`` is the user-facing
    text for the round (without image data).  ``errors`` are the
    ``@file`` validation failures the view should surface; ``warnings``
    are non-fatal notices (e.g. the active model cannot see the
    attached images).
    """

    worker: threading.Thread
    seq: int
    display_text: str
    errors: list[AttachmentError]
    warnings: list[str]


def final_answer_text(session: Any) -> str:
    """The run's final assistant answer, TUI-filtered.

    Scans the session history backwards for the last assistant message
    whose text survives the trailing [FINAL CHECK] filter (reasoning
    is never part of ``content``).  Models following the
    task-completion rules often end with a SEPARATE assistant message
    holding only the [FINAL CHECK] block, so a check-only message
    strips to empty and must be skipped in favor of the real answer
    before it.  Empty when no assistant message has visible text
    (e.g. the run errored out).

    The scan stops at THIS run's prompt -- the newest user message the
    harness did not inject itself (nudges, plan reminders and mid-run
    prompts are ``injected``; compaction re-adds the prompts as plain
    user messages, so the run's own prompt is still the newest one).
    History persists across runs (``serve``) and restored sessions
    (``--restore``), so without the boundary a run that was cancelled
    or died before answering reported the PREVIOUS run's answer as its
    own -- and defeated serve's "run produced no answer" check.
    """
    for msg in reversed(session.last_messages):
        role = getattr(msg, "role", None)
        if role == "user" and not getattr(msg, "injected", False):
            break
        if role != "assistant":
            continue
        text = strip_final_check(msg.text()).strip()
        if text:
            # api_safe: the answer is written to stdout (headless prints it
            # verbatim; --json and serve JSON-encode it), and a lone
            # surrogate from a restored non-UTF-8 session raised
            # UnicodeEncodeError there — headless died before writing the
            # result line, and serve's _write_line SWALLOWED it (it is a
            # ValueError), reporting success with an empty stream.
            return api_safe(text)
    return ""


class Controller:
    """Mediator between a ``Session`` (model) and a ``View``.

    Owns the session, wires its callbacks to the attached view, and
    exposes read-only state accessors plus the actions a view can
    trigger (mode/model/agent switching, compaction, cancellation, ...).
    """

    def __init__(self, session: Session) -> None:
        self._session = session
        # The conversation as the agent loop sees it, synced back from
        # ``session.last_messages`` after each run (which may have
        # compacted/salvaged it).  Owned here — not by a view — so any
        # view (TUI, headless) drives runs from the same history.
        self.conversation_history: list[Message] = []

    # ------------------------------------------------------------------
    # view wiring
    # ------------------------------------------------------------------
    def attach_view(self, view: View) -> None:
        """Point the session's callbacks at *view*'s methods.

        Swaps in a fresh per-run EventSink, cancelling the previous
        one so a straggler worker from an earlier run emits into
        nothing.  The view is responsible for any thread-safety its
        rendering requires.
        """
        self._cancel_event_sink()
        # Test doubles lack the sink and keep plain slots.
        if hasattr(self._session, "_event_sink"):
            self._session._event_sink = EventSink(
                on_delta=view.on_delta,
                on_reasoning_delta=view.on_reasoning_delta,
                notify_fn=view.on_notify,
                log_fn=view.on_log,
                confirm_fn=view.confirm,
                ask_fn=view.ask,
            )
        else:
            self._session.on_delta = view.on_delta
            self._session.on_reasoning_delta = view.on_reasoning_delta
            self._session.notify_fn = view.on_notify
            self._session.log_fn = view.on_log
            self._session.confirm_fn = view.confirm
            self._session.ask_fn = view.ask

    def detach_view(self) -> None:
        """Unwire the session's callbacks (no view attached).

        The counterpart of ``attach_view``, for a host that swaps views
        per run (``serve``): once a run's view is detached, a worker
        still unwinding from that run emits into nothing instead of
        into whichever view happens to be attached next — its events
        would otherwise be attributed to a different run.
        """
        self._cancel_event_sink()
        if hasattr(self._session, "_event_sink"):
            self._session._event_sink = EventSink()
        else:
            self._session.on_delta = None
            self._session.on_reasoning_delta = None
            self._session.notify_fn = None
            self._session.log_fn = None
            self._session.confirm_fn = None
            self._session.ask_fn = None

    def _cancel_event_sink(self) -> None:
        """Cancel the session's current sink (stragglers no-op)."""
        sink = getattr(self._session, "_event_sink", None)
        if sink is not None:
            sink.cancelled = True

    # ------------------------------------------------------------------
    # read-only state accessors
    # ------------------------------------------------------------------
    @property
    def model(self) -> str:
        return self._session.model

    @model.setter
    def model(self, value: str) -> None:
        self._session.model = value

    @property
    def model_profiles(self) -> dict[str, dict]:
        return self._session.model_profiles

    @model_profiles.setter
    def model_profiles(self, value: dict[str, dict]) -> None:
        self._session.model_profiles = value

    @property
    def llm_settings(self) -> dict:
        return self._session.llm_settings

    @property
    def client(self) -> Any:
        return self._session.client

    @property
    def project_dir(self) -> str:
        return self._session.project_dir

    @project_dir.setter
    def project_dir(self, value: str) -> None:
        self._session.project_dir = value

    @property
    def last_messages(self) -> list:
        return self._session.last_messages

    @last_messages.setter
    def last_messages(self, value: list) -> None:
        self._session.last_messages = value

    @property
    def todos(self) -> list[dict]:
        return self._session.todos

    @property
    def context_ratio(self) -> float | None:
        return self._session.context_ratio

    @property
    def plan_mode(self) -> Any:
        return self._session.plan_mode

    @property
    def store(self) -> Any:
        return self._session.store

    @property
    def system_prompt(self) -> str | None:
        return self._session.system_prompt

    @property
    def supports_image_input(self) -> bool:
        return self._session.supports_image_input

    @property
    def config_path(self) -> str | None:
        return self._session.config_path

    @property
    def configured_context_paths(self) -> config.PathsArg:
        return self._session._configured_context_paths

    @property
    def configured_agent_paths(self) -> config.PathsArg:
        return self._session._configured_agent_paths

    @property
    def configured_command_paths(self) -> config.PathsArg:
        return self._session._configured_command_paths

    @property
    def startup_warnings(self) -> list[str]:
        return self._session.startup_warnings

    @property
    def cancel_event(self) -> Any:
        return self._session.cancel_event

    @property
    def run_generation(self) -> int:
        return self._session.run_generation

    @run_generation.setter
    def run_generation(self, value: int) -> None:
        self._session.run_generation = value

    @property
    def save_error(self) -> str | None:
        return self._session._save_error

    @property
    def registry(self) -> Any:
        return self._session.registry

    @property
    def skill_dirs(self) -> list[str] | None:
        return self._session._skill_dirs

    @property
    def calibrator(self) -> Any:
        return self._session.calibrator

    # ------------------------------------------------------------------
    # actions
    # ------------------------------------------------------------------
    def switch_to_plan(self) -> None:
        self._session.switch_to_plan()

    def switch_to_build(self) -> None:
        self._session.switch_to_build()

    def switch_model(self, name: str) -> tuple[bool, str]:
        previous_model = self._session.model
        success, msg = self._session.switch_model(name)
        if success and model_family(self._session.model) != model_family(previous_model):
            # the next run starts from this history, not last_messages
            for m in self.conversation_history:
                m.reasoning = None
                m.reasoning_field = None
        return success, msg

    def switch_agent(self, name: str) -> tuple[bool, str]:
        return self._session.switch_agent(name)

    def compact_conversation(self) -> tuple[bool, str]:
        return self._session.compact_conversation()

    def summarize_conversation(self) -> str:
        return self._session.summarize_conversation()

    def cancel(self) -> None:
        self._session.cancel()

    def clear_todos(self) -> None:
        self._session.clear_todos()

    def clear_conversation(self) -> None:
        """Reset the conversation to empty (a new run generation).

        Not a user-facing command: the /restore path replaces the
        current conversation this way before repointing the store at the
        restored session file.
        """
        self._session.clear_conversation()
        self.conversation_history = []

    def new_session(self) -> str | None:
        """Save the current session and start a fresh one; return the saved path."""
        saved = self._session.reset_conversation()
        self.conversation_history = []
        return saved

    # ------------------------------------------------------------------
    # run lifecycle
    # ------------------------------------------------------------------
    def submit(
        self,
        text: str | Message,
        system: str | None = None,
        restore: Any = None,
        max_rounds: int | None = None,
        timeout: float | None = None,
    ) -> RunHandle | None:
        """Start an agent run in a worker thread; return its handle.

        TEXT may be a plain string (parsed for ``@file`` references
        here) or a pre-built Message (slash commands that already
        parsed their kickoff's ``@file`` references pass the Message
        directly).  SYSTEM overrides the session's system prompt for
        this run only.  RESTORE (if given) runs when the run finishes
        — used by slash commands to put back state they borrowed
        (e.g. project_dir).  MAX_ROUNDS (when given) opts this
        unattended run into a round budget; TIMEOUT sets a wall-clock
        limit — both default to the interactive behavior (unbounded),
        and both apply to the top-level loop only.

        Returns None when the text was only failed ``@file``
        references with nothing else to send (the view surfaces the
        validation errors from the handle).
        """
        user_msg, display_text, errors, warnings = self._build_user_message(text)
        if user_msg is None:
            return None
        # A new top-level run starts here: drop any todo list left over
        # from a previous run so a finished task's todos don't stay
        # pinned into the next task.
        self.clear_todos()
        # Invalidate any worker still
        # unwinding from a previous run — from this point on it is stale
        # and must never touch shared state.  Bump before clearing the
        # event so there is no instant where an old worker sees "not
        # cancelled".
        self._session.run_generation += 1
        self._session.cancel_event.clear()
        seq = self._session.run_generation
        # Fresh usage accounting for this run (the previous run's totals
        # were already emitted on its result line): a fresh dict, not a
        # clear(), so a late sub-agent still writing into the old dict
        # cannot pollute this run's numbers.
        self._session.usage_totals = {
            "input": 0,
            "output": 0,
            "rounds": 0,
            "_lock": threading.Lock(),
        }
        worker = threading.Thread(
            target=self._run_worker,
            args=(user_msg, seq, system, restore, max_rounds, timeout),
            daemon=True,
        )
        worker.start()
        return RunHandle(
            worker=worker,
            seq=seq,
            display_text=display_text,
            errors=errors,
            warnings=warnings,
        )

    def _build_user_message(
        self, text: str | Message
    ) -> tuple[Message | None, str, list[AttachmentError], list[str]]:
        """Build the user message for a run from raw input.

        Thin adapter over ``UserMessageBuilder``: ``submit`` destructures
        the result into the ``RunHandle`` fields, so the tuple shape is
        kept locally while the construction logic itself (attachment
        parsing, multimodal part assembly, image warnings) lives in
        ``message_builder.py`` where it is testable without a session.
        """
        builder = UserMessageBuilder(
            project_dir=str(self.project_dir),
            model=self.model,
            supports_image_input=self.supports_image_input,
        )
        built = builder.build(text)
        return built.message, built.display_text, built.errors, built.warnings

    def _run_worker(
        self,
        user_msg: Message,
        seq: int,
        system: str | None = None,
        restore: Any = None,
        max_rounds: int | None = None,
        timeout: float | None = None,
    ) -> None:
        """Worker-thread body of a submitted run: drive the agent loop.

        Only the current run (``seq == run_generation``) may update
        shared state: a stale worker (a newer run started) must not
        clobber the next run.  A cancelled run with no successor is
        still current, so it adopts its salvaged partial history and
        the interrupted turn is not lost (the seq check is the
        staleness guard; the cancel event no longer blocks the
        adoption).
        """
        hooks = getattr(self._session, "hooks", None)  # test doubles may lack it
        answer: str | None = None
        crashed = False
        try:
            context = hooks.agent_start(user_msg.text()) if hooks is not None else None
            if isinstance(context, str) and context:  # hooks may be a replaced object
                # Injected BEFORE the user's message: the request stays
                # the last thing the model reads, and title generation /
                # compaction skip it like other harness-injected messages.
                self.conversation_history.append(
                    Message(
                        role="user", content=config.HOOK_CONTEXT_HEADER + context, injected=True
                    )
                )
            self.conversation_history.append(user_msg)
            answer = run_agent_loop(
                self._session,
                messages=list(self.conversation_history),
                top_level=True,
                system=system or self.system_prompt,
                budget_top_level=max_rounds is not None,
                max_rounds=max_rounds if max_rounds is not None else 60,
                timeout=timeout,
            )
            if seq == self._session.run_generation and self._session.last_messages:
                self.conversation_history = list(self._session.last_messages)
        except Exception as e:  # noqa: BLE001
            crashed = True
            if seq == self._session.run_generation:
                self._session.log(f"agent error: {e}")
        finally:
            # every run that started gets its end event (a superseded
            # one too -- the payload carries its own text).  agent_end
            # never raises and returns at once (its hooks run on their
            # own thread); answer/status are computed inside its
            # boundary, so run_finished/restore below always run
            if hooks is not None:
                hooks.agent_end(user_msg.text(), lambda: self._end_outcome(seq, answer, crashed))
            if seq == self._session.run_generation:
                # the run is done: the final assistant message is now
                # part of the conversation history, so the view can drop
                # its live stream buffer (otherwise the same text
                # renders twice — stream row + history row)
                self._session.notify("run_finished")
                if restore is not None:
                    restore()

    def _end_outcome(
        self, seq: int, raw: str | None, crashed: bool
    ) -> tuple[str | None, RunStatus]:
        """``(answer, status)`` for the agent.end hook."""
        status = self._run_status(seq, raw, crashed)
        return self._end_answer(seq, raw, status), status

    def _end_answer(self, seq: int, raw: str | None, status: RunStatus) -> str | None:
        """The ``answer`` for agent.end: what the user was shown.

        The loop's raw result can be only the [FINAL CHECK] block of a
        supervised run, so the current run's answer is extracted like
        headless/serve do.  An ``error``
        run reports its error text instead; a superseded run's history
        already belongs to the next run, so only its raw result (with
        the check block dropped) is available.
        """
        if status == "error":
            return raw
        if status == "superseded":
            if raw is None:
                return None
            return strip_final_check(raw).strip() or None
        return final_answer_text(self._session) or None

    def _run_status(self, seq: int, answer: str | None, crashed: bool) -> RunStatus:
        """How a run ended, for the agent.end hook (see ``hooks.RunStatus``).

        Derived here rather than from the loop's FSM state, which
        ``run_agent_loop`` does not expose: superseded beats cancelled
        (a newer run clears the cancel flag); an ``Error: ...`` result
        is how the loop reports a failed LLM request (and how the TUI
        recognizes failures).
        """
        if seq != self._session.run_generation:
            return "superseded"
        cancel_event = getattr(self._session, "cancel_event", None)
        if cancel_event is not None and cancel_event.is_set():
            return "cancelled"
        if crashed or (answer is not None and answer.startswith("Error:")):
            return "error"
        return "done"
