"""Agent execution as a finite state machine.

The run is driven by a small state machine with the harness's
completion supervision as an extension:

    WAIT -> TOOL -> TRET -> WAIT -> ...
      |  '-> ERRS        (API error)
      '-> SUPERVISE -> WAIT (nudge) | DONE
    cancelled at any point -> ABRT

- WAIT prepares the round (prompt injection, context accounting,
  compaction, sub-agent round budget) and fires the request; its
  transition predicates classify the response (error -> ERRS, tool
  calls -> TOOL, terminal -> SUPERVISE)
- a terminal response on an agentic top-level loop nudges the model
  back to work while nudge budget remains, reset on tool calls
- tool results are sanitized (None -> error placeholder, non-str -> str)
- tool-call batches never strand the machine: failures become error
  results
- tool execution mirrors gptel's `gptel--handle-tool-use': synchronous
  tools (Read, Edit, Glob, ...) run ONE AT A TIME in model-emitted
  order; asynchronous tools (Bash, Agent) return a ``PendingToolResult``
  and run concurrently in the background, their results awaited
  afterwards in original call order; interactive prompts stay serialized
- token calibration is updated from API-reported input tokens
- sessions are auto-saved after each response
- a cancelled run with no successor salvages its partial history
  (truncated to the last complete tool round) instead of losing it;
  a stale worker superseded by a newer run never touches shared state

Tool execution and context/compaction live in tool_runner.py and
context_manager.py (extracted, no logic changes); the FSM delegates
to them via ``_tool_runner`` / ``_context_manager``.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Protocol

from ..llm.client import LLMClient
from ..session import config
from ..tools.base import PendingToolResult, Registry
from .context_manager import ContextManager
from .models import Message, ToolCall, cache_hit_pct, display_args, ensure_unique_tool_call_ids
from .token_estimator import context_window_for, estimate_payload_tokens
from .tool_runner import (
    NIL_RESULT_PLACEHOLDER,  # noqa: F401  (re-exported for backward compat)
    ToolRunner,
    is_injected_media_message,
    sanitize_tool_result,  # noqa: F401  (tests import it from .agent)
)


def _deadline_message(timeout: float | None) -> str:
    """Result text for a wall-clock abort."""
    if timeout:
        return f"run exceeded the {timeout:g}s wall-clock limit"
    return "run exceeded its wall-clock limit"


class _SupervisorSession(Protocol):
    """The slice of an agent session the Supervisor reads."""

    alive: bool
    compacting: bool
    config_path: str | None


class _AgentSession(Protocol):
    """The slice of a Session the AgentLoop and its delegates access.

    Covers direct attribute reads/writes in agent.py, tool_runner.py,
    and context_manager.py.  Attributes accessed only via getattr/
    hasattr (hooks, take_diff, _skill_dirs) are intentionally omitted —
    those are already duck-typed.
    """

    alive: bool
    compacting: bool
    tools_enabled: bool
    stream: bool
    supports_image_input: bool
    reasoning_replay: bool
    reasoning_effort: str | None
    temperature: float
    max_tokens: int | None
    model: str
    context_ratio: float | None
    cancel_generation: int
    run_generation: int
    cancel_event: threading.Event
    last_messages: list
    pending_user_prompts: list[str]
    subagent_client: LLMClient
    subagent_temperature: float
    subagent_max_tokens: int | None
    subagent_reasoning_effort: str | None
    subagent_stream: bool
    subagent_supports_image_input: bool
    subagent_reasoning_replay: bool
    client: LLMClient
    calibrator: Any
    plan_mode: Any
    config_path: str | None
    registry: Registry

    def notify(self, kind: str, data: Any = None) -> None: ...
    def log(self, msg: str) -> None: ...
    def delta(self, text: str) -> None: ...
    def reasoning_delta(self, text: str) -> None: ...
    def tool_specs(self, exclude: tuple[str, ...] = ()) -> list: ...
    def execute_tool(
        self, name: str, args: dict[str, Any], call_id: str | None = None
    ) -> str | PendingToolResult: ...
    def auto_save(self, messages: list, system: str | None) -> None: ...
    def flush_auto_save(self, messages: list) -> None: ...
    def generate_session_title(self) -> None: ...
    def remember_user_text(self, messages: list) -> None: ...


class AgentLoop:
    """Runs one agent session as a finite state machine until terminal
    (main) or max rounds (sub-agent).

    ``run()`` drives the steps until a terminal state
    (DONE/ERRS/ABRT) records the result.  State-specific work lives in
    the ``_handle_*`` methods; routing between states lives in
    ``TRANSITIONS`` (predicates over ``self.info``), so adding a state
    or changing the flow never touches the driver.
    """

    def __init__(
        self,
        session: _AgentSession,
        messages: list[Message] | None = None,
        top_level: bool = True,
        system: str | None = None,
        max_rounds: int = 60,
        client: LLMClient | None = None,
        budget_top_level: bool = False,
        timeout: float | None = None,
    ) -> None:
        self.session = session
        self.messages: list[Message] = messages if messages is not None else []
        self.top_level = top_level
        # an explicit per-run client (a dedicated clone for this
        # sub-agent invocation, see Session.run_subagent) wins
        # over the session's shared sub-agent client
        self._client = client
        # fall back to the session's prompt so a run never loses it;
        # sub-agent loops use the session's SUB-AGENT prompt (their own),
        # never the parent's system prompt (which carries the parent's
        # context and task-completion rules)
        if system is not None:
            self.system = system
        else:
            attr = "system_prompt" if top_level else "subagent_system_prompt"
            self.system = getattr(session, attr, None)
        # max_rounds only bounds sub-agent loops: the main agent runs until
        # the model gives a terminal response or the user aborts it (Ctrl-C)
        self.max_rounds = max_rounds if not top_level else None
        if top_level and budget_top_level:
            # unattended (headless/CI) top-level runs may opt in to a
            # round budget: an interactive TUI run still runs until the
            # model finishes or the user aborts
            self.max_rounds = max_rounds
        self.timeout = timeout
        self.pending: list[ToolCall] = []
        self.error: str | None = None
        self.harness_injected: bool = False
        self.supervisor = Supervisor(session)
        self._tool_runner = ToolRunner(self)
        self._context_manager = ContextManager(self)
        self.state = self.WAIT
        self.info: dict[str, Any] = {}
        self.history: list[str] = []
        self.rounds = 0
        self._local = threading.local()
        self.terminal_text: str | None = None
        self.result: str | None = None
        # True right after an auto-compaction: the next WAIT must send
        # the request instead of compacting again.  Compaction keeps
        # every user prompt verbatim, so when the irreducible part (the
        # prompts, the system prompt, the tool specs) alone exceeds
        # CONTEXT_TRIGGER, re-checking the ratio would compact forever
        # -- one paid summary request per iteration.
        self._just_compacted = False
        # The context ratio measured right after a compaction that could
        # NOT bring it below the trigger (None otherwise).  While set,
        # compacting again only pays off once the conversation has grown
        # well past that floor; without it every tool round would be
        # compacted again -- doubling the requests and summarizing each
        # fresh tool result away before the model ever saw it.
        self._compaction_floor: float | None = None
        # Cancellation identity for this run: cancel() bumps the session
        # generation, so a stale worker from a cancelled run stays
        # cancelled even after the next run clears the shared event (and
        # must not touch shared state).  Captured at construction — the
        # worker thread starts right after, and a run superseded between
        # construction and start must not adopt the new generation.
        self._cancel_gen = session.cancel_generation
        # Run identity for this run: a newer top-level run bumps
        # `session.run_generation`, marking this worker stale —
        # superseded, so it must never touch shared state.  Distinct
        # from cancellation: a cancelled run with no successor still
        # owns the session and may salvage its partial history.
        self._run_gen = session.run_generation
        # Tag THIS thread (the one that will drive the loop — the run
        # worker, or a sub-agent's own thread) with the run it belongs
        # to, so the session can drop events from a superseded run
        # instead of attributing them to the current one.  A detached
        # sub-agent thread can outlive its run; see
        # `Session._emit_superseded`.  Suppressed for session doubles
        # that predate the hook.
        mark = getattr(session, "mark_emit_generation", None)
        if callable(mark):
            mark(self._run_gen)

    def _is_cancelled(self) -> bool:
        """Whether THIS run must stop (cancelled or superseded).
        The plain event is not enough: `_start_agent` clears it before
        every run, so a worker from a cancelled run that finishes late
        (e.g. after a long tool call) would otherwise see it cleared and
        clobber the new run's `session.last_messages`.  A superseded
        worker (a newer run bumped `run_generation`) is dead too: it
        must stop working and must not touch shared state.
        """
        return (
            self.session.cancel_event.is_set()
            or self.session.cancel_generation != self._cancel_gen
            or self.session.run_generation != self._run_gen
        )

    def _is_stale(self) -> bool:
        """Whether a newer top-level run owns the session.

        Distinct from cancelled: a cancelled run with no successor still
        owns the session and may salvage its partial history; a stale
        worker must never touch shared state (its partial history would
        clobber the new run's).
        """
        return self.session.run_generation != self._run_gen

    @property
    def _deadline(self) -> float | None:
        """This thread's wall-clock deadline (None = unbounded).

        Sub-agent loops run in their own threads; the thread-local keeps
        the parent's deadline from leaking into (or being cleared by)
        their bookkeeping, while sibling sub-agents under one session
        each read their own entry.
        """
        return getattr(self._local, "deadline", None)

    def _deadline_exceeded(self) -> bool:
        """Whether this thread's wall-clock budget has run out."""
        deadline = self._deadline
        return deadline is not None and time.monotonic() >= deadline

    def _check_budget_at_wait(self) -> bool:
        """WAIT-entry budget enforcement; True when a budget tripped.

        Sub-agent exhaustion keeps the historical soft path (``info[
        "budget"]`` -> DONE with a best-effort final answer).  An
        opted-in top-level budget (headless/CI) is a hard stop: it
        routes ERRS with an explicit error so the driving process gets
        a failed exit code instead of silently truncated work.
        """
        if self.max_rounds is not None and self.rounds >= self.max_rounds:
            if self.top_level:
                self.error = "Error: round budget exhausted before the run finished"
                self.info["error"] = self.error
                # The code is assigned HERE, where the outcome is known.
                # A driver reading the result line gets "budget" because
                # the budget check said so — not because a downstream
                # classifier matched words in this sentence, which would
                # silently degrade to "unknown" if it were reworded.
                self.session.notify("error", {"code": "budget", "message": self.error})
            else:
                self.info["budget"] = True
            return True
        if self._deadline_exceeded():
            self.error = f"Error: {_deadline_message(self.timeout)}"
            self.info["error"] = self.error
            self.session.notify("error", {"code": "timeout", "message": self.error})
            return True
        return False

    # ------------------------------------------------------------------
    # finite state machine
    #
    #   WAIT  -> ABRT (cancel) | DONE (budget) | WAIT (compaction)
    #         | ERRS (error) | TOOL (tool calls) | SUPERVISE (terminal)
    #   TOOL  -> ABRT (cancel) | TRET
    #   TRET  -> ABRT (cancel) | WAIT            (next round)
    #   SUPERVISE -> WAIT (nudge) | DONE         (harness extension:
    #              a terminal response would end the run, so it is
    #              intercepted here to nudge the model back to work)
    #
    # INIT and TYPE are intentionally absent: they only make sense in
    # an asynchronous machine (built before the request is realized,
    # with the response classified in a network callback).  The Python
    # driver is synchronous: the run starts directly in WAIT and WAIT's
    # handler classifies the response itself.
    #
    # Routing lives in TRANSITIONS: each entry is a (predicate, next)
    # pair evaluated in order over self.info, with True as the default.
    # Handlers only do state work and set info flags; they never route
    # themselves.  DONE/ERRS/ABRT are terminal: their handlers record
    # self.result and the driver stops.
    # ------------------------------------------------------------------
    WAIT = "WAIT"
    TOOL = "TOOL"
    TRET = "TRET"
    SUPERVISE = "SUPERVISE"
    DONE = "DONE"
    ERRS = "ERRS"
    ABRT = "ABRT"
    TERMINAL = frozenset({DONE, ERRS, ABRT})

    # -- transition predicates -------------------------------------------
    def _cancelled_p(self, info: dict[str, Any]) -> bool:
        return self._is_cancelled()

    def _error_p(self, info: dict[str, Any]) -> bool:
        return bool(info.get("error"))

    def _tool_use_p(self, info: dict[str, Any]) -> bool:
        return bool(info.get("tool_calls"))

    def _budget_exhausted_p(self, info: dict[str, Any]) -> bool:
        return bool(info.get("budget"))

    def _compacted_p(self, info: dict[str, Any]) -> bool:
        return bool(info.get("compacted"))

    def _nudged_p(self, info: dict[str, Any]) -> bool:
        return bool(info.get("nudged"))

    # -- transition table ------------------------------------------------
    TRANSITIONS = {
        WAIT: (
            (_budget_exhausted_p, DONE),
            (_cancelled_p, ABRT),
            (_compacted_p, WAIT),
            (_error_p, ERRS),
            (_tool_use_p, TOOL),
            (True, SUPERVISE),
        ),
        TOOL: ((_cancelled_p, ABRT), (True, TRET)),
        TRET: ((_cancelled_p, ABRT), (True, WAIT)),
        SUPERVISE: ((_nudged_p, WAIT), (True, DONE)),
    }

    # ------------------------------------------------------------------
    # context management
    # ------------------------------------------------------------------
    def _update_context_ratio(self) -> None:
        """Update the session's context ratio (see ContextManager)."""
        # the estimator functions are resolved here — in the agent
        # module namespace — so tests patching
        # python_agent_harness.core.token_estimator.estimate_payload_tokens keep
        # intercepting the call site
        self._context_manager.update_context_ratio(estimate_payload_tokens, context_window_for)

    def _need_compaction(self) -> bool:
        """Whether the context ratio is past the trigger (see ContextManager)."""
        return self._context_manager.need_compaction()

    # ------------------------------------------------------------------
    # prompt injection (plan/build mode)
    # ------------------------------------------------------------------
    def _inject_pending_prompts(self) -> None:
        if not self.top_level:
            if self.session.plan_mode.is_plan and not self.harness_injected:
                self.messages.insert(
                    len(self.messages),
                    Message(
                        role="user",
                        content=self.session.plan_mode.plan_reminder(),
                        injected=True,
                    ),
                )
                self.harness_injected = True
            return
        prompts = self.session.plan_mode.consume_prompts()
        prompts = prompts + list(self.session.pending_user_prompts)
        self.session.pending_user_prompts = []
        if not prompts:
            return
        # inject before the last user message when it is a plain request;
        # otherwise append (tool result last -> must not split call/result)
        insert_at = len(self.messages)
        if self.messages:
            last = self.messages[-1]
            if last.role == "user" and isinstance(last.content, str) and not last.tool_call_id:
                insert_at = len(self.messages) - 1
        for i, text in enumerate(prompts):
            self.messages.insert(insert_at + i, Message(role="user", content=text, injected=True))

    # ------------------------------------------------------------------
    # compaction
    # ------------------------------------------------------------------
    def compact(self) -> bool:
        """Compact the conversation; return True on success (see ContextManager)."""
        return self._context_manager.compact()

    # ------------------------------------------------------------------
    # tool execution
    # ------------------------------------------------------------------
    def _execute_tool_call(self, call: ToolCall) -> str | PendingToolResult:
        """Run one tool call (see ToolRunner.execute_tool_call)."""
        return self._tool_runner.execute_tool_call(call)

    def _deliver_tool_result(self, p: ToolCall, result: str) -> None:
        """Append one tool result message for call P (parent thread only).

        See ToolRunner.deliver_tool_result.  Kept on the loop (instead
        of being called directly on the runner) so subclass or test
        overrides of this method keep intercepting deliveries.
        """
        self._tool_runner.deliver_tool_result(p, result)

    def _run_tools(self, calls: list[ToolCall], results: dict[str, str]) -> None:
        """Run CALLS in model-emitted order, filling RESULTS.

        See ToolRunner.run_tools for the dispatch and cancel semantics.
        """
        self._tool_runner.run_tools(calls, results)

    def _execute_pending(self) -> None:
        """TOOL state: run the round's pending tool calls.

        See ToolRunner.execute_pending.
        """
        self._tool_runner.execute_pending()

    def _deliver_results(self) -> None:
        """TRET state: deliver the round's results to the conversation.

        See ToolRunner.deliver_results (results are appended in
        original tool-call order regardless of execution order).
        """
        self._tool_runner.deliver_results()

    def _run_tool_round(self) -> None:
        """Execute all pending tool calls (sync one at a time, async
        dispatched); deliver results.

        Convenience wrapper around the FSM's TOOL (execute) and TRET
        (deliver) handlers, kept for direct callers and tests; the
        machine itself runs the two steps through its handlers.
        """
        self._execute_pending()
        self._deliver_results()

    def _salvage_messages(self) -> list[Message]:
        """Longest valid prefix of ``self.messages`` for the shared history.

        See ToolRunner.salvage_messages (cuts a dangling tool round so
        no tool call is left unanswered in the shared history).
        """
        return self._tool_runner.salvage_messages()

    # ------------------------------------------------------------------
    # state machine driver
    # ------------------------------------------------------------------
    def run(self) -> str | None:
        """Drive the state machine to a terminal state.

        Returns the final assistant text (or None when cancelled, or
        the error text on failure) recorded by the terminal state's
        handler.
        """
        session = self.session
        if self.timeout is not None:
            # Wall-clock budget for THIS run's thread.  Thread-local on
            # purpose: sub-agent loops run in sibling threads and must
            # not inherit (or clear) the parent's deadline.
            self._local.deadline = time.monotonic() + self.timeout
        try:
            # Each step runs the current state's handler first (routing
            # needs the info flags the handler just set), then routes
            # via the transition table; the driver stops only once a
            # terminal state's handler has run and recorded the result.
            while True:
                handler = self.HANDLERS.get(self.state)
                if handler is not None:
                    handler(self)
                if self.state in self.TERMINAL:
                    break
                self.history.append(self.state)
                self.state = self._next_state()
        finally:
            # A stale worker (a newer run has started) must never touch
            # shared state, and a sub-agent must never overwrite the
            # parent's history.  A merely cancelled run still owns the
            # session, though: commit its partial history (truncated to
            # the last complete tool round) so the interrupted turn is
            # not lost — the next turn resumes from it instead of
            # re-asking.
            if not self._is_stale() and self.top_level:
                salvaged = self._salvage_messages()
                session.last_messages = list(salvaged)
                if self._is_cancelled():
                    # Persist the partial turn now: auto-save only runs
                    # after successful responses, so without this the
                    # interrupted turn would never reach the session
                    # file — the next turn's save would overwrite it
                    # without ever containing it.  flush bypasses the
                    # debounce so the partial turn is not lost.
                    session.flush_auto_save(salvaged)
                    # The title is generated on the first save, not
                    # only on clean completion — an interrupted session
                    # still gets a meaningful name (one-shot; no-op when
                    # already titled/pending).
                    session.generate_session_title()
                else:
                    # Machine finished: give the session a meaningful
                    # title from the first real user message (one-shot;
                    # no-op when the title already exists or generation
                    # is in flight)
                    session.generate_session_title()
                    # The per-round auto_save is debounced; flush at run
                    # end so the final state always reaches the file.
                    session.flush_auto_save(salvaged)
        return self.result

    def _next_state(self) -> str:
        """Next state per the transition table.

        Predicates are evaluated in order against ``self.info``; True
        is the default.  A state with no matching predicate is a
        programming error — surface it loudly instead of stalling.
        """
        for pred, nxt in self.TRANSITIONS[self.state]:
            if pred is True or pred(self, self.info):
                return nxt
        raise RuntimeError(f"agent FSM: no matching transition from state {self.state!r}")

    # ------------------------------------------------------------------
    # state handlers
    # ------------------------------------------------------------------
    def _handle_wait(self) -> None:
        """WAIT — prepare and fire a request.

        Resets the per-round info flags, enforces the sub-agent round
        budget (the run-top check), injects pending plan/build-mode
        prompts, updates the context ratio and compacts past the
        trigger, then sends the request.  The table routes the
        outcome: DONE on budget exhaustion, ABRT on cancel, WAIT again
        after compaction, ERRS on API error, TOOL on tool calls,
        SUPERVISE on a terminal response.
        """
        session = self.session
        self.info.clear()
        if self._check_budget_at_wait():
            return
        self.rounds += 1
        if self._is_cancelled():
            return
        self._inject_pending_prompts()
        if self.top_level:
            # sub-agents must not touch the shared context accounting:
            # their payload (fresh context) is structurally different,
            # so their ratio/usage would skew the parent's
            self._update_context_ratio()
            if self._need_compaction():
                ratio = session.context_ratio
                assert ratio is not None  # _need_compaction guarantees it
                floor = self._compaction_floor
                if self._just_compacted:
                    # Still above the trigger right after compacting:
                    # what is left is (mostly) irreducible.  Send the
                    # request -- it either fits, or fails with a
                    # context-length error (ERRS) instead of looping --
                    # and remember the floor so later rounds do not
                    # compact again for nothing.
                    self._compaction_floor = ratio
                    session.log(
                        f"context {ratio:.1%} still above the compaction "
                        "trigger after compacting; sending anyway"
                    )
                elif floor is not None and ratio <= floor + max(0.0, 1.0 - floor) / 2:
                    # Not yet grown by half the remaining headroom over
                    # the post-compaction floor (any growth at all once
                    # the floor is past the window): compacting now
                    # could only reclaim the latest rounds' output.
                    pass
                else:
                    session.log(f"compacting context {ratio:.1%}")
                    if self.compact():
                        self._just_compacted = True
                        self.info["compacted"] = True
                        return
                    # Compaction failed (empty summary, no reducible
                    # prompts, or an exception -- see ContextManager.
                    # compact): the history is unchanged, so without the
                    # floor the next round would see the same ratio and
                    # re-bill the summary request every round for nothing.
                    self._compaction_floor = ratio
            else:
                self._compaction_floor = None
            self._just_compacted = False

        def safe_delta(text: str) -> None:
            # session.delta() fences superseded runs and no-ops when
            # no view is attached.
            if not self._is_cancelled():
                session.delta(text)

        def safe_reasoning_delta(text: str) -> None:
            # own channel so the stored answer stays reasoning-free
            if not self._is_cancelled():
                session.reasoning_delta(text)

        try:
            # sub-agents are one-shot tasks: they must not see (or
            # call) parent-only tools — Agent (no nesting), Question
            # and PlanExit (interactive/handoff), TodoWrite (the
            # parent's own progress tracking) — filtered from the
            # specs before sending
            tools = session.tool_specs(
                exclude=config.SUBAGENT_EXCLUDED_TOOLS if not self.top_level else ()
            )
            # sub-agent runs use their own LLM when configured (a
            # per-invocation clone of session.subagent_client, mirroring
            # gptel-agent-harness-subagent-model); unset values inherit
            # the main agent's settings
            if self.top_level:
                client = session.client
                temperature = session.temperature
                max_tokens = session.max_tokens
                reasoning_effort = session.reasoning_effort
                stream = session.stream
                supports_image_input = session.supports_image_input
                reasoning_replay = session.reasoning_replay
            else:
                client = self._client or session.subagent_client
                temperature = session.subagent_temperature
                max_tokens = session.subagent_max_tokens
                reasoning_effort = session.subagent_reasoning_effort
                stream = session.subagent_stream
                supports_image_input = session.subagent_supports_image_input
                reasoning_replay = session.subagent_reasoning_replay
            assistant, usage = client.chat(
                self.messages,
                tools=tools if session.tools_enabled else None,
                system=self.system,
                temperature=temperature,
                max_tokens=max_tokens,
                reasoning_effort=reasoning_effort,
                stream=stream,
                supports_image_input=supports_image_input,
                reasoning_replay=reasoning_replay,
                # sub-agents must not stream into the parent's live
                # stream row — their text is private until returned
                on_delta=(safe_delta if self.top_level else None),
                on_reasoning_delta=(safe_reasoning_delta if self.top_level else None),
                # a connection error mid-stream discards the partial
                # output and retries on a fresh client: tell the TUI to
                # clear the partial text and show that the request is
                # being restarted
                on_retry=((lambda: session.notify("retry")) if self.top_level else None),
                # poll cancellation during retry backoff so Ctrl-C
                # aborts promptly instead of after the full sleep
                cancel_check=self._is_cancelled,
            )
        except Exception as e:  # noqa: BLE001 - API errors become ERRS
            if self._is_cancelled():
                return  # cancelled (Ctrl-C), not an error
            self.error = f"Error: {e}"
            self.info["error"] = self.error
            # the detail travels with the notification so the TUI can
            # show WHAT failed (e.g. "no quota") in the status bar
            # instead of a bare red "error"
            session.notify("error", self.error)
            return

        if self._is_cancelled():
            return  # response arrived after cancel: drop it

        # Usage accounting: every loop under this session (main and
        # sub-agents alike — sub-agent tokens spend the same API key)
        # adds its per-round usage; a run's driver reads the totals
        # when the run finishes.  Sessions without the attribute (test
        # doubles) skip silently.
        totals = getattr(session, "usage_totals", None)
        if isinstance(totals, dict):
            with totals.setdefault("_lock", threading.Lock()):
                totals["input"] = totals.get("input", 0) + usage.input_tokens
                totals["output"] = totals.get("output", 0) + usage.output_tokens
                totals["cached"] = totals.get("cached", 0) + usage.cached_tokens
                totals["rounds"] = totals.get("rounds", 0) + 1
                snapshot = {
                    "input": totals["input"],
                    "output": totals["output"],
                    "rounds": totals["rounds"],
                    "cached": totals["cached"],
                    "cache_hit_pct": cache_hit_pct(totals["cached"], totals["input"]),
                }
            # Publish the running total so a host can meter DURING the
            # run instead of only billing the terminal result line.
            # Without this a run that outlives its user's allowance
            # cannot be stopped until it finishes on its own — the host
            # can now cancel mid-run.  Emitted from the top-level loop
            # only (the snapshot already includes sub-agent tokens, so
            # per-sub-agent lines would add noise, not information).
            if self.top_level:
                session.notify("usage", snapshot)

        # always append, even when empty, to maintain role alternation:
        # a missing assistant message before a nudge creates consecutive
        # user messages, which some APIs reject with a 400 error.
        ensure_unique_tool_call_ids(assistant, self.messages)
        self.messages.append(assistant)
        if (
            (assistant.text().strip() or assistant.tool_calls)
            and not assistant.tool_calls
            and self.top_level
        ):
            session.last_messages = list(self.messages)

        if self.top_level:
            session.calibrator.update(usage.input_tokens)
            session.remember_user_text(self.messages)
            session.auto_save(self.messages, self.system)

        self.info["assistant"] = assistant
        self.info["usage"] = usage
        self.info["tool_calls"] = list(assistant.tool_calls) if assistant.tool_calls else None

    def _handle_tool(self) -> None:
        """TOOL — run the round's tools (see ``_execute_pending``); the
        table routes ABRT on cancel and TRET otherwise."""
        self.pending = list(self.info["tool_calls"])
        self.supervisor.reset_nudges()
        # Notify the TUI that tool execution starts: this clears the
        # stale stream text (which duplicates the now-committed
        # assistant message) so the display does not look frozen.
        # Mirror messages first so the history includes the assistant
        # message — without this the text would briefly vanish between
        # stream-clear and the first tool result delivery.
        if self.top_level:
            self.session.last_messages = list(self.messages)
            names = [tc.name for tc in self.pending]
            self.session.notify("tool_start", names)
            # Additive companion event: the same round, but with each
            # call's arguments so a hosting UI can show WHAT is about to
            # run ("Bash(command='ls -la')"), which bare names cannot
            # convey.  Kept separate from tool_start so the payload shape
            # of the documented protocol stays backward compatible.
            self.session.notify(
                "tool_calls",
                [{"name": tc.name, "args": display_args(tc.arguments)} for tc in self.pending],
            )
        self._execute_pending()

    def _handle_tret(self) -> None:
        """TRET — deliver the round's results into the conversation
        (see ``_deliver_results``); the table routes ABRT on cancel and
        WAIT (next round) otherwise."""
        self._deliver_results()

    def _handle_supervise(self) -> None:
        """SUPERVISE — completion supervision.

        A terminal response would otherwise end the run; this state
        nudges the model back to work while the nudge budget lasts
        (top-level agentic loops only).  The nudge flag routes WAIT,
        otherwise DONE."""
        self.terminal_text = self.info["assistant"].text()
        if self.supervisor.supervise(
            terminal=True,
            agentic=bool(self.session.tools_enabled),
            top_level=self.top_level,
            pending=bool(self.pending),
        ):
            self.messages.append(Message(role="user", content=config.NUDGE_MESSAGE, injected=True))
            self.info["nudged"] = True

    def _handle_done(self) -> None:
        """DONE — record the final answer.

        Precedence mirrors the machine's exit paths: an error beats the
        terminal text; the terminal response (from SUPERVISE) wins over
        the budget-exhaustion scan; a run that ended mid-tool-round
        with no text anywhere reports the exhaustion explicitly; a run
        that never produced anything (e.g. max_rounds=0) yields None.
        """
        if self.error:
            self.result = f"Error: {self.error or 'unknown error'}"
            return
        if self.terminal_text is not None:
            self.result = self.terminal_text
            return
        # round budget exhausted (sub-agents only): best-effort final
        # answer — the last real assistant text.  The final message at
        # exhaustion is a tool result or an empty-text tool-call round:
        # surfacing either as the "final answer" would feed raw tool
        # output (or "") to the parent, so scan backward for the last
        # actual text instead.
        for m in reversed(self.messages):
            if m.role == "assistant" and m.text().strip():
                self.result = m.text()
                return
        # skip the injected media follow-up: the round still ended on a
        # tool result, not on a user turn
        last = next(
            (m for m in reversed(self.messages) if not is_injected_media_message(m)),
            None,
        )
        if last is not None and last.role == "tool":
            self.result = (
                "Error: sub-agent round budget exhausted mid-tool-round; "
                "no final answer was produced"
            )
            return
        self.result = None

    def _handle_errs(self) -> None:
        """ERRS — API error terminal.

        ``self.error`` is already prefixed with "Error: " by the WAIT
        handler; surface it verbatim (the old loop's break path did the
        same — no second prefix)."""
        self.result = self.error or "Error: unknown error"

    def _handle_abrt(self) -> None:
        """ABRT — cancelled or superseded run: no result."""
        self.result = None

    # -- handler registry ------------------------------------------------
    HANDLERS = {
        WAIT: _handle_wait,
        TOOL: _handle_tool,
        TRET: _handle_tret,
        SUPERVISE: _handle_supervise,
        DONE: _handle_done,
        ERRS: _handle_errs,
        ABRT: _handle_abrt,
    }


def run_agent_loop(
    session: _AgentSession,
    messages: list[Message],
    top_level: bool = True,
    system: str | None = None,
    max_rounds: int = 60,
    client: LLMClient | None = None,
    budget_top_level: bool = False,
    timeout: float | None = None,
) -> str | None:
    """Convenience wrapper running a full agent run (FSM).

    ``client`` (when given) overrides the session's client for this
    run — the per-invocation sub-agent clone.  ``budget_top_level``
    opts an unattended top-level run into the ``max_rounds`` budget;
    ``timeout`` adds a wall-clock limit (both default off, matching
    the interactive TUI behavior).
    """
    loop = AgentLoop(
        session,
        messages=messages,
        top_level=top_level,
        system=system,
        max_rounds=max_rounds,
        client=client,
        budget_top_level=budget_top_level,
        timeout=timeout,
    )
    result = loop.run()
    # Notify run_done only for a successfully completed top-level run:
    # - top_level: sub-agents share the parent's session (notify_fn
    #   included) and must not mark the parent run finished while it is
    #   still executing tools
    # - DONE only: ERRS already notifies "error" with the detail, and
    #   ABRT is cancellation/supersession (TUI sets that status).  DONE
    #   also implies not cancelled — the FSM routes cancelled to ABRT.
    if loop.top_level and loop.state == AgentLoop.DONE:
        session.notify("run_done")
    return result


class Supervisor:
    """Completion supervision: nudge the model when it stops too early."""

    def __init__(self, session: _SupervisorSession) -> None:
        self.session = session
        self.nudge_count = 0
        self.max_nudges = config.load_max_nudges(getattr(session, "config_path", None))

    # -- helpers -----------------------------------------------------------
    @property
    def alive(self) -> bool:
        return self.session.alive

    def can_nudge(self) -> bool:
        """Fails closed: a dead session has NO nudge budget.

        A dead session can never record nudges, so without this guard
        the machine could loop forever on terminal responses.
        """
        return self.alive and self.nudge_count < self.max_nudges

    def inject_nudge(self) -> bool:
        """Increment the nudge counter. Returns True on success; never raises.

        The caller (agent loop) appends the nudge message itself when the
        supervision decides to nudge.
        """
        self.nudge_count += 1
        return True

    def reset_nudges(self) -> None:
        self.nudge_count = 0

    # -- supervision -------------------------------------------------------
    def supervise(
        self,
        *,
        terminal: bool,
        agentic: bool,
        top_level: bool,
        pending: bool,
    ) -> bool:
        """Decide whether to nudge the model back to work.

        Returns True to inject a nudge and run another round; False to
        let the loop terminate.
        """
        if self.session.compacting:
            return False
        if terminal and agentic and top_level and self.can_nudge() and not pending:
            self.inject_nudge()
            return True
        return False
