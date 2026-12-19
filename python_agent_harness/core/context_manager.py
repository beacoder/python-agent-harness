"""Context management for the agent loop: ratio tracking + compaction.

Extracted from agent.py (no logic changes): the FSM driver delegates
``_update_context_ratio`` / ``_need_compaction`` / ``compact`` to
``ContextManager``, which reads/writes the loop's shared state
(``messages`` / ``session``) through the loop reference.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ..core.models import is_injected_media_message
from ..core.token_estimator import count_image_tokens
from ..llm.client import strip_image_parts
from ..prompts import compact_summary, compacted_messages, user_prompt_texts
from ..session import config

if TYPE_CHECKING:
    from .agent import AgentLoop


class ContextManager:
    """Context-ratio tracking and compaction for one agent loop.

    ``update_context_ratio`` receives the two token-estimator functions
    from the loop's delegate so the call site keeps resolving them
    through the ``agent`` module namespace (tests patch
    ``python_agent_harness.core.token_estimator.estimate_payload_tokens``).  The
    context window comes from the session's client (config-file aware,
    resolved per access); ``context_window_for`` is only the fallback
    for clients without the property.
    """

    def __init__(self, loop: AgentLoop) -> None:
        self.loop = loop

    def update_context_ratio(
        self,
        estimate_payload_tokens: Any,
        context_window_for: Any,
    ) -> None:
        loop = self.loop
        session = loop.session
        # estimate what the client sends: it strips images for text-only
        # models (indices are kept, so the replay map still lines up)
        sent = (
            loop.messages
            if bool(getattr(session, "supports_image_input", False))
            else [strip_image_parts(m) for m in loop.messages]
        )
        msgs = [m.to_api() for m in sent]
        specs = session.tool_specs()
        # count reasoning the client will echo back (reasoning_replay);
        # the ratio tracks the main context, so only the top-level client
        replay_fn = getattr(session.client, "replayed_reasoning", None)
        if loop.top_level and bool(session.reasoning_replay) and callable(replay_fn):
            tools = specs if session.tools_enabled else None
            result = replay_fn(sent, tools, True)
            if isinstance(result, tuple) and len(result) == 2 and isinstance(result[1], dict):
                _rc, replay = result
                for i, (reasoning, field) in replay.items():
                    msgs[i][field] = reasoning
        raw = estimate_payload_tokens(loop.system, msgs, [t.to_api() for t in specs])
        # the factor is a text ratio: don't scale the flat image guess,
        # and learn from image rounds (guess subtracted from the API's
        # count) only while images are a small share of the estimate
        image_tokens = count_image_tokens(msgs)
        text_raw = max(0, raw - image_tokens)
        learn = image_tokens <= config.CALIBRATION_MAX_IMAGE_SHARE * raw
        session.calibrator.last_raw_estimate = text_raw if learn else None
        session.calibrator.last_image_estimate = image_tokens
        calibrated = session.calibrator.calibrate(text_raw) + image_tokens
        client = session.client
        window = getattr(client, "context_window", None)
        if window is None:
            window = context_window_for(loop.session.model)
        loop.session.context_ratio = calibrated / float(window)
        loop.session.notify("context")

    def need_compaction(self) -> bool:
        loop = self.loop
        return (
            loop.top_level
            and loop.session.tools_enabled
            and not loop.session.compacting
            and loop.session.context_ratio is not None
            and loop.session.context_ratio > config.CONTEXT_TRIGGER
        )

    def compact(self) -> bool:
        """Compact the conversation; return True on success.

        On success the history is replaced by the summary frame, the
        most recent real user prompts (nudges and other
        harness-injected messages excluded; the replay cap comes from
        ``compaction.keep_prompts``), and a trailing resume message
        telling the model what is already done — the summary and the
        prompts alone end on a bare user request, which invites
        redoing finished work.
        """
        loop = self.loop
        prompts = user_prompt_texts(
            loop.messages,
            # getattr: test doubles may not build a full Session
            getattr(loop.session, "compaction_keep_prompts", None),
        )
        if not prompts:
            return False
        loop.session.compacting = True
        try:
            conversation = "\n\n".join(
                f"{m.role}: {m.text()}"
                for m in loop.messages
                if m.text() and not is_injected_media_message(m)
            )
            summary = compact_summary(
                loop.session.client, conversation, cancel_check=loop._is_cancelled
            )
            if not summary:
                return False
            # The summary replaces the whole history EXCEPT the system
            # prompt (loop.system is passed separately and stays
            # untouched); the resume message is flagged injected so the
            # TUI and message filters skip it.
            loop.messages = compacted_messages(summary, prompts, resume=True)
            # The shared conversation now is the compacted one: mirror it
            # onto session.last_messages so the TUI (renders from it) and
            # a later manual /compact start from the summary, not the old
            # full history.
            if loop.top_level and not loop._is_cancelled():
                loop.session.last_messages = list(loop.messages)
            # Fresh start for the resumed conversation: the pre-compaction
            # nudge budget must not carry over, or the first terminal
            # answer after compaction ends the run immediately.
            loop.supervisor.reset_nudges()
            loop.session.notify("compact")
            return True
        except Exception as e:  # noqa: BLE001 - compaction failure is non-fatal
            loop.session.notify("error")
            loop.session.log(f"compaction failed: {e}")
            return False
        finally:
            loop.session.compacting = False
