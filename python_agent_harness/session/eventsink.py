"""Per-run event channel between the session and the attached view.

Replaces the six mutable, nullable callback slots on the session: the
sink's methods are always callable, and ``cancelled`` (set by the
controller on supersede/cancel/detach) stops a straggler worker from
emitting into the next run's view.  The generation gate
(``_emit_superseded``) still fences stragglers on the same session.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..entry.view import View


class EventSink:
    """Per-run event channel; only ``cancelled`` is mutable."""

    def __init__(
        self,
        on_delta: Callable[[str], None] | None = None,
        on_reasoning_delta: Callable[[str], None] | None = None,
        log_fn: Callable[[str], None] | None = None,
        notify_fn: Callable[[str, Any], None] | None = None,
        confirm_fn: Callable[[str], bool] | None = None,
        ask_fn: Callable[[list[dict]], str] | None = None,
    ) -> None:
        self._on_delta = on_delta
        self._on_reasoning_delta = on_reasoning_delta
        self._log_fn = log_fn
        self._notify_fn = notify_fn
        self._confirm_fn = confirm_fn
        self._ask_fn = ask_fn
        self.cancelled = False

    @classmethod
    def from_view(cls, view: View) -> EventSink:
        """Construct from a View protocol instance (pyright-enforced)."""
        return cls(
            on_delta=view.on_delta,
            on_reasoning_delta=view.on_reasoning_delta,
            log_fn=view.on_log,
            notify_fn=view.on_notify,
            confirm_fn=view.confirm,
            ask_fn=view.ask,
        )

    # -- read/write accessors (used by Session's property shims) --------
    @property
    def on_delta(self) -> Callable[[str], None] | None:
        return self._on_delta

    @on_delta.setter
    def on_delta(self, value: Callable[[str], None] | None) -> None:
        self._on_delta = value

    @property
    def on_reasoning_delta(self) -> Callable[[str], None] | None:
        return self._on_reasoning_delta

    @on_reasoning_delta.setter
    def on_reasoning_delta(self, value: Callable[[str], None] | None) -> None:
        self._on_reasoning_delta = value

    @property
    def log_fn(self) -> Callable[[str], None] | None:
        return self._log_fn

    @log_fn.setter
    def log_fn(self, value: Callable[[str], None] | None) -> None:
        self._log_fn = value

    @property
    def notify_fn(self) -> Callable[[str, Any], None] | None:
        return self._notify_fn

    @notify_fn.setter
    def notify_fn(self, value: Callable[[str, Any], None] | None) -> None:
        self._notify_fn = value

    @property
    def confirm_fn(self) -> Callable[[str], bool] | None:
        return self._confirm_fn

    @confirm_fn.setter
    def confirm_fn(self, value: Callable[[str], bool] | None) -> None:
        self._confirm_fn = value

    @property
    def ask_fn(self) -> Callable[[list[dict]], str] | None:
        return self._ask_fn

    @ask_fn.setter
    def ask_fn(self, value: Callable[[list[dict]], str] | None) -> None:
        self._ask_fn = value

    # -- emission methods (called by the session's dispatchers) ---------
    def delta(self, text: str) -> None:
        if self.cancelled or self._on_delta is None:
            return
        self._on_delta(text)

    def reasoning_delta(self, text: str) -> None:
        if self.cancelled or self._on_reasoning_delta is None:
            return
        self._on_reasoning_delta(text)

    def log(self, msg: str) -> None:
        if self.cancelled or self._log_fn is None:
            return
        self._log_fn(msg)

    def notify(self, kind: str, data: Any = None) -> None:
        if self.cancelled or self._notify_fn is None:
            return
        self._notify_fn(kind, data)

    def confirm(self, prompt: str) -> bool:
        # A cancelled run must never act as if the user consented.
        if self.cancelled:
            return False
        if self._confirm_fn is None:
            return True
        return self._confirm_fn(prompt)

    def ask(self, questions: list[dict]) -> str:
        # See confirm(): never block a cancelled run on a human answer.
        if self.cancelled:
            return "Unanswered"
        if self._ask_fn is None:
            return "Unanswered"
        return self._ask_fn(questions)
