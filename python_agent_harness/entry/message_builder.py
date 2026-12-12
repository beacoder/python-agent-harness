"""User-message construction for runs, extracted from ``Controller``.

Building the kickoff user message is a pure input-shaping concern: it
turns raw view input (a plain string, or a pre-built ``Message``) into
the ``Message`` the agent loop sends plus the text the view should
display.  It needs none of ``Controller``'s run-lifecycle state, so it
lives in its own module with no controller dependency and is
unit-testable without a session.

Kept in ``entry/`` (not ``io/``) because the shapes it consumes and
produces are the controller/view boundary's contract, matching the
``RunHandle`` fields the view surfaces.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..core.models import Message


@dataclass
class BuiltUserMessage:
    """Result of building a run's kickoff user message.

    ``display_text`` is the user-facing text for the round.
    """

    message: Message
    display_text: str


class UserMessageBuilder:
    """Builds kickoff user messages from raw view input."""

    def build(self, text: str | Message) -> BuiltUserMessage:
        """Build the user message for a run from raw input."""
        if isinstance(text, Message):
            # slash commands pass their kickoff pre-built
            return BuiltUserMessage(message=text, display_text=text.text())
        return BuiltUserMessage(message=Message(role="user", content=text), display_text=text)
