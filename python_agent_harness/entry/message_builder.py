"""User-message construction for runs, extracted from ``Controller``.

Building the kickoff user message is a pure input-shaping concern: it
turns raw view input (a plain string with ``@file`` references, or a
pre-built ``Message``) into the ``Message`` the agent loop sends plus
the text the view should display.  It needs none of ``Controller``'s
run-lifecycle state — only the project directory (to resolve ``@file``
references) and whether the active model can see images (for the
invisibility warning) — so it lives in its own module with no
controller dependency and is unit-testable without a session.

Kept in ``entry/`` (not ``io/``) because the shapes it consumes and
produces are the controller/view boundary's contract, matching the
``RunHandle`` fields the view surfaces.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..core.models import ImagePart, Message, TextPart
from ..io.attachments import AttachmentError, parse_at_references


@dataclass
class BuiltUserMessage:
    """Result of building a run's kickoff user message.

    ``message`` is None when the input was only failed ``@file``
    references with nothing else to send (``Controller.submit``
    translates that into a None ``RunHandle``).  ``display_text`` is
    the user-facing text for the round (without image data); ``errors``
    are the ``@file`` validation failures the view should surface;
    ``warnings`` are non-fatal notices (e.g. the active model cannot
    see the attached images).
    """

    message: Message | None
    display_text: str
    errors: list[AttachmentError] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


class UserMessageBuilder:
    """Builds kickoff user messages from raw view input.

    Deps are deliberately three plain values, not a session or
    controller: ``project_dir`` anchors ``@file`` reference resolution,
    and ``model``/``supports_image_input`` parameterize the
    image-invisibility warning.  Callers re-instantiate (or refresh
    attributes) per submit so a mid-session ``project_dir`` switch
    (slash commands borrow/restore it) and model switches are always
    reflected.
    """

    def __init__(self, project_dir: str, model: str, supports_image_input: bool) -> None:
        self.project_dir = project_dir
        self.model = model
        self.supports_image_input = supports_image_input

    def build(self, text: str | Message) -> BuiltUserMessage:
        """Build the user message for a run from raw input."""
        if isinstance(text, Message):
            cleaned_text = text.text()
            has_images = isinstance(text.content, list) and any(
                isinstance(p, ImagePart) for p in text.content
            )
            return BuiltUserMessage(
                message=text,
                display_text=cleaned_text.strip() or "(attachment)",
                warnings=self._image_warnings(has_images),
            )
        cleaned_text, attachments, errors = parse_at_references(text, str(self.project_dir))
        if errors and not attachments and not cleaned_text.strip():
            return BuiltUserMessage(message=None, display_text="", errors=errors)
        if attachments:
            parts: list[Any] = []
            if cleaned_text.strip():
                parts.append(TextPart(text=cleaned_text))
            for att in attachments:
                parts.append(att.part)
            user_msg = Message(role="user", content=parts)
            display_text = (
                cleaned_text.strip()
                or f"({len(attachments)} image attachment{'s' if len(attachments) != 1 else ''})"
            )
            has_images = any(isinstance(a.part, ImagePart) for a in attachments)
        else:
            user_msg = Message(role="user", content=cleaned_text)
            display_text = cleaned_text
            has_images = False
        return BuiltUserMessage(
            message=user_msg,
            display_text=display_text,
            errors=errors,
            warnings=self._image_warnings(has_images),
        )

    def _image_warnings(self, has_images: bool) -> list[str]:
        """Warnings when the active model cannot see attached images.

        The attachment will be silently stripped before the request is
        sent (see Client._payload), so the user should know the image
        never reaches the model.
        """
        if has_images and not self.supports_image_input:
            return [
                f"model {self.model} does not support image input — "
                "image attachment(s) will be ignored"
            ]
        return []
