"""Data model classes for the agent harness."""

from __future__ import annotations

import base64
import enum
import json
import re
import uuid
from dataclasses import dataclass, field
from typing import Any, Union

# Lone surrogates reach a str when a file is decoded with
# errors="surrogateescape" (which every tool does, so a non-UTF-8 source
# file round-trips); such a string cannot be encoded to UTF-8, so anything
# that leaves the process must replace them first.
_SURROGATE_RE = re.compile(r"[\ud800-\udfff]")


def api_safe(text: str) -> str:
    """TEXT with lone surrogates replaced by U+FFFD, safe to serialize.

    The tools read files with ``errors="surrogateescape"``, so a
    conversation can carry lone surrogates from a non-UTF-8 (Latin-1,
    GBK, ...) source.  A request body containing one cannot be encoded
    to UTF-8 — ``httpx`` raised ``UnicodeEncodeError`` — so they are
    replaced at the OUTBOUND boundary only: the stored history, the
    session file and the file on disk keep the exact bytes.
    """
    return _SURROGATE_RE.sub("\ufffd", text)


class AgentMode(enum.Enum):
    BUILD = "build"
    PLAN = "plan"


def extract_reasoning(obj: dict[str, Any]) -> str:
    """Reasoning text from a backend response object, or "".

    Backends disagree on the field name: most (DeepSeek, GLM, ...) use
    ``reasoning_content``; Qwen uses ``reasoning``.  This is the single
    place that knows the variants — callers (the LLM client's streaming
    and non-streaming parsers, token estimation) must not open-code the
    keys.  Non-string values (some backends send a list of parts) are
    dropped, not coerced.
    """
    for key in ("reasoning_content", "reasoning"):
        value = obj.get(key)
        if isinstance(value, str) and value:
            return value
    return ""


def extract_reasoning_field(obj: dict[str, Any]) -> tuple[str, str]:
    """(reasoning text, field name) or ("", ""); the field is needed for replay."""
    for key in ("reasoning_content", "reasoning"):
        value = obj.get(key)
        if isinstance(value, str) and value:
            return value, key
    return "", ""


@dataclass
class TextPart:
    """A plain-text content part in a multimodal message."""

    text: str

    def to_api(self) -> dict[str, Any]:
        return {"type": "text", "text": self.text}


@dataclass
class ImagePart:
    """A provider-neutral image attachment in a multimodal message.

    The source is either ``data`` (raw bytes, ``media_type`` as the MIME
    type) or ``url`` (fetched by the provider); at least one must be set,
    and when both are, ``url`` wins.  Provider-specific conversion happens
    in ``to_api()`` only, at the API serialization boundary.

    ``path`` (when set) is metadata only — never sent to the API —
    recording the file the image was read from; images that did not
    originate from a file leave it None.
    """

    data: bytes | None = None
    media_type: str = "image/png"
    path: str | None = None
    url: str | None = None

    def __post_init__(self) -> None:
        # to_api() runs on every round (token estimation + API payload),
        # so the base64 data URL is encoded once, not per call.
        self._data_url: str | None = None
        if self.data is not None:
            self._data_url = (
                f"data:{self.media_type};base64,{base64.b64encode(self.data).decode('ascii')}"
            )

    @classmethod
    def from_url(cls, url: str) -> ImagePart:
        return cls(url=url)

    def to_api(self) -> dict[str, Any]:
        if self.url:
            return {"type": "image_url", "image_url": {"url": self.url}}
        if self._data_url is None:
            raise ValueError("ImagePart requires either data or url")
        return {"type": "image_url", "image_url": {"url": self._data_url}}


ContentPart = Union[TextPart, ImagePart, str, "dict[str, Any]"]


@dataclass
class ToolCall:
    """A tool invocation requested by the model."""

    id: str
    name: str
    arguments: dict[str, Any] | str
    result: str | None = None
    diff: str | None = None  # unified diff for Edit/Write, for TUI rendering
    elapsed: float | None = None  # execution wall-time in seconds (TUI display)
    image_count: int = 0  # images delivered with the result (TUI display)


def arg_repr(value: Any, limit: int = 100) -> str:
    """repr() of a tool-call argument, truncated to LIMIT chars total."""
    r = repr(value)
    if len(r) <= limit:
        return r
    return r[: limit - 1] + "…"


def display_args(arguments: dict[str, Any] | str, limit: int = 100) -> dict[str, str]:
    """Tool-call arguments as short display strings, keyed by name.

    ``arguments`` arrives either already decoded or as the raw JSON
    string the model emitted (unparseable when the model truncated it).
    ``content`` is skipped: a Write/Edit payload is far too large for a
    one-line label, and it is shown as a diff instead.

    Values are truncated, so the result is a display artifact -- never
    the data a tool is executed with.
    """
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except (json.JSONDecodeError, ValueError):
            return {}
    if not isinstance(arguments, dict):
        return {}
    return {k: arg_repr(v, limit) for k, v in arguments.items() if k != "content"}


@dataclass
class Message:
    """One conversation message in OpenAI-compatible format.

    ``content`` may be a str, a list of parts (multimodal: ``TextPart``,
    ``ImagePart``, plain strings, or dicts), or None; ``tool_call_id``
    links a tool message to its assistant tool call.
    """

    role: str
    content: str | list[ContentPart] | None = None
    tool_calls: list[ToolCall] | None = None
    tool_call_id: str | None = None
    reasoning: str | None = None
    # response field the reasoning arrived in; replay echoes under the same key.
    reasoning_field: str | None = None
    name: str | None = None
    injected: bool = False  # harness-injected (nudge/plan/build-switch), not user input

    def to_api(self) -> dict[str, Any]:
        # Not cached: the per-message dict is cheap to rebuild and
        # caching it (returning the same object each call) would make a
        # mutation by any caller corrupt later rounds and token
        # estimation.  The one expensive step — base64-encoding an image
        # — is cached on ``ImagePart`` instead (see ImagePart.__post_init__).
        d: dict[str, Any] = {"role": self.role}
        if self.content is not None:
            content = self._api_content()
            # outbound boundary: a lone surrogate cannot be encoded into
            # the JSON body (see api_safe)
            d["content"] = api_safe(content) if isinstance(content, str) else content
        if self.tool_calls:
            d["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        # ensure_ascii=False keeps non-ASCII readable;
                        # api_safe then removes the unencodable surrogates
                        "arguments": api_safe(
                            tc.arguments
                            if isinstance(tc.arguments, str)
                            else json.dumps(tc.arguments, ensure_ascii=False)
                        ),
                    },
                }
                for tc in self.tool_calls
            ]
        if self.tool_call_id:
            d["tool_call_id"] = self.tool_call_id
        if self.name:
            d["name"] = self.name
        return d

    def _api_content(self) -> str | list[Any] | None:
        """Content as sent over the wire.

        ``content`` is answer-only (reasoning lives in ``reasoning``);
        multimodal parts are serialized via ``_part_to_api``.
        """
        content = self.content
        if isinstance(content, list):
            return [self._part_to_api(p) for p in content]
        return content

    @staticmethod
    def _part_to_api(part: ContentPart) -> Any:
        """Serialize one content part to its provider-specific dict."""
        if isinstance(part, TextPart):
            # text parts are a second carrier of file content into the
            # payload, so they need the same outbound treatment
            return {"type": "text", "text": api_safe(part.text)}
        if isinstance(part, ImagePart):
            return part.to_api()
        return part

    def text(self) -> str:
        """Plain text of the message; empty when no text parts exist."""
        if isinstance(self.content, str):
            return self.content
        if isinstance(self.content, list):
            parts: list[str] = []
            for p in self.content:
                if isinstance(p, str):
                    parts.append(p)
                elif isinstance(p, TextPart):
                    parts.append(p.text)
                elif isinstance(p, dict):
                    if isinstance(p.get("text"), str):
                        parts.append(p["text"])
                    elif isinstance(p.get("thinking"), str):
                        parts.append(p["thinking"])
            return "".join(parts)
        return ""


def new_tool_call_id() -> str:
    """A random id in OpenAI's ``call_<24 chars>`` shape."""
    return f"call_{uuid.uuid4().hex[:24]}"


def ensure_unique_tool_call_ids(assistant: Message, history: list[Message]) -> None:
    """Rename ASSISTANT's empty or already-used tool call ids.

    Backends may omit or reuse ids across responses; renaming is safe
    before the tool messages echoing them exist.
    """
    if not assistant.tool_calls:
        return
    seen = {tc.id for m in history if m.tool_calls for tc in m.tool_calls}
    for tc in assistant.tool_calls:
        while not tc.id or tc.id in seen:
            tc.id = new_tool_call_id()
        seen.add(tc.id)


def is_injected_media_message(m: Message) -> bool:
    """True for the harness-injected user message carrying tool media parts.

    Not a user turn: compaction, persistence, salvage and the TUI must
    all skip it (it may also carry a text note about evicted images).
    """
    return (
        m.role == "user"
        and m.injected
        and isinstance(m.content, list)
        and any(not isinstance(p, (str, TextPart)) for p in m.content)
    )


@dataclass
class ToolSpec:
    """A tool exposed to the model (JSON schema)."""

    name: str
    description: str
    parameters: dict[str, Any] = field(default_factory=dict)

    def to_api(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    # prompt tokens served from the provider cache; prompt_tokens
    # INCLUDES these, hence the denominator in cache_hit_pct.
    cached_tokens: int = 0

    @property
    def cache_hit_pct(self) -> float | None:
        """Cache-hit percentage over input tokens; None without a denominator."""
        return cache_hit_pct(self.cached_tokens, self.input_tokens)


def cache_hit_pct(cached: int, total: int) -> float | None:
    """Hit percentage, one decimal (e.g. 90.5); None when total <= 0.

    Clamped to ``[0, 100]``: a provider can report an inconsistent
    pair (e.g. ``cached`` larger than the prompt, or negative), and a
    percentage outside that range is meaningless on the wire and can
    also blow the TUI status bar's width budget.
    """
    if total <= 0:
        return None
    return round(max(0, min(cached, total)) / total * 100, 1)
