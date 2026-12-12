"""MCP tool adapter: MCP server tools as normal harness tools.

An MCP server's tools become :class:`Tool` instances named
``mcp__<server>__<tool>`` (unambiguous namespacing — two servers can
both expose ``search`` without colliding).  The agent loop never sees
MCP: these tools go through the same ToolRegistry as built-ins, so the
agent's existing retry / supervision / sanitization machinery applies
unchanged.

Results are normalized to the harness's string tool-result form
(:func:`normalize_mcp_result`), and every MCP failure surfaces as a
plain ``Error: ...`` string — never an SDK exception — so the agent
sees::

    Tool mcp__github__search failed: connection refused

Concurrency mirrors the harness policy: servers configured with
``parallel = true`` run their tools in the background (a
``PendingToolResult``, like Bash/Agent); the default is conservative
serial execution.  The harness, not the MCP protocol, retains authority
over this.
"""

from __future__ import annotations

import base64
import binascii
import json
import threading
from typing import Any

from ..core.models import ContentPart, ImagePart
from ..mcp.manager import MCPManager, MCPToolSpec
from .base import PendingToolResult, Tool, ToolContext, ToolResult

MCP_PREFIX = "mcp__"

# 5 MiB is the strictest common per-image limit (Anthropic).
MCP_MAX_IMAGE_BYTES = 5 * 1024 * 1024


def mcp_tool_name(server: str, tool: str) -> str:
    """The namespaced harness name for an MCP tool."""
    return f"{MCP_PREFIX}{server}__{tool}"


def normalize_mcp_result(result: dict[str, Any]) -> str:
    """MCP CallToolResult (plain dict) → harness tool result.

    Text blocks become text; image blocks become ``ImagePart``s (the
    runner delivers them as a harness-injected user message, since
    backends only accept string tool content); audio/resource blocks
    become readable placeholders (base64 must not flood the context);
    structured content is JSON-serialized.  A server-reported error
    becomes an ``Error: ...`` string.
    """
    if result.get("is_error"):
        text, _ = _render_content(result, attach_media=False)
        return (
            f"Error: MCP tool reported an error: {text}"
            if text
            else ("Error: MCP tool reported an error")
        )
    text, media = _render_content(result)
    structured = result.get("structured_content")
    if structured is not None:
        rendered = json.dumps(structured, ensure_ascii=False, default=str)
        text = f"{text}\n{rendered}" if text else rendered
    if not text and not media:
        return "(no result)"
    if media:
        return ToolResult(text or "(no result)", media)
    return text


def _render_content(
    result: dict[str, Any], attach_media: bool = True
) -> tuple[str, list[ContentPart]]:
    parts: list[str] = []
    media: list[ContentPart] = []
    for block in result.get("content") or []:
        rendered, part = (
            _render_block(block, attach_media) if isinstance(block, dict) else (str(block), None)
        )
        if rendered:
            parts.append(rendered)
        if part is not None:
            media.append(part)
    return "\n".join(parts), media


def _render_block(
    block: dict[str, Any], attach_media: bool = True
) -> tuple[str, ContentPart | None]:
    kind = block.get("type")
    if kind == "text":
        return str(block.get("text", "")), None
    if kind == "image":
        return _render_image_block(block, attach_media)
    if kind == "audio":
        data = block.get("data") or ""
        return (
            f"[audio omitted: mimeType={block.get('mime_type')}, {len(data)} chars of base64 data]",
            None,
        )
    if kind == "resource":
        return _render_resource(block), None
    if kind == "embedded_resource":
        resource = block.get("resource")
        inner = _render_resource(resource) if isinstance(resource, dict) else str(resource)
        return f"[embedded resource: {inner}]", None
    return str(block), None


def _render_image_block(
    block: dict[str, Any], attach: bool = True
) -> tuple[str, ContentPart | None]:
    """An MCP image block → (placeholder text, ImagePart or None).

    The placeholder keeps the tool result self-describing (and is all a
    text-only model sees).  Undecodable data, bytes that are not a
    PNG/JPEG/GIF/WebP image, or an oversized image degrades to the omitted
    placeholder: a rejected image would stay in the history and fail
    every later request.  ATTACH false (error results) always omits.
    """
    data = block.get("data") or ""
    # server-controlled: bound what lands in the placeholder text
    mime = str(block.get("mime_type") or "image/png")[:64]
    if not attach:
        return f"[image omitted: mimeType={mime}, tool reported an error]", None
    if not isinstance(data, str):
        return f"[image omitted: mimeType={mime}, data is not a base64 string]", None
    # reject before any copy of the payload is made
    size = _decoded_size(data)
    if size > MCP_MAX_IMAGE_BYTES:
        return (
            f"[image omitted: mimeType={mime}, {size} bytes exceeds "
            f"{MCP_MAX_IMAGE_BYTES} byte limit]",
            None,
        )
    try:
        # MIME-style encoders wrap base64 lines; strict decoding rejects the newlines
        raw = base64.b64decode("".join(data.split()), validate=True) if data else b""
    except (binascii.Error, ValueError):
        raw = b""
    if not raw:
        return (
            f"[image omitted: mimeType={mime}, {len(data)} chars of base64 data]",
            None,
        )
    # the bytes decide, not the label: backends reject mislabelled or non-image data
    kind = sniff_image_type(raw)
    if kind is None:
        return f"[image omitted: mimeType={mime}, data is not a PNG/JPEG/GIF/WebP image]", None
    # held as a data URL only: keeping raw bytes too would double the memory
    url = f"data:{kind};base64,{base64.b64encode(raw).decode('ascii')}"
    # neutral wording: the runner notes it if the image is not shown after all
    return f"[image: {kind}, {len(raw)} bytes]", ImagePart(url=url, media_type=kind)


_IMAGE_SIGNATURES = (
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"GIF87a", "image/gif"),
    (b"GIF89a", "image/gif"),
)


def sniff_image_type(raw: bytes) -> str | None:
    """MIME type from RAW's magic bytes, for the formats vision backends accept."""
    for signature, kind in _IMAGE_SIGNATURES:
        if raw.startswith(signature):
            return kind
    if raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return "image/webp"
    return None


def _decoded_size(data: str) -> int:
    """Decoded byte count of base64 DATA, ignoring whitespace, without copying it."""
    end = len(data)
    while end and data[end - 1].isspace():
        end -= 1
    pad = 0
    while pad < 2 and end - pad > 0 and data[end - pad - 1] == "=":
        pad += 1
    chars = len(data) - sum(data.count(c) for c in " \t\r\n\v\f")
    return chars * 3 // 4 - pad


def _render_resource(resource: dict[str, Any]) -> str:
    uri = resource.get("uri") or "(no uri)"
    if resource.get("type") == "text_resource" and resource.get("text"):
        return f"[resource {uri}]\n{resource['text']}"
    data = resource.get("data")
    if data:
        return (
            f"[resource {uri} omitted: mimeType={resource.get('mime_type')}, "
            f"{len(str(data))} chars]"
        )
    return f"[resource {uri}]"


class MCPTool(Tool):
    """A tool exposed by an MCP server, namespaced ``mcp__<server>__<tool>``.

    ``run`` executes through the manager: serial by default, or in the
    background (``PendingToolResult``) when the server is configured
    with ``parallel = true``.
    """

    def __init__(
        self,
        spec: MCPToolSpec,
        manager: MCPManager,
        *,
        parallel: bool = False,
        timeout: float | None = None,
    ) -> None:
        self.server_name = spec.server
        self.mcp_name = spec.name
        self._manager = manager
        self._parallel = parallel
        self._timeout = timeout
        self.name = mcp_tool_name(spec.server, spec.name)
        self.description = spec.description or f"MCP tool {spec.name} (server {spec.server})"
        schema = spec.input_schema if isinstance(spec.input_schema, dict) else {}
        self.parameters = _schema_from_input(schema)

    def run(self, args: dict[str, Any], ctx: ToolContext) -> str | PendingToolResult:
        if not self._parallel:
            return self._execute(args, ctx)
        pending = PendingToolResult()
        threading.Thread(
            target=lambda: pending.deliver(self._execute(args, ctx)),
            daemon=True,
        ).start()
        return pending

    def _execute(self, args: dict[str, Any], ctx: ToolContext | None) -> str:
        # The session's cancel event is polled by the manager while the
        # SDK call is in flight, so Ctrl-C unblocks a hung server call
        # instead of wedging the loop thread (serial) or the background
        # worker (parallel).
        cancel_check = None
        if ctx is not None:
            event = ctx.cancel_event
            if event is not None and hasattr(event, "is_set"):
                cancel_check = event.is_set
        try:
            result = self._manager.call_tool(
                self.server_name,
                self.mcp_name,
                args or {},
                timeout=self._timeout,
                cancel_check=cancel_check,
            )
            # inside the try: in parallel mode an exception here would
            # skip pending.deliver and block the waiting loop forever
            return normalize_mcp_result(result)
        except Exception as e:  # noqa: BLE001 - errors become tool results
            return f"Error: tool {self.name} failed — {e}"


def _schema_from_input(schema: dict[str, Any]) -> dict[str, Any]:
    """MCP input schema → harness JSON-schema parameters.

    The schema is passed through as-is (it already is a JSON object
    schema); only the container is normalized so a schema without
    ``properties``/``required`` still serializes cleanly.
    """
    parameters: dict[str, Any] = {"type": "object"}
    properties = schema.get("properties")
    if isinstance(properties, dict):
        parameters["properties"] = properties
    required = schema.get("required")
    if isinstance(required, list) and required:
        parameters["required"] = [str(r) for r in required]
    return parameters


def mcp_tools_from_manager(manager: MCPManager) -> list[MCPTool]:
    """Build harness tools for every tool discovered by MANAGER.

    Concurrency flags come from the server config (``parallel``); a
    per-server timeout is applied to every call when configured.
    """
    tools: list[MCPTool] = []
    for spec in manager.tool_specs():
        server_config = manager.config.servers.get(spec.server)
        tools.append(
            MCPTool(
                spec,
                manager,
                parallel=bool(server_config and server_config.parallel),
                timeout=server_config.timeout if server_config else None,
            )
        )
    return tools
