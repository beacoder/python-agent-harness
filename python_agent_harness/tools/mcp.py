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
import contextlib
import json
import queue
import threading
import time
from collections.abc import Callable
from typing import Any

from ..core.models import ContentPart, ImagePart
from ..io.attachments import MAX_IMAGE_SIZE, sniff_image_type
from ..mcp.manager import MCPManager, MCPToolSpec
from .base import PendingToolResult, Tool, ToolContext, ToolResult

MCP_PREFIX = "mcp__"

# one image size limit for every image source (Read, MCP)
MCP_MAX_IMAGE_BYTES = MAX_IMAGE_SIZE

# Per server, not global, so a wedged server cannot starve healthy ones.
MCP_MAX_PARALLEL_THREADS = 8


class _DaemonPool:
    """Bounded daemon workers: ThreadPoolExecutor joins at exit, so a wedged call would hang it."""

    def __init__(self, size: int, name: str) -> None:
        self._size = size
        self._name = name
        self._queue: queue.SimpleQueue[Callable[[], None]] = queue.SimpleQueue()
        self._lock = threading.Lock()
        self._workers = 0

    def submit(self, fn: Callable[[], None]) -> None:
        self._queue.put(fn)
        with self._lock:
            if self._workers < self._size:
                self._workers += 1
                threading.Thread(
                    target=self._work, daemon=True, name=f"{self._name}-{self._workers}"
                ).start()

    def _work(self) -> None:
        while True:
            fn = self._queue.get()
            with contextlib.suppress(Exception):  # a job error must not kill the worker
                fn()


_pools: dict[str, _DaemonPool] = {}
_pools_lock = threading.Lock()


def _pool_for(server: str) -> _DaemonPool:
    with _pools_lock:
        pool = _pools.get(server)
        if pool is None:
            pool = _pools[server] = _DaemonPool(MCP_MAX_PARALLEL_THREADS, f"mcp-{server}")
        return pool


def mcp_tool_name(server: str, tool: str) -> str:
    """The namespaced harness name for an MCP tool."""
    return f"{MCP_PREFIX}{server}__{tool}"


def normalize_mcp_result(result: dict[str, Any]) -> str:
    """MCP CallToolResult (plain dict) → harness tool result.

    Text blocks become text; image blocks become ``ImagePart``s (the
    runner delivers them as a harness-injected user message, since
    backends only accept string tool content); audio, resource-link
    and embedded-resource blocks become readable placeholders (base64
    must not flood the context; a linked URL is never fetched);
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
    if kind == "resource_link":
        # a pointer, not content: the model can download it with Bash if needed
        uri = block.get("uri") or "(no uri)"
        mime = block.get("mime_type")
        suffix = f" ({str(mime)[:64]})" if mime else ""
        return f"[resource link: {uri}{suffix}]", None
    if kind == "resource":
        # EmbeddedResource: the contents (uri + text or blob) are nested
        resource = block.get("resource")
        inner = _render_resource(resource if isinstance(resource, dict) else {})
        return f"[embedded resource: {inner}]", None
    return str(block), None


def _render_image_block(
    block: dict[str, Any], attach: bool = True
) -> tuple[str, ContentPart | None]:
    """An MCP image block → (placeholder text, ImagePart or None).

    The placeholder keeps the tool result self-describing (and is all a
    text-only model sees).  Undecodable data, bytes that are not a
    PNG/JPEG/GIF/WebP image, or an oversized image degrades to the
    omitted placeholder: a rejected image would stay in the history and
    fail every later request.  ATTACH false (error results) always
    omits.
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
    """Text or blob resource contents → placeholder text (a blob is never inlined)."""
    uri = resource.get("uri") or "(no uri)"
    text = resource.get("text")
    if isinstance(text, str) and text:
        return f"[resource {uri}]\n{text}"
    blob = resource.get("blob")
    if blob:
        mime = str(resource.get("mime_type"))[:64]
        return f"[resource {uri} omitted: mimeType={mime}, {len(str(blob))} chars]"
    return f"[resource {uri}]"


def _deliver_result(
    pending: PendingToolResult,
    tool: MCPTool,
    args: dict[str, Any],
    ctx: ToolContext | None,
    deadline: float | None,
) -> None:
    """Run TOOL._execute on a pool worker; always delivers, or the waiter hangs."""
    try:
        result = tool._execute(args, ctx, deadline=deadline)
    except Exception as e:  # noqa: BLE001 - errors become tool results
        result = f"Error: tool {tool.name} failed — {e}"
    pending.deliver(result)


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
        self._input_schema = spec.input_schema if isinstance(spec.input_schema, dict) else {}
        self.parameters = _schema_from_input(self._input_schema)

    def run(self, args: dict[str, Any], ctx: ToolContext) -> str | PendingToolResult:
        validation_error = _validate_args(self.name, args, self._input_schema)
        if validation_error is not None:
            return validation_error
        if not self._parallel:
            return self._execute(args, ctx)
        pending = PendingToolResult()
        # deadline starts at submit: time queued behind other calls counts
        deadline = time.monotonic() + self._timeout if self._timeout is not None else None
        _pool_for(self.server_name).submit(
            lambda: _deliver_result(pending, self, args, ctx, deadline)
        )
        return pending

    def _execute(
        self, args: dict[str, Any], ctx: ToolContext | None, *, deadline: float | None = None
    ) -> str:
        try:
            # The session's cancel event is polled by the manager while the
            # SDK call is in flight, so Ctrl-C unblocks a hung server call
            # instead of wedging the loop thread (serial) or the background
            # worker (parallel).
            cancel_check = None
            if ctx is not None:
                event = ctx.cancel_event
                if event is not None and hasattr(event, "is_set"):
                    cancel_check = event.is_set
            # a call queued behind a Ctrl-C must not reach the server
            if cancel_check is not None and cancel_check():
                return f"Error: tool {self.name} failed — MCP call cancelled"
            timeout = self._timeout
            if deadline is not None:
                timeout = deadline - time.monotonic()
                if timeout <= 0:
                    return (
                        f"Error: tool {self.name} failed — MCP call timed out after "
                        f"{self._timeout}s while queued behind other calls to server "
                        f"{self.server_name!r}"
                    )
            result = self._manager.call_tool(
                self.server_name,
                self.mcp_name,
                args or {},
                timeout=timeout,
                cancel_check=cancel_check,
            )
            # inside the try: in parallel mode an exception here would
            # skip pending.deliver and block the waiting loop forever
            return normalize_mcp_result(result)
        except Exception as e:  # noqa: BLE001 - errors become tool results
            return f"Error: tool {self.name} failed — {e}"


def _validate_args(tool_name: str, args: dict[str, Any], schema: dict[str, Any]) -> str | None:
    """Reject args whose JSON type clearly contradicts SCHEMA; ToolRunner checks required.

    Lenient where servers coerce (optional nulls, integral floats, strings for scalars).
    """
    properties = schema.get("properties")
    if not isinstance(properties, dict) or not isinstance(args, dict):
        return None
    required = schema.get("required")
    required_set = set(required) if isinstance(required, list) else set()
    for field, value in args.items():
        prop = properties.get(field)
        if not isinstance(prop, dict):
            continue
        expected = prop.get("type")
        if isinstance(expected, str):
            expected = [expected]
        if not isinstance(expected, list) or not expected:
            continue
        if value is None and field not in required_set:
            continue
        if not any(_matches_json_type(value, t) for t in expected):
            shown = expected[0] if len(expected) == 1 else " | ".join(map(str, expected))
            return (
                f"Error: tool {tool_name} failed — parameter {field!r} expects "
                f"type {shown}, got {type(value).__name__}"
            )
    return None


_JSON_TYPE_MAP: dict[str, tuple[type, ...]] = {
    "string": (str,),
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
    "array": (list, tuple),
    "object": (dict,),
    "null": (type(None),),
}

# lax servers (e.g. pydantic) coerce "5" / "true" for these
_STRING_COERCIBLE = frozenset({"integer", "number", "boolean"})


def _matches_json_type(value: Any, expected: Any) -> bool:
    """Whether VALUE may satisfy the JSON schema type EXPECTED; unknown types pass."""
    types = _JSON_TYPE_MAP.get(expected) if isinstance(expected, str) else None
    if types is None:
        return True
    if isinstance(value, str) and expected in _STRING_COERCIBLE:
        return True
    # bool subclasses int, but is never a JSON integer/number
    if expected in ("integer", "number") and isinstance(value, bool):
        return False
    if expected == "integer" and isinstance(value, float):
        return value.is_integer()
    return isinstance(value, types)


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
