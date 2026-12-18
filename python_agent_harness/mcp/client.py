"""Thin wrapper around the official MCP Python SDK (client side).

This module is the ONLY place that touches the SDK.  The rest of the
harness sees plain dicts and strings, so a future SDK API change (the
v1 → v2 line already renamed FastMCP → MCPServer and moved the client
onto ``mcp.Client``) stays contained here.

The SDK is optional: importing this module never fails without it.  The
``mcp`` extra (``pip install -e ".[mcp]"``) provides ``mcp>=2.0,<3``;
without it every operation raises :class:`MCPUnavailableError`.

The wrapper is async (the SDK is async); :class:`MCPManager` drives it
from the harness's synchronous world through a dedicated event-loop
thread.  SDK types never leak out: ``list_tools`` returns plain dicts
and ``call_tool`` returns a plain dict with keys ``content`` (list of
content-block dicts), ``structured_content`` and ``is_error``.
"""

from __future__ import annotations

import contextlib
import os
import sys
import threading
from typing import IO, Any, cast

try:
    import httpx2  # shipped as part of the mcp SDK
    from mcp import Client
    from mcp.client.sse import sse_client
    from mcp.client.stdio import StdioServerParameters, stdio_client
    from mcp.client.streamable_http import streamable_http_client

    _MCP_AVAILABLE = True
except ImportError:  # pragma: no cover - depends on the optional extra
    # Placeholders keep the names bound for the type checker; every use site
    # sits behind _require_sdk(), which raises when the extra is missing.
    _MCP_AVAILABLE = False
    httpx2 = Client = sse_client = StdioServerParameters = stdio_client = cast(Any, None)
    streamable_http_client = cast(Any, None)


class MCPUnavailableError(RuntimeError):
    """Raised when MCP is configured but the optional SDK is not installed.

    Fix: ``pip install -e ".[mcp]"``.
    """


def _require_sdk() -> None:
    if not _MCP_AVAILABLE:
        raise MCPUnavailableError(
            "MCP support requires the optional `mcp` extra — install with `pip install -e '.[mcp]'`"
        )


def _suppress_oserror(fn: Any, fd: int) -> None:
    """Close FD, swallowing OSError (EBADF when the fd was already closed)."""
    with contextlib.suppress(OSError):
        fn(fd)


class _StderrTee:
    """Mirrors a stdio server's stderr and keeps its tail.

    The SDK hands ``errlog`` to ``subprocess`` as the child's stderr
    handle, so it needs a real fd (``StringIO`` has no ``fileno``).
    Draining is mandatory: an unread pipe blocks the server.  The tail is
    the only record of *why* a server died — the SDK reports just
    "Connection closed", and the terminal copy is painted over by the TUI.
    """

    LIMIT = 4096  # bounded so a chatty server cannot grow memory

    def __init__(self, mirror: IO[str] | None = None) -> None:
        self._mirror = mirror
        self._tail = ""
        self._lock = threading.Lock()
        self._read_fd, self._write_fd = os.pipe()
        self._thread = threading.Thread(target=self._drain, daemon=True, name="mcp-stderr")
        self._thread.start()

    def fileno(self) -> int:
        """The write end — what ``subprocess`` duplicates for the child."""
        return self._write_fd

    def write(self, text: str) -> int:
        """Unused by the SDK, which only needs ``fileno``; kept for duck typing."""
        with contextlib.suppress(OSError):  # a closed pipe is not a crash
            os.write(self._write_fd, text.encode("utf-8", "replace"))
        return len(text)

    def flush(self) -> None:
        """Nothing is buffered on this side."""

    def _drain(self) -> None:
        while True:
            try:
                chunk = os.read(self._read_fd, 4096)
            except OSError:  # fd closed under us during teardown
                return
            if not chunk:
                return  # EOF: every writer is gone
            text = chunk.decode("utf-8", "replace")
            with self._lock:
                self._tail = (self._tail + text)[-self.LIMIT :]
            if self._mirror is not None:
                with contextlib.suppress(Exception):  # a dead console is not an error
                    self._mirror.write(text)
                    self._mirror.flush()

    def release(self) -> None:
        """Drop our write end so EOF can reach the drain thread."""
        fd, self._write_fd = self._write_fd, -1
        if fd >= 0:
            with contextlib.suppress(OSError):
                os.close(fd)

    def tail(self, limit: int = 300) -> str:
        """The last ``limit`` characters of stderr, squeezed onto one line."""
        if self._thread.is_alive():
            # a dead child closes the pipe, so EOF (and its final line) lands
            # almost at once; bounded so a live server cannot stall the caller
            self._thread.join(timeout=0.5)
        with self._lock:
            text = self._tail
        squeezed = " ".join(text.replace("\r\n", "\n").replace("\r", "\n").split())
        return squeezed[-limit:]

    def close(self) -> None:
        """Release both ends and stop the thread (idempotent, never raises).

        Order matters.  Drop the write end first so EOF can reach the drain
        thread and it can consume the final bytes, then join.  The read fd is
        closed only once the thread has exited: closing it under a blocked
        ``os.read`` frees the descriptor while the syscall still holds it, and
        a surviving writer (a grandchild that outlived teardown) can keep the
        thread blocked indefinitely.  In that rare case the fd is force-closed
        in a background daemon thread: on Windows ``os.close()`` on an fd
        being read by another thread can itself block, so doing it in a daemon
        thread avoids wedging the caller.  Pipe handles are scarce on Windows
        (per-process limit ~512), so a session connecting/disconnecting many
        MCP servers could exhaust handles if abandoned fds accumulate.  The
        drain thread's next ``os.read`` gets ``OSError`` (EBADF) and exits.
        """
        self.release()
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)
        fd, self._read_fd = self._read_fd, -1
        if fd >= 0:
            if not self._thread.is_alive():
                with contextlib.suppress(OSError):
                    os.close(fd)
            else:
                # Thread still blocked on os.read: close in a daemon thread
                # so a blocking os.close (Windows) does not wedge the caller.
                threading.Thread(
                    target=lambda: _suppress_oserror(os.close, fd),
                    daemon=True,
                    name="mcp-stderr-cleanup",
                ).start()


class MCPClient:
    """One connection to one MCP server; hides the official SDK.

    Use as an async context manager::

        async with MCPClient(config) as client:
            tools = await client.list_tools()
            result = await client.call_tool("search", {"q": "x"})

    All SDK exceptions propagate as-is (connection refused, protocol
    errors, ...); the manager/tool layer turns them into normal tool
    error strings.
    """

    def __init__(self, config: Any) -> None:
        from .config import MCPServerConfig

        self.config: MCPServerConfig = config
        self._client: Any = None
        self._http_client: Any = None
        self._errlog: _StderrTee | None = None
        # initialize-response instructions, captured at connect time
        self.instructions: str | None = None

    async def __aenter__(self) -> MCPClient:
        await self.connect()
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.close()

    def _stdio_env(self) -> dict[str, str] | None:
        """Child environment for the stdio transport.

        Two sources merge here: ``env`` names are resolved against THIS
        process (pass-through — the config never carries secret values),
        and ``env_values`` (object-form ``env``) go to the child verbatim,
        winning on collisions.  ``None`` when empty, which is what the SDK
        expects for "no extra variables" (it merges its own safe default
        set either way).
        """
        cfg = self.config
        env = {name: os.environ[name] for name in cfg.env if name in os.environ}
        env.update(cfg.env_values)
        return env or None

    def _transport(self) -> Any:
        """Build the SDK transport for this server's config."""
        cfg = self.config
        if cfg.transport not in ("stdio", "streamable-http", "sse"):
            raise ValueError(
                f"MCP server {cfg.name or '(unnamed)'!r}: unknown transport {cfg.transport!r}"
            )
        if cfg.transport == "stdio":
            # command is validated non-None by MCPServerConfig.validate
            assert cfg.command is not None
            env = self._stdio_env()
            # sys.stderr is resolved per connect: the TUI may have swapped it
            if self._errlog is not None:
                self._errlog.close()  # reconnect: retire the previous sink
            self._errlog = _StderrTee(sys.stderr)
            # cast: the SDK only ever passes errlog to subprocess (needs fileno)
            return stdio_client(
                StdioServerParameters(command=cfg.command, args=cfg.args, env=env),
                errlog=cast("Any", self._errlog),
            )
        # url is validated non-None by MCPServerConfig.validate for the
        # HTTP transports
        assert cfg.url is not None
        if cfg.transport == "streamable-http":
            if cfg.headers:
                self._http_client = httpx2.AsyncClient(headers=cfg.headers)
                return streamable_http_client(cfg.url, http_client=self._http_client)
            return streamable_http_client(cfg.url)
        if cfg.transport == "sse":
            return sse_client(cfg.url, headers=cfg.headers or None)
        # unreachable: the transport whitelist at the top rejects
        # everything else
        raise ValueError(
            f"MCP server {cfg.name!r}: unknown transport {cfg.transport!r}"
        )  # pragma: no cover

    async def connect(self) -> None:
        """Establish the connection (spawn process / open HTTP session)."""
        _require_sdk()
        try:
            self._client = Client(
                server=self._transport(),
                read_timeout_seconds=self.config.timeout,
            )
            await self._client.__aenter__()
            # SDK Client exposes the server's instructions (None when the
            # server sent none or discovery skipped the handshake).
            self.instructions = getattr(self._client, "instructions", None)
        finally:
            # the child holds its own duplicate now, handshake or not; keeping
            # ours would stop EOF from ever reaching the drain thread
            if self._errlog is not None:
                self._errlog.release()

    async def close(self) -> None:
        """Tear down the connection (best effort, never raises)."""
        client, self._client = self._client, None
        if client is not None:
            with contextlib.suppress(Exception):  # teardown noise is not an error
                await client.__aexit__(None, None, None)
        http_client, self._http_client = self._http_client, None
        if http_client is not None:
            with contextlib.suppress(Exception):  # teardown noise is not an error
                await http_client.aclose()
        if self._errlog is not None:
            # kept, not cleared: stderr_tail() still answers after teardown
            self._errlog.close()

    def stderr_tail(self, limit: int = 300) -> str:
        """The server's captured stderr — the only clue to why it died.

        Keeps the LAST ``limit`` characters: the fatal line is at the end
        of a traceback, and the result is spliced into a one-line banner.
        """
        return self._errlog.tail(limit) if self._errlog is not None else ""

    async def list_tools(self) -> list[dict[str, Any]]:
        """tools/list — the server's tool descriptors as plain dicts."""
        _require_sdk()
        result = await self._client.list_tools()
        return [
            {
                "name": t.name,
                "description": t.description or "",
                "input_schema": t.input_schema if isinstance(t.input_schema, dict) else {},
            }
            for t in result.tools
        ]

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """tools/call — returns a plain dict (content blocks, structured
        content, is_error).  Server-reported failures surface as
        ``is_error=True``, NOT as exceptions."""
        _require_sdk()
        result = await self._client.call_tool(name, arguments or {})
        return {
            "content": [_content_block_to_dict(b) for b in result.content],
            "structured_content": result.structured_content,
            "is_error": bool(result.is_error),
        }


def _content_block_to_dict(block: Any) -> dict[str, Any]:
    """One MCP content block → plain dict (text/image/audio/resource/...)."""
    if hasattr(block, "model_dump"):
        return block.model_dump(exclude_none=True)
    return {"type": "unknown", "raw": str(block)}
