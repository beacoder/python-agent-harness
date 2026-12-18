"""Tests for the optional MCP integration (python_agent_harness/mcp/,
python_agent_harness/tools/mcp.py).

MCP is an OPTIONAL extra: the unit tests (config validation, tool
adapter, result normalization, config-file loading) never need the
SDK.  The integration tests that spawn a real MCP server through the
official SDK are skipped when the ``mcp`` extra is not installed.
"""

from __future__ import annotations

import base64
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root

from python_agent_harness.mcp.client import MCPClient, MCPUnavailableError, _StderrTee
from python_agent_harness.mcp.config import MCPConfig, MCPServerConfig
from python_agent_harness.mcp.manager import (
    TEARDOWN_TIMEOUT,
    MCPManager,
    MCPToolSpec,
    _prefer_diagnostic,
    describe_error,
    failure_message,
)
from python_agent_harness.session import config
from python_agent_harness.session.session import Session
from python_agent_harness.tools import mcp as mcp_mod
from python_agent_harness.tools.base import PendingToolResult, ToolResult
from python_agent_harness.tools.mcp import (
    MCPTool,
    mcp_tool_name,
    mcp_tools_from_manager,
    normalize_mcp_result,
)
from tests.support import session_sandbox  # noqa: F401,E402  (side-effect: redirect SESSION_DIR)
from tests.support.agent_test_utils import RecordingSession

try:
    import mcp  # noqa: F401

    HAS_MCP_SDK = True
except ImportError:
    HAS_MCP_SDK = False

FAKE_SERVER = Path(__file__).resolve().parents[1] / "support" / "fake_mcp_server.py"


def demo_config(**overrides: object) -> MCPConfig:
    """A stdio config pointing at the fake JSON-RPC server."""
    params = {
        "name": "demo",
        "transport": "stdio",
        "command": sys.executable,
        "args": [str(FAKE_SERVER)],
        "timeout": 15,
    }
    params.update(overrides)
    return MCPConfig(servers={"demo": MCPServerConfig(**params)})


class TestMCPConfig(unittest.TestCase):
    """MCPServerConfig / MCPConfig parsing and validation."""

    def test_from_dict_stdio(self):
        cfg = MCPConfig.from_dict(
            {"srv": {"command": "npx", "args": ["-y", "srv"], "env": ["GITHUB_TOKEN"]}}
        )
        server = cfg.servers["srv"]
        self.assertEqual(server.transport, "stdio")
        self.assertEqual(server.command, "npx")
        self.assertEqual(server.args, ["-y", "srv"])
        self.assertEqual(server.env, ["GITHUB_TOKEN"])
        self.assertTrue(server.enabled)

    def test_from_dict_env_object_sets_values(self):
        """Object-form `env` (the style other MCP clients use) carries
        explicit values into the child environment; list-form stays
        pass-through-by-name."""
        cfg = MCPConfig.from_dict(
            {"srv": {"command": "uvx", "args": ["srv"], "env": {"BLENDER_HOST": "localhost"}}}
        )
        server = cfg.servers["srv"]
        self.assertEqual(server.env_values, {"BLENDER_HOST": "localhost"})
        self.assertEqual(server.env, [])

    def test_from_dict_streamable_http(self):
        cfg = MCPConfig.from_dict(
            {
                "remote": {
                    "transport": "streamable-http",
                    "url": "http://localhost:8000/mcp",
                    "headers": {"Authorization": "Bearer x"},
                    "parallel": True,
                    "timeout": 5,
                    "enabled": False,
                }
            }
        )
        server = cfg.servers["remote"]
        self.assertEqual(server.url, "http://localhost:8000/mcp")
        self.assertEqual(server.headers, {"Authorization": "Bearer x"})
        self.assertTrue(server.parallel)
        self.assertEqual(server.timeout, 5)
        self.assertFalse(server.enabled)

    def test_validate_rejects_non_list_or_object_env(self):
        """A bare string would iterate into characters and pass through
        nonsense names."""
        for bad in ("GITHUB_TOKEN", 5, True):
            with self.subTest(env=bad), self.assertRaisesRegex(ValueError, "env"):
                MCPConfig.from_dict({"srv": {"command": "x", "env": bad}})

    def test_validate_stdio_requires_command(self):
        with self.assertRaises(ValueError):
            MCPConfig.from_dict({"srv": {"transport": "stdio"}})

    def test_validate_http_requires_url(self):
        with self.assertRaises(ValueError):
            MCPConfig.from_dict({"srv": {"transport": "streamable-http"}})

    def test_validate_unknown_transport(self):
        with self.assertRaises(ValueError):
            MCPConfig.from_dict({"srv": {"transport": "carrier-pigeon", "command": "x"}})

    def test_validate_non_object_server(self):
        with self.assertRaises(ValueError):
            MCPConfig.from_dict({"srv": "npx"})

    def test_validate_rejects_bad_timeout(self):
        # each would otherwise pass config load and only fail mid-run in
        # ``time.monotonic() + timeout`` / the SDK read timeout
        for bad in ("30", True, False, 0, -1, float("nan"), float("inf"), [5]):
            with self.subTest(timeout=bad), self.assertRaisesRegex(ValueError, "timeout"):
                MCPConfig.from_dict({"srv": {"command": "x", "timeout": bad}})

    def test_validate_accepts_numeric_or_missing_timeout(self):
        for ok in (None, 1, 2.5, 600):
            with self.subTest(timeout=ok):
                raw: dict = {"command": "x"}
                if ok is not None:
                    raw["timeout"] = ok
                cfg = MCPConfig.from_dict({"srv": raw})
                self.assertEqual(cfg.servers["srv"].timeout, ok)

    def test_empty_config(self):
        self.assertEqual(MCPConfig.from_dict(None).servers, {})
        self.assertEqual(MCPConfig().servers, {})

    def test_compact_construction_sets_name_from_key(self):
        """The design's point-14 API: MCPServerConfig without `name`,
        the MCPConfig dict key fills it in."""
        cfg = MCPConfig(
            servers={
                "github": MCPServerConfig(
                    transport="stdio",
                    command="npx",
                    args=["-y", "@modelcontextprotocol/server-github"],
                ),
            }
        )
        self.assertEqual(cfg.servers["github"].name, "github")
        self.assertEqual(cfg.servers["github"].command, "npx")

    def test_explicit_name_wins_over_key(self):
        cfg = MCPConfig(servers={"key": MCPServerConfig(name="real", command="x")})
        self.assertEqual(cfg.servers["key"].name, "real")


# smallest input the image sniffer accepts: the PNG signature plus padding
PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 8
PNG_B64 = base64.b64encode(PNG).decode()


def _image_bytes(part) -> bytes:
    """Decoded bytes of an MCP ImagePart (held as a data URL)."""
    return base64.b64decode(part.url.split(",", 1)[1])


class TestNormalizeMCPResult(unittest.TestCase):
    """MCP CallToolResult dicts → harness tool-result strings."""

    def test_text_block(self):
        result = {"content": [{"type": "text", "text": "hello"}], "is_error": False}
        self.assertEqual(normalize_mcp_result(result), "hello")

    def test_multiple_blocks_joined(self):
        result = {
            "content": [
                {"type": "text", "text": "a"},
                {"type": "text", "text": "b"},
            ],
            "is_error": False,
        }
        self.assertEqual(normalize_mcp_result(result), "a\nb")

    def test_image_passthrough_and_audio_placeholder(self):
        from python_agent_harness.core.models import ImagePart

        result = {
            "content": [
                {"type": "image", "data": PNG_B64, "mime_type": "image/png"},
                {"type": "audio", "data": "QUJD", "mime_type": "audio/wav"},
            ],
            "is_error": False,
        }
        out = normalize_mcp_result(result)
        self.assertIsInstance(out, ToolResult)
        self.assertIn(f"[image: image/png, {len(PNG)} bytes]", out)
        self.assertIn("audio omitted", out)
        (img,) = out.parts
        self.assertIsInstance(img, ImagePart)
        self.assertEqual(_image_bytes(img), PNG)
        self.assertEqual(img.media_type, "image/png")

    def test_image_held_once_as_data_url(self):
        """Only the base64 data URL is kept, not the raw bytes too."""
        out = normalize_mcp_result({"content": [{"type": "image", "data": PNG_B64}]})
        (img,) = out.parts
        self.assertIsNone(img.data)
        self.assertEqual(img.to_api()["image_url"]["url"], f"data:image/png;base64,{PNG_B64}")

    def test_image_block_bad_base64_degrades_to_placeholder(self):
        result = {
            "content": [{"type": "image", "data": "!!!not-base64!!!", "mime_type": "image/png"}],
            "is_error": False,
        }
        out = normalize_mcp_result(result)
        self.assertNotIsInstance(out, ToolResult)
        self.assertIn("image omitted", out)

    def test_image_only_result(self):
        result = {
            "content": [{"type": "image", "data": PNG_B64, "mime_type": "image/png"}],
            "is_error": False,
        }
        out = normalize_mcp_result(result)
        self.assertIsInstance(out, ToolResult)
        self.assertEqual(str(out), f"[image: image/png, {len(PNG)} bytes]")
        self.assertEqual(len(out.parts), 1)

    def test_error_result_with_image_omits_images(self):
        result = {
            "content": [{"type": "image", "data": PNG_B64, "mime_type": "image/png"}],
            "is_error": True,
        }
        out = normalize_mcp_result(result)
        self.assertNotIsInstance(out, ToolResult)
        self.assertTrue(out.startswith("Error:"))
        self.assertIn("image omitted", out)
        self.assertIn("tool reported an error", out)
        self.assertNotIn("[image:", out)

    def test_image_block_non_string_data_omitted(self):
        for data in (PNG_B64.encode(), 123, [PNG_B64]):
            result = {"content": [{"type": "image", "data": data, "mime_type": "image/png"}]}
            out = normalize_mcp_result(result)
            self.assertNotIsInstance(out, ToolResult, data)
            self.assertIn("not a base64 string", out)

    def test_oversized_image_rejected_before_decoding(self):
        from python_agent_harness.tools import mcp as mcp_mod

        data = base64.b64encode(PNG + b"x" * 3).decode()  # 19 bytes
        result = {"content": [{"type": "image", "data": data, "mime_type": "image/png"}]}
        with (
            mock.patch.object(mcp_mod, "MCP_MAX_IMAGE_BYTES", 18),
            mock.patch.object(mcp_mod.base64, "b64decode") as decode,
        ):
            out = normalize_mcp_result(result)
        decode.assert_not_called()
        self.assertIn("19 bytes exceeds 18 byte limit", out)

    def test_image_at_size_limit_attached(self):
        """Padding chars carry no data: an image exactly at the limit fits."""
        from python_agent_harness.tools import mcp as mcp_mod

        for extra in (0, 1, 2):  # 16/17/18 bytes: "==", "=", no padding
            raw = PNG + b"x" * extra
            data = base64.b64encode(raw).decode()
            result = {"content": [{"type": "image", "data": data, "mime_type": "image/png"}]}
            with mock.patch.object(mcp_mod, "MCP_MAX_IMAGE_BYTES", len(raw)):
                out = normalize_mcp_result(result)
            self.assertIsInstance(out, ToolResult, extra)

    def test_decoded_size_matches_wrapped_and_padded_input(self):
        from python_agent_harness.tools.mcp import _decoded_size

        for n in range(0, 200, 7):
            raw = b"y" * n
            for data in (base64.b64encode(raw).decode(), base64.encodebytes(raw).decode()):
                self.assertEqual(_decoded_size(data), n, (n, data[-6:]))

    def test_long_mime_type_truncated_in_placeholder(self):
        result = {"content": [{"type": "image", "data": "QUJD", "mime_type": "x" * 5000}]}
        out = normalize_mcp_result(result)
        self.assertLess(len(out), 200)

    def test_image_block_line_wrapped_base64_decodes(self):
        raw = PNG + b"x" * 100
        data = base64.encodebytes(raw).decode()  # wrapped at 76 chars
        self.assertIn("\n", data)
        result = {"content": [{"type": "image", "data": data, "mime_type": "image/png"}]}
        out = normalize_mcp_result(result)
        self.assertIsInstance(out, ToolResult)
        self.assertEqual(_image_bytes(out.parts[0]), raw)

    def test_non_image_bytes_omitted_whatever_the_label(self):
        """Valid base64 that is not an image must never be attached."""
        for raw in (b"ABC", b"<svg xmlns='http://www.w3.org/2000/svg'/>", b"%PDF-1.7"):
            data = base64.b64encode(raw).decode()
            result = {"content": [{"type": "image", "data": data, "mime_type": "image/png"}]}
            out = normalize_mcp_result(result)
            self.assertNotIsInstance(out, ToolResult, raw)
            self.assertIn("not a PNG/JPEG/GIF/WebP image", out)

    def test_sniffed_type_overrides_label(self):
        """A JPEG labelled image/png is sent as image/jpeg."""
        jpeg = b"\xff\xd8\xff\xe0" + b"\x00" * 12
        data = base64.b64encode(jpeg).decode()
        result = {"content": [{"type": "image", "data": data, "mime_type": "image/png"}]}
        out = normalize_mcp_result(result)
        self.assertEqual(out.parts[0].media_type, "image/jpeg")
        self.assertIn("[image: image/jpeg,", out)

    def test_one_detector_and_limit_for_every_image_source(self):
        """MCP shares Read's magic-byte detector and 20 MiB limit."""
        from python_agent_harness.io import attachments
        from python_agent_harness.tools import mcp as mcp_mod

        self.assertIs(mcp_mod.sniff_image_type, attachments.sniff_image_type)
        self.assertEqual(mcp_mod.MCP_MAX_IMAGE_BYTES, attachments.MAX_IMAGE_SIZE)
        self.assertEqual(mcp_mod.MCP_MAX_IMAGE_BYTES, 20 * 1024 * 1024)

    def test_riff_audio_labelled_image_omitted(self):
        wav = base64.b64encode(b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 24).decode()
        out = normalize_mcp_result(
            {"content": [{"type": "image", "data": wav, "mime_type": "image/webp"}]}
        )
        self.assertNotIsInstance(out, ToolResult)
        self.assertIn("not a PNG/JPEG/GIF/WebP image", out)

    def test_image_over_5mib_attached(self):
        """No provider-specific 5 MiB cap: anything up to 20 MiB passes."""
        raw = PNG + b"\x00" * (6 * 1024 * 1024)
        out = normalize_mcp_result(
            {"content": [{"type": "image", "data": base64.b64encode(raw).decode()}]}
        )
        self.assertIsInstance(out, ToolResult)

    def test_resource_link_rendered_not_fetched(self):
        """A link is a pointer: rendered as text, never downloaded."""
        result = {
            "content": [
                {
                    "type": "resource_link",
                    "uri": "https://example.com/shot.png",
                    "name": "shot",
                    "mime_type": "image/png",
                }
            ],
            "is_error": False,
        }
        with mock.patch("httpx.Client", side_effect=AssertionError("network used")):
            out = normalize_mcp_result(result)
        self.assertNotIsInstance(out, ToolResult)
        self.assertEqual(out, "[resource link: https://example.com/shot.png (image/png)]")

    def test_resource_link_without_mime(self):
        result = {
            "content": [{"type": "resource_link", "uri": "file:///tmp/x.txt", "name": "x"}],
            "is_error": False,
        }
        self.assertEqual(normalize_mcp_result(result), "[resource link: file:///tmp/x.txt]")

    def test_image_block_url_ignored(self):
        """A non-spec ``url`` on an image block is never fetched."""
        result = {
            "content": [{"type": "image", "url": "https://example.com/shot.png"}],
            "is_error": False,
        }
        with mock.patch("httpx.Client", side_effect=AssertionError("network used")):
            out = normalize_mcp_result(result)
        self.assertNotIsInstance(out, ToolResult)
        self.assertIn("image omitted", out)

    def test_embedded_text_resource(self):
        result = {
            "content": [
                {
                    "type": "resource",
                    "resource": {"uri": "file:///a", "mime_type": "text/plain", "text": "body"},
                }
            ],
            "is_error": False,
        }
        self.assertEqual(
            normalize_mcp_result(result), "[embedded resource: [resource file:///a]\nbody]"
        )

    def test_structured_content_json(self):
        result = {
            "content": [{"type": "text", "text": "line1"}],
            "structured_content": {"count": 1},
            "is_error": False,
        }
        self.assertEqual(normalize_mcp_result(result), 'line1\n{"count": 1}')

    def test_embedded_blob_resource(self):
        result = {
            "content": [
                {
                    "type": "resource",
                    "resource": {
                        "uri": "file:///b",
                        "mime_type": "application/octet-stream",
                        "blob": "QUJD",
                    },
                }
            ],
            "is_error": False,
        }
        self.assertEqual(
            normalize_mcp_result(result),
            "[embedded resource: [resource file:///b omitted: "
            "mimeType=application/octet-stream, 4 chars]]",
        )

    def test_resource_without_contents(self):
        result = {"content": [{"type": "resource"}], "is_error": False}
        self.assertIn("(no uri)", normalize_mcp_result(result))

    @unittest.skipUnless(HAS_MCP_SDK, "requires the optional `mcp` extra")
    def test_sdk_resource_shapes(self):
        """The shapes above are what the SDK's model_dump really produces."""
        import mcp.types as t

        from python_agent_harness.mcp.client import _content_block_to_dict

        blocks = [
            t.ResourceLink(
                type="resource_link",
                uri="https://example.com/a.png",
                name="a",
                mime_type="image/png",
            ),
            t.EmbeddedResource(
                type="resource", resource=t.TextResourceContents(uri="file:///a", text="body")
            ),
            t.EmbeddedResource(
                type="resource",
                resource=t.BlobResourceContents(
                    uri="file:///b", blob="QUJD", mime_type="application/octet-stream"
                ),
            ),
        ]
        result = {"content": [_content_block_to_dict(b) for b in blocks], "is_error": False}
        self.assertEqual(
            normalize_mcp_result(result),
            "[resource link: https://example.com/a.png (image/png)]\n"
            "[embedded resource: [resource file:///a]\nbody]\n"
            "[embedded resource: [resource file:///b omitted: "
            "mimeType=application/octet-stream, 4 chars]]",
        )

    def test_unknown_block_type(self):
        result = {"content": [{"type": "weird", "x": 1}], "is_error": False}
        self.assertIn("weird", normalize_mcp_result(result))

    def test_non_dict_content(self):
        result = {"content": ["raw"], "is_error": False}
        self.assertEqual(normalize_mcp_result(result), "raw")

    def test_server_error_prefix(self):
        result = {"content": [{"type": "text", "text": "boom"}], "is_error": True}
        text = normalize_mcp_result(result)
        self.assertTrue(text.startswith("Error: MCP tool reported an error"), text)
        self.assertIn("boom", text)

    def test_empty_result(self):
        self.assertEqual(normalize_mcp_result({"content": [], "is_error": False}), "(no result)")

    def test_content_block_fallback(self):
        """Non-pydantic content blocks degrade to a readable dict."""
        from python_agent_harness.mcp.client import _content_block_to_dict

        self.assertEqual(_content_block_to_dict(42), {"type": "unknown", "raw": "42"})


class _FakeManager:
    """Stand-in for MCPManager: no SDK, no threads, scripted results."""

    def __init__(self, results: dict | None = None, errors: dict | None = None) -> None:
        self.calls: list[tuple[str, str, dict]] = []
        self.results = results or {}
        self.errors = errors or {}

    def call_tool(
        self, server: str, tool: str, arguments: dict, timeout=None, cancel_check=None
    ) -> dict:
        self.calls.append((server, tool, arguments))
        if tool in self.errors:
            raise self.errors[tool]
        return self.results.get(
            tool, {"content": [], "structured_content": None, "is_error": False}
        )


class TestMCPTool(unittest.TestCase):
    """MCPTool adapter: namespacing, schema mapping, serial/parallel
    execution, error containment."""

    def spec(self, name: str = "search") -> MCPToolSpec:
        return MCPToolSpec(
            server="github",
            name=name,
            description="Search code",
            input_schema={
                "type": "object",
                "properties": {"q": {"type": "string"}},
                "required": ["q"],
            },
        )

    def test_name_namespaced(self):
        tool = MCPTool(self.spec(), _FakeManager())
        self.assertEqual(tool.name, "mcp__github__search")

    def test_same_tool_name_different_servers_do_not_collide(self):
        a = MCPTool(MCPToolSpec("github", "search", "d", {}), _FakeManager())
        b = MCPTool(MCPToolSpec("browser", "search", "d", {}), _FakeManager())
        self.assertNotEqual(a.name, b.name)

    def test_parameters_schema_mapped(self):
        tool = MCPTool(self.spec(), _FakeManager())
        self.assertEqual(tool.parameters["type"], "object")
        self.assertEqual(tool.parameters["properties"], {"q": {"type": "string"}})
        self.assertEqual(tool.parameters["required"], ["q"])

    def test_parameters_empty_schema(self):
        tool = MCPTool(MCPToolSpec("s", "t", "d", {}), _FakeManager())
        self.assertEqual(tool.parameters, {"type": "object"})

    def test_description_fallback(self):
        tool = MCPTool(MCPToolSpec("s", "t", "", {}), _FakeManager())
        self.assertIn("t", tool.description)
        self.assertIn("s", tool.description)

    def test_run_serial(self):
        manager = _FakeManager(
            results={"search": {"content": [{"type": "text", "text": "hits"}], "is_error": False}}
        )
        tool = MCPTool(self.spec(), manager)
        result = tool.run({"q": "x"}, None)
        self.assertIsInstance(result, str)
        self.assertEqual(result, "hits")
        self.assertEqual(manager.calls, [("github", "search", {"q": "x"})])

    def test_run_normalizes_server_error(self):
        manager = _FakeManager(
            results={"search": {"content": [{"type": "text", "text": "boom"}], "is_error": True}}
        )
        tool = MCPTool(self.spec(), manager)
        self.assertTrue(tool.run({"q": "x"}, None).startswith("Error:"))

    def test_run_contains_connection_error(self):
        manager = _FakeManager(errors={"search": ConnectionError("connection refused")})
        tool = MCPTool(self.spec(), manager)
        result = tool.run({"q": "x"}, None)
        self.assertTrue(result.startswith("Error: tool mcp__github__search failed"), result)
        self.assertIn("connection refused", result)

    def test_run_parallel_normalize_failure_still_delivers(self):
        """In parallel mode an exception while converting the result must
        become an error result, not skip deliver() and hang wait()."""
        from python_agent_harness.tools import mcp as mcp_mod

        tool = MCPTool(self.spec(), _FakeManager(), parallel=True)
        with mock.patch.object(mcp_mod, "normalize_mcp_result", side_effect=TypeError("bad")):
            pending = tool.run({"q": "x"}, None)
            self.assertIsInstance(pending, PendingToolResult)
            self.assertTrue(pending._event.wait(5), "deliver() was never called")
        result = pending.wait()
        self.assertTrue(result.startswith("Error: tool mcp__github__search failed"), result)
        self.assertIn("bad", result)

    def test_run_parallel_returns_pending(self):
        manager = _FakeManager(
            results={"search": {"content": [{"type": "text", "text": "ok"}], "is_error": False}}
        )
        tool = MCPTool(self.spec(), manager, parallel=True)
        result = tool.run({"q": "x"}, None)
        self.assertIsInstance(result, PendingToolResult)
        self.assertEqual(result.wait(), "ok")

    def test_run_parallel_error_contained(self):
        manager = _FakeManager(errors={"search": TimeoutError("timed out after 5s")})
        tool = MCPTool(self.spec(), manager, parallel=True)
        result = tool.run({"q": "x"}, None)
        self.assertIsInstance(result, PendingToolResult)
        text = result.wait()
        self.assertTrue(text.startswith("Error: tool mcp__github__search failed"), text)
        self.assertIn("timed out", text)

    def test_run_wrong_type_returns_error(self):
        """Validation rejects a parameter whose type does not match the schema."""
        tool = MCPTool(self.spec(), _FakeManager())
        result = tool.run({"q": 123}, None)
        self.assertIsInstance(result, str)
        self.assertIn("expects type string", result)

    def _typed_tool(self, prop: dict, required: bool = False) -> tuple[MCPTool, _FakeManager]:
        schema: dict = {"type": "object", "properties": {"x": prop}}
        if required:
            schema["required"] = ["x"]
        manager = _FakeManager()
        return MCPTool(MCPToolSpec("s", "t", "d", schema), manager), manager

    def test_validation_accepts_type_list(self):
        tool, manager = self._typed_tool({"type": ["string", "null"]})
        tool.run({"x": "a"}, None)
        tool.run({"x": None}, None)
        self.assertEqual(len(manager.calls), 2)
        result = tool.run({"x": [1]}, None)
        self.assertIn("expects type string | null", result)
        self.assertEqual(len(manager.calls), 2)

    def test_validation_lets_null_through_for_optional_field(self):
        tool, manager = self._typed_tool({"type": "string"})
        tool.run({"x": None}, None)
        self.assertEqual(len(manager.calls), 1)

    def test_validation_rejects_null_for_required_field(self):
        tool, manager = self._typed_tool({"type": "string"}, required=True)
        self.assertIn("expects type string", tool.run({"x": None}, None))
        self.assertEqual(manager.calls, [])

    def test_validation_integer_accepts_integral_float_only(self):
        tool, manager = self._typed_tool({"type": "integer"})
        tool.run({"x": 5.0}, None)
        self.assertEqual(len(manager.calls), 1)
        self.assertIn("expects type integer", tool.run({"x": 5.5}, None))
        self.assertIn("expects type integer", tool.run({"x": True}, None))

    def test_validation_leaves_string_coercion_to_server(self):
        for json_type in ("integer", "number", "boolean"):
            tool, manager = self._typed_tool({"type": json_type})
            tool.run({"x": "5"}, None)
            self.assertEqual(len(manager.calls), 1, json_type)

    def test_validation_rejects_string_for_structural_types(self):
        for json_type in ("array", "object"):
            tool, manager = self._typed_tool({"type": json_type})
            self.assertIn(f"expects type {json_type}", tool.run({"x": "[]"}, None))
            self.assertEqual(manager.calls, [])

    def test_mcp_tool_name_helper(self):
        self.assertEqual(mcp_tool_name("github", "search"), "mcp__github__search")


class TestToolsFromManager(unittest.TestCase):
    """mcp_tools_from_manager maps discovered specs + server config
    (parallel/timeout) onto MCPTool instances."""

    def test_concurrency_flags_from_server_config(self):
        manager = MCPManager(
            MCPConfig(
                servers={
                    "ro": MCPServerConfig(name="ro", command="x", parallel=True, timeout=7),
                    "rw": MCPServerConfig(name="rw", command="x"),
                }
            )
        )
        manager._tools["ro__search"] = MCPToolSpec("ro", "search", "d", {})
        manager._tools["rw__write"] = MCPToolSpec("rw", "write", "d", {})
        tools = {t.name: t for t in mcp_tools_from_manager(manager)}
        self.assertTrue(tools["mcp__ro__search"]._parallel)
        self.assertEqual(tools["mcp__ro__search"]._timeout, 7)
        self.assertFalse(tools["mcp__rw__write"]._parallel)

    def test_empty_manager_yields_no_tools(self):
        self.assertEqual(mcp_tools_from_manager(MCPManager()), [])


class TestLoadMCPConfig(unittest.TestCase):
    """Config-file loading (config.load_mcp_config)."""

    def write_config(self, content: str) -> str:
        fd, path = tempfile.mkstemp(suffix=".json")
        os.close(fd)
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        return path

    def test_no_mcp_section(self):
        path = self.write_config('{"llm": {"model": "x"}}')
        try:
            self.assertEqual(config.load_mcp_config(path).servers, {})
        finally:
            os.unlink(path)

    def test_servers_parsed(self):
        path = self.write_config(
            json.dumps({"mcp": {"servers": {"gh": {"command": "npx", "args": ["-y", "srv"]}}}})
        )
        try:
            cfg = config.load_mcp_config(path)
            self.assertIn("gh", cfg.servers)
            self.assertEqual(cfg.servers["gh"].command, "npx")
            self.assertEqual(cfg.servers["gh"].args, ["-y", "srv"])
        finally:
            os.unlink(path)

    def test_malformed_server_raises(self):
        path = self.write_config(json.dumps({"mcp": {"servers": {"gh": "npx"}}}))
        try:
            with self.assertRaises(ValueError):
                config.load_mcp_config(path)
        finally:
            os.unlink(path)

    def test_malformed_section_raises(self):
        path = self.write_config(json.dumps({"mcp": ["not", "an", "object"]}))
        try:
            with self.assertRaises(ValueError):
                config.load_mcp_config(path)
        finally:
            os.unlink(path)

    def test_config_template_roundtrip(self):
        """`config --init` template must parse, and its example servers
        must be disabled (never auto-connected).  The blender-mcp example
        doubles as the object-form `env` documentation, so pin it."""
        path = self.write_config(config.render_config_template("/tmp/x.json"))
        try:
            cfg = config.load_mcp_config(path)
            self.assertIn("chrome", cfg.servers)
            self.assertFalse(cfg.servers["chrome"].enabled)
            blender = cfg.servers["blender-mcp"]
            self.assertFalse(blender.enabled)
            self.assertEqual(blender.command, "uvx")
            self.assertEqual(blender.args, ["mcp-for-blender"])
            self.assertEqual(
                blender.env_values, {"BLENDER_HOST": "localhost", "BLENDER_PORT": "9876"}
            )
        finally:
            os.unlink(path)

    def test_object_env_from_config_file(self):
        """The Claude-Desktop-style block survives config-file loading:
        dict-valued `env` becomes explicit child-env values."""
        path = self.write_config(
            json.dumps(
                {
                    "mcp": {
                        "servers": {
                            "blender-mcp": {
                                "command": "uvx",
                                "args": ["mcp-for-blender"],
                                "env": {"BLENDER_HOST": "localhost", "BLENDER_PORT": "9876"},
                            }
                        }
                    }
                }
            )
        )
        try:
            server = config.load_mcp_config(path).servers["blender-mcp"]
            self.assertEqual(
                server.env_values, {"BLENDER_HOST": "localhost", "BLENDER_PORT": "9876"}
            )
        finally:
            os.unlink(path)


class TestStdioEnvBuild(unittest.TestCase):
    """MCPClient._stdio_env merges the two env sources: pass-through
    names resolved from THIS process and explicit env_values from the
    config (object-form `env`).  SDK-free."""

    def test_passthrough_names_resolved_from_process(self):
        with mock.patch.dict(os.environ, {"SECRET": "v"}):
            client = MCPClient(MCPServerConfig(name="s", command="x", env=["SECRET", "ABSENT"]))
            self.assertEqual(client._stdio_env(), {"SECRET": "v"})

    def test_values_win_over_passthrough(self):
        """Explicit config values take precedence on a name collision."""
        with mock.patch.dict(os.environ, {"SECRET": "from-process"}):
            client = MCPClient(
                MCPServerConfig(
                    name="s", command="x", env=["SECRET"], env_values={"SECRET": "from-config"}
                )
            )
            self.assertEqual(client._stdio_env(), {"SECRET": "from-config"})

    def test_values_only(self):
        client = MCPClient(
            MCPServerConfig(name="s", command="x", env_values={"BLENDER_HOST": "localhost"})
        )
        self.assertEqual(client._stdio_env(), {"BLENDER_HOST": "localhost"})

    def test_empty_env_returns_none(self):
        """None (not {}) is what the SDK expects for "no extra variables"."""
        client = MCPClient(MCPServerConfig(name="s", command="x"))
        self.assertIsNone(client._stdio_env())


class TestSDKUnavailable(unittest.TestCase):
    """The SDK-missing path: MCPUnavailableError surfaces per-server as
    a connect failure, never crashing the session.  Runs with or
    without the SDK installed."""

    def test_require_sdk_raises(self):
        import python_agent_harness.mcp.client as mc

        with (
            mock.patch.object(mc, "_MCP_AVAILABLE", False),
            self.assertRaises(MCPUnavailableError),
        ):
            mc._require_sdk()

    def test_connect_all_reports_sdk_missing(self):
        import python_agent_harness.mcp.client as mc

        manager = MCPManager(demo_config())
        try:
            with mock.patch.object(mc, "_MCP_AVAILABLE", False):
                failures = manager.connect_all()
            self.assertEqual(len(failures), 1)
            self.assertIn("mcp", failures[0][1].lower())
            self.assertEqual(manager.connected, [])
            self.assertEqual(manager.discover_tools(), [])
        finally:
            manager.close_all()


@unittest.skipUnless(HAS_MCP_SDK, "requires the optional `mcp` extra")
class TestMCPManagerIntegration(unittest.TestCase):
    """End-to-end through the official SDK + the fake stdio server."""

    def setUp(self) -> None:
        self.manager = MCPManager(demo_config())

    def tearDown(self) -> None:
        self.manager.close_all()

    def test_connect_discover_call_roundtrip(self):
        failures = self.manager.connect_all()
        self.assertEqual(failures, [], failures)
        self.assertEqual(self.manager.connected, ["demo"])
        # connect_all is idempotent: reconnecting leaves the session alone
        self.assertEqual(self.manager.connect_all(), [])

        specs = self.manager.discover_tools()
        names = {(s.server, s.name) for s in specs}
        self.assertIn(("demo", "echo"), names)
        self.assertIn(("demo", "fail"), names)
        self.assertIn(("demo", "rich"), names)
        # discovery happens ONCE per session, not per turn
        self.assertEqual(self.manager.discover_tools(), [])

        result = self.manager.call_tool("demo", "echo", {"text": "hi"})
        self.assertFalse(result["is_error"])
        self.assertEqual(result["content"][0]["text"], "echo:hi")

        # server-reported failures come back as is_error, not exceptions
        result = self.manager.call_tool("demo", "fail", {})
        self.assertTrue(result["is_error"])

    def test_tool_adapter_end_to_end(self):
        self.manager.connect_all()
        self.manager.discover_tools()
        tools = {t.name: t for t in mcp_tools_from_manager(self.manager)}
        echo = tools["mcp__demo__echo"]
        self.assertEqual(echo.run({"text": "yo"}, None), "echo:yo")
        rich = tools["mcp__demo__rich"]
        text = rich.run({}, None)
        self.assertIn("line1", text)
        self.assertIn("[image: image/png,", text)
        self.assertIn('"count": 1', text)
        self.assertEqual(len(text.parts), 1)
        fail = tools["mcp__demo__fail"]
        self.assertTrue(fail.run({}, None).startswith("Error:"))

    def test_disconnect_drops_tools_and_calls(self):
        self.manager.connect_all()
        self.manager.discover_tools()
        names = {(s.server, s.name) for s in self.manager.tool_specs()}
        self.assertIn(("demo", "echo"), names)
        self.manager.disconnect("demo")
        self.assertEqual(self.manager.connected, [])
        self.assertEqual(self.manager.tool_specs(), [])
        with self.assertRaises(ConnectionError):
            self.manager.call_tool("demo", "echo", {})

    def test_connect_failure_is_reported_not_raised(self):
        bad = MCPManager(
            MCPConfig(
                servers={
                    "ghost": MCPServerConfig(
                        name="ghost",
                        command=sys.executable,
                        args=["-c", "import sys; sys.exit(1)"],
                        timeout=15,
                    )
                }
            )
        )
        try:
            failures = bad.connect_all()
            self.assertEqual(len(failures), 1)
            self.assertEqual(failures[0][0], "ghost")
            self.assertIn("failed to connect", failures[0][1])
            self.assertEqual(bad.connected, [])
        finally:
            bad.close_all()

    def test_disabled_server_not_connected(self):
        manager = MCPManager(demo_config(enabled=False))
        try:
            self.assertEqual(manager.connect_all(), [])
            self.assertEqual(manager.connected, [])
            self.assertEqual(manager.discover_tools(), [])
        finally:
            manager.close_all()

    def test_client_async_context_manager(self):
        """MCPClient is usable directly as an async context manager
        (the documented SDK-wrapper form), independent of MCPManager."""
        import asyncio

        from python_agent_harness.mcp.client import MCPClient

        config = demo_config().servers["demo"]

        async def run():
            async with MCPClient(config) as client:
                tools = await client.list_tools()
                result = await client.call_tool("echo", {"text": "x"})
                return tools, result

        tools, result = asyncio.run(run())
        names = {t["name"] for t in tools}
        self.assertIn("echo", names)
        self.assertIn("fail", names)
        self.assertEqual(result["content"][0]["text"], "echo:x")

    def test_transport_selection(self):
        """Transport construction: streamable-http with headers, sse,
        stdio with env passthrough, and an unknown transport rejected."""
        import asyncio

        from python_agent_harness.mcp.client import MCPClient

        cfg = MCPServerConfig(
            name="s",
            transport="streamable-http",
            url="http://example.com/mcp",
            headers={"Authorization": "Bearer t"},
        )
        client = MCPClient(cfg)
        try:
            self.assertIsNotNone(client._transport())
        finally:
            asyncio.run(client.close())
        sse = MCPClient(MCPServerConfig(name="s", transport="sse", url="http://example.com/sse"))
        self.assertIsNotNone(sse._transport())
        plain = MCPClient(
            MCPServerConfig(name="s", transport="streamable-http", url="http://example.com/mcp")
        )
        self.assertIsNotNone(plain._transport())
        stdio = MCPClient(
            MCPServerConfig(
                name="s", transport="stdio", command="echo", env=["PYTHONPATH", "NO_SUCH_VAR"]
            )
        )
        self.assertIsNotNone(stdio._transport())
        with self.assertRaises(ValueError):
            MCPClient(MCPServerConfig(name="s", transport="bogus"))._transport()

    def test_discovery_failure_recorded(self):
        """A server that connects but persistently fails tools/list is
        reported and left disconnected (recoverable by a later
        connect_all), never connected-but-broken."""
        self.manager.connect_all()
        with mock.patch(
            f"{MCPManager.__module__}.MCPClient.list_tools",
            side_effect=RuntimeError("boom"),
        ):
            specs = self.manager.discover_tools()
        self.assertEqual(specs, [])
        self.assertTrue(
            any("discovery failed" in err for _, err in self.manager.errors), self.manager.errors
        )
        self.assertEqual(self.manager.connected, [])

    def test_call_timeout_raises(self):
        """A server that never answers must raise TimeoutError within
        the configured timeout instead of hanging the agent loop."""
        self.manager.connect_all()
        started = time.monotonic()
        with self.assertRaises(TimeoutError):
            self.manager.call_tool("demo", "hang", {}, timeout=1)
        elapsed = time.monotonic() - started
        self.assertLess(elapsed, 30, f"timeout took too long: {elapsed:.1f}s")
        # the connection survives a timed-out call: the next call works
        result = self.manager.call_tool("demo", "echo", {"text": "still alive"})
        self.assertEqual(result["content"][0]["text"], "echo:still alive")


class TestMCPToolCallTimeout(unittest.TestCase):
    """The per-call timeout reaches the manager (unit level)."""

    def test_timeout_passed_through(self):
        manager = _FakeManager(
            results={"echo": {"content": [{"type": "text", "text": "ok"}], "is_error": False}}
        )
        tool = MCPTool(MCPToolSpec("s", "echo", "d", {}), manager, parallel=False, timeout=3.5)
        self.assertEqual(tool.run({}, None), "ok")
        self.assertEqual(manager.calls, [("s", "echo", {})])


class _BlockingManager:
    """call_tool blocks on server "slow" until released; other servers answer at once."""

    def __init__(self) -> None:
        self.release = threading.Event()
        self.calls: list[tuple[str, float | None]] = []
        self.lock = threading.Lock()

    def call_tool(self, server, tool, arguments, timeout=None, cancel_check=None) -> dict:
        with self.lock:
            self.calls.append((server, timeout))
        if server.startswith("slow"):
            self.release.wait(10)
        return {"content": [{"type": "text", "text": server}], "is_error": False}


class _Ctx:
    def __init__(self, cancel_event=None) -> None:
        self.cancel_event = cancel_event


class TestMCPParallelPool(unittest.TestCase):
    """Background MCP calls: bounded per server, daemon workers, deadline
    and cancel checks, guaranteed delivery."""

    def setUp(self) -> None:
        # fresh pools per test so a small patched cap takes effect
        self._saved = dict(mcp_mod._pools)
        mcp_mod._pools.clear()

    def tearDown(self) -> None:
        mcp_mod._pools.clear()
        mcp_mod._pools.update(self._saved)

    def tool(self, server: str, manager, timeout: float | None = None) -> MCPTool:
        return MCPTool(MCPToolSpec(server, "t", "d", {}), manager, parallel=True, timeout=timeout)

    def test_threads_bounded_per_server(self):
        manager = _BlockingManager()
        server = "slow-bounded"  # unique: workers of other tests' pools outlive them
        tool = self.tool(server, manager)
        try:
            pendings = [tool.run({}, None) for _ in range(20)]
            time.sleep(0.3)
            names = [t.name for t in threading.enumerate() if t.name.startswith(f"mcp-{server}-")]
            self.assertEqual(len(names), mcp_mod.MCP_MAX_PARALLEL_THREADS)
            self.assertEqual(len(manager.calls), mcp_mod.MCP_MAX_PARALLEL_THREADS)
        finally:
            manager.release.set()
        self.assertEqual([p.wait() for p in pendings], [server] * 20)

    def test_wedged_server_does_not_block_other_servers(self):
        manager = _BlockingManager()
        slow = self.tool("slow", manager)
        try:
            for _ in range(mcp_mod.MCP_MAX_PARALLEL_THREADS + 2):
                slow.run({}, None)
            fast = self.tool("fast", manager).run({}, None)
            self.assertTrue(fast._event.wait(2), "healthy server starved by a wedged one")
            self.assertEqual(fast.wait(), "fast")
        finally:
            manager.release.set()

    def test_queue_time_counts_against_timeout(self):
        manager = _BlockingManager()
        with mock.patch.object(mcp_mod, "MCP_MAX_PARALLEL_THREADS", 1):
            tool = self.tool("slow", manager, timeout=0.2)
            first = tool.run({}, None)
            queued = tool.run({}, None)
            time.sleep(0.4)
            manager.release.set()
            self.assertEqual(first.wait(), "slow")
            result = queued.wait()
        self.assertIn("timed out after 0.2s while queued", result)
        self.assertEqual(len(manager.calls), 1)  # the queued call never reached the server
        # (t + 0.2) - t can round above 0.2 when Windows' coarse monotonic() does not tick
        self.assertLessEqual(manager.calls[0][1], 0.2 + 1e-9)

    def test_remaining_timeout_passed_to_manager(self):
        manager = _BlockingManager()
        manager.release.set()
        self.tool("s", manager, timeout=5.0).run({}, None).wait()
        ((_, timeout),) = manager.calls
        self.assertGreater(timeout, 4.0)
        self.assertLessEqual(timeout, 5.0 + 1e-9)  # float rounding, see above

    def test_cancelled_before_start_skips_server(self):
        manager = _BlockingManager()
        event = threading.Event()
        event.set()
        result = self.tool("s", manager).run({}, _Ctx(event)).wait()
        self.assertIn("MCP call cancelled", result)
        self.assertEqual(manager.calls, [])

    def test_serial_cancelled_before_start_skips_server(self):
        manager = _BlockingManager()
        event = threading.Event()
        event.set()
        tool = MCPTool(MCPToolSpec("s", "t", "d", {}), manager)
        self.assertIn("MCP call cancelled", tool.run({}, _Ctx(event)))
        self.assertEqual(manager.calls, [])

    def test_error_reading_ctx_is_delivered(self):
        class BadCtx:
            @property
            def cancel_event(self):
                raise RuntimeError("no session")

        pending = self.tool("s", _BlockingManager()).run({}, BadCtx())
        self.assertTrue(pending._event.wait(2), "deliver() was never called")
        self.assertIn("no session", pending.wait())

    def test_error_escaping_execute_is_delivered(self):
        tool = self.tool("s", _BlockingManager())
        with mock.patch.object(MCPTool, "_execute", side_effect=RuntimeError("boom")):
            pending = tool.run({}, None)
            self.assertTrue(pending._event.wait(2), "deliver() was never called")
        self.assertEqual(pending.wait(), "Error: tool mcp__s__t failed — boom")

    def test_worker_survives_failing_job(self):
        pool = mcp_mod._DaemonPool(1, "mcp-test")
        done = threading.Event()
        pool.submit(lambda: 1 / 0)
        pool.submit(done.set)
        self.assertTrue(done.wait(2))

    def test_wedged_call_does_not_block_interpreter_exit(self):
        code = (
            "import threading\n"
            "from python_agent_harness.tools import mcp\n"
            "mcp._pool_for('s').submit(threading.Event().wait)\n"
        )
        repo = str(Path(__file__).resolve().parents[2])
        start = time.monotonic()
        proc = subprocess.run(
            [sys.executable, "-c", code], cwd=repo, timeout=30, capture_output=True, text=True
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertLess(time.monotonic() - start, 15)


class TestConnectFailureCleanup(unittest.TestCase):
    """A failed connect must close the MCP client: connect() may have
    spawned the server process / opened an HTTP session before failing,
    and dropping the client without close() orphans it."""

    def test_failed_connect_closes_client(self):
        import python_agent_harness.mcp.manager as mgr_mod

        closed: list[bool] = []

        class BoomClient:
            def __init__(self, config):
                self.config = config

            async def connect(self):
                raise RuntimeError("boom")

            async def close(self):
                closed.append(True)

            def stderr_tail(self, limit=600):
                return ""

        manager = MCPManager(
            MCPConfig(servers={"ghost": MCPServerConfig(name="ghost", command="true", timeout=5)})
        )
        try:
            with mock.patch.object(mgr_mod, "MCPClient", BoomClient):
                failures = manager.connect_all()
            self.assertEqual(len(failures), 1)
            self.assertIn("failed to connect", failures[0][1])
            self.assertEqual(manager.connected, [])
            self.assertEqual(len(closed), 1)
        finally:
            manager.close_all()


class TestDisconnectIsBounded(unittest.TestCase):
    """disconnect() runs on the startup path (failed discovery), so its close
    must be time-bounded even when the server config sets no timeout."""

    class _Closable:
        async def close(self) -> None:
            pass

    def _observed_timeout(self, configured):
        manager = MCPManager(
            MCPConfig(servers={"d": MCPServerConfig(name="d", command="true", timeout=configured)})
        )
        manager._clients["d"] = self._Closable()
        seen: dict[str, float | None] = {}

        def fake_call(coro, timeout=None, cancel_check=None):
            seen["timeout"] = timeout
            coro.close()  # never awaited here; silence the warning
            return None

        with mock.patch.object(manager, "_call", side_effect=fake_call):
            manager.disconnect("d")
        return seen["timeout"]

    def test_unset_config_timeout_falls_back_to_the_ceiling(self):
        self.assertEqual(self._observed_timeout(None), TEARDOWN_TIMEOUT)

    def test_small_configured_timeout_is_raised_to_the_ceiling(self):
        self.assertEqual(self._observed_timeout(2), TEARDOWN_TIMEOUT)

    def test_large_configured_timeout_is_honoured(self):
        self.assertEqual(self._observed_timeout(60), 60)


class TestMCPCallCancel(unittest.TestCase):
    """Ctrl-C must unblock a hung MCP call: the manager polls the
    cancel check while waiting and cancels the underlying future."""

    def test_cancelled_call_unblocks(self):
        import asyncio
        import threading

        import python_agent_harness.mcp.manager as mgr_mod

        started = threading.Event()
        gate = asyncio.Event()

        class HangClient:
            def __init__(self, config):
                self.config = config

            async def connect(self):
                pass

            async def close(self):
                pass

            async def call_tool(self, name, arguments):
                started.set()
                await gate.wait()
                return {"content": [], "is_error": False}

        manager = MCPManager(
            MCPConfig(servers={"hang": MCPServerConfig(name="hang", command="true", timeout=30)})
        )
        outcome: dict[str, Any] = {}
        try:
            with mock.patch.object(mgr_mod, "MCPClient", HangClient):
                self.assertEqual(manager.connect_all(), [])
                cancel = threading.Event()

                def worker():
                    try:
                        manager.call_tool("hang", "t", {}, cancel_check=cancel.is_set)
                    except Exception as e:  # noqa: BLE001 - recorded for assertions
                        outcome["error"] = e

                t = threading.Thread(target=worker, daemon=True)
                t.start()
                self.assertTrue(started.wait(5))
                cancel.set()
                t.join(5)
                self.assertFalse(t.is_alive(), "worker thread still blocked after cancel")
                self.assertIsInstance(outcome.get("error"), mgr_mod.MCPCallCancelled)
        finally:
            gate.set()
            manager.close_all()


class TestDescribeError(unittest.TestCase):
    """Failure text must name a cause, not the task-group wrapper."""

    def test_plain_exception_is_its_message(self):
        self.assertEqual(describe_error(RuntimeError("boom")), "boom")

    def test_exception_group_unwraps_to_leaves(self):
        group = ExceptionGroup("wrapped", [FileNotFoundError("no such file")])
        self.assertEqual(describe_error(group), "no such file")

    def test_nested_groups_and_duplicate_leaves(self):
        leaf = ConnectionResetError("reset")
        group = ExceptionGroup(
            "outer",
            [
                ExceptionGroup("inner", [leaf]),
                ExceptionGroup("inner2", [ConnectionResetError("reset")]),
            ],
        )
        self.assertEqual(describe_error(group), "reset")

    def test_empty_message_falls_back_to_type_name(self):
        self.assertEqual(describe_error(RuntimeError()), "RuntimeError")


class TestFailureMessage(unittest.TestCase):
    """A bare "Connection closed" tells the user nothing actionable."""

    class _Client:
        def __init__(self, tail: str) -> None:
            self._tail = tail

        def stderr_tail(self, limit: int = 600) -> str:
            return self._tail[:limit]

    def test_stderr_tail_is_spliced_in(self):
        message = failure_message(
            "MCP server 'chrome' tool discovery failed",
            RuntimeError("Connection closed"),
            self._Client("FATAL: chrome could not be launched"),
        )
        self.assertEqual(
            message,
            "MCP server 'chrome' tool discovery failed: Connection closed"
            " [server stderr: FATAL: chrome could not be launched]",
        )

    def test_no_stderr_leaves_the_message_untouched(self):
        message = failure_message("boom", RuntimeError("x"), self._Client(""))
        self.assertEqual(message, "boom: x")

    def test_missing_client_is_tolerated(self):
        self.assertEqual(failure_message("boom", RuntimeError("x"), None), "boom: x")

    def test_raising_stderr_tail_does_not_mask_the_error(self):
        class Boom:
            def stderr_tail(self, limit: int = 600) -> str:
                raise RuntimeError("tail failed")

        self.assertEqual(failure_message("boom", RuntimeError("x"), Boom()), "boom: x")


class TestPreferDiagnostic(unittest.TestCase):
    """A later respawn can die before logging; never lose an earlier tail."""

    def test_keeps_earlier_message_when_it_has_stderr(self):
        self.assertEqual(
            _prefer_diagnostic("boom [server stderr: reason]", "boom2"),
            "boom [server stderr: reason]",
        )

    def test_latest_wins_when_it_carries_stderr(self):
        self.assertEqual(
            _prefer_diagnostic("boom", "boom2 [server stderr: reason]"),
            "boom2 [server stderr: reason]",
        )

    def test_latest_wins_when_both_or_neither_have_stderr(self):
        self.assertEqual(_prefer_diagnostic(None, "x"), "x")
        self.assertEqual(
            _prefer_diagnostic("a [server stderr: 1]", "b [server stderr: 2]"),
            "b [server stderr: 2]",
        )


class TestStderrTee(unittest.TestCase):
    """The sink behind ``stderr_tail``: a real fd, drained, bounded."""

    def test_captures_child_writes_and_mirrors_them(self):
        mirror = io.StringIO()
        tee = _StderrTee(mirror)
        try:
            os.write(tee.fileno(), b"hello\nworld\n")
            self.assertEqual(tee.tail(), "hello world")
            self.assertIn("hello", mirror.getvalue())
        finally:
            tee.close()

    def test_tail_is_capped_and_squeezed(self):
        tee = _StderrTee(None)
        try:
            os.write(tee.fileno(), b"a\r\nb\r\n" + b"x" * 100)
            self.assertTrue(tee.tail().startswith("a b "))
            self.assertLessEqual(len(tee.tail(limit=10)), 10)
        finally:
            tee.close()

    def test_write_and_close_are_idempotent(self):
        tee = _StderrTee(None)
        self.assertEqual(tee.write("direct\n"), 7)
        self.assertEqual(tee.tail(), "direct")
        tee.close()
        tee.close()  # second close must not touch a possibly-reused fd
        self.assertEqual(tee.tail(), "direct")

    def test_a_dead_mirror_never_raises(self):
        class Closed:
            def write(self, text: str) -> None:
                raise ValueError("I/O operation on closed file")

            def flush(self) -> None:
                raise ValueError("I/O operation on closed file")

        tee = _StderrTee(Closed())
        try:
            os.write(tee.fileno(), b"still captured\n")
            self.assertEqual(tee.tail(), "still captured")
        finally:
            tee.close()

    def test_close_leaves_the_read_end_to_a_surviving_writer(self):
        """A writer that outlives teardown (a grandchild) keeps the drain
        thread blocked; close() force-closes the read fd after the grace
        period so the descriptor is reclaimed (Windows handle scarcity)."""
        tee = _StderrTee(None)
        keepalive = os.dup(tee.fileno())  # stands in for the child's pipe end
        try:
            os.write(keepalive, b"late\n")
            tee.close()  # no EOF yet: read fd is force-closed after grace
            self.assertEqual(tee.tail(), "late")
        finally:
            os.close(keepalive)
            tee.close()  # idempotent
        self.assertEqual(tee.tail(), "late")


@unittest.skipUnless(HAS_MCP_SDK, "requires the optional `mcp` extra")
class TestDiscoveryFailureDiagnostics(unittest.TestCase):
    """A server that dies during tools/list must not reduce to
    "Connection closed" — the banner names the cause."""

    def test_discovery_failure_reports_server_stderr(self):
        manager = MCPManager(demo_config(args=[str(FAKE_SERVER), "--die-on=tools/list"]))
        try:
            self.assertEqual(manager.connect_all(), [])
            self.assertEqual(manager.discover_tools(), [])
            self.assertEqual(manager.connected, [])
            self.assertTrue(manager.errors)
            for _, error in manager.errors:
                self.assertIn("tool discovery failed", error)
                self.assertIn(
                    "FATAL: chrome could not be launched", error
                )  # the reason, not just "Connection closed"
        finally:
            manager.close_all()

    def test_healthy_server_reports_no_stderr(self):
        manager = MCPManager(demo_config())
        try:
            manager.connect_all()
            self.assertEqual(len(manager.discover_tools()), 4)  # echo/fail/rich/hang
            self.assertEqual(manager._clients["demo"].stderr_tail(), "")
        finally:
            manager.close_all()

    def test_server_instructions_reach_the_manager(self):
        """The initialize handshake's instructions text is surfaced by
        server_instructions() (the source for the system-prompt block)."""
        manager = MCPManager(demo_config())
        try:
            self.assertEqual(manager.connect_all(), [])
            self.assertEqual(
                manager.server_instructions(),
                {"demo": "Echo tools echo text; always pass non-empty text."},
            )
        finally:
            manager.close_all()


@unittest.skipUnless(HAS_MCP_SDK, "requires the optional `mcp` extra")
class TestDiscoveryRetry(unittest.TestCase):
    """A failed list_tools is not sticky: drop the connection, retry once
    on a fresh spawn, and leave a twice-failing server disconnected."""

    class _FlakyClient:
        """MCPClient double whose first-ever list_tools fails (broken
        first process; a fresh spawn answers)."""

        instances: list[TestDiscoveryRetry._FlakyClient] = []
        calls = 0

        def __init__(self, config: MCPServerConfig) -> None:
            self.instances.append(self)

        async def connect(self) -> None:
            pass

        async def close(self) -> None:
            pass

        async def list_tools(self) -> list[dict[str, Any]]:
            # class-level: self.calls += 1 would shadow it per instance
            TestDiscoveryRetry._FlakyClient.calls += 1
            if TestDiscoveryRetry._FlakyClient.calls == 1:
                raise RuntimeError("tools/list boom")
            return [{"name": "echo", "description": "", "input_schema": {"type": "object"}}]

        async def call_tool(self, tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
            return {"content": [{"type": "text", "text": "ok"}]}

        def stderr_tail(self, limit: int = 600) -> str:
            return ""

    class _AlwaysDeadClient:
        """MCPClient double that connects but never answers list_tools."""

        def __init__(self, config: MCPServerConfig) -> None:
            pass

        async def connect(self) -> None:
            pass

        async def close(self) -> None:
            pass

        async def list_tools(self) -> list[dict[str, Any]]:
            raise RuntimeError("Connection closed")

        async def call_tool(self, tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
            raise RuntimeError("Connection closed")

        def stderr_tail(self, limit: int = 600) -> str:
            return "the server exploded"

    class _TimeoutClient:
        """MCPClient double that is alive but never answers list_tools."""

        instances: list[TestDiscoveryRetry._TimeoutClient] = []

        def __init__(self, config: MCPServerConfig) -> None:
            self.instances.append(self)

        async def connect(self) -> None:
            pass

        async def close(self) -> None:
            pass

        async def list_tools(self) -> list[dict[str, Any]]:
            raise TimeoutError("MCP call timed out after 1s")

        async def call_tool(self, tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
            raise TimeoutError("MCP call timed out after 1s")

        def stderr_tail(self, limit: int = 600) -> str:
            return ""

    def tearDown(self) -> None:
        self._FlakyClient.instances.clear()
        self._FlakyClient.calls = 0
        self._TimeoutClient.instances.clear()

    def _patched(self, client=_FlakyClient):
        return mock.patch(f"{MCPManager.__module__}.MCPClient", client)

    def test_manager_self_heals_transient_discovery_failure(self):
        """A failed list_tools retries once on a fresh spawn and clears
        the error notes on recovery."""
        manager = MCPManager(demo_config())
        with self._patched():
            self.assertEqual(manager.connect_all(), [])
            specs = manager.discover_tools()
            self.assertEqual([s.name for s in specs], ["echo"])
            self.assertEqual(len(self._FlakyClient.instances), 2)  # fresh spawn on retry
            self.assertEqual(manager.connected, ["demo"])
            self.assertEqual(manager.errors, [])
            manager.close_all()

    def test_manager_persistent_failure_leaves_server_disconnected(self):
        """A server that fails twice is dropped, not left connected but
        broken; a later connect_all can start clean."""
        manager = MCPManager(demo_config())
        with self._patched(self._AlwaysDeadClient):
            self.assertEqual(manager.connect_all(), [])
            self.assertEqual(manager.discover_tools(), [])
            self.assertEqual(manager.connected, [])
            self.assertIn("tool discovery failed", dict(manager.errors).get("demo", ""))
            # the server's own last words travel with the failure
            self.assertIn("the server exploded", dict(manager.errors).get("demo", ""))
            manager.close_all()

    def test_timeout_is_not_retried(self):
        """A timeout means the server is alive but wedged, so a respawn
        cannot help: report once and do not burn a second timeout."""
        manager = MCPManager(demo_config())
        with self._patched(self._TimeoutClient):
            self.assertEqual(manager.connect_all(), [])
            self.assertEqual(manager.discover_tools(), [])
            self.assertEqual(len(self._TimeoutClient.instances), 1)  # no respawn
            self.assertEqual(manager.connected, [])
            self.assertIn("timed out", dict(manager.errors).get("demo", ""))
            manager.close_all()

    def test_session_connect_mcp_self_heals_at_startup(self):
        """One connect_mcp call recovers from a transient discovery
        failure and still reports nothing."""
        session = RecordingSession()
        session.logs = []
        session.log_fn = session.logs.append
        session.mcp_manager = MCPManager(demo_config())
        with self._patched():
            self.assertEqual(session.connect_mcp(), [], session.mcp_errors)
            self.assertEqual(session.mcp_errors, [])
            names = {spec.name for spec in session.registry.specs()}
            self.assertIn("mcp__demo__echo", names)
        session.close()


@unittest.skipUnless(HAS_MCP_SDK, "requires the optional `mcp` extra")
class TestSessionMCP(unittest.TestCase):
    """Session lifecycle: connect_mcp registers tools into the
    registry; close() disconnects."""

    def make_session(self):
        session = RecordingSession()
        session.logs = []
        session.log_fn = session.logs.append
        session.mcp_manager = MCPManager(demo_config())
        return session

    def test_connect_mcp_registers_tools(self):
        session = self.make_session()
        try:
            failures = session.connect_mcp()
            self.assertEqual(failures, [], failures)
            self.assertEqual(session.mcp_errors, [])
            names = {spec.name for spec in session.registry.specs()}
            self.assertIn("mcp__demo__echo", names)
            self.assertIn("mcp__demo__fail", names)
            # the tool executes through the real MCP path (not the
            # RecordingSession execute_tool override)
            result = Session.execute_tool(session, "mcp__demo__echo", {"text": "hi"})
            self.assertEqual(result, "echo:hi")
            result = Session.execute_tool(session, "mcp__demo__fail", {})
            self.assertTrue(result.startswith("Error:"), result)
            self.assertIn("MCP: registered", "\n".join(session.logs))
        finally:
            session.close()

    def test_connect_mcp_without_servers_is_noop(self):
        session = RecordingSession()
        session.mcp_manager = MCPManager()  # empty config
        self.assertEqual(session.connect_mcp(), [])
        self.assertEqual(session.mcp_errors, [])
        session.close()

    def test_connect_mcp_appends_server_instructions_to_prompt_end(self):
        """The connected server's instructions land where the built-in
        tool instructions live (the {{TOOL_INSTRUCTIONS}} resolution at
        the end of the tool-usage policy), in the prompt AND its
        persisted copy."""
        session = self.make_session()
        try:
            self.assertEqual(session.connect_mcp(), [], session.mcp_errors)
            expected = '<mcp_server name="demo">\nEcho tools echo text; always pass non-empty text.\n</mcp_server>'
            self.assertIn(expected, session.system_prompt)
            self.assertEqual(session.store.system_prompt, session.system_prompt)
            # an agent switch rebuilds the prompt: the MCP block must
            # still be there
            ok, _ = session.switch_agent("default")
            self.assertTrue(ok)
            self.assertIn(expected, session.system_prompt)
        finally:
            session.close()

    def test_connect_mcp_without_instructions_leaves_no_mcp_block(self):
        """A server that sent no instructions must not add an MCP block."""
        session = self.make_session()
        try:
            with mock.patch.object(session.mcp_manager, "server_instructions", return_value={}):
                self.assertEqual(session.connect_mcp(), [], session.mcp_errors)
            self.assertNotIn("<mcp_server", session.system_prompt)
        finally:
            session.close()

    def test_subagent_system_prompt_carries_mcp_instructions(self):
        """Sub-agents share the session registry, so the MCP servers'
        instructions ride along in the sub-agent prompt too."""
        from python_agent_harness.core.subagent import _subagent_system_prompt

        session = self.make_session()
        try:
            self.assertEqual(session.connect_mcp(), [], session.mcp_errors)
            prompt = _subagent_system_prompt(session)
            self.assertIsNotNone(prompt)
            self.assertIn('<mcp_server name="demo">', prompt)
            self.assertIn("Echo tools echo text; always pass non-empty text.", prompt)
        finally:
            session.close()

    def test_connect_mcp_failure_is_non_fatal(self):
        session = RecordingSession()
        session.logs = []
        session.log_fn = session.logs.append
        session.mcp_manager = MCPManager(
            MCPConfig(
                servers={
                    "ghost": MCPServerConfig(
                        name="ghost",
                        command=sys.executable,
                        args=["-c", "import sys; sys.exit(1)"],
                        timeout=15,
                    )
                }
            )
        )
        try:
            failures = session.connect_mcp()
            self.assertEqual(len(failures), 1)
            self.assertEqual(failures[0][0], "ghost")
            # built-in tools keep working
            self.assertIn("Read", {spec.name for spec in session.registry.specs()})
        finally:
            session.close()

    def test_plan_mode_blocks_mcp_tools(self):
        """Plan mode refuses every mcp__ tool: the read-only guarantee
        must hold even though the harness cannot inspect what an
        external server's tool does."""
        from python_agent_harness.core.models import AgentMode

        session = self.make_session()
        try:
            failures = session.connect_mcp()
            self.assertEqual(failures, [], failures)
            session.plan_mode.set_mode(
                AgentMode.PLAN,
                {"plan": "P1", "plan-mode": "P2", "build-switch": "B"},
            )
            result = Session.execute_tool(session, "mcp__demo__echo", {"text": "hi"})
            self.assertIn("blocked by plan mode", result)
            self.assertIn("MCP tools are disabled", result)
            # the write-capable fake tool is refused the same way
            result = Session.execute_tool(session, "mcp__demo__fail", {})
            self.assertIn("blocked by plan mode", result)
            # back in build mode the tool runs again
            session.plan_mode.set_mode(
                AgentMode.BUILD,
                {"plan": "P1", "plan-mode": "P2", "build-switch": "B"},
            )
            result = Session.execute_tool(session, "mcp__demo__echo", {"text": "hi"})
            self.assertEqual(result, "echo:hi")
        finally:
            session.close()


if __name__ == "__main__":
    unittest.main()
