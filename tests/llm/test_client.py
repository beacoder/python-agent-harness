"""Client streaming tests against the in-process fake OpenAI server."""

import json
import os
import ssl
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import certifi
import httpx

from python_agent_harness.core.models import Message, ToolCall, ToolSpec, Usage
from python_agent_harness.llm.client import Client
from python_agent_harness.session import config

# `discover -s tests` puts the tests dir on sys.path, but a direct
# `-m unittest tests.test_client` invocation does not — make the
# sibling helper importable either way.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root

from tests.support import fake_openai_server  # noqa: E402  (state overrides for sync tests)
from tests.support.fake_openai_server import serve  # noqa: E402


def make_client(
    retry_max: int | None = None,
    retry_base_delay: float | None = None,
    retry_max_delay: float | None = None,
    model: str = "fake",
) -> Client:
    srv = serve()
    host, port = srv.server_address
    c = Client(
        base_url=f"http://{host}:{port}/v1",
        api_key="test",
        model=model,
        retry_max=retry_max,
        retry_base_delay=retry_base_delay,
        retry_max_delay=retry_max_delay,
    )
    c._server = srv  # keep the server alive for the test
    return c


class TestClientStreaming(unittest.TestCase):
    def test_reasoning_content_streamed_and_captured(self):
        """Reasoning streams via on_reasoning_delta into ``reasoning``,
        the answer via on_delta into ``content``; tool-call fragments
        accumulate into complete ToolCalls."""
        c = make_client()
        deltas: list[str] = []
        reasoning_deltas: list[str] = []
        tc_fragments: list[tuple[str, str, str]] = []
        msg, usage = c.chat(
            [Message(role="user", content="hi")],
            on_delta=deltas.append,
            on_reasoning_delta=reasoning_deltas.append,
            on_tool_call=lambda name, tid, frag: tc_fragments.append((name, tid, frag)),
        )
        self.assertEqual("".join(deltas), "Hello world")
        self.assertEqual("".join(reasoning_deltas), "thinking hard")
        self.assertEqual(msg.content, "Hello world")
        self.assertEqual(msg.reasoning, "thinking hard")
        self.assertEqual(msg.reasoning_field, "reasoning_content")
        self.assertEqual(usage.input_tokens, 12)
        self.assertEqual(len(msg.tool_calls), 1)
        self.assertEqual(msg.tool_calls[0].id, "call_1")
        self.assertEqual(msg.tool_calls[0].name, "Read")
        self.assertEqual(msg.tool_calls[0].arguments, '{"path": "/tmp/x.py"}')
        self.assertEqual(
            tc_fragments,
            [("Read", "call_1", '{"path": "/tmp/x.py"}')],
        )
        c.close()

    def test_usage_cache_hit_variants_streamed(self):
        """OpenAI-style nested cache data lands in cached_tokens/cache_hit_pct."""
        fake_openai_server.reset_state()
        fake_openai_server.STREAM_CHUNKS = [
            {"choices": [{"delta": {"content": "hi"}}]},
            {
                "choices": [{"delta": {}}],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 3,
                    "prompt_tokens_details": {"cached_tokens": 90},
                },
            },
        ]
        c = make_client()
        try:
            _, usage = c.chat([Message(role="user", content="hi")])
        finally:
            c.close()
            fake_openai_server.reset_state()
        self.assertEqual(usage.cached_tokens, 90)
        self.assertEqual(usage.cache_hit_pct, 90.0)

    def test_usage_without_cache_fields_defaults_to_zero(self):
        """No cache data: cached_tokens 0 and pct 0.0 (input present)."""
        c = make_client()
        try:
            _, usage = c.chat([Message(role="user", content="hi")])
        finally:
            c.close()
        self.assertEqual(usage.cached_tokens, 0)
        self.assertEqual(usage.cache_hit_pct, 0.0)

    def test_usage_cache_hit_variants_sync(self):
        """Non-streaming: DeepSeek's flat key and OpenAI's nested detail both parse."""
        fake_openai_server.reset_state()
        fake_openai_server.NON_STREAM_SEQUENCE = [
            {
                "choices": [{"message": {"role": "assistant", "content": "a"}}],
                "usage": {
                    "prompt_tokens": 200,
                    "completion_tokens": 1,
                    "prompt_cache_hit_tokens": 150,
                },
            },
            {
                "choices": [{"message": {"role": "assistant", "content": "b"}}],
                "usage": {
                    "prompt_tokens": 300,
                    "completion_tokens": 1,
                    "prompt_tokens_details": {"cached_tokens": 250},
                },
            },
        ]
        c = make_client()
        try:
            _, u1 = c.chat([Message(role="user", content="hi")], stream=False)
            _, u2 = c.chat([Message(role="user", content="hi")], stream=False)
        finally:
            c.close()
            fake_openai_server.reset_state()
        self.assertEqual((u1.cached_tokens, u1.cache_hit_pct), (150, 75.0))
        self.assertEqual((u2.cached_tokens, u2.cache_hit_pct), (250, round(250 / 300 * 100, 1)))

    def test_usage_ignores_anthropic_cache_read_input_tokens(self):
        """The Anthropic key is not accepted: input_tokens there excludes
        cache reads, so dividing by it would exceed 100%."""
        fake_openai_server.reset_state()
        fake_openai_server.NON_STREAM_SEQUENCE = [
            {
                "choices": [{"message": {"role": "assistant", "content": "a"}}],
                "usage": {
                    "input_tokens": 10,
                    "output_tokens": 1,
                    "cache_read_input_tokens": 1000,
                },
            },
        ]
        c = make_client()
        try:
            _, usage = c.chat([Message(role="user", content="hi")], stream=False)
        finally:
            c.close()
            fake_openai_server.reset_state()
        self.assertEqual(usage.cached_tokens, 0)
        self.assertEqual(usage.cache_hit_pct, 0.0)

    def test_reasoning_key_streamed_and_captured(self):
        """Backends that stream reasoning under ``reasoning`` (Qwen)
        must be captured like ``reasoning_content``."""
        fake_openai_server.reset_state()
        fake_openai_server.STREAM_CHUNKS = [
            {"choices": [{"delta": {"role": "assistant", "reasoning": "thinking"}}]},
            {"choices": [{"delta": {"reasoning": " hard"}}]},
            {"choices": [{"delta": {"content": "Hello"}}]},
            {"choices": [{"delta": {"content": " world"}}]},
            {"choices": [{"delta": {}}], "usage": {"prompt_tokens": 12, "completion_tokens": 3}},
        ]
        c = make_client()
        deltas: list[str] = []
        reasoning_deltas: list[str] = []
        try:
            msg, _ = c.chat(
                [Message(role="user", content="hi")],
                on_delta=deltas.append,
                on_reasoning_delta=reasoning_deltas.append,
            )
        finally:
            c.close()
        self.assertEqual("".join(deltas), "Hello world")
        self.assertEqual("".join(reasoning_deltas), "thinking hard")
        self.assertEqual(msg.content, "Hello world")
        self.assertEqual(msg.reasoning, "thinking hard")
        self.assertEqual(msg.reasoning_field, "reasoning")

    def test_reasoning_field_round_trips_through_payload(self):
        """Reasoning received under ``reasoning`` must be replayed under
        ``reasoning`` — the provider reads back what it sent."""
        fake_openai_server.reset_state()
        fake_openai_server.STREAM_CHUNKS = [
            {"choices": [{"delta": {"role": "assistant", "reasoning": "thinking"}}]},
            {"choices": [{"delta": {"content": "Hello"}}]},
            {"choices": [{"delta": {}}], "usage": {"prompt_tokens": 12, "completion_tokens": 3}},
        ]
        c = make_client()
        try:
            msg, _ = c.chat([Message(role="user", content="hi")])
            payload = c._payload(
                [Message(role="user", content="next"), msg],
                tools=[ToolSpec(name="Read", description="read", parameters={"type": "object"})],
                reasoning_replay=True,
            )
            self.assertEqual(payload["messages"][1]["reasoning"], "thinking")
            self.assertNotIn("reasoning_content", payload["messages"][1])
        finally:
            c.close()
            fake_openai_server.reset_state()

    def test_tool_call_null_index_does_not_merge_or_crash(self):
        """A chunk with ``"index": null`` must neither crash nor merge.

        ``dict.get("index", 0)`` only defaults when the key is ABSENT, so
        an explicit null used to land None in the accumulator: the final
        ``sorted(tc_index)`` then raised TypeError on the mixed int/None
        keys.  The differing id marks a new call, so the two stay apart.
        """
        fake_openai_server.reset_state()
        fake_openai_server.STREAM_CHUNKS = [
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_1",
                                    "function": {"name": "Read", "arguments": "{}"},
                                }
                            ]
                        }
                    }
                ]
            },
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": None,
                                    "id": "call_2",
                                    "function": {"name": "Grep", "arguments": "{}"},
                                }
                            ]
                        }
                    }
                ]
            },
        ]
        c = make_client()
        try:
            msg, _ = c.chat([Message(role="user", content="hi")])
        finally:
            c.close()
            fake_openai_server.reset_state()
        self.assertEqual(
            [(t.id, t.name) for t in msg.tool_calls],
            [("call_1", "Read"), ("call_2", "Grep")],
        )

    def test_tool_call_fragments_without_index_still_merge(self):
        """Fragments of ONE call from a backend that omits ``index``
        keep accumulating into the same slot: only a differing id (not a
        missing index) starts a new call."""
        fake_openai_server.reset_state()
        fake_openai_server.STREAM_CHUNKS = [
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {"id": "call_1", "function": {"name": "Read", "arguments": '{"a"'}}
                            ]
                        }
                    }
                ]
            },
            {"choices": [{"delta": {"tool_calls": [{"function": {"arguments": ": 1}"}}]}}]},
        ]
        c = make_client()
        try:
            msg, _ = c.chat([Message(role="user", content="hi")])
        finally:
            c.close()
            fake_openai_server.reset_state()
        self.assertEqual(len(msg.tool_calls), 1)
        self.assertEqual(msg.tool_calls[0].id, "call_1")
        self.assertEqual(msg.tool_calls[0].arguments, '{"a": 1}')

    def _stream_tool_call(self, chunks: list[dict]) -> Message:
        """Stream CHUNKS (each a single tool-call delta) and return the message."""
        fake_openai_server.reset_state()
        fake_openai_server.STREAM_CHUNKS = [
            {"choices": [{"delta": {"tool_calls": [tc]}}]} for tc in chunks
        ]
        c = make_client()
        try:
            msg, _ = c.chat([Message(role="user", content="hi")])
        finally:
            c.close()
            fake_openai_server.reset_state()
        return msg

    def test_tool_call_repeated_id_and_name_are_not_concatenated(self):
        """Backends/proxies that resend id and name in EVERY chunk must
        still yield one call named ``Read`` (not ``ReadReadRead``), with
        the arguments fragments accumulated as usual."""
        msg = self._stream_tool_call(
            [
                {"index": 0, "id": "call_1", "function": {"name": "Read", "arguments": '{"a"'}},
                {"index": 0, "id": "call_1", "function": {"name": "Read", "arguments": ": 1"}},
                {"index": 0, "id": "call_1", "function": {"name": "Read", "arguments": "}"}},
            ]
        )
        self.assertEqual(len(msg.tool_calls), 1)
        self.assertEqual(msg.tool_calls[0].id, "call_1")
        self.assertEqual(msg.tool_calls[0].name, "Read")
        self.assertEqual(msg.tool_calls[0].arguments, '{"a": 1}')

    def test_tool_call_split_name_is_still_joined(self):
        """A name genuinely split across chunks keeps accumulating."""
        msg = self._stream_tool_call(
            [
                {"index": 0, "id": "call_1", "function": {"name": "Re", "arguments": ""}},
                {"index": 0, "function": {"name": "ad", "arguments": "{}"}},
            ]
        )
        self.assertEqual([(t.id, t.name) for t in msg.tool_calls], [("call_1", "Read")])
        self.assertEqual(msg.tool_calls[0].arguments, "{}")

    def test_tool_call_missing_id_gets_random_id(self):
        """Without a backend id each call gets a random ``call_<24 hex>`` id."""
        chunks = [{"index": i, "function": {"name": "Read", "arguments": "{}"}} for i in (0, 1)]
        first = self._stream_tool_call(chunks)
        second = self._stream_tool_call(chunks)
        ids = [t.id for m in (first, second) for t in m.tool_calls]
        self.assertEqual(len(set(ids)), 4)
        for tid in ids:
            self.assertRegex(tid, r"^call_[0-9a-f]{24}$")

    def test_streaming_default_sends_stream_true(self):
        """The default mode is streaming: the request body must carry
        stream=True plus stream_options requesting usage chunks."""
        fake_openai_server.reset_state()
        c = make_client()
        try:
            c.chat([Message(role="user", content="hi")])
        finally:
            c.close()
        body = fake_openai_server.REQUEST_BODIES[-1]
        self.assertIs(body["stream"], True)
        self.assertEqual(body["stream_options"], {"include_usage": True})


class TestClientNonStreaming(unittest.TestCase):
    def setUp(self):
        fake_openai_server.reset_state()

    def tearDown(self):
        fake_openai_server.reset_state()

    def test_sync_chat_returns_full_response(self):
        """stream=False performs a single POST and delivers the whole
        answer; on_delta fires once with the complete text."""
        c = make_client()
        deltas: list[str] = []
        try:
            msg, usage = c.chat(
                [Message(role="user", content="hi")],
                stream=False,
                on_delta=deltas.append,
            )
        finally:
            c.close()
        self.assertEqual(msg.content, "sync reply")
        self.assertIsNone(msg.reasoning)
        self.assertIsNone(msg.tool_calls)
        self.assertEqual(deltas, ["sync reply"])
        self.assertEqual(usage.input_tokens, 5)
        self.assertEqual(usage.output_tokens, 2)

    def test_sync_chat_sends_stream_false(self):
        """Non-streaming mode must send stream=False in the payload
        (and not ask for text/event-stream); stream_options must be
        absent since OpenAI-style backends reject it when not streaming."""
        c = make_client()
        try:
            c.chat([Message(role="user", content="hi")], stream=False)
        finally:
            c.close()
        body = fake_openai_server.REQUEST_BODIES[-1]
        self.assertIs(body["stream"], False)
        self.assertNotIn("stream_options", body)

    def test_sync_chat_tool_calls_and_reasoning(self):
        """stream=False parses content, reasoning_content, tool_calls
        and usage from the single response; callbacks fire once with the
        complete values (reasoning first, mirroring streaming order)."""
        fake_openai_server.NON_STREAM_RESPONSE = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "the answer",
                        "reasoning_content": "mulling",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "Read",
                                    "arguments": '{"path": "/tmp/a.py"}',
                                },
                            },
                            {
                                "id": "call_2",
                                "type": "function",
                                "function": {
                                    "name": "Grep",
                                    "arguments": '{"regex": "x", "path": "/tmp"}',
                                },
                            },
                        ],
                    }
                }
            ],
            "usage": {"prompt_tokens": 7, "completion_tokens": 9},
        }
        c = make_client()
        deltas: list[str] = []
        reasoning_deltas: list[str] = []
        tc_calls: list[tuple[str, str, str]] = []
        try:
            msg, usage = c.chat(
                [Message(role="user", content="hi")],
                stream=False,
                on_delta=deltas.append,
                on_reasoning_delta=reasoning_deltas.append,
                on_tool_call=lambda name, tid, frag: tc_calls.append((name, tid, frag)),
            )
        finally:
            c.close()
        self.assertEqual(msg.reasoning, "mulling")
        # reasoning fires first on its own channel, as in streaming
        self.assertEqual(msg.content, "the answer")
        self.assertEqual(deltas, ["the answer"])
        self.assertEqual(reasoning_deltas, ["mulling"])
        self.assertEqual(len(msg.tool_calls), 2)
        self.assertEqual(msg.tool_calls[0].id, "call_1")
        self.assertEqual(msg.tool_calls[0].name, "Read")
        self.assertEqual(msg.tool_calls[0].arguments, '{"path": "/tmp/a.py"}')
        self.assertEqual(msg.tool_calls[1].name, "Grep")
        self.assertEqual(msg.tool_calls[1].arguments, '{"regex": "x", "path": "/tmp"}')
        self.assertEqual(
            tc_calls,
            [
                ("Read", "call_1", '{"path": "/tmp/a.py"}'),
                ("Grep", "call_2", '{"regex": "x", "path": "/tmp"}'),
            ],
        )
        self.assertEqual(usage.input_tokens, 7)
        self.assertEqual(usage.output_tokens, 9)

    def test_sync_chat_null_indices_stay_separate_calls(self):
        """Non-streaming calls carrying ``"index": null`` must not collapse
        into one slot: ``tc.get("index", i)`` returned None for every call,
        splicing their ids, names and arguments into a single garbage
        call.  The positional fallback keeps them apart."""
        fake_openai_server.NON_STREAM_RESPONSE = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "index": None,
                                "id": "call_1",
                                "function": {"name": "Read", "arguments": '{"a": 1}'},
                            },
                            {
                                "index": None,
                                "id": "call_2",
                                "function": {"name": "Grep", "arguments": '{"b": 2}'},
                            },
                        ],
                    }
                }
            ],
        }
        c = make_client()
        try:
            msg, _ = c.chat([Message(role="user", content="hi")], stream=False)
        finally:
            c.close()
        self.assertEqual(
            [(t.id, t.name, t.arguments) for t in msg.tool_calls],
            [("call_1", "Read", '{"a": 1}'), ("call_2", "Grep", '{"b": 2}')],
        )

    def test_sync_chat_dict_arguments_normalized(self):
        """Some backends return tool-call arguments as an object rather
        than a JSON string; they must be normalized to a string."""
        fake_openai_server.NON_STREAM_RESPONSE = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_9",
                                "type": "function",
                                "function": {"name": "Bash", "arguments": {"command": "ls -la"}},
                            },
                        ],
                    }
                }
            ],
        }
        c = make_client()
        try:
            msg, _ = c.chat([Message(role="user", content="hi")], stream=False)
        finally:
            c.close()
        self.assertEqual(len(msg.tool_calls), 1)
        self.assertEqual(msg.tool_calls[0].name, "Bash")
        self.assertEqual(
            json.loads(msg.tool_calls[0].arguments),
            {"command": "ls -la"},
        )

    def test_sync_chat_list_content_normalized(self):
        """Some backends return content as a list of text parts
        (multimodal shape); they must be flattened to a plain string
        like Message.text() does — not crash the join."""
        fake_openai_server.NON_STREAM_RESPONSE = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": [
                            {"type": "text", "text": "part one "},
                            {"type": "text", "text": "part two"},
                        ],
                    }
                }
            ],
        }
        c = make_client()
        try:
            msg, _ = c.chat([Message(role="user", content="hi")], stream=False)
        finally:
            c.close()
        self.assertEqual(msg.content, "part one part two")
        self.assertIsNone(msg.reasoning)

    def test_sync_chat_explicit_tool_call_index(self):
        """When a non-streaming response carries explicit index fields
        (mirroring the streaming shape), they must be honored."""
        fake_openai_server.NON_STREAM_RESPONSE = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "index": 1,
                                "id": "call_b",
                                "type": "function",
                                "function": {"name": "Grep", "arguments": "{}"},
                            },
                            {
                                "index": 0,
                                "id": "call_a",
                                "type": "function",
                                "function": {"name": "Read", "arguments": "{}"},
                            },
                        ],
                    }
                }
            ],
        }
        c = make_client()
        try:
            msg, _ = c.chat([Message(role="user", content="hi")], stream=False)
        finally:
            c.close()
        self.assertEqual([tc.id for tc in msg.tool_calls], ["call_a", "call_b"])
        self.assertEqual(msg.tool_calls[0].name, "Read")
        self.assertEqual(msg.tool_calls[1].name, "Grep")

    def test_sync_chat_non_string_reasoning_ignored(self):
        """Backends that report reasoning_content in a non-string shape
        (e.g. a list of parts) must not crash the parser; the reasoning
        is dropped instead of leaking into the content."""
        fake_openai_server.NON_STREAM_RESPONSE = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "answer",
                        "reasoning_content": [{"type": "text", "text": "mulling"}],
                    }
                }
            ],
        }
        c = make_client()
        try:
            msg, _ = c.chat([Message(role="user", content="hi")], stream=False)
        finally:
            c.close()
        self.assertEqual(msg.content, "answer")
        self.assertIsNone(msg.reasoning)

    def test_sync_chat_reasoning_key(self):
        """Backends that report reasoning under ``reasoning`` (Qwen) in
        the non-streaming message must be captured like
        ``reasoning_content``."""
        fake_openai_server.NON_STREAM_RESPONSE = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "the answer",
                        "reasoning": "mulling",
                    }
                }
            ],
        }
        c = make_client()
        try:
            msg, _ = c.chat([Message(role="user", content="hi")], stream=False)
        finally:
            c.close()
        self.assertEqual(msg.reasoning, "mulling")
        self.assertEqual(msg.content, "the answer")

    def test_sync_chat_missing_choice_no_crash(self):
        """A non-streaming response with no choices at all yields an
        empty assistant message instead of crashing."""
        fake_openai_server.NON_STREAM_RESPONSE = {"choices": []}
        c = make_client()
        try:
            msg, _ = c.chat([Message(role="user", content="hi")], stream=False)
        finally:
            c.close()
        self.assertEqual(msg.content, "")
        self.assertIsNone(msg.tool_calls)

    def test_chat_sync_still_works(self):
        """chat_sync (compaction/titles/summary) delegates to the
        non-streaming path and keeps its behavior."""
        c = make_client()
        try:
            msg, usage = c.chat_sync([Message(role="user", content="hi")])
        finally:
            c.close()
        self.assertEqual(msg.content, "sync reply")
        self.assertEqual(usage.input_tokens, 5)
        self.assertEqual(usage.output_tokens, 2)
        self.assertIs(fake_openai_server.REQUEST_BODIES[-1]["stream"], False)

    def test_sync_error_raises_api_error(self):
        """Non-streaming HTTP errors surface as ApiError, like streaming.

        retry_max=1 disables retries so the error surfaces directly
        (no backoff sleep in the test).
        """
        from unittest import mock

        from python_agent_harness.llm.client import ApiError

        c = make_client(retry_max=1)
        try:
            with mock.patch.object(c._http, "post") as post:
                post.return_value.status_code = 429
                post.return_value.text = "rate limited"
                with self.assertRaises(ApiError):
                    c.chat([Message(role="user", content="hi")], stream=False)
        finally:
            c.close()


class TestClientRetry(unittest.TestCase):
    """Transient API failures (429/5xx/connection) are retried with
    backoff; permanent errors are not; streamed output is never
    duplicated."""

    def setUp(self):
        fake_openai_server.reset_state()

    def tearDown(self):
        fake_openai_server.reset_state()

    def make_fast_client(self, retry_max: int = 3) -> Client:
        return make_client(retry_max=retry_max, retry_base_delay=0.01, retry_max_delay=0.05)

    def test_transient_errors_retried_then_success(self):
        """429 then 500 then success: the client retries with backoff
        and returns the final response unchanged."""
        fake_openai_server.STATUS_QUEUE = [429, 500]
        c = self.make_fast_client()
        try:
            msg, _ = c.chat([Message(role="user", content="hi")], stream=False)
        finally:
            c.close()
        self.assertEqual(msg.content, "sync reply")
        self.assertEqual(len(fake_openai_server.REQUEST_BODIES), 3)

    def test_permanent_error_not_retried(self):
        """A 4xx other than 429 is permanent: exactly one request."""
        from python_agent_harness.llm.client import ApiError

        fake_openai_server.STATUS_QUEUE = [400]
        c = self.make_fast_client()
        try:
            with self.assertRaises(ApiError):
                c.chat([Message(role="user", content="hi")], stream=False)
        finally:
            c.close()
        self.assertEqual(len(fake_openai_server.REQUEST_BODIES), 1)

    def test_retry_budget_exhausted_raises(self):
        """Persistent 429s exhaust the attempt budget and the last
        transient error surfaces (as RetryableApiError)."""
        from python_agent_harness.llm.client import RetryableApiError

        fake_openai_server.STATUS_QUEUE = [429, 429, 429, 429]
        c = self.make_fast_client()
        try:
            with self.assertRaises(RetryableApiError):
                c.chat([Message(role="user", content="hi")], stream=False)
        finally:
            c.close()
        self.assertEqual(len(fake_openai_server.REQUEST_BODIES), 3)

    def test_retry_after_header_honored(self):
        """A 429 carrying Retry-After is retried after that delay."""
        fake_openai_server.STATUS_QUEUE = [429]
        fake_openai_server.RETRY_AFTER_HEADER = "0.01"
        c = self.make_fast_client()
        try:
            msg, _ = c.chat([Message(role="user", content="hi")], stream=False)
        finally:
            c.close()
        self.assertEqual(msg.content, "sync reply")
        self.assertEqual(len(fake_openai_server.REQUEST_BODIES), 2)

    def test_streaming_retry_does_not_duplicate_deltas(self):
        """A stream that fails before any delta (429) is retried; the
        caller receives the streamed text exactly once."""
        fake_openai_server.STATUS_QUEUE = [429]
        c = self.make_fast_client()
        deltas: list[str] = []
        reasoning_deltas: list[str] = []
        try:
            msg, _ = c.chat(
                [Message(role="user", content="hi")],
                on_delta=deltas.append,
                on_reasoning_delta=reasoning_deltas.append,
            )
        finally:
            c.close()
        self.assertEqual("".join(deltas), "Hello world")
        self.assertEqual("".join(reasoning_deltas), "thinking hard")
        self.assertEqual(msg.content, "Hello world")
        self.assertEqual(len(fake_openai_server.REQUEST_BODIES), 2)

    def test_cancel_check_aborts_backoff_sleep(self):
        """cancel_check=True ends the backoff sleep immediately; the
        pending transient error surfaces instead of a full wait."""
        from python_agent_harness.llm.client import RetryableApiError

        fake_openai_server.STATUS_QUEUE = [429, 429]
        c = make_client(retry_max=3, retry_base_delay=60.0, retry_max_delay=60.0)
        try:
            with self.assertRaises(RetryableApiError):
                c.chat(
                    [Message(role="user", content="hi")],
                    stream=False,
                    # cancel lands after the first attempt, i.e. during
                    # the backoff (a cancel before it never sends)
                    cancel_check=lambda: bool(fake_openai_server.REQUEST_BODIES),
                )
        finally:
            c.close()
        self.assertEqual(len(fake_openai_server.REQUEST_BODIES), 1)


class FakeStreamResp:
    """Minimal stand-in for an httpx streaming response (used to exercise
    SSE parsing edge cases without a network round-trip)."""

    def __init__(self, lines, status_code=200, headers=None):
        self._lines = list(lines)
        self.status_code = status_code
        self.headers = headers or {}

    def read(self):
        return b"stream error body"

    def iter_lines(self):
        return iter(self._lines)


class FakeStreamCM:
    """Context manager yielding a FakeStreamResp, mimicking
    httpx.Client.stream()."""

    def __init__(self, resp):
        self.resp = resp

    def __enter__(self):
        return self.resp

    def __exit__(self, *exc):
        return False


def make_offline_client(**kwargs) -> Client:
    """Client that never talks to a real server (for unit-level paths)."""
    kwargs.setdefault("base_url", "http://127.0.0.1:1/v1")
    kwargs.setdefault("api_key", "test")
    kwargs.setdefault("model", "fake")
    return Client(**kwargs)


class TestClientHelpers(unittest.TestCase):
    """Unit tests for client plumbing: retry backoff, log paths, CA
    bundle resolution."""

    def test_retry_delay_honors_retry_after(self):
        from python_agent_harness.llm.client import _retry_delay

        delay = _retry_delay(1, "1.5", 1.0, 30.0)
        self.assertGreaterEqual(delay, 1.5)
        self.assertLess(delay, 2.0)

    def test_retry_delay_invalid_retry_after_falls_back(self):
        """A non-numeric Retry-After must be ignored, not crash the
        backoff computation."""
        from python_agent_harness.llm.client import _retry_delay

        delay = _retry_delay(1, "not-a-number", 1.0, 30.0)
        self.assertGreaterEqual(delay, 1.0)
        self.assertLess(delay, 1.31)

    def test_retry_delay_exponential_cap(self):
        from python_agent_harness.llm.client import _retry_delay

        delay = _retry_delay(5, None, 1.0, 3.0)
        self.assertGreaterEqual(delay, 3.0)
        self.assertLess(delay, 3.91)

    def test_llm_log_path_uses_env_dir(self):
        """LLM_LOG_DIR wins: the log lands inside it and the directory
        is created on demand."""
        from python_agent_harness.llm.client import _llm_log_path

        with tempfile.TemporaryDirectory(prefix="pah-log-") as d:
            env = os.environ.copy()
            env["LLM_LOG_DIR"] = d
            with mock.patch.dict(os.environ, env):
                p = _llm_log_path()
            self.assertTrue(str(p).startswith(d))
            self.assertTrue(os.path.isdir(d))
            self.assertRegex(p.name, r"^python-agent-harness-\d{8}-[0-9a-f]{8}\.json$")

    def test_llm_log_path_defaults_to_tmp(self):
        from python_agent_harness.llm.client import _llm_log_path

        env = os.environ.copy()
        env.pop("LLM_LOG_DIR", None)
        with mock.patch.dict(os.environ, env):
            p = _llm_log_path()
        self.assertTrue(str(p).startswith(str(tempfile.gettempdir())))
        self.assertRegex(p.name, r"^python-agent-harness-\d{8}-[0-9a-f]{8}\.json$")

    def test_resolve_ca_bundle_prefers_env(self):
        """An explicit SSL_CERT_FILE pointing at an existing file wins
        over the system bundle search."""
        from python_agent_harness.llm.client import _resolve_ca_bundle

        with tempfile.NamedTemporaryFile(prefix="pah-ca-", suffix=".crt") as f:
            env = os.environ.copy()
            env["SSL_CERT_FILE"] = f.name
            with mock.patch.dict(os.environ, env):
                self.assertEqual(_resolve_ca_bundle(), f.name)

    def test_resolve_ca_bundle_falls_back_to_true(self):
        """When no env var and no system bundle exists, httpx's default
        verification (True) is used."""
        from python_agent_harness.llm.client import _resolve_ca_bundle

        env = os.environ.copy()
        env.pop("SSL_CERT_FILE", None)
        with (
            mock.patch.dict(os.environ, env),
            mock.patch("python_agent_harness.llm.client.os.path.isfile", return_value=False),
        ):
            self.assertIs(_resolve_ca_bundle(), True)

    def test_httpx_verify_string_becomes_ssl_context(self):
        """A CA-bundle path string is turned into an ssl.SSLContext.

        httpx 0.28 deprecated ``verify=<str>``; the helper must build a
        context so no deprecation warning is emitted at the httpx
        boundary.  The bundle file is loaded (create_default_context
        rejects a missing/invalid cafile), so a real temp cert path is
        used."""
        from python_agent_harness.llm.client import _httpx_verify

        # certifi is a hard dependency (httpx pulls it in), so its bundle
        # exists in every environment this suite runs in.  The old
        # approach (enumerate the DEFAULT context's certs) breaks on hosts
        # whose OpenSSL default cafile is missing: there the default
        # context legitimately enumerates zero certs and an empty bundle
        # is not a loadable CA file.
        ca_path = certifi.where()
        result = _httpx_verify(ca_path)
        self.assertIsInstance(result, ssl.SSLContext)

    def test_httpx_verify_bool_passthrough(self):
        """True/False are httpx's own on/off toggles and pass through
        unchanged (no SSLContext wrapping)."""
        from python_agent_harness.llm.client import _httpx_verify

        self.assertIs(_httpx_verify(True), True)
        self.assertIs(_httpx_verify(False), False)

    def test_httpx_verify_no_deprecation_warning(self):
        """Constructing httpx.Client with the helper's output must not
        emit the ``verify=<str>`` DeprecationWarning (the regression
        this guards)."""
        import warnings

        from python_agent_harness.llm.client import _httpx_verify

        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            # True path: httpx default verification, no warning.
            httpx.Client(verify=_httpx_verify(True)).close()


class TestClientLogging(unittest.TestCase):
    """_log_llm_interaction appends request bodies and assistant
    responses as pretty JSON and must never raise."""

    @staticmethod
    def _parse_logs(text):
        """Parse the two pretty-printed JSON documents (marker, body)."""
        dec = json.JSONDecoder()
        marker, idx = dec.raw_decode(text)
        body, _ = dec.raw_decode(text[idx:].lstrip())
        return marker, body

    def _logged(self, tmpdir, payload, resp, usage):
        from python_agent_harness.llm.client import _log_llm_interaction

        log_file = os.path.join(tmpdir, "llm.json")
        _log_llm_interaction(log_file, payload, resp, usage)
        with open(log_file, encoding="utf-8") as f:
            return f.read()

    def test_logs_image_data_urls_shortened(self):
        """Inline image data is not logged verbatim (it is re-sent on every
        request); remote URLs and the payload itself are untouched."""
        data_part = {
            "type": "image_url",
            "image_url": {"url": "data:image/png;base64," + "A" * 5000},
        }
        web_part = {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}
        payload = {
            "model": "fake",
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "hi"}, data_part, web_part]}
            ],
        }
        with tempfile.TemporaryDirectory(prefix="pah-log-") as d:
            text = self._logged(d, payload, Message(role="assistant", content="ok"), Usage())
        _, body = self._parse_logs(text)
        logged = body["messages"][0]["content"]
        self.assertEqual(
            logged[1]["image_url"]["url"], "data:image/png;base64,<5000 chars omitted>"
        )
        self.assertEqual(logged[2]["image_url"]["url"], "https://example.com/a.png")
        self.assertNotIn("AAAA", text)
        self.assertEqual(len(data_part["image_url"]["url"]), len("data:image/png;base64,") + 5000)

    def test_logs_reply_reasoning(self):
        """Reasoning is not in content, so the log records it separately."""
        with tempfile.TemporaryDirectory(prefix="pah-log-") as d:
            payload = {"model": "fake", "messages": [{"role": "user", "content": "hi"}]}
            resp = Message(role="assistant", content="hello", reasoning="let me think")
            text = self._logged(d, payload, resp, Usage())
        _, body = self._parse_logs(text)
        reply = body["messages"][-1]
        self.assertEqual((reply["reasoning_content"], reply["content"]), ("let me think", "hello"))

    def test_logs_every_request_field(self):
        """The log mirrors the real request: top-level fields such as
        GLM's thinking.clear_thinking or temperature must not be dropped."""
        c = Client(base_url="http://x/v1", api_key="k", model="glm-4.7")
        self.addCleanup(c.close)
        payload = c._payload(
            [Message(role="user", content="hi")],
            temperature=0.2,
            max_tokens=64,
            reasoning_effort="high",
            reasoning_replay=True,
        )
        with tempfile.TemporaryDirectory(prefix="pah-log-") as d:
            text = self._logged(d, payload, Message(role="assistant", content="ok"), Usage())
        _, body = self._parse_logs(text)
        self.assertEqual(body["thinking"], {"type": "enabled", "clear_thinking": False})
        self.assertEqual(
            (body["temperature"], body["max_tokens"], body["reasoning_effort"]),
            (0.2, 64, "high"),
        )
        self.assertIs(body["stream"], True)
        self.assertNotIn("tools", body)  # absent/empty fields stay out
        self.assertEqual(body["messages"][-1], {"role": "assistant", "content": "ok"})

    def test_writes_request_body_and_assistant_reply(self):
        with tempfile.TemporaryDirectory(prefix="pah-log-") as d:
            payload = {
                "model": "fake",
                "messages": [{"role": "user", "content": "hi"}],
                "tools": [{"type": "function", "function": {"name": "Read"}}],
            }
            resp = Message(
                role="assistant",
                content="hello",
                tool_calls=[ToolCall(id="c1", name="Read", arguments='{"path": "/tmp/x"}')],
            )
            text = self._logged(d, payload, resp, Usage(input_tokens=5, output_tokens=2))
        marker, body = self._parse_logs(text)
        self.assertEqual(marker["python-agent-harness"], "request body")
        self.assertEqual(body["model"], "fake")
        self.assertEqual(len(body["messages"]), 2)
        reply = body["messages"][-1]
        self.assertEqual(reply["role"], "assistant")
        self.assertEqual(reply["content"], "hello")
        self.assertEqual(
            reply["tool_calls"][0]["function"]["arguments"],
            '{"path": "/tmp/x"}',
        )

    def test_dict_arguments_json_encoded(self):
        """Non-string tool-call arguments are JSON-encoded in the log."""
        with tempfile.TemporaryDirectory(prefix="pah-log-") as d:
            resp = Message(
                role="assistant",
                content="",
                tool_calls=[ToolCall(id="c2", name="Bash", arguments={"command": "ls"})],
            )
            text = self._logged(d, {"model": "m", "messages": []}, resp, Usage())
        _, body = self._parse_logs(text)
        self.assertIn(
            '"command": "ls"',
            body["messages"][-1]["tool_calls"][0]["function"]["arguments"],
        )

    def test_no_text_no_tool_calls_still_logged(self):
        with tempfile.TemporaryDirectory(prefix="pah-log-") as d:
            text = self._logged(
                d, {"model": "m", "messages": []}, Message(role="assistant"), Usage()
            )
        _, body = self._parse_logs(text)
        self.assertEqual(body["messages"][-1], {"role": "assistant"})

    def test_none_log_file_is_noop(self):
        from python_agent_harness.llm.client import _log_llm_interaction

        _log_llm_interaction(
            None, {"model": "m", "messages": []}, Message(role="assistant"), Usage()
        )

    def test_write_errors_swallowed(self):
        """A failing log write (here: a directory as the log file) must
        never raise — logging is best effort."""
        from python_agent_harness.llm.client import _log_llm_interaction

        with tempfile.TemporaryDirectory(prefix="pah-log-") as d:
            _log_llm_interaction(
                d, {"model": "m", "messages": []}, Message(role="assistant"), Usage()
            )


class TestClientAbort(unittest.TestCase):
    """abort() swaps in a fresh transport and tolerates failures in the
    socket-waking and close steps."""

    def test_abort_swaps_client_and_closes_old(self):
        c = make_offline_client()
        old = c._http
        with (
            mock.patch("python_agent_harness.llm.client._abort_inflight_sockets") as ab,
            mock.patch.object(old, "close") as cl,
        ):
            c.abort()
        ab.assert_called_once_with(old)
        cl.assert_called_once_with()
        self.assertIsNot(c._http, old)
        c.close()

    def test_abort_tolerates_socket_wake_failure(self):
        c = make_offline_client()
        old = c._http
        with mock.patch(
            "python_agent_harness.llm.client._abort_inflight_sockets",
            side_effect=RuntimeError("boom"),
        ):
            c.abort()  # must not raise
        self.assertIsNot(c._http, old)
        c.close()

    def test_abort_tolerates_close_failure(self):
        c = make_offline_client()
        old = c._http
        with (
            mock.patch("python_agent_harness.llm.client._abort_inflight_sockets"),
            mock.patch.object(old, "close", side_effect=RuntimeError("boom")),
        ):
            c.abort()  # must not raise
        c.close()


class TestAbortInflightSockets(unittest.TestCase):
    """_abort_inflight_sockets wakes live pool sockets via
    shutdown(SHUT_RDWR) + close() and tolerates broken internals."""

    def _fake_client_with_stream(self, stream):
        conn = mock.Mock()
        conn._network_stream = None
        conn._connection._network_stream = stream
        client = mock.Mock()
        client._transport._pool._connections = [conn]
        return client

    def test_shuts_down_and_closes_live_socket(self):
        import socket as _socket

        from python_agent_harness.llm.client import _abort_inflight_sockets

        sock = mock.Mock()
        stream = mock.Mock()
        stream.get_extra_info.return_value = sock
        _abort_inflight_sockets(self._fake_client_with_stream(stream))
        # shutdown wakes the recv on Linux; close() is the reliable wake
        # on macOS/BSD where shutdown alone may leave a parked recv stuck.
        sock.shutdown.assert_called_once_with(_socket.SHUT_RDWR)
        sock.close.assert_called_once_with()

    def test_close_still_runs_when_shutdown_raises(self):
        """A shutdown OSError must not skip the fd close: on macOS the
        close is the step that actually wakes the blocked read."""
        from python_agent_harness.llm.client import _abort_inflight_sockets

        sock = mock.Mock()
        sock.shutdown.side_effect = OSError("not connected")
        stream = mock.Mock()
        stream.get_extra_info.return_value = sock
        _abort_inflight_sockets(self._fake_client_with_stream(stream))  # no raise
        sock.close.assert_called_once_with()

    def test_empty_pool_is_noop(self):
        from python_agent_harness.llm.client import _abort_inflight_sockets

        client = mock.Mock()
        client._transport._pool._connections = []
        _abort_inflight_sockets(client)  # must not raise

    def test_get_extra_info_failure_ignored(self):
        from python_agent_harness.llm.client import _abort_inflight_sockets

        stream = mock.Mock()
        stream.get_extra_info.side_effect = RuntimeError("no socket")
        _abort_inflight_sockets(self._fake_client_with_stream(stream))  # no raise

    def test_shutdown_oserror_ignored(self):
        from python_agent_harness.llm.client import _abort_inflight_sockets

        sock = mock.Mock()
        sock.shutdown.side_effect = OSError("closed")
        stream = mock.Mock()
        stream.get_extra_info.return_value = sock
        _abort_inflight_sockets(self._fake_client_with_stream(stream))  # no raise


class TestClientPayloadAndHeaders(unittest.TestCase):
    """Request payload/header construction: tools, options, system
    prompt, stream Accept header, api-key authorization."""

    def setUp(self):
        fake_openai_server.reset_state()

    def tearDown(self):
        fake_openai_server.reset_state()

    def test_payload_carries_tools_and_options(self):
        c = make_client()
        try:
            c.chat(
                [Message(role="user", content="hi")],
                tools=[ToolSpec(name="Read", description="read", parameters={"type": "object"})],
                temperature=0.7,
                max_tokens=123,
                reasoning_effort="high",
                stream=False,
            )
        finally:
            c.close()
        body = fake_openai_server.REQUEST_BODIES[-1]
        self.assertEqual(body["tools"][0]["function"]["name"], "Read")
        self.assertEqual(body["temperature"], 0.7)
        self.assertEqual(body["max_tokens"], 123)
        self.assertEqual(body["reasoning_effort"], "high")

    def test_payload_system_prepended(self):
        c = make_client()
        try:
            c.chat([Message(role="user", content="hi")], system="be brief", stream=False)
        finally:
            c.close()
        msgs = fake_openai_server.REQUEST_BODIES[-1]["messages"]
        self.assertEqual(msgs[0], {"role": "system", "content": "be brief"})
        self.assertEqual(msgs[1]["role"], "user")

    def test_headers_stream_accept_and_api_key(self):
        c = make_client()
        try:
            self.assertEqual(c._headers(stream=True)["Accept"], "text/event-stream")
            self.assertEqual(c._headers(stream=False)["Accept"], "application/json")
            self.assertEqual(c._headers()["Authorization"], "Bearer test")
        finally:
            c.close()

    def test_no_api_key_omits_authorization(self):
        env = os.environ.copy()
        env.pop("OPENAI_API_KEY", None)
        env.pop("DEEPSEEK_API_KEY", None)
        with mock.patch.dict(os.environ, env):
            c = Client(base_url="http://127.0.0.1:1/v1", api_key=None, model="fake")
            try:
                self.assertNotIn("Authorization", c._headers())
            finally:
                c.close()


class TestClientStreamingEdgeCases(unittest.TestCase):
    """Streaming parsing edge cases exercised with a stubbed stream:
    permanent 4xx, empty/garbage/no-choice chunks."""

    def test_stream_permanent_error_raises_api_error(self):
        """A 4xx other than 429 is permanent even in streaming mode:
        exactly one request, no retry."""
        from python_agent_harness.llm.client import ApiError

        c = make_client(retry_max=3)
        try:
            resp = FakeStreamResp([], status_code=400)
            with (
                mock.patch.object(c._http, "stream", return_value=FakeStreamCM(resp)),
                self.assertRaises(ApiError),
            ):
                c.chat([Message(role="user", content="hi")])
        finally:
            c.close()

    def test_stream_skips_empty_garbage_and_choice_free_chunks(self):
        """Empty SSE payloads, non-JSON data payloads and chunks without
        choices are skipped without failing the stream."""
        c = make_client()
        try:
            lines = [
                "data:",  # empty SSE payload
                "data: not json at all",
                'data: {"choices": []}',
                'data: {"choices": [{"delta": {"content": "ok"}}]}',
                "data: [DONE]",
            ]
            resp = FakeStreamResp(lines)
            with mock.patch.object(c._http, "stream", return_value=FakeStreamCM(resp)):
                msg, usage = c.chat([Message(role="user", content="hi")])
            self.assertEqual(msg.content, "ok")
            self.assertEqual(usage.input_tokens, 0)
        finally:
            c.close()

    def test_stream_mid_body_error_raises_api_error(self):
        """A 200 stream that emits an error object mid-body (no choices)
        must raise ApiError instead of silently returning an empty
        message that the loop would treat as a terminal answer."""
        from python_agent_harness.llm.client import ApiError

        c = make_client(retry_max=3)
        try:
            lines = [
                'data: {"choices": [{"delta": {"content": "part"}}]}',
                'data: {"error": {"message": "model overloaded"}}',
                "data: [DONE]",
            ]
            resp = FakeStreamResp(lines)
            with (
                mock.patch.object(c._http, "stream", return_value=FakeStreamCM(resp)),
                self.assertRaises(ApiError) as ctx,
            ):
                c.chat([Message(role="user", content="hi")])
            self.assertIn("model overloaded", str(ctx.exception))
        finally:
            c.close()

    def test_stream_mid_body_string_error_raises_api_error(self):
        """String-form error bodies surface the same way."""
        from python_agent_harness.llm.client import ApiError

        c = make_client(retry_max=3)
        try:
            lines = ['data: {"error": "server exploded"}', "data: [DONE]"]
            resp = FakeStreamResp(lines)
            with (
                mock.patch.object(c._http, "stream", return_value=FakeStreamCM(resp)),
                self.assertRaises(ApiError) as ctx,
            ):
                c.chat([Message(role="user", content="hi")])
            self.assertIn("server exploded", str(ctx.exception))
        finally:
            c.close()

    def test_sync_body_error_raises_api_error(self):
        """A non-streaming 200 response carrying an error object raises
        ApiError instead of returning an empty message."""
        from types import SimpleNamespace

        from python_agent_harness.llm.client import ApiError

        c = make_client(retry_max=1)
        try:
            resp = SimpleNamespace(
                status_code=200,
                text="{}",
                json=lambda: {"error": {"message": "bad request body"}},
            )
            with (
                mock.patch.object(c._http, "post", return_value=resp),
                self.assertRaises(ApiError) as ctx,
            ):
                c.chat([Message(role="user", content="hi")], stream=False)
            self.assertIn("bad request body", str(ctx.exception))
        finally:
            c.close()


class TestClientNetworkErrors(unittest.TestCase):
    """Connection-level failures (httpx.HTTPError) are retried until the
    budget is exhausted, then surface as ApiError."""

    def test_connect_error_retried_then_raises(self):
        from python_agent_harness.llm.client import ApiError

        c = make_client(retry_max=2, retry_base_delay=0.01, retry_max_delay=0.05)
        try:
            with (
                mock.patch.object(
                    c._http, "stream", side_effect=httpx.ConnectError("refused")
                ) as stream_mock,
                self.assertRaises(ApiError) as ctx,
            ):
                # cancel during the backoff after the first failed attempt
                c.chat(
                    [Message(role="user", content="hi")],
                    cancel_check=lambda: stream_mock.call_count > 0,
                )
            self.assertIn("network error", str(ctx.exception))
        finally:
            c.close()

    def test_connect_error_non_stream_retried_then_raises(self):
        from python_agent_harness.llm.client import ApiError

        c = make_client(retry_max=2, retry_base_delay=0.01, retry_max_delay=0.05)
        try:
            # patch the class so the fresh client created by
            # _reset_http between attempts is covered too
            with (
                mock.patch.object(httpx.Client, "post", side_effect=httpx.ConnectError("refused")),
                self.assertRaises(ApiError),
            ):
                c.chat([Message(role="user", content="hi")], stream=False)
        finally:
            c.close()

    def test_budget_exhausted_immediately_raises(self):
        from python_agent_harness.llm.client import ApiError

        c = make_client(retry_max=1)
        try:
            with (
                mock.patch.object(c._http, "stream", side_effect=httpx.ReadError("dropped")),
                self.assertRaises(ApiError),
            ):
                c.chat([Message(role="user", content="hi")])
        finally:
            c.close()

    def test_error_after_delta_retried_on_fresh_client(self):
        """A stream dying mid-body after deltas is retried on a fresh
        client: the partial stream is discarded, the retried response
        is returned, and nothing is duplicated in the stored message."""
        c = make_client(retry_max=2, retry_base_delay=0.01, retry_max_delay=0.01)
        old = c._http
        try:
            state = {"n": 0}

            def flaky(self_, *a, **kw):
                state["n"] += 1
                if state["n"] == 1:
                    return DieAfterDelta()
                resp = FakeStreamResp(
                    [
                        'data: {"choices": [{"delta": {"content": "full"}}]}',
                        "data: [DONE]",
                    ]
                )
                return FakeStreamCM(resp)

            # patch the class so the fresh client created by
            # _reset_http is covered too
            with mock.patch.object(httpx.Client, "stream", flaky):
                retries = []
                deltas = []
                msg, _ = c.chat(
                    [Message(role="user", content="hi")],
                    on_delta=deltas.append,
                    on_retry=lambda: retries.append(1),
                )
            self.assertEqual(msg.content, "full")
            self.assertEqual(state["n"], 2)
            self.assertEqual(retries, [1])
            self.assertIsNot(c._http, old)
            # the caller saw the partial delta, but the stored message
            # only carries the retried response
            self.assertEqual(deltas, ["partial", "full"])
        finally:
            c.close()

    def test_error_after_delta_retries_exhausted_then_raises(self):
        """A stream dying mid-body after deltas retries (reset client
        each time); when the attempt budget is exhausted it raises
        ApiError — with the client left fresh for the next call."""
        from python_agent_harness.llm.client import ApiError

        c = make_client(retry_max=2, retry_base_delay=0.01, retry_max_delay=0.01)
        old = c._http
        try:
            with mock.patch.object(httpx.Client, "stream", return_value=DieAfterDelta()):
                retries = []
                with self.assertRaises(ApiError):
                    c.chat(
                        [Message(role="user", content="hi")],
                        on_retry=lambda: retries.append(1),
                    )
            self.assertEqual(retries, [1])  # one retry after the first drop
            self.assertIsNot(c._http, old)  # pool was reset
            self.assertFalse(c._http.is_closed)
        finally:
            c.close()


class DieAfterDelta:
    """Streaming response that yields one delta then dies with a
    connection error (mimics a connection reset mid-body)."""

    def __init__(self):
        self._sent = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    @property
    def status_code(self):
        return 200

    @property
    def headers(self):
        return {}

    def read(self):
        return b""

    def iter_lines(self):
        yield 'data: {"choices": [{"delta": {"content": "partial"}}]}'
        raise httpx.ReadError("connection reset")


class TestClientResetHttp(unittest.TestCase):
    """_reset_http replaces the httpx client so a poisoned connection
    pool does not doom subsequent requests."""

    def test_reset_http_replaces_client(self):
        c = make_offline_client()
        old = c._http
        c._reset_http()
        self.assertIsNot(c._http, old)
        self.assertFalse(c._http.is_closed)
        c.close()

    def test_reset_http_closes_old_client(self):
        c = make_offline_client()
        old = c._http
        with mock.patch.object(old, "close") as cl:
            c._reset_http()
        cl.assert_called_once_with()
        c.close()

    def test_reset_http_tolerates_close_failure(self):
        c = make_offline_client()
        old = c._http
        with mock.patch.object(old, "close", side_effect=RuntimeError("boom")):
            c._reset_http()  # must not raise
        self.assertIsNot(c._http, old)
        c.close()

    def test_connection_error_resets_pool_for_next_request(self):
        """After retries exhaust on a connection error, the next chat()
        call uses a fresh httpx client (not the poisoned one)."""
        from python_agent_harness.llm.client import ApiError

        c = make_offline_client(retry_max=2, retry_base_delay=0.01, retry_max_delay=0.01)
        with (
            mock.patch.object(c._http, "stream", side_effect=httpx.ConnectError("refused")),
            self.assertRaises(ApiError),
        ):
            c.chat([Message(role="user", content="hi")])
        self.assertFalse(c._http.is_closed)
        # Verify it's a different object (reset happened)
        # The patched mock is on the OLD client; the new one is real
        self.assertNotIsInstance(c._http.stream, mock.Mock)
        c.close()

    def test_cancel_during_backoff_also_resets_pool(self):
        """If cancel_check fires during retry backoff, the pool is
        still reset so the next run starts clean."""
        from python_agent_harness.llm.client import ApiError

        c = make_offline_client(retry_max=3, retry_base_delay=60.0, retry_max_delay=60.0)
        old_http = c._http
        with (
            mock.patch.object(
                c._http, "stream", side_effect=httpx.ConnectError("refused")
            ) as stream_mock,
            self.assertRaises(ApiError),
        ):
            c.chat(
                [Message(role="user", content="hi")],
                # cancel during the backoff after the first failed attempt
                cancel_check=lambda: stream_mock.call_count > 0,
            )
        self.assertIsNot(c._http, old_http)
        self.assertFalse(c._http.is_closed)
        c.close()

    def test_bare_oserror_is_retried_and_resets_pool(self):
        """A raw OSError (e.g. ConnectionResetError / ssl.SSLError) that
        leaks past httpx must be treated like a connection error: it is
        retried on a fresh client and surfaces as ApiError.  Without
        this, the poisoned connection would stay in the pool and doom
        every following request in the session."""
        from python_agent_harness.llm.client import ApiError

        c = make_offline_client(retry_max=3, retry_base_delay=0.01, retry_max_delay=0.01)
        old_http = c._http
        attempts = {"n": 0}

        def boom(*_a, **_k):
            attempts["n"] += 1
            raise ConnectionResetError(104, "Connection reset by peer")

        with (
            mock.patch.object(c, "_stream_response", side_effect=boom),
            self.assertRaises(ApiError),
        ):
            c.chat([Message(role="user", content="hi")])

        # retried up to the budget (not a single-shot failure)
        self.assertEqual(attempts["n"], 3)
        # pool reset: the poisoned client was swapped out for a fresh one
        self.assertIsNot(c._http, old_http)
        self.assertFalse(c._http.is_closed)
        c.close()

    def test_unexpected_error_resets_pool_but_is_not_retried(self):
        """A non-connection error (e.g. a bug, or a permanent ApiError)
        must fail fast — a single attempt, no retry — yet still reset
        the pool so the next request never reuses a poisoned connection."""
        from python_agent_harness.llm.client import ApiError

        c = make_offline_client(retry_max=3, retry_base_delay=0.01, retry_max_delay=0.01)
        old_http = c._http
        attempts = {"n": 0}

        def boom(*_a, **_k):
            attempts["n"] += 1
            raise ApiError("API error 403: forbidden")

        with (
            mock.patch.object(c, "_stream_response", side_effect=boom),
            self.assertRaises(ApiError) as ctx,
        ):
            c.chat([Message(role="user", content="hi")])

        # exactly one attempt: permanent errors are NOT retried
        self.assertEqual(attempts["n"], 1)
        self.assertIn("403", str(ctx.exception))
        self.assertIsNot(c._http, old_http)
        self.assertFalse(c._http.is_closed)
        c.close()


class TestClientClone(unittest.TestCase):
    """clone() gives each concurrent request its own httpx pool and
    abort flag — the shared-Client race fix.  A connection failure on
    one client swaps and closes ONLY its own pool, and abort() marks
    only its own request aborted; siblings on other clones (concurrent
    sub-agents) must never be affected."""

    def test_clone_shares_settings_but_not_state(self):
        c = make_offline_client(
            retry_max=4,
            retry_base_delay=0.5,
            retry_max_delay=9.0,
            config_path="/tmp/nonexistent-config.json",
        )
        try:
            clone = c.clone()
            self.assertIsNot(clone, c)
            # the pool is per-client: the shared _http was the race
            self.assertIsNot(clone._http, c._http)
            self.assertFalse(clone._http.is_closed)
            # settings are inherited verbatim
            self.assertEqual(clone.base_url, c.base_url)
            self.assertEqual(clone.api_key, c.api_key)
            self.assertEqual(clone.model, c.model)
            self.assertEqual(clone.timeout, c.timeout)
            self.assertEqual(clone.verify, c.verify)
            self.assertEqual(clone.retry_max, 4)
            self.assertEqual(clone.retry_base_delay, 0.5)
            self.assertEqual(clone.retry_max_delay, 9.0)
            self.assertEqual(clone._config_path, c._config_path)
            # the LLM log file is shared (one session, one log)
            self.assertEqual(clone.log_path, c.log_path)
        finally:
            c.close()

    def test_abort_flag_is_per_client(self):
        """abort() marks only the aborted client; a sibling's flag is
        untouched — a shared flag made one request's cancel state leak
        into the other's retry decision."""
        c = make_offline_client()
        clone = c.clone()
        try:
            c.abort()
            self.assertTrue(c._aborted)
            self.assertFalse(clone._aborted)
            clone.abort()
            self.assertTrue(clone._aborted)
            # a fresh turn clears ONLY its own client's flag at chat()
            # start: clearing one must never clear the other's
            c._aborted = False
            self.assertTrue(clone._aborted)
        finally:
            c.close()
            clone.close()

    def test_reset_http_only_touches_own_pool(self):
        """_reset_http on one client closes its own pool; a sibling's
        pool stays exactly where it was — the operation that used to
        tear down a concurrent request's connection."""
        c = make_offline_client()
        clone = c.clone()
        try:
            sibling_pool = clone._http
            c._reset_http()
            self.assertIs(clone._http, sibling_pool)
            self.assertFalse(clone._http.is_closed)
            self.assertIsNot(c._http, sibling_pool)
        finally:
            c.close()
            clone.close()

    def test_close_is_independent(self):
        c = make_offline_client()
        clone = c.clone()
        clone.close()
        self.assertTrue(clone._http.is_closed)
        self.assertFalse(c._http.is_closed)
        c.close()


class TestClientCallbackIsolation(unittest.TestCase):
    """A presentational callback (on_delta / on_tool_call) failure must
    never be mistaken for a transport error and trigger a retry — even
    when it raises an OSError such as BrokenPipeError on a closed
    terminal."""

    def test_on_delta_oserror_does_not_trigger_retry(self):
        c = make_offline_client(retry_max=3, retry_base_delay=0.01, retry_max_delay=0.01)
        calls = {"n": 0}

        def fake_stream(
            payload, on_delta, on_reasoning_delta, on_tool_call, usage, cancel_check=None
        ):
            on_delta("hello")  # invokes the wrapped user callback
            return (["hello"], [], None, {})

        def bad_on_delta(_chunk):
            calls["n"] += 1
            raise BrokenPipeError(32, "Broken pipe")

        with mock.patch.object(c, "_stream_response", side_effect=fake_stream):
            msg, _ = c.chat(
                [Message(role="user", content="hi")],
                on_delta=bad_on_delta,
                stream=True,
            )
        # request succeeded despite the UI callback blowing up, and it
        # ran exactly once (no spurious network retry)
        self.assertEqual(msg.text(), "hello")
        self.assertEqual(calls["n"], 1)
        c.close()

    def test_on_tool_call_exception_does_not_trigger_retry(self):
        c = make_offline_client(retry_max=3, retry_base_delay=0.01, retry_max_delay=0.01)
        calls = {"n": 0}

        def fake_stream(
            payload, on_delta, on_reasoning_delta, on_tool_call, usage, cancel_check=None
        ):
            on_tool_call("Read", "call_1", '{"path":"x"}')
            return (
                [],
                [],
                None,
                {0: {"id": "call_1", "name": "Read", "arguments": '{"path":"x"}'}},
            )

        def bad_on_tool_call(_n, _i, _f):
            calls["n"] += 1
            raise RuntimeError("render boom")

        with mock.patch.object(c, "_stream_response", side_effect=fake_stream):
            msg, _ = c.chat(
                [Message(role="user", content="hi")],
                on_tool_call=bad_on_tool_call,
                stream=True,
            )
        self.assertTrue(msg.tool_calls)
        self.assertEqual(calls["n"], 1)
        c.close()


class TestRetryAfterPartialStream(unittest.TestCase):
    """A transient status (429/5xx) arriving AFTER a partial stream was
    dropped (and cleared) must still be retried — emission is tracked
    per-attempt, not for the whole request."""

    def test_transient_status_after_dropped_partial_is_retried(self):
        from python_agent_harness.llm.client import RetryableApiError

        c = make_offline_client(retry_max=3, retry_base_delay=0.01, retry_max_delay=0.01)
        calls = {"n": 0}
        deltas: list[str] = []
        retries = {"n": 0}

        def fake_stream(
            payload, on_delta, on_reasoning_delta, on_tool_call, usage, cancel_check=None
        ):
            n = calls["n"]
            calls["n"] += 1
            if n == 0:
                on_delta("part")  # partial delivered to the caller
                raise httpx.ReadError("stream dropped mid-body")
            if n == 1:
                # transient status on the retry, AFTER a partial was
                # already streamed on attempt 0
                raise RetryableApiError("API error 429", None)
            return (["full answer"], [], None, {})

        with mock.patch.object(c, "_stream_response", side_effect=fake_stream):
            msg, _ = c.chat(
                [Message(role="user", content="hi")],
                on_delta=deltas.append,
                on_retry=lambda: retries.__setitem__("n", retries["n"] + 1),
                stream=True,
            )

        # all three attempts ran: the 429 after the dropped partial was
        # NOT treated as terminal (the pre-fix bug gave up here)
        self.assertEqual(calls["n"], 3)
        self.assertEqual(msg.text(), "full answer")
        # the dropped partial was cleared via on_retry at least once
        self.assertGreaterEqual(retries["n"], 1)
        c.close()


class TestAuthRefreshOn401(unittest.TestCase):
    """When a 401 is received, the client re-reads the API key from
    config/env.  If a new key is found, the request is retried once
    with the updated credentials.  If the key hasn't changed, the
    error propagates immediately."""

    def test_401_with_refreshed_key_retries_and_succeeds(self):
        """A 401 triggers key re-read; if the key changed, the request
        is retried with the new key and can succeed."""
        from python_agent_harness.llm.client import AuthExpiredError

        c = make_offline_client(retry_max=3, retry_base_delay=0.01, retry_max_delay=0.01)
        calls = {"n": 0}

        def fake_stream(
            payload, on_delta, on_reasoning_delta, on_tool_call, usage, cancel_check=None
        ):
            n = calls["n"]
            calls["n"] += 1
            if n == 0:
                raise AuthExpiredError("API error 401: Unauthorized")
            # second attempt succeeds with the refreshed key
            return (["ok"], [], None, {})

        with (
            mock.patch.object(c, "_stream_response", side_effect=fake_stream),
            mock.patch.object(c, "_refresh_api_key", return_value=True),
        ):
            msg, _ = c.chat([Message(role="user", content="hi")])

        self.assertEqual(calls["n"], 2)
        self.assertEqual(msg.text(), "ok")
        c.close()

    def test_401_with_unchanged_key_fails_immediately(self):
        """A 401 where the key hasn't changed on disk propagates as a
        permanent ApiError (no retry)."""
        from python_agent_harness.llm.client import ApiError, AuthExpiredError

        c = make_offline_client(retry_max=3, retry_base_delay=0.01, retry_max_delay=0.01)
        calls = {"n": 0}

        def fake_stream(
            payload, on_delta, on_reasoning_delta, on_tool_call, usage, cancel_check=None
        ):
            calls["n"] += 1
            raise AuthExpiredError("API error 401: Unauthorized")

        with (
            mock.patch.object(c, "_stream_response", side_effect=fake_stream),
            mock.patch.object(c, "_refresh_api_key", return_value=False),
            self.assertRaises(ApiError) as ctx,
        ):
            c.chat([Message(role="user", content="hi")])

        self.assertEqual(calls["n"], 1)
        self.assertIn("401", str(ctx.exception))
        c.close()

    def test_401_only_retries_once_even_if_key_keeps_changing(self):
        """Even if _refresh_api_key returns True repeatedly (a bug or
        race), the auth refresh retry is capped at one attempt to
        prevent infinite loops."""
        from python_agent_harness.llm.client import ApiError, AuthExpiredError

        c = make_offline_client(retry_max=3, retry_base_delay=0.01, retry_max_delay=0.01)
        calls = {"n": 0}

        def fake_stream(
            payload, on_delta, on_reasoning_delta, on_tool_call, usage, cancel_check=None
        ):
            calls["n"] += 1
            raise AuthExpiredError("API error 401: Unauthorized")

        with (
            mock.patch.object(c, "_stream_response", side_effect=fake_stream),
            mock.patch.object(c, "_refresh_api_key", return_value=True),
            self.assertRaises(ApiError) as ctx,
        ):
            c.chat([Message(role="user", content="hi")])

        self.assertEqual(calls["n"], 2)
        self.assertIn("401", str(ctx.exception))
        c.close()

    def test_401_resets_http_pool(self):
        """A 401 must reset the connection pool (same as other errors)
        so subsequent requests start clean."""
        from python_agent_harness.llm.client import ApiError, AuthExpiredError

        c = make_offline_client(retry_max=3, retry_base_delay=0.01, retry_max_delay=0.01)
        old_http = c._http

        def fake_stream(
            payload, on_delta, on_reasoning_delta, on_tool_call, usage, cancel_check=None
        ):
            raise AuthExpiredError("API error 401: Unauthorized")

        with (
            mock.patch.object(c, "_stream_response", side_effect=fake_stream),
            mock.patch.object(c, "_refresh_api_key", return_value=False),
            self.assertRaises(ApiError),
        ):
            c.chat([Message(role="user", content="hi")])

        self.assertIsNot(c._http, old_http)
        self.assertFalse(c._http.is_closed)
        c.close()

    def test_refresh_api_key_polls_until_key_changes(self):
        """_refresh_api_key polls the config file repeatedly until the
        key changes, then returns True."""
        import json
        import tempfile

        cfg_path = tempfile.mktemp(suffix=".json")
        # initially same key
        with open(cfg_path, "w") as f:
            json.dump({"llm": {"api_key": "old-token"}}, f)

        c = make_offline_client(config_path=cfg_path)
        c.api_key = "old-token"

        call_count = {"n": 0}
        original_load = config.load_llm_config

        def patched_load(path=None):
            call_count["n"] += 1
            if call_count["n"] >= 3:
                # simulate external script updating the file
                with open(cfg_path, "w") as f:
                    json.dump({"llm": {"api_key": "refreshed-token"}}, f)
            return original_load(path)

        try:
            with mock.patch.object(config, "load_llm_config", side_effect=patched_load):
                result = c._refresh_api_key(timeout=5.0, poll_interval=0.05)
            self.assertTrue(result)
            self.assertEqual(c.api_key, "refreshed-token")
            self.assertGreaterEqual(call_count["n"], 3)
        finally:
            os.unlink(cfg_path)
            c.close()

    def test_refresh_api_key_times_out_when_key_unchanged(self):
        """_refresh_api_key returns False after timeout if the key
        never changes."""
        import json
        import tempfile

        cfg = {"llm": {"api_key": "same-token"}}
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(cfg, f)
            cfg_path = f.name

        try:
            c = make_offline_client(config_path=cfg_path)
            c.api_key = "same-token"
            start = time.monotonic()
            result = c._refresh_api_key(timeout=0.2, poll_interval=0.05)
            elapsed = time.monotonic() - start
            self.assertFalse(result)
            # actually waited close to the timeout
            self.assertGreaterEqual(elapsed, 0.15)
        finally:
            os.unlink(cfg_path)
            c.close()

    def test_refresh_api_key_aborts_on_cancel(self):
        """_refresh_api_key respects cancel_check and returns False
        early without waiting the full timeout."""
        import json
        import tempfile

        cfg = {"llm": {"api_key": "same-token"}}
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(cfg, f)
            cfg_path = f.name

        try:
            c = make_offline_client(config_path=cfg_path)
            c.api_key = "same-token"
            start = time.monotonic()
            result = c._refresh_api_key(
                cancel_check=lambda: True,  # immediate cancel
                timeout=10.0,
                poll_interval=0.05,
            )
            elapsed = time.monotonic() - start
            self.assertFalse(result)
            # aborted quickly, not after 10s
            self.assertLess(elapsed, 1.0)
        finally:
            os.unlink(cfg_path)
            c.close()

    def test_refresh_api_key_falls_back_to_env(self):
        """When no config file exists, _refresh_api_key reads from
        environment variables."""
        c = make_offline_client(config_path="/nonexistent/config.json")
        c.api_key = "old-key"

        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "env-refreshed-key"}):
            result = c._refresh_api_key(timeout=0.1, poll_interval=0.05)
        self.assertTrue(result)
        self.assertEqual(c.api_key, "env-refreshed-key")
        c.close()

    def test_401_on_sync_request_also_triggers_refresh(self):
        """Non-streaming requests (chat_sync, used for titles) also
        benefit from the auth refresh mechanism."""
        from python_agent_harness.llm.client import AuthExpiredError

        c = make_offline_client(retry_max=3, retry_base_delay=0.01, retry_max_delay=0.01)
        calls = {"n": 0}

        def fake_sync(payload, on_delta, on_reasoning_delta, on_tool_call, usage):
            n = calls["n"]
            calls["n"] += 1
            if n == 0:
                raise AuthExpiredError("API error 401: Unauthorized")
            return (["title generated"], [], None, {})

        with (
            mock.patch.object(c, "_sync_response", side_effect=fake_sync),
            mock.patch.object(c, "_refresh_api_key", return_value=True),
        ):
            msg, _ = c.chat_sync([Message(role="user", content="hi")])

        self.assertEqual(calls["n"], 2)
        self.assertEqual(msg.text(), "title generated")
        c.close()


class TestAuthRefreshOnConfigurableStatusCodes(unittest.TestCase):
    """Status codes in config.AUTH_REFRESH_STATUS_CODES (not just 401)
    trigger the auth-refresh path — e.g. some gateways return 502 when
    the backend auth token has expired."""

    def test_502_triggers_auth_refresh_and_retries(self):
        """A 502 (in AUTH_REFRESH_STATUS_CODES) triggers key re-read;
        if the key changed, the request is retried and can succeed."""
        from python_agent_harness.llm.client import AuthExpiredError

        c = make_offline_client(retry_max=3, retry_base_delay=0.01, retry_max_delay=0.01)
        calls = {"n": 0}

        def fake_stream(
            payload, on_delta, on_reasoning_delta, on_tool_call, usage, cancel_check=None
        ):
            n = calls["n"]
            calls["n"] += 1
            if n == 0:
                raise AuthExpiredError("API error 502: Bad Gateway")
            return (["ok"], [], None, {})

        with (
            mock.patch.object(c, "_stream_response", side_effect=fake_stream),
            mock.patch.object(c, "_refresh_api_key", return_value=True),
        ):
            msg, _ = c.chat([Message(role="user", content="hi")])

        self.assertEqual(calls["n"], 2)
        self.assertEqual(msg.text(), "ok")
        c.close()

    def test_502_with_unchanged_key_fails_immediately(self):
        """A 502 where the key hasn't changed propagates as a permanent
        ApiError (no backoff retry)."""
        from python_agent_harness.llm.client import ApiError, AuthExpiredError

        c = make_offline_client(retry_max=3, retry_base_delay=0.01, retry_max_delay=0.01)
        calls = {"n": 0}

        def fake_stream(
            payload, on_delta, on_reasoning_delta, on_tool_call, usage, cancel_check=None
        ):
            calls["n"] += 1
            raise AuthExpiredError("API error 502: Bad Gateway")

        with (
            mock.patch.object(c, "_stream_response", side_effect=fake_stream),
            mock.patch.object(c, "_refresh_api_key", return_value=False),
            self.assertRaises(ApiError) as ctx,
        ):
            c.chat([Message(role="user", content="hi")])

        self.assertEqual(calls["n"], 1)
        self.assertIn("502", str(ctx.exception))
        c.close()

    def test_custom_status_code_triggers_auth_refresh(self):
        """A custom status code added to AUTH_REFRESH_STATUS_CODES
        triggers auth refresh instead of retryable backoff."""
        from python_agent_harness.llm.client import AuthExpiredError

        c = make_offline_client(retry_max=3, retry_base_delay=0.01, retry_max_delay=0.01)
        calls = {"n": 0}

        def fake_stream(
            payload, on_delta, on_reasoning_delta, on_tool_call, usage, cancel_check=None
        ):
            n = calls["n"]
            calls["n"] += 1
            if n == 0:
                raise AuthExpiredError("API error 419: Token Expired")
            return (["ok"], [], None, {})

        with (
            mock.patch("python_agent_harness.session.config.AUTH_REFRESH_STATUS_CODES", [401, 419]),
            mock.patch.object(c, "_stream_response", side_effect=fake_stream),
            mock.patch.object(c, "_refresh_api_key", return_value=True),
        ):
            msg, _ = c.chat([Message(role="user", content="hi")])

        self.assertEqual(calls["n"], 2)
        self.assertEqual(msg.text(), "ok")
        c.close()

    def test_503_not_in_auth_refresh_still_retryable(self):
        """A 503 (not in AUTH_REFRESH_STATUS_CODES by default) is still
        treated as a retryable error, not an auth-refresh error."""
        from python_agent_harness.llm.client import ApiError, RetryableApiError

        c = make_offline_client(retry_max=2, retry_base_delay=0.01, retry_max_delay=0.01)
        calls = {"n": 0}

        def fake_stream(
            payload, on_delta, on_reasoning_delta, on_tool_call, usage, cancel_check=None
        ):
            calls["n"] += 1
            raise RetryableApiError("API error 503: Service Unavailable")

        with (
            mock.patch.object(c, "_stream_response", side_effect=fake_stream),
            mock.patch.object(c, "_refresh_api_key") as refresh_mock,
            self.assertRaises(ApiError),
        ):
            c.chat([Message(role="user", content="hi")])

        self.assertEqual(calls["n"], 2)
        refresh_mock.assert_not_called()
        c.close()

    def test_502_on_sync_request_also_triggers_refresh(self):
        """Non-streaming requests also benefit from 502 auth refresh."""
        from python_agent_harness.llm.client import AuthExpiredError

        c = make_offline_client(retry_max=3, retry_base_delay=0.01, retry_max_delay=0.01)
        calls = {"n": 0}

        def fake_sync(payload, on_delta, on_reasoning_delta, on_tool_call, usage):
            n = calls["n"]
            calls["n"] += 1
            if n == 0:
                raise AuthExpiredError("API error 502: Bad Gateway")
            return (["title"], [], None, {})

        with (
            mock.patch.object(c, "_sync_response", side_effect=fake_sync),
            mock.patch.object(c, "_refresh_api_key", return_value=True),
        ):
            msg, _ = c.chat_sync([Message(role="user", content="hi")])

        self.assertEqual(calls["n"], 2)
        self.assertEqual(msg.text(), "title")
        c.close()


class TestContextWindow(unittest.TestCase):
    """Client.context_window: config-file overrides -> CONTEXT_WINDOWS
    patterns -> DEFAULT_CONTEXT_WINDOW.  Resolved on every access (no
    caching), so model switches and config edits take effect at once."""

    def _client(self, model: str, config_path: str | None = None) -> Client:
        c = Client(base_url="http://x/v1", api_key="k", model=model, config_path=config_path)
        self.addCleanup(c.close)
        return c

    def test_model_change_re_resolves_window(self):
        """Changing client.model (runtime /model switch) resolves the
        new model's window on the next access."""
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.json"
            p.write_text('{"context_windows": {"fake": 999999}}', encoding="utf-8")
            c = self._client(model="fake", config_path=str(p))
            self.assertEqual(c.context_window, 999_999)
            c.model = "gpt-5-mini"
            self.assertEqual(c.context_window, 128_000)
            c.model = "deepseek-v4-flash"
            self.assertEqual(c.context_window, 1_000_000)

    def test_config_file_override_wins(self):
        """A context_windows entry in the config file beats the
        built-in table, and edits are picked up on the next access."""
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.json"
            p.write_text('{"context_windows": {"fake": 999999}}', encoding="utf-8")
            c = self._client(model="fake", config_path=str(p))
            self.assertEqual(c.context_window, 999_999)
            # no caching: a later config change takes effect immediately
            p.write_text('{"context_windows": {"fake": 111111}}', encoding="utf-8")
            self.assertEqual(c.context_window, 111_111)

    def test_config_file_substring_matching(self):
        """Config-file keys are matched as substrings, first match
        wins in file order."""
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.json"
            p.write_text(
                '{"context_windows": {"gpt-4": 500000, "gpt-4-turbo": 300000}}',
                encoding="utf-8",
            )
            # "gpt-4-turbo" hits the FIRST entry ("gpt-4")
            self.assertEqual(self._client("gpt-4-turbo", str(p)).context_window, 500_000)
            self.assertEqual(self._client("gpt-4o", str(p)).context_window, 500_000)

    def test_unknown_model_in_config_file_falls_to_table(self):
        """Config-file overrides that don't match fall through to the
        built-in CONTEXT_WINDOWS table."""
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.json"
            p.write_text('{"context_windows": {"deepseek-v4": 1000000}}', encoding="utf-8")
            self.assertEqual(self._client("gpt-5-mini", str(p)).context_window, 128_000)
            self.assertEqual(self._client("deepseek-v4-flash", str(p)).context_window, 1_000_000)

    def test_fallback_to_pattern_match(self):
        """No config-file overrides -> CONTEXT_WINDOWS substring match."""
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.json"
            p.write_text('{"llm": {"model": "x"}}', encoding="utf-8")
            self.assertEqual(self._client("gpt-4-turbo", str(p)).context_window, 128_000)

    def test_fallback_to_default(self):
        """No config-file overrides and no table match ->
        DEFAULT_CONTEXT_WINDOW."""
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.json"
            p.write_text('{"llm": {"model": "x"}}', encoding="utf-8")
            self.assertEqual(
                self._client("totally-unknown-model", str(p)).context_window,
                config.DEFAULT_CONTEXT_WINDOW,
            )

    def test_missing_config_file_uses_table(self):
        """No config file at all -> CONTEXT_WINDOWS table."""
        self.assertEqual(
            self._client("deepseek-v4-flash", "/no/such/config.json").context_window,
            1_000_000,
        )

    def test_provider_prefixed_model_name(self):
        """Provider-prefixed names (e.g. ZhipuAI/GLM-5.2) resolve the
        right window via case-insensitive substring match."""
        self.assertEqual(
            self._client("ZhipuAI/GLM-5.2", "/no/such/config.json").context_window,
            1_000_000,
        )
        self.assertEqual(
            self._client("ZhipuAI/GLM-5.1", "/no/such/config.json").context_window,
            128_000,
        )

    def test_malformed_config_file_falls_back_to_default(self):
        """A broken context_windows section must not break the loop:
        the client uses DEFAULT_CONTEXT_WINDOW for that access, and
        recovers once the file is fixed (failures are not cached)."""
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.json"
            p.write_text('{"context_windows": {"fake": "not-a-number"}}', encoding="utf-8")
            c = self._client("fake", str(p))
            self.assertEqual(c.context_window, 128_000)
            # no caching of the failure: a fixed file is picked up
            p.write_text('{"context_windows": {"fake": 999999}}', encoding="utf-8")
            self.assertEqual(c.context_window, 999_999)


class TestImageInputModelResolution(unittest.TestCase):
    """_payload uses the supports_image_input flag to decide whether to
    strip image parts."""

    def _client(self, model: str = "test-model") -> Client:
        c = Client(base_url="http://x/v1", api_key="k", model=model)
        self.addCleanup(c.close)
        return c

    def _img_msg(self):
        from python_agent_harness.core.models import ImagePart

        return Message(role="user", content=[ImagePart(data=b"\x89PNG", media_type="image/png")])

    def test_supports_image_input_keeps_images(self):
        """When supports_image_input is True, image parts are kept."""
        c = self._client()
        payload = c._payload([self._img_msg()], supports_image_input=True)
        content = payload["messages"][0]["content"]
        self.assertIsInstance(content, list)
        self.assertEqual(content[0]["type"], "image_url")

    def test_no_support_strips_images(self):
        """When supports_image_input is False (default), image parts
        are stripped (image-only content collapses to the placeholder)."""
        c = self._client()
        payload = c._payload([self._img_msg()])
        self.assertEqual(
            payload["messages"][0]["content"],
            "[1 image omitted: model does not support image input]",
        )


class TestModelFamily(unittest.TestCase):
    def test_known_families_by_substring_else_exact_name(self):
        from python_agent_harness.llm.client import model_family

        for model, family in (
            ("deepseek-chat", "deepseek"),
            ("deepseek-ai/DeepSeek-V4.1-Flash-1017", "deepseek"),
            ("zai-org/GLM-5.2-FP8", "glm"),
            ("qwen3-max", "qwen"),
            ("GPT-5-mini", "gpt-5-mini"),
        ):
            self.assertEqual(model_family(model), family, model)


class TestReasoningReplayPayload(unittest.TestCase):
    """_payload echoes reasoning back via the provider strategy from
    _replay_config(): default — always; DeepSeek — only with tools;
    GLM — always, plus ``thinking.clear_thinking = false``.
    Content is answer-only, so it is never altered."""

    def _client(self, model: str = "deepseek-chat") -> Client:
        c = Client(base_url="http://x/v1", api_key="k", model=model)
        self.addCleanup(c.close)
        return c

    def _tools(self):
        return [ToolSpec(name="Read", description="read", parameters={"type": "object"})]

    def _reasoning_msgs(self):
        # a finished earlier turn, then the current turn's tool round
        return [
            Message(role="user", content="hi"),
            Message(role="assistant", content="answer", reasoning="old thinking"),
            Message(role="user", content="next"),
            Message(
                role="assistant",
                content="",
                reasoning="new thinking",
                tool_calls=[ToolCall(id="1", name="Read", arguments="{}")],
            ),
            Message(role="tool", content="data", tool_call_id="1", name="Read"),
        ]

    def test_default_does_not_emit_reasoning_content(self):
        c = self._client()
        payload = c._payload(self._reasoning_msgs(), tools=self._tools())
        for m in payload["messages"]:
            self.assertNotIn("reasoning_content", m)
        self.assertEqual(payload["messages"][1]["content"], "answer")

    def test_deepseek_replays_all_assistant_reasoning_with_tools(self):
        c = self._client()
        payload = c._payload(self._reasoning_msgs(), tools=self._tools(), reasoning_replay=True)
        msgs = payload["messages"]
        self.assertEqual(msgs[1]["reasoning_content"], "old thinking")
        self.assertEqual(msgs[3]["reasoning_content"], "new thinking")
        for i in (0, 2, 4):
            self.assertNotIn("reasoning_content", msgs[i])
        self.assertEqual(msgs[1]["content"], "answer")

    def test_replay_skipped_without_tools(self):
        """DeepSeek ignores reasoning_content when the request has no
        tools parameter, so we must not send it either."""
        c = self._client()
        payload = c._payload(self._reasoning_msgs(), reasoning_replay=True)
        for m in payload["messages"]:
            self.assertNotIn("reasoning_content", m)

    def test_default_model_replays_with_and_without_tools(self):
        """Qwen: no tools gate, sends preserve_thinking."""
        c = self._client(model="qwen3-max")
        for tools in (self._tools(), None):
            payload = c._payload(self._reasoning_msgs(), tools=tools, reasoning_replay=True)
            msgs = payload["messages"]
            self.assertEqual(msgs[1]["reasoning_content"], "old thinking")
            self.assertEqual(msgs[3]["reasoning_content"], "new thinking")
            for i in (0, 2, 4):
                self.assertNotIn("reasoning_content", msgs[i])
            self.assertNotIn("thinking", payload)
            self.assertTrue(payload["preserve_thinking"])

    def test_default_model_replay_off_sends_nothing(self):
        c = self._client(model="qwen3-max")
        payload = c._payload(self._reasoning_msgs(), tools=self._tools())
        for m in payload["messages"]:
            self.assertNotIn("reasoning_content", m)

    def test_replay_skips_messages_without_reasoning(self):
        c = self._client()
        msgs = [Message(role="assistant", content="plain")]
        payload = c._payload(msgs, tools=self._tools(), reasoning_replay=True)
        self.assertNotIn("reasoning_content", payload["messages"][0])

    def test_replay_reasoning_content_is_surrogate_safe(self):
        """reasoning_content is a second carrier of model text into the
        request body: a lone surrogate (surrogateescape file reads) must
        be replaced, or httpx raises UnicodeEncodeError on send."""
        c = self._client()
        msgs = [Message(role="assistant", content="answer", reasoning="think\ud800ing")]
        payload = c._payload(msgs, tools=self._tools(), reasoning_replay=True)
        self.assertEqual(payload["messages"][0]["reasoning_content"], "think\ufffding")
        json.dumps(payload).encode("utf-8")  # must not raise

    def test_replay_indices_survive_system_prompt(self):
        payload = self._client()._payload(
            self._reasoning_msgs(), tools=self._tools(), system="SYS", reasoning_replay=True
        )
        self.assertEqual(payload["messages"][0]["role"], "system")
        self.assertEqual(payload["messages"][4]["reasoning_content"], "new thinking")

    def test_replayed_reasoning_matches_payload(self):
        """The estimator hook reports exactly what _payload sends."""
        c = self._client()
        msgs = self._reasoning_msgs()
        rc, replay = c.replayed_reasoning(msgs, self._tools(), True)
        self.assertEqual(rc.should_replay, True)
        self.assertEqual(
            replay,
            {
                1: ("old thinking", "reasoning_content"),
                3: ("new thinking", "reasoning_content"),
            },
        )
        rc_off, replay_off = c.replayed_reasoning(msgs, self._tools(), False)
        self.assertEqual(rc_off.should_replay, False)
        self.assertEqual(replay_off, {})

    def test_replay_uses_field_reasoning_arrived_in(self):
        """A provider that answers in ``reasoning`` (Qwen) is echoed back
        in ``reasoning`` — never converted to reasoning_content."""
        c = self._client(model="qwen3-max")
        msgs = [
            Message(role="user", content="hi"),
            Message(role="assistant", content="a1", reasoning="t1", reasoning_field="reasoning"),
            Message(
                role="assistant", content="a2", reasoning="t2", reasoning_field="reasoning_content"
            ),
        ]
        payload = c._payload(msgs, tools=self._tools(), reasoning_replay=True)
        self.assertEqual(payload["messages"][1]["reasoning"], "t1")
        self.assertNotIn("reasoning_content", payload["messages"][1])
        self.assertEqual(payload["messages"][2]["reasoning_content"], "t2")
        self.assertNotIn("reasoning", payload["messages"][2])

    def test_replay_falls_back_to_reasoning_content(self):
        """Legacy messages without a recorded field (e.g. restored
        sessions) replay under the default key."""
        c = self._client(model="qwen3-max")
        msgs = [Message(role="assistant", content="a", reasoning="t")]
        payload = c._payload(msgs, tools=self._tools(), reasoning_replay=True)
        self.assertEqual(payload["messages"][0]["reasoning_content"], "t")

    def test_image_stripping_keeps_reasoning(self):
        """strip_image_parts rebuilds messages; reasoning must survive."""
        from python_agent_harness.core.models import ImagePart

        c = self._client(model="qwen3-max")
        msgs = [
            Message(
                role="assistant",
                content=[ImagePart(url="https://example.com/a.png")],
                reasoning="saw it",
            )
        ]
        payload = c._payload(msgs, reasoning_replay=True, supports_image_input=False)
        self.assertEqual(payload["messages"][0]["reasoning_content"], "saw it")

    # -- GLM --------------------------------------------------------------
    def test_glm_replays_all_turns_without_tools(self):
        """GLM preserved thinking keeps every turn and needs no tools."""
        c = self._client(model="glm-4.7")
        payload = c._payload(self._reasoning_msgs(), reasoning_replay=True)
        self.assertEqual(payload["messages"][1]["reasoning_content"], "old thinking")
        self.assertEqual(payload["messages"][3]["reasoning_content"], "new thinking")
        self.assertEqual(payload["messages"][1]["content"], "answer")

    def test_glm_replay_nests_clear_thinking_under_thinking(self):
        c = self._client(model="zai/glm-4.6")
        payload = c._payload(self._reasoning_msgs(), tools=self._tools(), reasoning_replay=True)
        self.assertEqual(payload["thinking"], {"type": "enabled", "clear_thinking": False})
        self.assertNotIn("clear_thinking", payload)

    def test_glm_replay_off_omits_thinking(self):
        c = self._client(model="glm-4.7")
        payload = c._payload(self._reasoning_msgs(), reasoning_replay=False)
        self.assertNotIn("thinking", payload)
        self.assertNotIn("clear_thinking", payload)

    def test_deepseek_replay_does_not_add_thinking(self):
        c = self._client(model="deepseek-chat")
        payload = c._payload(self._reasoning_msgs(), tools=self._tools(), reasoning_replay=True)
        self.assertNotIn("thinking", payload)

    def test_qwen_replay_off_omits_preserve_thinking(self):
        c = self._client(model="qwen3-max")
        payload = c._payload(self._reasoning_msgs(), tools=self._tools(), reasoning_replay=False)
        self.assertNotIn("preserve_thinking", payload)


class TestClientCancelCheck(unittest.TestCase):
    """A cancel that lands while the payload is being built (after the
    agent loop's last check, before ``abort`` has a socket to kill) used
    to be cleared by ``chat()`` and the request ran to completion on the
    fresh pool.  ``cancel_check`` is now honored before the request is
    opened and between streamed chunks."""

    def tearDown(self) -> None:
        fake_openai_server.reset_state()

    def test_cancel_before_request_never_opens_it(self):
        from python_agent_harness.llm.client import ApiError, RequestCancelled

        fake_openai_server.reset_state()
        c = make_client()
        try:
            for stream in (True, False):
                with self.subTest(stream=stream), self.assertRaises(RequestCancelled) as cm:
                    c.chat(
                        [Message(role="user", content="hi")],
                        stream=stream,
                        cancel_check=lambda: True,
                    )
                self.assertIsInstance(cm.exception, ApiError)  # existing handlers apply
            self.assertEqual(fake_openai_server.REQUEST_BODIES, [])
        finally:
            c.close()

    def test_cancel_mid_stream_stops_at_next_chunk(self):
        from python_agent_harness.llm.client import RequestCancelled

        fake_openai_server.reset_state()
        fake_openai_server.STREAM_CHUNKS = [
            {"choices": [{"delta": {"content": f"part{i} "}}]} for i in range(5)
        ]
        c = make_client()
        deltas: list[str] = []
        try:
            with self.assertRaises(RequestCancelled):
                c.chat(
                    [Message(role="user", content="hi")],
                    on_delta=deltas.append,
                    # cancel lands once the first chunk has been delivered
                    cancel_check=lambda: bool(deltas),
                )
            self.assertEqual(deltas, ["part0 "])
            self.assertEqual(len(fake_openai_server.REQUEST_BODIES), 1)  # not retried
        finally:
            c.close()

    def test_no_cancel_check_streams_normally(self):
        fake_openai_server.reset_state()
        c = make_client()
        try:
            msg, _ = c.chat([Message(role="user", content="hi")], cancel_check=lambda: False)
            self.assertIn("Hello world", msg.content)
        finally:
            c.close()


class TestCheckHealth(unittest.TestCase):
    """``check_health`` probes the client's own model and maps failures."""

    def _probe(self, response=None, side_effect=None, refresh=False):
        c = Client(base_url="http://h/v1", api_key="k", model="real-model")
        with (
            mock.patch.object(
                httpx.Client, "post", return_value=response, side_effect=side_effect
            ) as post,
            mock.patch.object(c, "_refresh_api_key", return_value=refresh),
        ):
            result = c.check_health()
        c.close()
        return result, post

    def test_ok_sends_configured_model(self):
        (ok, msg), post = self._probe(httpx.Response(200, json={}))
        self.assertEqual((ok, msg), (True, "ok"))
        self.assertEqual(post.call_args.args[0], "http://h/v1/chat/completions")
        self.assertEqual(post.call_args.kwargs["json"]["model"], "real-model")

    def test_sends_no_token_limit(self):
        """Reasoning models reject ``max_tokens``: the probe sends no limit."""
        _, post = self._probe(httpx.Response(200, json={}))
        body = post.call_args.kwargs["json"]
        self.assertNotIn("max_tokens", body)
        self.assertNotIn("max_completion_tokens", body)

    def test_redirect_is_not_healthy(self):
        resp = httpx.Response(302, headers={"Location": "https://sso/login"})
        (ok, msg), _ = self._probe(resp)
        self.assertEqual((ok, msg), (False, "HTTP 302"))

    def test_rate_limited(self):
        (ok, msg), _ = self._probe(httpx.Response(429, json={"error": "slow down"}))
        self.assertEqual((ok, msg), (False, "rate limited (429)"))

    def test_200_with_error_body_is_not_healthy(self):
        resp = httpx.Response(200, json={"error": {"message": "upstream model unavailable"}})
        (ok, msg), _ = self._probe(resp)
        self.assertEqual((ok, msg), (False, "HTTP 200: upstream model unavailable"))

    def test_200_non_json_body_is_healthy(self):
        (ok, msg), _ = self._probe(httpx.Response(200, text="ok"))
        self.assertEqual((ok, msg), (True, "ok"))

    def test_502_is_not_auth_error(self):
        """502 may be in AUTH_REFRESH_STATUS_CODES, but for a probe it
        means the backend is down."""
        with mock.patch.object(config, "AUTH_REFRESH_STATUS_CODES", [401, 502]):
            (ok, msg), _ = self._probe(httpx.Response(502, text="bad gateway"))
        self.assertEqual((ok, msg), (False, "HTTP 502"))

    def test_error_dict_message(self):
        resp = httpx.Response(404, json={"error": {"message": "model not found"}})
        (ok, msg), _ = self._probe(resp)
        self.assertFalse(ok)
        self.assertEqual(msg, "HTTP 404: model not found")

    def test_error_string_message(self):
        (ok, msg), _ = self._probe(httpx.Response(400, json={"error": "bad model"}))
        self.assertEqual((ok, msg), (False, "HTTP 400: bad model"))

    def test_top_level_message(self):
        (ok, msg), _ = self._probe(httpx.Response(400, json={"message": "nope"}))
        self.assertEqual((ok, msg), (False, "HTTP 400: nope"))

    def test_non_json_body(self):
        (ok, msg), _ = self._probe(httpx.Response(500, text="<html>"))
        self.assertEqual((ok, msg), (False, "HTTP 500"))

    def test_non_dict_json_body(self):
        (ok, msg), _ = self._probe(httpx.Response(500, json=["x"]))
        self.assertEqual((ok, msg), (False, "HTTP 500"))

    def test_auth_error(self):
        for code in (401, 403):
            (ok, msg), _ = self._probe(httpx.Response(code, json={}))
            self.assertEqual((ok, msg), (False, f"auth error ({code})"))

    def test_401_refreshes_key_and_retries(self):
        """A 401 re-reads the key and retries the probe once with it."""
        c = Client(base_url="http://h/v1", api_key="k", model="m")
        responses = iter([httpx.Response(401, json={}), httpx.Response(200, json={})])
        with (
            mock.patch.object(
                httpx.Client, "post", side_effect=lambda *a, **kw: next(responses)
            ) as post,
            mock.patch.object(c, "_refresh_api_key", return_value=True) as refresh,
        ):
            self.assertEqual(c.check_health(), (True, "ok"))
        self.assertEqual(post.call_count, 2)
        refresh.assert_called_once()
        c.close()

    def test_401_retry_still_401_reports_auth_error(self):
        c = Client(base_url="http://h/v1", api_key="k", model="m")
        with (
            mock.patch.object(
                httpx.Client, "post", return_value=httpx.Response(401, json={})
            ) as post,
            mock.patch.object(c, "_refresh_api_key", return_value=True),
        ):
            self.assertEqual(c.check_health(), (False, "auth error (401)"))
        self.assertEqual(post.call_count, 2)
        c.close()

    def test_401_no_refresh_no_retry(self):
        """Key unchanged after the refresh wait: fail immediately, no
        second request with the same expired key."""
        c = Client(base_url="http://h/v1", api_key="k", model="m")
        with (
            mock.patch.object(
                httpx.Client, "post", return_value=httpx.Response(401, json={})
            ) as post,
            mock.patch.object(c, "_refresh_api_key", return_value=False) as refresh,
        ):
            self.assertEqual(c.check_health(), (False, "auth error (401)"))
        self.assertEqual(post.call_count, 1)
        refresh.assert_called_once()
        # the refresh wait must be bounded by the probe budget, not the
        # 30 s chat() default — a /model listing must stay responsive
        self.assertEqual(refresh.call_args.kwargs["timeout"], 15.0)
        c.close()

    def test_403_does_not_refresh(self):
        """403 is a permission failure, not an expired key: no refresh,
        no retry."""
        c = Client(base_url="http://h/v1", api_key="k", model="m")
        with (
            mock.patch.object(
                httpx.Client, "post", return_value=httpx.Response(403, json={})
            ) as post,
            mock.patch.object(c, "_refresh_api_key") as refresh,
        ):
            self.assertEqual(c.check_health(), (False, "auth error (403)"))
        self.assertEqual(post.call_count, 1)
        refresh.assert_not_called()
        c.close()

    def test_401_refresh_aborted_reports_aborted(self):
        """Ctrl-C during the refresh wait: the probe reports aborted
        instead of starting a retry nobody waits on."""
        c = Client(base_url="http://h/v1", api_key="k", model="m")
        with (
            mock.patch.object(
                httpx.Client, "post", return_value=httpx.Response(401, json={})
            ) as post,
            mock.patch.object(c, "_refresh_api_key", return_value=False) as refresh,
        ):
            refresh.side_effect = lambda **kw: (c.abort_probe(), False)[1]
            self.assertEqual(c.check_health(), (False, "aborted"))
        self.assertEqual(post.call_count, 1)
        c.close()

    def test_unreachable(self):
        (ok, msg), _ = self._probe(side_effect=httpx.ConnectError("refused"))
        self.assertEqual((ok, msg), (False, "unreachable: ConnectError"))

    def test_os_error(self):
        (ok, msg), _ = self._probe(side_effect=OSError("ssl"))
        self.assertEqual((ok, msg), (False, "unreachable: OSError"))

    def test_client_closed_by_abort_is_unreachable(self):
        """abort() may close the probe client between publication and the
        request; httpx raises RuntimeError for a closed client, which must
        read as "did not answer" rather than escaping as a crash."""
        (ok, msg), _ = self._probe(side_effect=RuntimeError("client has been closed"))
        self.assertEqual((ok, msg), (False, "unreachable: RuntimeError"))

    def test_aborted_client_starts_no_probe_request(self):
        """A probe cancelled before it published its client has no socket to
        wake: it must bail out instead of blocking for the whole timeout."""
        c = Client(base_url="http://h/v1", api_key="k", model="m")
        try:
            c.abort()
            with mock.patch.object(httpx.Client, "post") as post:
                self.assertEqual(c.check_health(), (False, "aborted"))
            post.assert_not_called()
        finally:
            c.close()

    def test_probe_client_is_published_only_while_probing(self):
        """abort() reaches the probe through ``_probe_http``, so it must be
        set during the call and cleared whatever the outcome."""
        seen: list[object] = []
        c = Client(base_url="http://h/v1", api_key="k", model="m")

        def post(client_self, *a, **kw):
            seen.append(c._probe_http)
            return httpx.Response(200, json={})

        try:
            with mock.patch.object(httpx.Client, "post", autospec=True, side_effect=post):
                self.assertEqual(c.check_health(), (True, "ok"))
            self.assertTrue(seen and seen[0] is not None, "probe client not published")
            self.assertIsNone(c._probe_http)  # cleared afterwards
        finally:
            c.close()

    def test_concurrent_probe_does_not_clear_another_probes_slot(self):
        """``_probe_http`` is a single slot: a probe finishing late must not
        unpublish the client a still-running probe needs abort() to reach."""
        import threading

        c = Client(base_url="http://h/v1", api_key="k", model="m")
        first_in_post = threading.Event()
        second_in_post = threading.Event()
        release_second = threading.Event()
        published: list[object] = []
        slot_after_first_finished: list[object] = []

        def post(client_self, *a, **kw):
            published.append(c._probe_http)
            if len(published) == 1:  # first probe: return once the other published
                first_in_post.set()
                second_in_post.wait(timeout=5)
            else:  # second probe: hold the slot until the first one has finished
                second_in_post.set()
                release_second.wait(timeout=5)
            return httpx.Response(200, json={})

        def run():
            c.check_health()

        try:
            with mock.patch.object(httpx.Client, "post", autospec=True, side_effect=post):
                first = threading.Thread(target=run, daemon=True)
                second = threading.Thread(target=run, daemon=True)
                first.start()
                self.assertTrue(first_in_post.wait(timeout=5))
                second.start()
                self.assertTrue(second_in_post.wait(timeout=5))
                first.join(timeout=5)
                self.assertFalse(first.is_alive())
                # the first probe is leaving while the second still owns the slot
                slot_after_first_finished.append(c._probe_http)
                release_second.set()
                second.join(timeout=5)
                self.assertFalse(second.is_alive())
        finally:
            release_second.set()
            c.close()
        self.assertIsNotNone(
            slot_after_first_finished[0], "the finished probe cleared the other's slot"
        )
        self.assertIsNone(c._probe_http)  # the last probe cleared its own on the way out

    def test_abort_probe_skips_the_pool_rebuild(self):
        """The cancel path must not pay a CA-bundle load per profile: a probe
        client is throwaway, so abort_probe wakes it without a new pool."""
        c = Client(base_url="http://h/v1", api_key="k", model="m")
        try:
            before = c._http
            with mock.patch.object(httpx.Client, "close") as close:
                c.abort_probe()  # no probe in flight: nothing to wake
            close.assert_not_called()
            self.assertIs(c._http, before)  # same pool object, not rebuilt
            self.assertTrue(c._aborted)
        finally:
            c.close()

    def test_abort_probe_wakes_and_closes_the_probe_client(self):
        """abort_probe reaches the published probe: the socket is shut down
        (waking recv) and the throwaway client closed."""
        c = Client(base_url="http://h/v1", api_key="k", model="m")
        probe = httpx.Client()
        c._probe_http = probe
        try:
            with (
                mock.patch("python_agent_harness.llm.client._abort_inflight_sockets") as shutdown,
                mock.patch.object(httpx.Client, "close", autospec=True) as close,
            ):
                c.abort_probe()
        finally:
            probe.close()
            c.close()
        self.assertEqual(shutdown.call_args.args[0], probe)
        self.assertIs(close.call_args.args[0], probe)  # the probe, not the main pool
        self.assertIs(c._probe_http, probe)  # check_health's finally clears it

    def test_abort_wakes_a_probe_blocked_in_recv(self):
        """A probe parked in recv must not outlive Ctrl-C: abort() shuts its
        socket down the same way it does for a real request."""
        import threading as _threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        started = _threading.Event()

        class StallHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                self.rfile.read(length or b"{}")
                started.set()
                time.sleep(60)  # never answers: the probe blocks in recv

            def log_message(self, *a):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), StallHandler)
        server.daemon_threads = True
        _threading.Thread(target=server.serve_forever, daemon=True).start()
        host, port = server.server_address
        c = Client(base_url=f"http://{host}:{port}/v1", api_key="k", model="m", timeout=60.0)
        result: list[tuple[bool, str]] = []

        def probe():
            result.append(c.check_health(timeout=60.0))

        t = _threading.Thread(target=probe, daemon=True)
        t.start()
        try:
            self.assertTrue(started.wait(timeout=5), "probe never reached the server")
            time.sleep(0.3)  # the probe is now parked in recv
            c.abort()  # what the TUI does when Ctrl-C cancels the listing
            t.join(timeout=5)
            self.assertFalse(t.is_alive(), "probe still blocked after abort()")
        finally:
            server.shutdown()
            c.close()
        self.assertEqual(len(result), 1)
        self.assertFalse(result[0][0])


if __name__ == "__main__":
    unittest.main()
