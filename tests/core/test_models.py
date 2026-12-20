"""Data-model unit tests: Message text extraction / serialization."""

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root

import tests  # noqa: F401,E402  (side-effect: hermetic config, see tests/__init__.py)
from python_agent_harness.core.models import (
    Message,
    TextPart,
    ToolCall,
    ToolSpec,
    Usage,
    arg_repr,
    cache_hit_pct,
    display_args,
    ensure_unique_tool_call_ids,
    extract_reasoning,
    extract_reasoning_field,
)


class TestEnsureUniqueToolCallIds(unittest.TestCase):
    @staticmethod
    def _assistant(*ids):
        return Message(
            role="assistant",
            content="",
            tool_calls=[ToolCall(id=i, name="Read", arguments="{}") for i in ids],
        )

    def test_unique_ids_are_kept(self):
        history = [self._assistant("a")]
        msg = self._assistant("b", "c")
        ensure_unique_tool_call_ids(msg, history)
        self.assertEqual([tc.id for tc in msg.tool_calls], ["b", "c"])

    def test_id_reused_from_history_is_renamed(self):
        history = [Message(role="user", content="go"), self._assistant("call_0")]
        msg = self._assistant("call_0", "call_1")
        ensure_unique_tool_call_ids(msg, history)
        self.assertNotEqual(msg.tool_calls[0].id, "call_0")
        self.assertEqual(msg.tool_calls[1].id, "call_1")

    def test_empty_and_in_message_duplicates_are_renamed(self):
        msg = self._assistant("", "x", "x")
        ensure_unique_tool_call_ids(msg, [])
        ids = [tc.id for tc in msg.tool_calls]
        self.assertEqual(len(set(ids)), 3)
        self.assertTrue(all(ids))
        self.assertEqual(ids[1], "x")

    def test_no_tool_calls_is_noop(self):
        msg = Message(role="assistant", content="hi")
        ensure_unique_tool_call_ids(msg, [self._assistant("a")])
        self.assertIsNone(msg.tool_calls)


class TestExtractReasoning(unittest.TestCase):
    def test_reasoning_content_key(self):
        self.assertEqual(extract_reasoning({"reasoning_content": "mulling"}), "mulling")

    def test_reasoning_key(self):
        self.assertEqual(extract_reasoning({"reasoning": "mulling"}), "mulling")

    def test_reasoning_content_wins(self):
        self.assertEqual(extract_reasoning({"reasoning_content": "a", "reasoning": "b"}), "a")

    def test_missing(self):
        self.assertEqual(extract_reasoning({"content": "x"}), "")

    def test_non_string_dropped(self):
        self.assertEqual(extract_reasoning({"reasoning": [{"type": "text", "text": "x"}]}), "")
        self.assertEqual(extract_reasoning({"reasoning_content": None}), "")
        self.assertEqual(extract_reasoning({"reasoning": ""}), "")


class TestExtractReasoningField(unittest.TestCase):
    def test_reasoning_content_key(self):
        self.assertEqual(
            extract_reasoning_field({"reasoning_content": "mulling"}),
            ("mulling", "reasoning_content"),
        )

    def test_reasoning_key(self):
        self.assertEqual(
            extract_reasoning_field({"reasoning": "mulling"}),
            ("mulling", "reasoning"),
        )

    def test_reasoning_content_wins(self):
        self.assertEqual(
            extract_reasoning_field({"reasoning_content": "a", "reasoning": "b"}),
            ("a", "reasoning_content"),
        )

    def test_missing(self):
        self.assertEqual(extract_reasoning_field({"content": "x"}), ("", ""))


class TestMessageText(unittest.TestCase):
    """Message.text() flattens multimodal content lists the same way the
    client does: strings, text parts and thinking parts joined; anything
    else skipped."""

    def test_list_content_parts_flattened(self):
        m = Message(
            role="user",
            content=[
                "plain ",
                {"type": "text", "text": "text part "},
                {"type": "thinking", "thinking": "inner thought"},
                {"type": "image", "image_url": "x"},
            ],
        )
        self.assertEqual(m.text(), "plain text part inner thought")

    def test_dict_without_text_or_thinking_skipped(self):
        m = Message(role="user", content=[{"type": "image", "url": "x"}])
        self.assertEqual(m.text(), "")

    def test_list_with_no_text_parts_is_empty(self):
        m = Message(role="user", content=[{"role": "x"}])
        self.assertEqual(m.text(), "")

    def test_none_content_is_empty(self):
        self.assertEqual(Message(role="user").text(), "")

    def test_empty_list_content_is_empty(self):
        m = Message(role="user", content=[])
        self.assertEqual(m.text(), "")


class TestMessageToApi(unittest.TestCase):
    def test_tool_calls_with_dict_arguments_json_encoded(self):
        m = Message(
            role="assistant",
            content="",
            tool_calls=[ToolCall(id="c1", name="Bash", arguments={"command": "ls"})],
        )
        api = m.to_api()
        self.assertEqual(
            json.loads(api["tool_calls"][0]["function"]["arguments"]),
            {"command": "ls"},
        )

    def test_tool_call_id_and_name_serialized(self):
        m = Message(role="tool", content="result", tool_call_id="c1", name="Bash")
        api = m.to_api()
        self.assertEqual(api["tool_call_id"], "c1")
        self.assertEqual(api["name"], "Bash")

    def test_none_content_omitted(self):
        api = Message(role="assistant").to_api()
        self.assertEqual(api, {"role": "assistant"})

    def test_lone_surrogates_are_replaced_at_the_api_boundary(self):
        """Tools read files with errors="surrogateescape", so a conversation
        can carry lone surrogates.  A request body containing one cannot be
        encoded to UTF-8 (httpx raised UnicodeEncodeError), so they are
        replaced with U+FFFD on the way out — the stored message keeps the
        original bytes."""
        m = Message(role="user", content="caf\udce9 byte")
        api = m.to_api()
        self.assertEqual(api["content"], "caf\ufffd byte")
        json.dumps(api).encode("utf-8")  # must not raise
        self.assertEqual(m.content, "caf\udce9 byte")  # stored copy untouched

    def test_lone_surrogates_in_tool_arguments_are_replaced(self):
        m = Message(
            role="assistant",
            content="",
            tool_calls=[ToolCall(id="c1", name="Edit", arguments='{"new_str": "caf\udce9"}')],
        )
        args = m.to_api()["tool_calls"][0]["function"]["arguments"]
        self.assertNotIn("\udce9", args)
        json.dumps(m.to_api()).encode("utf-8")

    def test_lone_surrogates_in_text_parts_are_replaced(self):
        m = Message(role="user", content=[TextPart(text="caf\udce9")])
        parts = m.to_api()["content"]
        self.assertEqual(parts[0]["text"], "caf\ufffd")

    def test_non_ascii_content_is_preserved(self):
        """Sanitization must touch only surrogates: legitimate non-ASCII
        (CJK, emoji, accents) has to reach the provider unchanged."""
        text = "日本語 🎉 café"
        self.assertEqual(Message(role="user", content=text).to_api()["content"], text)

    def test_content_sent_verbatim_despite_reasoning(self):
        """Content is answer-only: to_api() never edits it based on the
        reasoning (a prefix/substring match used to cut real answer text)."""
        for content, reasoning in (
            ("The answer is 42.", "The"),
            ("Fix parser bug", "bug"),
            ("Line one\nLine two", "\n"),
        ):
            m = Message(role="assistant", content=content, reasoning=reasoning)
            self.assertEqual(m.to_api()["content"], content)
            self.assertEqual(m.text(), content)
            self.assertNotIn("reasoning_content", m.to_api())

    def test_no_reasoning_leaves_content_untouched(self):
        m = Message(role="assistant", content="plain answer")
        self.assertEqual(m.to_api()["content"], "plain answer")


class TestToolParameters(unittest.TestCase):
    def test_tool_parameters_default_is_a_plain_dict(self):
        """Tool is an ABC, not a dataclass: the parameters default must
        be a real dict, not a dataclasses.field() sentinel (which would
        break JSON serialization for any tool that forgot to override
        it)."""
        import dataclasses

        from python_agent_harness.tools.base import Tool

        self.assertIsInstance(Tool.parameters, dict)
        self.assertFalse(isinstance(Tool.parameters, dataclasses.Field))


class TestToolSpecAndUsage(unittest.TestCase):
    def test_tool_spec_to_api(self):
        spec = ToolSpec(name="Read", description="read a file", parameters={"type": "object"})
        api = spec.to_api()
        self.assertEqual(api["type"], "function")
        self.assertEqual(api["function"]["name"], "Read")
        self.assertEqual(api["function"]["parameters"], {"type": "object"})

    def test_usage_defaults(self):
        u = Usage()
        self.assertEqual((u.input_tokens, u.output_tokens, u.cached_tokens), (0, 0, 0))

    def test_cache_hit_pct_is_a_percentage_of_input(self):
        """prompt_tokens includes cached tokens, so the denominator is input_tokens."""
        u = Usage(input_tokens=100, cached_tokens=90)
        self.assertEqual(u.cache_hit_pct, 90.0)

    def test_cache_hit_pct_partial_and_rounded(self):
        u = Usage(input_tokens=300, cached_tokens=100)
        self.assertEqual(u.cache_hit_pct, 33.3)

    def test_cache_hit_pct_none_without_input(self):
        """No input billed -> no denominator -> None, not zero."""
        self.assertIsNone(Usage().cache_hit_pct)
        self.assertIsNone(Usage(cached_tokens=50).cache_hit_pct)

    def test_cache_hit_pct_helper_matches_property(self):
        self.assertEqual(cache_hit_pct(90, 100), Usage(100, 0, 90).cache_hit_pct)
        self.assertIsNone(cache_hit_pct(0, 0))
        self.assertIsNone(cache_hit_pct(10, 0))

    def test_cache_hit_pct_clamped_to_range(self):
        """Inconsistent provider pairs (cached > total, negatives) clamp."""
        self.assertEqual(cache_hit_pct(150, 100), 100.0)
        self.assertEqual(cache_hit_pct(-10, 100), 0.0)


class TestDisplayArgs(unittest.TestCase):
    """display_args builds the short tool-call labels shown by the TUI
    and shipped to hosting UIs on the ``tool_calls`` notify event."""

    def test_decoded_args_become_repr_pairs(self):
        self.assertEqual(
            display_args({"command": "ls -la", "timeout": 30}),
            {"command": "'ls -la'", "timeout": "30"},
        )

    def test_raw_json_string_is_parsed(self):
        self.assertEqual(display_args('{"path": "/tmp/a.py"}'), {"path": "'/tmp/a.py'"})

    def test_unparseable_args_yield_nothing(self):
        """A model can truncate its own JSON; a label is not worth raising."""
        self.assertEqual(display_args("{file_path"), {})
        self.assertEqual(display_args("[1, 2]"), {})  # valid JSON, not a dict

    def test_content_is_excluded(self):
        """A Write/Edit payload is megabytes -- far too big for a label,
        and it is rendered as a diff instead."""
        out = display_args({"path": "/a", "content": "x" * 5000})
        self.assertEqual(out, {"path": "'/a'"})

    def test_long_values_are_truncated(self):
        out = display_args({"command": "echo " + "y" * 300})
        self.assertEqual(len(out["command"]), 100)
        self.assertTrue(out["command"].endswith("…"))

    def test_arg_repr_keeps_short_values_intact(self):
        self.assertEqual(arg_repr("ok"), "'ok'")
        self.assertEqual(arg_repr(5), "5")


if __name__ == "__main__":
    unittest.main()
