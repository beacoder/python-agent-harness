"""Tests for multimodal content parts, image loading, and serialization."""

import base64
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root

import tests  # noqa: F401,E402  (side-effect: hermetic config, see tests/__init__.py)
from python_agent_harness.core.models import ImagePart, Message, TextPart
from python_agent_harness.session.config import DEFAULT_LLM, load_llm_config


class TestTextPart(unittest.TestCase):
    def test_text_part_to_api(self):
        p = TextPart(text="hello")
        self.assertEqual(p.to_api(), {"type": "text", "text": "hello"})


class TestImagePart(unittest.TestCase):
    def test_image_part_to_api(self):
        p = ImagePart(data=b"\x89PNG fake", media_type="image/png")
        api = p.to_api()
        self.assertEqual(api["type"], "image_url")
        self.assertIn("image_url", api)
        url = api["image_url"]["url"]
        self.assertTrue(url.startswith("data:image/png;base64,"))

    def test_image_part_data_url_exact_bytes(self):
        """The data URL is the prefix and the standard base64 payload
        joined into one string — nothing (newline, space) in between."""
        data = b"\x89PNG fake"
        p = ImagePart(data=data, media_type="image/png")
        expected = "data:image/png;base64," + base64.b64encode(data).decode("ascii")
        self.assertEqual(p.to_api()["image_url"]["url"], expected)

    def test_image_part_media_type_reaches_the_url(self):
        """The part's own media_type is used, not a hardcoded image/png."""
        p = ImagePart(data=b"\xff\xd8", media_type="image/jpeg")
        self.assertTrue(p.to_api()["image_url"]["url"].startswith("data:image/jpeg;base64,"))

    def test_image_part_encodes_once_across_to_api_calls(self):
        """to_api() runs every round (API payload + token estimation), so
        the base64 encoding happens once at construction and later calls
        return the cached string verbatim instead of re-encoding."""
        data = b"\x89PNG" + b"\x00" * 10_000
        with mock.patch.object(base64, "b64encode", wraps=base64.b64encode) as enc:
            p = ImagePart(data=data, media_type="image/png")
            first = p.to_api()["image_url"]["url"]
            second = p.to_api()["image_url"]["url"]
        self.assertEqual(enc.call_count, 1)  # once, not per to_api() call
        self.assertIs(first, second)  # the same cached string object
        self.assertEqual(first, "data:image/png;base64," + base64.b64encode(data).decode("ascii"))

    def test_image_part_default_media_type(self):
        p = ImagePart(data=b"x")
        self.assertEqual(p.media_type, "image/png")

    def test_image_part_url_to_api(self):
        p = ImagePart.from_url("https://example.com/image.jpg")
        api = p.to_api()
        self.assertEqual(
            api,
            {"type": "image_url", "image_url": {"url": "https://example.com/image.jpg"}},
        )

    def test_image_part_url_takes_precedence_over_data(self):
        p = ImagePart(data=b"\x89PNG", url="https://example.com/image.jpg")
        self.assertEqual(
            p.to_api(),
            {"type": "image_url", "image_url": {"url": "https://example.com/image.jpg"}},
        )

    def test_image_part_no_source_raises(self):
        p = ImagePart()
        with self.assertRaises(ValueError):
            p.to_api()

    def test_multimodal_url_image_to_api(self):
        m = Message(
            role="user",
            content=[
                TextPart(text="What is this?"),
                ImagePart.from_url("https://example.com/image.jpg"),
            ],
        )
        api = m.to_api()
        self.assertEqual(
            api["content"][1],
            {"type": "image_url", "image_url": {"url": "https://example.com/image.jpg"}},
        )


class TestMessageMultimodal(unittest.TestCase):
    def test_text_only_message_unchanged(self):
        m = Message(role="user", content="hello")
        self.assertEqual(m.to_api(), {"role": "user", "content": "hello"})
        self.assertEqual(m.text(), "hello")

    def test_multimodal_message_to_api(self):
        m = Message(
            role="user",
            content=[
                TextPart(text="What is this?"),
                ImagePart(data=b"\x89PNG fake", media_type="image/png"),
            ],
        )
        api = m.to_api()
        self.assertEqual(api["role"], "user")
        content = api["content"]
        self.assertIsInstance(content, list)
        self.assertEqual(len(content), 2)
        self.assertEqual(content[0], {"type": "text", "text": "What is this?"})
        self.assertEqual(content[1]["type"], "image_url")
        self.assertIn("image_url", content[1])

    def test_multimodal_text_extraction(self):
        m = Message(
            role="user",
            content=[
                TextPart(text="hello "),
                ImagePart(data=b"x"),
                TextPart(text="world"),
            ],
        )
        self.assertEqual(m.text(), "hello world")

    def test_image_only_message_text_is_empty(self):
        m = Message(role="user", content=[ImagePart(data=b"x")])
        self.assertEqual(m.text(), "")

    def test_mixed_string_and_parts(self):
        m = Message(
            role="user",
            content=["plain ", TextPart(text="text"), ImagePart(data=b"x")],
        )
        self.assertEqual(m.text(), "plain text")

    def test_dict_parts_still_work(self):
        m = Message(
            role="user",
            content=[{"type": "text", "text": "dict text"}],
        )
        self.assertEqual(m.text(), "dict text")

    def test_reasoning_never_alters_string_content(self):
        m = Message(role="assistant", content="thinking\n\nanswer", reasoning="thinking")
        self.assertEqual(m.to_api()["content"], "thinking\n\nanswer")
        self.assertNotIn("reasoning_content", m.to_api())


class TestSupportsImageInputSetting(unittest.TestCase):
    def test_default_is_false(self):
        self.assertFalse(DEFAULT_LLM["supports_image_input"])

    def test_config_llm_supports_image_input(self):
        import json

        with tempfile.TemporaryDirectory() as d:
            cfg = os.path.join(d, "config.json")
            with open(cfg, "w") as f:
                json.dump({"llm": {"supports_image_input": True}}, f)
            self.assertTrue(load_llm_config(cfg)["supports_image_input"])


class TestImageTokenEstimation(unittest.TestCase):
    def test_image_parts_counted_in_payload(self):
        from python_agent_harness.core import token_estimator as te

        img = ImagePart(data=b"\x89PNG" + b"\x00" * 5000, media_type="image/png")
        msg = Message(role="user", content=[TextPart(text="what is this?"), img])
        tokens = te.estimate_payload_tokens(None, [msg.to_api()], [])
        # image contributes a flat estimate, not the huge base64 length
        self.assertGreaterEqual(tokens, te.IMAGE_TOKEN_ESTIMATE)
        self.assertLess(tokens, te.IMAGE_TOKEN_ESTIMATE + 100)

    def test_count_image_tokens_multiple(self):
        from python_agent_harness.core import token_estimator as te

        img = ImagePart(data=b"\x89PNG", media_type="image/png")
        msg = Message(role="user", content=[img, img])
        self.assertEqual(te.count_image_tokens([msg.to_api()]), 2 * te.IMAGE_TOKEN_ESTIMATE)

    def test_no_images_no_image_tokens(self):
        from python_agent_harness.core import token_estimator as te

        msg = Message(role="user", content="just text")
        self.assertEqual(te.count_image_tokens([msg.to_api()]), 0)


class TestClientImageStripping(unittest.TestCase):
    """When the model doesn't support images, the Client should strip
    ImagePart from message content before sending."""

    def test_strip_image_parts_from_message(self):
        from python_agent_harness.llm.client import _strip_image_parts

        m = Message(
            role="user",
            content=[TextPart(text="hello"), ImagePart(data=b"x")],
        )
        stripped = _strip_image_parts(m)
        self.assertEqual(stripped.content, "hello")

    def test_strip_image_parts_all_images(self):
        from python_agent_harness.llm.client import _strip_image_parts

        m = Message(role="user", content=[ImagePart(data=b"x"), ImagePart(data=b"y")])
        stripped = _strip_image_parts(m)
        # An image-only message must not collapse to an empty string (some
        # backends reject a blank user turn); a placeholder is substituted.
        self.assertEqual(stripped.content, "[2 images omitted: model does not support image input]")

    def test_strip_image_parts_no_images_unchanged(self):
        from python_agent_harness.llm.client import _strip_image_parts

        m = Message(role="user", content="plain text")
        stripped = _strip_image_parts(m)
        self.assertIs(stripped, m)

    def test_strip_preserves_other_fields(self):
        from python_agent_harness.llm.client import _strip_image_parts

        m = Message(
            role="user",
            content=[TextPart(text="hello"), ImagePart(data=b"x")],
            tool_call_id="c1",
            name="test",
        )
        stripped = _strip_image_parts(m)
        self.assertEqual(stripped.role, "user")
        self.assertEqual(stripped.tool_call_id, "c1")
        self.assertEqual(stripped.name, "test")

    def test_strip_dict_image_parts(self):
        """Raw dict parts shaped like OpenAI image_url content are stripped."""
        from python_agent_harness.llm.client import _strip_image_parts

        m = Message(
            role="user",
            content=[
                {"type": "text", "text": "hello"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,xxx"}},
            ],
        )
        stripped = _strip_image_parts(m)
        # dict text parts collapse to a plain string like TextPart does
        self.assertEqual(stripped.content, "hello")

    def test_strip_dict_image_parts_all_images(self):
        from python_agent_harness.llm.client import _strip_image_parts

        m = Message(
            role="user",
            content=[{"type": "image_url", "image_url": {"url": "data:image/png;base64,xxx"}}],
        )
        stripped = _strip_image_parts(m)
        # image-only content collapses to a placeholder, not an empty string
        self.assertEqual(stripped.content, "[1 image omitted: model does not support image input]")

    def test_strip_mixed_dict_and_text_parts(self):
        from python_agent_harness.llm.client import _strip_image_parts

        m = Message(
            role="user",
            content=[
                "plain ",
                {"type": "text", "text": "dict text"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,xxx"}},
            ],
        )
        stripped = _strip_image_parts(m)
        # str + dict text parts collapse to a plain string
        self.assertEqual(stripped.content, "plain dict text")
        # the original message is not mutated
        self.assertEqual(len(m.content), 3)


class TestConversationText(unittest.TestCase):
    """Injected tool-media messages are not persisted as user turns."""

    def test_tool_media_followup_not_persisted_as_user_turn(self):
        """A tool's media follow-up is not a user turn: its tool message
        is dropped on restore, so persisting the media alone would leave
        a stray user message."""
        from python_agent_harness.session.session import Session

        messages = [
            Message(role="user", content="look"),
            Message(role="tool", content="[image attached]", tool_call_id="1", name="Read"),
            Message(role="user", content=[ImagePart(data=b"x")], injected=True),
        ]
        dummy = type("Dummy", (), {"_conversation_text": Session._conversation_text})()
        text = dummy._conversation_text(messages)
        self.assertIn("**user**: look", text)
        self.assertNotIn("image attachment", text)


class TestLoadImage(unittest.TestCase):
    """load_image: every rejection path, and the accepted shapes."""

    PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 8
    JPEG = b"\xff\xd8\xff\xe0" + b"\x00" * 12

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def _file(self, name: str, data: bytes) -> str:
        p = os.path.join(self.tmp.name, name)
        with open(p, "wb") as f:
            f.write(data)
        return p

    def _load(self, *args, **kwargs):
        from python_agent_harness.io.attachments import load_image

        return load_image(*args, **kwargs)

    def _error(self, result) -> str:
        from python_agent_harness.io.attachments import AttachmentError

        self.assertIsInstance(result, AttachmentError)
        return result.message

    def test_valid_png_held_as_data_url(self):
        p = self._file("a.png", self.PNG)
        part = self._load(p)
        self.assertIsInstance(part, ImagePart)
        self.assertIsNone(part.data)
        self.assertEqual(part.media_type, "image/png")
        self.assertEqual(part.path, p)
        self.assertEqual(
            part.url, "data:image/png;base64," + base64.b64encode(self.PNG).decode("ascii")
        )

    def test_unsupported_extension(self):
        p = self._file("a.bmp", self.PNG)
        self.assertIn("not a supported image type", self._error(self._load(p)))

    def test_sniffed_type_for_extensionless_file(self):
        p = self._file("shot", self.PNG)
        part = self._load(p, media_type="image/png")
        self.assertIsInstance(part, ImagePart)
        self.assertEqual(part.media_type, "image/png")

    def test_missing_file_names_display_path(self):
        missing = os.path.join(self.tmp.name, "gone.png")
        msg = self._error(self._load(missing, "gone.png"))
        self.assertIn("cannot read gone.png", msg)

    def test_oversized_file_rejected_before_reading(self):
        from python_agent_harness.io import attachments

        p = self._file("big.png", self.PNG)
        with (
            mock.patch.object(attachments, "MAX_IMAGE_SIZE", 8),
            mock.patch("builtins.open", side_effect=AssertionError("file was read")),
        ):
            msg = self._error(self._load(p))
        self.assertIn("image too large", msg)

    def test_empty_file(self):
        p = self._file("empty.png", b"")
        self.assertIn("image file is empty", self._error(self._load(p)))

    def test_unreadable_file(self):
        p = self._file("locked.png", self.PNG)
        with mock.patch("builtins.open", side_effect=PermissionError("denied")):
            msg = self._error(self._load(p))
        self.assertIn("cannot read", msg)
        self.assertIn("denied", msg)

    def test_file_grown_after_size_check(self):
        """The read is capped, so a file that grew past the limit is still refused."""
        from python_agent_harness.io import attachments

        p = self._file("growing.png", self.PNG)
        with (
            mock.patch.object(attachments, "MAX_IMAGE_SIZE", 8),
            mock.patch("os.path.getsize", return_value=4),
        ):
            msg = self._error(self._load(p))
        self.assertIn("image too large", msg)

    def test_mislabelled_image_uses_sniffed_type(self):
        p = self._file("photo.png", self.JPEG)
        part = self._load(p)
        self.assertIsInstance(part, ImagePart)
        self.assertEqual(part.media_type, "image/jpeg")
        self.assertTrue(part.url.startswith("data:image/jpeg;base64,"))

    def test_non_image_content_rejected(self):
        p = self._file("notes.png", b"just some text, not an image")
        msg = self._error(self._load(p))
        self.assertIn("does not look like a image/png image", msg)
        self.assertIn("does not match the .png extension", msg)

    def test_non_image_content_without_extension(self):
        p = self._file("notes", b"just some text, not an image")
        msg = self._error(self._load(p, media_type="image/png"))
        self.assertIn("does not look like a image/png image", msg)
        self.assertNotIn("extension", msg)


if __name__ == "__main__":
    unittest.main()
