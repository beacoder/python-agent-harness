"""Unit tests for ``UserMessageBuilder`` — message construction without
a session or controller.

These exercise the extracted module directly (the Controller adapter is
covered by ``tests/entry/test_controller_extra.py``); the point is that
building is now testable standalone, which was the reason for the
extraction.
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root

import tests  # noqa: F401,E402  (side-effect: hermetic config, see tests/__init__.py)
from python_agent_harness.core.models import ImagePart, Message, TextPart
from python_agent_harness.entry.message_builder import UserMessageBuilder
from python_agent_harness.io.attachments import AttachmentError


def _builder(project_dir: str = "/tmp", model: str = "test-model") -> UserMessageBuilder:
    b = UserMessageBuilder(project_dir=project_dir, model=model, supports_image_input=False)
    return b


class TestMessageInput(unittest.TestCase):
    def test_prebuilt_message_passes_through_identity(self):
        original = Message(role="user", content="already built")
        built = _builder().build(original)
        self.assertIs(built.message, original)
        self.assertEqual(built.display_text, "already built")
        self.assertEqual(built.errors, [])
        self.assertEqual(built.warnings, [])

    def test_empty_text_message_uses_placeholder_display(self):
        built = _builder().build(Message(role="user", content=""))
        self.assertEqual(built.display_text, "(attachment)")

    def test_message_with_image_warns_when_model_cannot_see(self):
        msg = Message(role="user", content=[ImagePart(data=b"foo")])
        built = _builder(model="blind-model").build(msg)
        self.assertEqual(len(built.warnings), 1)
        self.assertIn("blind-model", built.warnings[0])
        self.assertIn("will be ignored", built.warnings[0])

    def test_message_with_image_no_warning_when_model_supports_images(self):
        b = UserMessageBuilder(project_dir="/tmp", model="vision-model", supports_image_input=True)
        msg = Message(role="user", content=[ImagePart(data=b"foo")])
        self.assertEqual(b.build(msg).warnings, [])


class TestPlainText(unittest.TestCase):
    def test_plain_text_roundtrip(self):
        built = _builder().build("just text")
        self.assertIsNotNone(built.message)
        assert built.message is not None
        self.assertEqual(built.message.content, "just text")
        self.assertEqual(built.display_text, "just text")
        self.assertEqual(built.errors, [])
        self.assertEqual(built.warnings, [])


class TestAttachments(unittest.TestCase):
    def test_attachment_only_produces_multimodal_message(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "notes.txt"), "w") as f:
                f.write("content\n")
            built = _builder(project_dir=d).build("@notes.txt")
        self.assertEqual(built.errors, [])
        self.assertIsNotNone(built.message)
        assert isinstance(built.message.content, list)
        self.assertIsInstance(built.message.content[0], TextPart)
        self.assertEqual(built.display_text, "notes.txt")

    def test_text_plus_attachment_keeps_text_and_parts(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "data.csv"), "w") as f:
                f.write("a,b\n")
            built = _builder(project_dir=d).build("look at @data.csv please")
        assert isinstance(built.message.content, list)
        self.assertIn("look at", built.message.content[0].text)
        self.assertTrue(built.display_text.startswith("look at"))

    def test_only_failed_references_yields_none_message(self):
        with mock.patch(
            "python_agent_harness.entry.message_builder.parse_at_references",
            return_value=("", [], [AttachmentError("missing.txt", "boom")]),
        ):
            built = _builder().build("@missing.txt")
        self.assertIsNone(built.message)
        self.assertEqual(built.display_text, "")
        self.assertEqual(len(built.errors), 1)


if __name__ == "__main__":
    unittest.main()
