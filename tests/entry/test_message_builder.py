"""Unit tests for ``UserMessageBuilder`` — message construction without
a session or controller.

These exercise the extracted module directly (the Controller adapter is
covered by ``tests/entry/test_controller_extra.py``); the point is that
building is now testable standalone, which was the reason for the
extraction.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root

import tests  # noqa: F401,E402  (side-effect: hermetic config, see tests/__init__.py)
from python_agent_harness.core.models import Message
from python_agent_harness.entry.message_builder import UserMessageBuilder


def _builder() -> UserMessageBuilder:
    return UserMessageBuilder()


class TestMessageInput(unittest.TestCase):
    def test_prebuilt_message_passes_through_identity(self):
        original = Message(role="user", content="already built")
        built = _builder().build(original)
        self.assertIs(built.message, original)
        self.assertEqual(built.display_text, "already built")


class TestPlainText(unittest.TestCase):
    def test_plain_text_roundtrip(self):
        built = _builder().build("just text")
        self.assertIsNotNone(built.message)
        assert built.message is not None
        self.assertEqual(built.message.content, "just text")
        self.assertEqual(built.display_text, "just text")


if __name__ == "__main__":
    unittest.main()
