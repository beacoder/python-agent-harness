"""Extra attachment tests: magic-byte signature check edges."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root

import tests  # noqa: F401,E402  (side-effect: hermetic config, see tests/__init__.py)
from python_agent_harness.io.attachments import _has_image_signature


class TestHasImageSignature(unittest.TestCase):
    def test_unknown_media_type_accepted(self):
        self.assertTrue(_has_image_signature(b"", "image/unknown-format"))

    def test_known_signature_matches(self):
        self.assertTrue(_has_image_signature(b"\x89PNG\r\n\x1a\nrest", "image/png"))

    def test_too_short_data_rejected(self):
        self.assertFalse(_has_image_signature(b"\x89P", "image/png"))


if __name__ == "__main__":
    unittest.main()
