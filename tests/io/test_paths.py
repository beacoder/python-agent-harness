"""Tests for io.paths.store_redirected_path (Microsoft Store Python AppData redirection)."""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root

import tests  # noqa: F401,E402  (side-effect: hermetic config, see tests/__init__.py)
from python_agent_harness.io import paths

FAMILY = "PythonSoftwareFoundation.Python.3.12_qbz5n2kfra8p0"


class TestStoreRedirectedPath(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.appdata = Path(tmp.name) / "AppData"
        self.local = self.appdata / "Local"
        self.config = self.appdata / "Roaming" / "python-agent-harness" / "config.json"
        self.real = (
            self.local / "Packages" / FAMILY / "LocalCache" / "Roaming"
            / "python-agent-harness" / "config.json"
        )  # fmt: skip
        env = mock.patch.dict(os.environ, {"LOCALAPPDATA": str(self.local)})
        env.start()
        self.addCleanup(env.stop)

    def _family(self, family):
        return mock.patch.object(paths, "_package_family_name", return_value=family)

    def _make_redirected_copy(self):
        self.real.parent.mkdir(parents=True)
        self.real.write_text("{}")

    def test_store_python_reports_redirected_copy(self):
        self._make_redirected_copy()
        with self._family(FAMILY):
            self.assertEqual(paths.store_redirected_path(self.config), self.real)

    def test_regular_python_returns_none(self):
        self._make_redirected_copy()
        with self._family(None):
            self.assertIsNone(paths.store_redirected_path(self.config))

    def test_no_redirected_copy_returns_none(self):
        # Store build that writes to the real AppData: nothing to point at
        with self._family(FAMILY):
            self.assertIsNone(paths.store_redirected_path(self.config))

    def test_path_outside_appdata_returns_none(self):
        self._make_redirected_copy()
        with self._family(FAMILY):
            self.assertIsNone(paths.store_redirected_path(self.appdata.parent / "config.json"))

    def test_missing_localappdata_returns_none(self):
        self._make_redirected_copy()
        with self._family(FAMILY), mock.patch.dict(os.environ, clear=True):
            self.assertIsNone(paths.store_redirected_path(self.config))

    def test_package_family_name(self):
        name = paths._package_family_name()  # Windows: exercises the real ctypes call
        if sys.platform == "win32":
            self.assertTrue(name is None or name.startswith("PythonSoftwareFoundation."))
        else:
            self.assertIsNone(name)


if __name__ == "__main__":
    unittest.main()
