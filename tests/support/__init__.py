"""support tests."""

import os
import unittest


def symlink_or_skip(testcase: unittest.TestCase, target: str, link: str) -> None:
    """Create a symlink, skipping TESTCASE where the platform forbids it.

    Windows only allows symlinks in developer mode or from an elevated
    process, so a CI runner without that privilege raises WinError 1314
    before the test's actual behavior is exercised.
    """
    try:
        os.symlink(target, link)
    except (OSError, NotImplementedError) as e:
        testcase.skipTest(f"symlink creation not supported: {e}")
