"""Shared helpers for tests that drive a real Chromium through Playwright.

Those tests need Playwright's Chromium (`python -m playwright install chromium`). Where it is missing, they skip
instead of erroring, and they never leave Playwright's event loop running: a half-started Playwright makes every
later `asyncio.run()` in the same test run fail ("cannot be called from a running event loop").
"""

from __future__ import annotations

import functools
import subprocess
import sys
import unittest

from playwright.sync_api import sync_playwright

_PROBE = (
    "from playwright.sync_api import sync_playwright\n"
    "with sync_playwright() as p:\n"
    "    p.chromium.launch().close()\n"
)
SKIP_REASON = "Playwright's Chromium can't start here (run: python -m playwright install chromium)"


@functools.cache
def chromium_available() -> bool:
    """True when Chromium launches. Checked once per test run, in a separate process so nothing leaks."""
    try:
        result = subprocess.run([sys.executable, "-c", _PROBE], capture_output=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0


def skip_without_chromium() -> None:
    if not chromium_available():
        raise unittest.SkipTest(SKIP_REASON)


def requires_chromium(test):
    """Decorate a test method so it skips when Chromium can't start. Checked when it runs, not at import."""

    @functools.wraps(test)
    def wrapper(*args, **kwargs):
        skip_without_chromium()
        return test(*args, **kwargs)

    return wrapper


def start_browser():
    """Start Playwright and launch Chromium for a setUpClass. Stops Playwright again if the launch fails."""
    skip_without_chromium()
    playwright = sync_playwright().start()
    try:
        return playwright, playwright.chromium.launch()
    except BaseException:
        playwright.stop()
        raise
