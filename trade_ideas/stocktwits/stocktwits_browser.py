"""Renew the Stocktwits OAuth sign-in by reusing a saved real-Chrome session (no passwords stored).

Stocktwits' MCP sign-in is a web page with "Continue with Google". Google refuses to sign in inside a
browser that Playwright launched, and passwords/2-step prompts can't be scripted safely. So instead:

1. **One time**, a normal Chrome window opens on a dedicated profile (`browser_profile` in config.toml) and
   *you* sign in with Google (Connection page > "Sign in with saved browser").
2. **After that**, whenever the MCP token can't refresh, this module opens the same profile (headless first,
   a visible window only if needed), and clicks through the pages that don't need you: the Stocktwits
   authorize button, "Continue with Google", the Google account chooser (your already-signed-in account) and
   Google's "Continue" confirmation. The authorization code is read from the redirect request.

It never types a password and never touches CAPTCHAs or verification challenges: when Google or Stocktwits
asks for one, it stops with `needs_human=True` so the caller can ask you to sign in again.
"""

from __future__ import annotations

import os
import re
import socket
import subprocess
import time
import urllib.request
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from trade_ideas.core import settings

LOCK_PATH = settings.ROOT / "logs" / "stocktwits_browser.lock"

_CHALLENGE_SELECTORS = (
    'iframe[src*="turnstile" i]',
    'iframe[src*="recaptcha" i]',
    'iframe[src*="hcaptcha" i]',
    "#cf-challenge-running",
    "#challenge-running",
)
_CHALLENGE_TEXT = (
    "verify you are human",
    "complete the security check",
    "unusual traffic",
    "verify it's you",
    "verify it\u2019s you",
    "2-step verification",
    "this browser or app may not be secure",
)
# Pages that need the person, not the script.
_GOOGLE_NEEDS_PERSON = ('input[type="password"]', "#identifierId", 'input[name="identifier"]')
_STOCKTWITS_SIGNIN_FIELDS = ("#user_session_login", 'input[name="user_session[login]"]', "#user_session_password")
_CONSENT = re.compile(r"^\s*(authorize(\s+app)?|allow(\s+access)?|approve|grant(\s+access)?|connect(\s+account)?)\s*$", re.I)
_GOOGLE_CONTINUE = re.compile(r"^\s*(continue(\s+as\b.*)?|allow|confirm)\s*$", re.I)
_GSI_FRAME = "accounts.google.com/gsi/button"
_GOOGLE_CLICK_COOLDOWN_S = 8.0


class BrowserLoginError(RuntimeError):
    """The saved-session sign-in couldn't finish. `needs_human` means Google/Stocktwits wants the person."""

    def __init__(self, message: str, *, needs_human: bool = False) -> None:
        super().__init__(message)
        self.needs_human = needs_human


def profile_dir() -> Path:
    return settings.resolve_path(settings.stocktwits()["browser_profile"])


def has_session() -> bool:
    """True once a browser profile with cookies exists (i.e. the one-time visible sign-in happened)."""
    base = profile_dir() / "Default"
    return (base / "Network" / "Cookies").exists() or (base / "Cookies").exists()


@contextmanager
def _profile_lock(timeout_s: float = 30.0):
    """Exclusive OS lock so two sign-ins never share the profile (Chrome would refuse the second)."""
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    handle = LOCK_PATH.open("a+b")
    locked = False
    deadline = time.monotonic() + timeout_s
    try:
        while True:
            try:
                if os.name == "nt":
                    import msvcrt

                    if handle.tell() == 0:
                        handle.write(b"0")
                        handle.flush()
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                locked = True
                break
            except OSError as exc:
                if time.monotonic() >= deadline:
                    raise BrowserLoginError("Another Stocktwits browser sign-in is still running; try again shortly.") from exc
                time.sleep(0.25)
        yield
    finally:
        if locked:
            try:
                if os.name == "nt":
                    import msvcrt

                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
        handle.close()


def _find_chrome() -> Path:
    import launch_app

    found = launch_app.find_app_browser()
    if found is None:
        raise BrowserLoginError("Chrome or Edge isn't installed, so the saved-browser sign-in can't run.")
    return found


@contextmanager
def _chrome(headless: bool, profile: Path | None = None, name: str = "Stocktwits"):
    """Start a normal (not Playwright-launched) Chrome on a dedicated profile with a debugging port.

    Google accepts a sign-in in it (it isn't flagged as automated). TradingView's sign-in uses it too, with its
    own `profile`."""
    executable = _find_chrome()
    profile = profile or profile_dir()
    profile.mkdir(parents=True, exist_ok=True)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    command = [
        str(executable), f"--user-data-dir={profile}", f"--remote-debugging-port={port}",
        "--no-first-run", "--no-default-browser-check",
    ]
    if headless:
        command.append("--headless=new")
    command.append("about:blank")
    process = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(60):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/json/version", timeout=0.5).close()
                break
            except OSError:
                if process.poll() is not None:
                    raise BrowserLoginError(f"Chrome closed immediately; is it already open on the {name} profile? "
                                            "Close that window and try again.")
                time.sleep(0.25)
        else:
            raise BrowserLoginError("Chrome didn't start in time.")
        yield port
    finally:
        try:
            process.wait(timeout=8)  # the caller asks Chrome to close itself so cookies are flushed
        except subprocess.TimeoutExpired:
            process.kill()


# ------------------------------------------------------------------ page helpers


def _first_visible(page: Any, selectors) -> Any | None:
    for selector in selectors:
        try:
            locator = page.locator(selector)
            for index in range(min(locator.count(), 4)):
                candidate = locator.nth(index)
                if candidate.is_visible():
                    return candidate
        except Exception:  # noqa: BLE001 - DOM changed mid-query
            continue
    return None


def _matching_button(page: Any, pattern: re.Pattern[str]) -> Any | None:
    locator = page.locator("button, input[type='submit'], [role='button']")
    try:
        count = min(locator.count(), 25)
    except Exception:  # noqa: BLE001
        return None
    for index in range(count):
        item = locator.nth(index)
        try:
            if not item.is_visible() or not item.is_enabled():
                continue
            label = (item.get_attribute("value") or "").strip() or (item.inner_text(timeout=300) or "").strip()
            if label and pattern.match(label):
                return item
        except Exception:  # noqa: BLE001
            continue
    return None


def _has_challenge(page: Any) -> bool:
    """Detect CAPTCHA / anti-bot / re-verification screens. They are never clicked or bypassed."""
    if _first_visible(page, _CHALLENGE_SELECTORS) is not None:
        return True
    try:
        text = (page.locator("body").inner_text(timeout=500) or "").lower()
    except Exception:  # noqa: BLE001
        return False
    return any(phrase in text for phrase in _CHALLENGE_TEXT)


def _google_step(page: Any, google_account: str) -> bool:
    if _first_visible(page, _GOOGLE_NEEDS_PERSON) is not None:
        raise BrowserLoginError(
            "Google is asking you to sign in again. Use \"Sign in with saved browser\" on the Connection page.",
            needs_human=True,
        )
    accounts = page.locator("[data-identifier]")
    try:
        count = accounts.count()
    except Exception:  # noqa: BLE001
        count = 0
    if count:
        wanted = google_account.strip().lower()
        chosen = None
        for index in range(count):
            item = accounts.nth(index)
            if wanted and (item.get_attribute("data-identifier") or "").lower() == wanted:
                chosen = item
                break
        if chosen is None and not wanted and count == 1:
            chosen = accounts.nth(0)
        if chosen is None:
            raise BrowserLoginError(
                "Several Google accounts are signed in. Set google_account = \"you@gmail.com\" under [stocktwits] in config.toml.",
                needs_human=True,
            )
        chosen.click(timeout=3000)
        return True
    button = _matching_button(page, _GOOGLE_CONTINUE)
    if button is not None:
        button.click(timeout=3000)
        return True
    return False


def _click_google_button(page: Any, state: dict[str, float]) -> bool:
    if time.monotonic() - state.get("google_click", 0.0) < _GOOGLE_CLICK_COOLDOWN_S:
        return False
    for frame in page.frames:
        if _GSI_FRAME in (frame.url or ""):
            button = frame.locator('[role="button"]').first
            if button.is_visible():
                button.click(timeout=3000)
                state["google_click"] = time.monotonic()
                return True
    return False


def step(page: Any, state: dict[str, float], google_account: str = "") -> bool:
    """Do the one click this page needs, if any. Returns True when it acted."""
    if _has_challenge(page):
        raise BrowserLoginError(
            "Stocktwits or Google is asking for a human verification step. "
            "Use \"Sign in with saved browser\" on the Connection page.",
            needs_human=True,
        )
    host = urlparse(page.url or "").hostname or ""
    if host == "accounts.google.com":
        return _google_step(page, google_account)
    if host.endswith("stocktwits.com"):
        button = _matching_button(page, _CONSENT)
        if button is not None:
            button.click(timeout=3000)
            return True
        if _first_visible(page, _STOCKTWITS_SIGNIN_FIELDS) is not None:
            return _click_google_button(page, state)
    return False


def _callback_params(url: str) -> dict[str, str]:
    return {key: values[0] for key, values in parse_qs(urlparse(url).query).items()}


def signon(
    auth_url: str,
    redirect_uri: str,
    *,
    headless: bool,
    timeout_s: float,
    wait_for_human: bool,
    google_account: str = "",
) -> dict[str, str]:
    """Drive the authorization page on the saved profile and return the callback's query parameters.

    With `wait_for_human`, screens that need you are left alone so you can finish them; otherwise they
    raise `BrowserLoginError(needs_human=True)` immediately.
    """
    from playwright.sync_api import Error as PlaywrightError
    from playwright.sync_api import sync_playwright

    captured: dict[str, str] = {}
    state: dict[str, float] = {}
    with _profile_lock(), _chrome(headless) as port, sync_playwright() as pw:
        browser = pw.chromium.connect_over_cdp(f"http://127.0.0.1:{port}")
        try:
            context = browser.contexts[0]

            def on_request(request: Any) -> None:
                if request.url.startswith(redirect_uri):
                    params = _callback_params(request.url)
                    if "code" in params or "error" in params:
                        captured.update(params)

            context.on("request", on_request)
            page = context.pages[0] if context.pages else context.new_page()
            try:
                page.goto(auth_url, wait_until="domcontentloaded", timeout=30_000)
            except PlaywrightError:
                if not captured:
                    raise BrowserLoginError("Couldn't open the Stocktwits sign-in page.")
            deadline = time.monotonic() + timeout_s
            while not captured and time.monotonic() < deadline:
                for current in list(context.pages):
                    if current.is_closed() or captured:
                        continue
                    try:
                        step(current, state, google_account)
                    except BrowserLoginError as error:
                        if error.needs_human and wait_for_human:
                            continue
                        raise
                    except PlaywrightError:
                        continue
                time.sleep(0.4)
        finally:
            try:
                browser.new_browser_cdp_session().send("Browser.close")
            except Exception:  # noqa: BLE001 - already closed
                pass
    if "error" in captured:
        raise BrowserLoginError(f"Stocktwits sign-in was denied: {captured.get('error_description') or captured['error']}")
    if "code" not in captured:
        raise BrowserLoginError("Timed out waiting for the Stocktwits sign-in to complete.")
    return captured
