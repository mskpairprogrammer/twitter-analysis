"""Renew an expired X login from the Google session saved in the scraper's Chrome profile.

The one-time `python -m trade_ideas.x.x_trade_scraper --login` (with "Sign in with Google") leaves you signed in to
Google inside `x_browser_profile/`. When X later drops its own session, this clicks X's "Sign in with
Google" button and picks your already-signed-in Google account, the same way stocktwits_browser.py
renews Stocktwits. It never types a password and never touches CAPTCHAs or verification prompts:
those raise `BrowserLoginError(needs_human=True)` so the caller can ask you to run `--login` again.
"""

from __future__ import annotations

import time
from typing import Any
from urllib.parse import urlparse

from trade_ideas.core import settings
from trade_ideas.stocktwits.stocktwits_browser import BrowserLoginError, _click_google_button, _google_step, _has_challenge

LOGIN_URL = "https://x.com/i/flow/login"
_X_HOSTS = ("x.com", "www.x.com", "twitter.com", "mobile.x.com")
_RELOGIN_HINT = "Run `python -m trade_ideas.x.x_trade_scraper --login` once and sign in with Google."
# Give the X login page this long to show its Google button before deciding it needs a person.
_GOOGLE_BUTTON_GRACE_S = 20.0


def google_account() -> str:
    """Account to pick on Google's chooser: [scraper] google_account, else the Stocktwits one."""
    for key in ("scraper.google_account", "stocktwits.google_account"):
        try:
            value = str(settings.get(key) or "").strip()
        except KeyError:
            continue
        if value:
            return value
    return ""


def enabled() -> bool:
    try:
        return bool(settings.get("scraper.auto_relogin"))
    except KeyError:
        return True


def logged_in(context: Any) -> bool:
    return any(cookie["name"] == "auth_token" for cookie in context.cookies("https://x.com"))


def renew(context: Any, page: Any, *, account: str | None = None, timeout_s: float = 90.0) -> None:
    """Log back in to X through "Sign in with Google". Raises BrowserLoginError when it can't."""
    account = google_account() if account is None else account
    state: dict[str, float] = {}
    page.goto(LOGIN_URL, wait_until="domcontentloaded", timeout=30_000)
    started = time.monotonic()
    deadline = started + timeout_s
    clicked_google = False
    while time.monotonic() < deadline:
        if logged_in(context):
            time.sleep(3)  # let X finish writing its session before the feed loads
            return
        for current in list(context.pages):
            if current.is_closed():
                continue
            try:
                if _has_challenge(current):
                    raise BrowserLoginError(
                        f"X or Google is asking for a human verification step. {_RELOGIN_HINT}", needs_human=True
                    )
                host = (urlparse(current.url or "").hostname or "").lower()
                if host == "accounts.google.com":
                    _google_step(current, account)
                elif host in _X_HOSTS and _click_google_button(current, state):
                    clicked_google = True
            except BrowserLoginError as error:
                if error.needs_human:
                    raise BrowserLoginError(f"{error} {_RELOGIN_HINT}", needs_human=True) from error
                raise
            except Exception:  # noqa: BLE001 - pages navigate and close underneath us
                continue
        if not clicked_google and time.monotonic() - started > _GOOGLE_BUTTON_GRACE_S:
            raise BrowserLoginError(
                f"X's login page has no \"Sign in with Google\" button to click. {_RELOGIN_HINT}", needs_human=True
            )
        time.sleep(0.5)
    raise BrowserLoginError(f"Timed out renewing the X login. {_RELOGIN_HINT}")
