"""Sign in, check, read and sign out of TradingView from the app (Settings > TradingView connection).

Each action runs `tv_scraper` as its own process, as the pipeline does, so a Chrome window never runs inside
the Streamlit server and the profile lock keeps two of them from sharing the browser profile.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from typing import Callable

from trade_ideas.core import settings
from trade_ideas.tradingview import tv_scraper

LOGIN_TIMEOUT_S = 15 * 60
CHECK_TIMEOUT_S = 90
READ_TIMEOUT_S = 10 * 60
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


@dataclass
class Result:
    ok: bool
    message: str


def _run(args: list[str], timeout_s: int, runner: Callable[..., subprocess.CompletedProcess],
         stdin_text: str | None = None) -> tuple[int, str]:
    feed: dict = {"input": stdin_text} if stdin_text is not None else {"stdin": subprocess.DEVNULL}
    try:
        done = runner(
            [sys.executable, "-u", "-m", "trade_ideas.tradingview.tv_scraper", *args],
            cwd=str(settings.ROOT), **feed, capture_output=True, text=True, encoding="utf-8",
            errors="replace", creationflags=_NO_WINDOW, timeout=timeout_s,
            env={**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"},
        )
    except subprocess.TimeoutExpired:
        return -1, f"no answer after {timeout_s // 60 or 1} min"
    output = "\n".join(x for x in (done.stdout or "", done.stderr or "") if x).strip()
    return done.returncode, output


def _last_line(output: str) -> str:
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    return lines[-1].removeprefix("Error: ") if lines else ""


def sign_in_in_browser(runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
                       receive: Callable[[], list] | None = None) -> Result:
    """Like Stocktwits' Connect: a TradingView tab opens in the browser you already use; once you're signed in
    there, the helper extension hands the cookies to the app, which copies them into the reader's profile."""
    from trade_ideas.tradingview import tv_browser_link

    try:
        cookies = (receive or (lambda: tv_browser_link.receive_cookies(timeout_s=LOGIN_TIMEOUT_S)))()
    except (tv_browser_link.NoExtension, RuntimeError) as error:
        return Result(False, str(error))
    code, output = _run(["--import-cookies"], CHECK_TIMEOUT_S, runner, stdin_text=json.dumps(cookies))
    if code == 0:
        return Result(True, "Signed in to TradingView from your browser; the reader has the session now.")
    if code == tv_scraper.LOGIN_REQUIRED_EXIT:
        return Result(False, "TradingView didn't accept the copied sign-in. Try again, or use the separate window.")
    return Result(False, _last_line(output) or f"Couldn't save the sign-in (exit {code}).")


def sign_in(runner: Callable[..., subprocess.CompletedProcess] = subprocess.run) -> Result:
    """Open the reader's own Chrome window on TradingView's sign-in page and wait (up to 15 min)."""
    code, output = _run(["--login"], LOGIN_TIMEOUT_S, runner)
    if code == 0:
        return Result(True, "Signed in to TradingView; the session is saved.")
    return Result(False, _last_line(output) or "Sign-in wasn't finished.")


def check(runner: Callable[..., subprocess.CompletedProcess] = subprocess.run) -> Result:
    """Open the followed-authors feed hidden and see whether TradingView still knows you."""
    code, output = _run(["--check"], CHECK_TIMEOUT_S, runner)
    if code == 0:
        return Result(True, "Signed in: the saved session still works.")
    if code == tv_scraper.LOGIN_REQUIRED_EXIT:
        return Result(False, "The saved session has expired: sign in again.")
    return Result(False, _last_line(output) or f"The check failed (exit {code}).")


def read_now(runner: Callable[..., subprocess.CompletedProcess] = subprocess.run) -> Result:
    code, output = _run(["--log-file", str(tv_scraper.LOG_PATH)], READ_TIMEOUT_S, runner)
    last = tv_scraper.last_run(settings.database_path()) or {}
    if code == 0:
        return Result(True, f"{last.get('ideas_new') or 0} new ideas over {last.get('pages') or 0} pages.")
    if code == tv_scraper.LOGIN_REQUIRED_EXIT:
        return Result(False, "TradingView asked to sign in: the session has expired.")
    reason = last.get("error") if last.get("status") == "error" else None
    return Result(False, reason or _last_line(output) or f"The read failed (exit {code}); see logs/tradingview.log.")


def sign_out() -> Result:
    """Delete the saved browser profile (the session cookie lives there). Refused while a read is running."""
    from trade_ideas.x import x_trade_scraper as xs

    profile = settings.resolve_path(settings.tradingview()["browser_profile"])
    try:
        with xs.profile_lock(tv_scraper.LOCK_PATH):
            if profile.is_dir():
                shutil.rmtree(profile)
    except RuntimeError:
        return Result(False, "A TradingView read is running; try again when it's finished.")
    except OSError as error:
        return Result(False, f"Couldn't delete the profile folder: {error}")
    tv_scraper.set_session(settings.database_path(), login_at=None, check_ok=None, checked_at=None)
    return Result(True, "Signed out: the saved TradingView session was deleted from this computer.")
