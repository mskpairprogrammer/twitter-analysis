"""Fallback sync from the Stocktwits website when the MCP sign-in fails or times out.

The MCP following feed needs a working sign-in. When that sign-in can't be renewed (Google wants you
to sign in again, or the renewal times out), this reads the same posts the way the website shows them
to anyone, signed in or not: each followed author's public profile stream.

* **Who.** The authors in your stored feed who posted in the last `web_fallback_days`, most recently
  active first: the people you follow who actually post. Someone you followed since the last signed-in
  sync isn't known yet, so their posts wait until the sign-in works again.
* **How.** A hidden Chrome on the saved Stocktwits profile opens stocktwits.com, then fetches each
  author's stream (`api.stocktwits.com/api/2/streams/user/<name>.json`) through that browser, the same
  request the profile page makes. Nothing is typed, clicked or posted.
* **What.** Each website message is converted to the MCP message shape, so the store, classification
  and dashboards treat it exactly like a feed message. Newer posts are read page by page until the
  author's newest stored post, the lookback cutoff or `web_fallback_pages`. Price snapshots are skipped
  (only the MCP has quotes); the Edge pages use daily bars instead.
"""

from __future__ import annotations

import sqlite3
import time
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from typing import Any
from urllib.parse import quote

from trade_ideas.core import settings

STREAM_URL = "https://api.stocktwits.com/api/2/streams/user/{username}.json?limit=30"
HOME_URL = "https://stocktwits.com/"
REQUEST_PAUSE_S = 0.4  # between authors, so a sync looks like a person browsing a few profiles

Getter = Callable[[str], tuple[int, Any]]  # url -> (HTTP status, parsed JSON or None)


class WebSyncError(RuntimeError):
    """The website couldn't be read at all (Chrome didn't start, or Stocktwits refused every request)."""


def to_mcp_shape(message: dict[str, Any]) -> dict[str, Any] | None:
    """A website (API v2) message in the shape the MCP feed returns, or None without an id/author."""
    user = message.get("user") or {}
    if not message.get("id") or not user.get("username") or not message.get("created_at"):
        return None
    entities = message.get("entities") or {}
    sentiment = (entities.get("sentiment") or {}).get("basic")
    media = entities.get("chart") or next(iter(entities.get("media") or []), None) or {}
    links = message.get("links") or []
    likes = message.get("likes") or {}
    shaped: dict[str, Any] = {
        "id": message["id"],
        "body": message.get("body") or "",
        "created_at": message["created_at"],
        "user": {key: user.get(key) for key in ("id", "username", "name", "avatar_url")},
        "symbols": [s.get("symbol") for s in message.get("symbols") or [] if isinstance(s, dict) and s.get("symbol")],
        "sentiment": sentiment if sentiment in ("Bullish", "Bearish") else None,
        "likes": likes.get("total") if isinstance(likes, dict) else likes,
        "replies": (message.get("conversation") or {}).get("replies"),
        "reshares": (message.get("reshares") or {}).get("reshared_count"),
        "source": (message.get("source") or {}).get("title"),
        "via": "website",
    }
    if media.get("large") or media.get("url"):
        shaped["image_url"] = media.get("large") or media.get("url")
    if links and isinstance(links[0], dict) and links[0].get("url"):
        shaped["link"] = {"url": links[0]["url"]}
    return {key: value for key, value in shaped.items() if value is not None}


def authors(database: sqlite3.Connection, days: int, *, now: datetime | None = None) -> list[tuple[str, int]]:
    """(username, newest stored message id) for authors who posted in the last `days`, most recent first."""
    since = ((now or datetime.now(timezone.utc)) - timedelta(days=int(days))).isoformat(timespec="seconds")
    rows = database.execute(
        "SELECT username, MAX(message_id) FROM st_messages GROUP BY username "
        "HAVING MAX(created_at) >= ? ORDER BY MAX(created_at) DESC", (since[:19],)).fetchall()
    return [(str(name), int(newest)) for name, newest in rows]


def _older_than(stamp: str, cutoff: datetime) -> bool:
    try:
        moment = datetime.fromisoformat(str(stamp).replace("Z", "+00:00"))
    except ValueError:
        return False
    return (moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)) < cutoff


def fetch(
    get: Getter,
    who: list[tuple[str, int]],
    *,
    cutoff: datetime | None,
    max_pages: int,
    deadline: float,
    on_page: Callable[[list[dict[str, Any]]], None],
    pause: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Read each author's newer posts, handing each page (MCP-shaped) to `on_page`.

    Returns counts: authors read, missing (404), failed, and `stopped` with a reason when the time
    budget or Stocktwits' rate limit ended the run early."""
    report: dict[str, Any] = {"authors": 0, "missing": 0, "failed": 0, "stopped": None}
    for index, (username, newest) in enumerate(who):
        if time.monotonic() >= deadline:
            report["stopped"] = f"time budget reached after {index} of {len(who)} authors"
            break
        if index:
            pause(REQUEST_PAUSE_S)
        url = STREAM_URL.format(username=quote(username))
        read = False
        for _page in range(max_pages):
            status, body = get(url)
            if status == 429:
                report["stopped"] = f"Stocktwits rate limit after {index} of {len(who)} authors"
                return report
            if status == 404:
                report["missing"] += 1
                break
            if status != 200 or not isinstance(body, dict):
                report["failed"] += 1
                break
            read = True
            raw = [m for m in body.get("messages") or [] if isinstance(m, dict)]
            page = [shaped for m in raw if (shaped := to_mcp_shape(m)) is not None]
            fresh = [m for m in page if int(m["id"]) > newest]
            if fresh:
                on_page(fresh)
            cursor = body.get("cursor") or {}
            reached_stored = len(fresh) < len(page) or not page
            too_old = cutoff is not None and any(_older_than(m.get("created_at", ""), cutoff) for m in page)
            if reached_stored or too_old or not cursor.get("more") or not cursor.get("max"):
                break
            url = f"{STREAM_URL.format(username=quote(username))}&max={int(cursor['max'])}"
        report["authors"] += read
    if report["authors"] == 0 and who and report["failed"] + report["missing"] == len(who):
        raise WebSyncError("Stocktwits refused every profile request")
    return report


def run(work: Callable[[Getter], Any]) -> Any:
    """Open the saved Stocktwits profile in a hidden Chrome and give `work` a getter for website requests."""
    from playwright.sync_api import Error as PlaywrightError
    from playwright.sync_api import sync_playwright

    from trade_ideas.stocktwits import stocktwits_browser

    try:
        with stocktwits_browser._profile_lock(), stocktwits_browser._chrome(True) as port, sync_playwright() as pw:
            browser = pw.chromium.connect_over_cdp(f"http://127.0.0.1:{port}")
            try:
                context = browser.contexts[0]
                page = context.pages[0] if context.pages else context.new_page()
                page.goto(HOME_URL, wait_until="domcontentloaded", timeout=45_000)

                def get(url: str) -> tuple[int, Any]:
                    try:
                        response = context.request.get(url, headers={"Referer": HOME_URL}, timeout=20_000)
                    except PlaywrightError:
                        return 0, None
                    try:
                        return response.status, response.json()
                    except Exception:  # noqa: BLE001 - an HTML error page instead of JSON
                        return response.status, None

                return work(get)
            finally:
                try:
                    browser.new_browser_cdp_session().send("Browser.close")
                except Exception:  # noqa: BLE001 - already closed
                    pass
    except stocktwits_browser.BrowserLoginError as error:
        raise WebSyncError(str(error)) from error
    except PlaywrightError as error:
        raise WebSyncError(f"couldn't open stocktwits.com: {error}") from error


def enabled() -> bool:
    return bool(settings.stocktwits().get("web_fallback", True))
