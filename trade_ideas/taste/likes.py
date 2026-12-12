"""Collect the posts you liked on X and Stocktwits, so taste.py can learn what you like.

    python -m trade_ideas.taste.likes                       # both sources, newest likes until already-known ones
    python -m trade_ideas.taste.likes --source stocktwits   # just Stocktwits (no browser: public JSON stream)
    python -m trade_ideas.taste.likes --source x --full     # X only, keep scrolling past known likes (backfill)

Stocktwits likes come from the public ``api.stocktwits.com/api/2/streams/user/liked/<you>.json``
stream (your username from the Stocktwits sign-in, or ``[taste] stocktwits_username``).
X likes are read from ``x.com/<you>/likes`` with the saved X browser profile (only you can see
your X likes, so it needs that signed-in session); your handle is found from the profile link or
``[taste] x_handle``. Nothing is ever liked for you: this only reads.
"""

from __future__ import annotations

import argparse
import html
import json
import random
import sys
import time
import urllib.request
from contextlib import closing
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

from trade_ideas.core import medallion
from trade_ideas.core import settings
from trade_ideas.taste import images

SOURCES = ("x", "stocktwits")
ST_LIKED_URL = "https://api.stocktwits.com/api/2/streams/user/liked/{user}.json"
_SCHEMA = """
CREATE TABLE IF NOT EXISTS liked_posts (
    source       TEXT NOT NULL,
    post_id      TEXT NOT NULL,
    author       TEXT NOT NULL,
    text         TEXT NOT NULL,
    url          TEXT NOT NULL,
    posted_at    TEXT,
    symbols      TEXT NOT NULL DEFAULT '[]',
    sentiment    TEXT,
    origin       TEXT NOT NULL DEFAULT 'collected',
    collected_at TEXT NOT NULL,
    PRIMARY KEY (source, post_id)
);
CREATE TABLE IF NOT EXISTS taste_feedback (
    source  TEXT NOT NULL,
    post_id TEXT NOT NULL,
    verdict TEXT NOT NULL,
    at      TEXT NOT NULL,
    PRIMARY KEY (source, post_id)
);
CREATE TABLE IF NOT EXISTS likes_collections (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    source    TEXT NOT NULL,
    at        TEXT NOT NULL,
    new_posts INTEGER NOT NULL,
    seen      INTEGER NOT NULL,
    status    TEXT NOT NULL,
    detail    TEXT
);
"""


@dataclass(frozen=True)
class LikedPost:
    source: str
    post_id: str
    author: str
    text: str
    url: str
    posted_at: str | None = None
    symbols: tuple[str, ...] = field(default_factory=tuple)
    sentiment: str | None = None


def ensure_schema(db) -> None:
    db.executescript(_SCHEMA)
    db.execute("CREATE TABLE IF NOT EXISTS app_settings (key TEXT PRIMARY KEY, value TEXT NOT NULL)")


def iso_utc(stamp: str | None) -> str | None:
    """Any ISO timestamp (``...Z`` included) as UTC ``YYYY-MM-DDTHH:MM:SS+00:00``; None if unreadable."""
    if not stamp:
        return None
    try:
        moment = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
    except ValueError:
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc).isoformat(timespec="seconds")


def get_setting(db, key: str) -> str | None:
    row = db.execute("SELECT value FROM app_settings WHERE key = ?", (key,)).fetchone()
    return row[0] if row else None


def set_setting(db, key: str, value: str) -> None:
    db.execute("INSERT INTO app_settings(key, value) VALUES (?, ?) "
               "ON CONFLICT(key) DO UPDATE SET value = excluded.value", (key, value))
    db.commit()


def known_ids(db, source: str) -> set[str]:
    return {row[0] for row in db.execute("SELECT post_id FROM liked_posts WHERE source = ?", (source,))}


def save(db, posts: Iterable[LikedPost], *, origin: str = "collected", now: str | None = None) -> int:
    """Store liked posts; returns how many were new. A collected copy replaces a hand-marked one."""
    stamp = now or medallion.utc_now()
    new = 0
    for post in posts:
        exists = db.execute("SELECT origin FROM liked_posts WHERE source = ? AND post_id = ?",
                            (post.source, post.post_id)).fetchone()
        if exists and not (exists[0] == "marked" and origin == "collected"):
            continue
        new += exists is None
        db.execute(
            "INSERT OR REPLACE INTO liked_posts(source, post_id, author, text, url, posted_at, symbols, sentiment, "
            "origin, collected_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (post.source, post.post_id, post.author, post.text, post.url, iso_utc(post.posted_at),
             json.dumps(list(post.symbols)), post.sentiment, origin, stamp),
        )
        # A post you liked is no longer "not for me".
        db.execute("DELETE FROM taste_feedback WHERE source = ? AND post_id = ?", (post.source, post.post_id))
    db.commit()
    return new


def record_collection(db, source: str, *, new_posts: int, seen: int, status: str, detail: str = "") -> None:
    db.execute("INSERT INTO likes_collections(source, at, new_posts, seen, status, detail) VALUES (?, ?, ?, ?, ?, ?)",
               (source, medallion.utc_now(), new_posts, seen, status, detail))
    db.commit()


def last_collection(db, source: str) -> dict[str, Any] | None:
    row = db.execute("SELECT at, new_posts, seen, status, detail FROM likes_collections WHERE source = ? "
                     "ORDER BY id DESC LIMIT 1", (source,)).fetchone()
    return dict(zip(("at", "new_posts", "seen", "status", "detail"), row)) if row else None


def counts(db) -> dict[str, int]:
    found = dict(db.execute("SELECT source, COUNT(*) FROM liked_posts GROUP BY source").fetchall())
    return {source: int(found.get(source, 0)) for source in SOURCES}


# ------------------------------------------------------------------ Stocktwits


def parse_stocktwits(payload: dict[str, Any]) -> list[LikedPost]:
    posts = []
    for message in payload.get("messages") or []:
        if not message.get("id") or not message.get("body"):
            continue
        user = (message.get("user") or {}).get("username") or ""
        sentiment = ((message.get("entities") or {}).get("sentiment") or {}).get("basic")
        posts.append(LikedPost(
            source="stocktwits",
            post_id=str(message["id"]),
            author=user,
            text=html.unescape(str(message["body"])).strip(),  # the liked stream is HTML-escaped
            url=f"https://stocktwits.com/{user}/message/{message['id']}",
            posted_at=message.get("created_at"),
            symbols=tuple(s["symbol"] for s in message.get("symbols") or [] if s.get("symbol")),
            sentiment=sentiment,
        ))
    return posts


def stocktwits_image(message: dict[str, Any]) -> str | None:
    """The chart or picture attached to a Stocktwits message, if any."""
    chart = (message.get("entities") or {}).get("chart") or {}
    return message.get("image_url") or chart.get("large") or chart.get("original") or chart.get("url") or None


def _http_json(url: str) -> dict[str, Any]:
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def stocktwits_username(db) -> str:
    configured = str(settings.taste().get("stocktwits_username") or "").strip().lstrip("@")
    if configured:
        return configured
    if cached := get_setting(db, "stocktwits_username"):
        return cached
    from trade_ideas.stocktwits import stocktwits_client

    me = stocktwits_client.whoami()
    name = me.get("username") or (me.get("user") or {}).get("username")
    if not name:
        raise RuntimeError("Couldn't read your Stocktwits username; set [taste] stocktwits_username in config.toml.")
    set_setting(db, "stocktwits_username", name)
    return name


def collect_stocktwits(
    db, *, full: bool = False, max_pages: int | None = None,
    fetch: Callable[[str], dict[str, Any]] = _http_json, pause: Callable[[float], None] = time.sleep,
) -> tuple[int, int]:
    """Page through your Stocktwits likes, newest first; returns (new, seen).

    Stops at the first page with nothing new unless `full` (a backfill)."""
    user = stocktwits_username(db)
    limit = int(max_pages or settings.taste()["stocktwits_max_pages"])
    known = known_ids(db, "stocktwits")
    base = ST_LIKED_URL.format(user=user)
    url, new, seen = base, 0, 0
    for page in range(limit):
        payload = fetch(url)
        posts = parse_stocktwits(payload)
        seen += len(posts)
        for message in payload.get("messages") or []:
            if message.get("id") and (link := stocktwits_image(message)):
                images.save(db, "stocktwits", str(message["id"]), [(link, None)], origin="likes")
        fresh = [post for post in posts if post.post_id not in known]
        new += save(db, fresh)
        known.update(post.post_id for post in fresh)
        cursor = payload.get("cursor") or {}
        if not posts or not cursor.get("more") or not cursor.get("max") or (not fresh and not full):
            break
        url = f"{base}?max={cursor['max']}"
        if page + 1 < limit:
            pause(1.0)
    return new, seen


# ------------------------------------------------------------------ X


def x_handle_from_page(page) -> str | None:
    link = page.locator('a[data-testid="AppTabBar_Profile_Link"]').first
    try:
        href = link.get_attribute("href", timeout=15000)
    except Exception:  # noqa: BLE001 - missing nav (logged out, layout change)
        return None
    handle = (href or "").strip("/").split("/")[0]
    return handle or None


def collect_x(db, *, full: bool = False, max_scrolls: int | None = None, headless: bool | None = None) -> tuple[int, int]:
    """Scroll your X likes with the saved profile; returns (new, seen)."""
    from playwright.sync_api import sync_playwright

    from trade_ideas.x import x_trade_scraper as xs

    cfg = settings.taste()
    scrolls = int(max_scrolls or cfg["x_max_scrolls"])
    hidden = bool(settings.get("scraper.headless")) if headless is None else headless
    known = known_ids(db, "x")
    new = 0
    seen_ids: set[str] = set()
    with xs.profile_lock(), sync_playwright() as playwright:
        context = playwright.chromium.launch_persistent_context(
            str(settings.profile_dir()),
            channel=settings.get("scraper.channel") or None,
            headless=hidden,
            no_viewport=not hidden,
            ignore_default_args=["--enable-automation"],
            args=["--disable-blink-features=AutomationControlled", "--start-maximized"],
        )
        try:
            page = context.pages[0] if context.pages else context.new_page()
            cdp = context.new_cdp_session(page)
            xs.deny_media_permissions(context, page, session=cdp)
            if hidden:
                xs.mask_headless_user_agent(context, page, session=cdp)
            handle = str(cfg.get("x_handle") or "").strip().lstrip("@") or get_setting(db, "x_handle")
            if not handle:
                xs.open_feed(context, page, "https://x.com/home", auto_relogin=bool(settings.get("scraper.auto_relogin")))
                handle = x_handle_from_page(page)
                if not handle:
                    raise RuntimeError("Couldn't find your X handle; set [taste] x_handle in config.toml.")
                set_setting(db, "x_handle", handle)
            xs.open_feed(context, page, f"https://x.com/{handle}/likes",
                         auto_relogin=bool(settings.get("scraper.auto_relogin")))
            try:
                page.locator(xs.TWEET_SELECTOR).first.wait_for(state="attached", timeout=30000)
            except Exception as error:  # noqa: BLE001
                raise RuntimeError(f"No liked posts loaded at {page.url} (empty likes, or not signed in).") from error
            page.wait_for_timeout(2500)
            stale = 0  # scrolls in a row that showed nothing new to store
            stagnant = 0  # scrolls in a row that showed nothing at all we hadn't seen this run
            for _ in range(scrolls + 1):
                batch = xs.read_tweets(page, skip_reposts=False, skip_reply_parents=False)
                fresh_on_page = [t for t in batch if t.id not in seen_ids]
                for tweet in fresh_on_page:  # also for likes stored before images were kept
                    if tweet.images:
                        images.save(db, "x", tweet.id, tweet.images, origin="likes")
                    images.save_context(db, "x", tweet.id, [("quote", tweet.quoted), ("card", tweet.card)],
                                        origin="likes")
                seen_ids.update(t.id for t in batch)
                fresh = [t for t in fresh_on_page if t.id not in known]
                if fresh:
                    new += save(db, [LikedPost("x", t.id, t.author.lstrip("@"), t.text, t.url, t.posted_at)
                                     for t in fresh])
                    known.update(t.id for t in fresh)
                stale = 0 if fresh else stale + 1
                stagnant = 0 if fresh_on_page else stagnant + 1
                if stagnant >= 5 or (not full and stale >= 4 and seen_ids):
                    break
                try:  # bring the last loaded post into view so X fetches the next batch
                    page.locator(xs.TWEET_SELECTOR).last.scroll_into_view_if_needed(timeout=5000)
                except Exception:  # noqa: BLE001 - virtualized away mid-scroll; the wheel still moves on
                    pass
                page.mouse.wheel(0, random.randint(700, 1200))
                time.sleep(random.uniform(2.5, 4.5))
        finally:
            context.close()
    return new, len(seen_ids)


# ------------------------------------------------------------------ both


def collect(path: Path, sources: Iterable[str] = SOURCES, *, full: bool = False,
            headless: bool | None = None, log: Callable[[str], None] = print) -> dict[str, dict[str, Any]]:
    """Collect each source, recording success or the error; one failing source doesn't stop the other."""
    results: dict[str, dict[str, Any]] = {}
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        for source in sources:
            try:
                if source == "stocktwits":
                    new, seen = collect_stocktwits(db, full=full)
                else:
                    new, seen = collect_x(db, full=full, headless=headless)
                record_collection(db, source, new_posts=new, seen=seen, status="ok")
                results[source] = {"status": "ok", "new": new, "seen": seen}
                log(f"{source}: {new} new liked posts ({seen} looked at)")
            except Exception as error:  # noqa: BLE001
                detail = f"{type(error).__name__}: {error}"
                record_collection(db, source, new_posts=0, seen=0, status="error", detail=detail)
                results[source] = {"status": "error", "detail": detail}
                log(f"{source}: failed - {detail}")
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", choices=SOURCES, action="append", help="collect only this source (repeatable)")
    parser.add_argument("--full", action="store_true", help="keep going past likes already stored (backfill)")
    parser.add_argument("--headless", action=argparse.BooleanOptionalAction, default=None,
                        help="hide the X browser (default: [scraper] headless)")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    results = collect(settings.database_path(), args.source or SOURCES, full=args.full, headless=args.headless)
    return 0 if all(r["status"] == "ok" for r in results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
