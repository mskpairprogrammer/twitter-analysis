"""Local storage and sync for Stocktwits messages (the MCP counterpart of medallion.py).

st_messages: your following feed, one row per message (raw JSON kept alongside parsed fields).
st_prices:   price snapshots taken at sync time. The MCP only exposes current prices, so
             snapshotting is how past calls can be scored later.
st_syncs:    run log, like `runs` for the X scraper.
gold_st_symbol_daily / gold_st_author_daily: per-day aggregates, shaped like the X scraper's
gold_ticker_daily / gold_author_daily so the dashboard's helpers and charts work on both.
"""

from __future__ import annotations

import html
import json
import math
import sqlite3
import threading
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

import medallion
import settings
import stocktwits_client

ST_SCHEMA_VERSION = 2

_SCHEMA = """
CREATE TABLE IF NOT EXISTS st_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS st_messages (
    message_id   INTEGER PRIMARY KEY,
    username     TEXT NOT NULL,
    user_id      INTEGER,
    display_name TEXT,
    body         TEXT NOT NULL,
    sentiment    TEXT,
    symbols      TEXT NOT NULL DEFAULT '[]',
    likes        INTEGER,
    replies      INTEGER,
    reshares     INTEGER,
    url          TEXT NOT NULL,
    link_url     TEXT,
    image_url    TEXT,
    created_at   TEXT NOT NULL,
    market_date  TEXT NOT NULL,
    fetched_at   TEXT NOT NULL,
    raw          TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_st_messages_date ON st_messages(market_date);
CREATE INDEX IF NOT EXISTS idx_st_messages_user ON st_messages(username, created_at);

CREATE TABLE IF NOT EXISTS st_prices (
    symbol      TEXT NOT NULL,
    captured_at TEXT NOT NULL,
    quoted_at   TEXT,
    price       REAL,
    change_pct  REAL,
    PRIMARY KEY (symbol, captured_at)
);

CREATE TABLE IF NOT EXISTS st_syncs (
    sync_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at     TEXT NOT NULL,
    finished_at    TEXT,
    direction      TEXT NOT NULL,
    pages          INTEGER,
    messages_added INTEGER,
    prices_saved   INTEGER,
    status         TEXT NOT NULL,
    error          TEXT
);

DROP VIEW IF EXISTS gold_st_symbol_daily;
CREATE VIEW gold_st_symbol_daily AS
SELECT
    market_date,
    ticker,
    tips,
    bullish,
    bearish,
    neutral,
    authors,
    ROUND(1.0 * (bullish - bearish) / tips, 2) AS net_sentiment
FROM (
    SELECT
        m.market_date AS market_date,
        UPPER(j.value) AS ticker,
        COUNT(*) AS tips,
        COUNT(DISTINCT m.username) AS authors,
        COALESCE(SUM(CASE WHEN m.sentiment = 'Bullish' THEN 1 ELSE 0 END), 0) AS bullish,
        COALESCE(SUM(CASE WHEN m.sentiment = 'Bearish' THEN 1 ELSE 0 END), 0) AS bearish,
        COALESCE(SUM(CASE WHEN m.sentiment IS NULL OR m.sentiment NOT IN ('Bullish', 'Bearish') THEN 1 ELSE 0 END), 0) AS neutral
    FROM st_messages m, json_each(m.symbols) j
    GROUP BY m.market_date, UPPER(j.value)
);

DROP VIEW IF EXISTS gold_st_author_daily;
CREATE VIEW gold_st_author_daily AS
SELECT
    market_date,
    username AS author,
    COUNT(*) AS posts_analyzed,
    COALESCE(SUM(CASE WHEN symbols <> '[]' THEN 1 ELSE 0 END), 0) AS tips,
    COALESCE(SUM(CASE WHEN symbols <> '[]' AND sentiment = 'Bullish' THEN 1 ELSE 0 END), 0) AS bullish,
    COALESCE(SUM(CASE WHEN symbols <> '[]' AND sentiment = 'Bearish' THEN 1 ELSE 0 END), 0) AS bearish
FROM st_messages
GROUP BY market_date, username;
"""
_SCHEMA_MARKERS = (
    "st_meta",
    "st_messages",
    "st_prices",
    "st_syncs",
    "gold_st_symbol_daily",
    "gold_st_author_daily",
)
PAGE_SIZE = 50
_SYNC_LOCK = threading.Lock()


def ensure_schema(database: sqlite3.Connection) -> None:
    """Create or upgrade the Stocktwits tables/views once; later calls are a cheap read."""
    found = {
        row[0]
        for row in database.execute(
            "SELECT name FROM sqlite_master WHERE name IN (%s)" % ",".join("?" * len(_SCHEMA_MARKERS)),
            _SCHEMA_MARKERS,
        )
    }
    if found.issuperset(_SCHEMA_MARKERS):
        row = database.execute("SELECT value FROM st_meta WHERE key = 'schema_version'").fetchone()
        if row is not None:
            try:
                if int(row[0]) >= ST_SCHEMA_VERSION:
                    return
            except ValueError:
                pass
    database.execute("PRAGMA journal_mode = WAL")
    database.executescript(_SCHEMA)
    database.execute(
        "INSERT OR REPLACE INTO st_meta (key, value) VALUES ('schema_version', ?)",
        (str(ST_SCHEMA_VERSION),),
    )
    database.commit()


def parse_message(raw: dict[str, Any], fetched_at: str) -> dict[str, Any] | None:
    """Flatten one MCP message into an st_messages row (None when it lacks an id/author)."""
    user = raw.get("user") or {}
    message_id, username = raw.get("id"), user.get("username")
    created_at = raw.get("created_at")
    if not message_id or not username or not created_at:
        return None
    try:
        parsed_id = int(message_id)
    except (TypeError, ValueError):
        return None
    link = raw.get("link") or {}
    symbols = list(
        dict.fromkeys(
            cleaned
            for item in (raw.get("symbols") or [])
            if (cleaned := str(item).strip().upper())
        )
    )
    return {
        "message_id": parsed_id,
        "username": username,
        "user_id": user.get("id"),
        "display_name": user.get("name"),
        "body": html.unescape(raw.get("body") or ""),
        "sentiment": raw.get("sentiment"),
        "symbols": json.dumps(symbols),
        "likes": raw.get("likes"),
        "replies": raw.get("replies"),
        "reshares": raw.get("reshares"),
        "url": f"https://stocktwits.com/{username}/message/{parsed_id}",
        "link_url": link.get("url"),
        "image_url": raw.get("image_url"),
        "created_at": created_at,
        "market_date": medallion.market_date(created_at, fetched_at),
        "fetched_at": fetched_at,
        "raw": json.dumps(raw, separators=(",", ":")),
    }


_INSERT_MESSAGE = """
INSERT OR IGNORE INTO st_messages (
    message_id, username, user_id, display_name, body, sentiment, symbols, likes, replies,
    reshares, url, link_url, image_url, created_at, market_date, fetched_at, raw
) VALUES (
    :message_id, :username, :user_id, :display_name, :body, :sentiment, :symbols, :likes, :replies,
    :reshares, :url, :link_url, :image_url, :created_at, :market_date, :fetched_at, :raw
)
"""


def save_messages(database: sqlite3.Connection, rows: list[dict[str, Any]]) -> int:
    """Insert new messages (existing ids are left untouched); returns how many were new."""
    before = database.total_changes
    database.executemany(_INSERT_MESSAGE, rows)
    database.commit()
    return database.total_changes - before


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def save_price(
    database: sqlite3.Connection,
    symbol: str,
    quote: dict[str, Any],
    captured_at: str,
    *,
    commit: bool = True,
) -> bool:
    price = _finite_number(quote.get("price"))
    if price is None:
        return False
    change_pct = _finite_number(quote.get("change"))
    database.execute(
        "INSERT OR REPLACE INTO st_prices (symbol, captured_at, quoted_at, price, change_pct) VALUES (?, ?, ?, ?, ?)",
        (symbol, captured_at, quote.get("price_time"), price, change_pct),
    )
    if commit:
        database.commit()
    return True


def latest_message_id(database: sqlite3.Connection, *, oldest: bool = False) -> int | None:
    function = "MIN" if oldest else "MAX"
    return database.execute(f"SELECT {function}(message_id) FROM st_messages").fetchone()[0]


@dataclass
class SyncResult:
    pages: int = 0
    messages_added: int = 0
    prices_saved: int = 0
    warning: str | None = None


def _parse_iso_utc(stamp: str) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
    except (ValueError, AttributeError):
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def _is_older_than(stamp: str, cutoff: datetime) -> bool:
    parsed = _parse_iso_utc(stamp)
    return parsed is not None and parsed < cutoff


def reap_stale_syncs(database: sqlite3.Connection, *, older_than_seconds: float | None = None) -> int:
    """Mark abandoned `running` st_syncs rows as errors so they do not stay stuck forever."""
    ensure_schema(database)
    if older_than_seconds is None:
        budget = float(settings.stocktwits().get("time_budget_s", 55))
        older_than_seconds = max(900.0, budget * 3.0)
    cutoff = datetime.now(timezone.utc) - timedelta(seconds=older_than_seconds)
    stale_ids: list[int] = []
    for sync_id, started_at in database.execute("SELECT sync_id, started_at FROM st_syncs WHERE status = 'running'"):
        parsed = _parse_iso_utc(started_at)
        if parsed is None or parsed < cutoff:
            stale_ids.append(sync_id)
    if not stale_ids:
        return 0
    now = medallion.utc_now()
    database.executemany(
        "UPDATE st_syncs SET finished_at = ?, status = 'error', "
        "error = COALESCE(error, 'Sync exited without finishing (marked stale).') WHERE sync_id = ?",
        [(now, sync_id) for sync_id in stale_ids],
    )
    database.commit()
    return len(stale_ids)


async def _fetch_pages(
    session: stocktwits_client.Session,
    pages: list[list[dict[str, Any]]],
    *,
    start_after: int | None,
    stop_at: int | None,
    cutoff: datetime | None,
    max_pages: int,
    deadline: float,
    on_page: Callable[[list[dict[str, Any]]], None] | None = None,
) -> bool:
    """Walk the following feed from newest to oldest below `start_after`, appending to `pages`.

    Returns True when it reached what it was after (stored data, the lookback cutoff, or the end
    of the feed) and False when the page cap or time budget stopped it first. `pages` is filled as
    it goes, and `on_page` is invoked per page so callers can persist progress incrementally.
    """
    max_id = start_after
    for _ in range(max_pages):
        if time.monotonic() >= deadline:
            return False
        try:
            page = await session.call("get_following_feed", limit=PAGE_SIZE, max=max_id)
        except stocktwits_client.BudgetExceededError:
            return False
        messages = page.get("messages") or []
        if not messages:
            return True
        pages.append(messages)
        if on_page is not None:
            on_page(messages)
        ids: list[int] = []
        for message in messages:
            try:
                ids.append(int(message["id"]))
            except (KeyError, TypeError, ValueError):
                continue
        if not ids:
            return True
        oldest_id = min(ids)
        if max_id is not None and oldest_id >= max_id:
            return True
        if stop_at is not None and oldest_id <= stop_at:
            return True
        if cutoff is not None and any(_is_older_than(m.get("created_at", ""), cutoff) for m in messages):
            return True
        if not page.get("more"):
            return True
        max_id = oldest_id
    return False


async def _snapshot_prices(
    session: stocktwits_client.Session,
    mentioned: list[str],
    extra_limit: int,
    *,
    deadline: float | None = None,
) -> dict[str, dict[str, Any]]:
    """Quotes for many symbols in one `get_trending_symbols` call, plus a few single lookups.

    `mentioned` is ordered by how often the symbol appeared; the most-mentioned ones that are
    not already trending get their own `get_symbol` call, up to `extra_limit`, stopping early if
    `deadline` is reached.
    """
    quotes: dict[str, dict[str, Any]] = {}
    if deadline is not None and time.monotonic() >= deadline:
        return quotes
    try:
        trending = await session.call("get_trending_symbols")
    except stocktwits_client.BudgetExceededError:
        return quotes
    except stocktwits_client.StocktwitsError:
        trending = {}
    for item in (trending.get("symbols") or []) if isinstance(trending, dict) else []:
        symbol = str(item.get("symbol") or "").upper()
        if symbol:
            quotes[symbol] = item
    for symbol in [s for s in mentioned if s not in quotes][:extra_limit]:
        if deadline is not None and time.monotonic() >= deadline:
            break
        try:
            quote = await session.call("get_symbol", symbol=symbol)
        except stocktwits_client.BudgetExceededError:
            break
        except stocktwits_client.StocktwitsError:
            continue
        if isinstance(quote, dict):
            quotes[symbol] = quote
    return quotes


def sync_following(database: sqlite3.Connection, *, direction: str = "new") -> SyncResult:
    """Pull your following feed into st_messages and snapshot prices for the symbols seen.

    direction="new" fetches everything newer than what is stored (or the last
    `lookback_days` on the first run); "older" continues backwards from the oldest
    stored message (without the `lookback_days` cutoff) for filling a longer history.

    Stocktwits rate-limits MCP calls (a burst of ~25, then about one every 5 seconds), so a sync
    stops after `time_budget_s` across both paging and price snapshots and reports a warning. Each
    page is saved as it arrives so partial progress survives failures or interruptions. When a "new"
    sync stops early, posts between what was fetched and what was stored before are skipped, so
    sync often enough that the gap stays within one budget (roughly a day of your feed).
    """
    if direction not in {"new", "older"}:
        raise ValueError("direction must be 'new' or 'older'")
    if not _SYNC_LOCK.acquire(blocking=False):
        raise stocktwits_client.StocktwitsError("A Stocktwits sync is already in progress.")
    try:
        cfg = settings.stocktwits()
        ensure_schema(database)
        reap_stale_syncs(database)
        active = database.execute("SELECT sync_id FROM st_syncs WHERE status = 'running' LIMIT 1").fetchone()
        if active is not None:
            raise stocktwits_client.StocktwitsError(
                f"A Stocktwits sync (#{active[0]}) is already running."
            )
        sync_id = database.execute(
            "INSERT INTO st_syncs (started_at, direction, status) VALUES (?, ?, 'running')",
            (medallion.utc_now(), direction),
        ).lastrowid
        database.commit()
        result = SyncResult()
        counts: Counter[str] = Counter()
        try:
            deadline = time.monotonic() + float(cfg["time_budget_s"])
            if direction == "new":
                cutoff: datetime | None = datetime.now(timezone.utc) - timedelta(days=int(cfg["lookback_days"]))
                start_after, stop_at = None, latest_message_id(database)
            else:
                cutoff = None
                start_after, stop_at = latest_message_id(database, oldest=True), None

            def persist_page(page: list[dict[str, Any]]) -> None:
                fetched = medallion.utc_now()
                rows = [row for raw in page if (row := parse_message(raw, fetched)) is not None]
                if stop_at is not None:
                    rows = [row for row in rows if row["message_id"] > stop_at]
                result.pages += 1
                if rows:
                    result.messages_added += save_messages(database, rows)
                    for row in rows:
                        counts.update(json.loads(row["symbols"]))

            async def work(session: stocktwits_client.Session) -> dict[str, dict[str, Any]]:
                if isinstance(session, stocktwits_client.Session):
                    session.deadline = deadline
                pages: list[list[dict[str, Any]]] = []
                failure: stocktwits_client.StocktwitsError | None = None
                finished = False
                try:
                    finished = await _fetch_pages(
                        session,
                        pages,
                        start_after=start_after,
                        stop_at=stop_at,
                        cutoff=cutoff,
                        max_pages=int(cfg["max_pages"]),
                        deadline=deadline,
                        on_page=persist_page,
                    )
                except stocktwits_client.StocktwitsError as error:
                    failure = error
                if failure is not None:
                    result.warning = f"Stopped after {result.pages} pages: {failure}"
                    return {}
                if not finished:
                    result.warning = (
                        f"Stopped after {result.pages} pages (time budget or page cap). "
                        + ("Older posts were skipped; sync more often. " if stop_at is not None else "")
                        + ("Use Load older to continue." if stop_at is None else "")
                    ).strip()
                mentioned = [symbol for symbol, _ in counts.most_common()]
                return await _snapshot_prices(
                    session, mentioned, int(cfg["max_price_symbols"]), deadline=deadline
                )

            quotes = stocktwits_client.run(work)
            if quotes:
                captured = medallion.utc_now()
                result.prices_saved = sum(
                    save_price(database, symbol, quote, captured, commit=False)
                    for symbol, quote in quotes.items()
                )
                database.commit()
        except BaseException as exc:
            database.execute(
                "UPDATE st_syncs SET finished_at = ?, pages = ?, messages_added = ?, status = 'error', error = ? "
                "WHERE sync_id = ?",
                (medallion.utc_now(), result.pages, result.messages_added, str(exc), sync_id),
            )
            database.commit()
            raise
        database.execute(
            "UPDATE st_syncs SET finished_at = ?, pages = ?, messages_added = ?, prices_saved = ?, status = ?, error = ? "
            "WHERE sync_id = ?",
            (
                medallion.utc_now(),
                result.pages,
                result.messages_added,
                result.prices_saved,
                "partial" if result.warning else "ok",
                result.warning,
                sync_id,
            ),
        )
        database.commit()
        return result
    finally:
        _SYNC_LOCK.release()
