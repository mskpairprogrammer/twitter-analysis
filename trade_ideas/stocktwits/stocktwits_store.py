"""Local storage and sync for Stocktwits messages (the MCP counterpart of medallion.py).

st_messages: your following feed, one row per message (raw JSON kept alongside parsed fields).
st_message_analysis: separate actionable-tip classification results, used to derive Stocktwits gold.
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

from trade_ideas.core import extractors
from trade_ideas.core import medallion
from trade_ideas.core import settings
from trade_ideas.stocktwits import stocktwits_client
from trade_ideas.stocktwits import stocktwits_web

ST_SCHEMA_VERSION = 9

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
CREATE INDEX IF NOT EXISTS idx_st_messages_date_id ON st_messages(market_date, message_id DESC);
CREATE INDEX IF NOT EXISTS idx_st_messages_user ON st_messages(username, created_at);

CREATE TABLE IF NOT EXISTS st_message_analysis (
    message_id     INTEGER PRIMARY KEY REFERENCES st_messages(message_id) ON DELETE CASCADE,
    status         TEXT NOT NULL CHECK (status IN ('classified', 'error')),
    is_trading_tip INTEGER CHECK (is_trading_tip IN (0, 1) OR is_trading_tip IS NULL),
    model          TEXT NOT NULL,
    error          TEXT,
    analyzed_at    TEXT,
    inferred_ticker TEXT,
    inferred_sentiment TEXT CHECK (inferred_sentiment IN ('Bullish', 'Bearish') OR inferred_sentiment IS NULL)
);
DROP INDEX IF EXISTS idx_st_message_analysis_tip;

CREATE TABLE IF NOT EXISTS st_analysis_jobs (
    job_id       TEXT PRIMARY KEY,
    status       TEXT NOT NULL CHECK (status IN ('running', 'completed', 'error')),
    started_at   REAL NOT NULL,
    heartbeat_at REAL NOT NULL,
    finished_at  REAL,
    error        TEXT
);
CREATE TABLE IF NOT EXISTS st_analysis_queue (
    job_id     TEXT NOT NULL REFERENCES st_analysis_jobs(job_id),
    message_id INTEGER NOT NULL REFERENCES st_messages(message_id),
    status     TEXT NOT NULL CHECK (status IN ('pending', 'classified', 'error')),
    actionable INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (job_id, message_id)
);

CREATE TABLE IF NOT EXISTS st_ranking_jobs (
    job_id       TEXT PRIMARY KEY,
    start_date   TEXT NOT NULL,
    end_date     TEXT NOT NULL,
    model        TEXT NOT NULL,
    review_version TEXT,
    status       TEXT NOT NULL CHECK (status IN ('running', 'completed', 'error')),
    started_at   REAL NOT NULL,
    heartbeat_at REAL NOT NULL,
    finished_at  REAL,
    error        TEXT
);
CREATE TABLE IF NOT EXISTS st_ranking_queue (
    job_id          TEXT NOT NULL REFERENCES st_ranking_jobs(job_id),
    message_id      INTEGER NOT NULL REFERENCES st_messages(message_id),
    status          TEXT NOT NULL CHECK (status IN ('pending', 'scored', 'error')),
    score           INTEGER,
    ticker_quote    TEXT,
    direction_quote TEXT,
    entry_quote     TEXT,
    target_quote    TEXT,
    stop_quote      TEXT,
    thesis_quote    TEXT,
    error           TEXT,
    reused          INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (job_id, message_id)
);
CREATE INDEX IF NOT EXISTS idx_st_ranking_queue_top ON st_ranking_queue(job_id, status, score DESC, message_id DESC);
CREATE TABLE IF NOT EXISTS st_ranking_cache (
    message_id      INTEGER NOT NULL,
    text_hash       TEXT NOT NULL,
    model           TEXT NOT NULL,
    review_version  TEXT NOT NULL,
    score           INTEGER NOT NULL,
    ticker_quote    TEXT,
    direction_quote TEXT,
    entry_quote     TEXT,
    target_quote    TEXT,
    stop_quote      TEXT,
    thesis_quote    TEXT,
    PRIMARY KEY (message_id, text_hash, model, review_version)
);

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
DROP VIEW IF EXISTS gold_st_author_daily;
DROP VIEW IF EXISTS silver_st_messages;
CREATE VIEW silver_st_messages AS
SELECT m.*, a.status AS analysis_status, a.is_trading_tip,
       a.model AS analysis_model, a.error AS analysis_error, a.analyzed_at,
       a.inferred_ticker, a.inferred_sentiment,
       CASE WHEN m.sentiment IN ('Bullish', 'Bearish') THEN m.sentiment
            WHEN m.sentiment IS NULL THEN a.inferred_sentiment END AS effective_sentiment,
       CASE WHEN m.sentiment IN ('Bullish', 'Bearish') THEN 'Stocktwits'
            WHEN m.sentiment IS NULL AND a.inferred_sentiment IS NOT NULL THEN 'Ollama' END AS sentiment_source
FROM st_messages m
LEFT JOIN st_message_analysis a ON a.message_id = m.message_id
WHERE a.status IS NULL OR a.status != 'classified' OR a.is_trading_tip = 1;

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
        market_date,
        ticker,
        COUNT(*) AS tips,
        COUNT(DISTINCT username) AS authors,
        COALESCE(SUM(CASE WHEN effective_sentiment = 'Bullish' THEN 1 ELSE 0 END), 0) AS bullish,
        COALESCE(SUM(CASE WHEN effective_sentiment = 'Bearish' THEN 1 ELSE 0 END), 0) AS bearish,
        COALESCE(SUM(CASE WHEN effective_sentiment IS NULL THEN 1 ELSE 0 END), 0) AS neutral
    FROM (
        SELECT s.market_date, s.username, UPPER(j.value) AS ticker,
               CASE WHEN s.sentiment IN ('Bullish', 'Bearish') THEN s.sentiment
                    WHEN s.sentiment IS NULL AND s.inferred_ticker = UPPER(j.value)
                    THEN s.inferred_sentiment END AS effective_sentiment
        FROM silver_st_messages s
        JOIN json_each(s.symbols) j
        WHERE s.analysis_status = 'classified' AND s.is_trading_tip = 1
    )
    GROUP BY market_date, ticker
);

CREATE VIEW gold_st_author_daily AS
SELECT
    market_date,
    username AS author,
    COUNT(*) AS posts_analyzed,
    COALESCE(SUM(CASE WHEN symbols <> '[]' THEN 1 ELSE 0 END), 0) AS tips,
    COALESCE(SUM(CASE WHEN symbols <> '[]' AND effective_sentiment = 'Bullish' THEN 1 ELSE 0 END), 0) AS bullish,
    COALESCE(SUM(CASE WHEN symbols <> '[]' AND effective_sentiment = 'Bearish' THEN 1 ELSE 0 END), 0) AS bearish
FROM silver_st_messages
WHERE analysis_status = 'classified' AND is_trading_tip = 1
GROUP BY market_date, username;
"""
_SCHEMA_MARKERS = (
    "st_meta",
    "st_messages",
    "st_message_analysis",
    "st_analysis_jobs",
    "st_analysis_queue",
    "st_ranking_jobs",
    "st_ranking_queue",
    "st_ranking_cache",
    "st_prices",
    "st_syncs",
    "silver_st_messages",
    "gold_st_symbol_daily",
    "gold_st_author_daily",
)
PAGE_SIZE = 50
_SYNC_LOCK = threading.Lock()


def ensure_schema(database: sqlite3.Connection) -> None:
    """Create or upgrade the Stocktwits tables/views once; later calls are a cheap read."""
    _ensure_tables(database)
    medallion.sync_market_dates(database)


def _ensure_tables(database: sqlite3.Connection) -> None:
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
    if "st_message_analysis" in found:
        columns = {row[1] for row in database.execute("PRAGMA table_info(st_message_analysis)")}
        if "analyzed_at" not in columns:
            database.execute("ALTER TABLE st_message_analysis ADD COLUMN analyzed_at TEXT")
        if "inferred_ticker" not in columns:
            database.execute("ALTER TABLE st_message_analysis ADD COLUMN inferred_ticker TEXT")
        if "inferred_sentiment" not in columns:
            database.execute(
                "ALTER TABLE st_message_analysis ADD COLUMN inferred_sentiment TEXT "
                "CHECK (inferred_sentiment IN ('Bullish', 'Bearish') OR inferred_sentiment IS NULL)"
            )
    for table, column, definition in (
        ("st_ranking_jobs", "review_version", "TEXT"),
        ("st_ranking_queue", "reused", "INTEGER NOT NULL DEFAULT 0"),
    ):
        if table in found:
            columns = {row[1] for row in database.execute(f"PRAGMA table_info({table})")}
            if column not in columns:
                database.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")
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


@dataclass(frozen=True)
class StocktwitsPost:
    id: str
    text: str


@dataclass
class AnalysisResult:
    analyzed: int = 0
    actionable: int = 0
    failed: int = 0


def inferred_direction(
    tip: extractors.TradeTip, source_sentiment: str | None, raw_symbols: str
) -> tuple[str | None, str | None]:
    """Keep only directional estimates tied to a symbol actually tagged on the post."""
    ticker = medallion.clean_ticker(tip.ticker)
    if not tip.is_trading_tip or source_sentiment is not None or tip.sentiment not in ("bullish", "bearish"):
        return None, None
    if ticker is None or ticker not in json.loads(raw_symbols):
        return None, None
    return ticker, tip.sentiment.title()


def pending_analysis_count(database: sqlite3.Connection) -> int:
    """Number of messages that have not been classified or need a retry."""
    return database.execute(
        "SELECT COUNT(*) FROM st_messages m LEFT JOIN st_message_analysis a "
        "ON a.message_id = m.message_id WHERE a.message_id IS NULL OR a.status = 'error'"
    ).fetchone()[0]


def analyze_pending_messages(
    database: sqlite3.Connection,
    *,
    limit: int | None = 10,
    extractor: extractors.TipExtractor | None = None,
    on_progress: Callable[[int, int], None] | None = None,
) -> AnalysisResult:
    """Classify pending messages using Ollama by default; `limit=None` processes the full queue."""
    if limit is not None and limit < 1:
        raise ValueError("limit must be at least 1 or None")
    ensure_schema(database)
    if extractor is None:
        extractor = extractors.build_extractor("ollama", extractors.classify_model("ollama"))
    query = (
        "SELECT m.message_id, m.body, m.sentiment, m.symbols FROM st_messages m LEFT JOIN st_message_analysis a "
        "ON a.message_id = m.message_id WHERE a.message_id IS NULL OR a.status = 'error' "
        "ORDER BY m.message_id DESC"
    )
    params: tuple[int, ...] = ()
    if limit is not None:
        query += " LIMIT ?"
        params = (limit,)
    pending = database.execute(query, params).fetchall()
    result = AnalysisResult()
    total = len(pending)
    for completed, (message_id, body, source_sentiment, symbols) in enumerate(pending, start=1):
        try:
            tip = extractor.extract(StocktwitsPost(str(message_id), body))
        except extractors.ExtractionError as error:
            if not error.per_post:
                raise
            database.execute(
                "INSERT OR REPLACE INTO st_message_analysis "
                "(message_id, status, is_trading_tip, model, error, analyzed_at) "
                "VALUES (?, 'error', NULL, ?, ?, CURRENT_TIMESTAMP)",
                (message_id, extractor.label, str(error)),
            )
            database.commit()
            result.failed += 1
        else:
            inferred_ticker, inferred_sentiment = inferred_direction(tip, source_sentiment, symbols)
            database.execute(
                "INSERT OR REPLACE INTO st_message_analysis "
                "(message_id, status, is_trading_tip, model, error, analyzed_at, inferred_ticker, inferred_sentiment) "
                "VALUES (?, 'classified', ?, ?, NULL, CURRENT_TIMESTAMP, ?, ?)",
                (message_id, int(tip.is_trading_tip), extractor.label, inferred_ticker, inferred_sentiment),
            )
            database.commit()
            result.analyzed += 1
            result.actionable += int(tip.is_trading_tip)
        if on_progress is not None:
            on_progress(completed, total)
    return result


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


def _sync_from_web(
    database: sqlite3.Connection, result: SyncResult, failed: str, cutoff: datetime | None,
    persist: Callable[[list[dict[str, Any]]], None],
) -> None:
    """The signed-in sync failed: read followed authors' public streams on stocktwits.com instead."""
    cfg = settings.stocktwits()
    who = stocktwits_web.authors(database, int(cfg.get("web_fallback_days", 30)))
    if not who:
        raise stocktwits_client.StocktwitsError(f"{failed} (no stored authors to read from the website yet)")
    deadline = time.monotonic() + float(cfg["time_budget_s"])
    try:
        report = stocktwits_web.run(lambda get: stocktwits_web.fetch(
            get, who, cutoff=cutoff, max_pages=int(cfg.get("web_fallback_pages", 3)),
            deadline=deadline, on_page=persist))
    except stocktwits_web.WebSyncError as error:
        raise stocktwits_client.StocktwitsError(f"{failed}; reading stocktwits.com instead also failed: {error}") from error
    result.warning = (
        f"Signed-in sync failed ({failed.rstrip('.')}), so posts were read from the public profiles of "
        f"{report['authors']} of {len(who)} authors you follow on stocktwits.com"
        + (f"; {report['stopped']}" if report["stopped"] else "")
        + ". No price snapshots this time; fix the sign-in on the Connection page."
    )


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

            def persist_page(page: list[dict[str, Any]], *, newer_than: int | None = stop_at) -> None:
                fetched = medallion.utc_now()
                rows = [row for raw in page if (row := parse_message(raw, fetched)) is not None]
                if newer_than is not None:
                    rows = [row for row in rows if row["message_id"] > newer_than]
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

            failed: str | None = None
            try:
                quotes = stocktwits_client.run(work)
            except stocktwits_client.StocktwitsError as error:
                if result.pages or direction != "new" or not stocktwits_web.enabled():
                    raise
                failed, quotes = str(error), {}
            if failed is None and direction == "new" and not result.pages and result.warning \
                    and stocktwits_web.enabled():
                failed = result.warning  # the feed call itself failed or timed out before the first page
            if failed is not None:
                _sync_from_web(database, result, failed, cutoff, lambda page: persist_page(page, newer_than=None))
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
