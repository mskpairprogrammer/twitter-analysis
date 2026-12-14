"""Local medallion (bronze / silver / gold) storage for scraped X posts.

bronze: raw scraped posts, exactly as captured.
silver: LLM-parsed, cleaned and typed trade tips (one row per analyzed post).
gold:   daily business-level aggregates (SQL views) consumed by the dashboard.

Every post is bucketed into a US/Eastern "market date" derived from the post's
own timestamp (falling back to the time we captured it).
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from trade_ideas.core import settings

MARKET_TZ = ZoneInfo(settings.market_timezone())
SCHEMA_VERSION = 5
DEFAULT_DB_TIMEOUT = 30.0
_EMPTY = {"", "null", "none", "n/a", "na", "not specified", "unknown"}


# US exchange hours (9:30-16:00) are defined in New York time, whatever timezone days are bucketed in.
EXCHANGE_TZ = ZoneInfo("America/New_York")


def market_open(now: datetime | None = None) -> bool:
    """True Mon-Fri 9:30-16:00 New York time (holidays aren't known; they just run more often)."""
    local = (now or datetime.now(timezone.utc)).astimezone(EXCHANGE_TZ)
    minutes = local.hour * 60 + local.minute
    return local.weekday() < 5 and 9 * 60 + 30 <= minutes < 16 * 60


def market_tz() -> ZoneInfo:
    """Active market timezone from config.toml (tracks config reloads)."""
    return ZoneInfo(settings.market_timezone())


def connect(path: str | Path, timeout: float = DEFAULT_DB_TIMEOUT) -> sqlite3.Connection:
    """Open a SQLite connection with a busy timeout so concurrent readers/writers wait cleanly."""
    database = sqlite3.connect(path, timeout=timeout)
    database.execute(f"PRAGMA busy_timeout = {int(timeout * 1000)}")
    return database

_TABLES = """
CREATE TABLE IF NOT EXISTS seen_tweets (id TEXT PRIMARY KEY);

CREATE TABLE IF NOT EXISTS bronze_tweets (
    tweet_id    TEXT PRIMARY KEY,
    author      TEXT NOT NULL,
    url         TEXT NOT NULL,
    text        TEXT NOT NULL,
    feed_url    TEXT NOT NULL,
    scraped_at  TEXT NOT NULL,
    posted_at   TEXT,
    market_date TEXT
);

CREATE TABLE IF NOT EXISTS silver_tips (
    tweet_id        TEXT PRIMARY KEY,
    author          TEXT NOT NULL,
    url             TEXT NOT NULL,
    text            TEXT NOT NULL,
    is_trading_tip  INTEGER NOT NULL,
    ticker          TEXT,
    sentiment       TEXT,
    entry_or_level  TEXT,
    thesis          TEXT,
    model           TEXT NOT NULL,
    processed_at    TEXT NOT NULL,
    posted_at       TEXT,
    market_date     TEXT
);

CREATE TABLE IF NOT EXISTS runs (
    run_id         INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at     TEXT NOT NULL,
    finished_at    TEXT,
    feed_url       TEXT,
    model          TEXT,
    posts_captured INTEGER,
    tips_found     INTEGER,
    status         TEXT NOT NULL,
    error          TEXT
);

CREATE TABLE IF NOT EXISTS x_ranking_jobs (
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
CREATE TABLE IF NOT EXISTS x_ranking_queue (
    job_id          TEXT NOT NULL REFERENCES x_ranking_jobs(job_id),
    message_id      TEXT NOT NULL REFERENCES silver_tips(tweet_id),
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
CREATE TABLE IF NOT EXISTS x_ranking_cache (
    message_id      TEXT NOT NULL,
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
"""

_INDEXES = """
CREATE INDEX IF NOT EXISTS idx_bronze_market_date ON bronze_tweets(market_date);
CREATE INDEX IF NOT EXISTS idx_bronze_scraped_at ON bronze_tweets(scraped_at);
CREATE INDEX IF NOT EXISTS idx_silver_market_date ON silver_tips(market_date);
CREATE INDEX IF NOT EXISTS idx_silver_processed_at ON silver_tips(processed_at);
CREATE INDEX IF NOT EXISTS idx_silver_tip_date ON silver_tips(is_trading_tip, market_date);
CREATE INDEX IF NOT EXISTS idx_runs_status_started ON runs(status, started_at);
"""

_VIEWS = """
DROP VIEW IF EXISTS gold_overview;
DROP VIEW IF EXISTS gold_ticker_sentiment;
DROP VIEW IF EXISTS gold_author_activity;

DROP VIEW IF EXISTS gold_ticker_daily;
CREATE VIEW gold_ticker_daily AS
SELECT
    market_date,
    ticker,
    COUNT(*) AS tips,
    COALESCE(SUM(CASE WHEN sentiment = 'bullish' THEN 1 ELSE 0 END), 0) AS bullish,
    COALESCE(SUM(CASE WHEN sentiment = 'bearish' THEN 1 ELSE 0 END), 0) AS bearish,
    COALESCE(SUM(CASE WHEN sentiment = 'neutral' THEN 1 ELSE 0 END), 0) AS neutral,
    ROUND(
        1.0 * (
            COALESCE(SUM(CASE WHEN sentiment = 'bullish' THEN 1 ELSE 0 END), 0)
            - COALESCE(SUM(CASE WHEN sentiment = 'bearish' THEN 1 ELSE 0 END), 0)
        ) / COUNT(*),
        2
    ) AS net_sentiment
FROM silver_tips
WHERE is_trading_tip = 1 AND ticker IS NOT NULL
GROUP BY market_date, ticker;

DROP VIEW IF EXISTS gold_author_daily;
CREATE VIEW gold_author_daily AS
SELECT
    market_date,
    author,
    COUNT(*) AS posts_analyzed,
    COALESCE(SUM(is_trading_tip), 0) AS tips,
    COALESCE(SUM(CASE WHEN is_trading_tip = 1 AND sentiment = 'bullish' THEN 1 ELSE 0 END), 0) AS bullish,
    COALESCE(SUM(CASE WHEN is_trading_tip = 1 AND sentiment = 'bearish' THEN 1 ELSE 0 END), 0) AS bearish
FROM silver_tips
GROUP BY market_date, author;

DROP VIEW IF EXISTS gold_daily_overview;
CREATE VIEW gold_daily_overview AS
SELECT
    b.market_date,
    COUNT(*) AS posts,
    SUM(s.tweet_id IS NOT NULL) AS analyzed,
    COALESCE(SUM(s.is_trading_tip), 0) AS tips,
    COALESCE(SUM(CASE WHEN s.is_trading_tip = 1 AND s.sentiment = 'bullish' THEN 1 ELSE 0 END), 0) AS bullish,
    COALESCE(SUM(CASE WHEN s.is_trading_tip = 1 AND s.sentiment = 'bearish' THEN 1 ELSE 0 END), 0) AS bearish,
    COALESCE(SUM(CASE WHEN s.is_trading_tip = 1 AND s.sentiment = 'neutral' THEN 1 ELSE 0 END), 0) AS neutral
FROM bronze_tweets b
LEFT JOIN silver_tips s ON s.tweet_id = b.tweet_id
GROUP BY b.market_date;
"""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def market_date(posted_at: str | None, fallback: str) -> str:
    """Market-timezone calendar date of a post; falls back to a capture timestamp."""
    tz = market_tz()
    for stamp in (posted_at, fallback):
        if not stamp:
            continue
        try:
            moment = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
        except ValueError:
            continue
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=timezone.utc)
        return moment.astimezone(tz).date().isoformat()
    raise ValueError("no valid timestamp to derive a market date from")


def clean_text(value: str | None) -> str | None:
    if value is None:
        return None
    text = " ".join(value.split())
    return None if text.lower() in _EMPTY else text


def clean_ticker(value: str | None) -> str | None:
    text = clean_text(value)
    if text is None:
        return None
    return text.lstrip("$").strip().upper() or None


def _migrate(database: sqlite3.Connection) -> None:
    """Add post-time columns to databases created before they existed."""
    for table, fallback in (("bronze_tweets", "scraped_at"), ("silver_tips", "processed_at")):
        existing = {row[1] for row in database.execute(f"PRAGMA table_info({table})")}
        for column in ("posted_at", "market_date"):
            if column not in existing:
                database.execute(f"ALTER TABLE {table} ADD COLUMN {column} TEXT")
        if table == "silver_tips":
            database.execute(
                "UPDATE silver_tips SET market_date = ("
                "SELECT b.market_date FROM bronze_tweets b WHERE b.tweet_id = silver_tips.tweet_id) "
                "WHERE market_date IS NULL"
            )
        rows = database.execute(
            f"SELECT tweet_id, posted_at, {fallback} FROM {table} WHERE market_date IS NULL"
        ).fetchall()
        database.executemany(
            f"UPDATE {table} SET market_date = ? WHERE tweet_id = ?",
            [(market_date(posted, scraped), tweet_id) for tweet_id, posted, scraped in rows],
        )
    for table, column, definition in (
        ("x_ranking_jobs", "review_version", "TEXT"),
        ("x_ranking_queue", "reused", "INTEGER NOT NULL DEFAULT 0"),
    ):
        existing = {row[1] for row in database.execute(f"PRAGMA table_info({table})")}
        if column not in existing:
            database.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")


_TZ_SETTING = "market_timezone"
# (table, id column, post-time column, capture-time fallback) for every table holding a market_date.
_DATED_TABLES = (
    ("bronze_tweets", "tweet_id", "posted_at", "scraped_at"),
    ("silver_tips", "tweet_id", "posted_at", "processed_at"),
    ("st_messages", "message_id", "created_at", "fetched_at"),
)


def sync_market_dates(database: sqlite3.Connection) -> int:
    """Re-bucket stored posts into days when `[market] timezone` changed; returns rows moved.

    Each post's market_date is computed once, when it is saved, so switching the timezone
    (e.g. New York -> Chicago) would otherwise leave old posts on their old days while
    "Today" follows the new zone. The zone last applied is kept in `app_settings`; the
    normal call is one cheap SELECT.
    """
    zone = settings.market_timezone()
    tables = {
        row[0]
        for row in database.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name IN "
            "('app_settings','bronze_tweets','silver_tips','st_messages')"
        )
    }
    if "app_settings" in tables:
        row = database.execute("SELECT value FROM app_settings WHERE key=?", (_TZ_SETTING,)).fetchone()
        if row and row[0] == zone:
            return 0
    moved = 0
    for table, key, posted, fallback in _DATED_TABLES:
        if table not in tables:
            continue
        if table == "silver_tips" and "bronze_tweets" in tables:
            # Silver follows its bronze row's day, as write_silver does.
            moved += database.execute(
                "UPDATE silver_tips SET market_date = (SELECT b.market_date FROM bronze_tweets b "
                "WHERE b.tweet_id = silver_tips.tweet_id) WHERE EXISTS (SELECT 1 FROM bronze_tweets b "
                "WHERE b.tweet_id = silver_tips.tweet_id AND b.market_date IS NOT silver_tips.market_date)"
            ).rowcount
            where = " WHERE NOT EXISTS (SELECT 1 FROM bronze_tweets b WHERE b.tweet_id = silver_tips.tweet_id)"
        else:
            where = ""
        changes = []
        for ident, stamp, captured, current in database.execute(
            f"SELECT {key}, {posted}, {fallback}, market_date FROM {table}{where}"
        ).fetchall():
            try:
                day = market_date(stamp, captured)
            except ValueError:
                continue
            if day != current:
                changes.append((day, ident))
        database.executemany(f"UPDATE {table} SET market_date = ? WHERE {key} = ?", changes)
        moved += len(changes)
    database.execute("CREATE TABLE IF NOT EXISTS app_settings (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    database.execute(
        "INSERT INTO app_settings (key, value) VALUES (?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (_TZ_SETTING, zone),
    )
    database.commit()
    return moved


def init_schema(database: sqlite3.Connection) -> None:
    """Create/upgrade the schema once; later calls are read-only and cheap.

    Bump SCHEMA_VERSION whenever _TABLES, _migrate or _VIEWS change. Callers such as
    the auto-refreshing dashboard call this often, and DDL on every call could
    collide with a scraper that is writing.
    """
    if database.execute("PRAGMA user_version").fetchone()[0] < SCHEMA_VERSION:
        database.execute("PRAGMA journal_mode = WAL")  # readers never block the scraper's writes
        database.executescript(_TABLES)
        _migrate(database)
        database.executescript(_INDEXES)
        database.executescript(_VIEWS)
        database.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        database.commit()
    sync_market_dates(database)


def write_bronze(
    database: sqlite3.Connection,
    *,
    tweet_id: str,
    author: str,
    url: str,
    text: str,
    feed_url: str,
    posted_at: str | None = None,
    scraped_at: str | None = None,
) -> None:
    scraped_at = scraped_at or utc_now()
    # Keep the first capture of a post; bronze is an immutable raw log.
    database.execute(
        "INSERT OR IGNORE INTO bronze_tweets "
        "(tweet_id, author, url, text, feed_url, scraped_at, posted_at, market_date) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (
            tweet_id,
            author,
            url,
            text,
            feed_url,
            scraped_at,
            posted_at,
            market_date(posted_at, scraped_at),
        ),
    )
    database.commit()


def write_silver(
    database: sqlite3.Connection,
    *,
    tweet_id: str,
    author: str,
    url: str,
    text: str,
    is_trading_tip: bool,
    ticker: str | None,
    sentiment: str | None,
    entry_or_level: str | None,
    thesis: str | None,
    model: str,
    posted_at: str | None = None,
    processed_at: str | None = None,
    commit: bool = True,
) -> None:
    processed_at = processed_at or utc_now()
    bronze = database.execute(
        "SELECT market_date FROM bronze_tweets WHERE tweet_id = ?", (tweet_id,)
    ).fetchone()
    day = bronze[0] if bronze and bronze[0] else market_date(posted_at, processed_at)
    database.execute(
        "INSERT OR REPLACE INTO silver_tips "
        "(tweet_id, author, url, text, is_trading_tip, ticker, sentiment, entry_or_level, "
        "thesis, model, processed_at, posted_at, market_date) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            tweet_id,
            author,
            url,
            " ".join(text.split()),
            int(is_trading_tip),
            clean_ticker(ticker),
            sentiment,
            clean_text(entry_or_level),
            clean_text(thesis),
            model,
            processed_at,
            posted_at,
            day,
        ),
    )
    if commit:
        database.commit()


def start_run(database: sqlite3.Connection, feed_url: str, model: str) -> int:
    cursor = database.execute(
        "INSERT INTO runs (started_at, feed_url, model, status) VALUES (?, ?, ?, 'running')",
        (utc_now(), feed_url, model),
    )
    database.commit()
    return int(cursor.lastrowid)


def finish_run(
    database: sqlite3.Connection,
    run_id: int,
    *,
    posts_captured: int,
    tips_found: int,
    status: str,
    error: str | None = None,
) -> None:
    database.execute(
        "UPDATE runs SET finished_at = ?, posts_captured = ?, tips_found = ?, status = ?, error = ? "
        "WHERE run_id = ?",
        (utc_now(), posts_captured, tips_found, status, error, run_id),
    )
    database.commit()
