import asyncio
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from mcp import MCPError
from streamlit.testing.v1 import AppTest

from trade_ideas.ui import ticker_links
from trade_ideas.core import chat_store
from trade_ideas.combined import combined_rankings
from trade_ideas.pages.x import dashboard
from trade_ideas.core import medallion
from trade_ideas.stocktwits import stocktwits_analysis
from trade_ideas.stocktwits import stocktwits_client
from trade_ideas.stocktwits import stocktwits_rankings
from trade_ideas.stocktwits import stocktwits_store
from trade_ideas.ui import stocktwits_ui
from trade_ideas.core.extractors import ExtractionError, TradeTip

ROOT = Path(__file__).resolve().parent.parent


def raw_message(message_id, username="alice", body="$SPY up", created_at="2026-12-01T15:00:00Z", **extra):
    return {
        "id": message_id,
        "body": body,
        "created_at": created_at,
        "user": {"id": 1, "name": username.title(), "username": username},
        "symbols": ["spy"],
        **extra,
    }



FEED_VIEWS = {"trade_ideas/pages/x/dashboard.py": "X", "trade_ideas/pages/stocktwits/feed.py": "Stocktwits"}


def open_page(at, page: str):
    """Switch an app.py AppTest to `page`; the X and Stocktwits feeds are views of the one Feed page."""
    if page in FEED_VIEWS:
        at.switch_page("trade_ideas/pages/x/dashboard.py")
        at.query_params["feed_view"] = FEED_VIEWS[page]
        return at
    at.query_params.pop("feed_view", None)
    return at.switch_page(page)

class FakeSession:
    """Serves following-feed pages by `max` cursor and records every call."""

    def __init__(self, messages, page_size=2, trending=None, fail_after=None):
        self.messages = sorted(messages, key=lambda m: m["id"], reverse=True)
        self.page_size = page_size
        self.trending = trending or []
        self.fail_after = fail_after
        self.calls = []

    async def call(self, tool, **arguments):
        self.calls.append((tool, arguments))
        if tool == "get_following_feed":
            if self.fail_after is not None and sum(c[0] == tool for c in self.calls) > self.fail_after:
                raise stocktwits_client.StocktwitsError("boom")
            ceiling = arguments.get("max")
            pool = [m for m in self.messages if ceiling is None or m["id"] < ceiling]
            return {"messages": pool[: self.page_size], "more": len(pool) > self.page_size}
        if tool == "get_trending_symbols":
            return {"symbols": self.trending}
        if tool == "get_symbol":
            return {"price": 10.0, "change": 1.5, "price_time": "2026-12-01T20:00:00Z"}
        raise AssertionError(tool)


def patched_run(session):
    return patch.object(stocktwits_client, "run", lambda work, **kw: asyncio.run(work(session)))


def threaded_worker_process(path, job_id):
    worker = threading.Thread(target=stocktwits_analysis._run, args=(path, job_id), daemon=True)
    worker.start()
    return worker


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        stocktwits_store.ensure_schema(self.db)

    def tearDown(self):
        self.db.close()

    def test_parse_message_cleans_and_derives_fields(self):
        row = stocktwits_store.parse_message(
            raw_message(7, body="It&#39;s $SPY", created_at="2026-12-02T03:30:00Z"), "2026-12-02T04:00:00+00:00"
        )
        self.assertEqual(row["body"], "It's $SPY")
        self.assertEqual(row["url"], "https://stocktwits.com/alice/message/7")
        self.assertEqual(json.loads(row["symbols"]), ["SPY"])
        self.assertEqual(row["market_date"], "2026-12-01")  # 22:30 US/Eastern the day before
        self.assertIsNone(stocktwits_store.parse_message({"id": 1, "body": "x"}, "2026-12-02T04:00:00+00:00"))

    def test_save_messages_ignores_known_ids(self):
        rows = [stocktwits_store.parse_message(raw_message(1), "2026-12-01T16:00:00+00:00")]
        self.assertEqual(stocktwits_store.save_messages(self.db, rows), 1)
        self.assertEqual(stocktwits_store.save_messages(self.db, rows), 0)

    def test_analyze_pending_messages_persists_results_and_retries_per_post_errors(self):
        fetched = "2026-12-01T16:00:00+00:00"
        stocktwits_store.save_messages(
            self.db,
            [
                stocktwits_store.parse_message(raw_message(1, body="Bullish setup"), fetched),
                stocktwits_store.parse_message(raw_message(2, body="Bad model output"), fetched),
            ],
        )

        class FakeExtractor:
            label = "ollama:test"

            def extract(self, post):
                if post.id == "2":
                    raise ExtractionError("invalid output", per_post=True)
                return TradeTip(
                    is_trading_tip=True,
                    ticker="$spy",
                    sentiment="bullish",
                    entry_or_level="above 600",
                    thesis="breakout setup",
                )

        result = stocktwits_store.analyze_pending_messages(self.db, extractor=FakeExtractor())
        self.assertEqual((result.analyzed, result.actionable, result.failed), (1, 1, 1))
        saved = self.db.execute(
            "SELECT is_trading_tip, model FROM st_message_analysis WHERE message_id = 1"
        ).fetchone()
        self.assertEqual(saved, (1, "ollama:test"))
        self.assertEqual(stocktwits_store.pending_analysis_count(self.db), 1)

        class OfflineExtractor:
            label = "ollama:test"

            def extract(self, _):
                raise ExtractionError("Ollama is unavailable", retryable=True)

        with self.assertRaisesRegex(ExtractionError, "unavailable"):
            stocktwits_store.analyze_pending_messages(self.db, extractor=OfflineExtractor())
        self.assertEqual(stocktwits_store.pending_analysis_count(self.db), 1)

        class MissingModelExtractor:
            label = "ollama:test"

            def extract(self, _):
                raise ExtractionError("model not found")

        with self.assertRaisesRegex(ExtractionError, "model not found"):
            stocktwits_store.analyze_pending_messages(self.db, extractor=MissingModelExtractor())
        self.assertEqual(stocktwits_store.pending_analysis_count(self.db), 1)

        class RetryExtractor:
            label = "ollama:test"

            def extract(self, _):
                return TradeTip(
                    is_trading_tip=False,
                    ticker=None,
                    sentiment=None,
                    entry_or_level=None,
                    thesis=None,
                )

        retry = stocktwits_store.analyze_pending_messages(self.db, extractor=RetryExtractor())
        self.assertEqual((retry.analyzed, retry.actionable, retry.failed), (1, 0, 0))
        self.assertEqual(stocktwits_store.pending_analysis_count(self.db), 0)

    def test_analyze_pending_messages_can_process_all_and_report_progress(self):
        fetched = "2026-12-01T16:00:00+00:00"
        stocktwits_store.save_messages(
            self.db,
            [
                stocktwits_store.parse_message(raw_message(i), fetched)
                for i in range(1, 13)
            ],
        )

        class FakeExtractor:
            label = "ollama:test"

            def extract(self, _):
                return TradeTip(
                    is_trading_tip=False,
                    ticker=None,
                    sentiment=None,
                    entry_or_level=None,
                    thesis=None,
                )

        progress = []
        result = stocktwits_store.analyze_pending_messages(
            self.db,
            limit=None,
            extractor=FakeExtractor(),
            on_progress=lambda done, total: progress.append((done, total)),
        )
        self.assertEqual((result.analyzed, result.actionable), (12, 0))
        self.assertEqual(progress[0], (1, 12))
        self.assertEqual(progress[-1], (12, 12))

    def test_gold_views_match_the_x_scraper_shape(self):
        fetched = "2026-12-01T16:00:00+00:00"
        rows = [
            stocktwits_store.parse_message(raw_message(1, "alice", sentiment="Bullish"), fetched),
            stocktwits_store.parse_message(raw_message(2, "bob", sentiment="Bearish"), fetched),
            stocktwits_store.parse_message(raw_message(3, "bob", sentiment="Bullish"), fetched),
            stocktwits_store.parse_message(raw_message(4, "bob", body="hello", symbols=[]), fetched),
            stocktwits_store.parse_message(raw_message(5, "carol", "$SPY hype", sentiment="Bullish"), fetched),
        ]
        stocktwits_store.save_messages(self.db, rows)
        self.db.executemany(
            "INSERT INTO st_message_analysis (message_id, status, is_trading_tip, model) "
            "VALUES (?, 'classified', ?, 'ollama:test')",
            [(1, 1), (2, 1), (3, 1), (4, 0)],
        )
        self.db.commit()
        symbol = self.db.execute(
            "SELECT ticker, tips, authors, bullish, bearish, net_sentiment FROM gold_st_symbol_daily"
        ).fetchall()
        self.assertEqual(symbol, [("SPY", 3, 2, 2, 1, 0.33)])
        author = self.db.execute(
            "SELECT author, posts_analyzed, tips, bullish, bearish FROM gold_st_author_daily ORDER BY author"
        ).fetchall()
        self.assertEqual(author, [("alice", 1, 1, 1, 0), ("bob", 2, 2, 1, 1)])

    def test_inferred_direction_is_source_preserving_and_symbol_specific(self):
        fetched = "2026-12-01T16:00:00+00:00"
        rows = [
            raw_message(1),
            raw_message(2, sentiment="Bearish"),
            raw_message(3, symbols=["SPY", "NVDA"]),
            raw_message(4),
            raw_message(5),
            raw_message(6),
        ]
        stocktwits_store.save_messages(self.db, [stocktwits_store.parse_message(row, fetched) for row in rows])

        class FakeExtractor:
            label = "ollama:test"

            def extract(self, post):
                return TradeTip(
                    is_trading_tip=post.id != "6",
                    ticker="OTHER" if post.id == "5" else "$spy",
                    sentiment="neutral" if post.id == "4" else "bullish",
                    entry_or_level=None,
                    thesis=None,
                )

        stocktwits_store.analyze_pending_messages(self.db, limit=None, extractor=FakeExtractor())
        self.assertEqual(
            self.db.execute(
                "SELECT message_id, inferred_ticker, inferred_sentiment FROM st_message_analysis ORDER BY message_id"
            ).fetchall(),
            [(1, "SPY", "Bullish"), (2, None, None), (3, "SPY", "Bullish"),
             (4, None, None), (5, None, None), (6, None, None)],
        )
        self.assertEqual(self.db.execute("SELECT sentiment FROM st_messages WHERE message_id=2").fetchone(), ("Bearish",))
        self.assertEqual(
            self.db.execute(
                "SELECT ticker, tips, bullish, bearish, neutral FROM gold_st_symbol_daily ORDER BY ticker"
            ).fetchall(),
            [("NVDA", 1, 0, 0, 1), ("SPY", 5, 2, 1, 2)],
        )
        self.assertEqual(
            self.db.execute(
                "SELECT message_id, effective_sentiment, sentiment_source FROM silver_st_messages "
                "WHERE message_id IN (1, 2, 4) ORDER BY message_id"
            ).fetchall(),
            [(1, "Bullish", "Ollama"), (2, "Bearish", "Stocktwits"), (4, None, None)],
        )

    def test_silver_excludes_rejections_but_bronze_keeps_them(self):
        fetched = "2026-12-01T16:00:00+00:00"
        stocktwits_store.save_messages(
            self.db, [stocktwits_store.parse_message(raw_message(i), fetched) for i in range(1, 5)]
        )
        self.db.executemany(
            "INSERT INTO st_message_analysis (message_id, status, is_trading_tip, model) VALUES (?, ?, ?, ?)",
            [(1, "classified", 1, "ollama:test"), (2, "classified", 0, "ollama:test"),
             (3, "error", None, "ollama:test")],
        )
        self.db.commit()
        self.assertEqual(
            self.db.execute("SELECT message_id FROM silver_st_messages ORDER BY message_id").fetchall(),
            [(1,), (3,), (4,)],
        )
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM st_messages").fetchone()[0], 4)
        self.assertEqual(self.db.execute("SELECT tips FROM gold_st_symbol_daily").fetchone()[0], 1)

    def test_parse_message_deduplicates_symbols_and_rejects_bad_id(self):
        row = stocktwits_store.parse_message(
            raw_message(9, symbols=["spy", "SPY", " nvda ", "", "NVDA"]), "2026-12-01T16:00:00+00:00"
        )
        self.assertEqual(json.loads(row["symbols"]), ["SPY", "NVDA"])
        self.assertIsNone(
            stocktwits_store.parse_message(raw_message("not-a-number"), "2026-12-01T16:00:00+00:00")
        )

    def test_gold_views_handle_unusual_sentiment_and_symbolless_posts(self):
        fetched = "2026-12-01T16:00:00+00:00"
        rows = [
            stocktwits_store.parse_message(raw_message(10, "alice", sentiment="Neutral", symbols=["SPY"]), fetched),
            stocktwits_store.parse_message(raw_message(11, "alice", sentiment="Bullish", symbols=[]), fetched),
        ]
        stocktwits_store.save_messages(self.db, rows)
        self.db.executemany(
            "INSERT INTO st_message_analysis (message_id, status, is_trading_tip, model) "
            "VALUES (?, 'classified', 1, 'ollama:test')",
            [(10,), (11,)],
        )
        self.db.commit()
        sym = self.db.execute("SELECT tips, bullish, bearish, neutral FROM gold_st_symbol_daily").fetchone()
        self.assertEqual(sym, (1, 0, 0, 1))
        author = self.db.execute(
            "SELECT posts_analyzed, tips, bullish, bearish FROM gold_st_author_daily"
        ).fetchone()
        self.assertEqual(author, (2, 1, 0, 0))

    def test_ensure_schema_upgrades_preexisting_unversioned_db(self):
        legacy = sqlite3.connect(":memory:")
        self.addCleanup(legacy.close)
        legacy.executescript(
            "CREATE TABLE st_messages (message_id INTEGER PRIMARY KEY, username TEXT NOT NULL, user_id INTEGER, "
            "display_name TEXT, body TEXT NOT NULL, sentiment TEXT, symbols TEXT NOT NULL DEFAULT '[]', "
            "likes INTEGER, replies INTEGER, reshares INTEGER, url TEXT NOT NULL, link_url TEXT, image_url TEXT, "
            "created_at TEXT NOT NULL, market_date TEXT NOT NULL, fetched_at TEXT NOT NULL, raw TEXT NOT NULL);"
            "CREATE TABLE st_syncs (sync_id INTEGER PRIMARY KEY AUTOINCREMENT, started_at TEXT NOT NULL, "
            "finished_at TEXT, direction TEXT NOT NULL, pages INTEGER, messages_added INTEGER, prices_saved INTEGER, "
            "status TEXT NOT NULL, error TEXT);"
            "CREATE VIEW gold_st_author_daily AS SELECT 1 AS old_col;"
        )
        stocktwits_store.ensure_schema(legacy)
        version = legacy.execute("SELECT value FROM st_meta WHERE key = 'schema_version'").fetchone()[0]
        self.assertEqual(int(version), stocktwits_store.ST_SCHEMA_VERSION)
        tables = {row[0] for row in legacy.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        self.assertIn("st_message_analysis", tables)
        cols = [c[1] for c in legacy.execute("PRAGMA table_info(gold_st_author_daily)")]
        self.assertIn("bullish", cols)

    def test_ensure_schema_drops_tip_index_and_adds_ranking_and_date_indexes(self):
        legacy = sqlite3.connect(":memory:")
        self.addCleanup(legacy.close)
        stocktwits_store.ensure_schema(legacy)
        legacy.executescript(
            "CREATE INDEX idx_st_message_analysis_tip ON st_message_analysis(is_trading_tip);"
            "DROP INDEX idx_st_ranking_queue_top;"
            "DROP INDEX idx_st_messages_date_id;"
            "UPDATE st_meta SET value = '8' WHERE key = 'schema_version';"
        )
        stocktwits_store.ensure_schema(legacy)
        indexes = {row[0] for row in legacy.execute("SELECT name FROM sqlite_master WHERE type = 'index'")}
        self.assertNotIn("idx_st_message_analysis_tip", indexes)
        self.assertIn("idx_st_ranking_queue_top", indexes)
        self.assertIn("idx_st_messages_date_id", indexes)

    def test_ensure_schema_rebuilds_gold_views_from_previous_version(self):
        legacy = sqlite3.connect(":memory:")
        self.addCleanup(legacy.close)
        stocktwits_store.ensure_schema(legacy)
        legacy.executescript(
            "DROP VIEW gold_st_symbol_daily;"
            "CREATE VIEW gold_st_symbol_daily AS SELECT 'stale' AS market_date;"
            "DROP VIEW gold_st_author_daily;"
            "CREATE VIEW gold_st_author_daily AS SELECT 'stale' AS market_date;"
            "UPDATE st_meta SET value = '3' WHERE key = 'schema_version';"
        )
        fetched = "2026-12-01T16:00:00+00:00"
        stocktwits_store.save_messages(
            legacy,
            [
                stocktwits_store.parse_message(raw_message(1, "alice"), fetched),
                stocktwits_store.parse_message(raw_message(2, "bob"), fetched),
            ],
        )
        legacy.executemany(
            "INSERT INTO st_message_analysis (message_id, status, is_trading_tip, model) "
            "VALUES (?, 'classified', ?, 'ollama:test')",
            [(1, 1), (2, 0)],
        )
        legacy.commit()

        stocktwits_store.ensure_schema(legacy)
        self.assertEqual(
            legacy.execute("SELECT ticker, tips FROM gold_st_symbol_daily").fetchall(),
            [("SPY", 1)],
        )
        self.assertEqual(
            legacy.execute("SELECT author, posts_analyzed FROM gold_st_author_daily").fetchall(),
            [("alice", 1)],
        )
        version = legacy.execute("SELECT value FROM st_meta WHERE key = 'schema_version'").fetchone()[0]
        self.assertEqual(int(version), stocktwits_store.ST_SCHEMA_VERSION)

    def test_migrates_v4_classifications_and_creates_silver_view(self):
        self.db.executescript(
            "DROP VIEW gold_st_symbol_daily; DROP VIEW gold_st_author_daily; DROP VIEW silver_st_messages;"
            "ALTER TABLE st_message_analysis DROP COLUMN analyzed_at;"
            "DROP TABLE st_analysis_queue; DROP TABLE st_analysis_jobs;"
            "UPDATE st_meta SET value = '4' WHERE key = 'schema_version';"
        )
        stocktwits_store.save_messages(
            self.db, [stocktwits_store.parse_message(raw_message(1), "2026-12-01T16:00:00+00:00")]
        )
        self.db.execute(
            "INSERT INTO st_message_analysis (message_id, status, is_trading_tip, model) "
            "VALUES (1, 'classified', 1, 'ollama:old')"
        )
        self.db.commit()
        stocktwits_store.ensure_schema(self.db)
        self.assertEqual(
            self.db.execute("SELECT analysis_model, analyzed_at FROM silver_st_messages").fetchone(),
            ("ollama:old", None),
        )
        self.assertEqual(self.db.execute("SELECT tips FROM gold_st_symbol_daily").fetchone(), (1,))

    def test_migrates_v5_without_inventing_existing_sentiment(self):
        self.db.executescript(
            "DROP VIEW gold_st_symbol_daily; DROP VIEW gold_st_author_daily; DROP VIEW silver_st_messages;"
            "ALTER TABLE st_message_analysis DROP COLUMN inferred_ticker;"
            "ALTER TABLE st_message_analysis DROP COLUMN inferred_sentiment;"
            "UPDATE st_meta SET value = '5' WHERE key = 'schema_version';"
        )
        stocktwits_store.save_messages(
            self.db, [stocktwits_store.parse_message(raw_message(1), "2026-12-01T16:00:00+00:00")]
        )
        self.db.execute(
            "INSERT INTO st_message_analysis (message_id, status, is_trading_tip, model) "
            "VALUES (1, 'classified', 1, 'ollama:old')"
        )
        self.db.commit()
        stocktwits_store.ensure_schema(self.db)
        self.assertEqual(
            self.db.execute("SELECT inferred_ticker, inferred_sentiment, effective_sentiment FROM silver_st_messages").fetchone(),
            (None, None, None),
        )
        self.assertEqual(self.db.execute("SELECT neutral FROM gold_st_symbol_daily").fetchone(), (1,))

    def test_save_price_rejects_booleans_and_non_finite_values(self):
        now = "2026-12-01T16:00:00+00:00"
        self.assertFalse(stocktwits_store.save_price(self.db, "SPY", {"price": True}, now))
        self.assertFalse(stocktwits_store.save_price(self.db, "SPY", {"price": float("nan")}, now))
        self.assertFalse(stocktwits_store.save_price(self.db, "SPY", {"price": float("inf")}, now))
        self.assertTrue(stocktwits_store.save_price(self.db, "SPY", {"price": 500, "change": True}, now))
        price, change = self.db.execute("SELECT price, change_pct FROM st_prices WHERE symbol = 'SPY'").fetchone()
        self.assertEqual(price, 500.0)
        self.assertIsNone(change)

    def test_is_older_than_handles_naive_timestamps(self):
        cutoff = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
        self.assertTrue(stocktwits_store._is_older_than("2026-12-01T10:00:00", cutoff))
        self.assertFalse(stocktwits_store._is_older_than("2026-12-01T14:00:00", cutoff))

    def test_reap_stale_syncs_only_marks_old_running_rows(self):
        old_stamp = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat()
        fresh_stamp = (datetime.now(timezone.utc) - timedelta(seconds=10)).isoformat()
        self.db.execute(
            "INSERT INTO st_syncs (started_at, direction, status) VALUES (?, 'new', 'running')", (old_stamp,)
        )
        self.db.execute(
            "INSERT INTO st_syncs (started_at, direction, status) VALUES (?, 'new', 'running')", (fresh_stamp,)
        )
        self.db.commit()
        reaped = stocktwits_store.reap_stale_syncs(self.db, older_than_seconds=60)
        self.assertEqual(reaped, 1)
        statuses = [row[0] for row in self.db.execute("SELECT status FROM st_syncs ORDER BY sync_id")]
        self.assertEqual(statuses, ["error", "running"])


class SyncTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        recent = "2026-12-01T15:00:00Z"
        self.messages = [raw_message(i, created_at=recent) for i in range(1, 8)]

    def tearDown(self):
        self.db.close()

    def sync(self, session, **kwargs):
        with patched_run(session), patch.object(
            stocktwits_store.settings, "stocktwits", return_value={
                "lookback_days": 36500, "max_pages": 50, "time_budget_s": 60, "max_price_symbols": 1,
            }
        ):
            return stocktwits_store.sync_following(self.db, **kwargs)

    def test_first_sync_pages_by_cursor_and_snapshots_prices(self):
        session = FakeSession(self.messages, trending=[{"symbol": "NVDA", "price": 150.0, "change": -1.0}])
        result = self.sync(session)
        self.assertEqual((result.pages, result.messages_added), (4, 7))
        self.assertIsNone(result.warning)
        feed_calls = [args for tool, args in session.calls if tool == "get_following_feed"]
        self.assertEqual([c.get("max") for c in feed_calls], [None, 6, 4, 2])
        prices = dict(self.db.execute("SELECT symbol, price FROM st_prices"))
        self.assertEqual(prices, {"NVDA": 150.0, "SPY": 10.0})  # one trending call + one extra lookup

    def test_later_sync_only_fetches_what_is_new(self):
        self.sync(FakeSession(self.messages))
        newer = self.messages + [raw_message(8), raw_message(9)]
        session = FakeSession(newer)
        result = self.sync(session)
        self.assertEqual((result.pages, result.messages_added), (2, 2))  # 2nd page reaches stored data
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM st_messages").fetchone()[0], 9)

    def test_older_continues_below_the_oldest_stored_message(self):
        self.sync(FakeSession(self.messages[3:]))  # ids 4..7 stored
        result = self.sync(FakeSession(self.messages), direction="older")
        self.assertEqual(result.messages_added, 3)
        self.assertEqual(stocktwits_store.latest_message_id(self.db, oldest=True), 1)

    def test_older_ignores_lookback_days_cutoff_for_history_backfill(self):
        recent = datetime.now(timezone.utc).isoformat()
        ancient = (datetime.now(timezone.utc) - timedelta(days=90)).isoformat()
        history = [
            raw_message(1, created_at=ancient),
            raw_message(2, created_at=ancient),
            raw_message(3, created_at=recent),
        ]
        cfg = {"lookback_days": 7, "max_pages": 50, "time_budget_s": 60, "max_price_symbols": 0}
        with patched_run(FakeSession(history[2:])), patch.object(
            stocktwits_store.settings, "stocktwits", return_value=cfg
        ):
            stocktwits_store.sync_following(self.db, direction="new")
        with patched_run(FakeSession(history)), patch.object(
            stocktwits_store.settings, "stocktwits", return_value=cfg
        ):
            result = stocktwits_store.sync_following(self.db, direction="older")
        self.assertEqual(result.messages_added, 2)
        self.assertEqual(stocktwits_store.latest_message_id(self.db, oldest=True), 1)

    def test_snapshot_prices_stops_when_deadline_is_reached(self):
        session = FakeSession(self.messages, trending=[{"symbol": "NVDA", "price": 150.0}])
        quotes = asyncio.run(
            stocktwits_store._snapshot_prices(session, ["SPY", "AAPL"], 5, deadline=0.0)
        )
        self.assertEqual(quotes, {})
        self.assertEqual(session.calls, [])

    def test_failure_keeps_pages_already_fetched_and_logs_partial(self):
        result = self.sync(FakeSession(self.messages, fail_after=2))
        self.assertEqual((result.pages, result.messages_added), (2, 4))
        self.assertIn("boom", result.warning)
        self.assertEqual(self.db.execute("SELECT status FROM st_syncs").fetchone()[0], "partial")

    def test_unexpected_crash_preserves_already_saved_pages(self):
        class CrashingSession(FakeSession):
            async def call(self, tool, **arguments):
                if tool == "get_following_feed" and sum(c[0] == tool for c in self.calls) >= 1:
                    raise RuntimeError("socket died")
                return await super().call(tool, **arguments)

        with self.assertRaisesRegex(RuntimeError, "socket died"):
            self.sync(CrashingSession(self.messages))
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM st_messages").fetchone()[0], 2)
        status, pages, added = self.db.execute(
            "SELECT status, pages, messages_added FROM st_syncs"
        ).fetchone()
        self.assertEqual((status, pages, added), ("error", 1, 2))

    def test_non_advancing_cursor_stops_immediately(self):
        class StuckSession:
            def __init__(self):
                self.calls = 0

            async def call(self, tool, **arguments):
                if tool == "get_following_feed":
                    self.calls += 1
                    return {"messages": [raw_message(5), raw_message(4)], "more": True}
                return {"symbols": []}

        session = StuckSession()
        result = self.sync(session)
        self.assertEqual(session.calls, 2)  # 1st call max=None -> 4; 2nd call max=4 -> oldest_id=4 >= max_id -> stop
        self.assertEqual(result.messages_added, 2)

    def test_rejects_overlapping_running_sync(self):
        stocktwits_store.ensure_schema(self.db)
        self.db.execute(
            "INSERT INTO st_syncs (started_at, direction, status) VALUES (?, 'new', 'running')",
            (medallion.utc_now(),),
        )
        self.db.commit()
        with self.assertRaisesRegex(stocktwits_client.StocktwitsError, "already running"):
            self.sync(FakeSession(self.messages))

    def test_rejects_sync_when_in_process_lock_is_held(self):
        stocktwits_store._SYNC_LOCK.acquire()
        try:
            with self.assertRaisesRegex(stocktwits_client.StocktwitsError, "already in progress"):
                self.sync(FakeSession(self.messages))
        finally:
            stocktwits_store._SYNC_LOCK.release()


class ClientTests(unittest.TestCase):
    class Client:
        def __init__(self, outcomes):
            self.outcomes = list(outcomes)

        async def call_tool(self, name, arguments):
            outcome = self.outcomes.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

    class Result:
        def __init__(self, structured=None, text="", is_error=False):
            self.structured_content = structured
            self.is_error = is_error
            self.content = [type("Block", (), {"text": text})()] if text else []

    def test_call_waits_out_rate_limits_then_decodes(self):
        client = self.Client([MCPError(-32000, "rate limit exceeded"), self.Result({"ok": True})])
        sleeps = []

        async def fake_sleep(seconds):
            sleeps.append(seconds)

        with patch.object(stocktwits_client.asyncio, "sleep", fake_sleep):
            value = asyncio.run(stocktwits_client.Session(client).call("whoami"))
        self.assertEqual(value, {"ok": True})
        self.assertEqual(len(sleeps), 1)

    def test_other_errors_and_tool_errors_become_stocktwits_errors(self):
        for outcome in (MCPError(-32000, "bad request"), self.Result(text="no such symbol", is_error=True)):
            with self.subTest(outcome=outcome):
                with self.assertRaises(stocktwits_client.StocktwitsError):
                    asyncio.run(stocktwits_client.Session(self.Client([outcome])).call("get_symbol"))

    def test_not_connected_without_saved_tokens(self):
        with patch.object(stocktwits_client, "is_connected", return_value=False), patch.object(
            stocktwits_client, "can_auto_renew", return_value=False
        ):
            with self.assertRaises(stocktwits_client.NotConnectedError):
                stocktwits_client.call("whoami")

    def test_call_retries_rate_limit_tool_error_and_transient_transport_drop(self):
        sleeps = []

        async def fake_sleep(seconds):
            sleeps.append(seconds)

        for first in (
            self.Result(text="Rate limit exceeded, retry later", is_error=True),
            ConnectionResetError(10054, "connection reset"),
        ):
            with self.subTest(first=first):
                sleeps.clear()
                client = self.Client([first, self.Result({"ok": True})])
                with patch.object(stocktwits_client.asyncio, "sleep", fake_sleep):
                    value = asyncio.run(stocktwits_client.Session(client).call("whoami"))
                self.assertEqual(value, {"ok": True})
                self.assertEqual(len(sleeps), 1)

    def test_run_wraps_plain_exceptions_as_stocktwits_error(self):
        def boom(_coro):
            _coro.close()
            raise RuntimeError("network offline")

        with patch.object(stocktwits_client.asyncio, "run", side_effect=boom):
            with self.assertRaisesRegex(stocktwits_client.StocktwitsError, "network offline"):
                stocktwits_client.run(lambda s: s.call("whoami"))

    def test_session_call_stops_retrying_when_deadline_would_be_exceeded(self):
        client = self.Client([MCPError(-32000, "rate limit exceeded"), self.Result({"ok": True})])
        session = stocktwits_client.Session(client, deadline=stocktwits_client.time.monotonic() + 0.5)
        with self.assertRaises(stocktwits_client.BudgetExceededError):
            asyncio.run(session.call("whoami"))

    def test_loopback_ignores_non_callback_paths_and_captures_callback(self):
        loopback = stocktwits_client._Loopback(0)
        port = loopback.server.server_address[1]
        try:
            def send_requests():
                try:
                    urllib.request.urlopen(f"http://127.0.0.1:{port}/favicon.ico", timeout=2)
                except urllib.error.HTTPError as err:
                    self.assertEqual(err.code, 404)
                with urllib.request.urlopen(
                    f"http://127.0.0.1:{port}/callback?code=abc123&state=xyz", timeout=2
                ) as resp:
                    self.assertEqual(resp.status, 200)

            sender = threading.Thread(target=send_requests, daemon=True)
            sender.start()
            params = loopback.wait(timeout_s=5)
            sender.join(timeout=5)
            self.assertEqual((params.get("code"), params.get("state")), ("abc123", "xyz"))
        finally:
            loopback.close()

    def test_unattended_sign_in_renews_from_saved_browser(self):
        calls = []

        def fake_signon(url, redirect_uri, *, human):
            calls.append((url, redirect_uri, human))
            return {"code": "abc", "state": "s1"}

        with tempfile.TemporaryDirectory() as directory, patch.object(
            stocktwits_client, "can_auto_renew", return_value=True
        ), patch.object(stocktwits_client, "_saved_browser_signon", side_effect=fake_signon):
            storage = stocktwits_client.FileTokenStorage(Path(directory) / "oauth.json")
            provider = stocktwits_client._provider(storage, login=stocktwits_client.UNATTENDED, cleanup=[])
            asyncio.run(provider.context.redirect_handler("https://auth.example/authorize?x=1"))
            result = asyncio.run(provider.context.callback_handler())
        self.assertEqual((result.code, result.state), ("abc", "s1"))
        self.assertEqual(calls[0][0], "https://auth.example/authorize?x=1")
        self.assertTrue(calls[0][1].endswith("/callback"))
        self.assertFalse(calls[0][2])

    def test_unattended_sign_in_without_saved_browser_raises_not_connected(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(
            stocktwits_client, "can_auto_renew", return_value=False
        ):
            storage = stocktwits_client.FileTokenStorage(Path(directory) / "oauth.json")
            provider = stocktwits_client._provider(storage, login=stocktwits_client.UNATTENDED, cleanup=[])
            with self.assertRaises(stocktwits_client.NotConnectedError):
                asyncio.run(provider.context.redirect_handler("https://auth.example/authorize"))

    def test_saved_browser_retries_in_a_window_but_never_when_a_person_is_needed(self):
        from trade_ideas.stocktwits import stocktwits_browser

        def run(outcomes):
            modes = []

            def signon(url, redirect_uri, *, headless, timeout_s, wait_for_human, google_account):
                modes.append(headless)
                outcome = outcomes.pop(0)
                if isinstance(outcome, Exception):
                    raise outcome
                return outcome

            with patch.object(stocktwits_browser, "signon", side_effect=signon):
                try:
                    return stocktwits_client._saved_browser_signon("u", "r", human=False), modes
                except stocktwits_client.StocktwitsError as error:
                    return error, modes

        result, modes = run([stocktwits_browser.BrowserLoginError("timed out"), {"code": "c"}])
        self.assertEqual((result, modes), ({"code": "c"}, [True, False]))
        result, modes = run([stocktwits_browser.BrowserLoginError("password", needs_human=True)])
        self.assertIsInstance(result, stocktwits_client.NotConnectedError)
        self.assertEqual(modes, [True])
        result, modes = run([stocktwits_browser.BrowserLoginError("a"), stocktwits_browser.BrowserLoginError("b")])
        self.assertIsInstance(result, stocktwits_client.StocktwitsError)
        self.assertNotIsInstance(result, stocktwits_client.NotConnectedError)

    def test_saved_browser_login_restores_working_tokens_when_abandoned(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "oauth.json"
            storage = stocktwits_client.FileTokenStorage(path)
            storage._save("tokens", {"access_token": "old"})
            storage._save("client_info", {"client_id": "id"})
            seen = []

            def fake_whoami(*, login):
                seen.append((login, stocktwits_client.FileTokenStorage(path).load()))
                raise stocktwits_client.StocktwitsError("closed the window")

            with patch.object(stocktwits_client, "token_path", return_value=path), patch.object(
                stocktwits_client, "whoami", side_effect=fake_whoami
            ):
                with self.assertRaises(stocktwits_client.StocktwitsError):
                    stocktwits_client.login(saved_browser=True)
            self.assertEqual(seen, [(stocktwits_client.SAVED_BROWSER, {"client_info": {"client_id": "id"}})])
            self.assertEqual(storage.load()["tokens"], {"access_token": "old"})

    def test_file_token_storage_persists_atomically(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "oauth.json"
            storage = stocktwits_client.FileTokenStorage(path)
            storage._save("tokens", {"access_token": "secret"})
            self.assertEqual(storage.load(), {"tokens": {"access_token": "secret"}})
            self.assertEqual([p.name for p in Path(directory).iterdir()], ["oauth.json"])

    def test_connect_sets_stale_tokens_aside_and_restores_them_when_abandoned(self):
        for saved_browser, mode in ((False, stocktwits_client.TAB), (True, stocktwits_client.SAVED_BROWSER)):
            with self.subTest(saved_browser=saved_browser), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "oauth.json"
                storage = stocktwits_client.FileTokenStorage(path)
                storage._save("tokens", {"access_token": "stale"})
                storage._save("client_info", {"client_id": "id"})
                seen = []

                def fake_whoami(*, login):
                    seen.append((login, stocktwits_client.FileTokenStorage(path).load()))
                    raise stocktwits_client.StocktwitsError("closed the tab")

                with patch.object(stocktwits_client, "token_path", return_value=path), patch.object(
                    stocktwits_client, "whoami", side_effect=fake_whoami
                ):
                    with self.assertRaises(stocktwits_client.StocktwitsError):
                        stocktwits_client.login(saved_browser=saved_browser)
                self.assertEqual(seen, [(mode, {"client_info": {"client_id": "id"}})])
                self.assertEqual(storage.load()["tokens"], {"access_token": "stale"})

    def test_connect_keeps_the_new_sign_in_when_it_succeeds(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "oauth.json"
            storage = stocktwits_client.FileTokenStorage(path)
            storage._save("tokens", {"access_token": "stale"})

            def fake_whoami(*, login):
                storage._save("tokens", {"access_token": "fresh"})
                return {"username": "sen"}

            with patch.object(stocktwits_client, "token_path", return_value=path), patch.object(
                stocktwits_client, "whoami", side_effect=fake_whoami
            ):
                self.assertEqual(stocktwits_client.login(), {"username": "sen"})
            self.assertEqual(storage.load()["tokens"], {"access_token": "fresh"})

    def test_errors_without_a_message_still_say_what_went_wrong(self):
        import httpx2

        self.assertEqual(
            stocktwits_client.describe_error(httpx2.ReadTimeout("")), "Stocktwits didn't answer in time (ReadTimeout)"
        )
        group = BaseExceptionGroup("tg", [asyncio.CancelledError(), ExceptionGroup("inner", [ConnectionResetError()])])
        self.assertEqual(stocktwits_client.describe_error(group), "ConnectionResetError")
        self.assertEqual(stocktwits_client.describe_error(MCPError(-32603, "Server returned an error response")),
                         "Server returned an error response")

        def boom(_coro):
            _coro.close()
            raise BaseExceptionGroup("unhandled errors in a TaskGroup", [httpx2.ConnectTimeout("")])

        with patch.object(stocktwits_client.asyncio, "run", side_effect=boom):
            with self.assertRaisesRegex(stocktwits_client.StocktwitsError, r"didn't answer in time \(ConnectTimeout\)"):
                stocktwits_client.run(lambda s: s.call("whoami"))

    def test_connect_opens_the_browser_even_when_the_stale_token_gets_no_answer(self):
        """End to end against a local server that never answers a stale token but asks a fresh client to sign in."""
        import http.server
        import socketserver

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):  # metadata discovery: nothing published, use the legacy endpoints
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                if self.headers.get("Authorization"):
                    time.sleep(5)  # the stale token: no answer before the client gives up
                    return
                self.send_response(401)
                self.send_header("WWW-Authenticate", 'Bearer error="invalid_token"')
                self.send_header("Content-Length", "0")
                self.end_headers()

        class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
            daemon_threads = True

        class Opened(Exception):
            pass

        server = Server(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "oauth.json"
                storage = stocktwits_client.FileTokenStorage(path)
                storage._save("tokens", {"access_token": "stale", "token_type": "Bearer"})
                storage._save("client_info", {"client_id": "id", "redirect_uris": ["http://127.0.0.1:1/callback"]})
                cfg = {"url": f"http://127.0.0.1:{server.server_address[1]}/mcp", "token_file": str(path),
                       "callback_port": 0, "auto_renew_login": False}
                opened = []

                def fake_open(url):
                    opened.append(url)
                    raise Opened

                with patch.object(stocktwits_client, "token_path", return_value=path), patch.object(
                    stocktwits_client.settings, "stocktwits", return_value=cfg
                ), patch.object(stocktwits_client, "QUICK_READ_TIMEOUT_S", 1.0), patch.object(
                    stocktwits_client.webbrowser, "open", side_effect=fake_open
                ):
                    with self.assertRaisesRegex(stocktwits_client.StocktwitsError, r"didn't answer in time"):
                        stocktwits_client.whoami(login=stocktwits_client.CHECK_ONLY)
                    with self.assertRaises(stocktwits_client.StocktwitsError):
                        stocktwits_client.login()
                self.assertEqual(len(opened), 1)
                self.assertIn("/authorize?", opened[0])
                self.assertEqual(storage.load()["tokens"]["access_token"], "stale")  # abandoned: kept
        finally:
            server.shutdown()
            server.server_close()


class UiHelperTests(unittest.TestCase):
    def test_chart_labels_unresolved_stocktwits_sentiment_as_unknown(self):
        frame = pd.DataFrame([{"ticker": "SPY", "tips": 2, "bullish": 1, "bearish": 0, "neutral": 1}])
        chart = dashboard.build_sentiment_chart(frame, neutral_label="unknown").to_dict()
        self.assertEqual(chart["encoding"]["color"]["scale"]["domain"], ["bullish", "bearish", "unknown"])

    def test_symbol_sentiment_matches_chart_for_multi_symbol_posts(self):
        row = pd.Series({"sentiment": None, "inferred_ticker": "SPY", "effective_sentiment": "Bullish"})
        self.assertEqual(stocktwits_ui.sentiment_for_symbol(row, "SPY"), "bullish")
        self.assertEqual(stocktwits_ui.sentiment_for_symbol(row, "NVDA"), "unknown")
        row["sentiment"] = "Bearish"
        self.assertEqual(stocktwits_ui.sentiment_for_symbol(row, "NVDA"), "bearish")

    def test_most_engaged_ranks_by_reactions_and_drops_ignored_posts(self):
        posts = [
            {"id": 1, "created_at": "2026-12-01T10:00:00Z"},
            {"id": 2, "created_at": "2026-12-01T11:00:00Z", "likes": 1},
            {"id": 3, "created_at": "2026-12-01T09:00:00Z", "likes": 2, "replies": 3},
            {"id": 4, "created_at": "2026-12-01T12:00:00Z", "likes": 1},
        ]
        ranked = stocktwits_ui.most_engaged(posts)
        self.assertEqual([p["id"] for p in ranked], [3, 4, 2])
        self.assertEqual(len(stocktwits_ui.most_engaged(posts, limit=1)), 1)

    def test_messages_for_normalizes_lowercase_symbols_and_honors_limit(self):
        with tempfile.TemporaryDirectory() as directory:
            db_path = Path(directory) / "st.db"
            with closing(medallion.connect(db_path)) as db:
                medallion.init_schema(db)
                stocktwits_store.ensure_schema(db)
                fetched = "2026-12-01T16:00:00+00:00"
                rows = [
                    stocktwits_store.parse_message(raw_message(1, symbols=["SPY"]), fetched),
                    stocktwits_store.parse_message(raw_message(2, symbols=["SPY"]), fetched),
                    stocktwits_store.parse_message(raw_message(3, symbols=["NVDA"]), fetched),
                ]
                stocktwits_store.save_messages(db, rows)
            dashboard.load.clear()
            with patch.dict(os.environ, {"DB_PATH": str(db_path)}):
                all_spy = stocktwits_ui.messages_for("0001-01-01", "9999-12-31", ["spy"])
                limited = stocktwits_ui.messages_for("0001-01-01", "9999-12-31", ["spy"], limit=1)
                empty = stocktwits_ui.messages_for("0001-01-01", "9999-12-31", [""])
            self.assertEqual(len(all_spy), 2)
            self.assertEqual(len(limited), 1)
            self.assertTrue(empty.empty)

    def test_messages_for_actionable_only_excludes_unclassified_and_non_actionable(self):
        with tempfile.TemporaryDirectory() as directory:
            db_path = Path(directory) / "st.db"
            with closing(medallion.connect(db_path)) as db:
                medallion.init_schema(db)
                stocktwits_store.ensure_schema(db)
                fetched = "2026-12-01T16:00:00+00:00"
                stocktwits_store.save_messages(
                    db,
                    [
                        stocktwits_store.parse_message(raw_message(i), fetched)
                        for i in range(1, 4)
                    ],
                )
                db.executemany(
                    "INSERT INTO st_message_analysis (message_id, status, is_trading_tip, model) "
                    "VALUES (?, 'classified', ?, 'ollama:test')",
                    [(1, 1), (2, 0)],
                )
                db.commit()
            dashboard.load.clear()
            with patch.dict(os.environ, {"DB_PATH": str(db_path)}):
                all_messages = stocktwits_ui.messages_for("0001-01-01", "9999-12-31")
                actionable = stocktwits_ui.messages_for(
                    "0001-01-01", "9999-12-31", actionable_only=True
                )
            self.assertEqual(len(all_messages), 2)
            self.assertEqual(actionable.username.tolist(), ["alice"])
            self.assertEqual(actionable.is_trading_tip.tolist(), [1])


class RankingTests(unittest.TestCase):
    def test_only_verbatim_evidence_contributes_to_score(self):
        body = "$SPY long above 600, target 610, stop 595, breakout of resistance."
        quotes = stocktwits_rankings.ReviewQuotes(
            ticker_quote="$SPY", direction_quote="long", entry_quote="above 600",
            target_quote="620", stop_quote="595", thesis_quote="breakout of resistance",
        )
        review = stocktwits_rankings.review_quotes(quotes, body)
        self.assertEqual(review.score, 80)
        self.assertIsNone(review.target)
        self.assertEqual((review.entry, review.stop), ("above 600", "595"))
        quotes.direction_quote = "to the moon"
        self.assertIsNone(stocktwits_rankings.review_quotes(quotes, body).direction)

    def test_direction_about_someone_else_is_not_the_authors(self):
        body = (
            "@Trading105 NVDA is not a scam.\n\nPuts will be down at open from yesterday close. "
            "Sounds like you are indeed short.\n\nIm sizing a 1.2m position of shares."
        )
        quotes = stocktwits_rankings.ReviewQuotes(
            ticker_quote="NVDA", direction_quote="short", entry_quote="yesterday close",
            target_quote=None, stop_quote=None, thesis_quote=None,
        )
        review = stocktwits_rankings.review_quotes(quotes, body)
        self.assertIsNone(review.direction)
        self.assertEqual(review.score, 30)
        own = stocktwits_rankings._own_direction
        for direction, text in [
            ("long", "Sven are you still long here?"),
            ("puts", "Your puts are toast"),
            ("short", "Burry says he was shorting $CRWD"),
            ("long", "$CAVA bounced along the trendline"),  # "long" inside "along"
        ]:
            self.assertFalse(own(direction, text), text)
        for direction, text in [
            ("short", "I am short NVDA here"),
            ("call", "QQQ looks good for calls"),
            ("buy", "Data says you buy the dip here"),  # the author's advice
            ("bullish", "Think you have to lean bullish into January"),
            ("short", "You are short? I am short too"),  # one occurrence is the author's
        ]:
            self.assertTrue(own(direction, text), text)

    def test_trivial_whole_post_and_repeated_quotes_do_not_earn_points(self):
        body = "Maybe AAPL goes up someday, who knows. Buyers shortly."
        gamed = stocktwits_rankings.ReviewQuotes(
            ticker_quote="AAPL", direction_quote=None, entry_quote=body,
            target_quote="a", stop_quote="o", thesis_quote=body,
        )
        self.assertEqual(stocktwits_rankings.review_quotes(gamed, body).score, 0)
        body = "$SPY long above 600, stop 595, breakout"
        reused = stocktwits_rankings.ReviewQuotes(
            ticker_quote="$SPY", direction_quote="long", entry_quote="above 600",
            target_quote="above 600", stop_quote="stop 595", thesis_quote="Above 600",
        )
        review = stocktwits_rankings.review_quotes(reused, body)
        self.assertEqual(review.score, 15 + 30 + 25)
        self.assertIsNone(review.target)
        self.assertIsNone(review.thesis)
        no_numbers = stocktwits_rankings.ReviewQuotes(
            ticker_quote=None, direction_quote=None, entry_quote=None,
            target_quote="breakout", stop_quote="breakout", thesis_quote=None,
        )
        self.assertEqual(stocktwits_rankings.review_quotes(no_numbers, body).score, 0)

    def _seed_ranking_db(self, directory: str, count: int = 3) -> Path:
        db_path = Path(directory) / "st.db"
        with closing(medallion.connect(db_path)) as db:
            stocktwits_store.ensure_schema(db)
            stocktwits_store.save_messages(
                db, [stocktwits_store.parse_message(raw_message(i, body=f"trade {i}"), "2026-12-01T16:00:00+00:00")
                     for i in range(1, count + 1)]
            )
            db.executemany(
                "INSERT INTO st_message_analysis (message_id,status,is_trading_tip,model) "
                "VALUES (?, 'classified', 1, 'ollama:test')", [(i,) for i in range(1, count + 1)]
            )
            db.commit()
        return db_path

    def test_unrecoverable_model_error_stops_review_and_keeps_saved_results(self):
        with tempfile.TemporaryDirectory() as directory:
            db_path = self._seed_ranking_db(directory)
            broken = {2}
            calls = []

            class FakeReviewer:
                def __init__(self, _model):
                    pass

                def review(self, body):
                    number = int(body.split()[-1])
                    calls.append(number)
                    if number in broken:
                        raise ExtractionError("Ollama is down", retryable=True)
                    return stocktwits_rankings.Review(number, None, None, None, None, None, None)

            def run_worker(path, job_id, **_kwargs):
                stocktwits_rankings._run(path, job_id)

            with patch.object(stocktwits_rankings, "LocalReviewer", FakeReviewer), patch.object(
                stocktwits_analysis, "_spawn", side_effect=run_worker
            ):
                self.assertTrue(stocktwits_rankings.start(db_path, "2026-12-01", "2026-12-01"))
                stopped = stocktwits_rankings.status(db_path)
                self.assertEqual((stopped.state, stopped.total, stopped.completed), ("error", 3, 1))
                self.assertIn("Ollama is down", stopped.error)
                with closing(medallion.connect(db_path)) as db:
                    db.execute("UPDATE st_messages SET body='trade 30' WHERE message_id=3")
                    db.commit()
                broken.clear()
                self.assertTrue(stocktwits_rankings.start(db_path, "2026-12-01", "2026-12-01", resume=True))
                final = stocktwits_rankings.status(db_path)
                self.assertEqual((final.state, final.completed, final.failed), ("completed", 3, 0))
                self.assertIn(30, calls)

    def test_worker_that_lost_its_lease_writes_nothing_and_never_reports_success(self):
        with tempfile.TemporaryDirectory() as directory:
            db_path = self._seed_ranking_db(directory, count=2)

            class TakenOverReviewer:
                def __init__(self, _model):
                    pass

                def review(self, _body):
                    with closing(medallion.connect(db_path)) as db:
                        db.execute("UPDATE st_ranking_jobs SET status='error', error='superseded'")
                        db.commit()
                    return stocktwits_rankings.Review(50, None, None, None, None, None, None)

            def run_worker(path, job_id, **_kwargs):
                stocktwits_rankings._run(path, job_id)

            with patch.object(stocktwits_rankings, "LocalReviewer", TakenOverReviewer), patch.object(
                stocktwits_analysis, "_spawn", side_effect=run_worker
            ):
                self.assertTrue(stocktwits_rankings.start(db_path, "2026-12-01", "2026-12-01"))
            final = stocktwits_rankings.status(db_path)
            self.assertEqual((final.state, final.error, final.completed), ("error", "superseded", 0))

    def test_ranking_refuses_remote_ollama_endpoint(self):
        with patch.dict(os.environ, {"OLLAMA_BASE_URL": "https://example.com/v1"}):
            with self.assertRaisesRegex(ValueError, "local Ollama"):
                stocktwits_rankings.start(Path("unused.db"), "2026-12-01", "2026-12-02")

    def test_incremental_reviews_reuse_only_matching_posts_for_both_sources(self):
        for source in ("x", "stocktwits"):
            with self.subTest(source=source), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "test.db"
                with closing(medallion.connect(path)) as db:
                    medallion.init_schema(db)
                    stocktwits_store.ensure_schema(db)
                    if source == "x":
                        for i in range(1, 4):
                            medallion.write_silver(
                                db, tweet_id=str(i), author="a", url="u", text=f"trade {i}",
                                is_trading_tip=True, ticker=None, sentiment=None, entry_or_level=None,
                                thesis=None, model="m", posted_at="2026-12-01T16:00:00+00:00",
                            )
                    else:
                        stocktwits_store.save_messages(
                            db, [stocktwits_store.parse_message(raw_message(i, body=f"trade {i}"),
                                 "2026-12-01T16:00:00+00:00") for i in range(1, 4)]
                        )
                        db.executemany(
                            "INSERT INTO st_message_analysis (message_id,status,is_trading_tip,model) "
                            "VALUES (?,'classified',1,'m')", [(i,) for i in range(1, 4)]
                        )
                        db.commit()
                calls = []

                class Reviewer:
                    def __init__(self, _model):
                        pass

                    def review(self, body):
                        calls.append(body)
                        return stocktwits_rankings.Review(50, None, None, None, None, None, None)

                def worker(db_path, job_id, **_kwargs):
                    stocktwits_rankings._run(db_path, job_id, source=source)

                with patch.object(stocktwits_rankings, "LocalReviewer", Reviewer), patch.object(
                    stocktwits_analysis, "_spawn", side_effect=worker
                ) as spawn, patch.object(
                    stocktwits_rankings.extractors, "resolve_settings", return_value=("ollama", "model-a")
                ) as resolve:
                    self.assertTrue(stocktwits_rankings.start(path, "2026-12-01", "2026-12-01", source=source))
                    self.assertEqual(len(calls), 3)
                    self.assertTrue(stocktwits_rankings.start(path, "2026-11-30", "2026-12-02", source=source))
                    status = stocktwits_rankings.status(path, source=source)
                    self.assertEqual((status.state, status.total, status.reused), ("completed", 3, 3))
                    self.assertEqual(len(calls), 3)
                    self.assertEqual(spawn.call_count, 1)
                    with closing(medallion.connect(path)) as db:
                        if source == "x":
                            db.execute("UPDATE silver_tips SET text='changed' WHERE tweet_id='2'")
                        else:
                            db.execute("UPDATE st_messages SET body='changed' WHERE message_id=2")
                        db.commit()
                    self.assertTrue(stocktwits_rankings.start(path, "2026-12-01", "2026-12-01", source=source))
                    self.assertEqual(calls[-1], "changed")
                    self.assertEqual(len(calls), 4)
                    self.assertEqual(stocktwits_rankings.status(path, source=source).reused, 2)
                    self.assertTrue(stocktwits_rankings.start(path, "2026-12-01", "2026-12-01", source=source, force=True))
                    self.assertEqual(len(calls), 7)
                    resolve.return_value = ("ollama", "model-b")
                    self.assertTrue(stocktwits_rankings.start(path, "2026-12-01", "2026-12-01", source=source))
                    self.assertEqual(len(calls), 10)
                    with patch.object(stocktwits_rankings, "REVIEW_VERSION", "new-version"):
                        self.assertTrue(stocktwits_rankings.start(path, "2026-12-01", "2026-12-01", source=source))
                    self.assertEqual(len(calls), 13)
                    with closing(medallion.connect(path)) as db:
                        if source == "x":
                            medallion.write_silver(
                                db, tweet_id="4", author="a", url="u", text="trade 4",
                                is_trading_tip=True, ticker=None, sentiment=None, entry_or_level=None,
                                thesis=None, model="m", posted_at="2026-12-01T16:00:00+00:00",
                            )
                        else:
                            stocktwits_store.save_messages(
                                db, [stocktwits_store.parse_message(
                                    raw_message(4, body="trade 4"), "2026-12-01T16:00:00+00:00"
                                )]
                            )
                            db.execute(
                                "INSERT INTO st_message_analysis (message_id,status,is_trading_tip,model) "
                                "VALUES (4,'classified',1,'m')"
                            )
                            db.commit()
                    self.assertTrue(stocktwits_rankings.start(path, "2026-12-01", "2026-12-01", source=source))
                    self.assertEqual(calls[13:], ["trade 4"])
                    self.assertEqual(stocktwits_rankings.status(path, source=source).reused, 3)

    def test_post_changed_during_review_is_not_cached_and_can_be_retried(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self._seed_ranking_db(directory, count=1)
            calls = []

            class Reviewer:
                def __init__(self, _model):
                    pass

                def review(self, body):
                    calls.append(body)
                    if len(calls) == 1:
                        with closing(medallion.connect(path)) as db:
                            db.execute("UPDATE st_messages SET body='changed' WHERE message_id=1")
                            db.commit()
                    return stocktwits_rankings.Review(50, None, None, None, None, None, None)

            def worker(db_path, job_id, **_kwargs):
                stocktwits_rankings._run(db_path, job_id)

            with patch.object(stocktwits_rankings, "LocalReviewer", Reviewer), patch.object(
                stocktwits_analysis, "_spawn", side_effect=worker
            ):
                self.assertTrue(stocktwits_rankings.start(path, "2026-12-01", "2026-12-01"))
                self.assertEqual(stocktwits_rankings.status(path).failed, 1)
                with closing(medallion.connect(path)) as db:
                    self.assertEqual(db.execute("SELECT COUNT(*) FROM st_ranking_cache").fetchone()[0], 0)
                self.assertTrue(stocktwits_rankings.start(path, "2026-12-01", "2026-12-01", resume=True))
                self.assertEqual(calls, ["trade 1", "changed"])
                self.assertEqual(stocktwits_rankings.status(path).failed, 0)

    def test_legacy_job_cannot_seed_cache_or_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self._seed_ranking_db(directory, count=1)
            with closing(medallion.connect(path)) as db:
                db.execute(
                    "INSERT INTO st_ranking_jobs (job_id,start_date,end_date,model,status,started_at,heartbeat_at) "
                    "VALUES ('old','2026-12-01','2026-12-01','model','error',?,?)",
                    (time.time(), time.time()),
                )
                db.execute("INSERT INTO st_ranking_queue (job_id,message_id,status) VALUES ('old',1,'pending')")
                db.commit()
            with self.assertRaisesRegex(ValueError, "older version"):
                stocktwits_rankings.start(path, "2026-12-01", "2026-12-01", resume=True)
            with closing(medallion.connect(path)) as db:
                self.assertEqual(db.execute("SELECT COUNT(*) FROM st_ranking_cache").fetchone()[0], 0)

    def test_older_database_gains_ranking_tables_without_losing_silver(self):
        with closing(sqlite3.connect(":memory:")) as db:
            stocktwits_store.ensure_schema(db)
            stocktwits_store.save_messages(
                db, [stocktwits_store.parse_message(raw_message(1), "2026-12-01T16:00:00+00:00")]
            )
            db.execute(
                "INSERT INTO st_message_analysis (message_id,status,is_trading_tip,model) "
                "VALUES (1,'classified',1,'ollama:test')"
            )
            db.executescript(
                "DROP TABLE st_ranking_queue; DROP TABLE st_ranking_jobs;"
                "UPDATE st_meta SET value='6' WHERE key='schema_version';"
            )
            stocktwits_store.ensure_schema(db)
            self.assertEqual(db.execute("SELECT COUNT(*) FROM st_ranking_jobs").fetchone(), (0,))
            self.assertEqual(db.execute("SELECT COUNT(*) FROM silver_st_messages").fetchone(), (1,))
            self.assertEqual(db.execute("SELECT COUNT(*) FROM gold_st_symbol_daily").fetchone(), (1,))

    def test_version_seven_database_gains_review_cache(self):
        with closing(sqlite3.connect(":memory:")) as db:
            stocktwits_store.ensure_schema(db)
            db.executescript(
                "DROP TABLE st_ranking_cache; DROP TABLE st_ranking_queue; DROP TABLE st_ranking_jobs;"
                "CREATE TABLE st_ranking_jobs (job_id TEXT PRIMARY KEY, model TEXT);"
                "CREATE TABLE st_ranking_queue (job_id TEXT, message_id INTEGER, status TEXT, score INTEGER);"
                "INSERT INTO st_ranking_jobs VALUES ('old','m');"
                "UPDATE st_meta SET value='7' WHERE key='schema_version';"
            )
            stocktwits_store.ensure_schema(db)
            self.assertIn("review_version", {r[1] for r in db.execute("PRAGMA table_info(st_ranking_jobs)")})
            self.assertIn("reused", {r[1] for r in db.execute("PRAGMA table_info(st_ranking_queue)")})
            self.assertEqual(db.execute("SELECT review_version FROM st_ranking_jobs").fetchone(), (None,))
            self.assertEqual(db.execute("SELECT COUNT(*) FROM st_ranking_cache").fetchone(), (0,))

    def test_worker_reviews_all_actionable_posts_and_resumes_failures(self):
        with tempfile.TemporaryDirectory() as directory:
            db_path = Path(directory) / "st.db"
            with closing(medallion.connect(db_path)) as db:
                stocktwits_store.ensure_schema(db)
                stocktwits_store.save_messages(
                    db, [stocktwits_store.parse_message(raw_message(i, body=f"trade {i}"), "2026-12-01T16:00:00+00:00")
                         for i in range(1, 15)]
                )
                db.executemany(
                    "INSERT INTO st_message_analysis (message_id,status,is_trading_tip,model) VALUES (?, 'classified', ?, 'ollama:test')",
                    [(i, 1 if i <= 12 else 0) for i in range(1, 14)],
                )
                db.commit()
            calls = []
            failing = {5}

            class FakeReviewer:
                def __init__(self, _model):
                    pass

                def review(self, body):
                    number = int(body.split()[-1])
                    calls.append(number)
                    if number in failing:
                        raise ExtractionError("invalid output", per_post=True)
                    return stocktwits_rankings.Review(number, None, None, None, None, None, None)

            def threaded_ranking(path, job_id, **_kwargs):
                worker = threading.Thread(target=stocktwits_rankings._run, args=(path, job_id), daemon=True)
                worker.start()
                return worker

            with patch.object(stocktwits_rankings, "LocalReviewer", FakeReviewer), patch.object(
                stocktwits_analysis, "_spawn", side_effect=threaded_ranking
            ):
                self.assertTrue(stocktwits_rankings.start(db_path, "2026-12-01", "2026-12-01"))
                deadline = time.monotonic() + 10
                while stocktwits_rankings.status(db_path).state == "running" and time.monotonic() < deadline:
                    time.sleep(0.01)
                first = stocktwits_rankings.status(db_path)
                self.assertEqual((first.state, first.total, first.completed, first.failed), ("completed", 12, 12, 1))
                self.assertEqual(set(calls), set(range(1, 13)))
                failing.clear()
                self.assertTrue(stocktwits_rankings.start(db_path, "2026-12-01", "2026-12-01", resume=True))
                deadline = time.monotonic() + 10
                while stocktwits_rankings.status(db_path).state == "running" and time.monotonic() < deadline:
                    time.sleep(0.01)
                final = stocktwits_rankings.status(db_path)
                self.assertEqual((final.state, final.total, final.failed), ("completed", 12, 0))
                self.assertNotEqual(first.job_id, final.job_id)
                self.assertEqual(calls.count(5), 2)
                self.assertTrue(all(calls.count(i) == 1 for i in range(1, 13) if i != 5))

    def test_resumed_review_is_not_owned_by_stale_worker(self):
        with tempfile.TemporaryDirectory() as directory:
            db_path = Path(directory) / "st.db"
            with closing(medallion.connect(db_path)) as db:
                stocktwits_store.ensure_schema(db)
                stocktwits_store.save_messages(
                    db, [stocktwits_store.parse_message(raw_message(1), "2026-12-01T16:00:00+00:00")]
                )
                db.execute(
                    "INSERT INTO st_ranking_jobs (job_id,start_date,end_date,model,review_version,status,started_at,heartbeat_at) "
                    "VALUES ('old','2026-12-01','2026-12-01','local',?,'running',?,?)",
                    (stocktwits_rankings.REVIEW_VERSION, time.time() - 100, time.time() - 100),
                )
                db.execute("INSERT INTO st_ranking_queue (job_id,message_id,status) VALUES ('old',1,'pending')")
                db.commit()
            with patch.object(stocktwits_analysis, "_spawn"):
                self.assertTrue(stocktwits_rankings.start(db_path, "2026-12-01", "2026-12-01", resume=True))
            stocktwits_analysis._finish(db_path, "old", "error", "late worker", table="st_ranking_jobs")
            current = stocktwits_rankings.status(db_path)
            self.assertNotEqual(current.job_id, "old")
            self.assertEqual((current.state, current.total, current.completed), ("running", 1, 0))

    def test_ranking_worker_outlives_the_starting_process(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            db_path, entered, release = root / "st.db", root / "entered", root / "release"
            with closing(medallion.connect(db_path)) as db:
                stocktwits_store.ensure_schema(db)
                stocktwits_store.save_messages(
                    db, [stocktwits_store.parse_message(raw_message(1), "2026-12-01T16:00:00+00:00")]
                )
                db.execute(
                    "INSERT INTO st_message_analysis (message_id,status,is_trading_tip,model) "
                    "VALUES (1,'classified',1,'ollama:test')"
                )
                db.commit()
            (root / "sitecustomize.py").write_text(
                "import os, time\n"
                "from pathlib import Path\n"
                "from types import SimpleNamespace as N\n"
                "from trade_ideas.core import extractors\n"
                "class FakeExtractor:\n"
                "    def __init__(self, model, client=None):\n"
                "        self.client = N(chat=N(completions=N(parse=self.parse)))\n"
                "    def parse(self, **kwargs):\n"
                "        Path(os.environ['FAKE_ENTERED']).touch()\n"
                "        deadline = time.monotonic() + 20\n"
                "        while not Path(os.environ['FAKE_RELEASE']).exists():\n"
                "            if time.monotonic() > deadline: raise RuntimeError('test release timed out')\n"
                "            time.sleep(0.02)\n"
                "        parsed = N(ticker_quote='$SPY', direction_quote=None, entry_quote=None, "
                "target_quote=None, stop_quote=None, thesis_quote=None)\n"
                "        return N(choices=[N(message=N(refusal=None, parsed=parsed))])\n"
                "extractors.OllamaTipExtractor = FakeExtractor\n",
                encoding="utf-8",
            )
            env = os.environ.copy()
            env["PYTHONPATH"] = str(root) + os.pathsep + str(ROOT)
            env["FAKE_ENTERED"], env["FAKE_RELEASE"] = str(entered), str(release)
            env["OLLAMA_BASE_URL"] = "http://localhost:11434/v1"
            try:
                result = subprocess.run(
                    [sys.executable, "-c",
                     "import sys; from pathlib import Path; from trade_ideas.stocktwits import stocktwits_rankings; "
                     "assert stocktwits_rankings.start(Path(sys.argv[1]), '2026-12-01', '2026-12-01')",
                     str(db_path)],
                    cwd=ROOT, env=env, capture_output=True, text=True, timeout=20,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                deadline = time.monotonic() + 15
                while not entered.exists() and time.monotonic() < deadline:
                    time.sleep(0.05)
                self.assertTrue(entered.exists(), stocktwits_rankings.status(db_path))
                self.assertEqual(stocktwits_rankings.status(db_path).state, "running")
                self.assertFalse(stocktwits_rankings.start(db_path, "2026-12-01", "2026-12-01"))
                release.touch()
                deadline = time.monotonic() + 15
                while stocktwits_rankings.status(db_path).state == "running" and time.monotonic() < deadline:
                    time.sleep(0.05)
                self.assertEqual(stocktwits_rankings.status(db_path).state, "completed")
            finally:
                release.touch()
                deadline = time.monotonic() + 20
                while stocktwits_rankings.status(db_path).state == "running" and time.monotonic() < deadline:
                    time.sleep(0.05)


class AnalysisWorkerTests(unittest.TestCase):
    def test_worker_outlives_starting_process(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            db_path, entered, release = root / "st.db", root / "entered", root / "release"
            with closing(medallion.connect(db_path)) as db:
                stocktwits_store.ensure_schema(db)
                stocktwits_store.save_messages(
                    db, [stocktwits_store.parse_message(raw_message(1), "2026-12-01T16:00:00+00:00")]
                )
            (root / "sitecustomize.py").write_text(
                "import os, time\n"
                "from pathlib import Path\n"
                "from trade_ideas.core import extractors\n"
                "class FakeExtractor:\n"
                "    label = 'ollama:fake'\n"
                "    def extract(self, post):\n"
                "        Path(os.environ['FAKE_ENTERED']).touch()\n"
                "        deadline = time.monotonic() + 20\n"
                "        while not Path(os.environ['FAKE_RELEASE']).exists():\n"
                "            if time.monotonic() > deadline: raise RuntimeError('test release timed out')\n"
                "            time.sleep(0.02)\n"
                "        return extractors.TradeTip(is_trading_tip=True, ticker='SPY', sentiment=None, "
                "entry_or_level=None, thesis=None)\n"
                "extractors.build_extractor = lambda *args: FakeExtractor()\n",
                encoding="utf-8",
            )
            env = os.environ.copy()
            env["PYTHONPATH"] = str(root) + os.pathsep + str(ROOT)
            env["FAKE_ENTERED"], env["FAKE_RELEASE"] = str(entered), str(release)
            try:
                result = subprocess.run(
                    [sys.executable, "-c",
                     "import sys; from pathlib import Path; from trade_ideas.stocktwits import stocktwits_analysis; "
                     "assert stocktwits_analysis.start(Path(sys.argv[1]))", str(db_path)],
                    cwd=ROOT, env=env, capture_output=True, text=True, timeout=20,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                deadline = time.monotonic() + 15
                while not entered.exists() and time.monotonic() < deadline:
                    time.sleep(0.05)
                self.assertTrue(entered.exists(), stocktwits_analysis.status(db_path))
                self.assertEqual(stocktwits_analysis.status(db_path).state, "running")
                self.assertFalse(stocktwits_analysis.start(db_path))
                release.touch()
                deadline = time.monotonic() + 15
                while stocktwits_analysis.status(db_path).state == "running" and time.monotonic() < deadline:
                    time.sleep(0.05)
                state = stocktwits_analysis.status(db_path)
                self.assertEqual((state.state, state.completed, state.total, state.actionable), ("completed", 1, 1, 1))
            finally:
                release.touch()
                deadline = time.monotonic() + 20
                while stocktwits_analysis.status(db_path).state == "running" and time.monotonic() < deadline:
                    time.sleep(0.05)

    def test_stale_job_can_be_resumed_without_losing_saved_results(self):
        with tempfile.TemporaryDirectory() as directory:
            db_path = Path(directory) / "st.db"
            with closing(medallion.connect(db_path)) as db:
                stocktwits_store.ensure_schema(db)
                stocktwits_store.save_messages(
                    db, [stocktwits_store.parse_message(raw_message(i), "2026-12-01T16:00:00+00:00")
                         for i in (1, 2)]
                )
                db.execute(
                    "INSERT INTO st_message_analysis (message_id, status, is_trading_tip, model) "
                    "VALUES (1, 'classified', 1, 'ollama:test')"
                )
                db.execute(
                    "INSERT INTO st_analysis_jobs (job_id, status, started_at, heartbeat_at) "
                    "VALUES ('old', 'running', 1, 1)"
                )
                db.commit()
            self.assertEqual(stocktwits_analysis.status(db_path).state, "error")
            with patch.object(stocktwits_analysis, "_spawn"):
                self.assertTrue(stocktwits_analysis.start(db_path))
            with closing(medallion.connect(db_path)) as db:
                self.assertEqual(db.execute("SELECT status FROM st_analysis_jobs WHERE job_id = 'old'").fetchone(), ("error",))
                self.assertEqual(db.execute("SELECT message_id FROM st_analysis_queue").fetchall(), [(2,)])
                self.assertEqual(db.execute("SELECT is_trading_tip FROM st_message_analysis WHERE message_id = 1").fetchone(), (1,))

    def test_worker_survives_page_reruns_and_rejects_duplicate_starts(self):
        with tempfile.TemporaryDirectory() as directory:
            db_path = Path(directory) / "st.db"
            with closing(medallion.connect(db_path)) as db:
                stocktwits_store.ensure_schema(db)
                stocktwits_store.save_messages(
                    db,
                    [
                        stocktwits_store.parse_message(raw_message(i), "2026-12-01T16:00:00+00:00")
                        for i in range(1, 3)
                    ],
                )
            entered = threading.Event()
            release = threading.Event()
            tip = TradeTip(
                is_trading_tip=True, ticker="SPY", sentiment="bullish", entry_or_level=None, thesis=None
            )

            class BlockingExtractor:
                label = "ollama:test"

                def extract(self, _):
                    entered.set()
                    if not release.wait(10):
                        raise RuntimeError("test timed out waiting for release")
                    return tip

            try:
                with patch.object(stocktwits_store.extractors, "build_extractor", return_value=BlockingExtractor()), \
                     patch.object(stocktwits_analysis, "_spawn", side_effect=threaded_worker_process):
                    self.assertTrue(stocktwits_analysis.start(db_path))
                    self.assertTrue(entered.wait(5))
                    self.assertFalse(stocktwits_analysis.start(db_path))
                    self.assertEqual(stocktwits_analysis.status(db_path).state, "running")
                    release.set()
                    deadline = time.monotonic() + 10
                    while stocktwits_analysis.status(db_path).state == "running" and time.monotonic() < deadline:
                        time.sleep(0.01)
                state = stocktwits_analysis.status(db_path)
                self.assertEqual((state.state, state.completed, state.total, state.actionable), ("completed", 2, 2, 2))
                with closing(medallion.connect(db_path)) as db:
                    self.assertEqual(stocktwits_store.pending_analysis_count(db), 0)
                    self.assertEqual(db.execute(
                        "SELECT COUNT(*) FROM st_message_analysis WHERE inferred_ticker='SPY' AND inferred_sentiment='Bullish'"
                    ).fetchone()[0], 2)
            finally:
                release.set()

    def test_worker_reports_failures_and_leaves_messages_pending(self):
        with tempfile.TemporaryDirectory() as directory:
            db_path = Path(directory) / "st.db"
            with closing(medallion.connect(db_path)) as db:
                stocktwits_store.ensure_schema(db)
                stocktwits_store.save_messages(
                    db, [stocktwits_store.parse_message(raw_message(1), "2026-12-01T16:00:00+00:00")]
                )
            with patch.object(
                stocktwits_store.extractors, "build_extractor", side_effect=RuntimeError("Ollama unavailable")
            ), patch.object(stocktwits_analysis, "_spawn", side_effect=threaded_worker_process):
                self.assertTrue(stocktwits_analysis.start(db_path))
                deadline = time.monotonic() + 10
                while stocktwits_analysis.status(db_path).state == "running" and time.monotonic() < deadline:
                    time.sleep(0.01)
            state = stocktwits_analysis.status(db_path)
            self.assertEqual(state.state, "error")
            self.assertIn("Ollama unavailable", state.error)
            with closing(medallion.connect(db_path)) as db:
                self.assertEqual(stocktwits_store.pending_analysis_count(db), 1)


class PageTests(unittest.TestCase):
    def _seed_db(self, directory: str) -> Path:
        db_path = Path(directory) / "app.db"
        with closing(medallion.connect(db_path)) as db:
            medallion.init_schema(db)
            stocktwits_store.ensure_schema(db)
            fetched = "2026-12-01T16:00:00+00:00"
            rows = [
                stocktwits_store.parse_message(
                    raw_message(1, "alice", "$SPY bullish", "2026-12-01T15:00:00Z", sentiment="Bullish"), fetched
                ),
                stocktwits_store.parse_message(
                    raw_message(2, "bob", "$SPY bearish", "2026-12-01T16:00:00Z", sentiment="Bearish"), fetched
                ),
                stocktwits_store.parse_message(
                    raw_message(3, "carol", "$SPY neutral", "2026-11-20T15:00:00Z", sentiment=None), fetched
                ),
            ]
            stocktwits_store.save_messages(db, rows)
            db.executemany(
                "INSERT INTO st_message_analysis (message_id, status, is_trading_tip, model) "
                "VALUES (?, 'classified', ?, 'ollama:test')",
                [(1, 1), (2, 1), (3, 0)],
            )
            db.commit()
        return db_path

    def test_app_shell_runs_without_errors(self):
        with tempfile.TemporaryDirectory() as directory:
            db_path = self._seed_db(directory)
            dashboard.load.clear()
            with patch.dict(os.environ, {"DB_PATH": str(db_path)}):
                at = AppTest.from_file(str(ROOT / "app.py")).run(timeout=30)
            self.assertEqual(len(at.exception), 0, at.exception)
            # The app opens on the Market brief page.
            self.assertEqual(at.title[0].value, "🗞️ Market brief")

    def test_combined_page_disables_consolidate_without_gemini_key(self):
        with tempfile.TemporaryDirectory() as directory:
            db_path = Path(directory) / "app.db"
            with closing(medallion.connect(db_path)) as db:
                medallion.init_schema(db)
            dashboard.load.clear()
            with patch.dict(os.environ, {"DB_PATH": str(db_path)}), patch.object(
                combined_rankings.extractors, "missing_key", return_value="GEMINI_API_KEY"
            ):
                at = AppTest.from_file(str(ROOT / "trade_ideas" / "pages" / "combined" / "combined_ideas.py")).run(timeout=30)
            self.assertEqual(len(at.exception), 0, at.exception)
            self.assertTrue(any("GEMINI_API_KEY" in warning.value for warning in at.warning))
            button = next(b for b in at.button if b.label == "Consolidate with Gemini")
            self.assertTrue(button.disabled)

    def test_combined_page_filters_by_the_shared_date_window(self):
        with tempfile.TemporaryDirectory() as directory:
            db_path = Path(directory) / "app.db"
            with closing(medallion.connect(db_path)) as db:
                medallion.init_schema(db)
                stocktwits_store.ensure_schema(db)
                combined_rankings.ensure_schema(db)
                db.executemany(
                    "INSERT INTO silver_tips "
                    "(tweet_id,author,url,text,is_trading_tip,ticker,sentiment,entry_or_level,thesis,"
                    "model,processed_at,posted_at,market_date) VALUES (?,?,?,?,1,?,?,?,?,?,?,?,?)",
                    [
                        ("x1", "@alice", "https://x.com/alice/status/x1", "$OLDX long", "OLDX", "bullish",
                         "10", "breakout", "m", "2026-11-27T15:05:00+00:00", "2026-11-27T15:00:00Z", "2026-11-27"),
                        ("x2", "@bob", "https://x.com/bob/status/x2", "$NEWX long", "NEWX", "bullish",
                         "20", "pullback", "m", "2026-11-29T15:05:00+00:00", "2026-11-29T15:00:00Z", "2026-11-29"),
                    ],
                )
                db.execute(
                    "INSERT INTO x_ranking_jobs (job_id,start_date,end_date,model,status,started_at,heartbeat_at) "
                    "VALUES ('xj','2026-11-27','2026-11-29','m','completed',1,1)"
                )
                db.executemany(
                    "INSERT INTO x_ranking_queue (job_id,message_id,status,score,ticker_quote,direction_quote) "
                    "VALUES ('xj',?,'scored',?,?,?)",
                    [("x1", 90, "OLDX", "long"), ("x2", 85, "NEWX", "long")],
                )
                stocktwits_store.save_messages(
                    db,
                    [
                        stocktwits_store.parse_message(
                            raw_message(101, "carol", "$OLDST short", "2026-12-01T15:00:00Z"),
                            "2026-12-01T16:00:00+00:00",
                        ),
                        stocktwits_store.parse_message(
                            raw_message(102, "dave", "$NEWST short", "2026-12-03T15:00:00Z"),
                            "2026-12-03T16:00:00+00:00",
                        ),
                    ],
                )
                db.execute(
                    "INSERT INTO st_ranking_jobs (job_id,start_date,end_date,model,status,started_at,heartbeat_at) "
                    "VALUES ('sj','2026-12-01','2026-12-03','m','completed',1,1)"
                )
                db.executemany(
                    "INSERT INTO st_ranking_queue (job_id,message_id,status,score,ticker_quote,direction_quote) "
                    "VALUES ('sj',?,'scored',?,?,?)",
                    [(101, 88, "OLDST", "short"), (102, 82, "NEWST", "short")],
                )
                db.execute(
                    "INSERT INTO combined_ranking_jobs "
                    "(job_id,created_at,model,x_job_id,st_job_id,x_count,st_count,status,error) "
                    "VALUES ('cj','2026-12-03T17:00:00+00:00','gemini-test','xj','sj',2,2,'completed',NULL)"
                )
                db.executemany(
                    "INSERT INTO combined_ranking_items "
                    "(job_id,rank,source,message_id,score,ticker,direction,url,author,created_at,rationale) "
                    "VALUES ('cj',?,?,?,?,?,?,?,?,?,?)",
                    [
                        (1, "x", "x1", 90, "OLDX", "long", "https://x.com/alice/status/x1", "@alice",
                         "2026-11-27T15:00:00Z", "old x"),
                        (2, "x", "x2", 85, "NEWX", "long", "https://x.com/bob/status/x2", "@bob",
                         "2026-11-29T15:00:00Z", "new x"),
                        (3, "stocktwits", "101", 88, "OLDST", "short", "https://stocktwits.com/carol/message/101",
                         "carol", "2026-12-01T15:00:00Z", "old st"),
                        (4, "stocktwits", "102", 82, "NEWST", "short", "https://stocktwits.com/dave/message/102",
                         "dave", "2026-12-03T15:00:00Z", "new st"),
                    ],
                )
                db.commit()

            dashboard.load.clear()
            with patch.dict(os.environ, {"DB_PATH": str(db_path)}), patch.object(
                combined_rankings.extractors, "missing_key", return_value=None
            ), patch.object(
                combined_rankings, "list_gemini_chat_models", return_value=["gemini-2.5-pro", "gemini-2.5-flash"]
            ):
                at = AppTest.from_file(str(ROOT / "trade_ideas" / "pages" / "combined" / "combined_ideas.py"))
                # One shared window for both sources: X keeps x2 (11-29), Stocktwits keeps 101 and 102.
                at.session_state["date_window_state"] = ("Custom", date(2026, 11, 29), date(2026, 12, 3))
                at.run(timeout=30)
                self.assertEqual(len(at.exception), 0, at.exception)
                self.assertEqual((at.metric[0].value, at.metric[1].value), ("1", "2"))
                self.assertEqual(
                    at.dataframe[0].value.columns.tolist(),
                    [
                        "rank", "source", "ticker", "url", "author", "thesis", "direction",
                        "created_at", "entry", "target", "stop", "score", "evidence", "safety_flags", "rationale",
                        "moves_with",
                    ],
                )
                self.assertEqual(ticker_links.shown(at.dataframe[0].value["ticker"]), ["NEWX", "OLDST", "NEWST"])
                self.assertEqual(
                    at.dataframe[0].value["author"].tolist(),
                    ["https://x.com/bob", "https://stocktwits.com/carol", "https://stocktwits.com/dave"],
                )

                # "All time" in the shared picker removes the date filter: all 4 items and full counts.
                at.sidebar.radio[0].set_value("All time").run(timeout=30)
                self.assertEqual(len(at.exception), 0, at.exception)
                self.assertEqual((at.metric[0].value, at.metric[1].value), ("2", "2"))
                self.assertEqual(ticker_links.shown(at.dataframe[0].value["ticker"]), ["OLDX", "NEWX", "OLDST", "NEWST"])

                # Selecting a ticker in the sidebar multiselect narrows both metrics and the table.
                at.sidebar.multiselect[0].select("NEWX").run(timeout=30)
                self.assertEqual(len(at.exception), 0, at.exception)
                self.assertEqual((at.metric[0].value, at.metric[1].value), ("1", "0"))
                self.assertEqual(ticker_links.shown(at.dataframe[0].value["ticker"]), ["NEWX"])
                self.assertTrue(any("Sentiment by ticker" in h.value for h in at.subheader))

    def test_combined_page_picks_the_ranking_for_the_viewed_period(self):
        with tempfile.TemporaryDirectory() as directory:
            db_path = Path(directory) / "app.db"
            with closing(medallion.connect(db_path)) as db:
                medallion.init_schema(db)
                stocktwits_store.ensure_schema(db)
                combined_rankings.ensure_schema(db)
                db.executemany(
                    "INSERT INTO combined_ranking_jobs (job_id,created_at,model,x_job_id,st_job_id,x_count,st_count,"
                    "status,error,x_start_date,x_end_date,st_start_date,st_end_date,tickers) "
                    "VALUES (?,?,'gemini-test',NULL,NULL,1,0,'completed',NULL,?,?,?,?,NULL)",
                    [
                        ("week", "2026-12-08T17:00:00+00:00", "2026-12-02", "2026-12-08", "2026-12-02", "2026-12-08"),
                        ("day", "2026-12-08T15:00:00+00:00", "2026-12-08", "2026-12-08", "2026-12-08", "2026-12-08"),
                    ],
                )
                db.executemany(
                    "INSERT INTO combined_ranking_items (job_id,rank,source,message_id,score,ticker,direction,url,"
                    "author,created_at,rationale) VALUES (?,1,'x',?,80,?,'long','https://x.com/a/status/1','@a',?,'r')",
                    [("week", "w1", "WEEK", "2026-12-03T15:00:00Z"), ("day", "d1", "DAY", "2026-12-08T15:00:00Z")],
                )
                db.commit()
            dashboard.load.clear()
            with patch.dict(os.environ, {"DB_PATH": str(db_path)}), patch.object(
                combined_rankings.extractors, "missing_key", return_value=None
            ), patch.object(combined_rankings, "list_gemini_chat_models", return_value=["gemini-2.5-flash"]):
                at = AppTest.from_file(str(ROOT / "trade_ideas" / "pages" / "combined" / "combined_ideas.py"))
                # The older single-day ranking wins when that day is the period being viewed.
                at.session_state["date_window_state"] = ("Custom", date(2026, 12, 8), date(2026, 12, 8))
                at.run(timeout=30)
                self.assertEqual(len(at.exception), 0, at.exception)
                self.assertEqual(ticker_links.shown(at.dataframe[0].value["ticker"]), ["DAY"])
                self.assertTrue(any("newer ranking exists" in c.value for c in at.caption))

                # No ranking for this period: the latest one is shown whole, with a note, not filtered to nothing.
                at.session_state["date_window_state"] = ("Custom", date(2026, 12, 1), date(2026, 12, 1))
                at.run(timeout=30)
                self.assertEqual(len(at.exception), 0, at.exception)
                self.assertEqual(ticker_links.shown(at.dataframe[0].value["ticker"]), ["WEEK"])
                self.assertTrue(any("made for **2026-12-02 → 2026-12-08**" in i.value for i in at.info))

    def test_combined_page_chat_sends_question_renders_reply_and_clears(self):
        with tempfile.TemporaryDirectory() as directory:
            db_path = self._seed_db(directory)
            dashboard.load.clear()
            captured = {}

            def fake_chat_reply(
                path, *, message, images=None, history=None, ideas_frame=None, sentiment_summary=None, model=None, **kw
            ):
                captured["message"] = message
                captured["model"] = model
                captured["sentiment_count"] = len(sentiment_summary) if sentiment_summary is not None else 0
                return "Impact summary: **SPY** bullish ideas face downside risk.", model or "gemini-test"

            fetch_calls: list[bool] = []

            def fake_list_models(*, fetch_remote=False, **_kw):
                fetch_calls.append(bool(fetch_remote))
                if fetch_remote:
                    return ["gemini-3.5-pro", "gemini-2.5-pro", "gemini-2.5-flash"]
                return ["gemini-2.5-pro", "gemini-2.5-flash"]

            with patch.dict(os.environ, {"DB_PATH": str(db_path)}), patch.object(
                combined_rankings.extractors, "missing_key", return_value=None
            ), patch.object(
                combined_rankings, "list_gemini_chat_models", side_effect=fake_list_models
            ), patch.object(combined_rankings, "chat_reply", side_effect=fake_chat_reply):
                at = AppTest.from_file(str(ROOT / "trade_ideas" / "pages" / "combined" / "combined_ideas.py")).run(timeout=30)
                self.assertEqual(len(at.exception), 0, at.exception)
                # Initial page load must NOT trigger a blocking live network model fetch.
                self.assertEqual(fetch_calls, [False])
                refresh_btn = next(b for b in at.button if b.key == "combined_chat_refresh_models")
                refresh_btn.click().run(timeout=30)
                self.assertEqual(len(at.exception), 0, at.exception)
                self.assertIn(True, fetch_calls)
                model_box = next(box for box in at.selectbox if box.label == "Gemini chat model")
                self.assertIn("gemini-3.5-pro", model_box.options)
                model_box.select("gemini-2.5-pro").run(timeout=30)
                at.chat_input[0].set_value("What if SPY drops 10% on this fractal?").run(timeout=30)
                self.assertEqual(len(at.exception), 0, at.exception)
                self.assertEqual(captured["message"], "What if SPY drops 10% on this fractal?")
                self.assertEqual(captured["model"], "gemini-2.5-pro")
                self.assertEqual(len(at.chat_message), 2)
                self.assertTrue(any("downside risk" in m.value for m in at.chat_message[1].markdown))

                saved_id = at.session_state["combined_chat_id"]
                self.assertTrue(any(f"/chat-history?id={saved_id}" in m.value for m in at.markdown))

                clear_btn = next(b for b in at.button if b.label == "New chat")
                clear_btn.click().run(timeout=30)
                self.assertEqual(len(at.exception), 0, at.exception)
                self.assertEqual(len(at.chat_message), 0)
                # The conversation stays saved after starting a new one.
                head, messages = chat_store.load(db_path, saved_id)
                self.assertEqual(head["title"], "What if SPY drops 10% on this fractal?")
                self.assertEqual([m["role"] for m in messages], ["user", "assistant"])
                self.assertEqual(messages[1]["model"], "gemini-2.5-pro")

    def test_feed_page_renders_with_custom_date_query_params(self):
        with tempfile.TemporaryDirectory() as directory:
            db_path = self._seed_db(directory)
            dashboard.load.clear()
            with patch.dict(os.environ, {"DB_PATH": str(db_path)}), patch.object(
                stocktwits_client, "is_connected", return_value=True
            ), patch.object(
                dashboard, "trade_ideas_tab", create=True,
                side_effect=AssertionError("Stocktwits must not depend on a cached dashboard tab"),
            ):
                at = AppTest.from_file(str(ROOT / "trade_ideas" / "pages" / "stocktwits" / "feed.py"))
                at.query_params["start"] = "2026-12-01"
                at.query_params["end"] = "2026-12-01"
                at.run(timeout=30)
            self.assertEqual(len(at.exception), 0, at.exception)
            self.assertEqual(at.metric[0].value, "2")  # only the two messages on 2026-12-01
            self.assertEqual(at.query_params["start"], "2026-12-01")

    def test_bronze_filter_reviews_rejected_and_all_messages_in_date_range(self):
        with tempfile.TemporaryDirectory() as directory:
            db_path = self._seed_db(directory)
            fetched = "2026-12-01T16:00:00+00:00"
            with closing(medallion.connect(db_path)) as db:
                stocktwits_store.save_messages(
                    db,
                    [
                        stocktwits_store.parse_message(raw_message(4, "pending"), fetched),
                        stocktwits_store.parse_message(raw_message(5, "failed"), fetched),
                        stocktwits_store.parse_message(
                            raw_message(6, "outside", created_at="2026-11-01T15:00:00Z"), fetched
                        ),
                    ],
                )
                db.executemany(
                    "INSERT INTO st_message_analysis (message_id, status, is_trading_tip, model, error) "
                    "VALUES (?, ?, ?, 'ollama:test', ?)",
                    [(5, "error", None, "invalid response"), (6, "classified", 0, None)],
                )
                db.commit()
            dashboard.load.clear()
            with patch.dict(os.environ, {"DB_PATH": str(db_path)}), patch.object(
                stocktwits_client, "is_connected", return_value=True
            ):
                at = AppTest.from_file(str(ROOT / "trade_ideas" / "pages" / "stocktwits" / "feed.py"))
                at.query_params["start"] = "2026-11-20"
                at.query_params["end"] = "2026-12-01"
                at.run(timeout=30)
                self.assertEqual(len(at.exception), 0, at.exception)
                rejected = next(table.value for table in at.dataframe if "classification" in table.value.columns)
                self.assertEqual(rejected.username.tolist(), ["https://stocktwits.com/carol"])
                self.assertEqual(rejected.classification.tolist(), ["Rejected"])
                next(box for box in at.selectbox if box.label == "Bronze classification").select("All posts")
                at.run(timeout=30)
                self.assertEqual(len(at.exception), 0, at.exception)
                all_messages = next(table.value for table in at.dataframe if "classification" in table.value.columns)
                self.assertEqual(
                    set(all_messages.username),
                    {f"https://stocktwits.com/{u}" for u in ("alice", "bob", "carol", "pending", "failed")},
                )
                statuses = dict(zip(all_messages.username, all_messages.classification))
                self.assertEqual(statuses["https://stocktwits.com/pending"], "Unclassified")
                self.assertEqual(statuses["https://stocktwits.com/failed"], "Error")
                self.assertEqual(statuses["https://stocktwits.com/alice"], "Actionable")
                self.assertEqual(statuses["https://stocktwits.com/carol"], "Rejected")
                self.assertEqual(
                    all_messages.loc[all_messages.username == "https://stocktwits.com/failed", "analysis_error"].iloc[0],
                    "invalid response",
                )

    def test_top_ideas_limit_is_adjustable(self):
        with tempfile.TemporaryDirectory() as directory:
            db_path = self._seed_db(directory)
            with closing(medallion.connect(db_path)) as db:
                stocktwits_store.save_messages(
                    db, [stocktwits_store.parse_message(raw_message(i, body=f"trade {i}"), "2026-12-01T16:00:00+00:00")
                         for i in range(10, 65)]
                )
                db.execute(
                    "INSERT INTO st_ranking_jobs (job_id,start_date,end_date,model,status,started_at,heartbeat_at) "
                    "VALUES ('test','2026-12-01','2026-12-01','local','completed',?,?)",
                    (time.time(), time.time()),
                )
                db.executemany(
                    "INSERT INTO st_ranking_queue (job_id,message_id,status,score) VALUES ('test',?,'scored',?)",
                    [(i, i) for i in range(10, 65)],
                )
                db.commit()
            dashboard.load.clear()
            with patch.dict(os.environ, {"DB_PATH": str(db_path)}), patch.object(
                stocktwits_client, "is_connected", return_value=True
            ):
                at = AppTest.from_file(str(ROOT / "trade_ideas" / "pages" / "stocktwits" / "feed.py"))
                at.query_params["start"] = "2026-12-01"
                at.query_params["end"] = "2026-12-01"
                at.run(timeout=30)
                self.assertEqual(len(at.exception), 0, at.exception)
                ranked = next(table.value for table in at.dataframe if "score" in table.value.columns)
                self.assertEqual(ranked.score.tolist(), list(range(64, 54, -1)))
                self.assertTrue((ranked.entry == "Not extracted").all())
                slider = next(s for s in at.slider if s.label == "Number of ideas")
                self.assertEqual((slider.min, slider.max, slider.value), (1, 50, 10))
                slider.set_value(50).run(timeout=30)
                self.assertEqual(len(at.exception), 0, at.exception)
                ranked = next(table.value for table in at.dataframe if "score" in table.value.columns)
                self.assertEqual(ranked.score.tolist(), list(range(64, 14, -1)))
                next(s for s in at.slider if s.label == "Number of ideas").set_value(1).run(timeout=30)
                ranked = next(table.value for table in at.dataframe if "score" in table.value.columns)
                self.assertEqual(ranked.score.tolist(), [64])

    def test_feed_classifies_all_pending_after_button_click(self):
        with tempfile.TemporaryDirectory() as directory:
            db_path = self._seed_db(directory)
            with closing(medallion.connect(db_path)) as db:
                db.execute("DELETE FROM st_message_analysis")
                db.commit()
            dashboard.load.clear()
            with patch.dict(os.environ, {"DB_PATH": str(db_path)}), patch.object(
                stocktwits_client, "is_connected", return_value=True
            ), patch.object(
                stocktwits_analysis, "start", return_value=True,
            ) as classify:
                at = AppTest.from_file(str(ROOT / "trade_ideas" / "pages" / "stocktwits" / "feed.py")).run(timeout=30)
                self.assertEqual(len(at.exception), 0, at.exception)
                button = next(button for button in at.button if button.label.startswith("Classify all"))
                button.click().run(timeout=30)
            self.assertEqual(len(at.exception), 0, at.exception)
            classify.assert_called_once_with(db_path)

    def test_finished_classification_triggers_one_full_page_refresh(self):
        with tempfile.TemporaryDirectory() as directory:
            db_path = self._seed_db(directory)
            dashboard.load.clear()
            real_status = stocktwits_analysis.status
            with patch.dict(os.environ, {"DB_PATH": str(db_path)}), patch.object(
                stocktwits_client, "is_connected", return_value=True
            ), patch.object(stocktwits_analysis, "status", side_effect=real_status) as status:
                at = AppTest.from_file(str(ROOT / "trade_ideas" / "pages" / "stocktwits" / "feed.py"))
                at.session_state["st_analysis_status"] = stocktwits_analysis.AnalysisStatus(state="running", total=2)
                at.query_params["start"] = "2026-12-01"
                at.query_params["end"] = "2026-12-01"
                at.run(timeout=30)
                self.assertEqual(len(at.exception), 0, at.exception)
                self.assertEqual(status.call_count, 2)  # the rerun happened exactly once
                self.assertNotEqual(at.session_state["st_analysis_status"].state, "running")

    def test_classification_continues_after_switching_pages(self):
        with tempfile.TemporaryDirectory() as directory:
            db_path = self._seed_db(directory)
            with closing(medallion.connect(db_path)) as db:
                db.execute("DELETE FROM st_message_analysis")
                db.commit()
            entered = threading.Event()
            release = threading.Event()

            class BlockingExtractor:
                label = "ollama:test"

                def extract(self, _):
                    entered.set()
                    if not release.wait(10):
                        raise RuntimeError("test timed out waiting for release")
                    return TradeTip(
                        is_trading_tip=True, ticker="SPY", sentiment=None, entry_or_level=None, thesis=None
                    )

            dashboard.load.clear()
            try:
                with patch.dict(os.environ, {"DB_PATH": str(db_path)}), patch.object(
                    stocktwits_client, "is_connected", return_value=True
                ) as connected, patch.object(
                    stocktwits_store.extractors, "build_extractor", return_value=BlockingExtractor()
                ), patch.object(stocktwits_analysis, "_spawn", side_effect=threaded_worker_process):
                    at = AppTest.from_file(str(ROOT / "app.py")).run(timeout=30)
                    open_page(at, "trade_ideas/pages/stocktwits/feed.py").run(timeout=30)
                    self.assertEqual(len(at.exception), 0, at.exception)
                    next(button for button in at.button if button.label.startswith("Classify all")).click()
                    at.run(timeout=30)
                    self.assertTrue(entered.wait(5))
                    connected.return_value = False
                    at.switch_page("trade_ideas/pages/stocktwits/connection.py").run(timeout=30)
                    self.assertEqual(len(at.exception), 0, at.exception)
                    self.assertEqual(stocktwits_analysis.status(db_path).state, "running")
                    release.set()
                    deadline = time.monotonic() + 10
                    while stocktwits_analysis.status(db_path).state == "running" and time.monotonic() < deadline:
                        time.sleep(0.01)
                    connected.return_value = True
                    open_page(at, "trade_ideas/pages/stocktwits/feed.py").run(timeout=30)
                    self.assertEqual(len(at.exception), 0, at.exception)
                    self.assertEqual(stocktwits_analysis.status(db_path).state, "completed")
                    with closing(medallion.connect(db_path)) as db:
                        self.assertEqual(stocktwits_store.pending_analysis_count(db), 0)
            finally:
                release.set()

    def test_shared_feed_module_imports_cleanly_in_any_order(self):
        # The live app imports dashboard -> feed_ui first; a module-level cycle once left
        # trade_ideas_ui holding a half-initialised feed_ui (tests import in a different order).
        ui, page = "trade_ideas.ui", "trade_ideas.pages.x"
        for order in (f"{ui}.feed_ui, {page}.dashboard, {ui}.trade_ideas_ui",
                      f"{page}.dashboard, {ui}.feed_ui, {ui}.trade_ideas_ui", f"{ui}.trade_ideas_ui"):
            with self.subTest(order=order):
                result = subprocess.run(
                    [sys.executable, "-c", f"import {order}; import trade_ideas.ui.trade_ideas_ui as t; t.feed_ui.profile_links"],
                    cwd=ROOT, capture_output=True, text=True, timeout=120,
                )
                self.assertEqual(result.returncode, 0, result.stderr[-2000:])

    def test_x_and_stocktwits_pages_share_the_same_layout(self):
        with tempfile.TemporaryDirectory() as directory:
            db_path = self._seed_db(directory)
            dashboard.load.clear()
            with patch.dict(os.environ, {"DB_PATH": str(db_path)}), patch.object(
                stocktwits_client, "is_connected", return_value=True
            ):
                at = AppTest.from_file(str(ROOT / "app.py")).run(timeout=30)
                open_page(at, "trade_ideas/pages/x/dashboard.py").run(timeout=30)
                x_metrics = [m.label for m in at.metric]
                x_tabs = [t.label for t in at.tabs]
                x_buttons = [b.label for b in at.button if "sync" in b.key or "refresh_prices" in b.key]
                x_selects = [s.label for s in at.selectbox]
                open_page(at, "trade_ideas/pages/stocktwits/feed.py").run(timeout=30)
                self.assertEqual(len(at.exception), 0, at.exception)
                st_metrics = [m.label for m in at.metric]
                st_tabs = [t.label for t in at.tabs]
                st_buttons = [b.label for b in at.button if "sync" in b.key or "refresh_prices" in b.key]
                st_selects = [s.label for s in at.selectbox]
        self.assertEqual(x_metrics, ["🥉 Raw posts", "🥈 Analyzed", "💡 Trading tips", "Bullish", "Bearish"])
        self.assertEqual(st_metrics, x_metrics)
        views = set(FEED_VIEWS.values()) | {"TradingView"}  # the Feed page's own X / Stocktwits / TradingView tabs
        self.assertEqual([t for t in st_tabs if t not in views], [t for t in x_tabs if t not in views])
        self.assertEqual([t for t in x_tabs if t not in views][-2:], ["💲 Prices", "⚙️ Runs"])
        self.assertEqual(st_buttons, x_buttons)
        self.assertEqual(st_selects, x_selects)

    def test_date_window_is_shared_by_x_stocktwits_and_combined_pages(self):
        with tempfile.TemporaryDirectory() as directory:
            db_path = self._seed_db(directory)
            dashboard.load.clear()
            with patch.dict(os.environ, {"DB_PATH": str(db_path)}), patch.object(
                stocktwits_client, "is_connected", return_value=True
            ):
                at = AppTest.from_file(str(ROOT / "app.py")).run(timeout=30)
                self.assertEqual(len(at.exception), 0, at.exception)
                # The app opens on Market brief, which has no date panel: start from Combined ideas.
                at.switch_page("trade_ideas/pages/combined/combined_ideas.py").run(timeout=30)
                at.sidebar.radio[0].set_value("Last 30 days").run(timeout=30)
                for page in ("trade_ideas/pages/stocktwits/feed.py", "trade_ideas/pages/combined/combined_ideas.py", "trade_ideas/pages/x/dashboard.py"):
                    with self.subTest(page=page):
                        open_page(at, page).run(timeout=30)
                        self.assertEqual(len(at.exception), 0, at.exception)
                        radios = [r for r in at.sidebar.radio if r.label == "Period"]
                        self.assertEqual(len(radios), 1)
                        self.assertEqual(radios[0].value, "Last 30 days")
                next(d for d in at.sidebar.date_input if d.label == "Created from").set_value(date(2026, 11, 1))
                at.run(timeout=30)
                open_page(at, "trade_ideas/pages/stocktwits/feed.py").run(timeout=30)
                self.assertEqual(next(r for r in at.sidebar.radio if r.label == "Period").value, "Custom")
                self.assertEqual(
                    next(d for d in at.sidebar.date_input if d.label == "Created from").value, date(2026, 11, 1)
                )
                # A new browser session reopens with the saved choice (the pipeline reads the same one).
                fresh = AppTest.from_file(str(ROOT / "app.py")).run(timeout=30)
                fresh.switch_page("trade_ideas/pages/combined/combined_ideas.py").run(timeout=30)
                self.assertEqual(next(r for r in fresh.sidebar.radio if r.label == "Period").value, "Custom")
                self.assertEqual(
                    next(d for d in fresh.sidebar.date_input if d.label == "Created from").value, date(2026, 11, 1)
                )

    def test_pulse_page_handles_missing_bull_pct_price_and_post_username(self):
        pulse_payload = {
            "symbol": "SPY",
            "title": "SPDR S&P 500",
            "exchange": "NYSE",
            "price": None,
            "change": None,
            "sentiment": {"label": "neutral", "bull_pct": None, "delta": None},
            "message_volume": {"label": "normal", "score": 50},
            "watchers": {"count": None},
            "volume": [{"timeframe": "1D", "value": 100}],  # missing normalized_value/change/label
        }
        top_posts = {
            "messages": [
                {"id": 99, "body": "nice", "created_at": "2026-12-01T15:00:00Z", "likes": 3, "user": {}},
                {"id": 100, "body": "great", "created_at": "2026-12-01T15:05:00Z", "likes": 5, "user": {"username": "alice"}},
            ]
        }

        def fake_call(tool, **kwargs):
            if tool == "get_symbol_pulse":
                return pulse_payload
            if tool == "get_symbol_messages":
                return top_posts
            raise AssertionError(tool)

        with tempfile.TemporaryDirectory() as directory:
            db_path = self._seed_db(directory)
            dashboard.load.clear()
            with patch.dict(os.environ, {"DB_PATH": str(db_path)}), patch.object(
                stocktwits_client, "is_connected", return_value=True
            ), patch.object(stocktwits_client, "call", side_effect=fake_call):
                at = AppTest.from_file(str(ROOT / "trade_ideas" / "pages" / "stocktwits" / "pulse.py")).run(timeout=30)
            self.assertEqual(len(at.exception), 0, at.exception)
            self.assertEqual(at.metric[0].value, "n/a")  # price
            self.assertEqual(at.metric[3].value, "n/a")  # bull_pct=None
            # Last dataframe is public posts: missing username produces None/NaN URL, not .../None/message/99
            public_df = at.dataframe[-1].value
            self.assertEqual(public_df.iloc[0]["url"], "https://stocktwits.com/alice/message/100")
            self.assertTrue(pd.isna(public_df.iloc[1]["url"]))

    def test_connection_page_caches_whoami_across_reruns(self):
        calls = []

        def fake_whoami(*, login=stocktwits_client.UNATTENDED):
            calls.append(login)
            return {"username": "trader", "following": 42, "followers": 7}

        with patch.object(stocktwits_client, "is_connected", return_value=True), patch.object(
            stocktwits_client, "whoami", side_effect=fake_whoami
        ), patch("trade_ideas.core.admin_ops.get_stocktwits_schedule", return_value={"exists": False}):
            at = AppTest.from_file(str(ROOT / "trade_ideas" / "pages" / "stocktwits" / "connection.py"))
            at.run(timeout=30)
            at.run(timeout=30)
        self.assertEqual(len(at.exception), 0, at.exception)
        # Only a check: an expired sign-in must not start a hidden Chrome renewal that blocks the page.
        self.assertEqual(calls, [stocktwits_client.CHECK_ONLY])


if __name__ == "__main__":
    unittest.main()


class LatestReviewAcrossJobsTests(unittest.TestCase):
    """A longer period counts every reviewed post, not just the ones in the newest review run."""

    def test_counts_span_review_runs_and_use_each_posts_latest_review(self):
        import tempfile
        from contextlib import closing

        from trade_ideas.core import medallion
        from trade_ideas.stocktwits import stocktwits_rankings as rankings

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "t.db"
            with closing(medallion.connect(path)) as db:
                medallion.init_schema(db)
                for tid, day in (("a", "2026-12-07"), ("b", "2026-12-08"), ("c", "2026-12-09")):
                    db.execute("INSERT INTO silver_tips (tweet_id, author, url, text, is_trading_tip, ticker, model, "
                               "processed_at, market_date) VALUES (?, '@x', 'u', 't', 1, ?, 'm', 'now', ?)",
                               (tid, tid.upper(), day))
                for job, started, rows in (("old", 1.0, (("a", 30), ("b", 50))), ("new", 2.0, (("b", 70), ("c", 90)))):
                    db.execute("INSERT INTO x_ranking_jobs (job_id, start_date, end_date, model, review_version, status, "
                               "started_at, heartbeat_at) VALUES (?, 'd', 'd', 'm', ?, 'completed', ?, ?)",
                               (job, rankings.REVIEW_VERSION, started, started))
                    db.executemany("INSERT INTO x_ranking_queue (job_id, message_id, status, score) VALUES (?, ?, 'scored', ?)",
                                   [(job, mid, score) for mid, score in rows])
                db.commit()
            self.assertEqual(rankings.scored_count(path, source="x", start_date="2026-12-09", end_date="2026-12-09"), 1)
            self.assertEqual(rankings.scored_count(path, source="x", start_date="2026-12-07", end_date="2026-12-09"), 3)
            ideas = rankings.top_ideas(path, source="x", limit=10, start_date="2026-12-07", end_date="2026-12-09")
            self.assertEqual([(i["message_id"], i["score"]) for i in ideas], [("c", 90), ("b", 70), ("a", 30)])
            self.assertEqual(rankings.available_tickers(path, source="x", start_date="2026-12-07", end_date="2026-12-08"),
                             ["A", "B"])
