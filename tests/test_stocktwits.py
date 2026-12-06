import asyncio
import json
import os
import sqlite3
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from mcp import MCPError
from streamlit.testing.v1 import AppTest

import dashboard
import medallion
import stocktwits_client
import stocktwits_store
import stocktwits_ui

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

    def test_gold_views_match_the_x_scraper_shape(self):
        fetched = "2026-12-01T16:00:00+00:00"
        rows = [
            stocktwits_store.parse_message(raw_message(1, "alice", sentiment="Bullish"), fetched),
            stocktwits_store.parse_message(raw_message(2, "bob", sentiment="Bearish"), fetched),
            stocktwits_store.parse_message(raw_message(3, "bob", sentiment="Bullish"), fetched),
            stocktwits_store.parse_message(raw_message(4, "bob", body="hello", symbols=[]), fetched),
        ]
        stocktwits_store.save_messages(self.db, rows)
        symbol = self.db.execute(
            "SELECT ticker, tips, authors, bullish, bearish, net_sentiment FROM gold_st_symbol_daily"
        ).fetchall()
        self.assertEqual(symbol, [("SPY", 3, 2, 2, 1, 0.33)])
        author = self.db.execute(
            "SELECT author, posts_analyzed, tips, bullish, bearish FROM gold_st_author_daily ORDER BY author"
        ).fetchall()
        self.assertEqual(author, [("alice", 1, 1, 1, 0), ("bob", 3, 2, 1, 1)])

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
        cols = [c[1] for c in legacy.execute("PRAGMA table_info(gold_st_author_daily)")]
        self.assertIn("bullish", cols)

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
        with patch.object(stocktwits_client, "is_connected", return_value=False):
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

    def test_file_token_storage_persists_atomically(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "oauth.json"
            storage = stocktwits_client.FileTokenStorage(path)
            storage._save("tokens", {"access_token": "secret"})
            self.assertEqual(storage.load(), {"tokens": {"access_token": "secret"}})
            self.assertEqual([p.name for p in Path(directory).iterdir()], ["oauth.json"])


class UiHelperTests(unittest.TestCase):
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
        return db_path

    def test_app_shell_runs_without_errors(self):
        with tempfile.TemporaryDirectory() as directory:
            db_path = self._seed_db(directory)
            dashboard.load.clear()
            with patch.dict(os.environ, {"DB_PATH": str(db_path)}):
                at = AppTest.from_file(str(ROOT / "app.py")).run(timeout=30)
            self.assertEqual(len(at.exception), 0, at.exception)

    def test_feed_page_renders_with_custom_date_query_params(self):
        with tempfile.TemporaryDirectory() as directory:
            db_path = self._seed_db(directory)
            dashboard.load.clear()
            with patch.dict(os.environ, {"DB_PATH": str(db_path)}), patch.object(
                stocktwits_client, "is_connected", return_value=True
            ):
                at = AppTest.from_file(str(ROOT / "stocktwits_pages" / "feed.py"))
                at.query_params["start"] = "2026-12-01"
                at.query_params["end"] = "2026-12-01"
                at.run(timeout=30)
            self.assertEqual(len(at.exception), 0, at.exception)
            self.assertEqual(at.metric[0].value, "2")  # only the two messages on 2026-12-01
            self.assertEqual(at.query_params["start"], "2026-12-01")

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
                at = AppTest.from_file(str(ROOT / "stocktwits_pages" / "pulse.py")).run(timeout=30)
            self.assertEqual(len(at.exception), 0, at.exception)
            self.assertEqual(at.metric[0].value, "n/a")  # price
            self.assertEqual(at.metric[3].value, "n/a")  # bull_pct=None
            # Last dataframe is public posts: missing username produces None/NaN URL, not .../None/message/99
            public_df = at.dataframe[-1].value
            self.assertEqual(public_df.iloc[0]["url"], "https://stocktwits.com/alice/message/100")
            self.assertTrue(pd.isna(public_df.iloc[1]["url"]))

    def test_connection_page_caches_whoami_across_reruns(self):
        calls = []

        def fake_whoami():
            calls.append(1)
            return {"username": "trader", "following": 42, "followers": 7}

        with patch.object(stocktwits_client, "is_connected", return_value=True), patch.object(
            stocktwits_client, "whoami", side_effect=fake_whoami
        ):
            at = AppTest.from_file(str(ROOT / "stocktwits_pages" / "connection.py"))
            at.run(timeout=30)
            at.run(timeout=30)
        self.assertEqual(len(at.exception), 0, at.exception)
        self.assertEqual(len(calls), 1)


if __name__ == "__main__":
    unittest.main()
