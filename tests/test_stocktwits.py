import asyncio
import json
import sqlite3
import unittest
from unittest.mock import patch

from mcp import MCPError

import stocktwits_client
import stocktwits_store
import stocktwits_ui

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
            "SELECT author, posts_analyzed, tips FROM gold_st_author_daily ORDER BY author"
        ).fetchall()
        self.assertEqual(author, [("alice", 1, 1), ("bob", 3, 2)])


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

    def test_failure_keeps_pages_already_fetched_and_logs_partial(self):
        result = self.sync(FakeSession(self.messages, fail_after=2))
        self.assertEqual((result.pages, result.messages_added), (2, 4))
        self.assertIn("boom", result.warning)
        self.assertEqual(self.db.execute("SELECT status FROM st_syncs").fetchone()[0], "partial")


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


if __name__ == "__main__":
    unittest.main()
