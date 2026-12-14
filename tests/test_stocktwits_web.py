from __future__ import annotations

import sqlite3
import time
import unittest
from datetime import datetime, timezone
from unittest.mock import patch

from tests.test_stocktwits import FakeSession, patched_run, raw_message
from trade_ideas.stocktwits import stocktwits_client
from trade_ideas.stocktwits import stocktwits_store
from trade_ideas.stocktwits import stocktwits_web


def web_message(message_id, username="alice", created_at="2026-12-10T15:00:00Z", **extra):
    """A message as the website's API v2 returns it."""
    return {
        "id": message_id, "body": "$SPY up &amp; away", "created_at": created_at,
        "user": {"id": 7, "username": username, "name": username.title(), "avatar_url": "a.png", "followers": 10},
        "symbols": [{"id": 1, "symbol": "SPY", "title": "SPDR"}, {"id": 2, "symbol": "QQQ"}],
        "entities": {"sentiment": {"basic": "Bullish"}, "chart": {"large": "chart.webp"}},
        "likes": {"total": 4, "user_ids": [1, 2]}, "conversation": {"replies": 2},
        "reshares": {"reshared_count": 1}, "source": {"id": 1, "title": "StockTwits Web"},
        "links": [{"url": "https://example.com/x"}], "tokenized_body": [], **extra,
    }


class FakeSite:
    """Serves user streams 2 messages a page by `max`, and records requested URLs."""

    def __init__(self, streams, statuses=None):
        self.streams = {u: sorted(ms, key=lambda m: m["id"], reverse=True) for u, ms in streams.items()}
        self.statuses = statuses or {}
        self.urls = []

    def __call__(self, url):
        self.urls.append(url)
        username = url.split("/user/")[1].split(".json")[0]
        if username in self.statuses:
            return self.statuses[username], None
        messages = self.streams.get(username)
        if messages is None:
            return 404, {"errors": [{"message": "User not found"}]}
        cap = int(url.split("max=")[1]) if "max=" in url else None
        below = [m for m in messages if cap is None or m["id"] < cap]
        page = below[:2]
        more = len(below) > 2
        return 200, {"messages": page, "cursor": {"more": more, "max": page[-1]["id"] if page else None}}


class ConversionTests(unittest.TestCase):
    def test_website_message_becomes_an_mcp_feed_message(self):
        shaped = stocktwits_web.to_mcp_shape(web_message(5))
        self.assertEqual(shaped["symbols"], ["SPY", "QQQ"])
        self.assertEqual((shaped["sentiment"], shaped["likes"], shaped["replies"], shaped["reshares"]),
                         ("Bullish", 4, 2, 1))
        self.assertEqual(shaped["user"], {"id": 7, "username": "alice", "name": "Alice", "avatar_url": "a.png"})
        row = stocktwits_store.parse_message(shaped, "2026-12-10T16:00:00Z")
        self.assertEqual((row["message_id"], row["username"], row["body"]), (5, "alice", "$SPY up & away"))
        self.assertEqual((row["image_url"], row["link_url"]), ("chart.webp", "https://example.com/x"))
        self.assertEqual(row["url"], "https://stocktwits.com/alice/message/5")

    def test_missing_fields_and_no_sentiment(self):
        self.assertIsNone(stocktwits_web.to_mcp_shape({"id": 1, "created_at": "x", "user": {}}))
        bare = stocktwits_web.to_mcp_shape({"id": 2, "body": "hi", "created_at": "2026-12-10T15:00:00Z",
                                            "user": {"username": "bob"}, "entities": {"sentiment": None}})
        self.assertNotIn("sentiment", bare)
        self.assertEqual(bare["symbols"], [])


class FetchTests(unittest.TestCase):
    def run_fetch(self, site, who, **kwargs):
        pages = []
        options = {"cutoff": None, "max_pages": 5, "deadline": time.monotonic() + 60}
        report = stocktwits_web.fetch(site, who, on_page=pages.append, pause=lambda _s: None, **{**options, **kwargs})
        return report, [m["id"] for page in pages for m in page]

    def test_reads_newer_posts_until_the_newest_stored_one(self):
        site = FakeSite({"alice": [web_message(i) for i in range(1, 8)], "bob": [web_message(20, "bob")]})
        report, ids = self.run_fetch(site, [("alice", 3), ("bob", 0)])
        self.assertEqual(sorted(ids), [4, 5, 6, 7, 20])
        self.assertEqual(report, {"authors": 2, "missing": 0, "failed": 0, "stopped": None})
        # 7,6 then 5,4, then 3,2 shows the stored post was reached; no 4th request.
        self.assertEqual(len([u for u in site.urls if "/alice." in u]), 3)

    def test_page_cap_cutoff_missing_and_rate_limit(self):
        site = FakeSite({"alice": [web_message(i) for i in range(1, 8)]})
        _, ids = self.run_fetch(site, [("alice", 0)], max_pages=2)
        self.assertEqual(sorted(ids), [4, 5, 6, 7])
        old = FakeSite({"alice": [web_message(1, created_at="2020-01-01T00:00:00Z"), web_message(2)]})
        _, ids = self.run_fetch(old, [("alice", 0)], cutoff=datetime(2026, 1, 1, tzinfo=timezone.utc))
        self.assertEqual(sorted(ids), [1, 2])  # the page is kept, but no older page is read
        report, _ = self.run_fetch(FakeSite({"alice": [web_message(1)]}), [("gone", 0), ("alice", 0)])
        self.assertEqual((report["missing"], report["authors"]), (1, 1))
        limited = FakeSite({"alice": [web_message(1)]}, statuses={"bob": 429})
        report, ids = self.run_fetch(limited, [("alice", 0), ("bob", 0), ("carol", 0)])
        self.assertIn("rate limit after 1 of 3", report["stopped"])
        self.assertEqual(ids, [1])

    def test_deadline_and_everything_refused(self):
        report, ids = self.run_fetch(FakeSite({"alice": [web_message(1)]}), [("alice", 0)], deadline=0.0)
        self.assertIn("time budget", report["stopped"])
        self.assertEqual(ids, [])
        with self.assertRaises(stocktwits_web.WebSyncError):
            self.run_fetch(FakeSite({}, statuses={"a": 403, "b": 403}), [("a", 0), ("b", 0)])


class FallbackSyncTests(unittest.TestCase):
    CFG = {"lookback_days": 36500, "max_pages": 50, "time_budget_s": 60, "max_price_symbols": 0,
           "web_fallback": True, "web_fallback_days": 36500, "web_fallback_pages": 3}

    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        stocktwits_store.ensure_schema(self.db)
        stocktwits_store.save_messages(self.db, [stocktwits_store.parse_message(raw_message(10), "2026-12-01T16:00:00Z")])
        self.site = FakeSite({"alice": [web_message(i) for i in (10, 11, 12)]})

    def tearDown(self):
        self.db.close()

    def sync(self, run, cfg=None, direction="new", site=None):
        web_run = (lambda work: work(site or self.site))
        with patch.object(stocktwits_client, "run", run), \
                patch.object(stocktwits_web, "run", web_run), \
                patch.object(stocktwits_store.settings, "stocktwits", return_value={**self.CFG, **(cfg or {})}):
            return stocktwits_store.sync_following(self.db, direction=direction)

    @staticmethod
    def expired(_work, **_kw):
        raise stocktwits_client.NotConnectedError("Stocktwits sign-in expired: Google is asking you to sign in again.")

    def test_expired_sign_in_reads_the_website_instead(self):
        result = self.sync(self.expired)
        self.assertEqual(result.messages_added, 2)
        self.assertIn("Google is asking you to sign in again", result.warning)
        self.assertIn("public profiles of 1 of 1 authors", result.warning)
        status, error = self.db.execute("SELECT status, error FROM st_syncs").fetchone()
        self.assertEqual(status, "partial")
        self.assertIn("fix the sign-in", error)
        raw = self.db.execute("SELECT raw FROM st_messages WHERE message_id = 12").fetchone()[0]
        self.assertIn('"via":"website"', raw)

    def test_a_feed_call_that_fails_before_the_first_page_also_falls_back(self):
        with patched_run(FakeSession([raw_message(11)], fail_after=0)), \
                patch.object(stocktwits_web, "run", lambda work: work(self.site)), \
                patch.object(stocktwits_store.settings, "stocktwits", return_value=self.CFG):
            result = stocktwits_store.sync_following(self.db, direction="new")
        self.assertEqual(result.messages_added, 2)
        self.assertIn("boom", result.warning)

    def test_no_fallback_when_disabled_for_older_or_when_the_website_fails_too(self):
        with self.assertRaisesRegex(stocktwits_client.StocktwitsError, "Google"):
            self.sync(self.expired, cfg={"web_fallback": False})
        with self.assertRaisesRegex(stocktwits_client.StocktwitsError, "Google"):
            self.sync(self.expired, direction="older")
        refused = FakeSite({}, statuses={"alice": 403})
        with self.assertRaisesRegex(stocktwits_client.StocktwitsError, "also failed: Stocktwits refused"):
            self.sync(self.expired, site=refused)
        statuses = [r[0] for r in self.db.execute("SELECT status FROM st_syncs ORDER BY sync_id")]
        self.assertEqual(statuses, ["error", "error", "error"])


if __name__ == "__main__":
    unittest.main()
