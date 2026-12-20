"""Building or fading on Stocktwits: watchers and message volume for Signal lab's attention tab."""

from __future__ import annotations

import asyncio
import contextlib
import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from trade_ideas.combined import market_brief
from trade_ideas.core import medallion
from trade_ideas.stocktwits import attention_trends
from trade_ideas.stocktwits import stocktwits_client

CFG = dict(attention_trends.DEFAULTS)
NOW = datetime(2026, 12, 14, 15, 0, tzinfo=timezone.utc)  # Monday 10 AM New York


def series(values, last_day=datetime(2026, 12, 14)):
    """Daily buckets ending on last_day (stamped 23:59:59 New York, so last_day itself isn't over at NOW)."""
    days = [last_day - timedelta(days=len(values) - 1 - i) for i in range(len(values))]
    return [{"time": d.strftime("%Y-%m-%dT23:59:59-05:00"), "value": v} for d, v in zip(days, values)]


class FakeSession:
    def __init__(self, fail=()):
        self.calls, self.fail = [], set(fail)

    async def call(self, tool, **args):
        self.calls.append((tool, args["symbol"]))
        if args["symbol"] in self.fail:
            raise stocktwits_client.StocktwitsError("symbol not found")
        if tool == "get_symbol":
            return {"symbol": args["symbol"], "watchlist_count": 1000}
        if tool == "get_message_volume_history":
            return {"series": series([40] * 25)}
        raise AssertionError(tool)


class TrendTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "trends.db"

    def test_chatter_uses_closed_days_only(self):
        values = [30] * 20 + [50] * 5 + [99]  # the 99 is today's unfinished day
        now, before, label = attention_trends.chatter_trend(series(values), NOW, CFG)
        self.assertEqual((now, before, label), (50.0, 30.0, "building"))
        self.assertEqual(attention_trends.chatter_trend(series([50] * 20 + [35] * 5 + [0]), NOW, CFG)[2], "fading")
        self.assertEqual(attention_trends.chatter_trend(series([40] * 20 + [45] * 5 + [0]), NOW, CFG)[2], "steady")
        self.assertEqual(attention_trends.chatter_trend(series([40] * 6), NOW, CFG)[2], "unknown")
        self.assertEqual(attention_trends.chatter_trend(None, NOW, CFG)[2], "unknown")

    def test_fetch_reads_watchers_and_volume_and_skips_failures(self):
        session = FakeSession(fail={"BAD"})
        rows = attention_trends.fetch(["mu", "BAD", "MU", "NVDA"], run=lambda w: asyncio.run(w(session)),
                                      cfg={**CFG, "trend_symbols": 3})
        self.assertEqual([r["symbol"] for r in rows], ["MU", "NVDA"])  # upper-cased, de-duplicated, BAD dropped
        self.assertEqual(rows[0]["watchers"], 1000)
        self.assertEqual(len(rows[0]["volume"]), 25)
        self.assertEqual([c for c in session.calls if c[1] == "MU"],
                         [("get_symbol", "MU"), ("get_message_volume_history", "MU")])

    def test_watcher_trend_from_earlier_checks_and_brief_trending_lists(self):
        # A brief from a week ago saw MU with 1,000 watchers (and NVDA, not checked here).
        with contextlib.closing(medallion.connect(self.path)) as db:
            market_brief.ensure_schema(db)
            db.execute("INSERT INTO market_briefs(at, status, trigger, snapshot) VALUES (?, 'ok', 'auto', ?)",
                       ((NOW - timedelta(days=7)).isoformat(), json.dumps(
                           {"trending": [{"symbol": "MU", "watchers": 1000}, {"symbol": "NVDA", "watchers": 5}]})))
            db.commit()
        attention_trends.save(self.path, [{"symbol": "MU", "watchers": 1010, "volume": None}], NOW - timedelta(days=2))
        attention_trends.save(self.path, [{"symbol": "MU", "watchers": 1050, "volume": series([30] * 20 + [50] * 5)},
                                          {"symbol": "RH", "watchers": 200, "volume": series([60] * 20 + [40] * 5)}], NOW)
        table = attention_trends.trends(self.path, cfg=CFG).set_index("symbol")
        mu = table.loc["MU"]
        self.assertEqual(mu["watchers"], 1050)
        self.assertEqual(mu["watchers_before"], 1000)  # the 2-day-old check is too recent to compare with
        self.assertEqual(mu["watchers_pct"], 5.0)
        self.assertEqual((mu["watching"], mu["chatter"], mu["attention"]), ("building", "building", "building"))
        rh = table.loc["RH"]
        self.assertEqual((rh["watching"], rh["chatter"], rh["attention"]), ("new", "fading", "fading"))
        self.assertEqual(list(attention_trends.trends(self.path, ["rh"], cfg=CFG)["symbol"]), ["RH"])
        self.assertTrue(attention_trends.trends(self.path, ["XOM"], cfg=CFG).empty)

    def test_overall_word(self):
        self.assertEqual(attention_trends.overall("building", "fading"), "mixed")
        self.assertEqual(attention_trends.overall("steady", "new"), "steady")
        self.assertEqual(attention_trends.overall("unknown", "new"), "unknown")
        self.assertEqual(attention_trends.overall("fading", "steady"), "fading")

    def test_job_saves_the_check(self):
        logs = []
        kind, message = attention_trends.job(self.path, {"symbols": ["MU"]}, logs.append, now=NOW,
                                             fetcher=lambda s: [{"symbol": "MU", "watchers": 7, "volume": None}])
        self.assertEqual((kind, message), ("success", "Checked 1 ticker on Stocktwits."))
        self.assertEqual(attention_trends.trends(self.path, cfg=CFG).iloc[0]["watchers"], 7)
        self.assertEqual(attention_trends.job(self.path, {}, logs.append)[0], "error")

        def down(_symbols):
            raise stocktwits_client.NotConnectedError("sign in again")

        self.assertIn("sign in again", attention_trends.job(self.path, {"symbols": ["MU"]}, logs.append, fetcher=down)[1])


if __name__ == "__main__":
    unittest.main()
