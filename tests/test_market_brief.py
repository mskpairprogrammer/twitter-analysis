from __future__ import annotations

import asyncio
import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

from trade_ideas.combined import auto_pipeline
from trade_ideas.combined import market_brief
from trade_ideas.core import settings

ROOT = Path(__file__).resolve().parents[1]
NOW = datetime(2026, 12, 14, 15, 0, tzinfo=timezone.utc)


class FakeSession:
    def __init__(self):
        self.calls = []

    async def call(self, tool, **args):
        self.calls.append((tool, args))
        if tool == "get_trending_symbols":
            return {"symbols": [{"symbol": "ORCL", "title": "Oracle", "price": 99.5, "change": 0.43, "watchers": 7, "rank": 1},
                                {"symbol": "RH", "title": "RH", "price": 64.4, "change": -22.6, "watchers": 3, "rank": 2}]}
        if tool == "get_watchlist_feed" and "watchlist_id" not in args:
            return {"status": "selection_required", "watchlists": [{"id": 9, "name": "Mobile Watchlist"}]}
        if tool == "get_watchlist_feed":
            return {"messages": [
                {"symbols": ["MU", "NVDA"], "sentiment": "Bullish"}, {"symbols": ["MU"], "sentiment": "Bearish"},
                {"symbols": ["MU"]}, {"symbols": ["ORCL"], "sentiment": "Bullish"},
            ], "more": False, "cursor": {"max": 1}}
        if tool == "get_sentiment":
            return {"score": 60, "label": "BULLISH", "bullish_pct": 70.0}
        raise AssertionError(tool)


def brief(*symbols):
    return market_brief.Brief(backdrop="Risk-off week; ORCL and MU report.", ideas=[
        market_brief.Idea(symbol=s, stance="long", headline=f"{s} idea", signal="X 29↑", caution="below 50d",
                          plan="buy above Friday high, stop under Friday low", confidence="medium") for s in symbols])


class BriefTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "brief.db"
        self.cfg = {**settings.BRIEF_DEFAULTS, "sentiment_symbols": 3}
        patcher = patch.object(settings, "brief", side_effect=lambda: self.cfg)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_stocktwits_data_reads_trending_watchlist_and_sentiment(self):
        session = FakeSession()
        out = market_brief.stocktwits_data(self.cfg, ["SPX"], run=lambda work: asyncio.run(work(session)))
        self.assertEqual([t["symbol"] for t in out["trending"]], ["ORCL", "RH"])
        self.assertEqual(out["watchlist"], "Mobile Watchlist")
        self.assertEqual(out["mentions"][0], {"symbol": "MU", "messages": 3, "bullish": 1, "bearish": 1})
        # Sentiment for the busiest names first, capped at sentiment_symbols.
        self.assertEqual([a["symbol"] for t, a in session.calls if t == "get_sentiment"], ["MU", "NVDA", "ORCL"])

    def gather(self, stocktwits):
        prices = {s: {"close": 100.0, "as_of": "2026-12-11", "chg_1d_pct": 1.0, "chg_5d_pct": -3.0, "vs_50d_pct": -5.0,
                      "from_52w_high_pct": -20.0, "atr_pct": 2.0} for s in ("SPY", "QQQ", "MU", "ORCL", "RH", "NVDA")}
        calls = {"MU": {"x": {"bullish": 29, "bearish": 6}}, "SPX": {"youtube": {"bullish": 1, "bearish": 6}}}
        with patch.object(market_brief, "local_calls", return_value=calls), \
                patch.object(market_brief, "price_action", return_value=prices), \
                patch.object(market_brief.earnings, "upcoming", return_value={"MU": "2026-12-17"}):
            return market_brief.gather(self.path, now=NOW, stocktwits=stocktwits, refresh_prices=False)

    def test_gather_joins_stocktwits_with_your_calls_prices_and_earnings(self):
        session = FakeSession()
        snap = self.gather(lambda cfg, local: market_brief.stocktwits_data(cfg, local, run=lambda w: asyncio.run(w(session))))
        rows = {r["symbol"]: r for r in snap["candidates"]}
        self.assertEqual(list(rows)[:4], ["MU", "NVDA", "ORCL", "RH"])  # watchlist, then trending, then your calls
        self.assertEqual(rows["MU"]["your_calls"], {"x": {"bullish": 29, "bearish": 6}})
        self.assertEqual(rows["MU"]["earnings"], "2026-12-17")
        self.assertEqual(rows["RH"]["trending"]["change_pct"], -22.6)
        self.assertEqual(snap["backdrop"]["your_calls"]["SPX"], {"youtube": {"bullish": 1, "bearish": 6}})
        self.assertEqual(snap["backdrop"]["market_regime"]["state"], "unknown")  # no index prices cached
        self.assertEqual(snap["backdrop"]["market_regime"]["muted"], {})
        self.assertEqual(snap["notes"], [])

    def test_gather_without_stocktwits_still_uses_your_data(self):
        def down(_cfg, _local):
            raise RuntimeError("sign-in expired")

        snap = self.gather(down)
        self.assertIn("Stocktwits unavailable (sign-in expired)", snap["notes"][0])
        self.assertEqual([r["symbol"] for r in snap["candidates"]], ["MU"])  # SPX is the backdrop, not a candidate

    def test_make_saves_briefs_and_failures(self):
        snap = {"candidates": [], "notes": []}
        made = market_brief.make(self.path, gather_fn=lambda _p: snap, ask=lambda m, s: brief("MU", "ORCL"), now=NOW)
        self.assertEqual([i["symbol"] for i in made["brief"]["ideas"]], ["MU", "ORCL"])
        self.assertEqual(made["trigger"], "manual")

        def broken(_model, _snap):
            raise ValueError("quota")

        with self.assertRaisesRegex(RuntimeError, "quota"):
            market_brief.make(self.path, gather_fn=lambda _p: snap, ask=broken, now=NOW + timedelta(hours=1))
        self.assertEqual([h["status"] for h in market_brief.history(self.path)], ["error", "ok"])
        self.assertEqual(market_brief.latest(self.path)["id"], made["id"])  # the failure doesn't replace it

    def test_due_after_the_interval_and_the_pipeline_step(self):
        self.assertEqual(market_brief.minutes_until_due(self.path, market_open=True, now=NOW), 0.0)
        market_brief.make(self.path, gather_fn=lambda _p: {"notes": []}, ask=lambda m, s: brief("MU"), now=NOW)
        later = NOW + timedelta(minutes=20)
        self.assertAlmostEqual(market_brief.minutes_until_due(self.path, market_open=True, now=later), 40.0)
        self.assertAlmostEqual(market_brief.minutes_until_due(self.path, market_open=False, now=later), 220.0)
        with self.assertRaisesRegex(auto_pipeline.Skipped, "next brief in"):
            auto_pipeline.run_brief(self.path, now=later, make=lambda *a, **k: self.fail("not due"))
        made = []
        note = auto_pipeline.run_brief(self.path, now=NOW + timedelta(minutes=57),  # within the 5-minute slack
                                       make=lambda p, trigger: made.append(trigger) or market_brief.latest(p))
        self.assertEqual(made, ["auto"])
        self.assertEqual(note, "1 ideas: MU long")
        self.cfg["enabled"] = False
        with self.assertRaisesRegex(auto_pipeline.Skipped, "turned off"):
            auto_pipeline.run_brief(self.path, now=NOW + timedelta(days=1))

    def test_page_shows_the_latest_brief(self):
        page = str(ROOT / "trade_ideas" / "pages" / "combined" / "brief_page.py")
        with patch.dict(os.environ, {"DB_PATH": str(self.path)}):
            at = AppTest.from_file(page, default_timeout=30).run()
            self.assertEqual(len(at.exception), 0, at.exception)
            self.assertTrue(any("No brief yet" in i.value for i in at.info))
            snap = {"notes": ["Stocktwits unavailable (x)"], "trending": [{"symbol": "RH", "change_pct": -22.6}],
                    "mentions": [], "candidates": [{"symbol": "MU", "price": {"close": 756.75, "chg_1d_pct": 1.0,
                    "chg_5d_pct": 4.1, "vs_50d_pct": -7.6, "from_52w_high_pct": -37.6}, "your_calls":
                    {"x": {"bullish": 29, "bearish": 6}}, "earnings": "2026-12-17", "stocktwits_sentiment": None}]}
            market_brief.make(self.path, gather_fn=lambda _p: snap, ask=lambda m, s: brief("MU"))
            at = AppTest.from_file(page, default_timeout=30).run()
            self.assertEqual(len(at.exception), 0, at.exception)
            text = " ".join(m.value for m in at.markdown)
            self.assertIn("Risk-off week", text)
            self.assertIn("MU idea", text)
            self.assertTrue(any("X 29↑ 6↓" in c.value and "earnings 2026-12-17" in c.value for c in at.caption))
            self.assertTrue(any("Stocktwits unavailable" in w.value for w in at.warning))


    def test_page_mutes_longs_in_a_stressed_market(self):
        from trade_ideas.edge import regime

        stats = regime.by_state(pd.DataFrame({"market_state": "stressed", "direction": 1,
                                              "exc_10d": [-3.0, -2.0, -4.0, 1.0] * 6}), "exc_10d")
        view = {"regime": regime.Regime("2026-12-11", "down", "stressed", vix=31.0, state="stressed"),
                "stats": stats, "muted": regime.muted_sides(stats, "stressed"), "signals": pd.DataFrame(),
                "horizon": 10, "basis": "excess vs benchmark"}
        market_brief.make(self.path, gather_fn=lambda _p: {"notes": [], "candidates": []},
                          ask=lambda m, s: brief("MU"))
        page = str(ROOT / "trade_ideas" / "pages" / "combined" / "brief_page.py")
        with patch.dict(os.environ, {"DB_PATH": str(self.path)}), \
                patch.object(market_brief, "regime_view", return_value=view):
            at = AppTest.from_file(page, default_timeout=30).run()
        self.assertEqual(len(at.exception), 0, at.exception)
        warnings = [w.value for w in at.warning]
        self.assertTrue(any("Longs muted" in w and "-2.00% over 24 calls" in w for w in warnings), warnings)
        self.assertTrue(any("Longs are muted in today's market" in w for w in warnings), warnings)


if __name__ == "__main__":
    unittest.main()
