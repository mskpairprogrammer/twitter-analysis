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
        if tool == "get_sentiment_history":
            days = [f"2026-12-{d:02d}T23:59:59-05:00" for d in (7, 8, 9, 10, 11, 14)]  # the 14th isn't over at NOW
            return {"series": [{"time": t, "value": v} for t, v in zip(days, (40, 45, 44, 50, 52, 99))]}
        if tool == "get_symbol_messages":
            return {"messages": [
                {"body": f"${args['symbol']} $SPY", "likes": 50},  # tickers only: dropped
                {"body": f"${args['symbol']} beat on cloud revenue and raised the full year guide", "likes": 2},
                {"body": f"${args['symbol']} looks stretched here after a big run, taking profits", "likes": 9},
            ]}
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
        self.cfg = {**settings.BRIEF_DEFAULTS, "sentiment_symbols": 3, "why_symbols": 1, "mood_symbols": 2}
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
        # Top posts for the first why_symbols trending names: real text only, most-liked first.
        self.assertEqual([a for t, a in session.calls if t == "get_symbol_messages"],
                         [{"symbol": "ORCL", "filter": "top", "limit": 20}])
        self.assertEqual([p["likes"] for p in out["trending_posts"]["ORCL"]], [9, 2])
        # Mood history for the first mood_symbols names that have a mood.
        self.assertEqual([a for t, a in session.calls if t == "get_sentiment_history"],
                         [{"symbol": "MU", "zoom": "1M"}, {"symbol": "NVDA", "zoom": "1M"}])
        self.assertEqual(list(out["mood_history"]), ["MU", "NVDA"])

    def test_mood_change_uses_closed_days_only(self):
        series = [{"time": f"2026-12-{d:02d}T23:59:59-05:00", "value": v}
                  for d, v in ((8, 30), (9, 41), (10, 47), (11, 50), (12, 55), (14, 90))]
        moved = market_brief.mood_change(series, 72, NOW, 5)  # NOW is Dec 14 10 AM New York: the 14th isn't over
        self.assertEqual(moved, {"then": 30, "then_at": "2026-12-08", "change": 42})
        self.assertIsNone(market_brief.mood_change(series, 72, NOW, 6))  # not enough closed days
        self.assertIsNone(market_brief.mood_change(series, None, NOW, 5))
        self.assertIsNone(market_brief.mood_change([], 72, NOW, 5))

    def test_mood_read_says_momentum_or_contrarian(self):
        read = lambda change, price: market_brief.mood_read(change, price, min_move=8, min_price_pct=2.0)
        self.assertEqual(read(15, 4.0)["vs_price"], "momentum")
        self.assertEqual(read(-15, -4.0)["vs_price"], "momentum")
        self.assertEqual(read(15, -4.0), {"vs_price": "contrarian", "text": "the crowd grew more bullish while the price fell"})
        self.assertEqual(read(-15, 4.0)["text"], "the crowd grew more bearish while the price rose")
        self.assertIsNone(read(5, -4.0))  # mood barely moved
        self.assertIsNone(read(15, 1.0))  # price barely moved
        self.assertIsNone(read(None, 4.0))

    def test_top_posts_clip_long_text_and_keep_the_most_liked(self):
        page = {"messages": [{"body": "word " * 200, "likes": 1}, {"body": "$A $B $C", "likes": 99},
                             {"body": "short squeeze talk on $GME today", "likes": 5}, {"body": None}]}
        posts = market_brief.top_posts(page, 5)
        self.assertEqual([p["likes"] for p in posts], [5, 1])
        self.assertLessEqual(len(posts[1]["text"]), market_brief.POST_CHARS)
        self.assertEqual(market_brief.top_posts(page, 1), posts[:1])
        self.assertEqual(market_brief.top_posts(None, 3), [])

    def test_why_lines_only_for_names_whose_posts_were_read_and_posts_are_not_saved(self):
        snap = {"notes": [], "candidates": [], "trending": [{"symbol": "ORCL"}, {"symbol": "RH"}],
                "trending_posts": {"ORCL": [{"text": "beat and raise", "likes": 3}]}}
        made = brief("MU").model_copy(update={"trending_why": [
            market_brief.TrendingWhy(symbol="$orcl", why="  earnings beat,   raised guidance "),
            market_brief.TrendingWhy(symbol="ORCL", why="a second line"),
            market_brief.TrendingWhy(symbol="RH", why="made up: no posts were read")]})
        seen = []
        saved = market_brief.make(self.path, gather_fn=lambda _p: snap, ask=lambda m, s: seen.append(s) or made, now=NOW)
        self.assertIn("trending_posts", seen[0])  # Gemini reads the posts ...
        self.assertEqual(saved["brief"]["trending_why"], [{"symbol": "ORCL", "why": "earnings beat, raised guidance"}])
        self.assertNotIn("trending_posts", saved["snapshot"])  # ... but they aren't stored
        self.assertEqual(saved["snapshot"]["trending_posts_read"], {"ORCL": 1})
        # Briefs saved before this change load with no why-lines.
        self.assertEqual(market_brief.Brief.model_validate_json('{"backdrop": "x", "ideas": []}').trending_why, [])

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
        self.assertEqual(list(snap["trending_posts"]), ["ORCL"])
        self.assertEqual(snap["themes"], [])  # no cached bars: no groups
        # MU: mood 60 now vs 40 five closed days back (Dec 7), price -3% over 5 days: the crowd is buying the dip.
        self.assertEqual(rows["MU"]["mood"], {"score": 60, "days": 5, "change": 20, "since": "2026-12-07",
                                              "bullish_pct": 70, "vs_price": "contrarian",
                                              "read": "the crowd grew more bullish while the price fell"})
        self.assertIsNone(rows["RH"]["mood"])  # no mood looked up
        self.assertNotIn("mood_history", snap)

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
            self.assertTrue(any("No reasons for this brief" in c.value for c in at.caption))

    def test_a_new_brief_shows_without_leaving_the_page(self):
        page = str(ROOT / "trade_ideas" / "pages" / "combined" / "brief_page.py")
        old = {"notes": ["Stocktwits unavailable (sign-in expired)"], "trending": [], "mentions": [], "candidates": []}
        with patch.dict(os.environ, {"DB_PATH": str(self.path)}):
            market_brief.make(self.path, gather_fn=lambda _p: old, ask=lambda m, s: brief("MU"),
                              now=NOW - timedelta(hours=4), trigger="auto")
            at = AppTest.from_file(page, default_timeout=30).run()
            self.assertTrue(any("Stocktwits unavailable" in w.value for w in at.warning))
            first = at.selectbox(key="brief_pick").value
            # 🔄 Refresh now's job writes a new brief in the background; the page reruns when it ends.
            market_brief.make(self.path, gather_fn=lambda _p: {**old, "notes": []}, ask=lambda m, s: brief("MU"),
                              now=NOW)
            at.run()
            self.assertEqual(len(at.exception), 0, at.exception)
            self.assertNotEqual(at.selectbox(key="brief_pick").value, first)
            self.assertFalse(any("Stocktwits unavailable" in w.value for w in at.warning))

    def test_a_past_brief_picked_on_purpose_stays_until_refresh_now(self):
        from trade_ideas.pages.combined import brief_page

        state = {}
        brief_page.follow_newest(1, state)
        self.assertEqual(state["brief_pick"], 1)
        brief_page.follow_newest(2, state)          # on the newest: follows the new one
        self.assertEqual(state["brief_pick"], 2)
        state["brief_pick"] = 1                     # picked an older one
        brief_page.follow_newest(3, state)          # a scheduled brief arrives: the pick stays
        self.assertEqual(state["brief_pick"], 1)
        state[brief_page.FOLLOW] = True             # 🔄 Refresh now pressed
        brief_page.follow_newest(3, state)          # nothing new yet: keep waiting for it
        self.assertEqual(state["brief_pick"], 1)
        brief_page.follow_newest(4, state)          # its brief arrives: shown
        self.assertEqual(state["brief_pick"], 4)
        self.assertNotIn(brief_page.FOLLOW, state)

    def test_themes_group_names_that_move_together_using_only_past_closes(self):
        import numpy as np

        days = pd.bdate_range("2026-09-01", periods=80).strftime("%Y-%m-%d").tolist()
        rng = np.random.default_rng(7)
        common, other = rng.normal(0, 0.02, 80), rng.normal(0, 0.02, 80)
        series = {"NVDA": common + rng.normal(0, 0.004, 80), "AVGO": common + rng.normal(0, 0.004, 80),
                  "MU": common + rng.normal(0, 0.004, 80), "XOM": other, "RH": rng.normal(0, 0.02, 80)}
        rows = []
        for symbol, moves in series.items():
            close = 100 * np.cumprod(1 + moves)
            rows += [{"symbol": symbol, "bar_date": d, "close": c} for d, c in zip(days, close)]
        bars = pd.DataFrame(rows)
        found = market_brief.themes(bars, list(series), as_of=days[-1], days=60, min_corr=0.6, max_groups=4)
        self.assertEqual(len(found), 1)
        self.assertEqual(sorted(found[0]["tickers"]), ["AVGO", "MU", "NVDA"])
        self.assertGreater(found[0]["corr"], 0.8)
        # A crash after as_of can't change the groups or the 5-day move.
        later = pd.concat([bars, pd.DataFrame([{"symbol": "NVDA", "bar_date": "2026-12-31", "close": 1.0}])])
        self.assertEqual(market_brief.themes(later, list(series), as_of=days[-1], days=60, min_corr=0.6, max_groups=4),
                         found)
        self.assertEqual(market_brief.themes(bars, ["NVDA"], as_of=days[-1], days=60, min_corr=0.6, max_groups=4), [])
        self.assertEqual(market_brief.themes(bars, list(series), as_of=days[-1], days=60, min_corr=0.99, max_groups=4), [])

    def test_theme_notes_follow_the_computed_groups(self):
        snap = {"notes": [], "candidates": [], "themes": [{"tickers": ["NVDA", "MU"], "corr": 0.8, "chg_5d_pct": 4.0},
                                                          {"tickers": ["XLE", "XOM"], "corr": 0.7, "chg_5d_pct": -1.0}]}
        made = brief("MU").model_copy(update={"theme_notes": [
            market_brief.ThemeNote(tickers=["MU", "$NVDA"], name="AI  memory", summary="Chips led the week."),
            market_brief.ThemeNote(tickers=["TSLA", "RIVN"], name="EVs", summary="not a computed group")]})
        saved = market_brief.make(self.path, gather_fn=lambda _p: snap, ask=lambda m, s: made, now=NOW)
        self.assertEqual(saved["brief"]["theme_notes"], [
            {"tickers": ["NVDA", "MU"], "name": "AI memory", "summary": "Chips led the week."},
            {"tickers": ["XLE", "XOM"], "name": "Moving together", "summary": ""}])

    def test_page_flags_mood_against_price_and_latest_moods_reads_the_brief(self):
        mood = {"score": 60, "days": 5, "change": 20, "since": "2026-12-07", "bullish_pct": 70,
                "vs_price": "contrarian", "read": "the crowd grew more bullish while the price fell"}
        snap = {"notes": [], "mentions": [], "trending": [{"symbol": "MU", "change_pct": -1.5}],
                "candidates": [{"symbol": "MU", "stocktwits_sentiment": {"score": 60, "label": "BULLISH"}, "mood": mood,
                                "price": {"close": 90.0, "chg_1d_pct": -1.5, "chg_5d_pct": -4.0, "vs_50d_pct": -3.0,
                                          "from_52w_high_pct": -20.0}}]}
        market_brief.make(self.path, gather_fn=lambda _p: snap, ask=lambda m, s: brief("MU"))
        at, moods = market_brief.latest_moods(self.path)
        self.assertEqual(moods["MU"], mood)
        page = str(ROOT / "trade_ideas" / "pages" / "combined" / "brief_page.py")
        with patch.dict(os.environ, {"DB_PATH": str(self.path)}):
            app = AppTest.from_file(page, default_timeout=30).run()
        self.assertEqual(len(app.exception), 0, app.exception)
        captions = [c.value for c in app.caption]
        self.assertTrue(any("Stocktwits mood 60 ↑20 in 5d · 70% bull / 30% bear" in c for c in captions), captions)
        self.assertTrue(any("Mood and price disagree" in c and "(mood +20 in 5d)" in c and "contrarian" in c
                            for c in captions), captions)

    def test_page_shows_theme_groups_with_one_summary(self):
        snap = {"notes": [], "mentions": [], "trending": [{"symbol": "NVDA", "change_pct": 2.0}, {"symbol": "RH", "change_pct": -9.0}],
                "trending_posts": {"NVDA": [{"text": "x", "likes": 1}], "RH": [{"text": "y", "likes": 1}]},
                "themes": [{"tickers": ["NVDA", "MU"], "corr": 0.81, "chg_5d_pct": 4.2}], "candidates": []}
        made = brief("MU").model_copy(update={
            "trending_why": [market_brief.TrendingWhy(symbol="NVDA", why="new chip orders"),
                             market_brief.TrendingWhy(symbol="RH", why="guidance cut")],
            "theme_notes": [market_brief.ThemeNote(tickers=["NVDA", "MU"], name="AI chips", summary="Both up on demand.")]})
        market_brief.make(self.path, gather_fn=lambda _p: snap, ask=lambda m, s: made)
        page = str(ROOT / "trade_ideas" / "pages" / "combined" / "brief_page.py")
        with patch.dict(os.environ, {"DB_PATH": str(self.path)}):
            at = AppTest.from_file(page, default_timeout=30).run()
        self.assertEqual(len(at.exception), 0, at.exception)
        text = " ".join(m.value for m in at.markdown)
        self.assertIn("**AI chips** · [NVDA](https://stocktwits.com/symbol/NVDA) +2.0% / [MU]", text)
        self.assertIn("move together (0.81) · 5d +4.2%: Both up on demand.", text)
        self.assertIn("Posts say: NVDA: new chip orders", text)
        self.assertIn("-9.0% today: guidance cut", text)  # not in a group: its own line
        self.assertNotIn("+2.0% today", text)  # NVDA is under its group, not a separate row

    def test_page_says_why_each_name_is_trending(self):
        snap = {"notes": [], "mentions": [], "trending": [{"symbol": "MU", "change_pct": 3.2}, {"symbol": "RH", "change_pct": -22.6}],
                "trending_posts": {"MU": [{"text": "x", "likes": 1}], "RH": [{"text": "y", "likes": 1}]},
                "candidates": [{"symbol": "MU", "stocktwits_sentiment": {"score": 71, "label": "BULLISH"}}]}
        made = brief("MU").model_copy(update={"trending_why": [
            market_brief.TrendingWhy(symbol="MU", why="memory prices up, $200 target talk"),
            market_brief.TrendingWhy(symbol="RH", why="guidance cut")]})
        market_brief.make(self.path, gather_fn=lambda _p: snap, ask=lambda m, s: made)
        page = str(ROOT / "trade_ideas" / "pages" / "combined" / "brief_page.py")
        with patch.dict(os.environ, {"DB_PATH": str(self.path)}):
            at = AppTest.from_file(page, default_timeout=30).run()
        self.assertEqual(len(at.exception), 0, at.exception)
        text = " ".join(m.value for m in at.markdown)
        self.assertIn("What's trending and why", " ".join(h.value for h in at.subheader))
        self.assertNotIn("+3.2% today · Stocktwits 71", text)  # MU has an idea card: its why is said there
        self.assertIn("-22.6% today: guidance cut", text)
        self.assertTrue(any("Trending on Stocktwits: memory prices up" in c.value for c in at.caption))  # on MU's card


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
        self.assertFalse(any("Longs are muted in today's market" in w for w in warnings), warnings)  # said once
        self.assertTrue(any("Longs are muted in today's market" in c.value for c in at.caption))  # on the card


if __name__ == "__main__":
    unittest.main()
