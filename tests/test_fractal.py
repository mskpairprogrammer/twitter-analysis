"""Fractal tools: past look-alikes, the Hurst exponent, measured-move bases, the IPO base template and the
market look-alike. Every reading must come from closes before the call (or before today)."""

from __future__ import annotations

import contextlib
import os
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from trade_ideas.core import catalysts
from trade_ideas.core import market_data
from trade_ideas.core import medallion
from trade_ideas.edge import evidence
from trade_ideas.edge import fractal
from trade_ideas.edge import hold_risk
from trade_ideas.edge import ipo_base
from trade_ideas.edge import scorecard


def bars_of(symbol, closes, start="2025-01-01", highs=None, lows=None):
    days = pd.bdate_range(start, periods=len(closes)).strftime("%Y-%m-%d")
    closes = [float(c) for c in closes]
    return pd.DataFrame({"symbol": symbol, "bar_date": days, "open": closes,
                         "high": highs or [c * 1.01 for c in closes], "low": lows or [c * 0.99 for c in closes],
                         "close": closes, "volume": 1e6})


def ar_series(phi, n=300, seed=7, start=50.0):
    rng = np.random.default_rng(seed)
    noise, returns = rng.normal(0, 0.015, n), np.zeros(n)
    for i in range(1, n):
        returns[i] = phi * returns[i - 1] + noise[i]
    return start * np.exp(np.cumsum(returns))


def base_then_breakout():
    """A steep climb, a tight 15-session base around 100, a breakout to 104, then a run to 107."""
    climb = [60 + i * 0.8 + (1.2 if i % 2 else -1.2) for i in range(50)]          # ends near 99
    base = [100 + (0.5 if i % 2 else -0.5) for i in range(15)]
    closes = climb + base + [104.0, 104.2, 107.0, 108.0]
    highs = [c * 1.01 for c in closes]
    lows = [c * 0.99 for c in closes]
    highs[-3], lows[-3] = 105.2, 103.2                                              # fills at 104, no target
    highs[-2], lows[-2] = 108.0, 106.0                                              # reaches the 1x target
    return bars_of("BRK", closes, highs=highs, lows=lows)


class HurstTests(unittest.TestCase):
    def test_trending_series_read_higher_than_mean_reverting_ones(self):
        trend = fractal.hurst(bars_of("T", ar_series(0.5)))
        revert = fractal.hurst(bars_of("R", ar_series(-0.5)))
        self.assertGreater(trend, revert + 0.15)
        self.assertEqual(fractal.hurst_label(trend), "trending")
        self.assertEqual(fractal.hurst_label(revert), "mean-reverting")
        self.assertEqual(fractal.hurst_label(0.5), "random walk")

    def test_too_little_history_gives_no_reading(self):
        self.assertIsNone(fractal.hurst(bars_of("S", ar_series(0.0, n=60))))
        self.assertEqual(fractal.hurst_label(None), "unknown")

    def test_a_trending_stock_adds_to_the_short_warning_and_a_reverting_one_adds_a_note(self):
        closes = [100 * 1.004 ** i for i in range(120)]
        closes[-20:] = [closes[-21] * (1 + 0.006 * (i + 1)) for i in range(20)]  # a climb into the high
        bars = bars_of("UP", closes)
        cfg = {"account_size": 10_000.0, "risk_per_trade_pct": 1.0, "atr_stop_multiple": 2.0,
               "max_portfolio_risk_pct": 6.0}
        with patch.object(fractal, "hurst", return_value=0.62):
            check = hold_risk.short_check("short", closes[-1], None, bars, cfg=cfg)
        self.assertTrue(check.warn)
        self.assertIn("its moves tend to keep going (Hurst 0.62)", check.reasons)
        with patch.object(fractal, "hurst", return_value=0.40):
            check = hold_risk.short_check("short", closes[-1], None, bars, cfg=cfg)
        self.assertIn("It tends to snap back (Hurst 0.40)", check.note)
        self.assertNotIn("its moves tend to keep going", " ".join(check.reasons))
        # No strength, no warning: the tendency alone never makes one.
        down = bars_of("DWN", [150 - i * 0.5 for i in range(120)])
        with patch.object(fractal, "hurst", return_value=0.62):
            self.assertFalse(hold_risk.short_check("short", 90.0, 95.0, down, cfg=cfg).warn)


class BaseTests(unittest.TestCase):
    def test_a_tight_range_then_a_breakout_gives_measured_targets(self):
        bars = base_then_breakout()
        inside = fractal.find_base(bars.iloc[:65])
        self.assertIsNotNone(inside)
        self.assertEqual(inside.state, "inside")
        self.assertTrue(10 <= inside.bars <= 20, inside)
        broke = fractal.find_base(bars.iloc[:66])
        self.assertEqual(broke.state, "above")
        height = broke.high - broke.low
        self.assertEqual(broke.targets("long"), (round(broke.high + height / 2, 2), round(broke.high + height, 2)))
        self.assertEqual(broke.targets("short"), (round(broke.low - height / 2, 2), round(broke.low - height, 2)))
        self.assertEqual(broke.stop("long"), round(broke.low, 2))
        self.assertIn("broke out up", broke.text("long"))

    def test_tags_read_the_close_before_the_call(self):
        bars = base_then_breakout()
        frame = fractal.table(bars)
        breakout_day, next_day = bars["bar_date"].iloc[65], bars["bar_date"].iloc[66]
        tags = fractal.measured_tag(frame, ["BRK"] * 3, [breakout_day, next_day, next_day], [1, 1, -1])
        # On the breakout day itself the last close before the call was still inside the base.
        self.assertEqual(tags, ["inside the base", "with the base breakout", "against the base breakout"])
        self.assertEqual(fractal.measured_tag(frame, ["NONE"], [next_day], [1]), ["unknown"])

    def test_measured_move_plans_are_replayed_for_the_odds(self):
        bars = base_then_breakout()
        frame = fractal.table(bars)
        day = bars["bar_date"].iloc[66]
        call = pd.DataFrame({"ticker": ["BRK"], "call_date": [day], "direction": [1], "message_id": ["m1"],
                             "posted_at": [f"{day}T13:00:00Z"]})  # before the open: entry from that day's bar
        history = fractal.measured_history(call, frame, bars)
        self.assertEqual(sorted(history["multiple"]), [0.5, 1.0])
        self.assertEqual(set(history["outcome"]), {"Target hit"})
        self.assertTrue((history["r_multiple"] > 0).all())
        self.assertTrue((history["side"] == "long").all())
        summary = fractal.measured_summary(history)
        self.assertEqual(summary[1.0]["plans"], 1)
        self.assertEqual(summary[1.0]["target"], 1.0)
        # Posted after the close: the plan starts the next session, which gaps past the entry and never fills.
        late = call.assign(posted_at=f"{day}T22:00:00Z")
        self.assertTrue(fractal.measured_history(late, frame, bars).empty)


class LookalikeTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(11)
        self.shape = np.r_[np.linspace(0, -0.12, 10), np.linspace(-0.11, 0.05, 10)]  # a V, as log moves
        frames = []
        for symbol, after in (("B1", 0.10), ("B2", 0.08), ("B3", 0.12)):
            noise = np.cumsum(rng.normal(0, 0.01, 30))
            path = np.r_[noise, noise[-1] + self.shape, noise[-1] + self.shape[-1] + np.linspace(0.005, after, 25),
                         noise[-1] + self.shape[-1] + after + np.cumsum(rng.normal(0, 0.01, 40))]
            frames.append(bars_of(symbol, 40 * np.exp(path)))
        query = np.r_[np.cumsum(rng.normal(0, 0.01, 95)), 0.0][:95]
        query = np.r_[query, query[-1] + self.shape]  # the V again, at the very end of A's history
        frames.append(bars_of("A", 25 * np.exp(query)))
        self.bars = pd.concat(frames, ignore_index=True)
        self.pool = fractal.build_pool(self.bars, {"stride": 1})

    def test_the_closest_shapes_are_found_with_what_followed(self):
        closes = self.bars[self.bars["symbol"] == "A"]["close"].to_numpy()
        found = fractal.match(self.pool, closes, k=3)
        self.assertEqual(sorted(found.matches["symbol"]), ["B1", "B2", "B3"])
        self.assertTrue((found.matches["similarity"] > 0.99).all())
        self.assertTrue((found.matches["ret_20d"] > 0).all())
        self.assertEqual(found.share_with(1, 20), 1.0)
        self.assertEqual(found.share_with(-1, 20), 0.0)
        self.assertIn("20d median +", found.note(20))

    def test_matches_whose_outcome_had_not_ended_are_left_out(self):
        closes = self.bars[self.bars["symbol"] == "A"]["close"].to_numpy()
        b1 = self.bars[self.bars["symbol"] == "B1"]["bar_date"].tolist()
        # The V in the B tickers ends at bar 49; its 20-session outcome ends at bar 69.
        early = fractal.match(self.pool, closes, k=3, as_of=b1[69])
        self.assertFalse(((early.matches["end_date"] == b1[49]) & (early.matches["similarity"] > 0.99)).any())
        later = fractal.match(self.pool, closes, k=3, as_of=b1[70])
        self.assertTrue((later.matches["end_date"] == b1[49]).all())

    def test_no_two_matches_from_one_ticker_overlap(self):
        closes = self.bars[self.bars["symbol"] == "A"]["close"].to_numpy()
        found = fractal.match(self.pool, closes, k=10)
        for _symbol, group in found.matches.groupby("symbol"):
            positions = sorted(self.pool.end_pos[np.isin(self.pool.end_date, group["end_date"]) &
                                                 (self.pool.symbol == _symbol)])
            self.assertTrue(all(b - a >= self.pool.window for a, b in zip(positions, positions[1:])))

    def test_the_vix_and_the_yield_are_never_look_alikes(self):
        noise = ar_series(0.2, n=120, seed=3)
        bars = pd.concat([bars_of("AAA", noise), bars_of("VIX", noise), bars_of("TNX", noise), bars_of("SPY", noise)])
        pool = fractal.build_pool(bars)
        self.assertEqual(set(pool.symbol), {"AAA", "SPY"})  # the index trades; the VIX and the yield don't
        self.assertEqual(set(fractal.build_pool(bars, exclude=set()).symbol), {"AAA", "VIX", "TNX", "SPY"})

    def test_calls_are_tagged_by_whether_the_look_alikes_moved_their_way(self):
        day = pd.Timestamp(self.bars[self.bars["symbol"] == "A"]["bar_date"].iloc[-1]) + pd.offsets.BDay(1)
        day = day.strftime("%Y-%m-%d")
        tags = fractal.lookalike_tag(self.pool, self.bars, ["A", "A", "ZZZ"], [day] * 3, [1, -1, 1],
                                     {"matches": 3, "stride": 1})
        self.assertEqual(tags, ["look-alikes agree", "look-alikes against", "unknown"])


class ScorecardTests(unittest.TestCase):
    def test_features_are_tagged_with_a_context_and_unknown_without(self):
        bars = base_then_breakout()
        calls = pd.DataFrame({"source": ["x"], "author_key": ["a"], "ticker": ["BRK"], "direction": [1],
                              "call_date": [bars["bar_date"].iloc[66]], "message_id": ["1"], "posted_at": [None]})
        plain = scorecard.add_features(calls, pd.DataFrame(), pd.DataFrame())
        self.assertEqual(plain[["lookalike", "measured_move", "hurst_fit"]].iloc[0].tolist(), ["unknown"] * 3)
        tagged = scorecard.add_features(calls, pd.DataFrame(), pd.DataFrame(), fractal_context=fractal.context(bars))
        self.assertEqual(tagged["measured_move"].iloc[0], "with the base breakout")
        for key in ("lookalike", "measured_move", "hurst_fit"):
            self.assertIn(key, scorecard.FEATURES)
            self.assertIn(key, scorecard.BUCKET_ORDER)
            self.assertIn(key, evidence.NOT_STACKED)  # scorecard only: never added to an idea's evidence


class MarketLookalikeTests(unittest.TestCase):
    def test_the_index_is_matched_against_its_own_earlier_history(self):
        rng = np.random.default_rng(5)
        shape = np.cumsum(rng.normal(0, 0.01, 60))
        path = np.r_[np.cumsum(rng.normal(0, 0.01, 200)), 0]
        path = np.r_[path, path[-1] + shape, path[-1] + shape[-1] + np.linspace(0.002, 0.08, 80)]
        path = np.r_[path, path[-1] + np.cumsum(rng.normal(0, 0.01, 200))]
        path = np.r_[path, path[-1] + shape]  # the same 60-session shape again, today
        closes = bars_of("SPY", 300 * np.exp(path), start="2000-01-03")[["bar_date", "close"]]
        found = fractal.market_lookalikes(closes, {"market_window": 60, "market_matches": 3, "market_horizons": [20, 60]})
        self.assertGreater(found["similarity"].iloc[0], 0.99)
        self.assertGreater(found["ret_60d"].iloc[0], 5)
        last = closes["bar_date"].iloc[-60]
        self.assertTrue((found["end_date"] < last).all())  # nothing overlapping today's stretch

    def test_long_history_has_its_own_table_and_joins_newer_closes(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "long.db"
        old = bars_of("SPY", [100 + i for i in range(30)], start="1999-01-04")
        with contextlib.closing(medallion.connect(path)) as db:
            market_data.ensure_schema(db)
            db.executemany("INSERT INTO price_bars VALUES (?,?,?,?,?,?,?)",
                           [("SPY", "2026-12-01", 1, 1, 1, 600.0, 1), ("SPY", "2026-12-02", 1, 1, 1, 601.0, 1)])
            db.commit()
        result = market_data.refresh_long(path, "SPY", fetch=lambda *_: (old[["bar_date", "open", "high", "low", "close",
                                                                               "volume"]], None), now=1e9)
        self.assertTrue(result["fetched"])
        again = market_data.refresh_long(path, "SPY", fetch=lambda *_: self.fail("fetched twice"), now=1e9 + 3600)
        self.assertFalse(again["fetched"])
        closes = market_data.load_long(path, "SPY")
        self.assertEqual(len(closes), 32)
        self.assertEqual(closes["close"].iloc[-1], 601.0)
        self.assertEqual(len(market_data.load_bars(path, ["SPY"])), 2)  # the usual cache is untouched


class IpoTests(unittest.TestCase):
    def ipo(self, symbol, start, offer=20.0, dip=True, run=True, sessions=50):
        """Day 1 spikes to a 26 high, then (optionally) dips under the offer, then reclaims it and runs."""
        closes = [24.0, 22.0, 21.0]
        closes += [18.5, 18.0, 19.0] if dip else [21.0, 20.5, 21.0]
        closes += [20.5 + 0.1 * i for i in range(6)]                     # reclaimed (or holding)
        closes += [21.5 + (0.3 if run else -0.02) * i for i in range(sessions - len(closes))]
        highs = [26.0] + [c * 1.01 for c in closes[1:]]
        return bars_of(symbol, closes, start=start, highs=highs, lows=[c * 0.99 for c in closes])

    def test_stages_follow_the_offer_and_the_day1_high(self):
        bars = self.ipo("NEW", "2026-10-01", sessions=14)
        priced = "2026-09-30"
        under = ipo_base.path_of("NEW", bars, priced, 20.0, as_of=bars["bar_date"].iloc[5])
        self.assertEqual((under.stage, under.undercut), ("under", True))
        now = ipo_base.path_of("NEW", bars, priced, 20.0)
        self.assertEqual((now.stage, now.key), ("reclaimed", "reclaimed"))
        self.assertIn("reclaimed the offer", now.text())
        self.assertIn("offer 20.00", now.text())
        no_offer = ipo_base.path_of("NEW", bars, priced, None)
        self.assertEqual(no_offer.stage, "below_day1")
        self.assertIn("offer price not saved", no_offer.text())
        # A cache that starts well after the listing can't show the path.
        self.assertIsNone(ipo_base.path_of("NEW", bars.iloc[10:], priced, 20.0))

    def test_past_ipos_on_the_same_path_are_compared_only_once_their_sessions_ended(self):
        today = "2026-12-20"
        now = ipo_base.path_of("NEW", self.ipo("NEW", "2026-11-20", sessions=14), "2026-11-19", 20.0)
        old = self.ipo("OLD", "2026-03-02")                     # same path, long done: counts
        fresh = self.ipo("FRESH", "2026-11-23", sessions=19)    # same path, 20 sessions not over: left out
        held = self.ipo("HELD", "2026-04-01", dip=False)        # never dipped: another path
        bars = pd.concat([old, fresh, held], ignore_index=True)
        deals = [("NEW", "2026-11-19", 20.0, "New"), ("FRESH", "2026-11-20", 20.0, "Fresh"),
                 ("HELD", "2026-03-31", 20.0, "Held"), ("OLD", "2026-02-27", 20.0, "Old")]
        found = ipo_base.compare(now, deals, bars, today=today)
        self.assertEqual(found.rows["symbol"].tolist(), ["OLD"])
        self.assertGreater(found.rows["ret_20d"].iloc[0], 0)
        self.assertIn("1 past IPOs reached this stage the same way", found.note())
        self.assertEqual(ipo_base.recent(deals, today), {"NEW": ("2026-11-19", 20.0), "FRESH": ("2026-11-20", 20.0)})

    def test_offer_prices_are_parsed_and_saved_with_a_year_of_months(self):
        payload = {"data": {"priced": {"rows": [
            {"proposedTickerSymbol": "NEW", "companyName": "New", "pricedDate": "11/19/2026", "proposedSharePrice": "20.00"},
            {"proposedTickerSymbol": "RNG", "companyName": "Range", "pricedDate": "11/20/2026", "proposedSharePrice": "14.00-16.00"},
            {"proposedTickerSymbol": "NOP", "companyName": "No price", "pricedDate": "11/21/2026"},
        ]}}}
        self.assertEqual(catalysts.parse_ipo_deals(payload),
                         [("NEW", "2026-11-19", "New", 20.0), ("RNG", "2026-11-20", "Range", 16.0),
                          ("NOP", "2026-11-21", "No price", None)])
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "ipo.db"
        months = []

        def fetch(month):
            months.append(month)
            return catalysts.parse_ipo_deals(payload) if month == "2026-11" else []

        summary = catalysts.refresh_ipo_history(path, date(2026, 12, 20), fetch_ipo=fetch, now=2e9)
        self.assertEqual(summary["failed"], {})
        self.assertEqual(months[0], "2025-12")
        self.assertEqual(months[-1], "2026-12")
        self.assertEqual(len(months), 13)
        deals = catalysts.ipo_deals(path)
        self.assertEqual(deals[0][:3], ("NOP", "2026-11-21", None))
        self.assertEqual({d[0]: d[2] for d in deals}["NEW"], 20.0)
        months.clear()
        catalysts.refresh_ipo_history(path, date(2026, 12, 20), fetch_ipo=fetch, now=2e9 + 3600)
        self.assertEqual(months, [])  # fresh: nothing fetched again

    def test_months_fetched_before_offer_prices_were_saved_are_fetched_once_more(self):
        payload = {"data": {"priced": {"rows": [
            {"proposedTickerSymbol": "OLD", "companyName": "Old", "pricedDate": "03/02/2026", "proposedSharePrice": "18.00"},
        ]}}}
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "ipo.db"
        # An older app fetched March long after it ended (settled), but saved only its lock-ups.
        catalysts._save(path, "ipo", "2026-03", 2e9 - 200 * 86400, "ok")
        months = []

        def fetch(month):
            months.append(month)
            return catalysts.parse_ipo_deals(payload) if month == "2026-03" else []

        catalysts.refresh_ipo_history(path, date(2026, 12, 20), fetch_ipo=fetch, now=2e9)
        self.assertIn("2026-03", months)
        self.assertEqual({d[0]: d[2] for d in catalysts.ipo_deals(path)}, {"OLD": 18.0})
        months.clear()
        catalysts.refresh_ipo_history(path, date(2026, 12, 20), fetch_ipo=fetch, now=2e9 + 3600)
        self.assertNotIn("2026-03", months)  # now saved with its deals: settled again


class SetupsPageTests(unittest.TestCase):
    def test_setups_shows_the_ipo_path_and_the_fractal_panel(self):
        from streamlit.testing.v1 import AppTest

        from trade_ideas.edge import safety
        from trade_ideas.pages.x import dashboard

        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "page.db"
        today = pd.Timestamp(date.today())
        listed = (today - pd.offsets.BDay(13)).strftime("%Y-%m-%d")
        priced = (today - pd.offsets.BDay(14)).strftime("%Y-%m-%d")
        ipo = IpoTests().ipo("ANT", listed, sessions=14)
        with contextlib.closing(medallion.connect(path)) as db:
            medallion.init_schema(db)
            market_data.ensure_schema(db)
            from trade_ideas.combined import combined_rankings

            combined_rankings.ensure_schema(db)
            db.execute("INSERT INTO combined_ranking_jobs (job_id,created_at,model,x_count,st_count,status) "
                       "VALUES ('j','2026-12-08T15:00:00+00:00','m',1,0,'completed')")
            db.execute("INSERT INTO combined_ranking_items (job_id,rank,source,message_id,ticker,direction,entry,target,"
                       "stop,author,url,thesis,created_at,score,rationale) VALUES ('j',1,'x','1','ANT','long','21',"
                       "'26','19','@pro','https://x.com/pro/status/1','t','2026-12-01T13:00:00Z',80,'r')")
            db.executemany("INSERT INTO price_bars VALUES (?,?,?,?,?,?,?)",
                           [tuple(r) for r in ipo[market_data.BAR_COLUMNS].itertuples(index=False)])
            catalysts.ensure_schema(db)
            db.execute("INSERT INTO ipo_deals VALUES (?,?,?,?)", ("ANT", priced, 20.0, "Ant"))
            db.commit()
        dashboard.load.clear()
        with patch.dict(os.environ, {"DB_PATH": str(path)}), patch.object(safety, "hype_tickers", return_value={}):
            at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "trade_ideas/pages/edge/setups_page.py"),
                                   default_timeout=60)
            at.session_state["setups_all_columns"] = True  # the fractal columns are in the full table
            at.run()
        self.assertEqual(len(at.exception), 0, at.exception)
        table = at.dataframe[0].value
        for column in ("lookalikes", "measured_move", "mm_first", "ipo_path"):
            self.assertIn(column, table.columns)
        self.assertTrue(table["ipo_path"].iloc[0].startswith("reclaimed the offer"), table["ipo_path"].iloc[0])
        self.assertTrue(any("IPO base template: reclaimed the offer" in i.value for i in at.info))


if __name__ == "__main__":
    unittest.main()
