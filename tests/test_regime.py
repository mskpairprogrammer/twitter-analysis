"""Market regime: trend and volatility labels, no look-ahead, Signal lab features and the safety flag."""

import contextlib
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from trade_ideas.core import market_data
from trade_ideas.core import medallion
from trade_ideas.core import settings
from trade_ideas.edge import regime
from trade_ideas.edge import safety
from trade_ideas.edge import scorecard
from trade_ideas.stocktwits import stocktwits_store


def bars(symbol, closes, start="2026-01-01"):
    days = pd.bdate_range(start, periods=len(closes)).strftime("%Y-%m-%d")
    return pd.DataFrame({"symbol": symbol, "bar_date": days, "open": closes, "high": closes,
                         "low": closes, "close": closes, "volume": 1_000_000})


def rising(n=80):
    return bars("SPY", [100.0 + i for i in range(n)])


def falling(n=80):
    return bars("SPY", [300.0 - i for i in range(n)])


class TableTests(unittest.TestCase):
    def test_rising_index_is_up_after_enough_bars(self):
        table = regime.table(rising())
        self.assertTrue((table["trend"].iloc[:49] == "unknown").all())  # not enough bars for the 50-day average
        self.assertEqual(table["trend"].iloc[-1], "up")
        self.assertEqual(regime.table(falling())["trend"].iloc[-1], "down")

    def test_flat_index_is_chop(self):
        self.assertEqual(regime.table(bars("SPY", [100.0] * 80))["trend"].iloc[-1], "chop")

    def test_vix_buckets(self):
        spy = rising(3)
        vix = bars("VIX", [12.0, 20.0, 30.0])
        self.assertEqual(regime.table(pd.concat([spy, vix]))["vol"].tolist(), ["calm", "normal", "stressed"])
        self.assertEqual(regime.table(spy)["vol"].tolist(), ["unknown"] * 3)

    def test_no_index_bars_gives_empty_table(self):
        self.assertTrue(regime.table(bars("AAPL", [1.0, 2.0])).empty)
        self.assertTrue(regime.table(pd.DataFrame()).empty)


class AsOfTests(unittest.TestCase):
    def test_uses_the_close_strictly_before_the_day(self):
        table = regime.table(pd.concat([rising(60), bars("VIX", [12.0] * 59 + [30.0])]))
        last_day = table["bar_date"].iloc[-1]
        self.assertEqual(regime.as_of(table, last_day).vol, "calm")  # the same day's close is not known yet
        self.assertEqual(regime.as_of(table, "2099-01-01").vol, "stressed")
        self.assertIsNone(regime.as_of(table, table["bar_date"].iloc[0]).as_of)
        self.assertEqual(regime.as_of(pd.DataFrame(), "2026-01-01").trend, "unknown")

    def test_summary(self):
        state = regime.as_of(regime.table(pd.concat([rising(), bars("VIX", [18.0] * 80)])), "2099-01-01")
        text = state.summary()
        self.assertIn("SPY", text)
        self.assertIn("up trend", text)
        self.assertIn("above its 50-day average", text)
        self.assertIn("VIX 18.0 (normal)", text)
        self.assertIn("Market regime unknown", regime.Regime().summary())


class AlignmentTests(unittest.TestCase):
    def test_alignment(self):
        self.assertEqual(regime.alignment("up", 1), "with")
        self.assertEqual(regime.alignment("up", -1), "against")
        self.assertEqual(regime.alignment("down", -1), "with")
        self.assertEqual(regime.alignment("down", 1), "against")
        self.assertEqual(regime.alignment("chop", 1), "chop")
        self.assertEqual(regime.alignment("unknown", -1), "unknown")
        self.assertEqual(regime.alignment("up", 0), "unknown")

    def test_add_features_tags_calls_from_the_prior_close(self):
        table = regime.table(pd.concat([rising(), bars("VIX", [30.0] * 80)]))
        calls = pd.DataFrame([
            {"source": "x", "author_key": "a", "ticker": "NVDA", "direction": 1, "call_date": "2099-01-01", "message_id": "1"},
            {"source": "x", "author_key": "b", "ticker": "NVDA", "direction": -1, "call_date": "2099-01-01", "message_id": "2"},
            {"source": "x", "author_key": "c", "ticker": "NVDA", "direction": 1, "call_date": "2026-01-02", "message_id": "3"},
        ])
        featured = scorecard.add_features(calls, calls, pd.DataFrame(), table)
        self.assertEqual(featured["with_market"].tolist(), ["with", "against", "unknown"])
        self.assertEqual(featured["vol_regime"].tolist(), ["stressed", "stressed", "stressed"])  # VIX known from day one
        untagged = scorecard.add_features(calls, calls, pd.DataFrame())
        self.assertEqual(set(untagged["with_market"]) | set(untagged["vol_regime"]), {"unknown"})
        self.assertIn("with_market", scorecard.FEATURES)
        self.assertIn("vol_regime", scorecard.FEATURES)


class MarketStateTests(unittest.TestCase):
    def test_state_rules(self):
        self.assertEqual(regime.market_state("up", "normal", "normal", "steady"), "calm")
        self.assertEqual(regime.market_state("up", "calm", "normal", "unknown"), "calm")  # no rates data: not a jump
        self.assertEqual(regime.market_state("up", "calm", "normal", "jump"), "choppy")
        self.assertEqual(regime.market_state("up", "stressed", "normal", "steady"), "stressed")
        self.assertEqual(regime.market_state("chop", "normal", "spike", "steady"), "stressed")
        self.assertEqual(regime.market_state("down", "normal", "normal", "jump"), "stressed")
        self.assertEqual(regime.market_state("down", "normal", "normal", "steady"), "choppy")
        self.assertEqual(regime.market_state("unknown", "unknown", "unknown", "jump"), "unknown")
        self.assertEqual(regime.market_state("unknown", "normal", "normal", "steady"), "unknown")
        self.assertEqual(regime.market_state("unknown", "stressed", "unknown", "unknown"), "stressed")

    def test_table_reads_the_ten_year_yield(self):
        spy, vix = rising(), bars("VIX", [14.0] * 80)
        steady = bars("TNX", [4.0] * 80)
        table = regime.table(pd.concat([spy, vix, steady]))
        self.assertEqual(table["state"].iloc[-1], "calm")
        self.assertEqual(table["rates_change_bp"].iloc[-1], 0.0)
        self.assertTrue(table["rates_change_bp"].iloc[:20].isna().all())  # needs rates_days of history
        jumping = bars("TNX", [4.0] * 60 + [4.0 + 0.02 * i for i in range(1, 21)])  # +40 bp in 20 sessions
        table = regime.table(pd.concat([spy, vix, jumping]))
        self.assertAlmostEqual(table["rates_change_bp"].iloc[-1], 40.0)
        self.assertEqual(table["state"].iloc[-1], "choppy")
        times_ten = bars("TNX", [40.0] * 60 + [40.0 + 0.2 * i for i in range(1, 21)])  # an older feed: 42.5 = 4.25%
        self.assertAlmostEqual(regime.table(pd.concat([spy, vix, times_ten]))["rates_change_bp"].iloc[-1], 40.0)
        self.assertTrue(regime.table(pd.concat([spy, vix]))["rates"].isna().all())
        self.assertEqual(regime.symbols(), ["SPY", "VIX", "TNX"])

    def test_stressed_vix_and_summary(self):
        table = regime.table(pd.concat([falling(), bars("VIX", [30.0] * 80), bars("TNX", [4.0] * 80)]))
        state = regime.as_of(table, "2099-01-01")
        self.assertEqual(state.state, "stressed")
        self.assertIn("10-year yield 4.00% (+0 bp in 20 days)", state.summary())

    def test_state_tag_uses_the_close_before_the_call(self):
        vix = bars("VIX", [14.0] * 79 + [40.0])
        table = regime.table(pd.concat([rising(), vix]))
        last = table["bar_date"].iloc[-1]
        self.assertEqual(regime.state_tag(table, [last, "2099-01-01"]), ["calm", "stressed"])
        self.assertEqual(regime.state_tag(pd.DataFrame(), ["2099-01-01"]), ["unknown"])


def tagged(state, direction, returns):
    return pd.DataFrame({"market_state": state, "direction": direction, "exc_10d": returns})


class ByStateTests(unittest.TestCase):
    def setUp(self):
        losing_longs = tagged("stressed", 1, [-3.0, -2.0, -4.0, 1.0] * 6)  # 24 calls, mean -2%
        winning_shorts = tagged("stressed", -1, [2.0, 3.0, -1.0] * 8)
        calm_longs = tagged("calm", 1, [1.0, 2.0, -1.0] * 8)
        self.outcomes = pd.concat([losing_longs, winning_shorts, calm_longs, tagged("unknown", 1, [9.0])],
                                  ignore_index=True)

    def test_by_state_counts_each_side(self):
        stats = regime.by_state(self.outcomes, "exc_10d").set_index(["state", "side"])
        self.assertEqual(stats.loc[("stressed", "long"), "n"], 24)
        self.assertAlmostEqual(stats.loc[("stressed", "long"), "avg_return_pct"], -2.0)
        self.assertAlmostEqual(stats.loc[("stressed", "long"), "hit_rate"], 0.25)
        self.assertEqual(stats.loc[("choppy", "long"), "n"], 0)
        self.assertEqual(int(stats["n"].sum()), 72)  # the unknown-state call is left out
        self.assertTrue(regime.by_state(pd.DataFrame(), "exc_10d").empty)

    def test_muted_sides(self):
        stats = regime.by_state(self.outcomes, "exc_10d")
        muted = regime.muted_sides(stats, "stressed")
        self.assertEqual(list(muted), ["long"])
        self.assertIn("-2.00% over 24 calls", muted["long"])
        self.assertEqual(regime.muted_sides(stats, "calm"), {})
        self.assertEqual(regime.muted_sides(stats, "unknown"), {})
        few = regime.by_state(tagged("stressed", 1, [-3.0] * 5 + [-2.0] * 5), "exc_10d")
        self.assertEqual(regime.muted_sides(few, "stressed"), {})  # too few calls to mute

    def test_signals_by_state(self):
        outcomes = self.outcomes.assign(ret_10d=self.outcomes["exc_10d"], source="x")
        table = regime.signals_by_state(outcomes, 10)
        row = table[(table["feature"] == "Source") & (table["bucket"] == "x")].iloc[0]
        self.assertEqual(row["stressed_n"], 48)
        self.assertEqual(row["calm_n"], 24)
        self.assertTrue(pd.isna(row["choppy_n"]))
        self.assertTrue(regime.signals_by_state(pd.DataFrame(), 10).empty)


class SafetyFlagTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "regime.db"
        with contextlib.closing(medallion.connect(self.path)) as db:
            medallion.init_schema(db)
            stocktwits_store.ensure_schema(db)
            market_data.ensure_schema(db)
        self.frame = pd.DataFrame([
            {"ticker": "ZZZ", "direction": "long", "entry": "10", "target": "12", "stop": "9"},
            {"ticker": "YYY", "direction": "short", "entry": "10", "target": "8", "stop": "11"},
        ])
        self.down = regime.Regime("2026-12-09", "down")

    def test_market_flag(self):
        self.assertIn("Against market (long in a SPY down trend)", safety.market_flag("long", self.down))
        self.assertIsNone(safety.market_flag("short", self.down))
        self.assertIsNone(safety.market_flag("long", regime.Regime("2026-12-09", "chop")))
        self.assertIsNone(safety.market_flag("watching", self.down))

    def test_flag_is_shown_but_only_serious_with_hard_filter(self):
        out = safety.flag_frame(self.path, self.frame, today=date(2026, 12, 10), hype={}, market=self.down)
        self.assertTrue(out["safety_flags"][0].startswith("Against market"))
        self.assertEqual(out["safety_flags"][1], "")
        self.assertEqual(out["flag_count"].tolist(), [0, 0])
        strict = {**settings.regime(), "hard_filter": True}
        with patch.object(safety.settings, "regime", return_value=strict):
            out = safety.flag_frame(self.path, self.frame, today=date(2026, 12, 10), hype={}, market=self.down)
        self.assertEqual(out["flag_count"].tolist(), [1, 0])

    def test_flag_frame_reads_the_cached_regime(self):
        with contextlib.closing(medallion.connect(self.path)) as db:
            db.executemany("INSERT OR REPLACE INTO price_bars VALUES (?,?,?,?,?,?,?)",
                           falling()[market_data.BAR_COLUMNS].itertuples(index=False, name=None))
            db.commit()
        self.assertEqual(regime.current(self.path, "2099-01-01").trend, "down")
        out = safety.flag_frame(self.path, self.frame, today=date(2099, 1, 1), hype={})
        self.assertTrue(out["safety_flags"][0].startswith("Against market"))


if __name__ == "__main__":
    unittest.main()
