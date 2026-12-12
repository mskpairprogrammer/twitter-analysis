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
