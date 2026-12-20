"""Unusual attention: mentions against a ticker's own usual rate, and whether the price already moved."""

from __future__ import annotations

import contextlib
import os
import tempfile
import unittest
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from trade_ideas.core import market_data
from trade_ideas.core import medallion
from trade_ideas.edge import attention
from trade_ideas.edge import evidence
from trade_ideas.edge import scorecard
from trade_ideas.stocktwits import stocktwits_store

CFG = {"attention_days": 5, "attention_baseline_days": 30, "attention_ratio": 3.0, "attention_min_mentions": 3,
       "attention_late_atr": 1.5}
C = attention.config(CFG)


def bars(symbol, closes, end="2026-12-11"):
    days = pd.bdate_range(end=end, periods=len(closes)).strftime("%Y-%m-%d")
    closes = np.asarray(closes, dtype=float)
    return pd.DataFrame({"symbol": symbol, "bar_date": days, "open": closes, "high": closes * 1.01,
                         "low": closes * 0.99, "close": closes, "volume": 1e6})


def calls(rows):
    """rows: (ticker, direction, day)."""
    frame = pd.DataFrame(rows, columns=["ticker", "direction", "call_date"])
    return frame.assign(source="x", author_key=[f"a{i}" for i in range(len(frame))], message_id=frame.index.astype(str))


class RatioTests(unittest.TestCase):
    def test_ratio_counts_the_window_before_the_day(self):
        day = date(2026, 12, 11).toordinal()
        days = np.sort(np.array([day - 1, day - 2, day - 3, day - 3, day, day - 20]))  # `day` itself is excluded
        recent, usual, ratio = attention.ratio(days, day, C)
        self.assertEqual(recent, 4)
        self.assertAlmostEqual(usual, 0.5)  # one mention in the 30 days before: under the 0.5 floor
        self.assertAlmostEqual(ratio, 8.0)
        self.assertEqual(attention.ratio(np.array([], dtype=int), day, C), (0, 0.5, 0.0))

    def test_timing_buckets(self):
        self.assertEqual(attention.timing(2, 9.0, 0.2, 1, C), "usual attention")  # too few mentions
        self.assertEqual(attention.timing(6, 2.0, 0.2, 1, C), "usual attention")  # not unusual
        self.assertEqual(attention.timing(6, 4.0, 0.5, 1, C), "early")
        self.assertEqual(attention.timing(6, 4.0, 2.0, 1, C), "late")
        self.assertEqual(attention.timing(6, 4.0, -2.0, -1, C), "late")  # a short after a fall
        self.assertEqual(attention.timing(6, 4.0, -2.0, 1, C), "against the move")
        self.assertEqual(attention.timing(6, 4.0, None, 1, C), "unknown")


class TagTests(unittest.TestCase):
    def setUp(self):
        quiet = [100.0] * 40
        run_up = [100.0] * 35 + [100, 103, 106, 109, 112]  # +12% in the last sessions, ATR ~2%: about 6 ATRs
        self.prices = attention.price_table(pd.concat([bars("CALM", quiet), bars("HOT", run_up)]), CFG)

    def test_late_and_early_from_the_close_before_the_call(self):
        burst = [("HOT", 1, f"2026-12-{d:02d}") for d in (8, 9, 10, 10)] + \
                [("CALM", 1, f"2026-12-{d:02d}") for d in (8, 9, 10, 10)]
        targets = calls([("HOT", 1, "2026-12-14"), ("CALM", 1, "2026-12-14"), ("HOT", 1, "2026-11-20"),
                         ("HOT", -1, "2026-12-14")])
        with patch.object(attention.settings, "edge", return_value=CFG):
            tags = attention.tag(targets, calls(burst), self.prices)
        self.assertEqual(tags, ["late", "early", "usual attention", "against the move"])

    def test_same_day_mentions_and_closes_do_not_count(self):
        universe = calls([("HOT", 1, "2026-12-11")] * 4)  # all on the call's own day
        with patch.object(attention.settings, "edge", return_value=CFG):
            self.assertEqual(attention.tag(calls([("HOT", 1, "2026-12-11")]), universe, self.prices),
                             ["usual attention"])
        move, moved = attention.move_atr(self.prices, "HOT", "2026-12-11")  # Dec 11's own close is not used
        self.assertAlmostEqual(move, (109 / 100 - 1) * 100, places=4)

    def test_without_prices_everything_is_unknown(self):
        self.assertEqual(attention.tag(calls([("HOT", 1, "2026-12-14")]), calls([]), None), ["unknown"])
        self.assertEqual(attention.tag(calls([]), calls([]), self.prices), [])

    def test_add_features_tags_calls_and_evidence_leaves_it_out(self):
        targets = calls([("HOT", 1, "2026-12-14")])
        universe = calls([("HOT", 1, f"2026-12-{d:02d}") for d in (8, 9, 10, 10)])
        with patch.object(attention.settings, "edge", return_value={**scorecard.settings.edge(), **CFG}):
            featured = scorecard.add_features(targets, universe, pd.DataFrame(), attention_prices=self.prices)
        self.assertEqual(featured["attention"].tolist(), ["late"])
        self.assertEqual(scorecard.add_features(targets, universe, pd.DataFrame())["attention"].tolist(), ["unknown"])
        self.assertIn("attention", scorecard.FEATURES)
        self.assertIn("attention", evidence.NOT_STACKED)


class LiveTests(unittest.TestCase):
    def test_live_lists_the_busiest_tickers_first(self):
        prices = attention.price_table(pd.concat([bars("HOT", [100.0] * 35 + [100, 103, 106, 109, 112]),
                                                  bars("CALM", [100.0] * 40)]), CFG)
        today = date(2026, 12, 11)
        rows = [("HOT", 1, (today - timedelta(days=d)).isoformat()) for d in (0, 1, 1, 2, 3)]
        rows += [("CALM", 1, (today - timedelta(days=d)).isoformat()) for d in (0, 1, 2)]
        rows += [("CALM", -1, (today - timedelta(days=d)).isoformat()) for d in (1, 2, 3)]
        rows += [("CALM", 1, (today - timedelta(days=d)).isoformat()) for d in range(6, 24)]  # 18 before: 3 usual
        with patch.object(attention.settings, "edge", return_value=CFG):
            now = attention.live(calls(rows), prices, today)
        self.assertEqual(now["ticker"].tolist(), ["HOT", "CALM"])
        hot = now.iloc[0]
        self.assertEqual((hot["mentions"], hot["lean"], hot["timing"]), (5, "bullish", "late"))
        self.assertEqual(now.iloc[1]["timing"], "usual attention")  # 6 mentions against 3 usual: only 2×
        self.assertTrue(attention.live(calls([]), prices, today).empty)

    def test_split_crowd(self):
        today = date(2026, 12, 11)
        rows = [("HOT", 1, today.isoformat())] * 2 + [("HOT", -1, today.isoformat())] * 2
        with patch.object(attention.settings, "edge", return_value=CFG):
            now = attention.live(calls(rows), None, today)
        self.assertEqual(now.iloc[0]["timing"], "split crowd")


class PageTests(unittest.TestCase):
    def test_signal_lab_shows_the_attention_tab(self):
        from streamlit.testing.v1 import AppTest

        from trade_ideas.pages.x import dashboard

        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "page.db"
        today = date.today()
        frame = bars("HOT", [100.0] * 35 + [100, 103, 106, 109, 112], end=today.isoformat())
        with contextlib.closing(medallion.connect(path)) as db:
            medallion.init_schema(db)
            stocktwits_store.ensure_schema(db)
            market_data.ensure_schema(db)
            db.executemany("INSERT INTO price_bars VALUES (?,?,?,?,?,?,?)",
                           frame[market_data.BAR_COLUMNS].itertuples(index=False, name=None))
            for i in range(5):
                day = (today - timedelta(days=i % 3)).isoformat()
                db.execute("INSERT INTO silver_tips (tweet_id,author,url,text,is_trading_tip,ticker,sentiment,model,"
                           "processed_at,posted_at,market_date) VALUES (?,?,?,?,1,'HOT','bullish','m',?,?,?)",
                           (str(i), f"@a{i}", f"https://x.com/a{i}/status/{i}", "$HOT", day, day + "T15:00:00+00:00", day))
            db.commit()
        dashboard.load.clear()
        with patch.dict(os.environ, {"DB_PATH": str(path)}):
            at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "trade_ideas/pages/edge/signal_lab_page.py"),
                                   default_timeout=60).run()
        self.assertEqual(len(at.exception), 0, at.exception)
        self.assertIn("👀 Unusual attention", [t.label for t in at.tabs])
        shown = [d.value for d in at.dataframe if "timing" in d.value.columns]
        self.assertEqual(shown[0]["ticker"].tolist(), ["HOT"])
        self.assertTrue(any("**HOT** (bullish, 5 mentions" in m.value and "late" in m.value for m in at.markdown))
        # Not checked on Stocktwits yet: the button offers the unusual ticker first.
        self.assertTrue(any("Not checked yet" in i.value and "HOT" in i.value for i in at.info))
        from trade_ideas.stocktwits import attention_trends

        days = [(datetime.now(timezone.utc) - timedelta(days=26 - i)).strftime("%Y-%m-%dT00:00:00+00:00") for i in range(25)]
        attention_trends.save(path, [{"symbol": "HOT", "watchers": 500,
                                      "volume": [{"time": d, "value": 20 if i < 20 else 60} for i, d in enumerate(days)]}],
                              datetime.now(timezone.utc))
        with patch.dict(os.environ, {"DB_PATH": str(path)}):
            at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "trade_ideas/pages/edge/signal_lab_page.py"),
                                   default_timeout=60).run()
        self.assertEqual(len(at.exception), 0, at.exception)
        line = next(m.value for m in at.markdown if m.value.startswith("- **HOT** 📈 building"))
        self.assertIn("chatter 📈 building (20 → 60)", line)
        self.assertIn("watchers 🆕 first count (500)", line)
        self.assertIn("your feeds: late", line)


if __name__ == "__main__":
    unittest.main()
