"""Odds of target before stop, from similar past plans, with no prices from after each post."""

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

from trade_ideas.core import market_data
from trade_ideas.core import medallion
from trade_ideas.edge import odds
from trade_ideas.edge import safety

CFG = {"odds_min_similar": 4}


def past(rows):
    """rows: (side, rr, stop_atr, outcome, r, call_date, last_date)."""
    frame = pd.DataFrame(rows, columns=["side", "rr", "stop_atr", "outcome", "r_multiple", "call_date", "last_date"])
    frame["message_id"] = [str(i) for i in range(len(frame))]
    frame["rr_bucket"] = frame["rr"].map(odds.rr_bucket)
    frame["stop_bucket"] = frame["stop_atr"].map(odds.stop_bucket)
    return frame


class BucketTests(unittest.TestCase):
    def test_buckets(self):
        self.assertEqual([odds.rr_bucket(x) for x in (1.0, 1.5, 3.0, None)],
                         ["R:R under 1.5", "R:R 1.5-2.5", "R:R 2.5+", "n/a"])
        self.assertEqual([odds.stop_bucket(x) for x in (0.5, 1.5, 2.0, float("nan"))],
                         ["stop under 1 ATR", "stop 1-2 ATRs", "stop 2+ ATRs", "n/a"])

    def test_atr_uses_closes_before_the_day(self):
        days = pd.bdate_range("2026-11-02", periods=20).strftime("%Y-%m-%d")
        closes = np.array([100.0] * 19 + [200.0])
        bars = pd.DataFrame({"symbol": "A", "bar_date": days, "open": closes, "high": closes + 1, "low": closes - 1,
                             "close": closes})
        self.assertAlmostEqual(odds.atr_before(bars, days[-1]), 2.0)  # the jump on the day itself isn't seen
        self.assertGreater(odds.atr_before(bars, "2099-01-01"), 2.0)
        self.assertIsNone(odds.atr_before(bars, days[5]))  # not enough bars yet


class HistoryTests(unittest.TestCase):
    def test_keeps_filled_plans_with_a_target_and_stop_that_ended(self):
        days = pd.bdate_range("2026-10-01", periods=40).strftime("%Y-%m-%d")
        bars = pd.DataFrame({"symbol": "A", "bar_date": days, "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0})
        replayed = pd.DataFrame([
            {"message_id": "1", "ticker": "A", "side": "long", "entry": 100, "target": 110, "stop": 96,
             "call_date": days[30], "outcome": "Target hit", "r_multiple": 2.5, "last_date": days[33]},
            {"message_id": "2", "ticker": "A", "side": "short", "entry": 100, "target": 90, "stop": 104,
             "call_date": days[30], "outcome": "Open", "r_multiple": None, "last_date": days[39]},
            {"message_id": "3", "ticker": "A", "side": "long", "entry": 100, "target": None, "stop": 96,
             "call_date": days[30], "outcome": "Stopped out", "r_multiple": -1.0, "last_date": days[31]},
        ])
        out = odds.history(replayed, replayed, bars)
        self.assertEqual(out["message_id"].tolist(), ["1"])
        row = out.iloc[0]
        self.assertAlmostEqual(row["rr"], 2.5)
        self.assertAlmostEqual(row["stop_atr"], 2.0)  # 4% stop, 2% ATR
        self.assertEqual((row["rr_bucket"], row["stop_bucket"]), ("R:R 2.5+", "stop 2+ ATRs"))
        self.assertTrue(odds.history(pd.DataFrame(), pd.DataFrame(), bars).empty)


class EstimateTests(unittest.TestCase):
    def setUp(self):
        alike = [("long", 2.0, 1.5, "Target hit", 2.0, "2026-01-05", "2026-01-09")] * 3 + \
                [("long", 2.0, 1.5, "Stopped out", -1.2, "2026-01-05", "2026-01-09")] * 2 + \
                [("long", 2.0, 1.5, "Timed out", 0.5, "2026-01-05", "2026-01-20")]
        others = [("long", 3.0, 0.5, "Stopped out", -1.0, "2026-02-02", "2026-02-04")] * 6 + \
                 [("short", 2.0, 1.5, "Stopped out", -1.0, "2026-02-02", "2026-02-04")] * 6
        self.past = past(alike + others)

    def test_most_alike_plans_first(self):
        found = odds.estimate(self.past, "long", 2.2, 1.2, CFG)
        self.assertEqual((found.similar, found.match), (6, "same side, R:R 1.5-2.5, stop 1-2 ATRs"))
        self.assertAlmostEqual(found.target, 4 / 8)  # 3 of 6, plus one imaginary target and stop
        self.assertAlmostEqual(found.stop, 3 / 8)
        self.assertAlmostEqual(found.timeout, 1 / 8)
        self.assertEqual((found.stop_r, found.timeout_r), (-1.2, 0.5))
        self.assertAlmostEqual(found.expected_r, round(0.5 * 2.2 + 0.375 * -1.2 + 0.125 * 0.5, 2))
        self.assertIn("6 similar past plans", found.note())

    def test_loosens_the_match_when_there_are_too_few(self):
        self.assertEqual(odds.estimate(self.past, "long", 2.0, 3.0, CFG).match, "same side, R:R 1.5-2.5")
        self.assertEqual(odds.estimate(self.past, "long", 1.0, 1.0, CFG).match, "same side")
        self.assertEqual(odds.estimate(self.past, "long", 2.0, None, CFG).match, "same side, R:R 1.5-2.5")
        lonely = past([("long", 2.0, 1.5, "Target hit", 2.0, "2026-01-05", "2026-01-09")])
        self.assertEqual(odds.estimate(lonely, "short", 2.0, 1.5, CFG).match, "all plans")

    def test_no_odds_without_a_plan(self):
        self.assertIsNone(odds.estimate(self.past, None, 2.0, 1.5, CFG).target)
        self.assertIsNone(odds.estimate(self.past, "long", None, 1.5, CFG).target)
        self.assertIsNone(odds.estimate(pd.DataFrame(), "long", 2.0, 1.5, CFG).target)
        self.assertEqual(odds.Odds().note(), "")

    def test_check_uses_only_plans_that_had_ended(self):
        rows = [("long", 2.0, 1.5, "Target hit", 2.0, f"2026-01-{d:02d}", f"2026-01-{d + 2:02d}") for d in range(1, 15)]
        rows += [("long", 2.0, 1.5, "Stopped out", -1.0, "2026-01-20", "2026-03-01")]  # ends long after the newest
        rows += [("long", 2.0, 1.5, "Stopped out", -1.0, f"2026-02-{d:02d}", f"2026-02-{d + 1:02d}") for d in range(1, 6)]
        result = odds.check(past(rows), 0.25, CFG)
        self.assertEqual(result["plans"], 5)
        self.assertEqual(result["actual"], 0.0)
        self.assertGreater(result["predicted"], 0.5)  # the older plans mostly hit, and the late stop wasn't known yet
        self.assertEqual(odds.check(past(rows[:3]), 0.3, CFG), {})


class PageTests(unittest.TestCase):
    def test_setups_shows_target_first_odds(self):
        from streamlit.testing.v1 import AppTest

        from trade_ideas.combined import combined_rankings
        from trade_ideas.pages.x import dashboard

        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "page.db"
        with contextlib.closing(medallion.connect(path)) as db:
            medallion.init_schema(db)
            market_data.ensure_schema(db)
            combined_rankings.ensure_schema(db)
            db.execute("INSERT INTO combined_ranking_jobs (job_id,created_at,model,x_count,st_count,status) "
                       "VALUES ('j','2026-12-08T15:00:00+00:00','m',1,0,'completed')")
            db.execute("INSERT INTO combined_ranking_items (job_id,rank,source,message_id,ticker,direction,entry,target,"
                       "stop,author,url,thesis,created_at,score,rationale) VALUES ('j',1,'x','1','AAA','long','100','110',"
                       "'95','@pro','https://x.com/pro/status/1','t','2026-12-01T13:00:00Z',80,'r')")
            days = pd.bdate_range(end=date.today(), periods=25).strftime("%Y-%m-%d")
            db.executemany("INSERT INTO price_bars VALUES (?,?,?,?,?,?,?)",
                           [("AAA", d, 99.5, 101.5, 97.5, 99.5, 1e6) for d in days])
            db.commit()
        day = pd.Timestamp("2026-01-05")
        rows = [("long", 2.0, 1.5, "Stopped out" if i % 4 == 3 else "Target hit", -1.0 if i % 4 == 3 else 2.0,
                 (day + pd.Timedelta(days=i)).date().isoformat(), (day + pd.Timedelta(days=i + 2)).date().isoformat())
                for i in range(40)]  # 30 targets, 10 stops
        dashboard.load.clear()
        with patch.dict(os.environ, {"DB_PATH": str(path)}), patch.object(safety, "hype_tickers", return_value={}), \
                patch.object(odds, "history", return_value=past(rows)):
            at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "trade_ideas/pages/edge/setups_page.py"),
                                   default_timeout=60)
            at.session_state["setups_all_columns"] = True  # the odds columns are in the full table
            at.run()
        self.assertEqual(len(at.exception), 0, at.exception)
        table = at.dataframe[0].value
        self.assertAlmostEqual(table["target_first"].iloc[0], round(31 / 42 * 100))
        self.assertGreater(table["exp_r"].iloc[0], 0)
        metric = next(m for m in at.metric if m.label == "Target before stop")
        self.assertEqual(metric.value, f"{round(31 / 42 * 100):.0f}%")
        self.assertTrue(any("odds said" in c.value for c in at.caption))


if __name__ == "__main__":
    unittest.main()
