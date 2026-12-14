from __future__ import annotations

import unittest
from unittest.mock import patch

import pandas as pd

from trade_ideas.core import settings
from trade_ideas.edge import strategy

CALENDAR = [d.date().isoformat() for d in pd.bdate_range("2026-11-02", periods=30)]


def call(day: int, author: str, ret: float, *, ticker: str = "AAA", direction: int = 1, mode: str = "close", **extra):
    return {"source": "x", "author": author, "author_key": author, "ticker": ticker, "direction": direction,
            "call_date": CALENDAR[day], "entry_date": CALENDAR[day], "entry_mode": mode,
            "ret_5d": ret, "exc_5d": ret - 1, "url": "", **extra}


def frame(*rows):
    return pd.DataFrame(list(rows))


class StrategyTests(unittest.TestCase):
    def setUp(self):
        cfg = {**settings.edge(), "shrinkage_calls": 0, "return_cap_pct": 15.0, "oos_fraction": 0.3}
        patcher = patch.object(settings, "edge", return_value=cfg)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_timing_matches_the_scorecard_entry_rule(self):
        timed = strategy.timing(frame(call(0, "a", 1), call(0, "b", 1, mode="open")), CALENDAR, 5)
        # A close entry exits 5 sessions later; an open entry counts its own day as the first session.
        self.assertEqual(list(timed["fill_date"]), [CALENDAR[0], CALENDAR[0]])
        self.assertEqual(list(timed["exit_date"]), [CALENDAR[5], CALENDAR[4]])
        late = strategy.timing(frame(call(28, "a", 1)), CALENDAR, 5)
        self.assertIsNone(late["exit_date"].iloc[0])  # no exit bar yet

    def test_author_record_only_counts_calls_already_closed(self):
        calls = frame(call(0, "a", 4.0), call(2, "a", 2.0), call(6, "a", 1.0), call(20, "a", 0.0))
        timed = strategy.prior_record(strategy.timing(calls, CALENDAR, 5), "ret_5d", k=0, cap=15)
        # Day 2: day 0's call is still open. Day 6: day 0's closed on day 5, day 2's closes on day 7.
        self.assertEqual(list(timed["prior_calls"]), [0, 0, 1, 3])
        self.assertEqual(list(timed["prior_score"]), [0.0, 0.0, 4.0, round(7 / 3, 3)])

    def test_account_limits_slippage_and_compounding(self):
        calls = frame(call(0, "a", 10.0, ticker="AAA"), call(0, "b", 10.0, ticker="BBB"),
                      call(0, "c", 10.0, ticker="CCC"), call(1, "d", 10.0, ticker="AAA"))
        rule = strategy.Rule(max_positions=2, max_new_per_day=5, slippage_bps=50)
        run = strategy.simulate(strategy.candidates(calls, rule, CALENDAR), rule, CALENDAR)
        trades = run["trades"]
        self.assertEqual(trades["taken"].sum(), 2)
        self.assertEqual(sorted(trades["skip"]), ["", "", "account full", "account full"])
        # Two trades, each half the account, each +10% minus 1% round-trip slippage: +9% half each = +9%.
        self.assertAlmostEqual(run["stats"]["total_pct"], 9.0)
        self.assertEqual(run["curve"].index[0], CALENDAR[0])
        self.assertEqual(run["curve"].index[-1], CALENDAR[5])
        self.assertAlmostEqual(run["stats"]["win_rate"], 1.0)

    def test_daily_limit_one_ticker_at_a_time_and_best_record_first(self):
        history = [call(0, "good", 5.0, ticker="H1"), call(0, "bad", -5.0, ticker="H2")]
        today = [call(10, "bad", 1.0, ticker="X1"), call(10, "good", 1.0, ticker="X2"),
                 call(11, "good", 1.0, ticker="X2")]
        rule = strategy.Rule(max_positions=10, max_new_per_day=1, slippage_bps=0)
        trades = strategy.simulate(strategy.candidates(frame(*history, *today), rule, CALENDAR), rule, CALENDAR)["trades"]
        by = {(r.call_date, r.author): r for r in trades.itertuples()}
        self.assertTrue(by[(CALENDAR[10], "good")].taken)
        self.assertEqual(by[(CALENDAR[10], "bad")].skip, "daily limit")
        self.assertEqual(by[(CALENDAR[11], "good")].skip, "already holding")

    def test_filters_direction_and_author_minimums(self):
        calls = frame(call(0, "a", 3.0, with_market="with"), call(0, "b", 3.0, ticker="B", with_market="against"),
                      call(1, "c", 3.0, ticker="C", direction=-1, with_market="with"),
                      call(10, "a", 1.0, ticker="D", with_market="with"))
        rule = strategy.Rule(allowed={"with_market": ["with"]}, direction="long")
        self.assertEqual(list(strategy.candidates(calls, rule, CALENDAR)["ticker"]), ["AAA", "D"])
        rule = strategy.Rule(min_prior_calls=1, min_prior_score=2.0)
        self.assertEqual(list(strategy.candidates(calls, rule, CALENDAR)["ticker"]), ["D"])
        hedged = strategy.candidates(calls, strategy.Rule(basis="excess", slippage_bps=0), CALENDAR)
        self.assertEqual(list(hedged["pnl_pct"]), [2.0, 2.0, 2.0, 0.0])

    def test_backtest_reports_benchmark_and_older_newer_periods(self):
        bars = pd.DataFrame({"symbol": "SPY", "bar_date": CALENDAR, "close": [100 + i for i in range(30)]})
        calls = frame(*[call(i, f"a{i}", 2.0, ticker=f"T{i}") for i in range(0, 20, 2)])
        result = strategy.backtest(calls, bars, strategy.Rule(slippage_bps=0))
        self.assertEqual(result["stats"]["trades"], 10)
        self.assertEqual(list(result["periods"]["period"])[:2], ["All", "Older"])
        self.assertTrue(result["periods"]["period"].iloc[2].startswith("Newer"))
        self.assertEqual(result["periods"]["trades"].tolist(), [10, 7, 3])
        self.assertAlmostEqual(result["bench"].iloc[0], 100.0)
        self.assertGreater(result["periods"]["bench_total_pct"].iloc[0], 0)

    def test_curve_stats(self):
        stats = strategy.curve_stats(pd.Series([100.0, 110.0, 99.0, 121.0]))
        self.assertEqual(stats["total_pct"], 21.0)
        self.assertEqual(stats["max_dd_pct"], -10.0)
        self.assertIsNone(strategy.curve_stats(pd.Series([100.0]))["sharpe"])


if __name__ == "__main__":
    unittest.main()
