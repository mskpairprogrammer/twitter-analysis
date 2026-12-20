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

    @staticmethod
    def ohlc(symbol: str, closes: list[float], *, opens=None, lows=None, highs=None, spread=1.0) -> pd.DataFrame:
        n = len(closes)
        return pd.DataFrame({
            "symbol": symbol, "bar_date": CALENDAR[:n], "close": closes,
            "open": opens or closes, "low": lows or [c - spread for c in closes],
            "high": highs or [c + spread for c in closes],
        })

    def test_open_trades_are_marked_daily_so_the_drawdown_shows_the_dip(self):
        # Buy at 100 on day 0's close; it sinks to 80 on day 3 and finishes at 110 on day 5.
        closes = [100, 95, 90, 80, 100, 110] + [110] * 24
        bars = pd.concat([self.ohlc("AAA", closes), self.ohlc("SPY", [100.0] * 30)])
        calls = frame(call(0, "a", 10.0))
        result = strategy.backtest(calls, bars, strategy.Rule(max_positions=1, slippage_bps=0))
        self.assertTrue(result["marked"])
        self.assertAlmostEqual(result["stats"]["total_pct"], 10.0)  # the end is the same as before
        self.assertAlmostEqual(result["curve"].loc[CALENDAR[3]], 80.0)
        self.assertAlmostEqual(result["stats"]["max_dd_pct"], -20.0)
        # Without the stock's bars the curve only moves at the exit, as before.
        closed_only = strategy.backtest(calls, self.ohlc("SPY", [100.0] * 30),
                                        strategy.Rule(max_positions=1, slippage_bps=0))
        self.assertFalse(closed_only["marked"])
        self.assertEqual(closed_only["stats"]["max_dd_pct"], 0.0)

    def test_an_atr_stop_exits_at_the_stop_and_a_gap_exits_at_the_open(self):
        flat = [100.0] * 16  # 15 quiet sessions: true range 2 (high 101, low 99), so ATR = 2
        spy = self.ohlc("SPY", [100.0] * 30)
        # A long entered at day 15's close, stop 1 ATR below = 98. Day 16 trades down to 97: out at 98.
        touch = self.ohlc("AAA", flat + [99, 99, 99, 99, 99] + [99] * 9, lows=[99] * 16 + [97] + [98.5] * 13)
        result = strategy.backtest(frame(call(15, "a", -1.0)), pd.concat([touch, spy]),
                                   strategy.Rule(max_positions=1, slippage_bps=0, stop_atr=1.0))
        trade = result["trades"].iloc[0]
        self.assertTrue(trade["stopped"])
        self.assertEqual(trade["exit_date"], CALENDAR[16])
        self.assertAlmostEqual(trade["pnl_pct"], -2.0)
        # Same stop, but day 16 opens at 95, below it: the loss is the gap, not the stop.
        gap = self.ohlc("AAA", flat + [95] * 14, opens=flat + [95] * 14, lows=[99] * 16 + [94] * 14)
        result = strategy.backtest(frame(call(15, "a", -5.0)), pd.concat([gap, spy]),
                                   strategy.Rule(max_positions=1, slippage_bps=0, stop_atr=1.0))
        self.assertAlmostEqual(result["trades"].iloc[0]["pnl_pct"], -5.0)

    def test_the_stop_waits_for_the_next_bar_after_a_close_entry_but_not_after_an_open_entry(self):
        flat = [100.0] * 16
        spy = self.ohlc("SPY", [100.0] * 30)
        lows = [99] * 15 + [97] + [99.5] * 14  # only the fill day dips below the stop
        bars = pd.concat([self.ohlc("AAA", flat + [101] * 14, lows=lows), spy])
        rule = strategy.Rule(max_positions=2, slippage_bps=0, stop_atr=1.0)
        trades = strategy.backtest(frame(call(15, "a", 1.0), call(15, "b", 1.0, ticker="AAA", mode="open")),
                                   bars, rule)["trades"].set_index("author")
        self.assertFalse(trades.loc["a", "stopped"])  # bought at the close: the dip came before the fill
        self.assertTrue(trades.loc["b", "stopped"])   # bought at the open: the dip came after it

    def test_a_short_stop_and_a_hedged_stop(self):
        flat = [100.0] * 16
        stock = self.ohlc("AAA", flat + [103] * 14, opens=flat + [101.5] * 14, highs=[101] * 16 + [103.5] * 14)
        spy = self.ohlc("SPY", flat + [101] * 14)
        rule = strategy.Rule(max_positions=1, slippage_bps=0, stop_atr=1.0, basis="excess")
        calls = frame(call(15, "a", -3.0, direction=-1))
        trade = strategy.backtest(calls, pd.concat([stock, spy]), rule)["trades"].iloc[0]
        self.assertTrue(trade["stopped"])
        # Stopped at 102 on day 16 (short: -2%), while SPY rose 1%: hedged, the short earned -2% + 1% = -1%.
        self.assertAlmostEqual(trade["pnl_pct"], -1.0)

    def test_a_call_too_new_for_an_atr_is_skipped_not_held_without_a_stop(self):
        spy = self.ohlc("SPY", [100.0] * 30)
        # AAA's bars start on day 10: at a day-15 entry there are only 5 sessions before the fill.
        young = self.ohlc("AAA", [100.0] * 30, lows=[90.0] * 30).iloc[10:]
        calls = frame(call(15, "a", -9.0))
        stopped = strategy.backtest(calls, pd.concat([young, spy]),
                                    strategy.Rule(max_positions=1, slippage_bps=0, stop_atr=1.0))["trades"]
        self.assertFalse(stopped["taken"].iloc[0])
        self.assertIn("no stop", stopped["skip"].iloc[0])
        # Without a stop in the rule the same call trades as before.
        plain = strategy.backtest(calls, pd.concat([young, spy]), strategy.Rule(max_positions=1, slippage_bps=0))
        self.assertTrue(plain["trades"]["taken"].iloc[0])

    def test_a_stopped_trade_frees_its_slot_early(self):
        flat = [100.0] * 16
        spy = self.ohlc("SPY", [100.0] * 30)
        aaa = self.ohlc("AAA", flat + [97] * 14, lows=[99] * 16 + [96] * 14)
        bbb = self.ohlc("BBB", [100.0] * 30)
        calls = frame(call(15, "a", -3.0), call(17, "b", 0.0, ticker="BBB"))
        bars = pd.concat([aaa, bbb, spy])
        held = strategy.backtest(calls, bars, strategy.Rule(max_positions=1, slippage_bps=0))["trades"]
        self.assertEqual(held.set_index("author").loc["b", "skip"], "account full")
        stopped = strategy.backtest(calls, bars, strategy.Rule(max_positions=1, slippage_bps=0, stop_atr=1.0))
        self.assertTrue(stopped["trades"].set_index("author").loc["b", "taken"])

    def test_folds_run_each_stretch_alone_and_say_whether_it_beat_the_benchmark(self):
        bars = pd.DataFrame({"symbol": "SPY", "bar_date": CALENDAR, "close": [100.0] * 30})
        calls = frame(*[call(i, f"a{i}", 2.0 if i < 12 else -2.0, ticker=f"T{i}") for i in range(0, 24, 3)])
        folds = strategy.backtest(calls, bars, strategy.Rule(slippage_bps=0, folds=4))["folds"]
        self.assertEqual(list(folds["period"]), ["1 of 4", "2 of 4", "3 of 4", "4 of 4"])
        self.assertEqual(folds["trades"].tolist(), [2, 2, 2, 2])
        self.assertEqual(folds["beat_benchmark"].tolist(), [True, True, False, False])
        few = strategy.backtest(frame(call(0, "a", 1.0)), bars, strategy.Rule(slippage_bps=0, folds=4))["folds"]
        self.assertTrue(few.empty)

    def test_a_hedged_stop_with_no_benchmark_bar_skips_the_call_instead_of_holding_it_unstopped(self):
        # No SPY bars at all: the calendar falls back to the stock's days, but nothing can hedge the marks.
        stock = self.ohlc("AAA", [100.0] * 16 + [95.0] * 14, lows=[99.0] * 16 + [90.0] * 14)
        rule = strategy.Rule(max_positions=1, slippage_bps=0, stop_atr=1.0, basis="excess")
        trades = strategy.backtest(frame(call(15, "a", -5.0)), stock, rule)["trades"]
        self.assertFalse(trades["taken"].iloc[0])
        self.assertIn("no stop", trades["skip"].iloc[0])

    def test_folds_never_run_an_empty_stretch_when_calls_bunch_on_one_day(self):
        bars = pd.DataFrame({"symbol": "SPY", "bar_date": CALENDAR, "close": [100.0] * 30})
        calls = frame(*[call(0, f"a{i}", 1.0, ticker=f"T{i}") for i in range(6)],
                      *[call(3, f"b{i}", 1.0, ticker=f"U{i}") for i in range(2)])
        folds = strategy.backtest(calls, bars, strategy.Rule(slippage_bps=0, folds=4, max_new_per_day=10))["folds"]
        self.assertEqual(list(folds["period"]), ["1 of 2", "2 of 2"])
        self.assertEqual(folds["trades"].tolist(), [6, 2])

    def test_curve_stats(self):
        stats = strategy.curve_stats(pd.Series([100.0, 110.0, 99.0, 121.0]))
        self.assertEqual(stats["total_pct"], 21.0)
        self.assertEqual(stats["max_dd_pct"], -10.0)
        self.assertIsNone(strategy.curve_stats(pd.Series([100.0]))["sharpe"])


if __name__ == "__main__":
    unittest.main()
