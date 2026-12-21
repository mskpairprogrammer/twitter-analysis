"""The pullback check (edge/pullback.py): a daily-bar version of the Robbins Cup order-flow pullback, its use in
Signal lab, the Trade journal checklist, the every-stock replay and the losing-streak pause."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from trade_ideas.edge import evidence
from trade_ideas.edge import flow_journal
from trade_ideas.edge import pullback
from trade_ideas.edge import scorecard

CFG = {"profile_days": 10}


def pullback_bars(symbol="AAA", test_volume=9e6, last=(92.6, 93.0, 92.0, 92.8, 1.2e6)):
    """An up-leg from 50 to 100 (heavy volume near the top), a five-bar pullback into the 0.705-0.886 pocket,
    a test bar with a long lower wick on high volume, then (`last`) a bar that holds its low and closes up."""
    closes = list(np.linspace(50, 100, 70))
    rows = [(c, c * 1.005, c * 0.995, c, 8e6 if i >= 60 else 1e6) for i, c in enumerate(closes)]
    rows += [(c + 0.5, c + 0.8, c - 0.3, c, 0.5e6) for c in (98, 96.5, 95, 94, 93)]
    rows.append((92.6, 92.9, 91.2, 92.5, test_volume))
    if last:
        rows.append(last)
    days = pd.bdate_range("2025-01-01", periods=len(rows)).strftime("%Y-%m-%d")
    return pd.DataFrame({"symbol": symbol, "bar_date": days, "open": [r[0] for r in rows],
                         "high": [r[1] for r in rows], "low": [r[2] for r in rows], "close": [r[3] for r in rows],
                         "volume": [r[4] for r in rows]})


class CheckTests(unittest.TestCase):
    def test_all_four_steps_pass(self):
        found = pullback.check(pullback_bars(), "long", cfg=CFG)
        self.assertEqual(found.verdict, "pass", found.missing)
        self.assertTrue(found.trend and found.in_pocket)
        self.assertEqual((found.location, found.confirmation), ("discount", "double failure"))
        self.assertEqual(found.target, 100.5)  # the swing high
        self.assertLess(found.stop, 91.2)      # below the low where sellers failed
        self.assertGreaterEqual(found.rr, 1.5)
        self.assertTrue(found.text.startswith("✅ Pass"))

    def test_test_bar_alone_is_a_single_failure_and_partial(self):
        found = pullback.check(pullback_bars(last=None), "long", cfg=CFG)
        self.assertEqual(found.confirmation, "single failure")
        self.assertEqual(found.verdict, "partial")
        self.assertIn("no second failure", found.missing)

    def test_taking_the_test_low_cancels_the_confirmation(self):
        found = pullback.check(pullback_bars(last=(92.0, 92.3, 91.5, 92.1, 1e6)), "long", cfg=CFG)
        self.assertNotEqual(found.confirmation, "double failure")
        self.assertNotEqual(found.verdict, "pass")

    def test_quiet_test_bar_is_no_failure(self):
        found = pullback.check(pullback_bars(test_volume=0.5e6), "long", cfg=CFG)
        self.assertEqual(found.confirmation, "none")

    def test_close_beyond_the_deep_level_is_broken_and_fails(self):
        found = pullback.check(pullback_bars(), "long", price=88.0, cfg=CFG)
        self.assertTrue(found.broken)
        self.assertEqual(found.verdict, "fail")

    def test_short_against_the_uptrend_fails(self):
        found = pullback.check(pullback_bars(), "short", cfg=CFG)
        self.assertFalse(found.trend)
        self.assertEqual(found.verdict, "fail")

    def test_mirror_image_passes_for_a_short(self):
        bars = pullback_bars()
        flipped = bars.assign(open=200 - bars["open"], high=200 - bars["low"], low=200 - bars["high"],
                              close=200 - bars["close"])
        self.assertEqual(pullback.check(flipped, "short", cfg=CFG).verdict, "pass")

    def test_too_little_history_or_no_side_is_blank(self):
        self.assertEqual(pullback.check(pullback_bars().tail(30), "long", cfg=CFG).verdict, "n/a")
        self.assertEqual(pullback.check(pullback_bars(), None).text, "")


class SignalLabTests(unittest.TestCase):
    def test_tag_uses_only_bars_before_the_call_day(self):
        bars = pullback_bars()
        last = bars["bar_date"].iloc[-1]
        after = (pd.Timestamp(last) + pd.offsets.BDay(1)).strftime("%Y-%m-%d")
        self.assertEqual(pullback.tag(bars, ["AAA", "AAA", "ZZZ"], [last, after, after], [1, 1, 1], CFG),
                         ["partial", "pass", "unknown"])
        self.assertEqual(pullback.tag(None, ["AAA"], [after], [1]), ["unknown"])

    def test_feature_is_registered_but_not_stacked(self):
        self.assertIn("pullback", scorecard.FEATURES)
        self.assertEqual(scorecard.BUCKET_ORDER["pullback"], ["fail", "partial", "pass"])
        self.assertIn("pullback", evidence.NOT_STACKED)

    def test_add_features_tags_calls(self):
        bars = pullback_bars()
        after = (pd.Timestamp(bars["bar_date"].iloc[-1]) + pd.offsets.BDay(1)).strftime("%Y-%m-%d")
        calls = pd.DataFrame({"source": ["x"], "message_id": ["1"], "author_key": ["a"], "ticker": ["AAA"],
                              "call_date": [after], "direction": [1]})
        self.assertEqual(scorecard.add_features(calls, pd.DataFrame(), pd.DataFrame())["pullback"].tolist(),
                         ["unknown"])
        tagged = scorecard.add_features(calls, pd.DataFrame(), pd.DataFrame(), pullback_bars=bars)
        self.assertIn(tagged["pullback"].iloc[0], ("pass", "partial", "fail"))


class OutOfSampleTests(unittest.TestCase):
    def frame(self):
        days = pd.bdate_range("2025-01-01", periods=100).strftime("%Y-%m-%d")
        rows = []
        for i, day in enumerate(days):
            newer = i >= 70
            rows.append({"call_date": day, "pullback": "pass", "ret_10d": (-1.0 if newer else 2.0) + (i % 3) * 0.1,
                         "exc_10d": None})
            rows.append({"call_date": day, "pullback": "fail", "ret_10d": 1.0 if i % 2 else -0.5, "exc_10d": None})
        return pd.DataFrame(rows)

    def test_split_by_date_and_flag_a_signal_that_stopped_working(self):
        table = scorecard.oos_table(self.frame(), 10, "raw", 0.3, 20)
        self.assertEqual(table.attrs["cutoff"], pd.bdate_range("2025-01-01", periods=100)[70].strftime("%Y-%m-%d"))
        row = table[table["bucket"] == "pass"].iloc[0]
        self.assertEqual((row["is_n"], row["oos_n"]), (70, 30))
        self.assertGreater(row["is_avg_pct"], 0)
        self.assertLess(row["oos_avg_pct"], 0)
        self.assertEqual(row["is_win"], 1.0)
        self.assertTrue(row["reads"].startswith("⚠️ gone"))
        steady = table[table["bucket"] == "fail"].iloc[0]
        self.assertEqual(steady["reads"], "✅ held up")
        self.assertAlmostEqual(steady["is_pf"], 35 * 1.0 / (35 * 0.5), places=2)

    def test_readings(self):
        self.assertEqual(scorecard.oos_reading(5, 1, 2, 30, 1, 2, 20), "too few calls")
        self.assertEqual(scorecard.oos_reading(30, -1, 0.5, 30, 1, 2, 20), "no edge to begin with")
        self.assertEqual(scorecard.oos_reading(30, 2, 2.5, 30, 0.8, 1.4, 20), "⚠️ dropped a lot")
        self.assertEqual(scorecard.oos_reading(30, 2, 2.0, 30, 1.5, 1.8, 20), "✅ held up")

    def test_empty(self):
        self.assertTrue(scorecard.oos_table(pd.DataFrame(), 10).empty)


class JournalTests(unittest.TestCase):
    def test_fields_before_the_trade_day(self):
        bars = pullback_bars()
        after = (pd.Timestamp(bars["bar_date"].iloc[-1]) + pd.offsets.BDay(1)).strftime("%Y-%m-%d")
        fields = pullback.fields_before(bars, "long", after, CFG)
        self.assertEqual(fields, {"location": "discount", "fib_pocket": "yes", "confirmation": "double failure"})
        self.assertTrue(set(fields.items()) <= {(k, v) for k in fields for v in flow_journal._CHOICES[k]})
        self.assertEqual(pullback.fields_before(bars, "long", bars["bar_date"].iloc[0]), {})
        self.assertEqual(pullback.fields_before(None, "long", after), {})

    def test_steps_by_result(self):
        frame = pd.DataFrame({"pnl": [100, 50, -80, -20, None], "location": ["discount", "discount", "value",
                                                                             "discount", "discount"],
                              "fib_pocket": [None] * 5, "confirmation": [None] * 5, "gamma_regime": [None] * 5})
        table = flow_journal.steps_by_result(frame)
        row = table[table["step"] == "Entry at a discount"].iloc[0]
        self.assertEqual(row["trades"], 4)
        self.assertEqual((row["in_winners"], row["in_losers"]), (1.0, 0.5))
        self.assertAlmostEqual(row["win_rate_with"], 2 / 3)
        self.assertEqual(row["win_rate_without"], 0.0)
        self.assertNotIn("Inside the 0.705-0.886 pocket", set(table["step"]))


class BacktestTests(unittest.TestCase):
    def test_pass_traded_at_next_open_to_the_target(self):
        bars = pullback_bars()
        extra = pd.DataFrame({"symbol": "AAA", "bar_date": pd.bdate_range(
            pd.Timestamp(bars["bar_date"].iloc[-1]) + pd.offsets.BDay(1), periods=3).strftime("%Y-%m-%d"),
            "open": [93.0, 96.0, 99.0], "high": [94.0, 97.0, 101.0], "low": [92.5, 95.0, 98.5],
            "close": [93.8, 96.5, 100.8], "volume": 1e6})
        trades = pullback.backtest(pd.concat([bars, extra], ignore_index=True), CFG, sides=("long",))
        self.assertEqual(len(trades), 1)
        trade = trades.iloc[0]
        self.assertEqual((trade["entry"], trade["exit"], trade["reason"]), (93.0, 100.5, "target"))
        self.assertGreater(trade["r_multiple"], 1.5)
        stats = pullback.summary(trades)
        self.assertEqual((stats["all"]["trades"], stats["all"]["win_rate"]), (1, 100.0))

    def test_gap_through_the_stop_exits_at_the_open(self):
        bars = pullback_bars()
        extra = pd.DataFrame({"symbol": "AAA", "bar_date": pd.bdate_range(
            pd.Timestamp(bars["bar_date"].iloc[-1]) + pd.offsets.BDay(1), periods=2).strftime("%Y-%m-%d"),
            "open": [93.0, 85.0], "high": [93.5, 86.0], "low": [92.6, 84.0], "close": [93.2, 85.5], "volume": 1e6})
        trade = pullback.backtest(pd.concat([bars, extra], ignore_index=True), CFG, sides=("long",)).iloc[0]
        self.assertEqual((trade["exit"], trade["reason"]), (85.0, "stop"))
        self.assertLess(trade["r_multiple"], -1)

    def test_empty_and_excluded(self):
        self.assertTrue(pullback.backtest(pd.DataFrame()).empty)
        self.assertTrue(pullback.backtest(pullback_bars(), CFG, exclude={"AAA"}).empty)
        self.assertEqual(pullback.summary(pd.DataFrame(columns=["entry_date", "r_multiple", "return_pct",
                                                                "bars_held", "side"]))["all"]["trades"], 0)


class StreakTests(unittest.TestCase):
    def test_three_losses_in_a_row_pause(self):
        results = [("2026-12-18", -1.0), ("2026-12-17", -20.0), ("2026-12-16", -0.5), ("2026-12-10", 5.0)]
        self.assertEqual(pullback.losing_streak(results, today="2026-12-21"), {"losses": 3, "since": "2026-12-16"})

    def test_a_win_since_or_old_losses_do_not(self):
        self.assertIsNone(pullback.losing_streak([("2026-12-18", 2.0), ("2026-12-17", -1), ("2026-12-16", -1),
                                                  ("2026-12-15", -1)], today="2026-12-21"))
        self.assertIsNone(pullback.losing_streak([("2026-10-01", -1), ("2026-10-02", -1), ("2026-10-03", -1)],
                                                 today="2026-12-21"))

    def test_closed_results_from_both_journals(self):
        paper = pd.DataFrame({"status": ["closed", "open"], "pnl_pct": [-2.0, 1.0],
                              "closed_at": ["2026-12-18T15:00:00Z", None]})
        real = pd.DataFrame({"status": ["closed", "closed"], "pnl": [-50.0, None],
                             "closed_at": ["2026-12-19T15:00:00Z", "2026-12-19T16:00:00Z"]})
        self.assertEqual(sorted(pullback.closed_results(paper, real)), [("2026-12-18", -2.0), ("2026-12-19", -50.0)])
        self.assertEqual(pullback.closed_results(None, pd.DataFrame()), [])


if __name__ == "__main__":
    unittest.main()
