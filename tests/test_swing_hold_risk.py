"""Swing-hold risk warnings: earnings inside a hold (backtests, journal, live flags) and ideas that move together.

Nothing here downloads: the earnings calendar is written straight into the cache and fetches are fakes."""

from __future__ import annotations

import contextlib
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from trade_ideas.combined import auto_pipeline
from trade_ideas.core import catalysts
from trade_ideas.core import earnings
from trade_ideas.core import market_data
from trade_ideas.core import short_interest
from trade_ideas.core import medallion
from trade_ideas.core import settings
from trade_ideas.edge import edge_store
from trade_ideas.edge import hold_risk
from trade_ideas.edge import idea_tracker
from trade_ideas.edge import regime
from trade_ideas.edge import risk
from trade_ideas.edge import safety
from trade_ideas.edge import scorecard
from trade_ideas.edge import setups
from trade_ideas.stocktwits import stocktwits_store


def daily(symbol, closes, start="2026-12-01", spread=0.01):
    days = pd.bdate_range(start, periods=len(closes)).strftime("%Y-%m-%d")
    return pd.DataFrame({
        "symbol": symbol, "bar_date": days, "open": closes,
        "high": [c * (1 + spread) for c in closes], "low": [c * (1 - spread) for c in closes],
        "close": closes, "volume": 50_000_000,
    })


def calendar(reports, first="2026-12-01", last="2026-12-31"):
    """A Calendar with every weekday in [first, last] fetched and the given (symbol, day, timing) reports."""
    out = hold_risk.Calendar(fetched=set(hold_risk._weekdays(first, last)))
    for symbol, day, timing in reports:
        out.reports.setdefault(symbol, []).append((day, hold_risk._timing(timing)))
    return out


class TempDb(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "hold.db"
        with contextlib.closing(medallion.connect(self.path)) as db:
            medallion.init_schema(db)
            stocktwits_store.ensure_schema(db)
            market_data.ensure_schema(db)
            earnings.ensure_schema(db)
            idea_tracker.ensure_schema(db)

    def add_bars(self, frame):
        with contextlib.closing(medallion.connect(self.path)) as db:
            db.executemany("INSERT OR REPLACE INTO price_bars VALUES (?,?,?,?,?,?,?)",
                           frame[market_data.BAR_COLUMNS].itertuples(index=False, name=None))
            db.commit()

    def add_calendar(self, first, last, reports=()):
        with contextlib.closing(medallion.connect(self.path)) as db:
            for day in hold_risk._weekdays(first, last):
                db.execute("INSERT OR REPLACE INTO earnings_fetches VALUES (?,?,?)", (day, 0.0, "ok"))
            db.executemany("INSERT OR REPLACE INTO earnings_calendar VALUES (?,?,?)",
                           [(day, symbol, timing) for symbol, day, timing in reports])
            db.commit()


class HoldWindowTests(unittest.TestCase):
    def test_the_earnings_window_covers_a_whole_plan_hold(self):
        # 3 bars to fill + 10 held + the entry day = 14 trading days, about 20 calendar days, +1 for a holiday.
        self.assertEqual(hold_risk.hold_calendar_days({"plan_fill_bars": 3, "plan_hold_bars": 10}), 21)
        self.assertEqual(hold_risk.earnings_window_days({"plan_fill_bars": 3, "plan_hold_bars": 10},
                                                        {"earnings_lookahead_days": 14}), 21)
        # A longer lookahead set by hand still wins.
        self.assertEqual(hold_risk.earnings_window_days({"plan_fill_bars": 3, "plan_hold_bars": 10},
                                                        {"earnings_lookahead_days": 30}), 30)
        self.assertGreater(hold_risk.earnings_window_days(), int(settings.safety()["earnings_lookahead_days"]))


class CrossingTests(unittest.TestCase):
    """Which reports a hold from the fill day to the last day was really exposed to."""

    def test_report_timing_at_each_end_of_the_hold(self):
        def mark(day, timing):
            return calendar([("AAA", day, timing)]).crossing("AAA", "2026-12-07", "2026-12-11")

        self.assertEqual(mark("2026-12-07", "pre market"), "")             # in the price before the fill
        self.assertEqual(mark("2026-12-07", "after hours"), "2026-12-07")  # gaps the next morning, while held
        self.assertEqual(mark("2026-12-09", "not supplied"), "2026-12-09")
        self.assertEqual(mark("2026-12-11", "pre market"), "2026-12-11")  # the gap the exit day opened on
        self.assertEqual(mark("2026-12-11", "after hours"), "")            # after the exit
        self.assertEqual(mark("2026-12-11", "not supplied"), "2026-12-11")  # unknown timing: count it
        self.assertEqual(mark("2026-12-07", None), "2026-12-07")
        self.assertEqual(mark("2026-12-14", "pre market"), "")

    def test_missing_calendar_days_are_unknown_not_clear(self):
        partial = calendar([], first="2026-12-07", last="2026-12-09")
        self.assertEqual(partial.crossing("AAA", "2026-12-07", "2026-12-11"), hold_risk.UNKNOWN)
        # A report that is known still counts even when other days are missing.
        partial.reports["AAA"] = [("2026-12-08", "before")]
        self.assertEqual(partial.crossing("AAA", "2026-12-07", "2026-12-11"), "2026-12-08")
        self.assertIsNone(partial.crossing("AAA", None, "2026-12-11"))
        self.assertIsNone(partial.crossing("AAA", "2026-12-11", "2026-12-07"))

    def test_next_report_and_coverage_sentence(self):
        cal = calendar([("AAA", "2026-12-20", "after")])
        self.assertEqual(cal.next_report("aaa", "2026-12-17", 21), "2026-12-20")
        self.assertIsNone(cal.next_report("AAA", "2026-12-21", 21))
        text = hold_risk.coverage(pd.Series(["2026-12-04", "", "unknown", None]))
        self.assertIn("1 of 3 holds crossed", text)
        self.assertIn("1 couldn't be checked", text)
        self.assertEqual(hold_risk.coverage(pd.Series([None, None])), "")


class BackfillTests(TempDb):
    def test_backfill_fetches_missing_past_days_newest_first_and_never_again(self):
        self.add_calendar("2026-12-10", "2026-12-10")  # already saved
        asked = []

        def fetch(day):
            asked.append(day)
            return [("AAA", "time-after-hours")] if day == "2026-12-08" else []

        summary = earnings.backfill(self.path, date(2026, 12, 7), date(2026, 12, 11), max_days=2, fetch=fetch, now=1.0)
        self.assertEqual(asked, ["2026-12-11", "2026-12-09"])  # newest first, the saved day skipped, capped at 2
        self.assertEqual((summary["fetched"], summary["missing"]), (2, 2))
        earnings.backfill(self.path, date(2026, 12, 7), date(2026, 12, 11), max_days=10, fetch=fetch, now=2.0)
        self.assertEqual(asked[2:], ["2026-12-08", "2026-12-07"])
        earnings.backfill(self.path, date(2026, 12, 7), date(2026, 12, 11), max_days=10, fetch=fetch, now=3.0)
        self.assertEqual(len(asked), 4)  # nothing fetched twice
        cal = hold_risk.load_calendar(self.path, ["AAA"], "2026-12-07", "2026-12-11")
        self.assertEqual(cal.reports["AAA"], [("2026-12-08", "after")])
        self.assertEqual(cal.crossing("AAA", "2026-12-07", "2026-12-11"), "2026-12-08")

    def test_backfill_stops_after_three_failures_and_saves_no_error_mark(self):
        asked = []

        def broken(day):
            asked.append(day)
            raise RuntimeError("HTTP 403")

        summary = earnings.backfill(self.path, date(2026, 11, 2), date(2026, 12, 11), max_days=30, fetch=broken)
        self.assertEqual(len(asked), 3)
        self.assertEqual(summary["fetched"], 0)
        self.assertEqual(earnings.fetched_ok(self.path, date(2026, 11, 2), date(2026, 12, 11)), set())

    def test_pipeline_backfill_follows_the_settings(self):
        asked = []
        fetch = lambda day: asked.append(day) or []  # noqa: E731
        with patch.object(settings, "safety", return_value={**settings.SAFETY_DEFAULTS, "earnings_backfill_days": 10,
                                                            "earnings_backfill_per_run": 3}):
            summary = auto_pipeline.backfill_earnings(self.path, date(2026, 12, 17), fetch=fetch)
        self.assertEqual(asked, ["2026-12-16", "2026-12-15", "2026-12-14"])  # yesterday back, 3 per run
        self.assertEqual(summary["fetched"], 3)
        with patch.object(settings, "safety", return_value={**settings.SAFETY_DEFAULTS, "earnings_backfill_per_run": 0}):
            self.assertEqual(auto_pipeline.backfill_earnings(self.path, date(2026, 12, 17), fetch=fetch)["fetched"], 0)
        self.assertEqual(len(asked), 3)

    def test_prices_step_looks_across_the_whole_hold(self):
        seen = {}

        def refresh(path, start=None, days=14, **kwargs):
            seen["days"] = days
            return {"fetched": 0, "failed": {}}

        with patch.object(auto_pipeline.market_data, "refresh", return_value={"fetched": 1, "failed": {}, "skipped": 0}), \
                patch.object(auto_pipeline.market_data, "refresh_intraday", return_value={"fetched": 0, "failed": {}}), \
                patch.object(auto_pipeline.earnings, "refresh", side_effect=refresh), \
                patch.object(auto_pipeline, "backfill_earnings",
                             return_value={"fetched": 4, "failed": {}, "missing": 9}), \
                patch.object(catalysts, "refresh", return_value={"fetched": 2, "failed": {"S&P 500 changes": "x"}}) as other, \
                patch.object(short_interest, "refresh", return_value={"fetched": 3, "failed": {}}):
            detail = auto_pipeline.run_prices(self.path, "2026-12-10", "2026-12-17")
        self.assertIn("3 short-interest reports", detail)
        self.assertEqual(seen["days"], hold_risk.earnings_window_days())
        self.assertIn("4 past earnings days (9 still to fetch)", detail)
        self.assertIn("2 catalyst lists (1 failed)", detail)
        self.assertEqual(other.call_args.kwargs["days"], hold_risk.hold_calendar_days())


class PlanBacktestTests(unittest.TestCase):
    """Author plan backtests: holds that crossed a report are marked and counted apart."""

    def plans(self):
        row = {"source": "x", "author": "@alice", "author_key": "alice", "side": "long", "entry": 100.0,
               "target": 110.0, "stop": 95.0, "score": 90, "call_date": "2026-12-01",
               "posted_at": "2026-12-01T13:00:00Z", "url": "u", "message_id": "1"}
        return pd.DataFrame([{**row, "ticker": "AAA"}, {**row, "ticker": "BBB", "message_id": "2"}])

    def test_plan_outcomes_mark_earnings_and_the_scorecard_counts_them(self):
        bars = pd.concat([daily("AAA", [100, 104, 112, 115]), daily("BBB", [100, 104, 112, 115])])
        cal = calendar([("AAA", "2026-12-02", "after hours")])
        replayed = scorecard.plan_outcomes(self.plans(), bars, cal).set_index("ticker")
        self.assertEqual(replayed.loc["AAA", "outcome"], "Target hit")
        self.assertEqual((replayed.loc["AAA", "fill_date"], replayed.loc["AAA", "last_date"]),
                         ("2026-12-01", "2026-12-03"))
        self.assertEqual(replayed.loc["AAA", "earnings_in_hold"], "2026-12-02")
        self.assertEqual(replayed.loc["BBB", "earnings_in_hold"], "")
        card = scorecard.plan_scorecard(replayed.reset_index(), min_plans=1)
        self.assertEqual(card.loc[0, "earnings_plans"], 1)
        self.assertEqual(card.loc[0, "avg_r"], card.loc[0, "avg_r_no_earnings"])  # same plan shape both times
        self.assertEqual(card.loc[0, "resolved"], 2)

    def test_without_a_calendar_outcomes_are_unchanged(self):
        bars = pd.concat([daily("AAA", [100, 104, 112, 115]), daily("BBB", [100, 104, 112, 115])])
        plain = scorecard.plan_outcomes(self.plans(), bars)
        self.assertTrue(plain["earnings_in_hold"].isna().all())
        self.assertEqual(plain["outcome"].tolist(), ["Target hit", "Target hit"])
        card = scorecard.plan_scorecard(plain, min_plans=1)
        self.assertEqual(card.loc[0, "earnings_plans"], 0)

    def test_replay_keeps_its_earlier_promises_with_the_new_last_date(self):
        gap = daily("AAA", [100, 80], spread=0.02)
        gap.loc[1, ["open", "high", "low"]] = [80, 82, 79]
        result = setups.replay_plan(gap, "long", 100.0, 110.0, 95.0, "2026-12-01")
        self.assertEqual((result.outcome, result.exit_px, result.last_date), ("Stopped out", 80.0, "2026-12-02"))
        fill_bar_target = daily("AAA", [103])
        fill_bar_target.loc[0, ["high", "low"]] = [112, 99]
        still_open = setups.replay_plan(fill_bar_target, "long", 100.0, 110.0, 95.0, "2026-12-01")
        self.assertEqual((still_open.outcome, still_open.last_date), ("Open", "2026-12-01"))
        timed = setups.replay_plan(daily("AAA", [100, 101, 102]), "long", 100.0, 130.0, 90.0, "2026-12-01", hold_for=2)
        self.assertEqual((timed.outcome, timed.fill_date, timed.last_date), ("Timed out", "2026-12-01", "2026-12-03"))
        self.assertIsNone(setups.replay_plan(daily("AAA", [120, 121]), "long", 100.0, 130.0, 90.0, "2026-12-01").last_date)


class TrackRecordTests(TempDb):
    def test_windows_and_plans_that_crossed_earnings_are_marked_and_split_out(self):
        self.add_bars(daily("SPY", [100.0] * 10))
        self.add_bars(daily("WIN", [100, 102, 104, 106, 108, 110, 112, 114, 116, 118]))
        self.add_bars(daily("LOSE", [100, 99, 98, 97, 96, 95, 94, 93, 92, 91]))
        self.add_calendar("2026-12-01", "2026-12-15", [("WIN", "2026-12-04", "time-after-hours")])
        pool = [
            {"source": "x", "message_id": "1", "ticker": "WIN", "direction": "long", "entry": "100", "target": "110",
             "stop": "95", "score": 80, "created_at": "2026-12-01T13:00:00Z", "market_date": "2026-12-01"},
            {"source": "x", "message_id": "2", "ticker": "LOSE", "direction": "long", "entry": None, "target": None,
             "stop": None, "score": 60, "created_at": "2026-12-01T13:00:00Z", "market_date": "2026-12-01"},
        ]
        idea_tracker.record_job(self.path, "job1", pool, sent={("x", "1"), ("x", "2")}, ranks={("x", "1"): 1},
                                recorded_at="2026-12-01T13:30:00+00:00")
        evaluated = idea_tracker.evaluate(self.path, horizons=[1, 5]).set_index("message_id")
        self.assertEqual(evaluated.loc["1", "earn_5d"], "2026-12-04")
        self.assertEqual(evaluated.loc["1", "earn_1d"], "")  # one day: the report came after
        self.assertEqual(evaluated.loc["2", "earn_5d"], "")
        self.assertEqual(evaluated.loc["1", "plan_outcome"], "Target hit")
        self.assertEqual(evaluated.loc["1", "plan_earnings"], "2026-12-04")
        table = idea_tracker.rank_table(evaluated.reset_index(), 5).set_index("group")
        self.assertEqual(table.loc["Top 3", "earnings_share"], 1.0)
        self.assertTrue(pd.isna(table.loc["Top 3", "avg_excess_no_earnings"]))  # every top window crossed a report
        base = table.loc[idea_tracker.BASELINE]
        self.assertEqual(base["earnings_share"], 0.5)
        self.assertAlmostEqual(base["avg_excess_no_earnings"], evaluated.loc["2", "exc_5d"], places=2)
        # The hit rate itself is untouched: the split is extra columns.
        self.assertEqual(table.loc["Top 3", "hit_rate"], 1.0)

    def test_without_a_saved_calendar_the_windows_are_unknown(self):
        self.add_bars(daily("SPY", [100.0] * 8))
        self.add_bars(daily("WIN", [100, 102, 104, 106, 108, 110, 112, 114]))
        pool = [{"source": "x", "message_id": "1", "ticker": "WIN", "direction": "long", "entry": "100",
                 "target": "110", "stop": "95", "score": 80, "created_at": "2026-12-01T13:00:00Z",
                 "market_date": "2026-12-01"}]
        idea_tracker.record_job(self.path, "job1", pool, sent={("x", "1")}, ranks={("x", "1"): 1},
                                recorded_at="2026-12-01T13:30:00+00:00")
        evaluated = idea_tracker.evaluate(self.path, horizons=[5])
        self.assertEqual(evaluated.loc[0, "earn_5d"], hold_risk.UNKNOWN)
        table = idea_tracker.rank_table(evaluated, 5).set_index("group")
        self.assertEqual(table.loc["Top 3", "earnings_share"], 0.0)  # unknown is not counted as crossed


class JournalTests(TempDb):
    def test_live_trades_get_an_earnings_note_and_open_ones_an_alert(self):
        edge_store.add_trade(self.path, ticker="OPEN", side="long", entry=100, target=130, stop=90)
        edge_store.add_trade(self.path, ticker="WAIT", side="long", entry=200, target=220, stop=190)
        edge_store.add_trade(self.path, ticker="WIN", side="long", entry=100, target=110, stop=95)
        edge_store.add_trade(self.path, ticker="CALM", side="long", entry=100, target=130, stop=90)
        entries = edge_store.journal(self.path)
        entries["created_at"] = "2026-12-01T00:00:00+00:00"
        bars = pd.concat([daily("OPEN", [100, 102, 104, 106], spread=0.002),
                          daily("WAIT", [150, 151, 152, 153], spread=0.002),
                          daily("WIN", [100, 104, 111, 112], spread=0.002),
                          daily("CALM", [100, 102, 104, 106], spread=0.002)])
        cal = calendar([("OPEN", "2026-12-15", "pre market"), ("WAIT", "2026-12-18", "after hours"),
                        ("WIN", "2026-12-02", "after hours")])
        out = edge_store.evaluate_journal(entries, bars, {"OPEN": {"price": 106.0}}, cal, today="2026-12-07")
        out = out.set_index("ticker")
        self.assertEqual(out.loc["OPEN", "earnings"], "Earnings 2026-12-15 while you hold it")
        self.assertIn("gap on the report can jump past your stop", out.loc["OPEN", "alert"])
        self.assertEqual(out.loc["WAIT", "earnings"], "Earnings 2026-12-18 inside the hold if it fills")
        self.assertTrue(pd.isna(out.loc["WAIT", "alert"]))
        self.assertEqual(out.loc["WIN", "outcome"], "Target hit")
        self.assertEqual(out.loc["WIN", "earnings"], "Held through earnings 2026-12-02")
        self.assertIn("close the journal entry", out.loc["WIN", "alert"])  # the older alert keeps priority
        self.assertTrue(pd.isna(out.loc["CALM", "earnings"]))
        # Without a calendar the journal reads exactly as before.
        plain = edge_store.evaluate_journal(entries, bars, {"OPEN": {"price": 106.0}}).set_index("ticker")
        self.assertTrue(plain["earnings"].isna().all())
        self.assertTrue(pd.isna(plain.loc["OPEN", "alert"]))

    def test_take_pass_hindsight_marks_the_report(self):
        decided = pd.DataFrame([
            {"created_at": "2026-12-01T00:00:00", "decision": "take", "ticker": "WIN", "side": "long",
             "entry": 100.0, "target": 110.0, "stop": 95.0},
        ])
        bars = daily("WIN", [100, 104, 111, 112], spread=0.002)
        reviewed = risk.review_decisions(decided, bars, calendar([("WIN", "2026-12-02", "after hours")]))
        self.assertEqual(reviewed.loc[0, "earnings_in_hold"], "2026-12-02")
        self.assertEqual(reviewed.loc[0, "hindsight"], "✅ Good take")
        self.assertIsNone(risk.review_decisions(decided, bars).loc[0, "earnings_in_hold"])


class LiveFlagTests(TempDb):
    def test_reports_past_the_lookahead_but_inside_the_hold_get_a_note_that_doesnt_rank_them_down(self):
        today = date(2026, 12, 1)
        for symbol in ("NEAR", "LATE", "FAR"):
            self.add_bars(daily(symbol, [50.0] * 25, start="2026-10-27"))
        self.add_calendar("2026-12-01", "2026-12-31", [("NEAR", "2026-12-10", "amc"), ("LATE", "2026-12-18", "bmo"),
                                                       ("FAR", "2026-12-28", "amc")])
        frame = pd.DataFrame({"ticker": ["NEAR", "LATE", "FAR"]})
        with patch("trade_ideas.edge.vol.latest", return_value={}):
            out = safety.flag_frame(self.path, frame, today=today, hype={}, market=regime.Regime()).set_index("symbol")
        self.assertEqual(out.loc["NEAR", "safety_flags"], "Earnings 2026-12-10")
        self.assertEqual(out.loc["NEAR", "flag_count"], 1)
        self.assertEqual(out.loc["LATE", "safety_flags"], "Hold may cross earnings 2026-12-18")
        self.assertEqual(out.loc["LATE", "flag_count"], 0)  # shown, but ranking and alerts are unchanged
        self.assertEqual(out.loc["FAR", "safety_flags"], "")
        moved = safety.hold_earnings_flag("2026-12-18", {"earnings_day": "2026-12-18", "earnings_move_pct": 6.0})
        self.assertEqual(moved, "Hold may cross earnings 2026-12-18, options price ±6.0%")


class MovesWithTests(unittest.TestCase):
    """Top ideas that are one bet: same direction, correlated daily returns."""

    def bars(self):
        rng = np.random.default_rng(7)
        base = rng.normal(0, 0.02, 70)
        other = rng.normal(0, 0.02, 70)
        prices = lambda r: list(100 * np.cumprod(1 + r))  # noqa: E731
        frames = [daily("NVDA", prices(base), start="2026-09-01"),
                  daily("AMD", prices(base + rng.normal(0, 0.004, 70)), start="2026-09-01"),
                  daily("SMH", prices(base + rng.normal(0, 0.004, 70)), start="2026-09-01"),
                  daily("XOM", prices(other), start="2026-09-01")]
        return pd.concat(frames)

    def ideas(self, rows):
        return pd.DataFrame([{"rank": i + 1, "ticker": t, "direction": d, "entry": None, "target": None, "stop": None}
                             for i, (t, d) in enumerate(rows)])

    def test_lower_ranked_duplicates_get_the_note_and_the_first_stays_clean(self):
        frame = self.ideas([("NVDA", "long"), ("XOM", "long"), ("AMD", "long"), ("SMH", "short"), ("NVDA", "long")])
        notes = hold_risk.moves_with(frame, self.bars(), threshold=0.7, top=10)
        self.assertEqual(notes[0], "")
        self.assertEqual(notes[1], "")  # uncorrelated
        self.assertRegex(notes[2], r"^#1 NVDA \(0\.9\d\)$")
        self.assertEqual(notes[3], "")  # a short beside correlated longs offsets them, it isn't the same bet
        self.assertEqual(notes[4], "same stock as #1 NVDA")
        summary = hold_risk.moves_with_summary(notes, top=10)
        self.assertIn("2 of the top 5 ideas move with a higher-ranked one", summary)
        self.assertEqual(hold_risk.moves_with_summary(["", ""], top=10), "")

    def test_only_the_top_ideas_are_compared_but_every_idea_is_checked_against_the_journal(self):
        frame = self.ideas([("NVDA", "long"), ("XOM", "long"), ("AMD", "long")])
        held = pd.DataFrame({"ticker": ["SMH", "XOM", "NVDA"], "side": ["long", "long", "short"],
                             "status": ["open", "closed", "watching"]})
        notes = hold_risk.moves_with(frame, self.bars(), held=held, threshold=0.7, top=2)
        self.assertRegex(notes[0], r"^your journal SMH long \(0\.9\d\)$")
        self.assertEqual(notes[1], "")  # the closed XOM trade doesn't count
        self.assertRegex(notes[2], r"^your journal SMH long \(0\.9\d\)$")  # rank 3 is past top=2: journal only
        self.assertEqual(hold_risk.moves_with(frame.iloc[0:0], self.bars()), [])

    def test_no_prices_means_no_note(self):
        frame = self.ideas([("NVDA", "long"), ("AMD", "long")])
        self.assertEqual(hold_risk.moves_with(frame, pd.DataFrame(), threshold=0.7, top=10), ["", ""])

    def test_journal_exposure_warning_is_unchanged(self):
        bars = self.bars()
        trades = pd.DataFrame({"ticker": ["NVDA", "AMD"], "side": ["long", "long"], "status": ["open", "open"],
                               "entry": [100.0, 100.0], "stop": [95.0, 95.0]})
        cfg = {**settings.RISK_DEFAULTS}
        summary = risk.exposure(trades, bars, cfg)
        self.assertEqual([p[:2] for p in summary["pairs"]], [("NVDA", "AMD")])


if __name__ == "__main__":
    unittest.main()
