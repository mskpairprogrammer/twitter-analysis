"""Track record, evidence ranking, safety flags, risk layer, alerts and intraday prices."""

import contextlib
import tempfile
import unittest
from datetime import date, datetime, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from trade_ideas.combined import alerts
from trade_ideas.combined import combined_rankings
from trade_ideas.core import earnings
from trade_ideas.edge import edge_store
from trade_ideas.edge import evidence
from trade_ideas.edge import idea_tracker
from trade_ideas.core import market_data
from trade_ideas.core import medallion
from trade_ideas.edge import hold_risk
from trade_ideas.edge import risk
from trade_ideas.core import settings
from trade_ideas.edge import safety
from trade_ideas.edge import scorecard
from trade_ideas.stocktwits import stocktwits_store


def daily(symbol, closes, start="2026-12-01", opens=None, highs=None, lows=None, volume=1_000_000):
    days = pd.bdate_range(start, periods=len(closes)).strftime("%Y-%m-%d")
    return pd.DataFrame({
        "symbol": symbol, "bar_date": days,
        "open": opens or closes, "high": highs or [c * 1.01 for c in closes],
        "low": lows or [c * 0.99 for c in closes], "close": closes, "volume": volume,
    })


class TempDb(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "tools.db"
        with contextlib.closing(medallion.connect(self.path)) as db:
            medallion.init_schema(db)
            stocktwits_store.ensure_schema(db)
            combined_rankings.ensure_schema(db)
            market_data.ensure_schema(db)
            edge_store.ensure_schema(db)

    def add_bars(self, frame):
        with contextlib.closing(medallion.connect(self.path)) as db:
            db.executemany(
                "INSERT OR REPLACE INTO price_bars VALUES (?,?,?,?,?,?,?)",
                frame[market_data.BAR_COLUMNS].itertuples(index=False, name=None),
            )
            db.commit()


class IntradayAndLiquidityTests(TempDb):
    def test_parse_intraday_keys_bars_by_utc_time_and_skips_gaps(self):
        payload = {"chart": {"result": [{"timestamp": [1796832000, 1796832300, 1796832600], "indicators": {"quote": [
            {"open": [10, 11, None], "high": [10.5, 11.5, None], "low": [9.5, 10.5, None],
             "close": [10.2, 11.2, None], "volume": [100, 200, None]}]}}]}}
        frame = market_data.parse_intraday(payload)
        self.assertEqual(len(frame), 2)
        self.assertTrue(frame["ts"].iloc[0].endswith("+00:00"))

    def test_refresh_intraday_caches_and_skips_fresh_symbols(self):
        bars = pd.DataFrame({"ts": ["2026-12-08T15:00+00:00"], "open": [1.0], "high": [1.0], "low": [1.0],
                             "close": [1.0], "volume": [1.0]})
        calls = []

        def fetch(symbol, interval, timeout):
            calls.append(symbol)
            if symbol == "BAD":
                raise market_data.MarketDataError("symbol not found")
            return bars

        first = market_data.refresh_intraday(self.path, ["AAA", "BAD"], fetch=fetch, now=1000.0)
        self.assertEqual((first["fetched"], list(first["failed"])), (1, ["BAD"]))
        second = market_data.refresh_intraday(self.path, ["AAA", "BAD"], fetch=fetch, now=1060.0)
        self.assertEqual(second["skipped"], 2)  # fresh, and a failure waits an hour before retrying
        self.assertEqual(len(market_data.load_intraday(self.path, ["AAA"])), 1)

    def test_liquidity_uses_recent_dollar_volume(self):
        liq = market_data.liquidity(daily("A", [2.0] * 25, volume=1000))
        self.assertEqual((liq["close"], liq["avg_dollar_volume"]), (2.0, 2000.0))
        self.assertIsNone(market_data.liquidity(pd.DataFrame())["close"])


class EntryTimingTests(unittest.TestCase):
    def test_market_hours_are_new_york_time_even_with_chicago_days(self):
        with patch.object(medallion.settings, "market_timezone", return_value="America/Chicago"):
            # 14:45 UTC = 9:45 New York (session open) but 8:45 Chicago.
            self.assertEqual(scorecard.entry_timing("2026-12-08T14:45:00Z", "2026-12-08"), ("2026-12-08", "close"))
            # 14:15 UTC = 9:15 New York: before the bell, so the day's open.
            self.assertEqual(scorecard.entry_timing("2026-12-08T14:15:00Z", "2026-12-08"), ("2026-12-08", "open"))


class EarningsTests(TempDb):
    def test_refresh_caches_days_and_upcoming_finds_the_first_report(self):
        seen = []

        def fetch(day):
            seen.append(day)
            return [("AAPL", "after close")] if day == "2026-12-10" else []

        summary = earnings.refresh(self.path, date(2026, 12, 8), days=4, fetch=fetch, now=0.0)
        self.assertEqual(summary["fetched"], 4)  # Tue-Fri; the weekend is skipped
        self.assertEqual(earnings.upcoming(self.path, ["AAPL", "MSFT"], date(2026, 12, 8), 14), {"AAPL": "2026-12-10"})
        earnings.refresh(self.path, date(2026, 12, 8), days=4, fetch=fetch, now=60.0)
        self.assertEqual(len(seen), 4)  # cached for 12 hours


class SafetyTests(TempDb):
    def test_liquidity_flags(self):
        flags = safety.liquidity_flags({"close": 2.5, "avg_dollar_volume": 1e6})
        self.assertTrue(flags[0].startswith("Penny stock"))
        self.assertTrue(flags[1].startswith("Thinly traded"))
        self.assertEqual(safety.liquidity_flags({"close": 50.0, "avg_dollar_volume": 1e9}), [])
        self.assertEqual(safety.liquidity_flags({"close": None, "avg_dollar_volume": None}), [])  # unknown is not illiquid

    def test_bursts_only_count_as_hype_on_thin_stocks_or_new_authors(self):
        burst = safety.Burst(calls=9, authors=6, new_authors=None)
        self.assertIsNone(burst.flag(5e9, 3))           # mega-cap news flow
        self.assertIsNone(burst.flag(2e8, 3))           # normal stock, authors unknown
        self.assertIn("thinly traded", burst.flag(1e7, 3))
        self.assertIn("4 of 6 authors new", safety.Burst(9, 6, 4).flag(2e8, 3))
        self.assertIsNone(safety.Burst(9, 6, 4).flag(5e9, 3))

    def test_flag_frame_marks_earnings_stale_and_counts_serious_flags(self):
        self.add_bars(daily("AAA", [100.0] * 25, start="2026-11-03", volume=1e6))
        with contextlib.closing(medallion.connect(self.path)) as db:
            earnings.ensure_schema(db)
            db.execute("INSERT INTO earnings_calendar VALUES ('2026-12-10','AAA','after close')")
            db.commit()
        frame = pd.DataFrame([
            {"ticker": "$AAA", "direction": "long", "entry": "90", "target": "95", "stop": "85"},
            {"ticker": "ZZZ", "direction": "long", "entry": "10", "target": "12", "stop": "9"},
        ])
        out = safety.flag_frame(self.path, frame, today=date(2026, 12, 8), hype={})
        self.assertIn("Earnings 2026-12-10", out["safety_flags"][0])
        self.assertIn("Stale: target already hit", out["safety_flags"][0])
        self.assertEqual(out["flag_count"][0], 2)
        self.assertEqual((out["safety_flags"][1], out["flag_count"][1]), ("", 0))  # no prices: no guesses


class EvidenceTests(unittest.TestCase):
    def outcomes(self, effect_in_newer):
        rng = np.random.default_rng(1)
        rows = []
        for i in range(200):
            bucket = "a" if i % 2 else "b"
            newer = i >= 140
            lift = (2.0 if bucket == "a" else -2.0) * (1 if not newer else effect_in_newer)
            rows.append({"call_date": f"2026-{1 + i // 28:02d}-{1 + i % 28:02d}", "plan": bucket,
                         "exc_5d": lift + rng.normal(0, 1)})
        return pd.DataFrame(rows)

    def test_walk_forward_keeps_effects_that_repeat_and_drops_ones_that_flip(self):
        held = evidence.walk_forward(self.outcomes(1), "exc_5d", oos_fraction=0.3, min_calls=20, k=20)
        self.assertTrue(held.set_index("bucket").loc["a", "holds"])
        self.assertGreater(held.set_index("bucket").loc["a", "effect_pct"], 0)
        flipped = evidence.walk_forward(self.outcomes(-1), "exc_5d", oos_fraction=0.3, min_calls=20, k=20)
        self.assertFalse(flipped["holds"].any())
        self.assertTrue((flipped["effect_pct"] == 0).all())

    def test_score_blends_shrunk_author_record_and_validated_effects(self):
        ev = evidence.Evidence(global_mean=0.2, authors={("x", "pro"): (1.2, 40, 1.5)},
                               effects={("plan", "not reviewed"): 0.3}, verdicts={("x", "pro"): "Follow"})
        ideas = pd.DataFrame([
            {"source": "x", "author": "@Pro", "ticker": "AAA", "direction": "long", "message_id": "1",
             "market_date": "2026-12-08"},
            {"source": "x", "author": "@new", "ticker": "BBB", "direction": "long", "message_id": "2",
             "market_date": "2026-12-08"},
        ])
        out = evidence.score(ev, ideas)
        self.assertAlmostEqual(out["evidence"][0], 1.5)  # 1.2 author + 0.3 validated "not reviewed" plan effect
        self.assertAlmostEqual(out["evidence"][1], 0.5)  # unknown author gets the average
        self.assertEqual(list(out["author_verdict"]), ["Follow", "Insufficient data"])
        self.assertIsNone(evidence.score(evidence.Evidence(), ideas)["evidence"][0])  # no history: no evidence


class TrackerTests(TempDb):
    def test_honest_entry_prefers_the_first_five_minute_bar_after_the_post(self):
        bars = daily("AAA", [100.0, 101.0, 102.0], start="2026-12-07")
        intra = pd.DataFrame({"ts": ["2026-12-08T15:00+00:00", "2026-12-08T15:05+00:00"],
                              "open": [100.5, 100.7], "high": [101.0] * 2, "low": [100.0] * 2,
                              "close": [100.6] * 2, "volume": [1] * 2})
        price, day, how, _ = idea_tracker.honest_entry(bars, intra, "2026-12-08T15:01:00Z", "2026-12-08")
        self.assertEqual((price, day, how), (100.7, "2026-12-08", "5m open after post"))
        price, day, how, _ = idea_tracker.honest_entry(bars, None, "2026-12-08T15:01:00Z", "2026-12-08")
        self.assertEqual((price, day, how), (101.0, "2026-12-08", "daily close"))

    def test_replay_charges_slippage_and_stop_wins_ties(self):
        bars = pd.DataFrame({"bar_date": ["2026-12-08", "2026-12-09"], "open": [100, 100], "high": [101, 111],
                             "low": [99, 100], "close": [100, 110]})
        hit = idea_tracker.replay(bars, None, "long", 100.0, 110.0, 95.0, "2026-12-08T13:00:00Z", "2026-12-08",
                                  fill_days=3, hold_days=10, slip=0.001)
        self.assertEqual(hit["plan_outcome"], "Target hit")
        self.assertLess(hit["plan_pnl_pct"], 10.0)  # slippage on both sides
        tie = pd.DataFrame({"bar_date": ["2026-12-08"], "open": [100], "high": [111], "low": [94], "close": [100]})
        lost = idea_tracker.replay(tie, None, "long", 100.0, 110.0, 95.0, "2026-12-08T13:00:00Z", "2026-12-08",
                                   fill_days=3, hold_days=10, slip=0.0)
        self.assertEqual((lost["plan_outcome"], lost["plan_r"]), ("Stopped out", -1.0))

    def test_record_evaluate_and_rank_table_compare_picks_with_the_baseline(self):
        self.add_bars(daily("SPY", [100.0] * 10))
        self.add_bars(daily("WIN", [100, 102, 104, 106, 108, 110, 112, 114, 116, 118]))
        self.add_bars(daily("LOSE", [100, 99, 98, 97, 96, 95, 94, 93, 92, 91]))
        pool = [
            {"source": "x", "message_id": "1", "ticker": "WIN", "direction": "long", "entry": "100", "target": "110",
             "stop": "95", "score": 80, "created_at": "2026-12-01T13:00:00Z", "market_date": "2026-12-01"},
            {"source": "x", "message_id": "2", "ticker": "LOSE", "direction": "long", "entry": None, "target": None,
             "stop": None, "score": 60, "created_at": "2026-12-01T13:00:00Z", "market_date": "2026-12-01"},
            {"source": "x", "message_id": "3", "ticker": "NVDA", "direction": "long", "entry": "120c", "thesis": "buy calls",
             "score": 90, "created_at": "2026-12-01T13:00:00Z", "market_date": "2026-12-01"},
        ]
        # Ranked half an hour after the posts (the track record scores from the later of the two).
        idea_tracker.record_job(self.path, "job1", pool, sent={("x", "1"), ("x", "2")}, ranks={("x", "1"): 1},
                                recorded_at="2026-12-01T13:30:00+00:00")
        evaluated = idea_tracker.evaluate(self.path, horizons=[1, 5])
        by_id = evaluated.set_index("message_id")
        self.assertEqual(by_id.loc["1", "group"], "Top 3")
        self.assertEqual(by_id.loc["2", "group"], "Sent, not picked")
        self.assertEqual(by_id.loc["3", "asset_type"], "option")
        self.assertGreater(by_id.loc["1", "exc_5d"], 0)
        self.assertLess(by_id.loc["2", "exc_5d"], 0)
        self.assertEqual(by_id.loc["1", "plan_outcome"], "Target hit")
        table = idea_tracker.rank_table(evaluated, 5).set_index("group")
        self.assertEqual(table.loc["Top 3", "hit_rate"], 1.0)
        self.assertEqual(table.loc[idea_tracker.BASELINE, "ideas"], 2)  # options left out of stock stats
        self.assertIn("Not enough data", idea_tracker.verdict(table.reset_index()))

    def test_auto_journal_adds_top_picks_with_levels(self):
        with contextlib.closing(medallion.connect(self.path)) as db:
            db.execute(
                "INSERT INTO combined_ranking_items (job_id,rank,source,message_id,ticker,thesis,rationale) "
                "VALUES ('j',1,'x','1','AAA','t','r')"
            )
            db.commit()
        pool = [{"source": "x", "message_id": "1", "ticker": "AAA", "direction": "long", "entry": "10",
                 "target": "12", "stop": "9", "url": "https://x.com/a/status/1", "author": "@a"},
                {"source": "x", "message_id": "2", "ticker": "BBB", "direction": "long", "entry": "10"}]
        idea_tracker.record_job(self.path, "j", pool, sent={("x", "1"), ("x", "2")}, ranks={("x", "1"): 1, ("x", "2"): 2})
        self.assertEqual(idea_tracker.auto_journal(self.path, "j", top=3), 1)  # BBB has no stop or target
        journal = edge_store.journal(self.path)
        self.assertEqual((journal["ticker"][0], journal["notes"][0]), ("AAA", "auto: Gemini rank 1"))


class ShortIntoStrengthTests(unittest.TestCase):
    cfg = {"account_size": 10_000, "risk_per_trade_pct": 1.0, "atr_stop_multiple": 2.0, "max_open_positions": 8,
           "correlation_threshold": 0.7, "max_portfolio_risk_pct": 6.0}

    @staticmethod
    def new_listing() -> pd.DataFrame:
        """A fresh IPO: day 1 spikes to a 115 high, dips, then climbs steadily to 112 over 30 sessions."""
        closes = [105.0] + [90 + i * 0.75 for i in range(29)]  # ends at 111
        closes[-1] = 112.0
        highs = [115.0] + [c * 1.01 for c in closes[1:]]
        return daily("ANT", closes, highs=highs, lows=[c * 0.99 for c in closes])

    @staticmethod
    def downtrend() -> pd.DataFrame:
        closes = [150 - i for i in range(80)]
        return daily("DWN", closes)

    def test_shorting_a_new_listing_near_its_day1_high_with_no_stop_warns_with_a_stop_and_size(self):
        bars = self.new_listing()
        reasons = hold_risk.uptrend_reasons(bars)
        self.assertTrue(any("new listing (30 sessions)" in r and "day-1 high of 115.00" in r for r in reasons))
        check = hold_risk.short_check("short", 112.0, None, bars, cfg=self.cfg)
        self.assertTrue(check.warn)
        self.assertEqual(check.stop_source, "suggested")
        self.assertAlmostEqual(check.stop, round(115.0 * 1.01, 2))  # just above the recent (day-1) high
        per_share = check.stop - 112.0
        self.assertEqual(check.shares, int(100 // per_share))       # 1% of $10,000 to that stop
        self.assertAlmostEqual(check.risk_dollars, round(check.shares * per_share, 2))
        self.assertIn("with no stop", check.note)
        self.assertIn(f"{check.shares:,} shares risk ${check.risk_dollars:,.0f}", check.note)

    def test_a_held_short_reports_the_risk_of_the_shares_you_hold(self):
        check = hold_risk.short_check("short", 112.0, None, self.new_listing(), cfg=self.cfg, held_shares=40)
        per_share = round(115.0 * 1.01, 2) - 112.0
        self.assertEqual(check.shares, 40)
        self.assertAlmostEqual(check.risk_dollars, round(40 * per_share, 2))
        self.assertIn(f"your 40 shares risk ${40 * per_share:,.0f}", check.note)

    def test_a_short_into_strength_with_a_stop_still_warns_and_shows_its_risk(self):
        check = hold_risk.short_check("short", 112.0, 118.0, self.new_listing(), cfg=self.cfg)
        self.assertTrue(check.warn)
        self.assertEqual((check.stop, check.stop_source, check.shares), (118.0, "post", 16))
        self.assertIn("With the stop at 118.00, 16 shares risk $96.", check.note)

    def test_rising_averages_and_a_climb_to_the_high_count_as_strength(self):
        closes = [100 * 1.004 ** i for i in range(80)]
        closes[-20:] = [closes[-21] * (1 + 0.006 * (i + 1)) for i in range(20)]  # +12% into the high
        reasons = hold_risk.uptrend_reasons(daily("UP", closes))
        self.assertIn("above its rising 20- and 50-day averages", reasons)
        self.assertTrue(any("20-day high after a 1" in r for r in reasons))

    def test_a_short_with_a_stop_in_a_downtrend_is_fine_but_without_a_stop_it_warns(self):
        bars = self.downtrend()
        self.assertEqual(hold_risk.uptrend_reasons(bars), [])
        fine = hold_risk.short_check("short", 71.0, 75.0, bars, cfg=self.cfg)
        self.assertFalse(fine.warn)
        bare = hold_risk.short_check("short", 71.0, None, bars, cfg=self.cfg)
        self.assertTrue(bare.warn)
        self.assertTrue(bare.note.startswith("Short with no stop"))
        wrong_side = hold_risk.short_check("short", 71.0, 65.0, bars, cfg=self.cfg)  # a "stop" below a short's entry
        self.assertTrue(wrong_side.warn)

    def test_longs_are_skipped_and_the_entry_defaults_to_the_last_close(self):
        self.assertIsNone(hold_risk.short_check("long", 112.0, None, self.new_listing(), cfg=self.cfg))
        self.assertIsNone(hold_risk.short_check("short", None, None, None, cfg=self.cfg))
        check = hold_risk.short_check("short", None, None, self.new_listing(), cfg=self.cfg)
        self.assertTrue(check.warn)

    def test_a_full_portfolio_cap_says_there_is_no_room(self):
        check = hold_risk.short_check("short", 112.0, None, self.new_listing(), cfg=self.cfg, open_risk=600.0)
        self.assertEqual(check.shares, 0)
        self.assertIn("the portfolio risk cap leaves no room for it", check.note)

    def test_the_checklist_asks_about_strength_only_for_shorts(self):
        row = pd.Series({"direction": "short", "entry": "112", "target": "98", "stop": "116", "price": 112.0,
                         "atr_pct": 3.0})
        checks = dict(risk.checklist(row, uptrend=["above its rising 20- and 50-day averages"]))
        self.assertFalse(checks["Not shorting into a strong uptrend"])
        self.assertTrue(dict(risk.checklist(row, uptrend=[]))["Not shorting into a strong uptrend"])
        self.assertIsNone(dict(risk.checklist(row))["Not shorting into a strong uptrend"])
        long_row = row.copy()
        long_row["direction"], long_row["target"], long_row["stop"] = "long", "120", "108"
        self.assertNotIn("Not shorting into a strong uptrend", dict(risk.checklist(long_row, uptrend=[])))


class RiskTests(TempDb):
    cfg = {"account_size": 10_000, "risk_per_trade_pct": 1.0, "atr_stop_multiple": 2.0, "max_open_positions": 2,
           "correlation_threshold": 0.7}

    def test_position_size_from_the_post_stop_or_atr(self):
        size = risk.position_size("long", 50.0, 48.0, None, self.cfg)
        self.assertEqual((size.shares, size.risk_dollars, size.stop_source), (50, 100.0, "post"))
        atr = risk.position_size("short", 50.0, None, 2.0, self.cfg)  # stop 2 ATR (2%) above: $2/share
        self.assertEqual((atr.shares, atr.stop_source, atr.stop_used), (50, "ATR", 52.0))
        self.assertEqual(risk.position_size("long", 50.0, None, None, self.cfg).shares, 0)
        self.assertEqual(risk.position_size("long", 50.0, 49.99, None, self.cfg).shares, 200)  # capped at the account
        self.assertIn("to an ATR stop at 52.00", atr.note)
        self.assertIn("to a suggested stop", risk.position_size("short", 50.0, 51.0, None, self.cfg,
                                                                stop_label="suggested").note)

    def test_exposure_warns_on_limits_one_direction_and_correlation(self):
        trades = pd.DataFrame({"ticker": ["AAA", "BBB", "CCC"], "side": ["long"] * 3, "entry": [10.0] * 3,
                               "stop": [9.0] * 3, "status": ["open", "watching", "open"]})
        base = np.cumprod(1 + np.random.default_rng(3).normal(0, 0.02, 40)) * 100
        bars = pd.concat([daily("AAA", list(base)), daily("BBB", list(base * 1.5)), daily("CCC", list(base[::-1]))])
        summary = risk.exposure(trades, bars, self.cfg)
        self.assertEqual((summary["open"], summary["long"]), (3, 3))
        self.assertIn(("AAA", "BBB", 1.0), summary["pairs"])
        joined = " ".join(summary["warnings"])
        self.assertIn("above your limit of 2", joined)
        self.assertIn("All 3 trades are long", joined)
        self.assertIn("same bet", joined)

    def test_new_sizes_shrink_to_fit_the_portfolio_risk_cap(self):
        cfg = {**self.cfg, "max_portfolio_risk_pct": 3.0}  # $300 of total risk on a $10,000 account
        full = risk.position_size("long", 50.0, 48.0, None, cfg, open_risk=0.0)
        self.assertEqual(full.shares, 50)  # $100 budget fits
        squeezed = risk.position_size("long", 50.0, 48.0, None, cfg, open_risk=250.0)
        self.assertEqual((squeezed.shares, squeezed.risk_dollars), (25, 50.0))  # only $50 of room left
        self.assertIn("portfolio risk cap", squeezed.note)
        none = risk.position_size("long", 50.0, 48.0, None, cfg, open_risk=400.0)
        self.assertEqual(none.shares, 0)
        self.assertIn("already use", none.note)
        self.assertEqual(risk.position_size("long", 50.0, 48.0, None, cfg).shares, 50)  # no open_risk: as before
        self.assertEqual(risk.risk_room(250.0, cfg), 50.0)
        self.assertEqual(risk.risk_room(900.0, cfg), 0.0)

    def test_exposure_counts_separate_bets_and_beta_weighted_net(self):
        rng = np.random.default_rng(5)
        spy = np.cumprod(1 + rng.normal(0, 0.01, 61)) * 100
        moves = np.diff(spy) / spy[:-1]
        double = np.concatenate([[100.0], 100 * np.cumprod(1 + 2 * moves)])  # beta 2
        other = np.cumprod(1 + rng.normal(0, 0.02, 61)) * 50                   # unrelated
        bars = pd.concat([daily("SPY", list(spy)), daily("AAA", list(double)), daily("BBB", list(double * 1.1)),
                          daily("CCC", list(other))])
        trades = pd.DataFrame({"ticker": ["AAA", "BBB", "CCC"], "side": ["long", "long", "short"],
                               "entry": [100.0, 110.0, 50.0], "stop": [95.0, 104.5, 52.5],
                               "status": ["open", "open", "open"]})
        cfg = {**self.cfg, "max_open_positions": 8, "max_portfolio_risk_pct": 6.0}
        with patch.object(settings, "edge", return_value={**settings.edge(), "benchmark": "SPY"}):
            summary = risk.exposure(trades, bars, cfg)
        self.assertEqual(summary["clusters"], [["AAA", "BBB"]])
        self.assertEqual(summary["bets"], 2)
        self.assertAlmostEqual(summary["betas"]["AAA"], 2.0, places=1)
        self.assertIn("really 2 separate bets", " ".join(summary["warnings"]))
        # AAA: 20 shares ($2,000) x beta 2; BBB: 18 shares ($1,980) x beta 2; CCC short, beta about 0.
        expected = (2000 * summary["betas"]["AAA"] + 1980 * summary["betas"]["BBB"]
                    - 2000 * summary["betas"]["CCC"]) / 10_000 * 100
        self.assertAlmostEqual(summary["beta_net_pct"], round(expected, 1))

    def test_clusters_chain_pairs_and_the_cap_warning(self):
        self.assertEqual(risk.clusters(["A", "B", "C", "D"], [("A", "B", 0.9), ("B", "C", 0.8)]), [["A", "B", "C"]])
        self.assertEqual(risk.clusters(["A", "B"], []), [])
        trades = pd.DataFrame({"ticker": ["AAA", "BBB"], "side": ["long", "long"], "entry": [10.0, 10.0],
                               "stop": [9.0, 9.0], "status": ["open", "open"]})
        cfg = {**self.cfg, "max_open_positions": 8, "max_portfolio_risk_pct": 1.5}  # $150 cap, $200 at risk
        summary = risk.exposure(trades, pd.DataFrame(), cfg)
        self.assertIn("above your 1.5% portfolio risk cap", " ".join(summary["warnings"]))
        self.assertEqual(summary["bets"], 2)
        self.assertIsNone(summary["beta_net_pct"])

    def test_watching_entries_are_not_money_at_risk(self):
        cfg = {**self.cfg, "max_open_positions": 8, "max_portfolio_risk_pct": 6.0}  # $600 cap
        watching = pd.DataFrame({"ticker": [f"T{i}" for i in range(6)], "side": ["long"] * 6, "entry": [100.0] * 6,
                                 "stop": [95.0] * 6, "status": ["watching"] * 6})
        summary = risk.exposure(watching, pd.DataFrame(), cfg)
        self.assertEqual((summary["open"], summary["in_position"], summary["risk_dollars"]), (6, 0, 0.0))
        self.assertEqual(risk.position_size("long", 50.0, 48.0, None, cfg, open_risk=summary["risk_dollars"]).shares, 50)

    def test_an_open_trade_without_a_stop_is_never_zero_risk(self):
        cfg = {**self.cfg, "max_open_positions": 8}
        trades = pd.DataFrame({"ticker": ["ANT"], "side": ["short"], "entry": [112.0], "stop": [np.nan],
                               "status": ["open"]})
        no_prices = risk.exposure(trades, pd.DataFrame(), cfg)
        self.assertEqual(no_prices["risk_dollars"], 100.0)  # a full trade's budget without an ATR
        self.assertIn("No stop on ANT", " ".join(no_prices["warnings"]))
        bars = daily("ANT", [112.0] * 20, highs=[113.12] * 20, lows=[110.88] * 20)  # ATR 2% of price
        with_atr = risk.exposure(trades, bars, cfg)
        # 2 ATR stop = $4.48 a share; that stop sizes the trade at 22 shares.
        self.assertAlmostEqual(with_atr["risk_dollars"], 22 * 4.48, places=1)
        self.assertEqual(with_atr["no_stop"], ["ANT"])

    def test_saved_shares_set_the_risk_and_the_beta_weight(self):
        trades = pd.DataFrame({"ticker": ["AAA"], "side": ["long"], "entry": [100.0], "stop": [95.0],
                               "status": ["open"], "shares": [5]})
        self.assertEqual(risk.exposure(trades, pd.DataFrame(), self.cfg)["risk_dollars"], 25.0)  # 5 x $5, not 20 x $5
        self.assertEqual(risk.beta_net_pct(trades, {"AAA": 2.0}, self.cfg), 10.0)  # 5 x $100 x 2 of $10,000

    def test_a_long_and_a_short_that_move_together_are_two_bets(self):
        base = list(np.cumprod(1 + np.random.default_rng(7).normal(0, 0.02, 40)) * 100)
        bars = pd.concat([daily("AAA", base), daily("BBB", [b * 2 for b in base])])
        trades = pd.DataFrame({"ticker": ["AAA", "BBB"], "side": ["long", "short"], "entry": [100.0, 200.0],
                               "stop": [95.0, 210.0], "status": ["open", "open"]})
        summary = risk.exposure(trades, bars, {**self.cfg, "max_open_positions": 8})
        self.assertEqual((summary["pairs"], summary["clusters"], summary["bets"]), ([], [], 2))

    def test_taking_a_trade_journals_it_open_with_its_shares(self):
        auto = edge_store.add_trade(self.path, ticker="AAA", side="long", entry=100, target=110, stop=95,
                                    url="https://x.com/a/status/1", notes="auto: Gemini rank 1")
        self.assertEqual(edge_store.journal(self.path)["status"][0], "watching")
        risk.log_decision(self.path, decision="take", ticker="AAA", side="long", entry=100, target=110, stop=95,
                          shares=20, checks=[], url="https://x.com/a/status/1")
        journal = edge_store.journal(self.path)
        self.assertEqual((len(journal), int(journal["id"][0])), (1, auto))  # the watched pick is opened, not doubled
        self.assertEqual((journal["status"][0], int(journal["shares"][0])), ("open", 20))
        edge_store.update_trade(self.path, auto, shares=15)
        self.assertEqual(int(edge_store.journal(self.path)["shares"][0]), 15)

    def test_an_older_journal_gets_the_shares_column(self):
        with contextlib.closing(medallion.connect(self.path)) as db:
            db.execute("DROP TABLE IF EXISTS trade_journal")
            db.execute("CREATE TABLE trade_journal (id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL, "
                       "source TEXT, author TEXT, ticker TEXT NOT NULL, side TEXT NOT NULL, entry REAL NOT NULL, "
                       "target REAL, stop REAL, url TEXT, thesis TEXT, status TEXT NOT NULL DEFAULT 'watching', "
                       "notes TEXT, closed_at TEXT, exit_price REAL)")
            db.execute("CREATE TABLE IF NOT EXISTS author_prefs (source TEXT, author TEXT, tier TEXT, updated_at TEXT)")
            db.execute("INSERT INTO trade_journal (created_at,ticker,side,entry) VALUES ('2026-12-01','OLD','long',10)")
            db.commit()
        journal = edge_store.journal(self.path)
        self.assertEqual(journal["ticker"].tolist(), ["OLD"])
        self.assertTrue(pd.isna(journal["shares"][0]))

    def test_checklist_and_decisions_are_replayed_in_hindsight(self):
        row = pd.Series({"direction": "long", "entry": "100", "target": "110", "stop": "95", "price": 99.8, "atr_pct": 2.0})
        checks = dict(risk.checklist(row, regime={"dist_sma50_pct": 3.0}, flags="", author_verdict="Fade"))
        self.assertTrue(checks["Entry, stop and target are all stated"])
        self.assertTrue(checks["Trade is with the market trend (SPY vs 50-day)"])
        self.assertFalse(checks["Author's record is not 'Fade'"])
        risk.log_decision(self.path, decision="take", ticker="AAA", side="long", entry=100, target=110, stop=95,
                          shares=20, checks=list(checks.items()), reason="clean setup")
        risk.log_decision(self.path, decision="pass", ticker="AAA", side="long", entry=100, target=110, stop=95,
                          shares=20, checks=[])
        self.assertEqual(len(edge_store.journal(self.path)), 1)  # only the take is journaled
        decided = risk.decisions(self.path).assign(created_at="2026-12-01T00:00:00+00:00")
        bars = daily("AAA", [100, 105, 111], highs=[101, 106, 112], lows=[99, 104, 110])
        reviewed = risk.review_decisions(decided, bars).set_index("decision")
        self.assertEqual(reviewed.loc["take", "hindsight"], "✅ Good take")
        self.assertEqual(reviewed.loc["pass", "hindsight"], "❌ Missed a winner")


class AlertTests(TempDb):
    def seed(self):
        with contextlib.closing(medallion.connect(self.path)) as db:
            db.execute("INSERT INTO combined_ranking_jobs (job_id,created_at,model,x_count,st_count,status) "
                       "VALUES ('j','2026-12-08T15:00:00+00:00','m',2,0,'completed')")
            db.executemany(
                "INSERT INTO combined_ranking_items (job_id,rank,source,message_id,ticker,direction,entry,target,stop,"
                "author,rationale) VALUES ('j',?,'x',?,?,'long',?,?,?,?, 'r')",
                [(1, "1", "GOOD", "100", "110", "95", "@pro"),
                 (2, "2", "RAN", "100", "110", "95", "@pro"),      # price already past the entry
                 (3, "3", "FADE", "100", "110", "95", "@bad"),      # author with a losing record
                 (4, "4", "OPT", "5 calls", None, None, "@pro")],  # options / no plan
            )
            db.commit()
        for symbol, price in (("GOOD", 99.0), ("RAN", 104.0), ("FADE", 99.0)):
            self.add_bars(daily(symbol, [price] * 25, start="2026-11-03", volume=1e6))

    def test_alerts_only_strong_untriggered_setups_and_never_twice(self):
        self.seed()
        ev = evidence.Evidence(authors={("x", "pro"): (1.0, 30, 1.2), ("x", "bad"): (-1.0, 30, -1.5)},
                               verdicts={("x", "pro"): "Follow", ("x", "bad"): "Fade"})
        delivered = []
        channels = {"test": lambda title, body: delivered.append(body) or True}
        with patch.object(safety, "hype_tickers", return_value={}):
            first = alerts.send(self.path, ev=ev, channels=channels)
            second = alerts.send(self.path, ev=ev, channels=channels)
        self.assertEqual(len(first), 1)
        self.assertIn("GOOD long", first[0])
        self.assertIn("stop 95", first[0])
        self.assertEqual(second, [])
        self.assertEqual(alerts.recent(self.path)["channels"].tolist(), ["test"])

    def test_confluence_alerts_once_per_direction_until_it_flips(self):
        def dossier(direction):
            def build(path, *, days, as_of):
                return pd.DataFrame([
                    {"ticker": "MU", "consensus": direction, "sources_agree": 3, "x_net": 4, "st_net": 2,
                     "yt_net": 2, "authors": 8},
                    {"ticker": "NVDA", "consensus": "Bullish", "sources_agree": 2, "x_net": 9, "st_net": 1,
                     "yt_net": -3, "authors": 12},
                ])
            return build

        sent = []
        channels = {"test": lambda title, body: sent.append(title) or True}
        now = datetime(2026, 12, 12, 15, tzinfo=timezone.utc)
        first = alerts.send_confluence(self.path, channels=channels, now=now, dossier=dossier("Bullish"))
        again = alerts.send_confluence(self.path, channels=channels, now=now, dossier=dossier("Bullish"))
        flipped = alerts.send_confluence(self.path, channels=channels, now=now, dossier=dossier("Bearish"))
        self.assertEqual(first, ["MU bullish: all 3 sources agree (X +4, Stocktwits +2, YouTube +2; 8 authors)"])
        self.assertEqual(again, [])
        self.assertEqual(len(flipped), 1)
        self.assertEqual(sent, ["All 3 sources agree: MU bullish", "All 3 sources agree: MU bearish"])



class PageTests(TempDb):
    def seed_ranking(self):
        with contextlib.closing(medallion.connect(self.path)) as db:
            db.execute("INSERT INTO combined_ranking_jobs (job_id,created_at,model,x_count,st_count,status) "
                       "VALUES ('j','2026-12-08T15:00:00+00:00','m',1,0,'completed')")
            db.execute(
                "INSERT INTO combined_ranking_items (job_id,rank,source,message_id,ticker,direction,entry,target,stop,"
                "author,url,thesis,created_at,score,rationale,evidence) VALUES ('j',1,'x','1','AAA','long','100','110','95',"
                "'@pro','https://x.com/pro/status/1','t','2026-12-01T13:00:00Z',80,'r',0.8)"
            )
            db.commit()
        self.add_bars(daily("AAA", [99.5] * 25, start="2026-11-03", volume=1e6))

    def app(self, page):
        import os

        from streamlit.testing.v1 import AppTest

        from trade_ideas.pages.x import dashboard

        dashboard.load.clear()
        env = patch.dict(os.environ, {"DB_PATH": str(self.path)})
        env.start()
        self.addCleanup(env.stop)
        return AppTest.from_file(str(Path(__file__).resolve().parents[1] / page), default_timeout=60)

    def test_track_record_imports_past_rankings_and_shows_the_rank_table(self):
        self.seed_ranking()
        at = self.app("trade_ideas/pages/edge/track_record_page.py")
        at.run()
        self.assertEqual(len(at.exception), 0, at.exception)
        self.assertTrue(any("made before tracking started" in i.value for i in at.info))
        at.button(key="track_import").click().run()
        self.assertEqual(len(at.exception), 0, at.exception)
        groups = at.dataframe[0].value["group"].tolist()
        self.assertEqual(groups[0], "Top 3")
        self.assertIn(idea_tracker.BASELINE, groups)
        self.assertIn("Not enough data", at.subheader[0].value)

    def test_setups_take_logs_the_decision_and_journals_it(self):
        self.seed_ranking()
        at = self.app("trade_ideas/pages/edge/setups_page.py")
        at.session_state["setups_all_columns"] = True
        with patch.object(safety, "hype_tickers", return_value={}):
            at.run()
            self.assertEqual(len(at.exception), 0, at.exception)
            self.assertIn("evidence", at.dataframe[0].value.columns)
            self.assertGreater(int(at.dataframe[0].value["shares"].iloc[0]), 0)
            at.text_input(key="setups_reason").input("clean plan")
            at.button(key="setups_take").click().run()
        self.assertEqual(len(at.exception), 0, at.exception)
        self.assertTrue(any("in the Journal" in m.value for m in at.success))
        self.assertEqual(risk.decisions(self.path)["reason"].tolist(), ["clean plan"])
        self.assertEqual(edge_store.journal(self.path)["ticker"].tolist(), ["AAA"])


if __name__ == "__main__":
    unittest.main()
