"""Signal lab scorecard: spread and IC across holds, crowd mood and the author's record so far.

Kept apart from test_edge (which renders pages with Streamlit's AppTest) so it runs on pandas alone."""

from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from trade_ideas.core import settings
from trade_ideas.edge import evidence
from trade_ideas.edge import price_signals
from trade_ideas.edge import scorecard
from trade_ideas.edge import strategy

CALENDAR = [d.date().isoformat() for d in pd.bdate_range("2026-09-01", periods=80)]


def scored_calls(n: int = 400, seed: int = 7, slope: float = 1.0) -> pd.DataFrame:
    """Calls whose return rises with the setup-detail bucket, at every hold, plus noise."""
    rng = np.random.default_rng(seed)
    order = scorecard.BUCKET_ORDER["detail_score"]
    level = rng.integers(0, len(order), n)
    frame = pd.DataFrame({
        "detail_score": [order[i] for i in level],
        "source": rng.choice(["x", "stocktwits"], n),
        "call_date": [CALENDAR[i % len(CALENDAR)] for i in range(n)],
    })
    for h in (5, 10, 20):
        noise = rng.normal(0, 3, n)
        frame[f"ret_{h}d"] = slope * level + noise
        frame[f"exc_{h}d"] = slope * level + noise - 0.5
    return frame


class SignalScorecardTests(unittest.TestCase):
    def setUp(self):
        cfg = {**settings.edge(), "scorecard_horizon": 10, "return_cap_pct": 15.0, "shrinkage_calls": 0}
        patcher = patch.object(settings, "edge", return_value=cfg)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_an_ordered_signal_that_works_at_every_hold_reads_steady(self):
        card = scorecard.signal_scorecard(scored_calls(), (5, 10, 20)).set_index("key")
        row = card.loc["detail_score"]
        self.assertEqual(row["reads"], "Steady")
        for h in (5, 10, 20):
            self.assertGreater(row[f"ic_{h}d"], 0.2)
            self.assertGreater(row[f"spread_{h}d"], 2.0)
        self.assertEqual(row["best_bucket"], "80-100")
        self.assertGreater(row["ic_t"], 2)
        self.assertEqual(card.loc["source", "reads"], "No order")  # no order: spread only
        self.assertTrue(pd.isna(card.loc["source", "ic_10d"]))
        self.assertEqual(card.index[0], "detail_score")  # steady signals first

    def test_noise_reads_noisy_and_a_thin_sample_too_few(self):
        card = scorecard.signal_scorecard(scored_calls(slope=0.0), (5, 10, 20)).set_index("key")
        self.assertEqual(card.loc["detail_score", "reads"], "Noisy")
        thin = scorecard.signal_scorecard(scored_calls(n=15), (5, 10, 20)).set_index("key")
        self.assertEqual(thin.loc["detail_score", "reads"], "Too few calls")

    def test_unlisted_buckets_stay_out_of_the_ic_and_returns_are_capped(self):
        calls = scored_calls()
        calls.loc[calls.index[:50], "detail_score"] = "not reviewed"
        calls.loc[calls.index[:50], [f"ret_{h}d" for h in (5, 10, 20)]] = 500.0  # would swamp an uncapped mean
        card = scorecard.signal_scorecard(calls, (5, 10, 20), basis="raw").set_index("key")
        self.assertEqual(card.loc["detail_score", "best_bucket"], "not reviewed")  # in the spread, capped at 15
        self.assertLessEqual(card.loc["detail_score", "spread_10d"], 15.0 + 1)
        self.assertEqual(card.loc["detail_score", "reads"], "Steady")  # the IC ignores "not reviewed"

    def test_an_ordered_signal_with_one_bucket_has_no_ic_yet(self):
        calls = scored_calls()
        calls["sources"] = "this source only"  # every call alone: nothing to rank
        row = scorecard.signal_scorecard(calls, (5, 10, 20)).set_index("key").loc["sources"]
        self.assertEqual(row["reads"], "No IC yet")
        self.assertTrue(pd.isna(row["ic_10d"]))

    def test_missing_holds_are_skipped_and_empty_input_is_safe(self):
        calls = scored_calls().drop(columns=["ret_20d", "exc_20d"])
        card = scorecard.signal_scorecard(calls, (5, 10, 20))
        self.assertIn("ic_10d", card)
        self.assertNotIn("ic_20d", card)
        self.assertTrue(scorecard.signal_scorecard(pd.DataFrame(), (5, 10, 20)).empty)

    def test_calls_that_share_a_market_move_count_once_per_week(self):
        # Within any week the detail score says nothing, but busy-detail weeks happen to be up weeks.
        # Pooled, the 600 calls look like a strong signal; week by week there is none.
        rng = np.random.default_rng(11)
        order = scorecard.BUCKET_ORDER["detail_score"]
        weeks = pd.date_range("2026-06-01", periods=12, freq="W-MON")
        rows = []
        for number, monday in enumerate(weeks):
            shock = 4.0 if number % 2 else -4.0
            for i in range(50):
                level = int(rng.integers(2, 4)) if shock > 0 else int(rng.integers(0, 2))
                ret = shock + rng.normal(0, 1)
                rows.append({"detail_score": order[level], "call_date": (monday + pd.Timedelta(days=i % 5)).date()
                             .isoformat(), **{f"ret_{h}d": ret for h in (5, 10, 20)},
                             **{f"exc_{h}d": ret for h in (5, 10, 20)}})
        calls = pd.DataFrame(rows)
        pooled = scorecard._spearman(calls["detail_score"].map(order.index), calls["ret_10d"])
        self.assertGreater(pooled, 0.5)
        row = scorecard.signal_scorecard(calls, (5, 10, 20)).set_index("key").loc["detail_score"]
        self.assertEqual(row["reads"], "Noisy")
        self.assertLess(abs(row["ic_10d"]), 0.2)

    def test_overlapping_holds_shrink_the_t_statistic(self):
        calls = scored_calls()
        x = calls["detail_score"].map(scorecard.BUCKET_ORDER["detail_score"].index)
        ic5, t5 = scorecard._weekly_ic(x, calls["ret_5d"], calls["call_date"], 5)
        ic20, t20 = scorecard._weekly_ic(x, calls["ret_5d"], calls["call_date"], 20)
        self.assertEqual(ic5, ic20)  # the same weekly readings...
        self.assertAlmostEqual(t20, t5 / 2)  # ...but a 20-day hold has a quarter as many independent ones
        self.assertEqual(scorecard._weekly_ic(x[:20], calls["ret_5d"][:20], calls["call_date"][:20], 5), (None, None))

    def test_the_author_record_ic_uses_the_number(self):
        calls = scored_calls(slope=0.0)
        rng = np.random.default_rng(3)
        prior = rng.normal(0, 1, len(calls))
        calls["author_prior"] = prior
        calls["author_record"] = np.where(prior > 0.25, "winning record",
                                          np.where(prior < -0.25, "losing record", "about flat"))
        for h in (5, 10, 20):
            calls[f"exc_{h}d"] = prior * 2 + rng.normal(0, 1, len(calls))
        row = scorecard.signal_scorecard(calls, (5, 10, 20)).set_index("key").loc["author_record"]
        self.assertGreater(row["ic_10d"], 0.6)
        self.assertEqual(row["reads"], "Steady")


def call(day: str, author: str, direction: int, *, ticker: str = "AAA", posted: str | None = None,
         source: str = "x", message_id: str | None = None) -> dict:
    return {"source": source, "author": author, "author_key": author, "ticker": ticker, "direction": direction,
            "call_date": day, "posted_at": posted, "message_id": message_id or f"{author}-{day}-{direction}",
            "url": ""}


class CrowdMoodTests(unittest.TestCase):
    def mood(self, own: dict, universe: list[dict]) -> str:
        calls = pd.DataFrame([own])
        tagged = scorecard.add_features(calls, pd.DataFrame(universe), pd.DataFrame())
        return tagged["crowd_mood"].iloc[0]

    def test_the_crowd_leans_with_against_or_split(self):
        own = call("2026-12-10", "me", 1)
        self.assertEqual(self.mood(own, [call("2026-12-08", "a", 1), call("2026-12-09", "b", 1)]), "crowd agrees")
        self.assertEqual(self.mood(own, [call("2026-12-08", "a", -1), call("2026-12-09", "b", -1)]),
                         "crowd against")
        self.assertEqual(self.mood(own, [call("2026-12-08", "a", -1), call("2026-12-09", "b", 1)]), "crowd split")
        self.assertEqual(self.mood(own, []), "no other calls")
        # The author's own calls and calls older than 3 days don't count.
        self.assertEqual(self.mood(own, [call("2026-12-09", "me", -1), call("2026-12-01", "a", -1)]),
                         "no other calls")

    def test_a_later_same_day_call_never_counts(self):
        own = call("2026-12-10", "me", 1, posted="2026-12-10T15:00:00+00:00")
        later = call("2026-12-10", "a", -1, posted="2026-12-10T18:00:00+00:00")
        earlier = call("2026-12-10", "b", -1, posted="2026-12-10T14:00:00+00:00")
        self.assertEqual(self.mood(own, [later]), "no other calls")
        self.assertEqual(self.mood(own, [later, earlier]), "crowd against")

    def test_crowd_mood_is_listed_and_ordered(self):
        self.assertIn("crowd_mood", scorecard.FEATURES)
        self.assertEqual(scorecard.BUCKET_ORDER["crowd_mood"][-1], "crowd agrees")

    def test_crowd_mood_never_stacks_on_confluence_in_the_evidence_score(self):
        self.assertIn("crowd_mood", evidence.NOT_STACKED)
        calls = pd.DataFrame({"source": ["x"], "author": ["me"], "ticker": ["AAA"], "direction": ["long"],
                              "message_id": ["1"], "market_date": ["2026-12-10"]})
        ev = evidence.Evidence(authors={("x", "someone"): (0.0, 30, 0.0)},
                               effects={("crowd_mood", "no other calls"): 1.5, ("confluence", "alone"): 0.5},
                               universe=pd.DataFrame(), scores=pd.DataFrame())
        scored = evidence.score(ev, calls)
        self.assertEqual(scored["evidence"].iloc[0], 0.5)  # confluence counts; crowd mood doesn't


class AuthorRecordTests(unittest.TestCase):
    def setUp(self):
        cfg = {**settings.edge(), "scorecard_horizon": 5, "shrinkage_calls": 0, "return_cap_pct": 15.0}
        patcher = patch.object(settings, "edge", return_value=cfg)
        patcher.start()
        self.addCleanup(patcher.stop)

    @staticmethod
    def row(day: int, author: str, ret: float) -> dict:
        return {"source": "x", "author": author, "author_key": author, "ticker": "AAA", "direction": 1,
                "call_date": CALENDAR[day], "entry_date": CALENDAR[day], "entry_mode": "close",
                "ret_5d": ret, "exc_5d": ret}

    def test_only_calls_closed_before_the_entry_count(self):
        frame = pd.DataFrame([self.row(0, "a", 2.0), self.row(1, "a", 2.0), self.row(2, "a", 2.0),
                              self.row(7, "a", -9.0),  # exits day 12: after the entries below, so unseen
                              self.row(8, "a", 0.0), self.row(9, "b", 1.0)])
        tagged = strategy.add_author_record(frame, CALENDAR).set_index(["author", "call_date"])
        # Day 8: the three day-0..2 calls (exits days 5..7) are closed; the day-7 call is still open.
        self.assertEqual(tagged.loc[("a", CALENDAR[8]), "author_record"], "winning record")
        self.assertAlmostEqual(tagged.loc[("a", CALENDAR[8]), "author_prior"], 2.0)
        self.assertEqual(tagged.loc[("a", CALENDAR[2]), "author_record"], "fewer than 3 closed calls")
        self.assertTrue(np.isnan(tagged.loc[("a", CALENDAR[2]), "author_prior"]))
        self.assertEqual(tagged.loc[("b", CALENDAR[9]), "author_record"], "fewer than 3 closed calls")

    def test_losing_and_flat_records_and_empty_input(self):
        rows = [self.row(i, "a", -3.0) for i in range(3)] + [self.row(9, "a", 0.0)]
        rows += [self.row(i, "f", 0.1) for i in range(3)] + [self.row(9, "f", 0.0)]
        tagged = strategy.add_author_record(pd.DataFrame(rows), CALENDAR)
        last = tagged[tagged["call_date"] == CALENDAR[9]].set_index("author")["author_record"]
        self.assertEqual(last["a"], "losing record")
        self.assertEqual(last["f"], "about flat")
        self.assertTrue(strategy.add_author_record(pd.DataFrame(), CALENDAR).empty)

    def test_the_record_never_stacks_on_the_evidence_score(self):
        self.assertIn("author_record", evidence.NOT_STACKED)

    def test_trading_calendar_prefers_the_benchmark(self):
        bars = pd.DataFrame({"symbol": ["SPY", "SPY", "AAA"], "bar_date": ["2026-12-01", "2026-12-02", "2026-12-06"]})
        self.assertEqual(strategy.trading_calendar(bars, "SPY"), ["2026-12-01", "2026-12-02"])
        self.assertEqual(strategy.trading_calendar(bars, "QQQ"), ["2026-12-01", "2026-12-02", "2026-12-06"])
        self.assertEqual(strategy.trading_calendar(pd.DataFrame(), "SPY"), [])



def price_bars(symbol: str, closes: list[float], spread: float = 1.0, start: str = "2026-11-02") -> pd.DataFrame:
    days = [d.date().isoformat() for d in pd.bdate_range(start, periods=len(closes))]
    return pd.DataFrame({"symbol": symbol, "bar_date": days, "close": closes,
                         "high": [c + spread for c in closes], "low": [c - spread for c in closes]})


class PriceSignalTests(unittest.TestCase):
    CFG = {"momentum_days": 20, "momentum_strong_pct": 5.0, "stock_vol_low_pct": 2.0, "stock_vol_high_pct": 4.0}

    def setUp(self):
        patcher = patch.object(settings, "edge", return_value={**settings.edge(), **self.CFG})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_momentum_is_signed_by_the_call_and_read_from_the_close_before(self):
        # 21 flat closes at 100, then a jump to 110 on the 22nd session (2026-12-01).
        bars = price_bars("AAA", [100.0] * 21 + [110.0] * 5)
        prices = price_signals.table(bars)
        jump_day = bars["bar_date"].iloc[21]
        next_day = bars["bar_date"].iloc[22]
        momentum, _ = price_signals.tag(prices, ["AAA", "AAA", "AAA"], [jump_day, next_day, next_day], [1, 1, -1])
        # On the jump day itself the last close before it is still flat: the jump doesn't count yet.
        self.assertEqual(momentum, ["with", "strongly with", "strongly against"])

    def test_daily_range_buckets_and_unknowns(self):
        quiet = price_signals.table(price_bars("Q", [100.0] * 30, spread=0.5))   # ATR 1%
        wild = price_signals.table(price_bars("W", [100.0] * 30, spread=3.0))    # ATR 6%
        day = "2026-12-14"
        self.assertEqual(price_signals.tag(quiet, ["Q"], [day], [1])[1], ["under 2%"])
        self.assertEqual(price_signals.tag(wild, ["W"], [day], [1])[1], ["over 4%"])
        self.assertEqual(price_signals.tag(quiet, ["NOPE"], [day], [1]), (["unknown"], ["unknown"]))
        self.assertEqual(price_signals.tag(quiet, ["Q"], ["2026-11-02"], [1]), (["unknown"], ["unknown"]))
        self.assertEqual(price_signals.tag(quiet, ["Q"], ["2027-03-01"], [1]), (["unknown"], ["unknown"]))  # stale
        self.assertEqual(price_signals.tag(None, ["Q"], [day], [1]), (["unknown"], ["unknown"]))
        self.assertEqual(price_signals.vol_labels(self.CFG), ["under 2%", "2-4%", "over 4%"])

    def test_add_features_tags_price_signals_and_the_scorecard_orders_them(self):
        prices = price_signals.table(price_bars("AAA", [100.0 + i for i in range(30)]))
        calls = pd.DataFrame([call("2026-12-14", "me", 1), call("2026-12-14", "you", -1)])
        tagged = scorecard.add_features(calls, calls, pd.DataFrame(), prices=prices)
        self.assertEqual(list(tagged["momentum"]), ["strongly with", "strongly against"])
        self.assertEqual(list(tagged["stock_vol"]), ["under 2%", "under 2%"])
        untagged = scorecard.add_features(calls, calls, pd.DataFrame())
        self.assertEqual(set(untagged["momentum"]), {"unknown"})
        rng = np.random.default_rng(1)
        n = 300
        level = rng.integers(0, 4, n)
        frame = pd.DataFrame({"momentum": [price_signals.MOMENTUM_ORDER[i] for i in level],
                              "stock_vol": rng.choice(price_signals.vol_labels(self.CFG), n),
                              "call_date": [CALENDAR[i % len(CALENDAR)] for i in range(n)]})  # IC is weekly
        for h in (5, 10, 20):
            frame[f"ret_{h}d"] = level + rng.normal(0, 2, n)
        card = scorecard.signal_scorecard(frame, (5, 10, 20), basis="raw").set_index("key")
        self.assertEqual(card.loc["momentum", "reads"], "Steady")
        self.assertIn(card.loc["stock_vol", "reads"], ("Noisy", "Steady"))  # ordered, so it gets an IC
        self.assertFalse(pd.isna(card.loc["stock_vol", "ic_10d"]))


if __name__ == "__main__":
    unittest.main()
