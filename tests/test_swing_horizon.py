"""Authors are scored on a 10-trading-day hold (swing trades), and the old guarantees still hold there."""

from __future__ import annotations

import tomllib
import unittest
from unittest.mock import patch

import pandas as pd

from trade_ideas.core import settings
from trade_ideas.edge import evidence, scorecard, strategy

DAYS = [d.date().isoformat() for d in pd.bdate_range("2026-10-01", periods=40)]


def bars(symbol: str, closes: list[float]) -> pd.DataFrame:
    return pd.DataFrame({"symbol": symbol, "bar_date": DAYS[: len(closes)], "open": closes, "high": closes,
                         "low": closes, "close": closes, "volume": 1_000_000})


def call(day: int, author: str = "a", ticker: str = "AAA", direction: int = 1) -> dict:
    return {"source": "x", "author": author, "author_key": author, "ticker": ticker, "direction": direction,
            "call_date": DAYS[day], "posted_at": None, "message_id": f"{author}{day}{ticker}"}


class SwingHorizonSettingsTests(unittest.TestCase):
    def test_the_app_scores_authors_on_ten_day_moves(self):
        with settings.CONFIG_PATH.open("rb") as handle:
            edge = tomllib.load(handle)["edge"]
        self.assertEqual(edge["scorecard_horizon"], 10)
        self.assertIn(10, edge["horizons"])
        self.assertEqual(settings.edge()["scorecard_horizon"], 10)
        self.assertIn(10, settings.edge()["horizons"])

    def test_defaults_without_an_edge_section_are_ten_days_too(self):
        with patch.object(settings, "section", side_effect=KeyError("edge")):
            cfg = settings.edge()
        self.assertEqual(cfg["scorecard_horizon"], 10)
        self.assertIn(10, cfg["horizons"])

    def test_a_scoring_horizon_missing_from_horizons_is_still_measured(self):
        # Before: author records came back empty when scorecard_horizon wasn't in the horizons list.
        with patch.object(settings, "section", return_value={"horizons": [1, 3, 5, 20], "scorecard_horizon": 15}):
            cfg = settings.edge()
        self.assertEqual(cfg["horizons"], [1, 3, 5, 15, 20])

    def test_an_older_config_that_still_says_five_days_keeps_five(self):
        with patch.object(settings, "section", return_value={"horizons": [1, 3, 5, 20], "scorecard_horizon": 5}):
            cfg = settings.edge()
        self.assertEqual((cfg["scorecard_horizon"], cfg["horizons"]), (5, [1, 3, 5, 20]))

    def test_evidence_placeholder_names_the_ten_day_hold(self):
        self.assertEqual(evidence.Evidence().horizon, 10)


class SwingHorizonOutcomeTests(unittest.TestCase):
    def setUp(self):
        cfg = {**settings.edge(), "min_calls": 3, "recent_fraction": 0.4, "benchmark": "SPY"}
        patcher = patch.object(settings, "edge", return_value=cfg)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_outcomes_have_ten_day_columns_and_no_peek_past_the_last_bar(self):
        closes = [100.0 + i for i in range(30)]
        prices = pd.concat([bars("AAA", closes), bars("SPY", [400.0] * 30)])
        outcomes = scorecard.compute_outcomes(pd.DataFrame([call(5), call(22)]), prices)
        self.assertIn("ret_10d", outcomes)
        self.assertIn("exc_10d", outcomes)
        first, late = outcomes.iloc[0], outcomes.iloc[1]
        self.assertAlmostEqual(first["ret_10d"], (closes[15] / closes[5] - 1) * 100)
        # Day 22 has 7 sessions after it: its 5-day move is known, its 10-day move isn't yet.
        self.assertFalse(pd.isna(late["ret_5d"]))
        self.assertTrue(pd.isna(late["ret_10d"]))

    def test_verdict_follows_the_ten_day_move_not_the_five_day_pop(self):
        # A pop that fades: +5% after 5 sessions, -5% after 10. A day trader's Follow is a swing trader's Fade.
        rows = []
        for i in range(6):
            rows.append({**call(i), "ret_5d": 5.0, "exc_5d": 5.0, "ret_10d": -5.0, "exc_10d": -5.0})
        card = scorecard.author_scorecard(pd.DataFrame(rows)).set_index("author")
        self.assertEqual(card.loc["a", "verdict"], "Fade")
        self.assertEqual(scorecard.author_scorecard(pd.DataFrame(rows), horizon=5).set_index("author").loc["a", "verdict"],
                         "Follow")

    def test_strategy_record_waits_for_the_ten_day_exit(self):
        frame = pd.DataFrame([{**call(0), "entry_date": DAYS[0], "entry_mode": "close", "ret_10d": 4.0},
                              {**call(7), "entry_date": DAYS[7], "entry_mode": "close", "ret_10d": 1.0},
                              {**call(12), "entry_date": DAYS[12], "entry_mode": "close", "ret_10d": 0.0}])
        timed = strategy.prior_record(strategy.timing(frame, DAYS, 10), "ret_10d", k=0, cap=15)
        # Day 7: day 0's trade is still open until day 10. Day 12: it has closed, day 7's hasn't.
        self.assertEqual(list(timed["prior_calls"]), [0, 0, 1])


if __name__ == "__main__":
    unittest.main()
