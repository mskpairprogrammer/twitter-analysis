"""Last month's best authors on the For you page."""

from __future__ import annotations

import unittest
from datetime import date
from unittest.mock import patch

import pandas as pd

from trade_ideas.core import settings
from trade_ideas.edge import leaders

TODAY = date(2026, 12, 20)
CFG = {**settings.edge(), "scorecard_horizon": 10, "return_cap_pct": 15.0, "min_calls": 5, "recent_fraction": 0.3}


def outcomes(rows):
    """rows: (source, author, ticker, call_date, exc_10d or None)."""
    frame = pd.DataFrame(rows, columns=["source", "author", "ticker", "call_date", "exc_10d"])
    return frame.assign(author_key=frame["author"].str.lower(), ret_10d=frame["exc_10d"], direction=1)


class BoardTests(unittest.TestCase):
    def setUp(self):
        patcher = patch.object(leaders.settings, "edge", return_value=CFG)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_ranks_authors_on_closed_calls_from_the_last_month(self):
        rows = [("x", "Ace", "MU", "2026-12-01", 4.0), ("x", "Ace", "NVDA", "2026-11-28", 40.0),  # capped at 15
                ("x", "Ace", "AMD", "2026-11-25", -1.0),
                ("x", "Ace", "MU", "2026-12-15", None),  # hold not closed yet: doesn't count
                ("stocktwits", "Bob", "TSLA", "2026-12-02", 2.0), ("stocktwits", "Bob", "TSLA", "2026-12-03", 2.0),
                ("stocktwits", "Bob", "RH", "2026-12-04", 1.0),
                ("x", "Old", "SPY", "2026-10-01", 30.0), ("x", "Old", "SPY", "2026-10-02", 30.0),  # before the month
                ("x", "Old", "SPY", "2026-12-05", 1.0),
                ("x", "Thin", "GME", "2026-12-01", 15.0)]  # one call: not enough
        board = leaders.board(outcomes(rows), today=TODAY, days=30, min_calls=3)
        self.assertEqual(board["author"].tolist(), ["Ace", "Bob"])
        ace = board.iloc[0]
        self.assertEqual((ace["calls"], ace["avg_return_pct"], ace["best_ticker"], ace["best_pct"]), (3, 6.0, "NVDA", 15.0))
        self.assertAlmostEqual(ace["hit_rate"], 2 / 3)
        self.assertEqual(board.attrs["first"], "2026-11-20")
        self.assertEqual(ace["basis"], "excess vs benchmark")

    def test_all_time_verdict_sits_next_to_the_month(self):
        history = [("x", "Ace", "MU", f"2026-0{m}-1{d}", -5.0) for m in (6, 7, 8) for d in range(4)]  # 12 losers
        month = [("x", "Ace", "MU", f"2026-12-0{d}", 3.0) for d in range(1, 4)]
        board = leaders.board(outcomes(history + month), today=TODAY, min_calls=3)
        self.assertEqual(board.iloc[0]["verdict"], "Fade")

    def test_empty_inputs(self):
        self.assertTrue(leaders.board(pd.DataFrame(), today=TODAY).empty)
        self.assertTrue(leaders.board(outcomes([("x", "Ace", "MU", "2026-12-01", None)]), today=TODAY).empty)


if __name__ == "__main__":
    unittest.main()
