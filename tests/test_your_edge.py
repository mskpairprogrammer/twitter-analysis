"""Your edge versus the app's: your trades and the app's top-3 ideas scored the same way."""

from __future__ import annotations

import contextlib
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from trade_ideas.combined import combined_rankings
from trade_ideas.core import market_data
from trade_ideas.core import medallion
from trade_ideas.edge import edge_store
from trade_ideas.edge import idea_tracker
from trade_ideas.edge import risk
from trade_ideas.edge import your_edge

DAYS = pd.bdate_range("2026-09-01", periods=60).strftime("%Y-%m-%d").tolist()


def series(symbol, start, step):
    closes = start + step * np.arange(len(DAYS))
    return [(symbol, d, c, c * 1.01, c * 0.99, c, 1e6) for d, c in zip(DAYS, closes)]


class EdgeTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "edge.db"
        with contextlib.closing(medallion.connect(self.path)) as db:
            medallion.init_schema(db)
            market_data.ensure_schema(db)
            edge_store.ensure_schema(db)
            combined_rankings.ensure_schema(db)
            idea_tracker.ensure_schema(db)
            rows = series("SPY", 500, 0.0) + series("UP", 100, 1.0) + series("DOWN", 100, -0.5) + series("FLAT", 100, 0.0)
            db.executemany("INSERT INTO price_bars VALUES (?,?,?,?,?,?,?)", rows)
            ranked_at = f"{DAYS[10]}T15:00:00+00:00"
            db.execute("INSERT INTO combined_ranking_jobs (job_id,created_at,model,x_count,st_count,status) "
                       "VALUES ('j',?, 'm',3,0,'completed')", (ranked_at,))
            # The app's top 3: UP (rank 1), DOWN (rank 2), FLAT (rank 3), all long.
            for rank, ticker in enumerate(("UP", "DOWN", "FLAT"), 1):
                db.execute("INSERT INTO idea_candidates (job_id,source,message_id,ticker,side,entry,url,posted_at,"
                           "market_date,asset_type,sent,picked_rank,recorded_at) VALUES "
                           "('j','x',?,?,'long',100,?,?,?,'stock',1,?,?)",
                           (str(rank), ticker, f"https://x.com/a/status/{rank}", ranked_at, DAYS[10], rank, ranked_at))
            db.commit()
        logged = f"{DAYS[12]}T15:00:00+00:00"
        # You took UP (the app's #1, matched by its post) and a short in FLAT of your own; you watched DOWN.
        for ticker, side, url, status in (("UP", "long", "https://x.com/a/status/1", "open"),
                                          ("FLAT", "short", None, "closed"), ("DOWN", "long", None, "watching")):
            trade_id = edge_store.add_trade(self.path, ticker=ticker, side=side, entry=100,
                                            stop=95 if side == "long" else 105, url=url,
                                            status="watching" if status == "watching" else "open")
            if status == "closed":
                edge_store.update_trade(self.path, trade_id, status="closed", exit_price=100.0)
        risk.log_decision(self.path, decision="pass", ticker="DOWN", side="long", entry=100, target=110, stop=95,
                          shares=10, checks=[])
        with contextlib.closing(medallion.connect(self.path)) as db:
            db.execute("UPDATE trade_journal SET created_at=?", (logged,))
            db.execute("UPDATE trade_decisions SET created_at=?", (logged,))
            db.commit()

    def test_compare_splits_your_trades_from_the_apps_picks(self):
        result = your_edge.compare(self.path, horizon=10)
        table = result["table"].set_index("group")
        self.assertEqual(table.loc["Your trades", "ideas"], 2)  # watching DOWN doesn't count
        self.assertEqual(table.loc["App's top 3", "ideas"], 3)
        self.assertEqual(table.loc["Your trades the app ranked top 3", "ideas"], 1)
        self.assertEqual(table.loc["Your own picks", "ideas"], 1)  # the FLAT short
        self.assertEqual(table.loc["App's top 3 you didn't take", "ideas"], 2)  # DOWN and FLAT long
        self.assertEqual(table.loc["Setups you passed on", "ideas"], 1)
        trades = result["trades"].set_index("ticker")
        self.assertEqual(trades.loc["UP", "app_rank"], 1.0)
        self.assertTrue(pd.isna(trades.loc["FLAT", "app_rank"]))  # a short: not the app's long FLAT
        # UP rose and FLAT stayed flat; the top 3 had UP, a faller and a flat one, so you beat it.
        self.assertGreater(table.loc["Your trades", "avg_excess_pct"], table.loc["App's top 3", "avg_excess_pct"])
        self.assertGreater(result["edge"], 0)
        self.assertGreater(result["filter"], 0)  # the top-3 idea you took beat the two you skipped
        self.assertLess(table.loc["Setups you passed on", "avg_excess_pct"], 0)  # passing on DOWN was right

    def test_nothing_until_a_trade_is_taken(self):
        with contextlib.closing(medallion.connect(self.path)) as db:
            db.execute("UPDATE trade_journal SET status='watching'")
            db.commit()
        result = your_edge.compare(self.path, horizon=10)
        self.assertTrue(result["table"].empty)
        self.assertIsNone(result["edge"])

    def test_not_scored_before_the_window_ends(self):
        with contextlib.closing(medallion.connect(self.path)) as db:
            db.execute("UPDATE trade_journal SET created_at=?", (f"{DAYS[-3]}T15:00:00+00:00",))
            db.commit()
        table = your_edge.compare(self.path, horizon=10)["table"].set_index("group")
        self.assertEqual(table.loc["Your trades", "scored"], 0)  # 10 sessions haven't passed yet

    def test_journal_page_shows_the_comparison(self):
        from streamlit.testing.v1 import AppTest

        from trade_ideas.pages.x import dashboard

        dashboard.load.clear()
        with patch.dict(os.environ, {"DB_PATH": str(self.path)}), \
                patch.object(your_edge.settings, "edge", return_value={**your_edge.settings.edge(), "scorecard_horizon": 10}):
            at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "trade_ideas/pages/edge/journal_page.py"),
                                   default_timeout=60).run()
        self.assertEqual(len(at.exception), 0, at.exception)
        self.assertIn("🆚 Your edge versus the app's", [s.value for s in at.subheader])
        edge = next(m for m in at.metric if m.label == "Your edge per trade")
        self.assertTrue(edge.value.startswith("+"), edge.value)
        self.assertTrue(any("Your trades beat the app's top 3" in m.value and "mostly luck" in m.value
                            for m in at.markdown))


if __name__ == "__main__":
    unittest.main()
