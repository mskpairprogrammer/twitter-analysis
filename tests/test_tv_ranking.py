"""TradingView ideas in the Gemini ranking: the local review, the candidate list and the consolidation."""

from __future__ import annotations

import contextlib
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from trade_ideas.combined import auto_pipeline, combined_rankings
from trade_ideas.core import extractors, medallion
from trade_ideas.stocktwits import stocktwits_rankings
from trade_ideas.tradingview import tv_rankings, tv_scraper


def _idea(idea_id: str, symbol: str, direction: str | None, published: str, title: str = "", text: str = ""):
    return tv_scraper.Idea(id=idea_id, url=f"https://www.tradingview.com/chart/{symbol}/{idea_id}-x/",
                           author=f"author_{idea_id}", title=title or f"{symbol} idea", text=text,
                           symbol=f"NASDAQ:{symbol}", direction=direction, published_at=published)


class FakeReviewer:
    """Scores by what the text says, like the local reviewer: entry/target/stop quotes when present."""

    model = "fake-ollama"

    def __init__(self, fail: set[str] | None = None):
        self.fail = fail or set()
        self.seen: list[str] = []

    def review(self, text: str) -> stocktwits_rankings.Review:
        self.seen.append(text)
        if any(word in text for word in self.fail):
            error = extractors.ExtractionError("bad JSON")
            error.per_post = True
            raise error
        has = {k: (k in text) for k in ("entry", "target", "stop")}
        return stocktwits_rankings.Review(
            score=20 * sum(has.values()), ticker=None, direction="long" if "buy" in text else None,
            entry="entry 100" if has["entry"] else None, target="target 120" if has["target"] else None,
            stop="stop 95" if has["stop"] else None, thesis=None)


class TvRankingTestCase(unittest.TestCase):
    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.path = Path(self._dir.name) / "test.db"
        with contextlib.closing(medallion.connect(self.path)) as db:
            medallion.init_schema(db)
            tv_rankings.ensure_schema(db)
            for idea in (
                _idea("AAAAAAA1", "NVDA", "long", "2026-12-15T15:00:00Z", text="entry 100, target 120, stop 95"),
                _idea("AAAAAAA2", "TSLA", "short", "2026-12-16T15:00:00Z", text="entry 250, stop 260"),
                _idea("AAAAAAA3", "AAPL", None, "2026-12-16T16:00:00Z", text="buy the dip, entry and stop"),
                _idea("AAAAAAA4", "MSFT", "long", "2026-12-01T15:00:00Z", text="old idea, entry"),
            ):
                tv_scraper.save(db, idea)
            tv_scraper.save(db, tv_scraper.Idea(id="AAAAAAA5", url="https://www.tradingview.com/chart/x/AAAAAAA5-y/",
                                                author="edu", title="How to read volume",
                                                published_at="2026-12-16T15:00:00Z"))

    def tearDown(self):
        self._dir.cleanup()


class ReviewTests(TvRankingTestCase):
    def test_reviews_each_idea_with_a_ticker_once_and_the_label_counts_as_the_direction(self):
        reviewer = FakeReviewer()
        done = tv_rankings.review(self.path, reviewer=reviewer)
        self.assertEqual(done, {"reviewed": 4, "failed": 0, "left": 0})  # the idea with no ticker is left out
        self.assertIn("NVDA idea\nentry 100, target 120, stop 95", reviewer.seen)
        ideas = {i["ticker"]: i for i in tv_rankings.top_ideas(self.path, limit=10)}
        self.assertEqual(ideas["NVDA"]["score"], 60 + tv_rankings.LABEL_POINTS)  # quotes + the Long label
        self.assertEqual(ideas["NVDA"]["direction"], "long")
        self.assertEqual(ideas["TSLA"]["direction"], "short")
        self.assertEqual(ideas["AAPL"]["direction"], "long")  # the model's quote, no label to add
        self.assertEqual(ideas["AAPL"]["score"], 40)
        self.assertEqual(tv_rankings.review(self.path, reviewer=reviewer)["reviewed"], 0)  # nothing new

    def test_bad_output_is_saved_as_failed_and_not_retried(self):
        done = tv_rankings.review(self.path, reviewer=FakeReviewer(fail={"TSLA"}))
        self.assertEqual((done["reviewed"], done["failed"]), (3, 1))
        self.assertEqual(tv_rankings.counts(self.path), {"ideas": 4, "reviewed": 3, "failed": 1})
        self.assertNotIn("TSLA", {i["ticker"] for i in tv_rankings.top_ideas(self.path, limit=10)})
        self.assertEqual(tv_rankings.pending(self.path, limit=10), [])

    def test_a_reviewer_that_cant_be_reached_stops_the_run(self):
        class Down:
            model = "m"

            def review(self, text):
                raise extractors.ExtractionError("connection refused")

        with self.assertRaises(extractors.ExtractionError):
            tv_rankings.review(self.path, reviewer=Down())
        self.assertEqual(tv_rankings.counts(self.path)["reviewed"], 0)

    def test_since_and_limit_bound_the_run(self):
        done = tv_rankings.review(self.path, reviewer=FakeReviewer(), limit=1, since="2026-12-10")
        self.assertEqual(done, {"reviewed": 1, "failed": 0, "left": 2})  # MSFT is before the window

    def test_top_ideas_filters_by_window_and_ticker_best_first(self):
        tv_rankings.review(self.path, reviewer=FakeReviewer())
        window = tv_rankings.top_ideas(self.path, limit=10, start_date="2026-12-15", end_date="2026-12-16")
        self.assertEqual([i["ticker"] for i in window], ["NVDA", "TSLA", "AAPL"])  # 75, 55, 40
        self.assertEqual(window[0]["market_date"], "2026-12-15")
        self.assertEqual(window[0]["url"], "https://www.tradingview.com/chart/NVDA/AAAAAAA1-x/")
        only = tv_rankings.top_ideas(self.path, limit=10, tickers=["$tsla"])
        self.assertEqual([i["ticker"] for i in only], ["TSLA"])


class ConsolidateTests(TvRankingTestCase):
    def consolidate(self, **options):
        seen = {}

        class FakeConsolidator:
            def __init__(self, model, client=None):
                pass

            def rank(self, x_ideas, st_ideas, limit, tv_ideas=None):
                seen["tv"] = tv_ideas
                return [combined_rankings.CombinedPick(source="tradingview", index=1, rationale="clear levels")]

        with patch.object(combined_rankings, "GeminiConsolidator", FakeConsolidator), patch.object(
            combined_rankings.extractors, "missing_key", return_value=None
        ), patch.object(combined_rankings.extractors, "resolve_settings", return_value=("gemini", "gemini-test")):
            job_id = combined_rankings.consolidate(self.path, x_limit=10, st_limit=10, combined_limit=10, **options)
        return job_id, seen

    def test_tradingview_ideas_go_to_gemini_and_a_pick_lands_in_the_ranking(self):
        tv_rankings.review(self.path, reviewer=FakeReviewer())
        job_id, seen = self.consolidate(tv_limit=10)
        self.assertEqual([i["ticker"] for i in seen["tv"]][:1], ["NVDA"])
        status = combined_rankings.latest(self.path)
        self.assertEqual((status.status, status.tv_count), ("completed", 3))  # MSFT is under the detail bar
        frame, total = combined_rankings.items_frame(self.path, job_id)
        self.assertEqual(total, 1)
        self.assertEqual(frame.loc[0, "source"], "tradingview")
        self.assertEqual(frame.loc[0, "ticker"], "NVDA")
        self.assertEqual(frame.loc[0, "author"], "author_AAAAAAA1")
        self.assertEqual(combined_rankings.job_tickers(self.path, job_id), ["NVDA"])

    def test_the_tradingview_window_follows_the_stocktwits_dates(self):
        tv_rankings.review(self.path, reviewer=FakeReviewer())
        _job, seen = self.consolidate(tv_limit=10, st_start="2026-12-16", st_end="2026-12-16")
        self.assertEqual(sorted(i["ticker"] for i in seen["tv"]), ["AAPL", "TSLA"])

    def test_without_tv_limit_nothing_changes(self):
        tv_rankings.review(self.path, reviewer=FakeReviewer())
        with self.assertRaises(ValueError):  # no X or Stocktwits ideas, and TradingView is left out
            self.consolidate()


class MigrationTests(unittest.TestCase):
    def test_an_old_items_table_is_rebuilt_to_take_tradingview_and_keeps_its_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.db"
            with contextlib.closing(sqlite3.connect(path)) as db:
                db.executescript(
                    "CREATE TABLE combined_ranking_jobs (job_id TEXT PRIMARY KEY, created_at TEXT NOT NULL, "
                    "model TEXT NOT NULL, x_job_id TEXT, st_job_id TEXT, x_count INTEGER NOT NULL, "
                    "st_count INTEGER NOT NULL, status TEXT NOT NULL, error TEXT);"
                    "CREATE TABLE combined_ranking_items (job_id TEXT NOT NULL, rank INTEGER NOT NULL, "
                    "source TEXT NOT NULL CHECK (source IN ('x', 'stocktwits')), message_id TEXT NOT NULL, "
                    "score INTEGER, ticker TEXT, direction TEXT, entry TEXT, target TEXT, stop TEXT, thesis TEXT, "
                    "url TEXT, author TEXT, created_at TEXT, rationale TEXT NOT NULL, PRIMARY KEY (job_id, rank));"
                    "INSERT INTO combined_ranking_jobs VALUES ('j','2026-12-01','m',NULL,NULL,1,0,'completed',NULL);"
                    "INSERT INTO combined_ranking_items (job_id,rank,source,message_id,rationale) "
                    "VALUES ('j',1,'x','42','why');")
            with contextlib.closing(medallion.connect(path)) as db:
                medallion.init_schema(db)
                combined_rankings.ensure_schema(db)
                combined_rankings.ensure_schema(db)  # twice is fine
                db.execute("INSERT INTO combined_ranking_items (job_id,rank,source,message_id,rationale) "
                           "VALUES ('j',2,'tradingview','AAAAAAA1','why')")
                rows = db.execute("SELECT rank, source FROM combined_ranking_items ORDER BY rank").fetchall()
            self.assertEqual(rows, [(1, "x"), (2, "tradingview")])
            self.assertEqual(combined_rankings.latest(path).tv_count, 0)


class PipelineTests(TvRankingTestCase):
    def test_the_review_step_runs_after_stocktwits_and_before_the_ranking(self):
        steps = list(auto_pipeline.STEPS)
        self.assertLess(steps.index("st_review"), steps.index("tv_review"))
        self.assertLess(steps.index("tv_review"), steps.index("gemini"))
        self.assertEqual(auto_pipeline.STEP_LABELS["tv_review"], "TradingView review")

    def test_run_tv_review_counts_new_reviews_for_the_ranking(self):
        cfg = {"tv_review_limit": 50}
        with patch.object(tv_rankings, "review", return_value={"reviewed": 3, "failed": 1, "left": 2}) as review:
            detail, fresh = auto_pipeline.run_tv_review(self.path, cfg, "2026-12-15")
        self.assertEqual(fresh, 3)
        self.assertEqual(detail, "3 new reviewed, 1 failed, 2 left for the next run")
        self.assertEqual(review.call_args.kwargs["since"], "2026-12-15")

    def test_run_tv_review_skips_without_ideas(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(auto_pipeline.Skipped):
                auto_pipeline.run_tv_review(Path(directory) / "empty.db", {"tv_review_limit": 50}, "2026-12-15")

    def test_the_ranking_summary_names_the_tradingview_count(self):
        tv_rankings.review(self.path, reviewer=FakeReviewer())
        cfg = {"gemini_x_limit": 10, "gemini_st_limit": 10, "gemini_combined_limit": 10, "gemini_tv_limit": 10}

        class FakeConsolidator:
            def __init__(self, model, client=None):
                pass

            def rank(self, x_ideas, st_ideas, limit, tv_ideas=None):
                return [combined_rankings.CombinedPick(source="tradingview", index=1, rationale="r")]

        with patch.object(combined_rankings, "GeminiConsolidator", FakeConsolidator), patch.object(
            extractors, "missing_key", return_value=None
        ), patch.object(extractors, "resolve_settings", return_value=("gemini", "gemini-test")):
            detail = auto_pipeline.run_gemini(self.path, cfg, "2026-12-15", "2026-12-16", fresh=3)
        self.assertEqual(detail, "2026-12-15 → 2026-12-16: ranked from 0 X + 0 Stocktwits + 3 TradingView ideas")


if __name__ == "__main__":
    unittest.main()
