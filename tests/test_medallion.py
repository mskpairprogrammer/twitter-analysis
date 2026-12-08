import contextlib
import io
import os
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd
from streamlit.testing.v1 import AppTest

import analytics
import combined_rankings
import medallion
import stocktwits_analysis
import stocktwits_rankings
import stocktwits_store
from x_trade_scraper import FeedProcessor, TradeTip, Tweet

DASHBOARD = Path(__file__).resolve().parent.parent / "dashboard.py"


def tweet(tweet_id, text="Buy $ABC above 10", posted_at=None):
    return Tweet(tweet_id, "@alice", f"https://x.com/alice/status/{tweet_id}", text, posted_at)


def tip(**overrides):
    values = dict(
        is_trading_tip=True, ticker="$abc", sentiment="bullish", entry_or_level="not specified", thesis="  x  y "
    )
    return TradeTip(**{**values, **overrides})


def add_tip(db, tweet_id, author, ticker, sentiment, posted_at, is_tip=True):
    medallion.write_bronze(
        db, tweet_id=tweet_id, author=author, url="u", text="t", feed_url="f", posted_at=posted_at
    )
    medallion.write_silver(
        db, tweet_id=tweet_id, author=author, url="u", text="t", is_trading_tip=is_tip, ticker=ticker,
        sentiment=sentiment, entry_or_level=None, thesis=None, model="m", posted_at=posted_at,
    )


class MedallionTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.extractor = Mock()
        self.extractor.extract.return_value = tip()
        self.processor = FeedProcessor(self.db, self.extractor, feed_url="https://x.com/home", model_name="m")

    def tearDown(self):
        self.db.close()

    def test_new_post_flows_through_bronze_and_silver_with_cleaning(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.processor.process([tweet("1", posted_at="2026-11-28T02:30:00.000Z")])
        bronze = self.db.execute("SELECT tweet_id, text, feed_url, market_date FROM bronze_tweets").fetchall()
        silver = self.db.execute(
            "SELECT ticker, sentiment, entry_or_level, thesis, model, market_date FROM silver_tips"
        ).fetchall()
        self.assertEqual(bronze, [("1", "Buy $ABC above 10", "https://x.com/home", "2026-11-27")])
        self.assertEqual(silver, [("ABC", "bullish", None, "x y", "m", "2026-11-27")])
        self.assertEqual(self.processor.tips_found, 1)

    def test_failed_llm_call_keeps_bronze_and_allows_retry(self):
        self.extractor.extract.side_effect = RuntimeError("down")
        with self.assertRaises(RuntimeError):
            self.processor.process([tweet("1")])
        self.assertEqual(self.db.execute("SELECT count(*) FROM bronze_tweets").fetchone()[0], 1)
        self.assertEqual(self.db.execute("SELECT count(*) FROM silver_tips").fetchone()[0], 0)
        self.assertEqual(self.db.execute("SELECT count(*) FROM seen_tweets").fetchone()[0], 0)

        self.extractor.extract.side_effect = None
        self.extractor.extract.return_value = tip()
        retry = FeedProcessor(self.db, self.extractor)
        with contextlib.redirect_stdout(io.StringIO()):
            retry.process([tweet("1")])
        self.assertEqual(self.db.execute("SELECT count(*) FROM bronze_tweets").fetchone()[0], 1)
        self.assertEqual(self.db.execute("SELECT count(*) FROM silver_tips").fetchone()[0], 1)

    def test_textless_post_is_bronze_only(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.processor.process([tweet("1", "")])
        self.assertEqual(self.db.execute("SELECT count(*) FROM bronze_tweets").fetchone()[0], 1)
        self.assertEqual(self.db.execute("SELECT count(*) FROM silver_tips").fetchone()[0], 0)

    def test_market_date_uses_eastern_time_and_falls_back(self):
        self.assertEqual(medallion.market_date("2026-11-28T02:30:00.000Z", "x"), "2026-11-27")
        self.assertEqual(medallion.market_date("2026-11-28T06:00:00+00:00", "x"), "2026-11-28")
        self.assertEqual(medallion.market_date(None, "2026-11-28T15:00:00+00:00"), "2026-11-28")
        self.assertEqual(medallion.market_date("garbage", "2026-11-28T15:00:00+00:00"), "2026-11-28")

    def test_old_database_is_migrated_and_dated(self):
        old = sqlite3.connect(":memory:")
        old.executescript(
            """
            CREATE TABLE bronze_tweets (tweet_id TEXT PRIMARY KEY, author TEXT NOT NULL, url TEXT NOT NULL,
                text TEXT NOT NULL, feed_url TEXT NOT NULL, scraped_at TEXT NOT NULL);
            CREATE TABLE silver_tips (tweet_id TEXT PRIMARY KEY, author TEXT NOT NULL, url TEXT NOT NULL,
                text TEXT NOT NULL, is_trading_tip INTEGER NOT NULL, ticker TEXT, sentiment TEXT,
                entry_or_level TEXT, thesis TEXT, model TEXT NOT NULL, processed_at TEXT NOT NULL);
            INSERT INTO bronze_tweets VALUES ('1','@a','u','','f','2026-11-28T02:40:00+00:00');
            INSERT INTO silver_tips VALUES ('1','@a','u','',1,'ABC','bullish',NULL,NULL,'m','2026-11-28T02:40:00+00:00');
            """
        )
        medallion.init_schema(old)
        medallion.init_schema(old)  # idempotent
        self.assertEqual(old.execute("SELECT market_date FROM bronze_tweets").fetchone(), ("2026-11-27",))
        self.assertEqual(old.execute("SELECT market_date FROM silver_tips").fetchone(), ("2026-11-27",))
        old.close()

    def test_version_three_database_gains_x_review_tables(self):
        medallion.init_schema(self.db)
        add_tip(self.db, "1", "@a", "ABC", "bullish", "2026-11-28T15:00:00Z")
        self.db.executescript(
            "DROP TABLE x_ranking_queue; DROP TABLE x_ranking_jobs; PRAGMA user_version=3;"
        )
        medallion.init_schema(self.db)
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM x_ranking_jobs").fetchone(), (0,))
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM silver_tips").fetchone(), (1,))

    def test_version_four_database_gains_review_cache(self):
        medallion.init_schema(self.db)
        self.db.executescript(
            "DROP TABLE x_ranking_cache; DROP TABLE x_ranking_queue; DROP TABLE x_ranking_jobs;"
            "CREATE TABLE x_ranking_jobs (job_id TEXT PRIMARY KEY, model TEXT);"
            "CREATE TABLE x_ranking_queue (job_id TEXT, message_id TEXT, status TEXT);"
            "INSERT INTO x_ranking_jobs VALUES ('old','m'); PRAGMA user_version=4;"
        )
        medallion.init_schema(self.db)
        self.assertIn("review_version", {r[1] for r in self.db.execute("PRAGMA table_info(x_ranking_jobs)")})
        self.assertIn("reused", {r[1] for r in self.db.execute("PRAGMA table_info(x_ranking_queue)")})
        self.assertEqual(self.db.execute("SELECT review_version FROM x_ranking_jobs").fetchone(), (None,))
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM x_ranking_cache").fetchone(), (0,))

    def test_gold_views_are_daily_and_count_tips_only(self):
        add_tip(self.db, "1", "@a", "abc", "bullish", "2026-11-27T15:00:00Z")
        add_tip(self.db, "2", "@b", "$ABC", "bearish", "2026-11-27T16:00:00Z")
        add_tip(self.db, "3", "@a", "ABC", "bullish", "2026-11-28T15:00:00Z")
        add_tip(self.db, "4", "@a", None, None, "2026-11-28T16:00:00Z", is_tip=False)
        medallion.write_bronze(
            self.db, tweet_id="5", author="@a", url="u", text="", feed_url="f", posted_at="2026-11-28T17:00:00Z"
        )

        self.assertEqual(
            self.db.execute(
                "SELECT market_date, ticker, tips, bullish, bearish, net_sentiment FROM gold_ticker_daily "
                "ORDER BY market_date"
            ).fetchall(),
            [("2026-11-27", "ABC", 2, 1, 1, 0.0), ("2026-11-28", "ABC", 1, 1, 0, 1.0)],
        )
        self.assertEqual(
            self.db.execute(
                "SELECT market_date, author, posts_analyzed, tips FROM gold_author_daily "
                "WHERE author = '@a' ORDER BY market_date"
            ).fetchall(),
            [("2026-11-27", "@a", 1, 1), ("2026-11-28", "@a", 2, 1)],
        )
        self.assertEqual(
            self.db.execute(
                "SELECT market_date, posts, analyzed, tips, bullish, bearish FROM gold_daily_overview "
                "ORDER BY market_date"
            ).fetchall(),
            [("2026-11-27", 2, 2, 2, 1, 1), ("2026-11-28", 3, 2, 1, 1, 0)],
        )

    def test_gold_views_zero_null_sentiments_and_ignore_non_tip_sentiment(self):
        add_tip(self.db, "1", "@a", "NVDA", None, "2026-11-27T15:00:00Z", is_tip=True)
        add_tip(self.db, "2", "@b", None, "bullish", "2026-11-27T16:00:00Z", is_tip=False)
        add_tip(self.db, "3", "@c", None, None, "2026-11-27T17:00:00Z", is_tip=False)
        self.assertEqual(
            self.db.execute(
                "SELECT ticker, tips, bullish, bearish, neutral, net_sentiment FROM gold_ticker_daily"
            ).fetchall(),
            [("NVDA", 1, 0, 0, 0, 0.0)],
        )
        self.assertEqual(
            self.db.execute(
                "SELECT author, posts_analyzed, tips, bullish, bearish FROM gold_author_daily ORDER BY author"
            ).fetchall(),
            [("@a", 1, 1, 0, 0), ("@b", 1, 0, 0, 0), ("@c", 1, 0, 0, 0)],
        )

    def test_schema_creates_indexes_and_connect_sets_busy_timeout(self):
        indexes = {
            row[0]
            for row in self.db.execute("SELECT name FROM sqlite_master WHERE type = 'index'")
        }
        for name in (
            "idx_bronze_market_date",
            "idx_bronze_scraped_at",
            "idx_silver_market_date",
            "idx_silver_processed_at",
            "idx_silver_tip_date",
            "idx_runs_status_started",
        ):
            self.assertIn(name, indexes)
        with tempfile.TemporaryDirectory() as directory:
            with contextlib.closing(medallion.connect(Path(directory) / "t.db", timeout=12.0)) as conn:
                self.assertEqual(conn.execute("PRAGMA busy_timeout").fetchone()[0], 12000)

    def test_schema_setup_is_one_time_and_read_only_afterwards(self):
        with tempfile.TemporaryDirectory() as directory:
            with contextlib.closing(sqlite3.connect(Path(directory) / "t.db")) as db:
                medallion.init_schema(db)
                self.assertEqual(db.execute("PRAGMA journal_mode").fetchone()[0], "wal")
                self.assertEqual(db.execute("PRAGMA user_version").fetchone()[0], medallion.SCHEMA_VERSION)
                statements = []
                db.set_trace_callback(statements.append)
                medallion.init_schema(db)
                self.assertEqual(statements, ["PRAGMA user_version"])

    def test_run_log_records_success_and_failure(self):
        first = medallion.start_run(self.db, "feed", "m")
        self.assertEqual(self.db.execute("SELECT status FROM runs WHERE run_id = ?", (first,)).fetchone(), ("running",))
        medallion.finish_run(self.db, first, posts_captured=5, tips_found=2, status="ok")
        second = medallion.start_run(self.db, "feed", "m")
        medallion.finish_run(self.db, second, posts_captured=0, tips_found=0, status="error", error="expired")
        self.assertEqual(
            self.db.execute(
                "SELECT status, posts_captured, tips_found, error FROM runs ORDER BY run_id"
            ).fetchall(),
            [("ok", 5, 2, None), ("error", 0, 0, "expired")],
        )


class XRankingTests(unittest.TestCase):
    def test_x_review_snapshots_actionable_posts_and_resumes_failures(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.db"
            with contextlib.closing(medallion.connect(path)) as db:
                medallion.init_schema(db)
                for i in range(1, 15):
                    stamp = "2026-11-27T15:00:00Z" if i != 14 else "2026-11-28T15:00:00Z"
                    add_tip(db, str(i), "@a", "ABC", "bullish", stamp, is_tip=i != 13)
                    db.execute("UPDATE silver_tips SET text=? WHERE tweet_id=?", (f"trade {i}", str(i)))
                db.commit()
            calls = []
            failures = {"5"}

            class Reviewer:
                def __init__(self, _model):
                    pass

                def review(self, text):
                    number = text.split()[-1]
                    calls.append(number)
                    if number in failures:
                        raise stocktwits_rankings.extractors.ExtractionError("bad output", per_post=True)
                    return stocktwits_rankings.Review(int(number), None, None, None, None, None, None)

            def run_worker(db_path, job_id, **kwargs):
                self.assertEqual(kwargs["script"].name, "x_rankings.py")
                stocktwits_rankings._run(db_path, job_id, source="x")

            with patch.object(stocktwits_rankings, "LocalReviewer", Reviewer), patch.object(
                stocktwits_analysis, "_spawn", side_effect=run_worker
            ):
                self.assertTrue(stocktwits_rankings.start(path, "2026-11-27", "2026-11-27", source="x"))
                first = stocktwits_rankings.status(path, source="x")
                self.assertEqual((first.state, first.total, first.failed), ("completed", 12, 1))
                self.assertEqual(set(calls), {str(i) for i in range(1, 13)})
                failures.clear()
                self.assertTrue(stocktwits_rankings.start(path, "2026-11-27", "2026-11-27", source="x", resume=True))
                final = stocktwits_rankings.status(path, source="x")
                self.assertEqual((final.state, final.total, final.failed), ("completed", 12, 0))
                self.assertNotEqual(first.job_id, final.job_id)
                self.assertEqual(calls.count("5"), 2)
                self.assertEqual(len(calls), 13)

    def test_x_detached_worker_completes_review(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "test.db"
            with contextlib.closing(medallion.connect(path)) as db:
                medallion.init_schema(db)
                add_tip(db, "1", "@a", "ABC", "bullish", "2026-11-27T15:00:00Z")
            (root / "sitecustomize.py").write_text(
                "from types import SimpleNamespace as N\n"
                "import extractors\n"
                "class FakeExtractor:\n"
                "    def __init__(self, model, client=None):\n"
                "        self.client = N(chat=N(completions=N(parse=self.parse)))\n"
                "    def parse(self, **kwargs):\n"
                "        parsed = N(ticker_quote=None, direction_quote=None, entry_quote=None, "
                "target_quote=None, stop_quote=None, thesis_quote=None)\n"
                "        return N(choices=[N(message=N(refusal=None, parsed=parsed))])\n"
                "extractors.OllamaTipExtractor = FakeExtractor\n", encoding="utf-8"
            )
            env = os.environ.copy()
            env["PYTHONPATH"] = str(root) + os.pathsep + str(DASHBOARD.parent)
            env["OLLAMA_BASE_URL"] = "http://localhost:11434/v1"
            result = subprocess.run(
                [sys.executable, "-c",
                 "import sys; from pathlib import Path; import stocktwits_rankings; "
                 "assert stocktwits_rankings.start(Path(sys.argv[1]), '2026-11-27', '2026-11-27', source='x')",
                 str(path)],
                cwd=DASHBOARD.parent, env=env, capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            deadline = time.monotonic() + 30
            while stocktwits_rankings.status(path, source="x").state == "running" and time.monotonic() < deadline:
                time.sleep(0.05)
            status = stocktwits_rankings.status(path, source="x")
            self.assertEqual((status.state, status.completed, status.failed), ("completed", 1, 0), status)


def raw_message(message_id, username="alice", body="$SPY up", created_at="2026-12-01T15:00:00Z", **extra):
    return {
        "id": message_id,
        "body": body,
        "created_at": created_at,
        "user": {"id": 1, "name": username.title(), "username": username},
        "symbols": ["spy"],
        **extra,
    }


class CombinedRankingTests(unittest.TestCase):
    def _seed_x(self, db, job_id="xjob"):
        for i in range(1, 4):
            add_tip(db, str(i), "@a", "ABC", "bullish", "2026-11-27T15:00:00Z")
            db.execute("UPDATE silver_tips SET text=? WHERE tweet_id=?", (f"x tip {i}", str(i)))
        db.execute(
            "INSERT INTO x_ranking_jobs (job_id,start_date,end_date,model,status,started_at,heartbeat_at) "
            "VALUES (?,'2026-11-27','2026-11-27','m','completed',?,?)", (job_id, time.time(), time.time())
        )
        db.executemany(
            "INSERT INTO x_ranking_queue (job_id,message_id,status,score,ticker_quote,direction_quote) "
            "VALUES (?,?,'scored',?,?,?)",
            [(job_id, str(i), 100 - i, f"TICK{i}", "long") for i in range(1, 4)],
        )
        db.commit()

    def _seed_st(self, db, job_id="stjob"):
        stocktwits_store.ensure_schema(db)
        stocktwits_store.save_messages(
            db, [stocktwits_store.parse_message(raw_message(i, body=f"st tip {i}"), "2026-12-01T16:00:00+00:00")
                 for i in range(1, 4)]
        )
        db.executemany(
            "INSERT INTO st_message_analysis (message_id,status,is_trading_tip,model) "
            "VALUES (?,'classified',1,'m')", [(i,) for i in range(1, 4)]
        )
        db.execute(
            "INSERT INTO st_ranking_jobs (job_id,start_date,end_date,model,status,started_at,heartbeat_at) "
            "VALUES (?,'2026-12-01','2026-12-01','m','completed',?,?)", (job_id, time.time(), time.time())
        )
        db.executemany(
            "INSERT INTO st_ranking_queue (job_id,message_id,status,score,ticker_quote,direction_quote) "
            "VALUES (?,?,'scored',?,?,?)",
            [(job_id, i, 80 - i, f"STICK{i}", "short") for i in range(1, 4)],
        )
        db.commit()

    def test_consolidate_persists_gemini_picks_mapped_back_to_the_original_posts(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.db"
            with contextlib.closing(medallion.connect(path)) as db:
                medallion.init_schema(db)
                self._seed_x(db)
                self._seed_st(db)

            class FakeConsolidator:
                def __init__(self, model, client=None):
                    self.model = model

                def rank(self, x_ideas, st_ideas, limit):
                    return [
                        combined_rankings.CombinedPick(source="stocktwits", index=1, rationale="best stop"),
                        combined_rankings.CombinedPick(source="x", index=2, rationale="clear entry"),
                    ]

            with patch.object(combined_rankings, "GeminiConsolidator", FakeConsolidator), patch.object(
                combined_rankings.extractors, "missing_key", return_value=None
            ), patch.object(
                combined_rankings.extractors, "resolve_settings", return_value=("gemini", "gemini-test")
            ):
                job_id = combined_rankings.consolidate(path, x_limit=10, st_limit=10, combined_limit=10)
            status = combined_rankings.latest(path)
            self.assertEqual((status.job_id, status.status, status.model), (job_id, "completed", "gemini-test"))
            self.assertEqual((status.x_count, status.st_count), (3, 3))
            with contextlib.closing(medallion.connect(path)) as db:
                rows = db.execute(
                    "SELECT rank,source,message_id,ticker,rationale FROM combined_ranking_items "
                    "WHERE job_id=? ORDER BY rank", (job_id,)
                ).fetchall()
            self.assertEqual(
                rows,
                [(1, "stocktwits", "1", "STICK1", "best stop"), (2, "x", "2", "TICK2", "clear entry")],
            )

    def test_consolidate_ignores_duplicate_and_out_of_range_picks_and_caps_at_limit(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.db"
            with contextlib.closing(medallion.connect(path)) as db:
                medallion.init_schema(db)
                self._seed_x(db)

            class FakeConsolidator:
                def __init__(self, model, client=None):
                    pass

                def rank(self, x_ideas, st_ideas, limit):
                    return [
                        combined_rankings.CombinedPick(source="x", index=1, rationale="a"),
                        combined_rankings.CombinedPick(source="x", index=1, rationale="duplicate"),
                        combined_rankings.CombinedPick(source="x", index=99, rationale="out of range"),
                        combined_rankings.CombinedPick(source="x", index=2, rationale="b"),
                        combined_rankings.CombinedPick(source="x", index=3, rationale="c"),
                    ]

            with patch.object(combined_rankings, "GeminiConsolidator", FakeConsolidator), patch.object(
                combined_rankings.extractors, "missing_key", return_value=None
            ):
                job_id = combined_rankings.consolidate(path, x_limit=10, st_limit=10, combined_limit=2)
            with contextlib.closing(medallion.connect(path)) as db:
                ranks = db.execute(
                    "SELECT rank,message_id FROM combined_ranking_items WHERE job_id=? ORDER BY rank", (job_id,)
                ).fetchall()
            self.assertEqual(ranks, [(1, "1"), (2, "2")])

    def test_consolidate_requires_gemini_key_and_at_least_one_reviewed_source(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.db"
            with contextlib.closing(medallion.connect(path)) as db:
                medallion.init_schema(db)
            with patch.object(combined_rankings.extractors, "missing_key", return_value="GEMINI_API_KEY"):
                with self.assertRaisesRegex(ValueError, "GEMINI_API_KEY"):
                    combined_rankings.consolidate(path, x_limit=10, st_limit=10, combined_limit=10)
            with patch.object(combined_rankings.extractors, "missing_key", return_value=None):
                with self.assertRaisesRegex(ValueError, "No reviewed ideas"):
                    combined_rankings.consolidate(path, x_limit=10, st_limit=10, combined_limit=10)

    def test_consolidate_records_error_job_when_gemini_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.db"
            with contextlib.closing(medallion.connect(path)) as db:
                medallion.init_schema(db)
                self._seed_x(db)

            class FailingConsolidator:
                def __init__(self, model, client=None):
                    pass

                def rank(self, x_ideas, st_ideas, limit):
                    raise RuntimeError("gemini down")

            with patch.object(combined_rankings, "GeminiConsolidator", FailingConsolidator), patch.object(
                combined_rankings.extractors, "missing_key", return_value=None
            ):
                with self.assertRaisesRegex(RuntimeError, "gemini down"):
                    combined_rankings.consolidate(path, x_limit=10, st_limit=10, combined_limit=10)
            status = combined_rankings.latest(path)
            self.assertEqual(status.status, "error")
            self.assertIn("gemini down", status.error)

    def test_consolidate_and_items_frame_filter_by_x_and_stocktwits_date_windows(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.db"
            with contextlib.closing(medallion.connect(path)) as db:
                medallion.init_schema(db)
                stocktwits_store.ensure_schema(db)
                add_tip(db, "1", "@a", "OLDX", "bullish", "2026-11-27T15:00:00Z")
                add_tip(db, "2", "@b", "NEWX", "bullish", "2026-11-29T15:00:00Z")
                db.execute(
                    "INSERT INTO x_ranking_jobs (job_id,start_date,end_date,model,status,started_at,heartbeat_at) "
                    "VALUES ('xjob','2026-11-27','2026-11-29','m','completed',?,?)", (time.time(), time.time())
                )
                db.executemany(
                    "INSERT INTO x_ranking_queue (job_id,message_id,status,score,ticker_quote,direction_quote) "
                    "VALUES ('xjob',?,'scored',?,?,?)",
                    [("1", 95, "OLDX", "long"), ("2", 85, "NEWX", "long")],
                )
                stocktwits_store.save_messages(
                    db,
                    [
                        stocktwits_store.parse_message(
                            raw_message(10, body="old st", created_at="2026-12-01T15:00:00Z"),
                            "2026-12-01T16:00:00+00:00",
                        ),
                        stocktwits_store.parse_message(
                            raw_message(11, body="new st", created_at="2026-12-03T15:00:00Z"),
                            "2026-12-03T16:00:00+00:00",
                        ),
                    ],
                )
                db.execute(
                    "INSERT INTO st_ranking_jobs (job_id,start_date,end_date,model,status,started_at,heartbeat_at) "
                    "VALUES ('stjob','2026-12-01','2026-12-03','m','completed',?,?)", (time.time(), time.time())
                )
                db.executemany(
                    "INSERT INTO st_ranking_queue (job_id,message_id,status,score,ticker_quote,direction_quote) "
                    "VALUES ('stjob',?,'scored',?,?,?)",
                    [(10, 90, "OLDST", "short"), (11, 80, "NEWST", "short")],
                )
                db.commit()

            self.assertEqual(
                stocktwits_rankings.scored_count(path, source="x", start_date="2026-11-29", end_date="2026-11-29"), 1
            )
            self.assertEqual(
                stocktwits_rankings.scored_count(
                    path, source="stocktwits", start_date="2026-12-03", end_date="2026-12-03"
                ),
                1,
            )

            seen_inputs = {}

            class CapturingConsolidator:
                def __init__(self, model, client=None):
                    pass

                def rank(self, x_ideas, st_ideas, limit):
                    seen_inputs["x"] = [i["ticker"] for i in x_ideas]
                    seen_inputs["st"] = [i["ticker"] for i in st_ideas]
                    picks = []
                    for idx in range(1, len(x_ideas) + 1):
                        picks.append(combined_rankings.CombinedPick(source="x", index=idx, rationale="x pick"))
                    for idx in range(1, len(st_ideas) + 1):
                        picks.append(
                            combined_rankings.CombinedPick(source="stocktwits", index=idx, rationale="st pick")
                        )
                    return picks

            with patch.object(combined_rankings, "GeminiConsolidator", CapturingConsolidator), patch.object(
                combined_rankings.extractors, "missing_key", return_value=None
            ):
                filtered_job = combined_rankings.consolidate(
                    path,
                    x_limit=10,
                    st_limit=10,
                    combined_limit=10,
                    x_start="2026-11-29",
                    x_end="2026-11-29",
                    st_start="2026-12-03",
                    st_end="2026-12-03",
                )
                self.assertEqual(seen_inputs, {"x": ["NEWX"], "st": ["NEWST"]})
                status = combined_rankings.latest(path)
                self.assertEqual(
                    (status.job_id, status.x_start_date, status.x_end_date, status.st_start_date, status.st_end_date),
                    (filtered_job, "2026-11-29", "2026-11-29", "2026-12-03", "2026-12-03"),
                )

                full_job = combined_rankings.consolidate(path, x_limit=10, st_limit=10, combined_limit=10)

            filtered_df, total = combined_rankings.items_frame(
                path,
                full_job,
                x_start="2026-11-29",
                x_end="2026-11-29",
                st_start="2026-12-01",
                st_end="2026-12-01",
            )
            self.assertEqual(total, 4)
            self.assertEqual(filtered_df["ticker"].tolist(), ["NEWX", "OLDST"])

    def test_ensure_schema_migrates_legacy_combined_ranking_jobs_table(self):
        legacy = sqlite3.connect(":memory:")
        self.addCleanup(legacy.close)
        legacy.execute(
            "CREATE TABLE combined_ranking_jobs ("
            "job_id TEXT PRIMARY KEY, created_at TEXT NOT NULL, model TEXT NOT NULL, "
            "x_job_id TEXT, st_job_id TEXT, x_count INTEGER NOT NULL, st_count INTEGER NOT NULL, "
            "status TEXT NOT NULL, error TEXT)"
        )
        combined_rankings.ensure_schema(legacy)
        cols = {row[1] for row in legacy.execute("PRAGMA table_info(combined_ranking_jobs)")}
        self.assertTrue({"x_start_date", "x_end_date", "st_start_date", "st_end_date", "tickers"}.issubset(cols))

    def test_consolidate_and_items_frame_filter_by_tickers(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.db"
            with contextlib.closing(medallion.connect(path)) as db:
                medallion.init_schema(db)
                stocktwits_store.ensure_schema(db)
                add_tip(db, "1", "@a", "NVDA", "bullish", "2026-11-27T15:00:00Z")
                add_tip(db, "2", "@b", "AAPL", "bullish", "2026-11-27T15:05:00Z")
                db.execute(
                    "INSERT INTO x_ranking_jobs (job_id,start_date,end_date,model,status,started_at,heartbeat_at) "
                    "VALUES ('xjob','2026-11-27','2026-11-27','m','completed',?,?)", (time.time(), time.time())
                )
                db.executemany(
                    "INSERT INTO x_ranking_queue (job_id,message_id,status,score,ticker_quote,direction_quote) "
                    "VALUES ('xjob',?,'scored',?,?,?)",
                    [("1", 95, "$NVDA", "long"), ("2", 85, "AAPL", "long")],
                )
                stocktwits_store.save_messages(
                    db,
                    [
                        stocktwits_store.parse_message(
                            raw_message(10, body="$NVDA breakout", symbols=["nvda"]), "2026-12-01T16:00:00+00:00"
                        ),
                        stocktwits_store.parse_message(
                            raw_message(11, body="$SPY short", symbols=["spy"]), "2026-12-01T16:00:00+00:00"
                        ),
                    ],
                )
                db.execute(
                    "INSERT INTO st_ranking_jobs (job_id,start_date,end_date,model,status,started_at,heartbeat_at) "
                    "VALUES ('stjob','2026-12-01','2026-12-01','m','completed',?,?)", (time.time(), time.time())
                )
                db.executemany(
                    "INSERT INTO st_ranking_queue (job_id,message_id,status,score,ticker_quote,direction_quote) "
                    "VALUES ('stjob',?,'scored',?,?,?)",
                    [(10, 90, "$NVDA", "long"), (11, 80, "$SPY", "short")],
                )
                db.commit()

            self.assertEqual(stocktwits_rankings.available_tickers(path, source="x"), ["AAPL", "NVDA"])
            self.assertEqual(stocktwits_rankings.available_tickers(path, source="stocktwits"), ["NVDA", "SPY"])
            self.assertEqual(stocktwits_rankings.scored_count(path, source="x", tickers=["$nvda"]), 1)
            self.assertEqual(stocktwits_rankings.scored_count(path, source="stocktwits", tickers=["nvda"]), 1)

            seen_inputs = {}

            class CapturingConsolidator:
                def __init__(self, model, client=None):
                    pass

                def rank(self, x_ideas, st_ideas, limit):
                    seen_inputs["x"] = [i["ticker"] for i in x_ideas]
                    seen_inputs["st"] = [i["ticker"] for i in st_ideas]
                    return [
                        *[combined_rankings.CombinedPick(source="x", index=i, rationale="x") for i in range(1, len(x_ideas) + 1)],
                        *[combined_rankings.CombinedPick(source="stocktwits", index=i, rationale="st") for i in range(1, len(st_ideas) + 1)],
                    ]

            with patch.object(combined_rankings, "GeminiConsolidator", CapturingConsolidator), patch.object(
                combined_rankings.extractors, "missing_key", return_value=None
            ):
                filtered_job = combined_rankings.consolidate(
                    path, x_limit=10, st_limit=10, combined_limit=10, tickers=["$nvda"]
                )
                self.assertEqual(seen_inputs, {"x": ["$NVDA"], "st": ["$NVDA"]})
                self.assertEqual(combined_rankings.latest(path).tickers, "NVDA")

                full_job = combined_rankings.consolidate(path, x_limit=10, st_limit=10, combined_limit=10)

            self.assertEqual(combined_rankings.job_tickers(path, full_job), ["AAPL", "NVDA", "SPY"])
            df, total = combined_rankings.items_frame(path, full_job, tickers=["spy", "$AAPL"])
            self.assertEqual(total, 4)
            self.assertEqual(df["ticker"].tolist(), ["AAPL", "$SPY"])


class AnalyticsTests(unittest.TestCase):
    def test_resolve_range(self):
        today = date(2026, 11, 27)
        self.assertEqual(analytics.resolve_range("Today", today), ("2026-11-27", "2026-11-27"))
        self.assertEqual(analytics.resolve_range("Last 7 days", today), ("2026-11-21", "2026-11-27"))
        self.assertEqual(analytics.resolve_range("Last 30 days", today), ("2026-10-29", "2026-11-27"))
        self.assertEqual(analytics.resolve_range("All time", today)[0], "0001-01-01")
        self.assertEqual(
            analytics.resolve_range("Custom", today, (date(2026, 11, 5), date(2026, 11, 1))),
            ("2026-11-01", "2026-11-05"),
        )
        self.assertEqual(analytics.resolve_range("Custom", today), ("2026-11-21", "2026-11-27"))

    def test_parse_query_params(self):
        today = date(2026, 11, 29)
        earliest = date(2026, 11, 1)
        self.assertEqual(analytics.parse_query_params({}, today, earliest), ("Last 7 days", None))
        self.assertEqual(
            analytics.parse_query_params({"start": "2026-11-27", "end": "2026-11-25"}, today, earliest),
            ("Custom", (date(2026, 11, 25), date(2026, 11, 27))),
        )
        self.assertEqual(
            analytics.parse_query_params({"start": "2026-11-25"}, today, earliest),
            ("Custom", (date(2026, 11, 25), today)),
        )
        self.assertEqual(
            analytics.parse_query_params({"end": "2026-11-20"}, today, earliest),
            ("Custom", (earliest, date(2026, 11, 20))),
        )
        self.assertEqual(
            analytics.parse_query_params({"period": "all time"}, today, earliest),
            ("All time", None),
        )
        self.assertEqual(
            analytics.parse_query_params({"start": "not-a-date", "period": "unknown"}, today, earliest),
            ("Last 7 days", None),
        )

    def daily(self):
        return pd.DataFrame(
            [
                ("2026-11-26", "AAA", 2, 2, 0, 0, 1.0),
                ("2026-11-26", "BBB", 2, 1, 1, 0, 0.0),
                ("2026-11-26", "CCC", 1, 1, 0, 0, 1.0),
                ("2026-11-27", "AAA", 2, 0, 2, 0, -1.0),
                ("2026-11-27", "BBB", 1, 1, 0, 0, 1.0),
                ("2026-11-27", "CCC", 1, 1, 0, 0, 1.0),
                ("2026-11-27", "DDD", 3, 3, 0, 0, 1.0),
            ],
            columns=["market_date", "ticker", "tips", "bullish", "bearish", "neutral", "net_sentiment"],
        )

    def test_ticker_summary_adds_days_and_recomputes_net(self):
        summary = analytics.ticker_summary(self.daily()).set_index("ticker")
        self.assertEqual(summary.loc["AAA", "tips"], 4)
        self.assertEqual(summary.loc["AAA", "net_sentiment"], 0.0)
        self.assertEqual(summary.index[0], "AAA")
        self.assertTrue(analytics.ticker_summary(self.daily().iloc[0:0]).empty)

    def test_author_summary(self):
        daily = pd.DataFrame(
            [("d1", "@a", 4, 2, 1, 1), ("d2", "@a", 2, 1, 1, 0), ("d1", "@b", 1, 0, 0, 0)],
            columns=["market_date", "author", "posts_analyzed", "tips", "bullish", "bearish"],
        )
        summary = analytics.author_summary(daily).set_index("author")
        self.assertEqual((summary.loc["@a", "posts_analyzed"], summary.loc["@a", "tips"]), (6, 3))
        self.assertEqual(summary.loc["@a", "tip_rate"], 0.5)

    def test_movers_flag_flips_new_and_shifts_only(self):
        moved, previous = analytics.movers(self.daily(), "2026-11-27")
        self.assertEqual(previous, "2026-11-26")
        self.assertEqual(dict(zip(moved.ticker, moved.status)), {"AAA": "flipped", "DDD": "new", "BBB": "shifted"})
        self.assertNotIn("CCC", moved.ticker.tolist())
        self.assertEqual(moved.ticker.tolist()[0], "AAA")

    def test_movers_without_history(self):
        moved, previous = analytics.movers(self.daily(), "2026-11-26")
        self.assertTrue(moved.empty)
        self.assertIsNone(previous)

    def test_format_timestamps_converts_utc_to_cst(self):
        frame = pd.DataFrame(
            [
                ("2026-11-29T08:41:34.000Z", "2026-11-29T21:09:42+00:00"),
                (None, ""),
            ],
            columns=["posted_at", "scraped_at"],
        )
        converted = analytics.format_timestamps(frame, ("posted_at", "scraped_at"), "America/Chicago")
        self.assertEqual(converted.loc[0, "posted_at"], "2026-11-29 02:41:34 AM CST")
        self.assertEqual(converted.loc[0, "scraped_at"], "2026-11-29 03:09:42 PM CST")
        self.assertTrue(pd.isna(converted.loc[1, "posted_at"]))
        self.assertTrue(pd.isna(converted.loc[1, "scraped_at"]))
        self.assertIsNone(analytics.format_timestamp(None))

    def test_column_order_normalization_and_move(self):
        avail = ["market_date", "author", "ticker", "sentiment", "url"]
        self.assertEqual(analytics.normalize_column_order(None, avail), avail)
        self.assertEqual(
            analytics.normalize_column_order(["ticker", "url", "bogus", "ticker"], avail),
            ["ticker", "url"],
        )
        self.assertEqual(analytics.normalize_column_order(["bogus"], avail), avail)
        self.assertEqual(
            analytics.move_column(avail, "url", -1),
            ["market_date", "author", "ticker", "url", "sentiment"],
        )
        self.assertEqual(
            analytics.move_column(avail, "url", -10),
            ["url", "market_date", "author", "ticker", "sentiment"],
        )
        self.assertEqual(analytics.move_column(avail, "market_date", -1), avail)


class DashboardTests(unittest.TestCase):
    def test_x_top_ideas_limit_is_adjustable_without_starting_review(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.db"
            with contextlib.closing(medallion.connect(path)) as db:
                medallion.init_schema(db)
                for i in range(1, 56):
                    add_tip(db, str(i), "@a", "ABC", "bullish", "2026-11-27T15:00:00Z")
                db.execute(
                    "INSERT INTO x_ranking_jobs (job_id,start_date,end_date,model,status,started_at,heartbeat_at) "
                    "VALUES ('test','2026-11-27','2026-11-27','local','completed',?,?)",
                    (time.time(), time.time()),
                )
                db.executemany(
                    "INSERT INTO x_ranking_queue (job_id,message_id,status,score) VALUES ('test',?,'scored',?)",
                    [(str(i), i) for i in range(1, 56)],
                )
                db.commit()
            with patch.dict(os.environ, {"DB_PATH": str(path)}), patch.object(stocktwits_analysis, "_spawn") as spawn:
                app = AppTest.from_file(str(DASHBOARD), default_timeout=30)
                app.query_params["start"] = "2026-11-27"
                app.query_params["end"] = "2026-11-27"
                app.run()
                self.assertFalse(app.exception, app.exception)
                ranked = next(table.value for table in app.dataframe if "score" in table.value.columns)
                self.assertEqual(ranked.score.tolist(), list(range(55, 45, -1)))
                self.assertTrue((ranked.entry == "Not extracted").all())
                self.assertTrue(any("Review new or changed posts (55 eligible)" == button.label for button in app.button))
                slider = next(s for s in app.slider if s.label == "Number of ideas")
                self.assertEqual((slider.min, slider.max, slider.value), (1, 50, 10))
                slider.set_value(50).run()
                self.assertFalse(app.exception, app.exception)
                ranked = next(table.value for table in app.dataframe if "score" in table.value.columns)
                self.assertEqual(ranked.score.tolist(), list(range(55, 5, -1)))
                next(s for s in app.slider if s.label == "Number of ideas").set_value(1).run()
                ranked = next(table.value for table in app.dataframe if "score" in table.value.columns)
                self.assertEqual(ranked.score.tolist(), [55])
                spawn.assert_not_called()

    def run_dashboard(self, populate, period=None):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.db"
            with contextlib.closing(sqlite3.connect(path)) as db:
                medallion.init_schema(db)
                if populate:
                    add_tip(db, "1", "@a", "abc", "bullish", "2026-11-26T15:00:00Z")
                    add_tip(db, "2", "@a", "abc", "bearish", "2026-11-27T15:00:00Z")
                    add_tip(db, "3", "@b", "xyz", "bullish", "2026-11-27T16:00:00Z")
                    run_id = medallion.start_run(db, "feed", "m")
                    medallion.finish_run(db, run_id, posts_captured=3, tips_found=3, status="error", error="boom")
            os.environ["DB_PATH"] = str(path)
            try:
                app = AppTest.from_file(str(DASHBOARD), default_timeout=30).run()
                if period:
                    app.sidebar.radio[0].set_value(period).run()
                return app
            finally:
                del os.environ["DB_PATH"]

    def test_dashboard_renders_for_every_period_and_empty_database(self):
        self.assertFalse(self.run_dashboard(False).exception)
        for period in analytics.PERIODS:
            app = self.run_dashboard(True, period)
            self.assertFalse(app.exception, f"{period}: {app.exception}")
            self.assertEqual(len(app.tabs), 6)
            self.assertEqual(len(app.metric), 5)

    def test_all_time_period_counts_every_day(self):
        app = self.run_dashboard(True, "All time")
        self.assertEqual(app.metric[0].value, "3")
        self.assertEqual(app.metric[2].value, "3")

    def test_silver_sentiment_filter_excludes_null_when_narrowed(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.db"
            with contextlib.closing(medallion.connect(path)) as db:
                medallion.init_schema(db)
                add_tip(db, "1", "@a", "NVDA", "bullish", "2026-11-27T15:00:00Z")
                add_tip(db, "2", "@b", "SPY", None, "2026-11-27T16:00:00Z")
            os.environ["DB_PATH"] = str(path)
            try:
                app = AppTest.from_file(str(DASHBOARD), default_timeout=30).run()
                app.sidebar.radio[0].set_value("All time").run()
                sentiment_box = next(m for m in app.multiselect if m.label == "Sentiment")
                sentiment_box.set_value(["bullish"]).run()
                self.assertFalse(app.exception, app.exception)
                self.assertTrue(any("1 of 2 analyzed posts" in c.value for c in app.caption))
            finally:
                del os.environ["DB_PATH"]

    def test_top_n_tickers_slider_handles_single_and_many_tickers(self):
        with tempfile.TemporaryDirectory() as directory:
            single_db = Path(directory) / "single.db"
            with contextlib.closing(medallion.connect(single_db)) as db:
                medallion.init_schema(db)
                add_tip(db, "1", "@a", "NVDA", "bullish", "2026-11-27T15:00:00Z")
            os.environ["DB_PATH"] = str(single_db)
            try:
                app = AppTest.from_file(str(DASHBOARD), default_timeout=30).run()
                app.sidebar.radio[0].set_value("All time").run()
                self.assertFalse(app.exception, app.exception)
                self.assertEqual(len(app.slider), 0)
            finally:
                del os.environ["DB_PATH"]

            many_db = Path(directory) / "many.db"
            with contextlib.closing(medallion.connect(many_db)) as db:
                medallion.init_schema(db)
                for i in range(20):
                    add_tip(db, str(i), "@a", f"T{i:02d}", "bullish", "2026-11-27T15:00:00Z")
            os.environ["DB_PATH"] = str(many_db)
            try:
                app = AppTest.from_file(str(DASHBOARD), default_timeout=30).run()
                app.sidebar.radio[0].set_value("All time").run()
                self.assertFalse(app.exception, app.exception)
                slider = next(s for s in app.slider if s.label == "Top N tickers")
                self.assertEqual((slider.min, slider.max, slider.value), (1, 20, 15))
                slider.set_value(20).run()
                self.assertFalse(app.exception, app.exception)
            finally:
                del os.environ["DB_PATH"]

    def test_parse_bar_selection_and_chart_spec(self):
        from types import SimpleNamespace
        import dashboard

        self.assertEqual(dashboard.parse_bar_selection(None), [])
        self.assertEqual(dashboard.parse_bar_selection(SimpleNamespace(selection={})), [])
        event = SimpleNamespace(
            selection={"bar": [{"ticker": "NVDA", "sentiment": "bullish"}, {"ticker": "BTC", "sentiment": "bearish"}]}
        )
        self.assertEqual(dashboard.parse_bar_selection(event), [("NVDA", "bullish"), ("BTC", "bearish")])

        top = pd.DataFrame(
            [("NVDA", 5, 4, 1, 0, 0.6), ("BTC", 3, 1, 2, 0, -0.33)],
            columns=["ticker", "tips", "bullish", "bearish", "neutral", "net_sentiment"],
        )
        spec = dashboard.build_sentiment_chart(top).to_dict()
        self.assertTrue(any(p.get("name") == "bar" for p in spec.get("params", [])))

    def test_creation_date_inputs_and_url_query_params_filter_dashboard(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.db"
            with contextlib.closing(medallion.connect(path)) as db:
                medallion.init_schema(db)
                add_tip(db, "1", "@a", "AAA", "bullish", "2026-11-20T15:00:00Z")
                add_tip(db, "2", "@a", "BBB", "bullish", "2026-11-25T15:00:00Z")
                add_tip(db, "3", "@b", "CCC", "bearish", "2026-11-28T15:00:00Z")
            os.environ["DB_PATH"] = str(path)
            try:
                # Changing the always-visible sidebar creation date inputs switches to Custom and filters.
                app = AppTest.from_file(str(DASHBOARD), default_timeout=30).run()
                next(d for d in app.sidebar.date_input if d.label == "Created from").set_value(
                    date(2026, 11, 20)
                ).run()
                next(d for d in app.sidebar.date_input if d.label == "Created to").set_value(
                    date(2026, 11, 25)
                ).run()
                self.assertFalse(app.exception, app.exception)
                self.assertEqual(app.sidebar.radio[0].value, "Custom")
                self.assertEqual(app.metric[0].value, "2")
                self.assertEqual(app.query_params["start"], "2026-11-20")
                self.assertEqual(app.query_params["end"], "2026-11-25")

                # Opening with ?start=...&end=... pre-populates the creation-date filter.
                prefilled = AppTest.from_file(str(DASHBOARD), default_timeout=30)
                prefilled.query_params["start"] = "2026-11-25"
                prefilled.query_params["end"] = "2026-11-28"
                prefilled.run()
                self.assertFalse(prefilled.exception, prefilled.exception)
                self.assertEqual(prefilled.sidebar.radio[0].value, "Custom")
                self.assertEqual(prefilled.metric[0].value, "2")
            finally:
                del os.environ["DB_PATH"]

    def test_column_order_preferences_persist_and_reset(self):
        import dashboard

        with tempfile.TemporaryDirectory() as directory:
            prefs_file = Path(directory) / "prefs.json"
            self.assertEqual(dashboard.load_column_prefs(prefs_file), {})
            dashboard.save_column_order("bar_details", ["market_date", "author", "ticker", "url"], prefs_file)
            self.assertEqual(
                dashboard.load_column_prefs(prefs_file)["bar_details"],
                ["market_date", "author", "ticker", "url"],
            )
            dashboard.save_column_order("bar_details", None, prefs_file)
            self.assertNotIn("bar_details", dashboard.load_column_prefs(prefs_file))

    def test_column_reorder_buttons_work_in_dashboard_ui(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.db"
            prefs = Path(directory) / "prefs.json"
            with contextlib.closing(medallion.connect(path)) as db:
                medallion.init_schema(db)
                add_tip(db, "1", "@a", "NVDA", "bullish", "2026-11-27T15:00:00Z")
            os.environ["DB_PATH"] = str(path)
            os.environ["DASHBOARD_PREFS"] = str(prefs)
            try:
                app = AppTest.from_file(str(DASHBOARD), default_timeout=30).run()
                app.sidebar.radio[0].set_value("All time").run()
                # Move the first column of silver_tips right, save, and verify reload persists it.
                next(b for b in app.button if b.key == "col_right_silver_tips").click().run()
                self.assertFalse(app.exception, app.exception)
                self.assertEqual(app.session_state["col_order_silver_tips"][1], "market_date")
                next(b for b in app.button if b.key == "col_save_silver_tips").click().run()
                self.assertFalse(app.exception, app.exception)

                reloaded = AppTest.from_file(str(DASHBOARD), default_timeout=30).run()
                reloaded.sidebar.radio[0].set_value("All time").run()
                self.assertEqual(reloaded.session_state["col_order_silver_tips"][1], "market_date")

                next(b for b in reloaded.button if b.key == "col_reset_silver_tips").click().run()
                self.assertFalse(reloaded.exception, reloaded.exception)
                self.assertEqual(reloaded.session_state["col_order_silver_tips"][0], "market_date")
            finally:
                del os.environ["DB_PATH"]
                del os.environ["DASHBOARD_PREFS"]


if __name__ == "__main__":
    unittest.main()
