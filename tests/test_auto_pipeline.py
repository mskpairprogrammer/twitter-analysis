from __future__ import annotations

import subprocess
import tempfile
import unittest
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
from playwright.sync_api import sync_playwright
from streamlit.testing.v1 import AppTest
import streamlit as st

from trade_ideas.core import admin_ops
from trade_ideas.combined import auto_pipeline
from trade_ideas.combined import combined_rankings
from trade_ideas.core import date_window
from trade_ideas.core import medallion
from trade_ideas.core import settings
from trade_ideas.stocktwits import stocktwits_auto
from trade_ideas.x import x_login
from trade_ideas.x import x_trade_scraper

ROOT = Path(__file__).resolve().parent.parent


def cfg(**overrides):
    return {**settings.PIPELINE_DEFAULTS, **overrides}


class TempDb(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "pipeline.db"
        with closing(medallion.connect(self.path)) as db:
            medallion.init_schema(db)

    def add_run(self, started_at, status="ok", posts=4, tips=2, error=None):
        with closing(medallion.connect(self.path)) as db:
            db.execute(
                "INSERT INTO runs (started_at, finished_at, posts_captured, tips_found, status, error) "
                "VALUES (?,?,?,?,?,?)", (started_at, started_at, posts, tips, status, error),
            )
            db.commit()


class PipelineTests(TempDb):
    def run_pipeline(self, *, scrape=None, st_steps=None, reviews=None, gemini=None, **kwargs):
        logs, gemini_calls, review_calls = [], [], []
        reviews = reviews or {"x": ("x detail", 2), "stocktwits": ("st detail", 0)}

        def fake_review(path, source, first, last, **_kw):
            review_calls.append((source, first, last))
            outcome = reviews[source]
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        def fake_gemini(path, config, first, last, *, fresh, force=False):
            gemini_calls.append(fresh)
            if isinstance(gemini, Exception):
                raise gemini
            return "ranked"

        st_result = {"steps": st_steps or {
            "sync": {"status": "ok", "detail": "5 new"}, "classify": {"status": "ok", "detail": "5 classified"},
        }}
        with patch.object(auto_pipeline, "ensure_ollama", return_value="already running"), patch.object(
            auto_pipeline, "run_x_scrape", side_effect=scrape or (lambda *a, **k: "4 new posts")
        ), patch.object(stocktwits_auto, "run_pipeline", return_value=st_result) as st_run, patch.object(
            auto_pipeline, "run_review", side_effect=fake_review
        ), patch.object(auto_pipeline, "run_gemini", side_effect=fake_gemini), patch.object(
            auto_pipeline, "run_prices", return_value="prices"
        ), patch.object(auto_pipeline, "run_alerts", return_value="0 new alerts"), patch.object(
            auto_pipeline, "run_likes", return_value="Stocktwits +0"
        ), patch.object(auto_pipeline, "run_youtube", return_value="0 new likes, 0 new uploads"), patch.object(
            auto_pipeline, "run_yt_rerank", return_value="3 reranked with m"), patch.object(
            auto_pipeline, "run_taste_rerank", return_value="2 reranked with m"), patch.object(
            auto_pipeline, "run_brief", return_value="5 ideas"
        ), patch.object(auto_pipeline, "run_digest", return_value="40 posts, 3 groups"), patch.object(
            auto_pipeline, "run_schwab", return_value="gamma NVDA positive"), patch.object(
            auto_pipeline, "run_tradingview", return_value="2 new ideas (1 pages)"):
            result = auto_pipeline.run_pipeline(self.path, sleep=lambda _s: None, log=logs.append, **kwargs)
        return result, logs, gemini_calls, review_calls, st_run

    def test_runs_every_step_in_order_and_passes_fresh_reviews_to_gemini(self):
        result, logs, gemini_calls, review_calls, st_run = self.run_pipeline(review_days=3)
        self.assertTrue(result["ok"])
        self.assertEqual(list(result["steps"]), list(auto_pipeline.STEPS))
        self.assertEqual([line.split("]")[0][1:] for line in logs if line.startswith("[")], list(auto_pipeline.STEPS))
        self.assertTrue(logs[0].startswith("Window: Last 3 days"))
        self.assertEqual(gemini_calls, [2])
        first, last = result["window"]
        self.assertEqual((datetime.fromisoformat(last) - datetime.fromisoformat(first)).days, 2)
        self.assertEqual([call[0] for call in review_calls], ["x", "stocktwits"])
        self.assertFalse(st_run.call_args.kwargs["review"])

    def test_a_failed_step_does_not_stop_later_steps(self):
        def broken_scrape(*_args, **_kwargs):
            raise RuntimeError("X login expired")

        result, _logs, gemini_calls, _reviews, _st = self.run_pipeline(
            scrape=broken_scrape,
            st_steps={"sync": {"status": "error", "detail": "offline"}, "classify": {"status": "skipped", "detail": ""}},
        )
        self.assertFalse(result["ok"])
        self.assertEqual(result["steps"]["x_scrape"], {"status": "error", "detail": "X login expired"})
        self.assertEqual(result["steps"]["st_sync"]["status"], "error")
        self.assertEqual(result["steps"]["gemini"]["status"], "ok")
        self.assertEqual(gemini_calls, [2])

    def test_youtube_rerank_step_scores_only_new_picks(self):
        from trade_ideas.youtube import yt_taste

        cfg = {**auto_pipeline.settings.YOUTUBE_DEFAULTS, "enabled": True, "rerank": True}
        with patch.object(auto_pipeline.settings, "youtube", return_value=cfg), \
                patch.object(auto_pipeline.extractors, "missing_key", return_value=None), \
                patch.object(yt_taste, "load_metrics", return_value={"positives": 9}):
            detail = auto_pipeline.run_yt_rerank(
                self.path, rerank=lambda p: {"scored": 12, "filtered": 3, "cached": 38, "model": "gemini-x"})
            self.assertEqual(detail, "12 reranked with gemini-x, 3 demoted, 38 already scored")
            with self.assertRaisesRegex(auto_pipeline.Skipped, "no new picks to rerank \\(50 already scored\\)"):
                auto_pipeline.run_yt_rerank(
                    self.path, rerank=lambda p: {"scored": 0, "filtered": 0, "cached": 50, "model": "gemini-x"})
        never = lambda p: self.fail("Gemini must not be called")  # noqa: E731
        with patch.object(auto_pipeline.settings, "youtube", return_value={**cfg, "rerank": False}):
            with self.assertRaisesRegex(auto_pipeline.Skipped, "turned off"):
                auto_pipeline.run_yt_rerank(self.path, rerank=never)
        with patch.object(auto_pipeline.settings, "youtube", return_value=cfg), \
                patch.object(auto_pipeline.extractors, "missing_key", return_value="GEMINI_API_KEY"):
            with self.assertRaisesRegex(auto_pipeline.Skipped, "needs GEMINI_API_KEY"):
                auto_pipeline.run_yt_rerank(self.path, rerank=never)
        with patch.object(auto_pipeline.settings, "youtube", return_value=cfg), \
                patch.object(auto_pipeline.extractors, "missing_key", return_value=None), \
                patch.object(yt_taste, "load_metrics", return_value=None):
            with self.assertRaisesRegex(auto_pipeline.Skipped, "no YouTube model yet"):
                auto_pipeline.run_yt_rerank(self.path, rerank=never)

    def test_skipped_steps_are_not_failures(self):
        result, *_ = self.run_pipeline(
            reviews={"x": auto_pipeline.Skipped("No actionable posts"), "stocktwits": ("st", 1)},
            gemini=auto_pipeline.Skipped("no newly reviewed posts"),
            skip=("ollama",),
        )
        self.assertTrue(result["ok"])
        self.assertEqual(result["steps"]["ollama"]["status"], "skipped")
        self.assertEqual(result["steps"]["x_review"], {"status": "skipped", "detail": "No actionable posts"})
        self.assertEqual(result["steps"]["gemini"]["status"], "skipped")


class SavedWindowTests(TempDb):
    def test_pipeline_uses_the_date_panel_choice(self):
        date_window.save_choice(self.path, "Custom", date(2026, 11, 20), date(2026, 11, 25))
        result, _logs, _gemini, review_calls, _st = PipelineTests.run_pipeline(self)
        self.assertEqual(result["window"], ["2026-11-20", "2026-11-25"])
        self.assertEqual({call[1:] for call in review_calls}, {("2026-11-20", "2026-11-25")})

    def test_presets_roll_forward_custom_stays_and_all_time_spans_stored_posts(self):
        today = date(2026, 12, 8)
        self.assertEqual(date_window.saved_window(self.path, today)[:2], ("2026-12-06", "2026-12-08"))  # default: 3 days
        date_window.save_choice(self.path, "Last 30 days", date(2026, 10, 1), date(2026, 10, 30))
        self.assertEqual(date_window.saved_window(self.path, today)[:2], ("2026-11-09", "2026-12-08"))
        date_window.save_choice(self.path, "Custom", date(2026, 12, 3), date(2026, 12, 1))
        self.assertEqual(date_window.saved_window(self.path, today)[:2], ("2026-12-01", "2026-12-03"))
        with closing(medallion.connect(self.path)) as db:
            db.execute(
                "INSERT INTO bronze_tweets (tweet_id,author,url,text,feed_url,scraped_at,market_date) "
                "VALUES ('t','@a','u','x','f','2026-11-02T00:00:00Z','2026-11-02')"
            )
            db.commit()
        date_window.save_choice(self.path, "All time", date(2026, 1, 1), date(2026, 1, 1))
        start, end, label = date_window.saved_window(self.path, today)
        self.assertEqual((start, end), ("2026-11-02", "2026-12-08"))
        self.assertTrue(label.startswith("All time"))


class XScrapeTests(TempDb):
    def test_skips_when_x_was_scraped_recently(self):
        # 15:00 UTC is 10:00 in New York: market hours, so the shorter market gap applies.
        now = datetime(2026, 12, 8, 15, 0, tzinfo=timezone.utc)
        self.add_run((now - timedelta(minutes=20)).isoformat())
        runner = MagicMock()
        with self.assertRaises(auto_pipeline.Skipped):
            auto_pipeline.run_x_scrape(self.path, cfg(), runner=runner, now=lambda: now)
        runner.assert_not_called()

    def test_scrapes_more_often_during_market_hours(self):
        market = datetime(2026, 12, 8, 15, 0, tzinfo=timezone.utc)   # Tue 10:00 New York
        evening = datetime(2026, 12, 8, 23, 0, tzinfo=timezone.utc)  # Tue 18:00 New York
        self.assertTrue(auto_pipeline.market_open(market))
        self.assertFalse(auto_pipeline.market_open(evening))
        self.assertFalse(auto_pipeline.market_open(datetime(2026, 12, 12, 15, 0, tzinfo=timezone.utc)))  # Saturday
        self.add_run((evening - timedelta(minutes=45)).isoformat())
        with self.assertRaises(auto_pipeline.Skipped):  # 45 min < 120 min off-hours gap
            auto_pipeline.run_x_scrape(self.path, cfg(), runner=MagicMock(), now=lambda: evening)

    def test_a_run_just_short_of_the_gap_still_scrapes(self):
        # Hourly runs land a few seconds before the 2-hour gap is up; without slack X would wait 3 hours.
        evening = datetime(2026, 12, 8, 23, 0, tzinfo=timezone.utc)  # Tue 18:00 New York
        self.add_run((evening - timedelta(minutes=118)).isoformat())

        def runner(command, **kwargs):
            self.add_run(evening.isoformat(), posts=4, tips=1)
            return subprocess.CompletedProcess(command, 0)

        self.assertEqual(auto_pipeline.run_x_scrape(self.path, cfg(), runner=runner, now=lambda: evening),
                         "4 new posts, 1 tips")

    def test_scheduled_runs_are_due_every_time_in_market_hours_only(self):
        market = datetime(2026, 12, 8, 15, 0, tzinfo=timezone.utc)
        evening = datetime(2026, 12, 8, 23, 0, tzinfo=timezone.utc)
        recent = {"started_at": (evening - timedelta(minutes=15)).isoformat()}
        self.assertTrue(auto_pipeline.is_due(cfg(), recent, market))
        self.assertFalse(auto_pipeline.is_due(cfg(), recent, evening))
        self.assertTrue(auto_pipeline.is_due(cfg(), {"started_at": (evening - timedelta(minutes=59)).isoformat()}, evening))
        self.assertTrue(auto_pipeline.is_due(cfg(), None, evening))

    def test_scrapes_and_reports_the_new_run(self):
        now = datetime(2026, 12, 8, 15, 0, tzinfo=timezone.utc)
        self.add_run((now - timedelta(hours=5)).isoformat())

        def runner(command, **kwargs):
            self.assertIn("--headless", command)
            self.add_run(now.isoformat(), posts=9, tips=3)
            return subprocess.CompletedProcess(command, 0)

        detail = auto_pipeline.run_x_scrape(self.path, cfg(), runner=runner, now=lambda: now)
        self.assertEqual(detail, "9 new posts, 3 tips")

    def test_login_failure_retries_once_visible_then_explains(self):
        commands = []

        def runner(command, **kwargs):
            commands.append(command)
            return subprocess.CompletedProcess(command, x_trade_scraper.LOGIN_REQUIRED_EXIT)

        with self.assertRaisesRegex(RuntimeError, "--login"):
            auto_pipeline.run_x_scrape(self.path, cfg(), runner=runner)
        self.assertEqual(["--headless" in c for c in commands], [True, False])
        self.assertIn("--no-headless", commands[1])

    def test_visible_login_retry_can_be_turned_off_and_other_failures_quote_the_run_error(self):
        commands = []

        def runner(command, **kwargs):
            commands.append(command)
            self.add_run(datetime.now(timezone.utc).isoformat(), status="error", error="No posts loaded")
            return subprocess.CompletedProcess(command, 1)

        with self.assertRaisesRegex(RuntimeError, "No posts loaded"):
            auto_pipeline.run_x_scrape(self.path, cfg(x_visible_login_retry=False), runner=runner, force=True)
        self.assertEqual(len(commands), 1)


class GeminiTests(TempDb):
    def setUp(self):
        super().setUp()
        with closing(medallion.connect(self.path)) as db:
            combined_rankings.ensure_schema(db)

    def previous(self, **fields):
        return combined_rankings.CombinedStatus(**{
            "job_id": "j", "status": "completed", "x_start_date": "2026-12-02", "x_end_date": "2026-12-08",
            "st_start_date": "2026-12-02", "st_end_date": "2026-12-08", **fields,
        })

    def run_gemini(self, previous, *, fresh, missing=None):
        with patch.object(auto_pipeline.extractors, "missing_key", return_value=missing), patch.object(
            combined_rankings, "latest", return_value=previous
        ), patch.object(combined_rankings, "consolidate", return_value="new") as consolidate:
            try:
                return auto_pipeline.run_gemini(self.path, cfg(), "2026-12-02", "2026-12-08", fresh=fresh), consolidate
            except auto_pipeline.Skipped as reason:
                return reason, consolidate

    def test_skips_when_nothing_new_was_reviewed_for_the_same_window(self):
        outcome, consolidate = self.run_gemini(self.previous(), fresh=0)
        self.assertIsInstance(outcome, auto_pipeline.Skipped)
        consolidate.assert_not_called()

    def test_ranks_when_new_reviews_or_a_new_window_or_a_failed_last_ranking(self):
        for previous, fresh in (
            (self.previous(), 3),
            (self.previous(x_start_date="2026-12-01", st_start_date="2026-12-01"), 0),
            (self.previous(status="error"), 0),
        ):
            with self.subTest(previous=previous, fresh=fresh):
                _outcome, consolidate = self.run_gemini(previous, fresh=fresh)
                kwargs = consolidate.call_args.kwargs
                self.assertEqual(
                    (kwargs["x_start"], kwargs["x_end"], kwargs["st_start"], kwargs["st_end"]),
                    ("2026-12-02", "2026-12-08", "2026-12-02", "2026-12-08"),
                )

    def test_missing_key_skips(self):
        outcome, consolidate = self.run_gemini(self.previous(status=None), fresh=5, missing="GEMINI_API_KEY")
        self.assertIn("GEMINI_API_KEY", str(outcome))
        consolidate.assert_not_called()


class OllamaTests(unittest.TestCase):
    def test_already_running_starts_nothing(self):
        with patch.object(auto_pipeline, "_ollama_up", return_value=True), patch.object(
            auto_pipeline.subprocess, "Popen"
        ) as popen:
            self.assertEqual(auto_pipeline.ensure_ollama(), "already running")
        popen.assert_not_called()

    def test_starts_ollama_and_waits_until_it_answers(self):
        answers = iter([False, False, True])
        with patch.object(auto_pipeline, "_ollama_up", side_effect=lambda root: next(answers)), patch.object(
            auto_pipeline, "_ollama_executable", return_value="ollama.exe"
        ), patch.object(auto_pipeline.subprocess, "Popen") as popen:
            self.assertEqual(auto_pipeline.ensure_ollama(sleep=lambda _s: None), "started")
        self.assertEqual(popen.call_args.args[0], ["ollama.exe", "serve"])

    def test_missing_program_or_remote_server(self):
        with patch.object(auto_pipeline, "_ollama_up", return_value=False), patch.object(
            auto_pipeline, "_ollama_executable", return_value=None
        ):
            with self.assertRaisesRegex(RuntimeError, "wasn't found"):
                auto_pipeline.ensure_ollama()
        with patch.dict("os.environ", {"OLLAMA_BASE_URL": "http://gpu-box:11434/v1"}):
            with self.assertRaises(auto_pipeline.Skipped):
                auto_pipeline.ensure_ollama()


class OpenFeedTests(unittest.TestCase):
    def fakes(self, *, cookie: bool, url: str, tweets: bool):
        context = MagicMock()
        context.cookies.return_value = [{"name": "auth_token"}] if cookie else []
        page = MagicMock()
        page.url = url
        if not tweets:
            page.locator.return_value.first.wait_for.side_effect = PlaywrightTimeoutError("no tweets")
        return context, page

    def test_logged_in_feed_needs_no_renewal(self):
        context, page = self.fakes(cookie=True, url="https://x.com/home", tweets=True)
        with patch.object(x_login, "renew") as renew:
            x_trade_scraper.open_feed(context, page, "https://x.com/home", auto_relogin=True)
        renew.assert_not_called()

    def test_expired_session_is_renewed_then_the_feed_reopened(self):
        context, page = self.fakes(cookie=False, url="https://x.com/i/flow/login", tweets=False)
        with patch.object(x_login, "renew") as renew:
            x_trade_scraper.open_feed(context, page, "https://x.com/home", auto_relogin=True)
        renew.assert_called_once()
        self.assertEqual(page.goto.call_count, 2)

    def test_renewal_off_or_needing_a_person_raises_login_required(self):
        context, page = self.fakes(cookie=True, url="https://x.com/i/flow/login", tweets=False)
        with self.assertRaises(x_trade_scraper.LoginRequired):
            x_trade_scraper.open_feed(context, page, "https://x.com/home", auto_relogin=False)
        error = x_login.BrowserLoginError("password", needs_human=True)
        with patch.object(x_login, "renew", side_effect=error), self.assertRaises(x_trade_scraper.LoginRequired):
            x_trade_scraper.open_feed(context, page, "https://x.com/home", auto_relogin=True)


class XLoginBrowserTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._pw = sync_playwright().start()
        cls.browser = cls._pw.chromium.launch()

    @classmethod
    def tearDownClass(cls):
        cls.browser.close()
        cls._pw.stop()

    def context_serving(self, html):
        context = self.browser.new_context()
        self.addCleanup(context.close)
        context.route("**/*", lambda route: route.fulfill(status=200, content_type="text/html", body=html))
        return context, context.new_page()

    def test_returns_once_the_x_session_cookie_exists(self):
        context, page = self.context_serving("<p>home</p>")
        context.add_cookies([{"name": "auth_token", "value": "t", "domain": ".x.com", "path": "/"}])
        with patch.object(x_login.time, "sleep"):
            x_login.renew(context, page, account="", timeout_s=5)

    def test_login_page_without_google_button_or_with_challenge_needs_a_person(self):
        for html in ("<input autocomplete='username'>", "<p>Verify it's you</p>"):
            with self.subTest(html=html):
                context, page = self.context_serving(html)
                with patch.object(x_login, "_GOOGLE_BUTTON_GRACE_S", 0.2):
                    with self.assertRaises(x_login.BrowserLoginError) as caught:
                        x_login.renew(context, page, account="", timeout_s=5)
                self.assertTrue(caught.exception.needs_human)
                self.assertIn("--login", str(caught.exception))


class LoadOlderTests(TempDb):
    def test_load_older_keeps_scrolling_past_stored_posts(self):
        tweets = [x_trade_scraper.Tweet(str(i), "@a", f"https://x.com/a/status/{i}", "hi", None) for i in range(5)]
        with closing(medallion.connect(self.path)) as db:
            db.executemany("INSERT INTO seen_tweets (id) VALUES (?)", [(t.id,) for t in tweets])
            db.commit()
            stops = x_trade_scraper.FeedProcessor(db, MagicMock())
            older = x_trade_scraper.FeedProcessor(db, MagicMock(), stop_at_seen=False)
            self.assertTrue(stops.process(tweets))
            self.assertFalse(older.process(tweets))

    def test_launch_scrape_passes_the_older_flag(self):
        with patch.object(admin_ops, "_run_in_progress", return_value=False), patch.object(
            admin_ops.subprocess, "Popen"
        ) as popen, patch.object(admin_ops, "LOCK_FILE", Path(self.directory.name) / "adhoc.lock"), patch.object(
            admin_ops, "LOG_DIR", Path(self.directory.name)
        ), patch.dict("os.environ", {"DB_PATH": str(self.path)}):
            popen.return_value.pid = 4242
            admin_ops.launch_scrape(10, 5, headless=True, older=True)
        self.assertIn("--older", popen.call_args.args[0])


class PricesTabTests(TempDb):
    def test_prices_show_latest_close_and_day_change_for_mentioned_tickers(self):
        from trade_ideas.ui import feed_ui
        from trade_ideas.core import market_data

        with closing(medallion.connect(self.path)) as db:
            market_data.ensure_schema(db)
            db.executemany(
                "INSERT INTO price_bars (symbol, bar_date, open, high, low, close, volume) VALUES (?,?,?,?,?,?,?)",
                [("NVDA", "2026-12-07", 1, 1, 1, 100.0, 1), ("NVDA", "2026-12-08", 1, 1, 1, 110.0, 1)],
            )
            db.commit()
        daily = __import__("pandas").DataFrame([
            {"market_date": "2026-12-08", "ticker": "NVDA", "tips": 3, "bullish": 2, "bearish": 1, "neutral": 0},
            {"market_date": "2026-12-08", "ticker": "ZZZZ", "tips": 1, "bullish": 1, "bearish": 0, "neutral": 0},
        ])
        rendered = {}
        with patch("trade_ideas.pages.x.dashboard.render_table", side_effect=lambda key, frame, **kw: rendered.update(frame=frame, **kw)):
            feed_ui.prices_tab(daily, key="t", path=self.path)
        frame = rendered["frame"].set_index("ticker")
        self.assertEqual(frame.loc["NVDA", "close"], 110.0)
        self.assertAlmostEqual(frame.loc["NVDA", "change_pct"], 10.0)
        self.assertTrue(__import__("pandas").isna(frame.loc["ZZZZ", "close"]))
        self.assertIn("1 of 2 tickers priced", rendered["caption"])


class AutomationPageTests(unittest.TestCase):
    def test_page_shows_last_run_steps_and_saves_schedule_retiring_old_tasks(self):
        with tempfile.TemporaryDirectory() as directory:
            status_path = Path(directory) / "status.json"
            auto_pipeline.write_status({
                "ok": False, "finished_at": "2026-12-08T20:00:00+00:00", "window": ["2026-12-02", "2026-12-08"],
                "steps": {
                    "x_scrape": {"status": "error", "detail": "X login expired"},
                    "gemini": {"status": "ok", "detail": "ranked from 3 X + 4 Stocktwits ideas"},
                },
            }, status_path)
            schedule = {"exists": True, "enabled": True, "state": "Ready", "interval_minutes": 60,
                        "next_run": "2026-12-08T21:00:00", "last_run": None, "last_result": 0}
            saved = []

            def save(minutes):
                saved.append(minutes)
                return ["XTradeScraper"]

            with patch.object(auto_pipeline, "STATUS_PATH", status_path), patch.object(
                admin_ops, "get_pipeline_schedule", return_value=schedule
            ), patch.object(admin_ops, "save_pipeline_schedule", side_effect=save):
                st.cache_data.clear()
                at = AppTest.from_file(str(ROOT / "trade_ideas" / "pages" / "combined" / "automation_page.py")).run(timeout=30)
                self.assertEqual(len(at.exception), 0, at.exception)
                text = " ".join(m.value for m in at.markdown)
                self.assertIn("needs attention", text)
                self.assertIn("X login expired", text)
                self.assertIn("ranked from 3 X + 4 Stocktwits ideas", text)
                self.assertTrue(any("every **60 min**" in i.value for i in at.info))
                at.number_input(key="pipeline_interval").set_value(90).run(timeout=30)
                next(b for b in at.button if b.key == "pipeline_save").click().run(timeout=30)
                self.assertEqual(len(at.exception), 0, at.exception)
                self.assertTrue(any("XTradeScraper" in s.value for s in at.success))
        self.assertEqual(saved, [90])


class ScheduleTests(unittest.TestCase):
    def test_save_pipeline_schedule_disables_only_enabled_separate_tasks(self):
        calls = []
        with patch.object(admin_ops, "_powershell", side_effect=lambda *a: calls.append(a) or ""), patch.object(
            admin_ops, "_get_interval_schedule",
            side_effect=lambda name: {"exists": False} if name == admin_ops.pipeline_task_name()
            else {"exists": True, "enabled": True},
        ), patch.object(admin_ops, "get_schedule", return_value={"exists": True, "enabled": False}):
            retired = admin_ops.save_pipeline_schedule(60)
        self.assertEqual(retired, [admin_ops.stocktwits_task_name()])
        self.assertIn(str(admin_ops.PIPELINE_SCHEDULE_SCRIPT), calls[0])
        self.assertIn(f"Disable-ScheduledTask -TaskName '{admin_ops.stocktwits_task_name()}' | Out-Null", calls[-1])
        with self.assertRaises(ValueError):
            admin_ops.save_pipeline_schedule(1)


if __name__ == "__main__":
    unittest.main()
