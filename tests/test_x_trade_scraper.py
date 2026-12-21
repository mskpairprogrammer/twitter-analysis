from dataclasses import replace
import contextlib
import io
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from playwright.sync_api import sync_playwright

from tests.browser_support import requires_chromium

from trade_ideas.core.extractors import ExtractionError
from trade_ideas.x.x_trade_scraper import (
    STAGNANT_SCROLL_LIMIT,
    FeedProcessor,
    TradeTip,
    Tweet,
    _rotate_log,
    deny_media_permissions,
    first_post_url,
    is_home_url,
    mask_headless_user_agent,
    profile_lock,
    read_tweets,
    scrape,
    select_feed_tab,
    wait_for_manual_login,
)


def tweet(tweet_id, text="Trade $ABC above 10", posted_at=None):
    return Tweet(tweet_id, "@alice", f"https://x.com/alice/status/{tweet_id}", text, posted_at)


class ScraperTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.extractor = Mock()
        self.extractor.extract.return_value = TradeTip(
            is_trading_tip=True,
            ticker="ABC",
            sentiment="bullish",
            entry_or_level="10",
            thesis=None,
        )
        self.processor = FeedProcessor(self.db, self.extractor)

    def tearDown(self):
        self.db.close()

    @requires_chromium
    def test_browser_snapshot_filters_ads_and_quoted_text(self):
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch()
            try:
                page = browser.new_page()
                page.set_content("""
                    <article data-testid="tweet">
                      <div data-testid="User-Name"><span>@someoneelse</span><span>@alice</span></div>
                      <a href="/alice/status/1"><time datetime="2026-11-27T15:00:00.000Z">now</time></a>
                      <div data-testid="tweetText">Buy $ABC at 10</div>
                      <div role="link"><div data-testid="tweetText">quoted text</div></div>
                    </article>
                    <article data-testid="tweet">
                      <div data-testid="User-Name">@sponsor</div>
                      <a href="/sponsor/status/2"><time>now</time></a>
                      <span>Ad</span><div data-testid="tweetText">Advertisement</div>
                    </article>
                    <article data-testid="tweet">
                      <div data-testid="User-Name">@alice</div>
                      <a href="/alice/status/3"><time>now</time></a>
                      <div role="link"><div data-testid="tweetText">quoted only</div></div>
                    </article>
                    <article data-testid="tweet">
                      <a href="https://example.com/alice/status/4"><time>now</time></a>
                    </article>
                """)
                posts = read_tweets(page)
                self.assertEqual(posts, [
                    replace(tweet("1", "Buy $ABC at 10", "2026-11-27T15:00:00.000Z"), quoted="quoted text"),
                    replace(tweet("3", ""), quoted="quoted only"),
                ])
            finally:
                browser.close()

    @requires_chromium
    def test_following_tab_is_selected_only_for_home_and_only_when_needed(self):
        page_html = """
            <div role="tablist">
              <div role="tab" id="fy" aria-selected="true">For you</div>
              <div role="tab" id="fo" aria-selected="false">Following <svg></svg></div>
            </div>
            <div id="feed"><article data-testid="tweet"><a href="/a/status/1"><time>x</time></a></article></div>
            <script>
              window.clicks = 0;
              document.getElementById('fo').onclick = () => {
                window.clicks++;
                document.getElementById('fy').setAttribute('aria-selected', 'false');
                document.getElementById('fo').setAttribute('aria-selected', 'true');
                setTimeout(() => document.getElementById('feed').innerHTML =
                  '<article data-testid="tweet"><a href="/b/status/2"><time>x</time></a></article>', 400);
              };
            </script>
        """
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch()
            try:
                page = browser.new_page()
                page.set_content(page_html)
                select_feed_tab(page, "Following", timeout_ms=5000)
                self.assertEqual(first_post_url(page), "/b/status/2")
                select_feed_tab(page, "Following", timeout_ms=5000)
                self.assertEqual(page.evaluate("window.clicks"), 1)  # already selected: no click
                page.set_content("<div role='tablist'><div role='tab'>For you</div></div>")
                with self.assertRaisesRegex(RuntimeError, "Could not find the 'Following' tab"):
                    select_feed_tab(page, "Following", timeout_ms=500)
            finally:
                browser.close()

    def test_is_home_url(self):
        self.assertTrue(is_home_url("https://x.com/home"))
        self.assertTrue(is_home_url("https://x.com/home/?x=1"))
        self.assertFalse(is_home_url("https://x.com/i/lists/123"))

    @requires_chromium
    def test_login_detected_from_auth_cookie_and_closed_browser(self):
        with tempfile.TemporaryDirectory() as profile, sync_playwright() as playwright:
            context = playwright.chromium.launch_persistent_context(profile, headless=True)
            try:
                with patch("trade_ideas.x.x_trade_scraper.time.sleep"):
                    context.add_cookies([{"name": "auth_token", "value": "x", "url": "https://x.com"}])
                    self.assertTrue(wait_for_manual_login(context))
                    context.pages[0].close()
                    self.assertFalse(wait_for_manual_login(context))
            finally:
                context.close()

    @requires_chromium
    def test_headless_user_agent_is_masked(self):
        with tempfile.TemporaryDirectory() as profile, sync_playwright() as playwright:
            context = playwright.chromium.launch_persistent_context(profile, headless=True)
            try:
                page = context.pages[0]
                self.assertIn("HeadlessChrome", page.evaluate("navigator.userAgent"))
                mask_headless_user_agent(context, page)
                agent = page.evaluate("navigator.userAgent")
                self.assertNotIn("Headless", agent)
                self.assertIn("Chrome/", agent)
            finally:
                context.close()

    @requires_chromium
    def test_browser_denies_camera_and_microphone(self):
        with tempfile.TemporaryDirectory() as profile, sync_playwright() as playwright:
            context = playwright.chromium.launch_persistent_context(profile, headless=True)
            try:
                page = context.pages[0]
                deny_media_permissions(context, page)
                page.route(
                    "https://example.test/",
                    lambda route: route.fulfill(status=200, body="test", content_type="text/html"),
                )
                page.goto("https://example.test/")
                for permission in ("camera", "microphone"):
                    state = page.evaluate(
                        "(name) => navigator.permissions.query({name}).then(p => p.state)",
                        permission,
                    )
                    self.assertEqual(state, "denied")
            finally:
                context.close()

    def test_seen_streak_ignores_dom_overlap_and_stops_before_new_post(self):
        self.db.executemany("INSERT INTO seen_tweets VALUES (?)", [("1",), ("2",), ("3",)])
        self.db.commit()
        self.assertFalse(self.processor.process([tweet("1"), tweet("2")]))
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(self.processor.process([tweet("1"), tweet("2"), tweet("3"), tweet("4")]))
        self.extractor.extract.assert_not_called()
        self.assertIsNone(self.db.execute("SELECT id FROM seen_tweets WHERE id='4'").fetchone())

    def test_new_post_resets_streak_and_textless_post_is_recorded(self):
        self.db.executemany("INSERT INTO seen_tweets VALUES (?)", [("1",), ("2",), ("4",)])
        self.db.commit()
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertFalse(self.processor.process([tweet("1"), tweet("2"), tweet("3"), tweet("4"), tweet("5", "")]))
        self.assertIn("@alice: https://x.com/alice/status/3", output.getvalue())
        self.assertIn('"ticker": "ABC"', output.getvalue())
        self.extractor.extract.assert_called_once_with(tweet("3"))
        self.assertEqual(self.db.execute("SELECT count(*) FROM seen_tweets").fetchone()[0], 5)

    def test_stops_after_max_posts_new_captures(self):
        processor = FeedProcessor(self.db, self.extractor, max_posts=2)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(processor.process([tweet("1"), tweet("2"), tweet("3")]))
        self.assertEqual(self.extractor.extract.call_count, 2)
        self.assertEqual(self.db.execute("SELECT count(*) FROM seen_tweets").fetchone()[0], 2)

    def test_null_strings_become_none(self):
        tip = TradeTip(
            is_trading_tip=True, ticker="null", sentiment="bullish", entry_or_level="None", thesis="x"
        )
        self.assertIsNone(tip.ticker)
        self.assertIsNone(tip.entry_or_level)

    def test_failed_extraction_is_not_recorded(self):
        self.extractor.extract.side_effect = RuntimeError("API unavailable")
        with self.assertRaisesRegex(RuntimeError, "API unavailable"):
            self.processor.process([tweet("1")])
        self.assertIsNone(self.db.execute("SELECT id FROM seen_tweets").fetchone())

    def test_processed_ids_persist_across_connections(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "seen.db"
            with contextlib.closing(sqlite3.connect(path)) as database, contextlib.redirect_stdout(io.StringIO()):
                FeedProcessor(database, self.extractor).process([tweet("1")])
            with contextlib.closing(sqlite3.connect(path)) as database:
                self.assertEqual(database.execute("SELECT id FROM seen_tweets").fetchone(), ("1",))

    def test_reads_after_each_down_and_up_scroll(self):
        page = Mock()
        processor = Mock()
        processor.process.return_value = False
        events = []
        page.mouse.wheel.side_effect = lambda x, y: events.append(("scroll", y))
        with patch("trade_ideas.x.x_trade_scraper.read_tweets", side_effect=lambda _: events.append(("read",)) or []), \
             patch("trade_ideas.x.x_trade_scraper.time.sleep"), \
             patch("trade_ideas.x.x_trade_scraper.random.randint", side_effect=[600, 50]), \
             patch("trade_ideas.x.x_trade_scraper.random.random", return_value=0):
            scrape(page, processor, 1)
        self.assertEqual(events, [("read",), ("scroll", 600), ("read",), ("scroll", -50), ("read",)])

    def test_run_reports_its_limits_and_why_it_stopped(self):
        page = Mock()
        processor = Mock(max_posts=200, captured=70)
        processor.process.return_value = False
        output = io.StringIO()
        with patch("trade_ideas.x.x_trade_scraper.read_tweets", return_value=[]), patch("trade_ideas.x.x_trade_scraper.time.sleep"), \
             contextlib.redirect_stdout(output):
            scrape(page, processor, 2)
        self.assertIn("Limits: up to 200 new posts, 2 scrolls.", output.getvalue())
        self.assertIn("Stopping after 2 scrolls (the max-scrolls limit) with 70 new posts", output.getvalue())

    def test_per_post_extraction_error_is_skipped_without_poisoning_run(self):
        self.extractor.extract.side_effect = [
            ExtractionError("LLM refused post 1: policy", per_post=True),
            self.extractor.extract.return_value,
        ]
        stderr = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(stderr):
            self.assertFalse(self.processor.process([tweet("1"), tweet("2")]))
        self.assertEqual(self.processor.skipped_errors, 1)
        self.assertEqual(self.processor.captured, 1)
        self.assertIn("Skipping post", stderr.getvalue())
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM bronze_tweets").fetchone()[0], 2)
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM silver_tips").fetchone()[0], 1)
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM seen_tweets").fetchone()[0], 2)

    def test_retryable_extraction_error_retries_and_succeeds(self):
        good = self.extractor.extract.return_value
        self.extractor.extract.side_effect = [
            ExtractionError("429 rate limit", retryable=True),
            good,
        ]
        processor = FeedProcessor(self.db, self.extractor, max_retries=2, retry_delay=0.0)
        with contextlib.redirect_stdout(io.StringIO()):
            processor.process([tweet("1")])
        self.assertEqual(self.extractor.extract.call_count, 2)
        self.assertEqual(processor.captured, 1)

    def test_profile_lock_blocks_concurrent_acquisition(self):
        with tempfile.TemporaryDirectory() as directory:
            lock_path = Path(directory) / "scraper.lock"
            with profile_lock(lock_path):
                with self.assertRaisesRegex(RuntimeError, "Another scraper run"):
                    with profile_lock(lock_path):
                        pass
            with profile_lock(lock_path):
                pass  # released cleanly

    def test_scrape_stops_early_after_stagnant_scrolls(self):
        page = Mock()
        processor = Mock(max_posts=100, captured=1)
        processor.process.return_value = False
        output = io.StringIO()
        with patch("trade_ideas.x.x_trade_scraper.read_tweets", return_value=[tweet("1")]), \
             patch("trade_ideas.x.x_trade_scraper.time.sleep"), \
             patch("trade_ideas.x.x_trade_scraper.random.random", return_value=1.0), \
             contextlib.redirect_stdout(output):
            scrape(page, processor, 20)
        self.assertEqual(page.mouse.wheel.call_count, STAGNANT_SCROLL_LIMIT)
        self.assertIn("consecutive scrolls with no new posts visible", output.getvalue())

    @requires_chromium
    def test_read_tweets_keeps_mixed_case_handle_and_ignores_ad_in_user_name(self):
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch()
            try:
                page = browser.new_page()
                page.set_content("""
                    <article data-testid="tweet">
                      <div data-testid="User-Name"><span>Ad</span> <span>@Other</span> <span>@AliceTrader</span></div>
                      <a href="/alicetrader/status/9"><time datetime="2026-11-27T15:00:00.000Z">now</time></a>
                      <div data-testid="tweetText">Long $SPY</div>
                    </article>
                """)
                posts = read_tweets(page)
                self.assertEqual(len(posts), 1)
                self.assertEqual(posts[0].author, "@AliceTrader")
            finally:
                browser.close()

    @requires_chromium
    def test_read_tweets_keeps_own_photos_with_alt_text_but_not_quoted_ones(self):
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch()
            try:
                page = browser.new_page()
                page.set_content("""
                    <article data-testid="tweet">
                      <div data-testid="User-Name"><span>@DrStoxx</span></div>
                      <a href="/DrStoxx/status/7"><time datetime="2026-12-11T22:09:56.000Z">now</time></a>
                      <div data-testid="tweetText">If 2026 is 2018 2.0</div>
                      <a href="/DrStoxx/status/7/photo/1" role="link"><div data-testid="tweetPhoto">
                        <img src="https://pbs.twimg.com/media/AAA?format=jpg&amp;name=small" alt="NDX 2026 vs 2018">
                      </div></a>
                      <div role="link" tabindex="0"><div data-testid="tweetText">SPX 2018 path vs now</div>
                        <div data-testid="tweetPhoto">
                        <img src="https://pbs.twimg.com/media/QQQ?format=jpg&amp;name=small" alt="quoted">
                      </div></div>
                      <div data-testid="card.wrapper"><span>bloomberg.com</span> <span>Fed holds rates</span></div>
                      <div data-testid="tweetPhoto"><img src="https://abs.twimg.com/emoji.svg" alt=""></div>
                    </article>
                """)
                posts = read_tweets(page)
                self.assertEqual(posts[0].images,
                                 (("https://pbs.twimg.com/media/AAA?format=jpg&name=medium", "NDX 2026 vs 2018"),))
                self.assertEqual(posts[0].text, "If 2026 is 2018 2.0")
                self.assertEqual(posts[0].quoted, "SPX 2018 path vs now")
                self.assertEqual(posts[0].card, "bloomberg.com Fed holds rates")
            finally:
                browser.close()

    @requires_chromium
    def test_read_tweets_skips_reposts_follow_buttons_and_reply_parents_but_keeps_pinned_and_self_threads(self):
        html = """
            <article data-testid="tweet">
              <span data-testid="socialContext">Alice reposted</span>
              <div data-testid="User-Name">@stranger</div>
              <a href="/stranger/status/1"><time datetime="2026-11-29T06:00:00.000Z">now</time></a>
              <div data-testid="tweetText">Long $NVDA</div>
            </article>
            <article data-testid="tweet">
              <span data-testid="socialContext">Pinned</span>
              <div data-testid="User-Name">@alice</div>
              <a href="/alice/status/2"><time datetime="2026-11-29T06:01:00.000Z">now</time></a>
              <div data-testid="tweetText">Pinned thesis $SPY</div>
            </article>
            <article data-testid="tweet">
              <div data-testid="User-Name">@recommended</div>
              <button data-testid="999-follow">Follow</button>
              <a href="/recommended/status/3"><time datetime="2026-11-29T06:02:00.000Z">now</time></a>
              <div data-testid="tweetText">Recommended post</div>
            </article>
            <article data-testid="tweet">
              <div data-testid="User-Name">@naksterz</div>
              <a href="/naksterz/status/4"><time datetime="2026-11-29T06:03:00.000Z">now</time></a>
              <div data-testid="tweetText">Parent by unfollowed user</div>
            </article>
            <article data-testid="tweet">
              <div data-testid="User-Name">@alice</div>
              <div>Replying to <a href="/naksterz">@naksterz</a></div>
              <a href="/alice/status/5"><time datetime="2026-11-29T06:04:00.000Z">now</time></a>
              <div data-testid="tweetText">Alice reply to naksterz</div>
            </article>
            <article data-testid="tweet">
              <div data-testid="User-Name">@bob</div>
              <a href="/bob/status/6"><time datetime="2026-11-29T06:05:00.000Z">now</time></a>
              <div data-testid="tweetText">Bob thread part 1</div>
            </article>
            <article data-testid="tweet">
              <div data-testid="User-Name">@bob</div>
              <div>Replying to <a href="/bob">@bob</a></div>
              <a href="/bob/status/7"><time datetime="2026-11-29T06:06:00.000Z">now</time></a>
              <div data-testid="tweetText">Bob thread part 2</div>
            </article>
        """
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch()
            try:
                page = browser.new_page()
                page.set_content(html)
                filtered = read_tweets(page)
                self.assertEqual([t.id for t in filtered], ["2", "5", "6", "7"])
                unfiltered = read_tweets(page, skip_reposts=False, skip_reply_parents=False)
                self.assertEqual([t.id for t in unfiltered], ["1", "2", "3", "4", "5", "6", "7"])
            finally:
                browser.close()

    def test_rotate_log_rolls_over_when_over_limit(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "scrape.log"
            log.write_bytes(b"x" * 100)
            _rotate_log(log, max_bytes=50)
            self.assertFalse(log.exists())
            self.assertTrue((Path(directory) / "scrape.log.1").exists())

    def test_unicode_tip_prints_cleanly_after_utf8_stream_reconfigure(self):
        from trade_ideas.x.x_trade_scraper import _configure_utf8_streams

        raw = io.BytesIO()
        stream = io.TextIOWrapper(raw, encoding="cp1252")
        self.extractor.extract.return_value = TradeTip(
            is_trading_tip=True,
            ticker="NVDA",
            sentiment="bullish",
            entry_or_level="150 \u2192 165",
            thesis="Breakout \u2192 target 165 \U0001f680",
        )
        with contextlib.redirect_stdout(stream):
            _configure_utf8_streams()
            self.processor.process([tweet("1")])
        decoded = raw.getvalue().decode("utf-8")
        self.assertIn("150 \u2192 165", decoded)
        self.assertIn("\U0001f680", decoded)


if __name__ == "__main__":
    unittest.main()
