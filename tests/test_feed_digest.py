"""Feed summary on the Market brief page (trade_ideas/combined/feed_digest.py).

Promises kept from the code it sits next to (Market brief): the page never calls Gemini on load, the pipeline
step is skipped when turned off or not due (failed attempts count, so it can't spin), and a failure is saved
without replacing the last good one. New: no Gemini call when the posts haven't changed, and no point can name
an account that didn't post.
"""

from __future__ import annotations

import json
import os
import tempfile
import tomllib
import unittest
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from trade_ideas.combined import auto_pipeline
from trade_ideas.combined import feed_digest
from trade_ideas.core import medallion
from trade_ideas.core import settings
from trade_ideas.stocktwits import stocktwits_store

ROOT = Path(__file__).resolve().parents[1]
NOW = datetime(2026, 12, 17, 14, 0, tzinfo=timezone.utc)  # Thursday, market open


def _real_streamlit() -> bool:
    try:
        import streamlit

        return hasattr(streamlit, "__version__")
    except ImportError:
        return False


def stamp(hours_ago: float) -> str:
    return (NOW - timedelta(hours=hours_ago)).isoformat(timespec="seconds").replace("+00:00", "Z")


def digest(*groups) -> feed_digest.Digest:
    return feed_digest.Digest(mood="Risk-on into the close, chips lead.", groups=list(groups))


def group(tickers, *points, lean="bullish") -> feed_digest.Group:
    return feed_digest.Group(tickers=tickers, lean=lean, points=[
        feed_digest.Point(authors=authors, source=source, text=text) for authors, source, text in points])


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "digest.db"
        self.cfg = {**settings.DIGEST_DEFAULTS, "min_posts": 2}
        patcher = patch.object(settings, "digest", side_effect=lambda: self.cfg)
        patcher.start()
        self.addCleanup(patcher.stop)
        with closing(medallion.connect(self.path)) as db:
            medallion.init_schema(db)
            stocktwits_store.ensure_schema(db)

    def tweet(self, tweet_id, author, text, hours_ago, *, ticker=None, sentiment=None, level=None, tip=True):
        with closing(medallion.connect(self.path)) as db:
            medallion.write_bronze(db, tweet_id=tweet_id, author=author, url=f"https://x.com/{author}/status/{tweet_id}",
                                   text=text, feed_url="https://x.com/home", posted_at=stamp(hours_ago),
                                   scraped_at=stamp(hours_ago))
            if ticker or not tip:
                medallion.write_silver(db, tweet_id=tweet_id, author=author, url="u", text=text, is_trading_tip=tip,
                                       ticker=ticker, sentiment=sentiment, entry_or_level=level, thesis=None,
                                       model="qwen", posted_at=stamp(hours_ago))

    def twit(self, message_id, username, body, hours_ago, *, symbols=(), sentiment=None, inferred=None):
        raw = {"id": message_id, "user": {"username": username}, "body": body, "symbols": list(symbols),
               "sentiment": sentiment, "created_at": stamp(hours_ago)}
        with closing(medallion.connect(self.path)) as db:
            stocktwits_store.save_messages(db, [stocktwits_store.parse_message(raw, stamp(hours_ago))])
            if inferred:
                db.execute("INSERT INTO st_message_analysis(message_id, status, is_trading_tip, model, inferred_ticker, "
                           "inferred_sentiment) VALUES (?, 'classified', 1, 'qwen', ?, ?)", (message_id, *inferred))
                db.commit()

    def seed(self):
        self.tweet("1", "chipguy", "NVDA holding 180, adding calls for earnings run", 2, ticker="NVDA",
                   sentiment="Bullish", level="180")
        self.tweet("2", "@macro_mo", "Watching $SPY 600 and $QQQ 520 into CPI", 5)
        self.tweet("3", "dogpics", "my dog ate my homework", 1, tip=False)
        self.twit(11, "biotechbob", "MRNA bouncing, $MRK too", 3, symbols=["MRNA", "MRK"], sentiment="Bullish")
        self.twit(12, "bearpaw", "this goes lower", 4, inferred=("NVDA", "Bearish"))
        self.tweet("4", "old_timer", "$TSLA breakout", 30)  # outside the 24 h window


class GatherTests(Base):
    def test_reads_stored_x_and_stocktwits_posts_in_the_window(self):
        self.seed()
        got = feed_digest.gather(self.path, now=NOW, cfg=self.cfg)
        self.assertEqual(got["window"]["hours"], 24)
        posts = {p["key"]: p for p in got["posts"]}
        self.assertEqual(set(posts), {"x:1", "x:2", "x:3", "st:11", "st:12"})
        self.assertEqual((got["x_posts"], got["st_posts"]), (3, 2))
        self.assertEqual(posts["x:1"]["tickers"], ["NVDA"])
        self.assertEqual((posts["x:1"]["tag"], posts["x:1"]["level"]), ("bullish", "180"))
        self.assertEqual(posts["x:2"]["tickers"], ["SPY", "QQQ"])  # cashtags when the classifier found no tip
        self.assertEqual(posts["x:2"]["by"], "@macro_mo")
        self.assertEqual(posts["st:11"]["tickers"], ["MRNA", "MRK"])
        self.assertEqual((posts["st:12"]["tickers"], posts["st:12"]["tag"]), (["NVDA"], "bearish"))  # classifier guess

    def test_ticker_posts_come_first_and_max_posts_caps_them(self):
        self.seed()
        self.cfg["max_posts"] = 4
        got = feed_digest.gather(self.path, now=NOW, cfg=self.cfg)
        self.assertNotIn("x:3", [p["key"] for p in got["posts"]])  # the one post with no ticker is dropped first
        self.assertEqual([p["key"] for p in got["posts"]], ["x:1", "st:11", "st:12", "x:2"])  # then newest first

    def test_window_widens_when_few_posts_came_in(self):
        self.tweet("4", "old_timer", "$TSLA breakout", 30)
        self.tweet("5", "older", "$AMD", 80)  # past max_window_hours
        got = feed_digest.gather(self.path, now=NOW, cfg=self.cfg)
        self.assertEqual(got["window"]["hours"], 72)
        self.assertEqual([p["key"] for p in got["posts"]], ["x:4"])

    def test_prompt_payload_has_no_ids_or_links_and_clips_text(self):
        self.seed()
        got = feed_digest.gather(self.path, now=NOW, cfg=self.cfg)
        payload = feed_digest.prompt_payload(got, 12)
        text = json.dumps(payload)
        self.assertNotIn("https://", text)
        self.assertNotIn("x:1", text)
        first = next(p for p in payload["posts"] if p["by"] == "@chipguy")
        self.assertEqual(first["text"], "NVDA holdin…")
        self.assertEqual(first["level"], "180")


class WriteTests(Base):
    def test_authors_who_did_not_post_are_dropped(self):
        self.seed()
        got = feed_digest.gather(self.path, now=NOW, cfg=self.cfg)
        out = feed_digest.checked(digest(
            group(["$NVDA"], (["chipguy", "@ghost"], "X", "adding calls into earnings"),
                  (["@bearpaw"], "Stocktwits", "sees it lower")),
            group(["GME"], (["@ghost"], "X", "moon")),  # nobody here posted: the group goes
        ), got, 8)
        self.assertEqual(len(out["groups"]), 1)
        nvda = out["groups"][0]
        self.assertEqual(nvda["tickers"], ["NVDA"])
        self.assertEqual([p["authors"] for p in nvda["points"]], [["@chipguy"], ["@bearpaw"]])
        self.assertEqual(nvda["posts"], 2)  # x:1 and st:12 named NVDA

    def test_reuses_the_saved_summary_until_new_posts_arrive(self):
        self.seed()
        asked = []

        def ask(model, payload, max_groups):
            asked.append((model, len(payload["posts"]), max_groups))
            return digest(group(["NVDA"], (["@chipguy"], "X", "adding calls")))

        with patch.object(feed_digest, "model_name", return_value="gemini-test"):
            first = feed_digest.make(self.path, now=NOW, ask=ask)
            self.assertFalse(first["reused"])
            self.assertEqual(first["digest"]["groups"][0]["points"][0]["authors"], ["@chipguy"])
            self.assertEqual((first["x_posts"], first["st_posts"], first["model"]), (3, 2, "gemini-test"))
            again = feed_digest.make(self.path, now=NOW + timedelta(minutes=1), ask=ask)
            self.assertTrue(again["reused"])
            self.assertEqual(again["id"], first["id"])
            self.assertEqual(again["checked_at"], (NOW + timedelta(minutes=1)).isoformat(timespec="seconds"))
            self.assertEqual(again["at"], first["at"])
            self.assertEqual(len(asked), 1)  # no second Gemini call
            self.tweet("9", "chipguy", "$NVDA stopped out", 0.5)
            later = feed_digest.make(self.path, now=NOW + timedelta(minutes=2), ask=ask)
            self.assertFalse(later["reused"])
            self.assertEqual(len(asked), 2)
            self.assertEqual(asked[0], ("gemini-test", 5, 8))

    def test_a_failure_is_saved_and_the_last_summary_stays(self):
        self.seed()
        good = feed_digest.make(self.path, now=NOW, ask=lambda m, p, g: digest())
        self.tweet("9", "chipguy", "$NVDA", 0.5)

        def broken(*_args):
            raise ValueError("quota")

        with self.assertRaisesRegex(RuntimeError, "quota"):
            feed_digest.make(self.path, now=NOW + timedelta(minutes=5), ask=broken)
        self.assertEqual(feed_digest.latest(self.path)["id"], good["id"])
        self.assertEqual(feed_digest.latest(self.path, ok_only=False)["status"], "error")

    def test_no_posts_means_no_gemini_call(self):
        made = feed_digest.make(self.path, now=NOW, ask=lambda *a: self.fail("Gemini called with no posts"))
        self.assertEqual(made["digest"], {"mood": "", "groups": []})
        self.assertIsNone(made["model"])

    def test_pipeline_step_is_due_after_the_interval_and_can_be_turned_off(self):
        self.assertEqual(feed_digest.minutes_until_due(self.path, market_open=True, now=NOW), 0.0)
        self.seed()
        feed_digest.make(self.path, now=NOW, ask=lambda m, p, g: digest())
        later = NOW + timedelta(minutes=20)
        self.assertAlmostEqual(feed_digest.minutes_until_due(self.path, market_open=True, now=later), 40.0)
        self.assertAlmostEqual(feed_digest.minutes_until_due(self.path, market_open=False, now=later), 220.0)
        with self.assertRaisesRegex(auto_pipeline.Skipped, "next feed summary in"):
            auto_pipeline.run_digest(self.path, now=later, make=lambda *a, **k: self.fail("not due"))
        made = []
        note = auto_pipeline.run_digest(
            self.path, now=NOW + timedelta(minutes=57),
            make=lambda p, trigger: made.append(trigger) or {**feed_digest.latest(p), "reused": True})
        self.assertEqual(made, ["auto"])
        self.assertIn("no new posts", note)
        self.cfg["enabled"] = False
        with self.assertRaisesRegex(auto_pipeline.Skipped, "turned off"):
            auto_pipeline.run_digest(self.path, now=NOW + timedelta(days=1))

    def test_pipeline_runs_it_after_the_brief(self):
        self.assertEqual(auto_pipeline.STEPS.index("digest"), auto_pipeline.STEPS.index("brief") + 1)
        self.assertIn("digest", auto_pipeline.STEP_LABELS)

    def test_config_has_every_setting(self):
        config = tomllib.loads((ROOT / "config.toml").read_text(encoding="utf-8"))
        self.assertEqual(set(config["digest"]), set(settings.DIGEST_DEFAULTS))
        self.assertTrue(config["digest"]["enabled"])


@unittest.skipUnless(_real_streamlit(), "needs the real streamlit package")
class PageTests(Base):
    PAGE = str(ROOT / "trade_ideas" / "pages" / "combined" / "brief_page.py")

    def run_page(self):
        from streamlit.testing.v1 import AppTest

        with patch.dict(os.environ, {"DB_PATH": str(self.path)}):
            at = AppTest.from_file(self.PAGE, default_timeout=30).run()
        self.assertEqual(len(at.exception), 0, at.exception)
        return at

    def test_front_page_shows_the_summary_without_calling_gemini(self):
        at = self.run_page()
        self.assertTrue(any("No feed summary yet" in i.value for i in at.info))
        self.assertTrue(any("No brief yet" in i.value for i in at.info))  # the brief part is unchanged
        self.seed()
        feed_digest.make(self.path, now=NOW, ask=lambda m, p, g: digest(
            group(["SPY", "QQQ"], (["@macro_mo"], "X", "watching $600 on SPY into CPI"), lean="mixed")))
        with patch.object(feed_digest, "ask_gemini", side_effect=AssertionError("page called Gemini")):
            at = self.run_page()
        text = " ".join(m.value for m in at.markdown)
        self.assertIn("Risk-on into the close", text)
        self.assertIn("@macro\\_mo", text)
        self.assertIn("\\$600", text)  # a $ can't start LaTeX
        self.assertTrue(any("3 on X, 2 on Stocktwits" in c.value for c in at.caption))
        self.assertTrue(any("not advice" in c.value for c in at.caption))

    def test_turned_off_hides_the_section(self):
        self.cfg["enabled"] = False
        at = self.run_page()
        self.assertFalse(any("feed summary" in i.value.lower() for i in at.info))
        self.assertFalse(any("feeds are saying" in str(h.value) for h in at.subheader))


if __name__ == "__main__":
    unittest.main()


class AskGeminiRetryTests(unittest.TestCase):
    class _Error(Exception):
        def __init__(self, code):
            super().__init__(f"{code} error")
            self.code = code

    def _ask(self, outcomes):
        from unittest.mock import Mock

        calls = []

        def generate_content(**kwargs):
            calls.append(kwargs)
            outcome = outcomes.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return Mock(text=outcome)

        client = Mock()
        client.models.generate_content.side_effect = generate_content
        with patch("google.genai.Client", return_value=client), \
                patch.object(feed_digest.extractors, "missing_key", return_value=None), \
                patch.object(feed_digest, "_sleep", lambda seconds: None):
            try:
                return feed_digest.ask_gemini("gemini-test", {"posts": []}, 8), calls
            except Exception as error:  # noqa: BLE001
                return error, calls

    def test_timeout_is_tried_again(self):
        result, calls = self._ask([self._Error(504), '{"mood": "calm", "groups": []}'])
        self.assertEqual(result.mood, "calm")
        self.assertEqual(len(calls), 2)

    def test_used_up_credits_fail_at_once(self):
        result, calls = self._ask([self._Error(402), '{"mood": "calm", "groups": []}'])
        self.assertIsInstance(result, self._Error)
        self.assertEqual(len(calls), 1)
