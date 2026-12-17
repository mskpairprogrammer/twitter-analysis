import json
from contextlib import closing
from unittest.mock import patch

import numpy as np
import pandas as pd

from trade_ideas.combined import alerts
from trade_ideas.combined import auto_pipeline
from trade_ideas.combined import combined_rankings
from trade_ideas.edge import edge_store
from trade_ideas.edge import idea_tracker
from trade_ideas.taste import likes
from trade_ideas.core import settings
from trade_ideas.taste import taste
from trade_ideas.taste import taste_edge
from tests.test_taste import NOW, TempDb, stamp


class EdgeDb(TempDb):
    def setUp(self):
        super().setUp()
        with self.db() as db:
            combined_rankings.ensure_schema(db)
            idea_tracker.ensure_schema(db)
            edge_store.ensure_schema(db)

    def add_job(self, job_id="J", start="2026-12-01", end="2026-12-09", tickers=None, items=()):
        with self.db() as db:
            db.execute("INSERT INTO combined_ranking_jobs (job_id, created_at, model, x_count, st_count, status, "
                       "x_start_date, x_end_date, st_start_date, st_end_date, tickers) "
                       "VALUES (?, ?, 'g', 0, 0, 'completed', ?, ?, ?, ?, ?)",
                       (job_id, stamp(0), start, end, start, end, tickers))
            for rank, (source, message_id) in enumerate(items, start=1):
                db.execute("INSERT INTO combined_ranking_items (job_id, rank, source, message_id, rationale) "
                           "VALUES (?, ?, ?, ?, 'r')", (job_id, rank, source, message_id))
            db.commit()


class TableTests(EdgeDb):
    def test_annotate_scores_items_and_badges_agreeing_top_ten(self):
        self.add_job(items=[("x", "a"), ("stocktwits", "1")] + [("x", f"z{i}") for i in range(10)])
        frame = pd.DataFrame({"rank": [1, 2, 11, 12], "source": ["x", "stocktwits", "x", "x"]})
        fake = {("x", "a"): 0.9, ("stocktwits", "1"): 0.5, ("x", "z8"): 0.95}
        out = taste_edge.annotate(self.path, "J", frame, score=lambda _p, keys: {k: fake[k] for k in keys if k in fake})
        self.assertEqual(out["taste"].tolist()[:3], [90.0, 50.0, 95.0])
        self.assertTrue(np.isnan(out["taste"].iloc[3]))
        self.assertEqual(out["both"].tolist(), [taste_edge.BADGE, "", "", ""])  # rank 11 is too low for the badge

    def test_tie_break_only_reorders_within_an_evidence_tier(self):
        frame = pd.DataFrame({"rank": [1, 2, 3, 4, 5], "evidence": [1.2, 1.1, 0.4, 1.3, np.nan],
                              "taste": [10.0, 90.0, 99.0, 50.0, 80.0]})
        out = taste_edge.tie_break(frame, tier_pct=0.5)
        self.assertEqual(out["rank"].tolist(), [2, 1, 3, 4, 5])


class MissedTests(EdgeDb):
    def setUp(self):
        super().setUp()
        self.taste_world()
        taste.train(self.path)

    def test_lists_unranked_posts_you_would_like_with_reasons(self):
        self.add_st(3001, "chartguy", "$AAA weekly chart breakout above resistance", 0.5, symbols=["AAA"])
        self.add_st(3002, "chartguy", "$AAA weekly chart breakout again", 0.4, symbols=["AAA"])
        self.add_st(3003, "noise1", "lol moon", 0.3)
        with self.db() as db:
            db.execute("UPDATE st_messages SET market_date = '2026-12-09' WHERE message_id >= 3001")
            db.execute("INSERT INTO st_message_analysis (message_id, status, is_trading_tip, model) "
                       "VALUES (3002, 'classified', 0, 'm')")
            db.commit()
        self.add_job(start="2026-12-09", end="2026-12-09", items=[("stocktwits", "3003")])
        picks = taste_edge.missed(self.path, "J", today="2026-12-09")
        self.assertEqual({p["post_id"]: p["why_not"] for p in picks}, {
            "3001": "not classified by the local AI yet",
            "3002": "not a trade idea (local AI)",
        })

    def test_reasons_cover_the_pipeline_stages(self):
        self.add_job(tickers="AAA")
        floor = settings.edge()["min_detail_score"]
        with self.db() as db:
            job = taste_edge._job(db, "J")
            db.execute("INSERT INTO idea_candidates (job_id, source, message_id, sent, evidence, safety_flags, recorded_at) "
                       "VALUES ('J', 'x', 'p1', 1, 0.5, 'earnings soon', 'now'), ('J', 'x', 'p2', 0, -0.2, NULL, 'now')")
            for tid, tip, ticker in (("t1", 1, "AAA"), ("t2", 1, "AAA"), ("t3", 1, "BBB"), ("t4", 1, "AAA")):
                db.execute("INSERT INTO silver_tips (tweet_id, author, url, text, is_trading_tip, ticker, model, processed_at) "
                           "VALUES (?, '@a', 'u', 't', ?, ?, 'm', 'now')", (tid, tip, ticker))
            db.execute("INSERT INTO x_ranking_cache (message_id, text_hash, model, review_version, score) "
                       "VALUES ('t1', 'h', 'm', 'v', ?), ('t4', 'h', 'm', 'v', 90)", (floor - 1,))
            db.commit()

            def why(post_id, author="a", muted=frozenset()):
                return taste_edge.why_not(db, "J", "x", post_id, job=job, muted=set(muted), author=author)

            self.assertEqual(why("p1"), "Gemini saw it but picked others · evidence +0.50% · flags: earnings soon")
            self.assertEqual(why("p2"), "weaker evidence than the ideas sent to Gemini · evidence -0.20%")
            self.assertEqual(why("zz", author="@Bob", muted={"bob"}), "author is muted (Edge › Author scorecard)")
            self.assertTrue(why("t1").startswith(f"too little detail to rank ({floor - 1}/100"))
            self.assertEqual(why("t2"), "a trade idea, but not reviewed yet (it will be on the next review)")
            self.assertEqual(why("t3"), "this ranking was limited to $AAA")
            self.assertIn("best-reviewed ideas considered", why("t4"))


class MoneyTests(EdgeDb):
    def test_liked_calls_use_tags_or_the_local_ai(self):
        with self.db() as db:
            likes.save(db, [
                likes.LikedPost("stocktwits", "1", "a", "$AAA up", "u", stamp(3), ("AAA",), "Bullish"),
                likes.LikedPost("stocktwits", "2", "b", "$AAA $BBB", "u", stamp(3), ("AAA", "BBB"), "Bullish"),
                likes.LikedPost("stocktwits", "3", "c", "hmm", "u", stamp(3)),
                likes.LikedPost("x", "9", "d", "short $CCC", "u", stamp(3)),
                likes.LikedPost("x", "10", "e", "nice chart", "u", stamp(3)),
            ])
            db.execute("INSERT INTO st_message_analysis (message_id, status, is_trading_tip, model, inferred_ticker, "
                       "inferred_sentiment) VALUES (3, 'classified', 1, 'm', 'DDD', 'Bearish')")
            db.execute("INSERT INTO silver_tips (tweet_id, author, url, text, is_trading_tip, ticker, sentiment, model, "
                       "processed_at) VALUES ('9', '@d', 'u', 't', 1, 'CCC', 'Bearish', 'm', 'now')")
            db.commit()
        calls = taste_edge.liked_calls(self.path).set_index("message_id")
        self.assertEqual(sorted(calls.index), ["1", "3", "9"])
        self.assertEqual(calls.loc["1", ["ticker", "side"]].tolist(), ["AAA", "long"])
        self.assertEqual(calls.loc["3", ["ticker", "side"]].tolist(), ["DDD", "short"])
        self.assertEqual(calls.loc["9", ["ticker", "side"]].tolist(), ["CCC", "short"])

    def run_test(self, high_return, low_return, n=40):
        feed = pd.DataFrame({
            "source": ["x"] * (4 * n), "message_id": [str(i) for i in range(4 * n)], "author": "a", "ticker": "AAA",
            "side": "long", "posted_at": stamp(10), "market_date": "2026-11-20", "url": "u",
        })
        taste_by_id = {("x", str(i)): (0.9 if i < n else 0.2) for i in range(4 * n)}
        rng = np.random.default_rng(0)

        def evaluator(_path, frame, horizons):
            ids = frame["message_id"].astype(int)
            noise = rng.normal(0, 0.5, len(frame))
            return frame.assign(**{f"exc_{horizons[0]}d": np.where(ids < n, high_return, low_return) + noise})

        with patch.object(taste_edge, "liked_calls", return_value=feed.iloc[0:0]), \
                patch.object(taste_edge, "feed_calls", return_value=feed):
            return taste_edge.evaluate(self.path, now=NOW, evaluator=evaluator,
                                       score=lambda _p, keys: {k: taste_by_id[k] for k in keys})

    def test_taste_passes_only_when_its_top_quarter_clearly_beats_the_rest(self):
        result = self.run_test(2.0, 0.0)
        self.assertTrue(result["passes"])
        self.assertEqual(result["taste_test"]["high"]["calls"], 40)
        self.assertIn("breaks ties", result["verdict"])
        self.assertTrue(taste_edge.passes(self.path))
        self.assertEqual(taste_edge.result(self.path)["computed_at"], NOW.isoformat(timespec="seconds"))

    def test_worse_and_unproven_and_too_little(self):
        self.assertIn("WORSE", self.run_test(-2.0, 0.0)["verdict"])
        unproven = self.run_test(0.05, 0.0)
        self.assertFalse(unproven["passes"])
        self.assertIn("doesn't predict returns", unproven["verdict"])
        self.assertIn("Not enough data", self.run_test(2.0, 0.0, n=10)["verdict"])
        self.assertFalse(taste_edge.passes(self.path))

    def test_returns_are_capped(self):
        result = self.run_test(500.0, 0.0)
        self.assertLessEqual(result["taste_test"]["high"]["avg_pct"], settings.edge()["return_cap_pct"] + 2)


class AlertAndPipelineTests(EdgeDb):
    def test_taste_route_needs_a_proven_taste_a_threshold_and_positive_evidence(self):
        frame = pd.DataFrame({"source": ["x", "x", "x"], "message_id": ["1", "2", "3"], "evidence": [0.5, -0.1, 0.5]})
        scores = {("x", "1"): 0.9, ("x", "2"): 0.95, ("x", "3"): 0.5}
        with patch.object(taste, "score_keys", return_value=scores):
            self.assertEqual(alerts._taste_ok(self.path, frame, {"taste_min": 0}), [False] * 3)
            with patch.object(taste_edge, "passes", return_value=False):
                self.assertEqual(alerts._taste_ok(self.path, frame, {"taste_min": 85}), [False] * 3)
            with patch.object(taste_edge, "passes", return_value=True):
                self.assertEqual(alerts._taste_ok(self.path, frame, {"taste_min": 85}), [True, False, False])

    def test_pipeline_runs_the_money_test_after_a_retrain(self):
        self.taste_world()
        checked = []
        with patch.object(likes, "collect_stocktwits", return_value=(0, 30)):
            with self.db() as db:
                likes.record_collection(db, "x", new_posts=0, seen=0, status="ok")
            detail = auto_pipeline.run_likes(
                self.path, settings.pipeline(),
                edge_check=lambda p: checked.append(p) or {"passes": False})
        self.assertEqual(checked, [self.path])
        self.assertTrue(detail.endswith("taste not proven to make money"), detail)
