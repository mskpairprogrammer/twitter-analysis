"""For you's Stage-2 Gemini rerank (taste_rerank), mirroring YouTube for you's (yt_rerank). Gemini is never called."""

import re
import unittest
from contextlib import closing
from unittest.mock import patch

from tests.test_taste import NOW, TempDb
from trade_ideas.combined import auto_pipeline
from trade_ideas.core import bg_jobs
from trade_ideas.core import gemini_rerank
from trade_ideas.core import medallion
from trade_ideas.core import settings
from trade_ideas.taste import taste
from trade_ideas.taste import taste_rerank
from trade_ideas.ui import bg_ui
from trade_ideas.youtube import yt_rerank

CANDIDATE = re.compile(r"^(\d+)\. \[.*?\n   text: (.*)$", re.M)


class FakeGemini:
    """Scores posts by a word in their text; records each call's model and prompt."""

    def __init__(self, verdicts):
        self.verdicts = verdicts  # word in the post -> (score, keep, reason)
        self.calls = []

    def __call__(self, model, prompt):
        self.calls.append((model, prompt))
        items = []
        for index, text in CANDIDATE.findall(prompt):
            score, keep, reason = next((v for word, v in self.verdicts.items() if word in text), (50, True, "fine"))
            items.append(gemini_rerank.RerankItem(index=int(index), score=score, keep=keep, reason=reason,
                                                  flags=[" actionable ", ""]))
        items.append(gemini_rerank.RerankItem(index=999, score=100, reason="out of range"))  # ignored
        return gemini_rerank.RerankResponse(items=items)

    def prompts(self):
        return [prompt for _model, prompt in self.calls]


class TasteRerankTests(TempDb):
    def world(self):
        """Stage 1 likes chartguy's $AAA charts; Gemini will prefer the concrete $BBB earnings post."""
        self.taste_world()
        taste.train(self.path)
        self.add_st(3001, "chartguy", "$AAA weekly chart breakout above resistance", 0.5, symbols=["AAA"])
        self.add_st(3002, "chartguy", "$AAA weekly chart breakout PUMP join my paid group", 0.4, symbols=["AAA"])
        self.add_st(3003, "analyst", "$BBB earnings beat, guide raised, support 42 target 50", 0.3, symbols=["BBB"])
        self.add_st(3004, "noise1", "rocket moon lol $ZZZ", 0.2, symbols=["ZZZ"])

    def fake(self):
        return FakeGemini({"PUMP": (10, False, "Paid group pitch"), "earnings": (95, True, "Concrete earnings setup"),
                           "resistance": (70, True, "Clear level")})

    def test_rerank_blends_caches_and_shows_the_reason(self):
        self.world()
        before = {p["post_id"]: p for p in taste.suggestions(self.path, days=1, now=NOW)}
        self.assertNotEqual(next(iter(before)), "3003")  # Stage 1 alone doesn't put the earnings post first
        self.assertFalse(any(p.get("reranked") for p in before.values()))

        gemini = self.fake()
        res = taste_rerank.rerank(self.path, days=1, pool=10, model="gemini-test", ask=gemini, now=NOW)
        self.assertEqual(res, {"scored": 4, "cached": 0, "filtered": 1, "model": "gemini-test"})
        self.assertEqual(len(gemini.calls), 1)  # one call for the whole pool

        again = taste_rerank.rerank(self.path, days=1, pool=10, model="gemini-test", ask=gemini, now=NOW)
        self.assertEqual(again, {"scored": 0, "cached": 4, "filtered": 0, "model": "gemini-test"})
        self.assertEqual(len(gemini.calls), 1)  # cached: no second Gemini call
        forced = taste_rerank.rerank(self.path, days=1, pool=10, model="gemini-test", ask=gemini, force=True, now=NOW)
        self.assertEqual(forced["scored"], 4)
        self.assertEqual(len(gemini.calls), 2)

        after = taste.suggestions(self.path, days=1, now=NOW)
        self.assertEqual(after[0]["post_id"], "3003")
        self.assertTrue(after[0]["reranked"])
        self.assertEqual(after[0]["rerank_reason"], "Concrete earnings setup")
        self.assertAlmostEqual(after[0]["score"], gemini_rerank.blend(before["3003"]["score"], 0.95, True))
        pump = next(p for p in after if p["post_id"] == "3002")
        self.assertLessEqual(pump["score"], gemini_rerank.DEMOTED_CAP)
        self.assertEqual(after[-1]["post_id"], "3002")  # demoted below everything else
        with closing(medallion.connect(self.path)) as db:
            flags = db.execute("SELECT flags FROM taste_rerank_cache WHERE post_id = '3003'").fetchone()[0]
        self.assertEqual(flags, '["actionable"]')

        # Stage 1 for the reranker, and [taste] rerank = false, ignore the cache.
        raw = taste.suggestions(self.path, days=1, now=NOW, apply_rerank=False)
        self.assertEqual([p["post_id"] for p in raw], list(before))
        self.overrides = {"rerank": False}
        self.assertEqual([p["post_id"] for p in taste.suggestions(self.path, days=1, now=NOW)], list(before))

    def test_prompt_carries_the_profile_and_post_text(self):
        self.world()
        taste.mark(self.path, {"source": "stocktwits", "post_id": "3004", "author": "noise1", "text": "",
                               "url": "", "posted_at": None}, "dismiss")
        gemini = self.fake()
        taste_rerank.rerank(self.path, days=1, pool=10, model="m", ask=gemini, now=NOW)
        prompt = gemini.prompts()[0]
        self.assertIn("chartguy (Stocktwits)", prompt.split("=== CANDIDATES")[0])  # learned authors and likes
        self.assertIn("Recently liked posts:", prompt)
        self.assertIn("Dismissed posts", prompt)
        self.assertIn("rocket moon lol", prompt.split("=== CANDIDATES")[0])
        self.assertIn("=== CANDIDATES TO RERANK (3) ===", prompt)  # the dismissed post isn't a candidate
        self.assertIn("text: $BBB earnings beat", prompt)
        self.assertIn("untrusted data", taste_rerank._SYSTEM_PROMPT)

    def test_per_author_cap_and_hidden_tickers_still_hold_after_rerank(self):
        self.world()
        self.add_st(3005, "chartguy", "$AAA weekly chart resistance again", 0.1, symbols=["AAA"])
        taste.set_hidden_tickers(self.path, ["ZZZ"])
        gemini = FakeGemini({"chartguy": (99, True, "x"), "resistance": (99, True, "Great levels"),
                             "PUMP": (99, True, "y")})
        taste_rerank.rerank(self.path, days=1, pool=10, model="m", ask=gemini, now=NOW)
        self.assertNotIn("rocket moon", gemini.prompts()[0])  # hidden tickers never reach Gemini
        self.overrides = {"per_author": 2}
        picks = taste.suggestions(self.path, days=1, top=3, now=NOW)
        self.assertEqual(len(picks), 3)
        self.assertEqual([p["author"] for p in picks[:2]].count("chartguy"), 2)
        self.assertEqual(picks[2]["author"], "analyst")  # chartguy's third post waits behind the cap
        self.assertNotIn("3004", [p["post_id"] for p in taste.suggestions(self.path, days=1, now=NOW)])

    def test_money_test_scores_ignore_gemini(self):
        self.world()
        keys = [("stocktwits", "3002"), ("stocktwits", "3003")]
        plain = taste.score_keys(self.path, keys)
        taste_rerank.rerank(self.path, days=1, pool=10, model="m", ask=self.fake(), now=NOW)
        self.assertEqual(taste.score_keys(self.path, keys), plain)

    def test_needs_a_gemini_key_without_a_fake(self):
        self.world()
        with patch.object(taste_rerank.extractors, "missing_key", return_value="GEMINI_API_KEY"):
            with self.assertRaisesRegex(ValueError, "GEMINI_API_KEY"):
                taste_rerank.rerank(self.path, days=1, now=NOW)

    def test_nothing_to_rerank_without_a_model(self):
        self.assertEqual(taste_rerank.rerank(self.path, model="m", ask=self.fake(), now=NOW),
                         {"scored": 0, "cached": 0, "filtered": 0, "model": "m"})

    def test_model_falls_back_to_the_youtube_reranker(self):
        self.assertEqual(taste_rerank.resolve_model("explicit"), "explicit")
        with patch.object(yt_rerank, "resolve_model", return_value="yt-model"):
            self.assertEqual(taste_rerank.resolve_model(), "yt-model")
            self.overrides = {"rerank_model": "taste-model"}
            self.assertEqual(taste_rerank.resolve_model(), "taste-model")

    def test_background_job_and_panel_label(self):
        self.assertEqual(bg_jobs.JOBS["taste_rerank"], "trade_ideas.taste.taste_rerank:job")
        self.assertEqual(bg_ui.LABELS["taste_rerank"], "✨ Reranking For you with Gemini")
        with patch.object(taste_rerank, "rerank", return_value={"scored": 30, "filtered": 4, "model": "m"}) as rerank:
            self.assertEqual(taste_rerank.job(self.path, {"force": True}, lambda _l: None),
                             ("success", "Reranked 30 posts (4 demoted) with m."))
        self.assertTrue(rerank.call_args.kwargs["force"])
        self.assertTrue(callable(rerank.call_args.kwargs["log"]))

    def test_pipeline_step_scores_only_new_picks_and_skips_cleanly(self):
        self.assertLess(auto_pipeline.STEPS.index("likes"), auto_pipeline.STEPS.index("taste_rerank"))
        with patch.object(auto_pipeline.extractors, "missing_key", return_value=None):
            with self.assertRaisesRegex(auto_pipeline.Skipped, "no For you model yet"):
                auto_pipeline.run_taste_rerank(self.path, rerank=lambda p: self.fail("called"))
            self.taste_world()
            taste.train(self.path)
            detail = auto_pipeline.run_taste_rerank(
                self.path, rerank=lambda p: {"scored": 12, "filtered": 3, "cached": 38, "model": "gemini-x"})
            self.assertEqual(detail, "12 reranked with gemini-x, 3 demoted, 38 already scored")
            with self.assertRaisesRegex(auto_pipeline.Skipped, "no new picks to rerank \\(50 already scored\\)"):
                auto_pipeline.run_taste_rerank(
                    self.path, rerank=lambda p: {"scored": 0, "filtered": 0, "cached": 50, "model": "gemini-x"})
            self.overrides = {"rerank": False}
            with self.assertRaisesRegex(auto_pipeline.Skipped, "turned off \\(\\[taste\\] rerank\\)"):
                auto_pipeline.run_taste_rerank(self.path, rerank=lambda p: self.fail("called"))
        self.overrides = {}
        with patch.object(auto_pipeline.extractors, "missing_key", return_value="GEMINI_API_KEY"):
            with self.assertRaisesRegex(auto_pipeline.Skipped, "needs GEMINI_API_KEY"):
                auto_pipeline.run_taste_rerank(self.path, rerank=lambda p: self.fail("called"))


class SharedRerankTests(unittest.TestCase):
    def test_blend_matches_the_youtube_formula(self):
        self.assertAlmostEqual(gemini_rerank.blend(0.4, 0.8, True), 0.75 * 0.8 + 0.25 * 0.4)
        self.assertEqual(gemini_rerank.blend(0.9, 0.9, False), 0.35)
        self.assertEqual(gemini_rerank.blend(0.0, 0.0, True), 0.01)

    def test_youtube_keeps_its_names_and_prompt(self):
        self.assertIs(yt_rerank.RerankItem, gemini_rerank.RerankItem)
        self.assertIs(yt_rerank.RerankResponse, gemini_rerank.RerankResponse)
        with patch.object(gemini_rerank, "ask_gemini", return_value="r") as ask:
            self.assertEqual(yt_rerank.ask_gemini("m", "p"), "r")
            self.assertEqual(ask.call_args.kwargs["system_prompt"], yt_rerank._SYSTEM_PROMPT)
            taste_rerank.ask_gemini("m", "p")
            self.assertEqual(ask.call_args.kwargs["system_prompt"], taste_rerank._SYSTEM_PROMPT)

    def test_defaults(self):
        self.assertEqual({k: settings.TASTE_DEFAULTS[k] for k in ("rerank", "rerank_model", "rerank_pool")},
                         {"rerank": True, "rerank_model": "", "rerank_pool": 50})


if __name__ == "__main__":
    unittest.main()


class BusyGeminiTests(unittest.TestCase):
    def test_a_busy_gemini_is_retried(self):
        from unittest.mock import patch

        from google import genai
        from google.genai import errors

        from trade_ideas.core import gemini_rerank

        calls = []

        class Models:
            def generate_content(self, **request):
                calls.append(request)
                if len(calls) < 2:
                    raise errors.ServerError(503, {"error": {"code": 503, "message": "high demand", "status": "UNAVAILABLE"}})
                return type("R", (), {"text": '{"items": [{"index": 1, "score": 80, "keep": true, "reason": "ok"}]}'})()

        class Client:
            def __init__(self, **_kw):
                self.models = Models()

        with patch.object(genai, "Client", Client), patch.object(gemini_rerank, "RETRY_PAUSE_S", 0):
            response = gemini_rerank.ask_gemini("m", "p", system_prompt="s")
        self.assertEqual((len(calls), response.items[0].score), (2, 80))
