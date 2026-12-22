import contextlib
import csv
import io
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from trade_ideas.core import compare_models
from trade_ideas.core import extractors
from trade_ideas.core import medallion
from trade_ideas.core import settings
from trade_ideas.core.extractors import (
    AnthropicTipExtractor,
    ExtractionError,
    GeminiTipExtractor,
    OpenAITipExtractor,
    OllamaTipExtractor,
    TradeTip,
)

POST = SimpleNamespace(id="1", text="Buy $ABC above 10")
TIP_JSON = '{"is_trading_tip": true, "ticker": "ABC", "sentiment": "bullish", "entry_or_level": "10", "thesis": "x"}'
TIP = TradeTip.model_validate_json(TIP_JSON)


class ProviderTests(unittest.TestCase):
    CLEAN = {
        "LLM_PROVIDER": "", "LLM_MODEL": "",
        "OPENAI_MODEL": "", "ANTHROPIC_MODEL": "", "GEMINI_MODEL": "", "OLLAMA_MODEL": "",
    }

    def test_settings_precedence_flag_then_provider_var_then_generic_then_default(self):
        with patch.dict(os.environ, self.CLEAN):
            self.assertEqual(extractors.resolve_settings(), ("ollama", settings.default_model("ollama")))
            self.assertEqual(extractors.resolve_settings("Anthropic")[0], "anthropic")
        with patch.dict(os.environ, {**self.CLEAN, "LLM_PROVIDER": "gemini", "LLM_MODEL": "generic"}):
            self.assertEqual(extractors.resolve_settings(), ("gemini", "generic"))
            self.assertEqual(extractors.resolve_settings("openai", "flag-model"), ("openai", "flag-model"))
        with patch.dict(os.environ, {**self.CLEAN, "LLM_PROVIDER": "gemini", "LLM_MODEL": "generic",
                                     "GEMINI_MODEL": "specific"}):
            self.assertEqual(extractors.resolve_settings(), ("gemini", "specific"))
        with patch.dict(os.environ, {**self.CLEAN, "OPENAI_MODEL": "o", "ANTHROPIC_MODEL": "a", "GEMINI_MODEL": "g"}):
            self.assertEqual(extractors.resolve_settings("openai")[1], "o")
            self.assertEqual(extractors.resolve_settings("anthropic")[1], "a")
            self.assertEqual(extractors.resolve_settings("gemini")[1], "g")

    def test_generic_model_name_never_leaks_into_another_provider(self):
        with patch.dict(os.environ, {**self.CLEAN, "LLM_PROVIDER": "anthropic", "LLM_MODEL": "claude-custom"}):
            self.assertEqual(extractors.resolve_settings()[1], "claude-custom")
            self.assertEqual(extractors.resolve_settings("openai")[1], settings.default_model("openai"))
            self.assertEqual(extractors.resolve_settings("gemini")[1], settings.default_model("gemini"))
        with patch.dict(os.environ, {**self.CLEAN, "OPENAI_MODEL": "legacy"}):
            self.assertEqual(extractors.resolve_settings("anthropic")[1], settings.default_model("anthropic"))
        with self.assertRaisesRegex(ValueError, "Unknown LLM provider"):
            extractors.resolve_settings("llama")

    def test_ollama_uses_local_openai_compatible_structured_parse_without_api_key(self):
        client = Mock()
        client.chat.completions.parse.return_value.choices = [
            Mock(message=Mock(refusal=None, parsed=TIP))
        ]
        with patch.dict(os.environ, {"OLLAMA_BASE_URL": "http://localhost:11434/v1"}):
            extractor = OllamaTipExtractor("llama3.2:latest", client=client)
        self.assertEqual(extractor.label, "ollama:llama3.2:latest")
        self.assertEqual(extractor.extract(POST), TIP)
        self.assertIsNone(extractors.missing_key("ollama"))
        self.assertEqual(extractors.resolve_settings("ollama"), ("ollama", settings.default_model("ollama")))
        arguments = client.chat.completions.parse.call_args.kwargs
        self.assertIs(arguments["response_format"], TradeTip)
        self.assertEqual(arguments["messages"][0]["content"], extractors.SYSTEM_PROMPT)
        self.assertEqual(arguments["messages"][1]["content"], POST.text)
        with patch("openai.OpenAI") as client_factory, patch.dict(
            os.environ, {"OLLAMA_BASE_URL": "http://localhost:11434/v1"}
        ):
            OllamaTipExtractor("llama3.2:latest")
        client_factory.assert_called_once_with(
            base_url="http://localhost:11434/v1", api_key="ollama", timeout=extractors.DEFAULT_TIMEOUT
        )

    def test_missing_key_reports_the_variables_to_set(self):
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "", "GEMINI_API_KEY": "", "GOOGLE_API_KEY": "k"}):
            self.assertEqual(extractors.missing_key("anthropic"), "ANTHROPIC_API_KEY")
            self.assertIsNone(extractors.missing_key("gemini"))
        with patch.dict(os.environ, {"GEMINI_API_KEY": "", "GOOGLE_API_KEY": ""}):
            self.assertEqual(extractors.missing_key("gemini"), "GEMINI_API_KEY or GOOGLE_API_KEY")

    def test_build_extractor_uses_requested_provider(self):
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-key"}):
            extractor = extractors.build_extractor("anthropic", "claude-test")
        self.assertIsInstance(extractor, AnthropicTipExtractor)
        self.assertEqual(extractor.label, "anthropic:claude-test")

    def test_openai_requests_schema_and_surfaces_refusal(self):
        client = Mock()
        message = Mock(refusal=None, parsed=TIP)
        client.chat.completions.parse.return_value.choices = [Mock(message=message)]
        extractor = OpenAITipExtractor("m", client=client)
        self.assertEqual(extractor.extract(POST), TIP)
        arguments = client.chat.completions.parse.call_args.kwargs
        self.assertIs(arguments["response_format"], TradeTip)
        self.assertEqual(arguments["messages"][0]["content"], extractors.SYSTEM_PROMPT)
        self.assertEqual(arguments["messages"][1]["content"], POST.text)
        message.refusal = "Cannot comply"
        with self.assertRaisesRegex(ExtractionError, "Cannot comply") as ctx:
            extractor.extract(POST)
        self.assertTrue(ctx.exception.per_post)
        self.assertFalse(ctx.exception.retryable)

    def test_sentiment_normalization_and_retryable_classification(self):
        normalized = TradeTip(
            is_trading_tip=True, ticker="NVDA", sentiment=" Bullish ", entry_or_level=None, thesis=None
        )
        self.assertEqual(normalized.sentiment, "bullish")

        class RateLimitError(Exception):
            status_code = 429

        client = Mock()
        client.chat.completions.parse.side_effect = RateLimitError("slow down")
        extractor = OpenAITipExtractor("m", client=client)
        with self.assertRaises(ExtractionError) as ctx:
            extractor.extract(POST)
        self.assertTrue(ctx.exception.retryable)
        self.assertFalse(ctx.exception.per_post)

        # Wrapped transport / WinError 10054 reset exceptions must also be classified as retryable.
        class ReadError(Exception):
            pass

        wrapped = ReadError("[WinError 10054] An existing connection was forcibly closed by the remote host")
        wrapped.__cause__ = ConnectionResetError(10054, "forcibly closed")
        gemini_client = Mock()
        gemini_client.models.generate_content.side_effect = wrapped
        gemini_ext = GeminiTipExtractor("gemini-test", client=gemini_client)
        with self.assertRaises(ExtractionError) as ctx2:
            gemini_ext.extract(POST)
        self.assertTrue(ctx2.exception.retryable)
        self.assertFalse(ctx2.exception.per_post)

    def test_anthropic_uses_structured_parse(self):
        client = Mock()
        client.messages.parse.return_value = SimpleNamespace(parsed_output=TIP, stop_reason="end_turn")
        extractor = AnthropicTipExtractor("claude-test", client=client)
        self.assertEqual(extractor.extract(POST), TIP)
        arguments = client.messages.parse.call_args.kwargs
        self.assertIs(arguments["output_format"], TradeTip)
        self.assertEqual(arguments["system"], extractors.SYSTEM_PROMPT)
        self.assertEqual(arguments["messages"], [{"role": "user", "content": POST.text}])

        client.messages.parse.return_value = SimpleNamespace(parsed_output=None, stop_reason="refusal")
        with self.assertRaisesRegex(ExtractionError, "refusal"):
            extractor.extract(POST)
        client.messages.parse.side_effect = TimeoutError("slow")
        with self.assertRaisesRegex(ExtractionError, "anthropic:claude-test: slow"):
            extractor.extract(POST)

    def test_openai_and_anthropic_parse_and_finish_reason_errors_are_per_post(self):
        import json
        from openai import ContentFilterFinishReasonError, LengthFinishReasonError
        from pydantic import ValidationError

        try:
            TradeTip.model_validate_json('{"is_trading_tip": true, "sentiment": "sideways"}')
        except ValidationError as exc:
            validation_err = exc

        openai_client = Mock()
        openai_ext = OpenAITipExtractor("m", client=openai_client)
        for bad_output_err in (
            validation_err,
            json.JSONDecodeError("bad", "{", 1),
            LengthFinishReasonError(completion=SimpleNamespace(usage=None)),
            ContentFilterFinishReasonError(),
        ):
            openai_client.chat.completions.parse.side_effect = bad_output_err
            with self.assertRaises(ExtractionError) as ctx:
                openai_ext.extract(POST)
            self.assertTrue(ctx.exception.per_post, type(bad_output_err).__name__)
            self.assertFalse(ctx.exception.retryable, type(bad_output_err).__name__)

        anthropic_client = Mock()
        anthropic_ext = AnthropicTipExtractor("claude-test", client=anthropic_client)
        for bad_output_err in (validation_err, json.JSONDecodeError("bad", "{", 1)):
            anthropic_client.messages.parse.side_effect = bad_output_err
            with self.assertRaises(ExtractionError) as ctx:
                anthropic_ext.extract(POST)
            self.assertTrue(ctx.exception.per_post, type(bad_output_err).__name__)
            self.assertFalse(ctx.exception.retryable, type(bad_output_err).__name__)

    def test_gemini_requests_json_schema_and_validates_text(self):
        client = Mock()
        client.models.generate_content.return_value = SimpleNamespace(text=TIP_JSON)
        extractor = GeminiTipExtractor("gemini-test", client=client)
        self.assertEqual(extractor.extract(POST), TIP)
        arguments = client.models.generate_content.call_args.kwargs
        self.assertEqual(arguments["model"], "gemini-test")
        self.assertEqual(arguments["contents"], POST.text)
        self.assertIs(arguments["config"].response_schema, TradeTip)
        self.assertEqual(arguments["config"].system_instruction, extractors.SYSTEM_PROMPT)

        for bad in (None, "", "not json"):
            client.models.generate_content.return_value = SimpleNamespace(text=bad)
            with self.assertRaises(ExtractionError):
                extractor.extract(POST)


def label(tweet_id, is_tip, ticker="", sentiment="", level=""):
    return {
        "tweet_id": tweet_id, "text": "t", "label_is_tip": is_tip, "label_ticker": ticker,
        "label_sentiment": sentiment, "label_level": level,
    }


def prediction(is_tip, ticker=None, sentiment=None, level=None, seconds=1.0):
    return compare_models.Prediction(TradeTip(
        is_trading_tip=is_tip, ticker=ticker, sentiment=sentiment, entry_or_level=level, thesis=None
    ), seconds)


class CompareTests(unittest.TestCase):
    def test_parse_bool_ignores_blank_and_unknown_labels(self):
        self.assertTrue(compare_models.parse_bool(" Yes "))
        self.assertFalse(compare_models.parse_bool("0"))
        self.assertIsNone(compare_models.parse_bool(""))
        self.assertIsNone(compare_models.parse_bool("maybe"))

    def test_scoring_counts_precision_recall_and_field_accuracy(self):
        labels = [
            label("1", "yes", "NVDA", "bullish", "150"),
            label("2", "yes", "SPY", "bearish", ""),
            label("3", "yes", "AMD", "bullish", ""),
            label("4", "no"),
            label("5", "no"),
            label("6", ""),  # unlabeled rows are ignored
        ]
        predictions = {
            "1": prediction(True, "$nvda", "bullish", "above 150"),  # all correct
            "2": prediction(True, "SPY", "bullish", None),  # wrong sentiment
            "3": prediction(False),  # missed tip
            "4": prediction(True, "X", "bullish", None),  # false positive
            "5": prediction(False),  # true negative
            "6": prediction(True, "Y", "bullish", None),
        }
        score = compare_models.score_model(labels, predictions)
        self.assertEqual(score["scored"], 5)
        self.assertAlmostEqual(score["precision"], 2 / 3)
        self.assertAlmostEqual(score["recall"], 2 / 3)
        self.assertAlmostEqual(score["f1"], 2 / 3)
        # Field accuracy is measured only on tips the model detected (rows 1 and 2).
        self.assertAlmostEqual(score["ticker_acc"], 1.0)
        self.assertAlmostEqual(score["sentiment_acc"], 0.5)
        self.assertAlmostEqual(score["level_acc"], 1.0)  # empty label vs empty prediction is a match

    def test_markdown_table_has_scores_and_no_post_text(self):
        labels = [label("1", "yes", "NVDA", "bullish"), label("2", "no")]
        labels[0]["text"] = "secret feed text"
        results = {
            "fake:good": {"1": prediction(True, "NVDA", "bullish"), "2": prediction(False)},
            "fake:broken": {"1": compare_models.Prediction(None, 2.0, "boom")},
        }
        text = compare_models.results_markdown(labels, results, posts=2, labeled=2, when="2026-12-22")
        self.assertIn("2026-12-22", text)
        self.assertIn("| fake:good | 2 | 100% | 100% | 100% | 100% | 100% | 100% | 0 | 1.0 |", text)
        self.assertIn("| fake:broken | 0 | - | - | - | - | - | - | 1 | 2.0 |", text)
        self.assertNotIn("secret feed text", text)
        self.assertNotIn("No hand labels yet", text)

    def test_markdown_table_says_when_nothing_is_labelled(self):
        text = compare_models.results_markdown(
            [label("1", "")], {"fake": {"1": prediction(True)}}, posts=1, labeled=0, when="2026-12-22"
        )
        self.assertIn("No hand labels yet", text)

    def test_failed_predictions_are_counted_and_not_scored(self):
        labels = [label("1", "yes", "A", "bullish")]
        predictions = {"1": compare_models.Prediction(None, 2.0, "boom")}
        score = compare_models.score_model(labels, predictions)
        self.assertEqual((score["scored"], score["failures"]), (0, 1))

    def test_all_negative_labels_leave_f1_undefined(self):
        labels = [label("1", "no"), label("2", "no")]
        predictions = {"1": prediction(False), "2": prediction(False)}
        score = compare_models.score_model(labels, predictions)
        self.assertEqual(score["scored"], 2)
        self.assertIsNone(score["precision"])
        self.assertIsNone(score["recall"])
        self.assertIsNone(score["f1"])

    def test_sample_handles_uninitialized_db_and_run_deduplicates_models_and_limit_zero(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            empty_db = root / "empty.db"
            args = SimpleNamespace(db=empty_db, n=5, seed=1, out=root / "labels.csv", force=False)
            with contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(compare_models.cmd_sample(args), 1)
            self.assertIn("No stored posts", err.getvalue())

            labels_path = root / "labels.csv"
            compare_models.write_csv(
                labels_path, compare_models.LABEL_FIELDS,
                [{**label("1", "yes", "ABC", "bullish", "10"), "url": "u", "text": "Buy $ABC above 10"}],
            )
            fake = Mock(label="openai:fake")
            fake.extract.return_value = TIP
            run_args = SimpleNamespace(
                labels=labels_path, out=root / "pred.csv", limit=0, workers=2,
                models=["openai:fake", "openai:fake"],
            )
            with patch.dict(os.environ, {"OPENAI_API_KEY": "k"}), patch.object(
                extractors, "build_extractor", return_value=fake
            ) as build, contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(compare_models.cmd_run(run_args), 0)
            build.assert_called_once()
            fake.extract.assert_not_called()  # limit=0 runs zero posts

    def test_agreement(self):
        a = {"1": prediction(True), "2": prediction(False), "3": prediction(True)}
        b = {"1": prediction(True), "2": prediction(True), "3": prediction(True)}
        self.assertAlmostEqual(compare_models.agreement(a, b), 2 / 3)
        self.assertIsNone(compare_models.agreement(a, {}))

    def test_sample_is_balanced_and_never_overwrites_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            db_path = root / "t.db"
            with contextlib.closing(sqlite3.connect(db_path)) as db:
                medallion.init_schema(db)
                for i in range(10):
                    is_tip = i < 6
                    medallion.write_bronze(db, tweet_id=str(i), author="@a", url="u", text=f"post {i}", feed_url="f")
                    medallion.write_silver(
                        db, tweet_id=str(i), author="@a", url="u", text=f"post {i}", is_trading_tip=is_tip,
                        ticker="ABC" if is_tip else None, sentiment="bullish" if is_tip else None,
                        entry_or_level=None, thesis=None, model="m",
                    )
                rows = compare_models.sample_rows(db, 6, seed=1)
            self.assertEqual(len(rows), 6)
            self.assertEqual(sum(row["current_is_tip"] == "yes" for row in rows), 3)

            out = root / "labels.csv"
            args = SimpleNamespace(db=db_path, n=4, seed=1, out=out, force=False)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(compare_models.cmd_sample(args), 0)
            out.write_text("my hand labels", encoding="utf-8")
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(compare_models.cmd_sample(args), 1)
            self.assertEqual(out.read_text(encoding="utf-8"), "my hand labels")

    def test_run_scores_models_skips_unconfigured_ones_and_writes_predictions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            labels_path = root / "labels.csv"
            compare_models.write_csv(
                labels_path, compare_models.LABEL_FIELDS,
                [{**label("1", "yes", "ABC", "bullish", "10"), "url": "u", "text": "Buy $ABC above 10"}],
            )
            fake = Mock(label="openai:fake")
            fake.extract.return_value = TIP
            args = SimpleNamespace(
                labels=labels_path, out=root / "pred.csv", limit=None, workers=2,
                models=["openai:fake", "anthropic:claude-test"],
            )
            output = io.StringIO()
            with patch.dict(os.environ, {"OPENAI_API_KEY": "k", "ANTHROPIC_API_KEY": ""}), patch.object(
                extractors, "build_extractor", return_value=fake
            ), contextlib.redirect_stdout(output), contextlib.redirect_stderr(io.StringIO()) as errors:
                self.assertEqual(compare_models.cmd_run(args), 0)
            self.assertIn("openai:fake", output.getvalue())
            self.assertIn("100%", output.getvalue())
            self.assertIn("ANTHROPIC_API_KEY", errors.getvalue())
            with (root / "pred.csv").open(encoding="utf-8-sig", newline="") as handle:
                saved = list(csv.DictReader(handle))
            self.assertEqual([(r["model"], r["ticker"], r["is_tip"]) for r in saved], [("openai:fake", "ABC", "True")])


if __name__ == "__main__":
    unittest.main()


class ClassifyModelTests(unittest.TestCase):
    def test_posts_are_labeled_with_the_classify_model_only_on_ollama(self):
        def get(key):
            if key == "llm.classify_model":
                return "qwen2.5:7b"
            raise KeyError(key)

        with patch.dict(os.environ, {"OLLAMA_MODEL": ""}), patch.object(settings, "get", side_effect=get), \
                patch.object(settings, "llm_provider", return_value="ollama"):
            self.assertEqual(extractors.classify_model(), "qwen2.5:7b")
            self.assertEqual(extractors.classify_model("ollama"), "qwen2.5:7b")
            self.assertIsNone(extractors.classify_model("gemini"))  # another provider keeps its own default
        with patch.dict(os.environ, {"OLLAMA_MODEL": "my-model"}), patch.object(settings, "get", side_effect=get):
            self.assertIsNone(extractors.classify_model("ollama"))  # an explicit OLLAMA_MODEL still wins
        with patch.dict(os.environ, {"OLLAMA_MODEL": ""}), \
                patch.object(settings, "get", side_effect=KeyError("llm.classify_model")):
            self.assertIsNone(extractors.classify_model("ollama"))  # no setting: the usual default
