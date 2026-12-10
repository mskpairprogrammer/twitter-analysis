import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from trade_ideas.core import extractors
from trade_ideas.core import settings

ROOT = Path(__file__).resolve().parent.parent


class SettingsTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(settings.reload)  # restore the real config after temporary ones

    def use_config(self, text: str) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "config.toml"
        path.write_text(text, encoding="utf-8")
        patcher = patch.object(settings, "CONFIG_PATH", path)
        patcher.start()
        self.addCleanup(patcher.stop)
        settings.reload()

    def test_shipped_config_defines_everything_the_code_reads(self):
        for provider in extractors.PROVIDERS:
            self.assertTrue(settings.default_model(provider), provider)
        self.assertIn(settings.get("llm.provider"), extractors.PROVIDERS)
        self.assertTrue(settings.gemini_chat_models())
        for key in (
            "target_url", "max_scrolls", "channel", "headless", "feed_tab",
            "skip_reposts", "skip_reply_parents", "profile_dir", "database",
        ):
            settings.get(f"scraper.{key}")
        for key in ("max_posts", "max_scrolls", "headless", "stale_run_minutes"):
            settings.get(f"adhoc.{key}")
        for key in ("task_name", "weekday_times", "weekend_times", "max_posts", "max_scrolls", "headless"):
            settings.get(f"schedule.{key}")
        for key in (
            "url", "token_file", "callback_port", "lookback_days",
            "max_pages", "time_budget_s", "max_price_symbols",
        ):
            settings.get(f"stocktwits.{key}")
        self.assertTrue(settings.market_timezone())
        self.assertTrue(settings.display_timezone())

    def test_dotted_lookup_and_clear_error_for_missing_keys(self):
        self.use_config('[llm.models]\nopenai = "m1"\n')
        self.assertEqual(settings.get("llm.models.openai"), "m1")
        with self.assertRaisesRegex(KeyError, r"missing 'llm\.models\.gemini'"):
            settings.get("llm.models.gemini")

    def test_missing_config_file_is_reported(self):
        with patch.object(settings, "CONFIG_PATH", ROOT / "nope.toml"):
            with self.assertRaisesRegex(FileNotFoundError, "nope.toml"):
                settings.reload()

    def test_environment_overrides_config_values(self):
        self.use_config(
            '[llm]\nprovider = "gemini"\n[llm.models]\ngemini = "g"\n'
            '[scraper]\ntarget_url = "https://x.com/cfg"\ndatabase = "cfg.db"\n'
            '[schedule]\ntask_name = "CfgTask"\n'
        )
        clean = {
            "LLM_PROVIDER": "", "LLM_MODEL": "", "OPENAI_MODEL": "", "ANTHROPIC_MODEL": "", "GEMINI_MODEL": "",
            "TARGET_URL": "", "DB_PATH": "", "SCHEDULE_TASK_NAME": "",
        }
        with patch.dict(os.environ, clean):
            self.assertEqual(settings.llm_provider(), "gemini")
            self.assertEqual(settings.target_url(), "https://x.com/cfg")
            self.assertEqual(settings.database_path(), settings.ROOT / "cfg.db")
            self.assertEqual(settings.task_name(), "CfgTask")
            self.assertEqual(extractors.resolve_settings(), ("gemini", "g"))
        env = {"LLM_PROVIDER": "OpenAI", "TARGET_URL": "https://x.com/env", "DB_PATH": str(ROOT / "env.db"),
               "SCHEDULE_TASK_NAME": "EnvTask", "LLM_MODEL": "", "OPENAI_MODEL": ""}
        with patch.dict(os.environ, env):
            self.assertEqual(settings.llm_provider(), "openai")
            self.assertEqual(settings.target_url(), "https://x.com/env")
            self.assertEqual(settings.database_path(), ROOT / "env.db")
            self.assertEqual(settings.task_name(), "EnvTask")

    def test_changing_the_config_changes_the_default_model(self):
        self.use_config('[llm]\nprovider = "anthropic"\n[llm.models]\nanthropic = "claude-from-config"\n')
        clean = {"LLM_PROVIDER": "", "LLM_MODEL": "", "ANTHROPIC_MODEL": ""}
        with patch.dict(os.environ, clean):
            self.assertEqual(extractors.resolve_settings(), ("anthropic", "claude-from-config"))

    def test_whitespace_env_vars_fall_back_to_config(self):
        self.use_config(
            '[llm]\nprovider = "gemini"\n[llm.models]\ngemini = "g"\n'
            '[scraper]\ntarget_url = "https://x.com/cfg"\ndatabase = "cfg.db"\n'
            '[schedule]\ntask_name = "CfgTask"\n'
        )
        blank = {
            "LLM_PROVIDER": "   ", "TARGET_URL": "  ", "DB_PATH": "\t", "SCHEDULE_TASK_NAME": " ",
            "LLM_MODEL": "  ", "GEMINI_MODEL": " ",
        }
        with patch.dict(os.environ, blank):
            self.assertEqual(settings.llm_provider(), "gemini")
            self.assertEqual(settings.target_url(), "https://x.com/cfg")
            self.assertEqual(settings.database_path(), settings.ROOT / "cfg.db")
            self.assertEqual(settings.task_name(), "CfgTask")
            self.assertEqual(extractors.resolve_settings(), ("gemini", "g"))

    def test_cli_prints_a_section_for_powershell(self):
        result = subprocess.run(
            [sys.executable, str(ROOT / "trade_ideas" / "core" / "settings.py"), "schedule"],
            capture_output=True, text=True, cwd=ROOT, env={**os.environ, "SCHEDULE_TASK_NAME": "CliTask"},
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        data = json.loads(result.stdout)
        self.assertEqual(data["task_name"], "CliTask")
        self.assertEqual(data["weekday_times"], settings.get("schedule.weekday_times"))


if __name__ == "__main__":
    unittest.main()
