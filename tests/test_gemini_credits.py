import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from trade_ideas.combined import refresh_all
from trade_ideas.core import gemini_credits

ROOT = Path(__file__).resolve().parents[1]
REFUSED = ("ClientError: 402 RESOURCE_EXHAUSTED. {'error': {'code': 402, 'message': 'Your prepayment credits are "
           "depleted. Please go to AI Studio at https://aistudio.google.com/projects to manage your project'}}")


class CreditsTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "app.db"
        from trade_ideas.core import local_prefs

        local_prefs.get(self.path, "x")  # the app's database exists before any step is noted

    def test_a_refusal_sets_the_warning_and_a_working_gemini_step_clears_it(self):
        self.assertTrue(gemini_credits.is_out_of_credits(REFUSED))
        self.assertFalse(gemini_credits.is_out_of_credits("503 UNAVAILABLE: the model is overloaded"))
        self.assertIsNone(gemini_credits.out_of_credits(self.path))
        gemini_credits.note(self.path, "brief", "error", REFUSED)
        out = gemini_credits.out_of_credits(self.path)
        self.assertEqual(out["step"], "brief")
        gemini_credits.note(self.path, "prices", "ok", "")  # doesn't call Gemini: proves nothing
        gemini_credits.note(self.path, "gemini", "error", "503 UNAVAILABLE")  # busy, not out of credits
        self.assertIsNotNone(gemini_credits.out_of_credits(self.path))
        gemini_credits.note(self.path, "gemini", "ok", "ranked 30 ideas")
        self.assertIsNone(gemini_credits.out_of_credits(self.path))

    def test_no_database_is_created_just_to_note_a_step(self):
        missing = self.path.with_name("missing.db")
        gemini_credits.note(missing, "brief", "error", REFUSED)
        self.assertFalse(missing.exists())

    def test_refresh_all_reports_its_steps(self):
        def refused(_path, _log):
            raise RuntimeError(REFUSED)

        runners = {name: (lambda _p, _l: "done") for name, _ in refresh_all.STEPS}
        runners["consolidate"] = runners["brief"] = refused  # out of credits: every Gemini step is refused
        refresh_all.run(self.path, lambda _m: None, runners=runners)
        self.assertEqual(gemini_credits.out_of_credits(self.path)["step"], "brief")  # the latest refusal

    def test_market_brief_shows_the_link_then_the_warning(self):
        page = str(ROOT / "trade_ideas" / "pages" / "combined" / "brief_page.py")
        with patch.dict(os.environ, {"DB_PATH": str(self.path)}):
            at = AppTest.from_file(page, default_timeout=30).run()
            self.assertEqual(len(at.exception), 0, at.exception)
            self.assertTrue(any(gemini_credits.BILLING_URL in c.value for c in at.caption))
            gemini_credits.note(self.path, "brief", "error", REFUSED)
            at = AppTest.from_file(page, default_timeout=30).run()
            self.assertTrue(any("Gemini credits ran out" in e.value and gemini_credits.BILLING_URL in e.value
                                for e in at.error))


if __name__ == "__main__":
    unittest.main()
