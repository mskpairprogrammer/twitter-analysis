import os
import tempfile
import unittest
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from trade_ideas.core import medallion
from trade_ideas.core import settings
from trade_ideas.core import usage

ROOT = Path(__file__).resolve().parents[1]
NOW = datetime(2026, 12, 20, 12, 0, tzinfo=timezone.utc)
CATALOG = [{"section": "Combined", "title": "YouTube for you", "page": "youtube"},
           {"section": "Edge", "title": "Signal lab", "page": "edge-signal-lab"},
           {"section": "Edge", "title": "Journal", "page": "edge-journal"}]


class UsageTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "t.db"
        patcher = patch.object(settings, "database_path", return_value=self.path)
        patcher.start()
        self.addCleanup(patcher.stop)

    def rows(self):
        with closing(medallion.connect(self.path)) as db:
            usage.ensure_schema(db)
            return [tuple(r) for r in db.execute("SELECT page, kind, name FROM app_usage ORDER BY id")]

    def test_a_visit_once_per_page_then_the_controls_you_used(self):
        state = {}
        usage.before_page(state, "youtube")  # opened the page
        state.update({"yt_days": 2, "yt_top": 50, "_internal": 1, "assistant_open": True})
        usage.after_page(state)
        usage.before_page(state, "youtube")  # a rerun with nothing changed: not a new visit, no action
        usage.after_page(state)
        state.update({"yt_days": 3, "yt_sync": True})  # moved the slider and pressed Sync now
        usage.before_page(state, "youtube")
        usage.after_page(state)
        state["yt_sync"] = False
        usage.before_page(state, "edge-journal")  # switched page: a visit, not an action
        self.assertEqual(self.rows(), [("youtube", "visit", None), ("youtube", "action", "yt_days"),
                                       ("youtube", "action", "yt_sync"), ("edge-journal", "visit", None)])

    def test_off_records_nothing(self):
        with patch.object(settings, "usage", return_value={"enabled": False, "window_days": 30}):
            usage.before_page({}, "youtube")
        self.assertEqual(self.rows(), [])

    def test_summary_suggests_keep_learn_or_drop_and_remembers_decisions(self):
        start = NOW - timedelta(days=20)
        for day in range(0, 20, 2):  # YouTube: every other day, with Sync now
            usage.record(self.path, "s", "youtube", "visit", now=start + timedelta(days=day))
            usage.record(self.path, "s", "youtube", "action", ["yt_sync"], now=start + timedelta(days=day))
        usage.record(self.path, "s", "edge-signal-lab", "visit", now=NOW - timedelta(days=3))
        usage.record(self.path, "s", "edge-signal-lab", "question", now=NOW - timedelta(days=3))
        usage.record(self.path, "s", "edge-signal-lab", "question", now=NOW - timedelta(days=3))
        rows = {r["page"]: r for r in usage.summary(self.path, CATALOG, days=30, now=NOW)}
        self.assertTrue(rows["youtube"]["suggestion"].startswith("✅ Keep"))
        self.assertEqual((rows["youtube"]["visits"], rows["youtube"]["days_used"]), (10, 10))
        self.assertEqual(rows["youtube"]["top_controls"], "yt_sync ×10")
        self.assertTrue(rows["edge-signal-lab"]["suggestion"].startswith("🎓 Learn"))
        self.assertTrue(rows["edge-journal"]["suggestion"].startswith("🗑️ Unused"))  # listed though never opened
        usage.decide(self.path, "edge-journal", "drop")
        self.assertEqual(usage.hidden_pages(self.path), {"edge-journal"})
        usage.decide(self.path, "edge-journal", None)
        self.assertEqual(usage.hidden_pages(self.path), set())

    def test_too_early_to_tell_in_the_first_week(self):
        usage.record(self.path, "s", "youtube", "visit", now=NOW - timedelta(days=1))
        rows = usage.summary(self.path, CATALOG, days=30, now=NOW)
        self.assertTrue(all(r["suggestion"].startswith("⏳") for r in rows))

    def test_page_lists_pages_and_saves_a_decision(self):
        usage.record(self.path, "s", "youtube", "visit")
        with patch.dict(os.environ, {"DB_PATH": str(self.path)}):
            at = AppTest.from_file(str(ROOT / "trade_ideas" / "pages" / "combined" / "usage_page.py"), default_timeout=30)
            at.session_state["_page_catalog"] = CATALOG
            at.run()
            self.assertEqual(len(at.exception), 0, at.exception)
            self.assertEqual(at.metric[0].value, "3")  # every page, used or not
        usage.decide(self.path, "edge-journal", "drop")
        with patch.dict(os.environ, {"DB_PATH": str(self.path)}):
            at.run()
            self.assertEqual(len(at.exception), 0, at.exception)
            self.assertTrue(any("Hidden from the sidebar" in m.value for m in at.markdown))


if __name__ == "__main__":
    unittest.main()
