from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from streamlit.testing.v1 import AppTest
import streamlit as st

from trade_ideas.core import admin_ops
from trade_ideas.stocktwits import stocktwits_analysis
from trade_ideas.stocktwits import stocktwits_auto
from trade_ideas.stocktwits import stocktwits_client
from trade_ideas.stocktwits import stocktwits_rankings
from trade_ideas.stocktwits import stocktwits_store
from trade_ideas.stocktwits import stocktwits_web

ROOT = Path(__file__).resolve().parent.parent


def worker_status(state="completed", completed=3, total=3, actionable=2, error=None):
    return SimpleNamespace(state=state, completed=completed, total=total, actionable=actionable, error=error)


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.path = Path(self.directory.name) / "auto.db"
        self.logs: list[str] = []
        self.addCleanup(self.directory.cleanup)

    def run_pipeline(self, *, connected=True, sync=None, pending=3, analysis_start=True, analysis=None,
                     ranking_start=True, ranking=None, **kwargs):
        sync = sync or (lambda db, direction: stocktwits_store.SyncResult(2, 40, 5))
        analysis = analysis or [worker_status()]
        ranking = ranking or [worker_status()]
        analysis_states, ranking_states = list(analysis), list(ranking)

        def next_state(states):
            return states.pop(0) if len(states) > 1 else states[0]

        starts = {"analysis": [], "ranking": []}

        def analysis_start_fn(path):
            starts["analysis"].append(1)
            return analysis_start if len(starts["analysis"]) == 1 else True

        def ranking_start_fn(path, first, last):
            starts["ranking"].append((first, last))
            if isinstance(ranking_start, Exception):
                raise ranking_start
            return ranking_start if len(starts["ranking"]) == 1 else True

        with patch.object(stocktwits_client, "is_connected", return_value=connected), patch.object(
            stocktwits_client, "can_auto_renew", return_value=False
        ), patch.object(
            stocktwits_store, "sync_following", side_effect=sync
        ), patch.object(stocktwits_store, "pending_analysis_count", return_value=pending), patch.object(
            stocktwits_analysis, "start", side_effect=analysis_start_fn
        ), patch.object(
            stocktwits_analysis, "status", side_effect=lambda path: next_state(analysis_states)
        ), patch.object(
            stocktwits_rankings, "start", side_effect=ranking_start_fn
        ), patch.object(
            stocktwits_rankings, "status", side_effect=lambda path, source: next_state(ranking_states)
        ):
            result = stocktwits_auto.run_pipeline(
                self.path, sleep=lambda _s: None, log=self.logs.append, **kwargs
            )
        return result, starts

    def test_runs_sync_classify_and_review_in_order(self):
        result, starts = self.run_pipeline(review_days=3)
        self.assertTrue(result["ok"])
        self.assertEqual({k: v["status"] for k, v in result["steps"].items()},
                         {"sync": "ok", "classify": "ok", "review": "ok"})
        self.assertIn("40 new messages", result["steps"]["sync"]["detail"])
        self.assertIn("3 classified, 2 actionable", result["steps"]["classify"]["detail"])
        first, last = starts["ranking"][0]
        self.assertEqual((int(last[-2:]) - int(first[-2:])) % 31, 2)  # 3-day window incl. today (same month or wraps)
        self.assertEqual([m.split("]")[0] for m in self.logs], ["[sync", "[classify", "[review"])

    def test_expired_sign_in_fails_sync_but_still_classifies_and_reviews(self):
        with patch.object(stocktwits_web, "enabled", return_value=False):
            result, _ = self.run_pipeline(connected=False)
        self.assertFalse(result["ok"])
        self.assertEqual(result["steps"]["sync"]["status"], "error")
        self.assertIn("Stocktwits connection", result["steps"]["sync"]["detail"])
        self.assertEqual(result["steps"]["classify"]["status"], "ok")
        self.assertEqual(result["steps"]["review"]["status"], "ok")

    def test_no_sign_in_still_syncs_when_the_website_fallback_is_on(self):
        calls = []
        with patch.object(stocktwits_web, "enabled", return_value=True):
            result, _ = self.run_pipeline(
                connected=False, sync=lambda db, direction: calls.append(direction) or stocktwits_store.SyncResult(1, 3, 0))
        self.assertEqual(calls, ["new"])
        self.assertEqual(result["steps"]["sync"]["status"], "ok")

    def test_unexpected_sync_error_is_contained(self):
        def boom(db, direction):
            raise RuntimeError("socket died")

        result, _ = self.run_pipeline(sync=boom)
        self.assertEqual(result["steps"]["sync"]["status"], "error")
        self.assertIn("socket died", result["steps"]["sync"]["detail"])
        self.assertEqual(result["steps"]["review"]["status"], "ok")

    def test_nothing_to_classify_is_skipped_and_no_actionable_posts_skips_review(self):
        result, starts = self.run_pipeline(pending=0, ranking_start=ValueError("No actionable posts in the selected date range"))
        self.assertEqual(result["steps"]["classify"]["status"], "skipped")
        self.assertEqual(starts["analysis"], [])
        self.assertEqual(result["steps"]["review"]["status"], "skipped")
        self.assertTrue(result["ok"])

    def test_waits_for_a_job_started_elsewhere_then_runs_its_own(self):
        result, starts = self.run_pipeline(
            analysis_start=False,
            analysis=[worker_status("running"), worker_status("completed")],
        )
        self.assertEqual(len(starts["analysis"]), 2)  # first refused (busy), retried after the other job finished
        self.assertEqual(result["steps"]["classify"]["status"], "ok")

    def test_worker_errors_are_reported(self):
        result, _ = self.run_pipeline(
            analysis=[worker_status("error", error="Ollama is not running")],
            ranking=[worker_status("error", error="Review worker lost its lease")],
        )
        self.assertFalse(result["ok"])
        self.assertEqual(result["steps"]["classify"]["detail"], "Ollama is not running")
        self.assertEqual(result["steps"]["review"]["detail"], "Review worker lost its lease")

    def test_steps_can_be_disabled(self):
        result, starts = self.run_pipeline(sync=None, classify=False, review=False)
        self.assertEqual(list(result["steps"]), ["sync"])
        self.assertEqual((starts["analysis"], starts["ranking"]), ([], []))

    def test_wait_gives_up_after_timeout(self):
        clock = iter([0.0, 1.0, 5.0, 11.0, 20.0])
        with self.assertRaises(TimeoutError):
            stocktwits_auto._wait_until_finished(
                lambda: worker_status("running"), timeout_s=10, interval_s=1,
                sleep=lambda _s: None, clock=lambda: next(clock),
            )

    def test_main_writes_status_and_exit_code(self):
        status_path = Path(self.directory.name) / "status.json"
        result = {"ok": False, "steps": {"sync": {"status": "error", "detail": "x"}}, "finished_at": "2026-12-08T00:00:00+00:00"}
        with patch.object(stocktwits_auto, "STATUS_PATH", status_path), patch.object(
            stocktwits_auto, "LOG_PATH", Path(self.directory.name) / "auto.log"
        ), patch.object(stocktwits_auto, "run_pipeline", return_value=result) as run, patch.object(
            stocktwits_auto.settings, "database_path", return_value=self.path
        ):
            code = stocktwits_auto.main(["--no-review", "--review-days", "2"])
        self.assertEqual(code, 1)
        self.assertEqual(json.loads(status_path.read_text())["ok"], False)
        self.assertEqual(stocktwits_auto.read_status(status_path)["steps"]["sync"]["detail"], "x")
        kwargs = run.call_args.kwargs
        self.assertEqual((kwargs["sync"], kwargs["classify"], kwargs["review"], kwargs["review_days"]),
                         (True, True, False, 2))
        self.assertIsNone(stocktwits_auto.read_status(Path(self.directory.name) / "missing.json"))


class ScheduleTests(unittest.TestCase):
    def test_interval_parsing(self):
        self.assertEqual(admin_ops._interval_minutes("PT30M"), 30)
        self.assertEqual(admin_ops._interval_minutes("PT1H30M"), 90)
        self.assertEqual(admin_ops._interval_minutes("P1DT"), 1440)
        self.assertIsNone(admin_ops._interval_minutes(""))
        self.assertIsNone(admin_ops._interval_minutes(None))

    def test_save_validates_interval_before_touching_windows(self):
        with patch.object(admin_ops, "_powershell") as shell:
            for bad in (0, 4, 1441):
                with self.assertRaises(ValueError):
                    admin_ops.save_stocktwits_schedule(bad)
        shell.assert_not_called()

    def test_save_registers_task_and_keeps_a_disabled_task_disabled(self):
        calls = []

        def fake_shell(*arguments):
            calls.append(arguments)
            return json.dumps({"exists": True, "enabled": False, "state": "Disabled", "interval": "PT30M",
                               "next_run": None, "last_run": None, "last_result": 0}) if "-Command" in arguments and "Get-ScheduledTask" in arguments[1] else ""

        with patch.object(admin_ops, "_powershell", side_effect=fake_shell):
            admin_ops.save_stocktwits_schedule(45)
        script_call = next(c for c in calls if "-File" in c)
        self.assertIn("45", script_call)
        self.assertIn("StocktwitsAutoSync", script_call)
        self.assertTrue(any("Disable-ScheduledTask" in c[1] for c in calls if "-Command" in c))

    def test_get_schedule_reports_missing_and_existing_task(self):
        with patch.object(admin_ops, "_powershell", return_value='{"exists":false}'):
            self.assertEqual(admin_ops.get_stocktwits_schedule(), {"exists": False})
        payload = json.dumps({"exists": True, "enabled": True, "state": "Ready", "interval": "PT15M",
                              "next_run": "2026-12-08T21:00:00", "last_run": None, "last_result": 0})
        with patch.object(admin_ops, "_powershell", return_value=payload):
            info = admin_ops.get_stocktwits_schedule()
        self.assertEqual((info["exists"], info["enabled"], info["interval_minutes"]), (True, True, 15))


class ConnectionPageTests(unittest.TestCase):
    def test_connection_page_points_to_the_single_automation_page(self):
        with patch.object(stocktwits_client, "is_connected", return_value=False):
            at = AppTest.from_file(str(ROOT / "trade_ideas" / "pages" / "stocktwits" / "connection.py")).run(timeout=30)
        self.assertEqual(len(at.exception), 0, at.exception)
        self.assertTrue(any("Settings > Automation" in c.value for c in at.caption))

if __name__ == "__main__":
    unittest.main()
