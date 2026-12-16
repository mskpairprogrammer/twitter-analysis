import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from datetime import datetime

from trade_ideas.core import bg_jobs
from trade_ideas.ui import bg_ui
from trade_ideas.taste import taste_jobs
from trade_ideas.youtube import yt_store, yt_worker


class JobRunnerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "y.db"

    def test_a_job_reports_progress_then_its_outcome(self):
        self.assertEqual(bg_jobs.status(self.path, "market_brief")["state"], "idle")
        seen = []

        def fn(path, args, log):
            log("step one")
            seen.append(bg_jobs.status(path, "market_brief"))
            return "success", f"done with {args['n']}"

        jobs = []
        job = bg_jobs.start(self.path, "market_brief", {"n": 3}, spawn=lambda p, name, j: jobs.append((name, j)))
        self.assertEqual(jobs, [("market_brief", job)])
        self.assertEqual(bg_jobs.status(self.path, "market_brief")["state"], "running")
        self.assertIsNone(bg_jobs.start(self.path, "market_brief", spawn=lambda *a: self.fail("second worker")))
        self.assertIsNotNone(bg_jobs.start(self.path, "consolidate", spawn=lambda *a: None))  # other names run
        bg_jobs.run(self.path, "market_brief", job, fn=fn)
        self.assertEqual((seen[0]["state"], seen[0]["lines"]), ("running", ["step one"]))
        done = bg_jobs.status(self.path, "market_brief")
        self.assertEqual((done["state"], done["kind"], done["message"]), ("done", "success", "done with 3"))
        with self.assertRaises(KeyError):
            bg_jobs.start(self.path, "nope")

    def test_failures_and_a_dead_worker_are_reported(self):
        def broken(path, args, log):
            raise ConnectionError("forcibly closed")

        bg_jobs.run(self.path, "taste_edge", "j1", fn=broken)
        self.assertEqual(bg_jobs.status(self.path, "taste_edge")["state"], "error")
        self.assertIn("forcibly closed", bg_jobs.status(self.path, "taste_edge")["error"])
        bg_jobs.write(self.path, "taste_edge", {"state": "running", "job": "j2", "heartbeat": time.time() - 999})
        self.assertEqual(bg_jobs.status(self.path, "taste_edge")["state"], "error")  # stopped responding
        self.assertIsNotNone(bg_jobs.start(self.path, "taste_edge", spawn=lambda *a: None))  # can start again

        def cannot(*_a):
            raise OSError("no python")

        bg_jobs.write(self.path, "taste_likes", {"state": "idle"})
        self.assertIsNone(bg_jobs.start(self.path, "taste_likes", spawn=cannot))
        self.assertIn("no python", bg_jobs.status(self.path, "taste_likes")["error"])

    def test_a_busy_status_file_is_retried(self):
        real = bg_jobs.os.replace
        calls = []

        def flaky(src, dst):
            calls.append(1)
            if len(calls) < 3:
                raise PermissionError("the page is reading it")
            return real(src, dst)

        with patch.object(bg_jobs.os, "replace", side_effect=flaky), patch.object(bg_jobs.time, "sleep"):
            bg_jobs.write(self.path, "consolidate", {"state": "running", "heartbeat": time.time()})
        self.assertEqual((len(calls), bg_jobs.status(self.path, "consolidate")["state"]), (3, "running"))

    def test_the_heartbeat_survives_a_failed_write(self):
        real_write = bg_jobs.write
        failures = []

        def sometimes(path, name, state, **kw):
            if state.get("state") == "running" and not failures:
                failures.append(1)
                raise PermissionError("busy")
            return real_write(path, name, state, **kw)

        def slow(path, args, log):
            time.sleep(0.35)  # quiet for several heartbeats, like judging channels
            return "success", "ok"

        with patch.object(bg_jobs, "HEARTBEAT_S", 0.05), patch.object(bg_jobs, "write", side_effect=sometimes):
            bg_jobs.run(self.path, "consolidate", "j9", fn=slow)
        self.assertEqual(bg_jobs.status(self.path, "consolidate")["state"], "done")
        self.assertTrue(failures)

    def test_every_job_resolves(self):
        for name in bg_jobs.JOBS:
            self.assertTrue(callable(bg_jobs._resolve(name)), name)

    def test_youtube_job(self):
        logs = []
        kind, message = yt_worker.job(self.path, {"full": True}, logs.append,
                                      sync=lambda p, full, log: {"new_likes": 2, "new_uploads": 5, "full": full},
                                      train=lambda p, log: {"positives": 9}, rerank=lambda p, log: "12 reranked")
        self.assertEqual((kind, message), ("success", "Synced: 2 new likes, 5 new uploads; model trained on 9 liked "
                                                      "videos; 12 reranked."))

        def broken_rerank(path, log):
            raise RuntimeError("gemini down")

        kind, message = yt_worker.job(self.path, {}, logs.append,
                                      sync=lambda p, full, log: {"new_likes": 0, "new_uploads": 0},
                                      train=lambda p, log: {"positives": 9}, rerank=broken_rerank)
        self.assertEqual(kind, "success")  # the rerank is extra: it never fails the sync
        self.assertIn("rerank failed (RuntimeError)", message)

        def busy(path, *, full, log):
            raise yt_store.SyncBusy("a YouTube sync is already running")

        states = iter([True, True, False])  # the other sync runs a little longer, then ends
        pauses = []
        kind, message = yt_worker.job(self.path, {}, logs.append, sync=busy, running=lambda p: next(states),
                                      pause=pauses.append)
        self.assertEqual((kind, len(pauses)), ("success", 2))
        self.assertIn("already running has finished", message)
        self.assertIn("waiting for it to finish", logs[-1])

    def test_sync_running_sees_the_lock(self):
        self.assertFalse(yt_store.sync_running(self.path))
        with yt_store.sync_lock(self.path):
            self.assertTrue(yt_store.sync_running(self.path))
        self.assertFalse(yt_store.sync_running(self.path))

    def test_rerank_and_judge_jobs(self):
        from trade_ideas.youtube import yt_judge, yt_rerank

        with patch.object(yt_rerank, "rerank", return_value={"scored": 30, "filtered": 4, "model": "m"}) as rerank:
            self.assertEqual(yt_rerank.job(self.path, {"force": True}, lambda _l: None),
                             ("success", "Reranked 30 videos (4 demoted) with m."))
        self.assertEqual((rerank.call_args.args, rerank.call_args.kwargs["force"]), ((self.path,), True))
        self.assertTrue(callable(rerank.call_args.kwargs["log"]))  # its steps reach the progress box
        with patch.object(yt_judge, "evaluate") as evaluate:
            kind, _ = yt_judge.job(self.path, {"days": 2, "n_selected": 10, "n_skipped": 5, "model": "g"},
                                   lambda _l: None)
        self.assertEqual(kind, "success")
        kwargs = dict(evaluate.call_args.kwargs)
        self.assertTrue(callable(kwargs.pop("log")))
        self.assertEqual(kwargs, {"days": 2, "n_selected": 10, "n_skipped": 5, "model": "g"})
        with patch.object(yt_judge, "evaluate", side_effect=ValueError("no candidates")):
            self.assertEqual(yt_judge.job(self.path, {}, lambda _l: None), ("error", "AI Judge failed: no candidates"))

    def test_collect_likes_job(self):
        logs = []
        with patch("trade_ideas.taste.likes.collect", return_value={"stocktwits": {"status": "ok", "new": 4}}), \
                patch("trade_ideas.taste.taste.needs_training", return_value=False):
            kind, message = taste_jobs.collect_likes(self.path, {}, logs.append, x=lambda p: "X: 2 new likes")
            self.assertEqual(message, "Stocktwits: 4 new · X: 2 new likes")

            def slow(_p):
                raise subprocess.TimeoutExpired("x", 1)

            self.assertIn("X: timed out", taste_jobs.collect_likes(self.path, {}, logs.append, x=slow)[1])
        self.assertIn("Reading your X likes (about a minute)…", logs)


PAGE = """
import streamlit as st
from pathlib import Path
from trade_ideas.ui import bg_ui
path = Path(st.session_state.get("db"))
if st.button("Go", key="go"):
    bg_ui.start(path, "market_brief", {"n": 1})
bg_ui.show(path, "market_brief", "Writing", on_done=lambda: st.session_state.update(cleared=True))
"""


class PageTests(unittest.TestCase):
    def test_button_starts_a_job_and_the_page_shows_progress_then_the_outcome(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "y.db"
            started = []
            with patch.object(bg_jobs, "_spawn", side_effect=lambda p, name, job: started.append(job)):
                at = AppTest.from_string(PAGE, default_timeout=30)
                at.session_state["db"] = str(path)
                at.run()
                at.button(key="go").click().run()
                self.assertEqual(len(started), 1)
                self.assertTrue(any("running in the background" in s.label for s in at.status))
                bg_jobs.run(path, "market_brief", started[0], fn=lambda p, a, log: ("success", "New brief written."))
                at.run()  # the progress box notices the end and reruns the page
                if not any("New brief written." in m.value for m in at.success):
                    at.run()
                self.assertTrue(any("New brief written." in m.value for m in at.success))
                self.assertTrue(at.session_state["cleared"])
                at.run()
                self.assertFalse(at.success)  # shown once
                self.assertFalse(at.status)


class ActivityPanelTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "y.db"

    def test_running_jobs_show_elapsed_step_and_liveness(self):
        now = time.time()
        bg_jobs.write(self.path, "youtube_sync", {"state": "running", "job": "a", "started": now - 480,
                                                  "heartbeat": now - 2, "line_at": now - 30,
                                                  "lines": ["22 new uploads", "Training on everything..."]})
        bg_jobs.write(self.path, "market_brief", {"state": "done", "job": "b", "heartbeat": now})
        rows = bg_ui.job_rows(self.path, now=now)
        self.assertEqual(len(rows), 1)  # finished jobs aren't listed
        self.assertEqual((rows[0]["label"], round(rows[0]["elapsed"]), rows[0]["step"], round(rows[0]["step_age"])),
                         ("📺 YouTube sync", 480, "Training on everything...", 30))
        self.assertEqual(bg_ui._ago(30), "30 s")
        self.assertEqual(bg_ui._ago(480), "8 min")
        self.assertEqual(bg_ui._ago(3900), "1 h 5 min")

    def test_pipeline_run_is_read_from_its_log(self):
        log = Path(self.tmp.name) / "pipeline.log"
        log.write_text("2026-12-15T18:00:00 Pipeline run started\n2026-12-15T18:05:00 Pipeline run finished (ok)\n"
                       "2026-12-15T19:32:21 Pipeline run started\n"
                       "2026-12-15T19:32:23 [ollama] ok: already running\n"
                       "2026-12-15T19:34:35 [st_sync] ok: 55 new messages\n", encoding="utf-8")
        now = datetime.fromisoformat("2026-12-15T19:40:35").astimezone()
        row = bg_ui.pipeline_row(log, now=now)
        self.assertEqual((round(row["elapsed"]), row["step"], round(row["step_age"])),
                         (494, "finished 2 steps, last: st_sync", 360))
        with log.open("a", encoding="utf-8") as handle:
            handle.write("2026-12-15T19:57:49 Pipeline run finished (ok)\n")
        self.assertIsNone(bg_ui.pipeline_row(log, now=now))  # nothing running
        self.assertIsNone(bg_ui.pipeline_row(Path(self.tmp.name) / "missing.log"))

    def test_rerank_and_judge_show_in_the_panel(self):
        now = time.time()
        bg_jobs.write(self.path, "youtube_rerank", {"state": "running", "job": "r", "started": now - 40,
                                                    "heartbeat": now, "line_at": now - 5,
                                                    "lines": ["Stage 2: asking gemini about 30 videos"]})
        bg_jobs.write(self.path, "youtube_judge", {"state": "running", "job": "j", "started": now - 90,
                                                   "heartbeat": now, "line_at": now - 10,
                                                   "lines": ["Asking gemini to grade 15 videos blind"]})
        labels = {row["label"]: row["step"] for row in bg_ui.job_rows(self.path, now=now)}
        self.assertEqual(labels, {"✨ Reranking YouTube with Gemini": "Stage 2: asking gemini about 30 videos",
                                  "⚖️ AI Judge audit": "Asking gemini to grade 15 videos blind"})
        self.assertEqual(set(bg_ui.LABELS), set(bg_jobs.JOBS))  # every job has a name in the panel

    def test_the_panel_draws(self):
        bg_jobs.write(self.path, "consolidate", {"state": "running", "job": "c", "started": time.time() - 70,
                                                 "heartbeat": time.time(), "lines": ["Asking Gemini…"]})
        at = AppTest.from_string(
            "import streamlit as st\nfrom pathlib import Path\nfrom trade_ideas.ui import bg_ui\n"
            "with st.sidebar:\n    bg_ui.activity(Path(st.session_state['db']))\n", default_timeout=30)
        at.session_state["db"] = str(self.path)
        with patch.object(bg_ui, "pipeline_row", return_value=None):
            at.run()
        text = " ".join(c.value for c in at.sidebar.caption)
        self.assertIn("Background jobs", text)
        self.assertIn("🧭 Consolidating with Gemini · 1 min", text)
        self.assertIn("Asking Gemini…", text)
        self.assertIn("🟢 last update", text)


if __name__ == "__main__":
    unittest.main()
