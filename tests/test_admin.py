import contextlib
import json
import os
import sqlite3
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import Mock, patch

import streamlit as st
from streamlit.testing.v1 import AppTest

from trade_ideas.core import admin_ops
from trade_ideas.core import medallion

WINDOWS_ONLY = unittest.skipUnless(os.name == "nt", "the schedule and its run defaults use Windows Task Scheduler")
ADMIN_PAGE = Path(__file__).resolve().parent.parent / "trade_ideas" / "pages" / "x" / "Admin.py"


class OpsTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        root = Path(self.directory.name)
        patches = [
            patch.object(admin_ops, "LOG_DIR", root / "logs"),
            patch.object(admin_ops, "LOCK_FILE", root / "logs" / "adhoc.lock"),
            patch.dict(os.environ, {"DB_PATH": str(root / "test.db")}),
        ]
        for item in patches:
            item.start()
            self.addCleanup(item.stop)
        self.addCleanup(self.directory.cleanup)

    def test_parse_times_normalizes_and_rejects_bad_input(self):
        self.assertEqual(admin_ops.parse_times("19:00, 7:05 11:30,7:05"), ["07:05", "11:30", "19:00"])
        self.assertEqual(admin_ops.parse_times("  "), [])
        for bad in ("25:00", "12:60", "noon", "7"):
            with self.assertRaises(ValueError):
                admin_ops.parse_times(bad)

    def test_scrape_options_are_validated(self):
        admin_ops.validate_scrape_options(100, 40, "https://x.com/i/lists/1")
        for args in ((0, 10, ""), (admin_ops.MAX_POSTS + 1, 10, ""), (10, -1, ""), (10, admin_ops.MAX_SCROLLS + 1, ""),
                     (10, 10, "http://x.com/home"), (10, 10, "https://evil.example/x.com")):
            with self.assertRaises(ValueError):
                admin_ops.validate_scrape_options(*args)

    def test_launch_builds_command_writes_lock_and_blocks_second_run(self):
        process = Mock(pid=4321)
        with patch.object(admin_ops.subprocess, "Popen", return_value=process) as popen:
            pid, log = admin_ops.launch_scrape(50, 12, "https://x.com/home", headless=True)
        command = popen.call_args.args[0]
        self.assertEqual(pid, 4321)
        self.assertEqual(
            command[2:],
            ["-m", "trade_ideas.x.x_trade_scraper", "--max-posts", "50", "--max-scrolls", "12",
             "--target-url", "https://x.com/home", "--headless"],
        )
        self.assertEqual(popen.call_args.kwargs["cwd"], admin_ops.PROJECT_DIR)
        self.assertEqual(popen.call_args.kwargs["env"]["PYTHONUTF8"], "1")
        self.assertEqual(popen.call_args.kwargs["env"]["PYTHONIOENCODING"], "utf-8")
        self.assertEqual(json.loads(admin_ops.LOCK_FILE.read_text())["pid"], 4321)
        self.assertTrue(log.parent.exists())

        with patch.object(admin_ops, "pid_alive", return_value=True):
            self.assertEqual(admin_ops.active_pid(), 4321)
            self.assertEqual(admin_ops.active_limits(), "max 50 posts / 12 scrolls")
            with self.assertRaisesRegex(RuntimeError, "already in progress"):
                admin_ops.launch_scrape(10, 10)

    def test_headless_mode_is_always_passed_explicitly(self):
        with patch.object(admin_ops.subprocess, "Popen", return_value=Mock(pid=1)) as popen:
            admin_ops.launch_scrape(5, 5, headless=False)
            self.assertIn("--no-headless", popen.call_args.args[0])
            admin_ops.LOCK_FILE.unlink()
            admin_ops.launch_scrape(5, 5)  # falls back to config.toml [adhoc].headless
            expected = "--headless" if admin_ops.settings.get("adhoc.headless") else "--no-headless"
            self.assertIn(expected, popen.call_args.args[0])

    def test_lock_is_cleared_when_process_ended_or_stale(self):
        admin_ops.LOG_DIR.mkdir()
        now = datetime.now(timezone.utc)
        for started, alive in ((now, False), (now - timedelta(hours=3), True)):
            admin_ops.LOCK_FILE.write_text(json.dumps({"pid": 1, "started_at": started.isoformat()}))
            with patch.object(admin_ops, "pid_alive", return_value=alive):
                self.assertIsNone(admin_ops.active_pid())
            self.assertFalse(admin_ops.LOCK_FILE.exists())

    def test_stop_run_cancels_running_rows(self):
        admin_ops.LOG_DIR.mkdir()
        admin_ops.LOCK_FILE.write_text(json.dumps({"pid": 99, "started_at": medallion.utc_now()}))
        with contextlib.closing(sqlite3.connect(admin_ops.db_path())) as db:
            medallion.init_schema(db)
            medallion.start_run(db, "feed", "m")
        with patch.object(admin_ops, "pid_alive", return_value=True), patch.object(
            admin_ops.subprocess, "run"
        ) as run, patch.object(admin_ops.os, "kill"):  # the fake PID 99 is not a real process
            self.assertTrue(admin_ops.stop_run())
        if os.name == "nt":
            self.assertEqual(run.call_args.args[0][0], "taskkill")
        with contextlib.closing(sqlite3.connect(admin_ops.db_path())) as db:
            self.assertEqual(db.execute("SELECT status FROM runs").fetchone(), ("cancelled",))
        self.assertFalse(admin_ops.LOCK_FILE.exists())
        self.assertFalse(admin_ops.stop_run())

    def test_get_schedule_classifies_triggers_and_reads_arguments(self):
        payload = {
            "exists": True, "enabled": True, "state": "Ready", "next_run": "2026-11-28T11:00:00",
            "last_run": None, "last_result": 0,
            "triggers": [
                {"time": "07:00", "days": 62}, {"time": "19:00", "days": 62}, {"time": "11:00", "days": 65},
            ],
            "arguments": "-m trade_ideas.x.x_trade_scraper --max-posts 80 --max-scrolls 25 --log-file logs\\scrape.log",
        }
        with patch.object(admin_ops, "_powershell", return_value=json.dumps(payload)):
            schedule = admin_ops.get_schedule()
        self.assertEqual(schedule["weekday_times"], ["07:00", "19:00"])
        self.assertEqual(schedule["weekend_times"], ["11:00"])
        self.assertEqual((schedule["max_posts"], schedule["max_scrolls"]), (80, 25))
        self.assertFalse(schedule["headless"])
        payload["arguments"] += " --headless"
        with patch.object(admin_ops, "_powershell", return_value=json.dumps(payload)):
            self.assertTrue(admin_ops.get_schedule()["headless"])
        payload["arguments"] = payload["arguments"].replace("--headless", "--no-headless")
        with patch.object(admin_ops, "_powershell", return_value=json.dumps(payload)):
            self.assertFalse(admin_ops.get_schedule()["headless"])
        with patch.object(admin_ops, "_powershell", return_value='{"exists":false}'):
            self.assertEqual(admin_ops.get_schedule(), {"exists": False})

    def test_save_schedule_passes_arguments_and_keeps_disabled_state(self):
        with patch.object(admin_ops, "get_schedule", return_value={"exists": True, "enabled": False}), patch.object(
            admin_ops, "_powershell"
        ) as shell:
            admin_ops.save_schedule(["07:00", "11:30"], [], 90, 30, headless=False)
        first = shell.call_args_list[0].args
        self.assertEqual(first[first.index("-WeekdayTimes") + 1], "07:00,11:30")
        self.assertEqual(first[first.index("-WeekendTimes") + 1], "")
        self.assertEqual(first[first.index("-MaxPosts") + 1], "90")
        self.assertIn("-Visible", first)
        self.assertIn("Disable-ScheduledTask", shell.call_args_list[1].args[1])

        with patch.object(admin_ops, "get_schedule", return_value={"exists": False}), patch.object(
            admin_ops, "_powershell"
        ) as shell:
            admin_ops.save_schedule(["07:00"], [], 90, 30)
        self.assertNotIn("-Visible", shell.call_args.args)
        self.assertIn("-Headless", shell.call_args.args)

        with patch.object(admin_ops, "_powershell") as shell, self.assertRaises(ValueError):
            admin_ops.save_schedule([], [], 90, 30)
        shell.assert_not_called()

    def test_task_name_is_restricted(self):
        with patch.dict(os.environ, {"SCHEDULE_TASK_NAME": "x'; calc; '"}):
            with self.assertRaises(ValueError):
                admin_ops.task_name()

    def test_run_counters_total_finished_runs_and_count_live_progress(self):
        path = admin_ops.db_path()
        with contextlib.closing(sqlite3.connect(path)) as db:
            medallion.init_schema(db)
            self.assertEqual(
                admin_ops.run_counters(), {"runs": 0, "posts": 0, "tips": 0, "last": None}
            )
            first = medallion.start_run(db, "feed", "m")
            medallion.finish_run(db, first, posts_captured=10, tips_found=4, status="ok")
            failed = medallion.start_run(db, "feed", "m")
            medallion.finish_run(db, failed, posts_captured=3, tips_found=1, status="error", error="x")

            # A run in progress: its counts come from rows captured since it started.
            live = medallion.start_run(db, "feed", "m")
            started = db.execute("SELECT started_at FROM runs WHERE run_id = ?", (live,)).fetchone()[0]
            for i, is_tip in enumerate((True, False, True)):
                medallion.write_bronze(
                    db, tweet_id=f"l{i}", author="@a", url="u", text="t", feed_url="f", scraped_at=started
                )
                medallion.write_silver(
                    db, tweet_id=f"l{i}", author="@a", url="u", text="t", is_trading_tip=is_tip, ticker="ABC",
                    sentiment="bullish", entry_or_level=None, thesis=None, model="m", processed_at=started,
                )
            # Older rows must not leak into the live run.
            medallion.write_bronze(
                db, tweet_id="old", author="@a", url="u", text="t", feed_url="f",
                scraped_at="2000-01-01T00:00:00+00:00",
            )

        counters = admin_ops.run_counters()
        self.assertEqual((counters["runs"], counters["posts"], counters["tips"]), (2, 16, 7))
        self.assertEqual(counters["last"], {"run_id": live, "status": "running", "posts": 3, "tips": 2, "running": True})

        with contextlib.closing(sqlite3.connect(path)) as db:
            medallion.finish_run(db, live, posts_captured=3, tips_found=2, status="ok")
        counters = admin_ops.run_counters()
        self.assertEqual((counters["runs"], counters["posts"], counters["tips"]), (3, 16, 7))
        self.assertFalse(counters["last"]["running"])

    def test_cancelled_run_counts_the_posts_it_captured_before_stopping(self):
        with contextlib.closing(sqlite3.connect(admin_ops.db_path())) as db:
            medallion.init_schema(db)
            run_id = medallion.start_run(db, "feed", "m")
            started = db.execute("SELECT started_at FROM runs").fetchone()[0]
            medallion.write_bronze(db, tweet_id="a", author="@a", url="u", text="t", feed_url="f", scraped_at=started)
            db.execute("UPDATE runs SET status = 'cancelled', finished_at = ?", (medallion.utc_now(),))
            db.commit()
            later = medallion.start_run(db, "feed", "m")  # a later run must not claim the earlier run's posts
            medallion.finish_run(db, later, posts_captured=0, tips_found=0, status="ok")
        counters = admin_ops.run_counters()
        self.assertEqual((counters["runs"], counters["posts"]), (2, 1))


    def test_purge_empties_data_layers_backs_up_and_can_keep_run_history(self):
        path = admin_ops.db_path()
        with contextlib.closing(sqlite3.connect(path)) as db:
            medallion.init_schema(db)
            run_id = medallion.start_run(db, "feed", "m")
            medallion.finish_run(db, run_id, posts_captured=1, tips_found=1, status="ok")
            medallion.write_bronze(db, tweet_id="a", author="@a", url="u", text="t", feed_url="f", scraped_at="2026-11-27")
            medallion.write_silver(
                db, tweet_id="a", author="@a", url="u", text="t", is_trading_tip=True, ticker="ABC",
                sentiment="bullish", entry_or_level=None, thesis=None, model="m", processed_at="2026-11-27",
            )
            db.execute("INSERT INTO seen_tweets (id) VALUES ('a')")
            db.commit()

        result = admin_ops.purge_data(clear_runs=False)
        self.assertEqual(result["removed"], {"bronze_tweets": 1, "silver_tips": 1, "seen_tweets": 1})
        with contextlib.closing(sqlite3.connect(result["backup"])) as backup:
            self.assertEqual(backup.execute("SELECT COUNT(*) FROM bronze_tweets").fetchone()[0], 1)
        with contextlib.closing(sqlite3.connect(path)) as db:
            for table in ("bronze_tweets", "silver_tips", "seen_tweets"):
                self.assertEqual(db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0], 0, table)
            self.assertEqual(db.execute("SELECT COUNT(*) FROM runs").fetchone()[0], 1)

        result = admin_ops.purge_data()
        self.assertEqual(result["removed"]["runs"], 1)
        with contextlib.closing(sqlite3.connect(path)) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM runs").fetchone()[0], 0)
            self.assertEqual(medallion.start_run(db, "feed", "m"), 1)  # run numbering restarts

    def test_purge_refuses_while_a_run_is_in_progress(self):
        with contextlib.closing(sqlite3.connect(admin_ops.db_path())) as db:
            medallion.init_schema(db)
            medallion.start_run(db, "feed", "m")  # scheduled runs show up only as a 'running' row
        with self.assertRaisesRegex(RuntimeError, "in progress"):
            admin_ops.purge_data()
        with contextlib.closing(sqlite3.connect(admin_ops.db_path())) as db:
            db.execute("UPDATE runs SET started_at = '2000-01-01T00:00:00+00:00'")  # crashed long ago
            db.commit()
        admin_ops.purge_data()

        with patch.object(admin_ops, "active_pid", return_value=99), self.assertRaisesRegex(RuntimeError, "in progress"):
            admin_ops.purge_data()

    def test_launch_blocks_when_scheduled_run_is_in_progress(self):
        with contextlib.closing(medallion.connect(admin_ops.db_path())) as db:
            medallion.init_schema(db)
            medallion.start_run(db, "feed", "m")
        with patch.object(admin_ops.subprocess, "Popen") as popen:
            with self.assertRaisesRegex(RuntimeError, "already in progress"):
                admin_ops.launch_scrape(10, 10)
        popen.assert_not_called()

    def test_lock_clears_when_windows_pid_creation_time_differs(self):
        admin_ops.LOG_DIR.mkdir()
        admin_ops.LOCK_FILE.write_text(
            json.dumps({"pid": 123, "started_at": medallion.utc_now(), "process_created": 111}),
            encoding="utf-8",
        )
        with patch.object(admin_ops, "pid_alive", return_value=True), patch.object(
            admin_ops, "_process_created", return_value=222
        ), patch.object(admin_ops.os, "name", "nt"):
            self.assertIsNone(admin_ops.active_pid())
        self.assertFalse(admin_ops.LOCK_FILE.exists())

    def test_stop_run_cancels_only_latest_running_row(self):
        admin_ops.LOG_DIR.mkdir()
        admin_ops.LOCK_FILE.write_text(json.dumps({"pid": 99, "started_at": medallion.utc_now()}))
        with contextlib.closing(medallion.connect(admin_ops.db_path())) as db:
            medallion.init_schema(db)
            old_id = medallion.start_run(db, "feed", "m")
            new_id = medallion.start_run(db, "feed", "m")
        with patch.object(admin_ops, "pid_alive", return_value=True), patch.object(
            admin_ops.subprocess, "run"
        ), patch.object(admin_ops.os, "kill"):
            self.assertTrue(admin_ops.stop_run())
        with contextlib.closing(medallion.connect(admin_ops.db_path())) as db:
            statuses = dict(db.execute("SELECT run_id, status FROM runs ORDER BY run_id").fetchall())
        self.assertEqual(statuses, {old_id: "running", new_id: "cancelled"})

    def test_crashed_run_does_not_double_count_next_runs_boundary_timestamp(self):
        with contextlib.closing(medallion.connect(admin_ops.db_path())) as db:
            medallion.init_schema(db)
            r1 = medallion.start_run(db, "feed", "m")
            db.execute("UPDATE runs SET started_at = '2026-11-28T10:00:00+00:00' WHERE run_id = ?", (r1,))
            r2 = medallion.start_run(db, "feed", "m")
            db.execute("UPDATE runs SET started_at = '2026-11-28T10:05:00+00:00' WHERE run_id = ?", (r2,))
            medallion.write_bronze(
                db, tweet_id="t2", author="@a", url="u", text="t", feed_url="f",
                scraped_at="2026-11-28T10:05:00+00:00",
            )
            medallion.finish_run(db, r2, posts_captured=1, tips_found=0, status="ok")
        counters = admin_ops.run_counters()
        self.assertEqual(counters["posts"], 1)

    def test_tail_reads_last_lines_of_large_file(self):
        admin_ops.LOG_DIR.mkdir()
        log = admin_ops.LOG_DIR / "big.log"
        log.write_text("\n".join(f"line-{i}" for i in range(5000)), encoding="utf-8")
        self.assertEqual(admin_ops.tail(log, lines=3, max_bytes=128), "line-4997\nline-4998\nline-4999")

    def test_purge_creates_unique_backups_within_same_second(self):
        first = admin_ops.purge_data()
        second = admin_ops.purge_data()
        self.assertNotEqual(first["backup"], second["backup"])
        self.assertTrue(first["backup"].exists())
        self.assertTrue(second["backup"].exists())

    def test_reap_stale_runs_marks_old_running_rows_as_error(self):
        with contextlib.closing(medallion.connect(admin_ops.db_path())) as db:
            medallion.init_schema(db)
            old_id = medallion.start_run(db, "feed", "m")
            db.execute("UPDATE runs SET started_at = '2000-01-01T00:00:00+00:00' WHERE run_id = ?", (old_id,))
            fresh_id = medallion.start_run(db, "feed", "m")
            db.commit()
        self.assertEqual(admin_ops.reap_stale_runs(), 1)
        with contextlib.closing(medallion.connect(admin_ops.db_path())) as db:
            statuses = dict(db.execute("SELECT run_id, status FROM runs ORDER BY run_id").fetchall())
        self.assertEqual(statuses, {old_id: "error", fresh_id: "running"})

    def test_clear_stale_run_clears_orphaned_run_and_refuses_when_locked(self):
        with contextlib.closing(medallion.connect(admin_ops.db_path())) as db:
            medallion.init_schema(db)
            medallion.start_run(db, "feed", "m")
        with admin_ops._scraper_profile_lock():
            with self.assertRaisesRegex(RuntimeError, "still actively running"):
                admin_ops.clear_stale_run()
        self.assertTrue(admin_ops.clear_stale_run())
        with contextlib.closing(medallion.connect(admin_ops.db_path())) as db:
            self.assertEqual(db.execute("SELECT status FROM runs").fetchone(), ("cancelled",))


class AdminPageTests(unittest.TestCase):
    SCHEDULE = {
        "exists": True, "enabled": True, "state": "Ready", "next_run": "2026-11-28T07:00:00",
        "last_run": None, "last_result": 0, "weekday_times": ["07:00"], "weekend_times": [],
        "max_posts": 100, "max_scrolls": 40, "headless": True,
    }

    def setUp(self):
        st.cache_data.clear()  # the page caches the schedule lookup between runs

    def run_page(self, env=None, schedule=None, interact=None):
        st.cache_data.clear()
        with tempfile.TemporaryDirectory() as directory:
            environment = {"DB_PATH": str(Path(directory) / "t.db"), "TARGET_URL": "", "ADMIN_PASSWORD": ""}
            environment.update(env or {})
            with patch.dict(os.environ, environment), patch.object(
                admin_ops, "get_schedule", return_value=schedule or self.SCHEDULE
            ), patch.object(admin_ops, "active_pid", return_value=None), patch.object(
                admin_ops, "LOG_DIR", Path(directory) / "logs"
            ):
                app = AppTest.from_file(str(ADMIN_PAGE), default_timeout=30).run()
                if interact:
                    interact(app)
                return app

    @staticmethod
    def button(app, text):
        return next(b for b in app.button if text in b.label)

    @staticmethod
    def metrics(app):
        return {metric.label: metric for metric in app.metric}

    @WINDOWS_ONLY
    def test_page_renders_with_and_without_a_schedule(self):
        app = self.run_page()
        self.assertFalse(app.exception, app.exception)
        self.assertEqual(len(app.tabs), 3)
        self.assertEqual(self.metrics(app)["Status"].value, "Enabled")
        app = self.run_page(schedule={"exists": False})
        self.assertFalse(app.exception, app.exception)
        self.assertNotIn("Status", self.metrics(app))

    def test_counters_show_totals_from_the_run_log(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "t.db"
            with contextlib.closing(sqlite3.connect(path)) as db:
                medallion.init_schema(db)
                for posts, tips in ((10, 4), (20, 5)):
                    run_id = medallion.start_run(db, "feed", "m")
                    medallion.finish_run(db, run_id, posts_captured=posts, tips_found=tips, status="ok")
            with patch.dict(os.environ, {"DB_PATH": str(path), "TARGET_URL": "", "ADMIN_PASSWORD": ""}), patch.object(
                admin_ops, "get_schedule", return_value=self.SCHEDULE
            ), patch.object(admin_ops, "active_pid", return_value=None), patch.object(
                admin_ops, "LOG_DIR", Path(directory) / "logs"
            ):
                app = AppTest.from_file(str(ADMIN_PAGE), default_timeout=30).run()
        self.assertFalse(app.exception, app.exception)
        metrics = self.metrics(app)
        self.assertEqual(metrics["Trips made"].value, "2")
        self.assertEqual(metrics["Posts retrieved"].value, "30")
        self.assertEqual(metrics["Posts retrieved"].delta, "+20 last run")
        self.assertEqual(metrics["Trading tips found"].value, "9")
        self.assertEqual(metrics["Trading tips found"].delta, "+5 last run")
        self.assertEqual(metrics["Tip rate"].value, "30%")

    @WINDOWS_ONLY
    def test_start_run_button_launches_with_form_values(self):
        def click(app):
            self.button(app, "Start run").click().run()

        with patch.object(admin_ops, "launch_scrape", return_value=(77, Path("logs/adhoc_x.log"))) as launch:
            app = self.run_page(interact=click)
        launch.assert_called_once_with(100, 40, "", True)
        self.assertFalse(app.exception, app.exception)
        self.assertTrue(any("PID 77" in item.value for item in app.success))
        self.assertTrue(any("PID 77" in item.value for item in app.toast))

    def test_banner_shows_run_state_at_the_top(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "t.db"
            with contextlib.closing(sqlite3.connect(path)) as db:
                medallion.init_schema(db)
                medallion.start_run(db, "feed", "m")
            env = {"DB_PATH": str(path), "TARGET_URL": "", "ADMIN_PASSWORD": ""}
            with patch.dict(os.environ, env), patch.object(admin_ops, "get_schedule", return_value=self.SCHEDULE), \
                    patch.object(admin_ops, "LOG_DIR", Path(directory) / "logs"):
                with patch.object(admin_ops, "active_pid", return_value=4321):
                    st.cache_data.clear()
                    running = AppTest.from_file(str(ADMIN_PAGE), default_timeout=30).run()
                with patch.object(admin_ops, "active_pid", return_value=4321), contextlib.closing(
                    sqlite3.connect(path)
                ) as db:
                    db.execute("DELETE FROM runs")
                    db.commit()
                    st.cache_data.clear()
                    starting = AppTest.from_file(str(ADMIN_PAGE), default_timeout=30).run()
        self.assertTrue(any("Run #1 in progress" in item.value and "PID 4321" in item.value for item in running.info))
        self.assertTrue(any("Stop run" in b.label for b in running.button))
        self.assertTrue(any("Run starting" in item.value for item in starting.info))

    def test_start_run_failure_is_shown(self):
        def click(app):
            self.button(app, "Start run").click().run()

        with patch.object(admin_ops, "launch_scrape", side_effect=RuntimeError("A run is already in progress.")):
            app = self.run_page(interact=click)
        self.assertTrue(any("already in progress" in item.value for item in app.error))
        self.assertTrue(any("already in progress" in item.value for item in app.toast))

    @WINDOWS_ONLY
    def test_purge_requires_typed_confirmation_then_purges_and_reloads(self):
        def purge(app, confirmation):
            app.text_input[-1].set_value(confirmation)
            self.button(app, "Purge tables").click().run()

        with patch.object(admin_ops, "purge_data") as purge_data, patch.object(
            admin_ops, "launch_scrape", return_value=(5, Path("logs/adhoc_x.log"))
        ) as launch:
            app = self.run_page(interact=lambda app: purge(app, "purge"))
            purge_data.assert_not_called()
            launch.assert_not_called()
            self.assertTrue(any("PURGE" in item.value for item in app.error))

            purge_data.return_value = {"removed": {"bronze_tweets": 3}, "backup": Path("t.db.bak-1")}
            app = self.run_page(interact=lambda app: purge(app, "PURGE"))
        purge_data.assert_called_once_with(True)
        launch.assert_called_once_with(100, 40, headless=True)
        self.assertFalse(app.exception, app.exception)
        self.assertTrue(any("bronze_tweets: 3" in item.value for item in app.success))

    def test_purge_failure_skips_the_reload(self):
        def purge(app):
            app.text_input[-1].set_value("PURGE")
            self.button(app, "Purge tables").click().run()

        with patch.object(admin_ops, "purge_data", side_effect=RuntimeError("A run is in progress.")), patch.object(
            admin_ops, "launch_scrape"
        ) as launch:
            app = self.run_page(interact=purge)
        launch.assert_not_called()
        self.assertTrue(any("in progress" in item.value for item in app.error))

    def test_password_gate_hides_controls_until_unlocked(self):
        locked = self.run_page(env={"ADMIN_PASSWORD": "secret"})
        self.assertEqual(len(locked.tabs), 0)

        def attempt(password):
            def interact(app):
                app.text_input[0].input(password)
                self.button(app, "Unlock").click().run()

            return interact

        wrong = self.run_page(env={"ADMIN_PASSWORD": "secret"}, interact=attempt("nope"))
        self.assertEqual(len(wrong.tabs), 0)
        self.assertTrue(wrong.error)
        right = self.run_page(env={"ADMIN_PASSWORD": "secret"}, interact=attempt("secret"))
        self.assertFalse(right.exception, right.exception)
        self.assertEqual(len(right.tabs), 3)

    @WINDOWS_ONLY
    def test_schedule_preserves_zero_max_scrolls_and_shows_saved_flash(self):
        schedule = {**self.SCHEDULE, "max_scrolls": 0, "last_run": None, "last_result": 267011}

        def save(app):
            self.button(app, "Save schedule").click().run()

        with patch.object(admin_ops, "save_schedule") as save_mock:
            app = self.run_page(schedule=schedule, interact=save)
        self.assertFalse(app.exception, app.exception)
        self.assertEqual(self.metrics(app)["Last result"].value, "—")
        save_mock.assert_called_once_with(["07:00"], [], 100, 0, True)
        self.assertTrue(any("Schedule saved." in item.value for item in app.success))

    def test_banner_offers_clear_stale_run_for_external_running_row(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "t.db"
            with contextlib.closing(medallion.connect(path)) as db:
                medallion.init_schema(db)
                medallion.start_run(db, "feed", "m")
            env = {"DB_PATH": str(path), "TARGET_URL": "", "ADMIN_PASSWORD": ""}
            with patch.dict(os.environ, env), patch.object(
                admin_ops, "get_schedule", return_value=self.SCHEDULE
            ), patch.object(admin_ops, "active_pid", return_value=None), patch.object(
                admin_ops, "LOG_DIR", Path(directory) / "logs"
            ):
                app = AppTest.from_file(str(ADMIN_PAGE), default_timeout=30).run()
                self.assertTrue(any("Clear stale run" in b.label for b in app.button))
                self.button(app, "Clear stale run").click().run()
                self.assertFalse(app.exception, app.exception)
                with contextlib.closing(medallion.connect(path)) as db:
                    self.assertEqual(db.execute("SELECT status FROM runs").fetchone(), ("cancelled",))


if __name__ == "__main__":
    unittest.main()


class ScheduleScriptPathTests(unittest.TestCase):
    def test_schedule_scripts_exist(self):
        # The Admin page runs these with powershell -File; a wrong path fails only when you click Save.
        for script in (admin_ops.SCHEDULE_SCRIPT, admin_ops.STOCKTWITS_SCHEDULE_SCRIPT,
                       admin_ops.PIPELINE_SCHEDULE_SCRIPT):
            self.assertTrue(script.is_file(), script)
