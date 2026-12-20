import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import launch_app


class LauncherTests(unittest.TestCase):
    _real_browser_profile = staticmethod(launch_app.browser_profile)

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        root = Path(self.directory.name)
        patches = [
            patch.object(launch_app, "LOG_DIR", root / "logs"),
            patch.object(launch_app, "DASHBOARD_LOG", root / "logs" / "dashboard.log"),
            patch.object(launch_app, "APP_PROFILE_DIR", root / "logs" / "app_window_profile"),
            patch.object(launch_app, "maximize_window_of"),
            patch.object(launch_app, "maximize_window_titled"),
            patch.object(launch_app, "browser_profile", return_value=None),  # the separate profile, unless a test says
            patch.object(launch_app, "port_in_use", return_value=False),  # never the real app's port 8501
        ]
        for item in patches:
            item.start()
            self.addCleanup(item.stop)
        self.addCleanup(self.directory.cleanup)

    def test_launch_starts_streamlit_opens_app_window_and_stops_on_close(self):
        server = Mock(pid=111)
        server.poll.return_value = None
        browser_proc = Mock(pid=222)
        browser = Path("C:/Program Files/Google/Chrome/Application/chrome.exe")

        with patch.object(launch_app, "server_healthy", return_value=False), patch.object(
            launch_app, "start_streamlit", return_value=server
        ) as start_st, patch.object(launch_app, "wait_for_server"), patch.object(
            launch_app, "stop_process"
        ) as stop_st, patch.object(
            launch_app.subprocess, "Popen", return_value=browser_proc
        ) as popen:
            browser_proc.wait.side_effect = [launch_app.subprocess.TimeoutExpired("chrome", 3.0), 0]  # stays open
            rc = launch_app.launch(port=8502, browser_path=browser)

        self.assertEqual(rc, 0)
        start_st.assert_called_once_with("127.0.0.1", 8502)
        cmd = popen.call_args.args[0]
        self.assertEqual(cmd[0], str(browser))
        self.assertIn("--app=http://127.0.0.1:8502", cmd)
        self.assertIn(f"--user-data-dir={launch_app.APP_PROFILE_DIR}", cmd)
        self.assertIn("--start-maximized", cmd)
        if launch_app.os.name == "nt":
            self.assertEqual(popen.call_args.kwargs["startupinfo"].wShowWindow, 3)
        self.assertEqual(browser_proc.wait.call_count, 2)  # the hand-off check, then until the window closes
        stop_st.assert_called_once_with(server)

    def test_launch_maximizes_the_opened_window(self):
        browser_proc = Mock(pid=222)
        with patch.object(launch_app, "server_healthy", return_value=True), \
                patch.object(launch_app.subprocess, "Popen", return_value=browser_proc):
            launch_app.launch(browser_path=Path("chrome.exe"))
        for _ in range(100):  # the maximize runs on a background thread
            if launch_app.maximize_window_of.called:
                break
            launch_app.time.sleep(0.01)
        launch_app.maximize_window_of.assert_called_once_with(222)

    def test_launch_in_your_own_profile_joins_your_browser(self):
        browser_proc = Mock(pid=333)
        launch_app.browser_profile.return_value = "Default"
        with patch.object(launch_app, "server_healthy", return_value=True), \
                patch.object(launch_app, "prefer_maximized") as prefer, \
                patch.object(launch_app.subprocess, "Popen", return_value=browser_proc) as popen:
            launch_app.launch(browser_path=Path("chrome.exe"))
        cmd = popen.call_args.args[0]
        self.assertIn("--profile-directory=Default", cmd)
        self.assertFalse(any(part.startswith("--user-data-dir") for part in cmd))
        prefer.assert_not_called()  # your own Preferences are left alone
        # Done before launch() returns: the launcher exits right after a hand-off, killing any background thread.
        launch_app.maximize_window_titled.assert_called_once_with(("Trading Tips", "127.0.0.1:8501"))
        launch_app.maximize_window_of.assert_not_called()

    def test_browser_profile_reads_the_last_used_profile(self):
        root = Path(self.directory.name)
        data = root / "Google" / "Chrome" / "User Data"
        data.mkdir(parents=True)
        (data / "Local State").write_text(json.dumps({"profile": {
            "last_used": "Profile 5", "info_cache": {"Default": {}, "Profile 5": {}}}}), encoding="utf-8")
        chrome = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
        func = type(self)._real_browser_profile  # the real function, not setUp's patch
        with patch.dict(launch_app.os.environ, {"LOCALAPPDATA": str(root)}):
            self.assertEqual(func(chrome, "last_used"), "Profile 5")
            self.assertEqual(func(chrome, "Default"), "Default")
            self.assertIsNone(func(chrome, "Profile 9"))  # not a real profile: the separate one
            self.assertIsNone(func(chrome, "separate"))
            self.assertIsNone(func(Path("firefox.exe"), "last_used"))
        with patch.dict(launch_app.os.environ, {"LOCALAPPDATA": str(root / "nowhere")}):
            self.assertIsNone(func(chrome, "last_used"))

    def test_prefer_maximized_flips_the_saved_window_placement(self):
        prefs = launch_app.APP_PROFILE_DIR / "Default" / "Preferences"
        self.assertFalse(launch_app.prefer_maximized())  # no profile yet
        prefs.parent.mkdir(parents=True)
        placement = {"127": {"0": {"1_/": {"maximized": False, "left": 10, "right": 1060}}}}
        prefs.write_text(json.dumps({"browser": {"app_window_placement": placement}, "other": {"maximized": False}}),
                         encoding="utf-8")
        self.assertTrue(launch_app.prefer_maximized())
        saved = json.loads(prefs.read_text(encoding="utf-8"))
        self.assertTrue(saved["browser"]["app_window_placement"]["127"]["0"]["1_/"]["maximized"])
        self.assertEqual(saved["browser"]["app_window_placement"]["127"]["0"]["1_/"]["right"], 1060)
        self.assertFalse(saved["other"]["maximized"])  # only the app window placement is touched
        self.assertFalse(launch_app.prefer_maximized())  # already maximized: nothing to change

    def test_launch_keeps_server_alive_on_fast_browser_handoff(self):
        server = Mock(pid=111)
        server.poll.return_value = None
        browser_proc = Mock(pid=222)
        browser = Path("C:/Program Files/Google/Chrome/Application/chrome.exe")

        with patch.object(launch_app, "server_healthy", return_value=False), patch.object(
            launch_app, "start_streamlit", return_value=server
        ), patch.object(launch_app, "wait_for_server"), patch.object(
            launch_app, "stop_process"
        ) as stop_st, patch.object(
            launch_app.subprocess, "Popen", return_value=browser_proc
        ):
            rc = launch_app.launch(browser_path=browser)  # wait() returns at once: handed off

        self.assertEqual(rc, 0)
        browser_proc.wait.assert_called_once_with(timeout=launch_app.HANDOFF_S)
        stop_st.assert_not_called()

    def test_launch_in_your_own_profile_keeps_server_alive_while_maximizing_slowly(self):
        # The bug: maximizing the window in your running browser takes 4+ seconds, and the hand-off was timed after
        # it, so every launch with chrome_profile = "last_used" stopped the server right after opening the window.
        server = Mock(pid=111)
        server.poll.return_value = None
        browser_proc = Mock(pid=222)
        launch_app.browser_profile.return_value = "Default"
        order = []
        browser_proc.wait.side_effect = lambda **kw: order.append("handoff check")
        launch_app.maximize_window_titled.side_effect = lambda *a, **kw: order.append("maximize")
        with patch.object(launch_app, "server_healthy", return_value=False), \
                patch.object(launch_app, "start_streamlit", return_value=server), \
                patch.object(launch_app, "wait_for_server"), \
                patch.object(launch_app, "stop_process") as stop_st, \
                patch.object(launch_app.subprocess, "Popen", return_value=browser_proc):
            launch_app.launch(browser_path=Path("chrome.exe"))
        self.assertEqual(order, ["handoff check", "maximize"])
        stop_st.assert_not_called()

    def test_launch_reuses_existing_server_without_stopping_it(self):
        browser_proc = Mock(pid=222)
        browser = Path("C:/Program Files/Google/Chrome/Application/chrome.exe")

        with patch.object(launch_app, "server_healthy", return_value=True), patch.object(
            launch_app, "start_streamlit"
        ) as start_st, patch.object(launch_app, "stop_process") as stop_st, patch.object(
            launch_app.subprocess, "Popen", return_value=browser_proc
        ):
            rc = launch_app.launch(browser_path=browser)

        self.assertEqual(rc, 0)
        start_st.assert_not_called()
        browser_proc.wait.assert_not_called()
        stop_st.assert_not_called()

    def test_a_busy_server_on_the_port_is_waited_for_not_started_again(self):
        browser_proc = Mock(pid=222)
        with patch.object(launch_app, "server_healthy", side_effect=[False, False, True]), \
                patch.object(launch_app, "port_in_use", return_value=True), \
                patch.object(launch_app, "start_streamlit") as start_st, \
                patch.object(launch_app.time, "sleep"), \
                patch.object(launch_app.subprocess, "Popen", return_value=browser_proc):
            self.assertEqual(launch_app.launch(browser_path=Path("chrome.exe")), 0)
        start_st.assert_not_called()  # the old "Port 8501 is not available" failure

    def test_a_server_that_never_answers_gives_a_plain_message(self):
        clock = iter(range(0, 1000, 30))
        with patch.object(launch_app, "server_healthy", return_value=False), \
                patch.object(launch_app, "port_in_use", return_value=True), \
                patch.object(launch_app, "start_streamlit") as start_st, \
                patch.object(launch_app.time, "sleep"), \
                patch.object(launch_app.time, "monotonic", side_effect=lambda: next(clock)):
            with self.assertRaisesRegex(RuntimeError, "already running on port 8501 but hasn't answered"):
                launch_app.launch(browser_path=Path("chrome.exe"))
        start_st.assert_not_called()

    def test_keep_running_leaves_started_server_alive(self):
        server = Mock(pid=111)
        server.poll.return_value = None
        browser_proc = Mock(pid=222)
        browser = Path("C:/Program Files/Google/Chrome/Application/chrome.exe")

        with patch.object(launch_app, "server_healthy", side_effect=[False, True]), patch.object(
            launch_app, "start_streamlit", return_value=server
        ), patch.object(launch_app, "stop_process") as stop_st, patch.object(
            launch_app.subprocess, "Popen", return_value=browser_proc
        ):
            launch_app.launch(keep_running=True, browser_path=browser)

        browser_proc.wait.assert_not_called()
        stop_st.assert_not_called()

    def test_wait_for_server_raises_with_log_tail_when_streamlit_exits(self):
        launch_app.LOG_DIR.mkdir(parents=True, exist_ok=True)
        launch_app.DASHBOARD_LOG.write_text("line 1\nModuleNotFoundError: boom\n", encoding="utf-8")
        process = Mock(returncode=1)
        process.poll.return_value = 1
        with self.assertRaisesRegex(RuntimeError, "ModuleNotFoundError: boom"):
            launch_app.wait_for_server(process, timeout_s=1.0)

    def test_launch_falls_back_to_default_webbrowser_when_no_app_browser_found(self):
        with patch.object(launch_app, "server_healthy", return_value=True), patch.object(
            launch_app, "find_app_browser", return_value=None
        ), patch.object(launch_app.webbrowser, "open") as open_browser:
            rc = launch_app.launch(port=8505)

        self.assertEqual(rc, 0)
        open_browser.assert_called_once_with("http://127.0.0.1:8505")


if __name__ == "__main__":
    unittest.main()
