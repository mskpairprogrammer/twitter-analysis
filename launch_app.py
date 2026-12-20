"""Standalone desktop-app launcher for the X Trading Tips / Stocktwits app (app.py).

Starts Streamlit silently in the background (if not already running), opens it in
a chromeless Chrome/Edge app window (--app=...), and stops Streamlit cleanly when
the app window is closed. Run with `.venv\\Scripts\\pythonw.exe launch_app.py`
for a zero-console launch (or create a shortcut with `scripts\install_shortcut.ps1`).
"""

from __future__ import annotations

import argparse
import ctypes
import json
import threading
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

from trade_ideas.core import settings

PROJECT_DIR = settings.ROOT
LOG_DIR = PROJECT_DIR / "logs"
DASHBOARD_LOG = LOG_DIR / "dashboard.log"
APP_PROFILE_DIR = LOG_DIR / "app_window_profile"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8501
MAX_LOG_BYTES = 5 * 1024 * 1024
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _rotate_log(path: Path, max_bytes: int = MAX_LOG_BYTES) -> None:
    try:
        if path.exists() and path.stat().st_size >= max_bytes:
            path.replace(path.with_name(f"{path.name}.1"))
    except OSError:
        pass


def _tail(path: Path, lines: int = 20) -> str:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    return "\n".join(text.splitlines()[-lines:])


def server_healthy(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT, timeout: float = 1.0) -> bool:
    """Return True if Streamlit's health endpoint is responding."""
    url = f"http://{host}:{port}/_stcore/health"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            return response.status == 200
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


HANDOFF_S = 3.0  # a browser process that exits within this handed its window to an already-running browser
BUSY_WAIT_S = 60.0  # a running server that's busy with a long page can take this long to answer


def port_in_use(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT) -> bool:
    """Something is listening on the port (a server that may just be too busy to answer the health check)."""
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(1.0)
        return probe.connect_ex((host, port)) == 0


def wait_for_busy_server(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT,
                         timeout_s: float = BUSY_WAIT_S) -> bool:
    """The port is taken: wait for that server (usually this app's, busy) to answer instead of starting a second
    one, which can't get the port. True once it answers, False if it went away (start a fresh one); raises a
    plain message if it never answers."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if server_healthy(host, port, timeout=5.0):
            return True
        if not port_in_use(host, port):
            return False
        time.sleep(1.0)
    raise RuntimeError(
        f"The app's server is already running on port {port} but hasn't answered for {int(timeout_s)} seconds; it "
        "may be busy with a long page. Wait a minute and open the app again. If this keeps happening, end the "
        "\"pythonw.exe\" process in Task Manager and open the app again."
    )


def wait_for_server(
    process: subprocess.Popen,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    timeout_s: float = 30.0,
) -> None:
    """Block until Streamlit accepts connections or exits unexpectedly."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if process.poll() is not None:
            details = _tail(DASHBOARD_LOG)
            suffix = f"\n\nLog output:\n{details}" if details else ""
            raise RuntimeError(
                f"Streamlit exited before starting (code {process.returncode}).{suffix}"
            )
        if server_healthy(host, port, timeout=0.5):
            return
        time.sleep(0.25)
    raise RuntimeError(f"Timed out waiting for Streamlit on http://{host}:{port}.")


def find_app_browser() -> Path | None:
    """Find installed Google Chrome or Microsoft Edge for --app window mode."""
    candidates: list[Path] = []
    if os.name == "nt":
        for env_var in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA"):
            base = os.getenv(env_var)
            if base:
                candidates.append(Path(base) / "Google" / "Chrome" / "Application" / "chrome.exe")
                candidates.append(Path(base) / "Microsoft" / "Edge" / "Application" / "msedge.exe")
    for name in ("chrome", "google-chrome", "msedge", "chromium"):
        found = shutil.which(name)
        if found:
            candidates.append(Path(found))
    for path in candidates:
        if path.is_file():
            return path
    return None


def start_streamlit(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT) -> subprocess.Popen:
    """Launch Streamlit hidden in the background, logging to logs/dashboard.log."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    _rotate_log(DASHBOARD_LOG)
    command = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(PROJECT_DIR / "app.py"),
        "--server.address",
        host,
        "--server.port",
        str(port),
        "--server.headless",
        "true",
    ]
    with DASHBOARD_LOG.open("ab") as log:
        return subprocess.Popen(
            command,
            cwd=PROJECT_DIR,
            stdout=log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            creationflags=_NO_WINDOW,
        )


def stop_process(process: subprocess.Popen) -> None:
    """Terminate a Streamlit server process cleanly."""
    if process.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/PID", str(process.pid), "/T", "/F"],
            capture_output=True,
            timeout=15,
            creationflags=_NO_WINDOW,
        )
    else:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()


def prefer_maximized(profile_dir: Path | None = None) -> bool:
    """Mark the app window's remembered placement as maximized.

    Chrome/Edge reopen an --app window at its saved size, which overrides --start-maximized; this flips
    the saved "maximized" flag in the profile's Preferences. Returns True when the file was changed.
    """
    path = (profile_dir or APP_PROFILE_DIR) / "Default" / "Preferences"
    try:
        prefs = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    changed = False

    def walk(node: object) -> None:
        nonlocal changed
        if isinstance(node, dict):
            if node.get("maximized") is False:
                node["maximized"] = True
                changed = True
            for value in node.values():
                walk(value)

    walk(prefs.get("browser", {}).get("app_window_placement"))
    if changed:
        try:
            temporary = path.with_suffix(".tmp")
            temporary.write_text(json.dumps(prefs, separators=(",", ":")), encoding="utf-8")
            temporary.replace(path)
        except OSError:
            return False
    return changed


def maximize_window_of(pid: int, timeout_s: float = 20.0) -> bool:
    """Windows only: maximize the first visible top-level window of `pid` once it appears."""
    if os.name != "nt":
        return False
    user32 = ctypes.windll.user32
    found: list[int] = []
    callback_type = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)

    def check(hwnd, _param):
        owner = ctypes.c_ulong()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(owner))
        if owner.value == pid and user32.IsWindowVisible(hwnd) and user32.GetWindowTextLengthW(hwnd) > 0:
            found.append(hwnd)
            return False
        return True

    callback = callback_type(check)
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        found.clear()
        user32.EnumWindows(callback, 0)
        if found:
            if not user32.IsZoomed(found[0]):
                user32.ShowWindow(found[0], 3)  # SW_MAXIMIZE
            return True
        time.sleep(0.25)
    return False


def browser_profile(browser: Path, choice: str | None = None) -> str | None:
    """The browser profile folder the app window opens in, or None for the app's own separate profile.

    `choice` ([app_window] chrome_profile): "last_used" reads the browser's Local State; "separate" gives None;
    anything else is taken as a profile folder name. Unknown browser or unreadable state: None."""
    choice = (choice if choice is not None else str(settings.app_window()["chrome_profile"])).strip()
    if not choice or choice.lower() == "separate":
        return None
    name = browser.name.lower()
    vendor = ("Google", "Chrome") if "chrome" in name else ("Microsoft", "Edge") if "edge" in name else None
    if vendor is None:
        return None
    data = Path(os.environ.get("LOCALAPPDATA", "")) / vendor[0] / vendor[1] / "User Data"
    try:
        profiles = json.loads((data / "Local State").read_text(encoding="utf-8")).get("profile") or {}
    except (OSError, ValueError):
        return None
    known = profiles.get("info_cache") or {}
    if choice.lower() == "last_used":
        last = profiles.get("last_used") or "Default"
        return last if last in known or not known else None
    return choice if choice in known else None


def maximize_window_titled(markers: tuple[str, ...], timeout_s: float = 20.0, settle_s: float = 4.0) -> bool:
    """Windows only: maximize the first visible window whose title contains one of `markers` (the app window
    inside your running browser belongs to that browser's process, so it can't be found by the launched pid).

    After maximizing it keeps watching for `settle_s`: the browser may restore the window's saved size just after
    it appears, so it's maximized again if that happens."""
    if os.name != "nt":
        return False
    user32 = ctypes.windll.user32
    found: list[int] = []
    callback_type = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)

    def check(hwnd, _param):
        length = user32.GetWindowTextLengthW(hwnd)
        if length and user32.IsWindowVisible(hwnd):
            buffer = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, buffer, length + 1)
            if any(marker in buffer.value for marker in markers):
                found.append(hwnd)
                return False
        return True

    callback = callback_type(check)
    deadline = time.monotonic() + timeout_s
    settled_at = None
    while time.monotonic() < deadline:
        found.clear()
        user32.EnumWindows(callback, 0)
        if found:
            if not user32.IsZoomed(found[0]):
                user32.ShowWindow(found[0], 3)  # SW_MAXIMIZE
            settled_at = settled_at or time.monotonic()
            if time.monotonic() - settled_at >= settle_s:
                return True
        time.sleep(0.25)
    return settled_at is not None


def launch(
    *,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    keep_running: bool = False,
    browser_path: Path | None = None,
) -> int:
    """Start the dashboard (if needed) and open it in a standalone browser app window."""
    url = f"http://{host}:{port}"
    server: subprocess.Popen | None = None
    # A server already on the port is this app's, maybe busy with a long page: wait for it rather than start a
    # second one, which would fail with "Port 8501 is not available".
    if not server_healthy(host, port, timeout=5.0) and not (port_in_use(host, port) and wait_for_busy_server(host, port)):
        server = start_streamlit(host, port)
        try:
            wait_for_server(server, host, port)
        except BaseException:
            stop_process(server)
            raise

    browser = browser_path or find_app_browser()
    if browser is None:
        webbrowser.open(url)
        return 0

    # In your own signed-in profile the window joins your running browser, so links open as tabs there, signed in.
    # Otherwise a dedicated profile dir (never x_browser_profile!) runs the app as an independent window that
    # exits cleanly when closed.
    profile = browser_profile(browser)
    if profile is None:
        APP_PROFILE_DIR.mkdir(parents=True, exist_ok=True)
        prefer_maximized()
        where = [f"--user-data-dir={APP_PROFILE_DIR}", "--new-window"]
    else:
        where = [f"--profile-directory={profile}"]  # your own Preferences are never edited
    popen_kwargs: dict[str, object] = {
        "cwd": PROJECT_DIR,
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
    }
    if os.name == "nt":
        # Always force a visible window even when launched from a hidden parent (pythonw / background task).
        startupinfo = subprocess.STARTUPINFO()
        startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        startupinfo.wShowWindow = 3  # SW_SHOWMAXIMIZED: the app always opens full screen (maximized)
        popen_kwargs["startupinfo"] = startupinfo
    app_proc = subprocess.Popen(
        [
            str(browser),
            f"--app={url}",
            *where,
            "--start-maximized",
            "--no-first-run",
            "--no-default-browser-check",
        ],
        **popen_kwargs,
    )
    # Belt and braces: if the browser still restores a smaller saved size, maximize the window it opens.
    if profile is None:
        threading.Thread(target=maximize_window_of, args=(app_proc.pid,), daemon=True).start()
    # If Chrome/Edge exits almost at once, it handed the window to a browser that was already running (your own
    # profile's, or one already using APP_PROFILE_DIR): the window lives on there, so Streamlit must stay up.
    # Checked before maximize_window_titled, which takes 4+ seconds and made every hand-off look like a close.
    owns_server = server is not None and not keep_running
    handed_off = False
    if owns_server:
        try:
            app_proc.wait(timeout=HANDOFF_S)
            handed_off = True
        except subprocess.TimeoutExpired:
            pass
    if profile is not None:
        # Not a background thread: the browser hands the window to your running session and this launcher exits
        # within a second, which would kill a daemon thread before the window even appears.
        maximize_window_titled(("Trading Tips", f"{host}:{port}"))
    if owns_server and not handed_off:
        try:
            app_proc.wait()  # the app window is this browser process: stop Streamlit when it closes
        finally:
            stop_process(server)
    return 0


def _show_error(message: str) -> None:
    if os.name == "nt" and sys.stderr is None:
        ctypes.windll.user32.MessageBoxW(0, message, "X Trading Tips", 0x10)
    else:
        print(f"Error: {message}", file=sys.stderr)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=DEFAULT_HOST, help=f"Bind address (default: {DEFAULT_HOST})")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"Port (default: {DEFAULT_PORT})")
    parser.add_argument(
        "--keep-running",
        action="store_true",
        help="Leave Streamlit running in the background after closing the app window",
    )
    args = parser.parse_args()
    try:
        return launch(host=args.host, port=args.port, keep_running=args.keep_running)
    except (RuntimeError, OSError) as exc:
        _show_error(str(exc))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
