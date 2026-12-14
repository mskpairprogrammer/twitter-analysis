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
    if not server_healthy(host, port):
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

    # Dedicated profile dir (never x_browser_profile!) ensures Chrome/Edge runs as an
    # independent app window that exits cleanly when closed instead of handing off to an
    # already-open browser session.
    APP_PROFILE_DIR.mkdir(parents=True, exist_ok=True)
    prefer_maximized()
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
    launched_at = time.monotonic()
    app_proc = subprocess.Popen(
        [
            str(browser),
            f"--app={url}",
            f"--user-data-dir={APP_PROFILE_DIR}",
            "--new-window",
            "--start-maximized",
            "--no-first-run",
            "--no-default-browser-check",
        ],
        **popen_kwargs,
    )
    # Belt and braces: if the browser still restores a smaller saved size, maximize the window it opens.
    threading.Thread(target=maximize_window_of, args=(app_proc.pid,), daemon=True).start()
    if server is not None and not keep_running:
        handed_off = False
        try:
            app_proc.wait()
            # If Chrome/Edge exits almost immediately, it handed the window off to an
            # already-open browser process using APP_PROFILE_DIR; keep Streamlit alive.
            handed_off = (time.monotonic() - launched_at) < 3.0
        finally:
            if not handed_off:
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
