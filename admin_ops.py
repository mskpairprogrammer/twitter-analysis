"""Operations behind the dashboard's Admin page: ad hoc runs and the Windows schedule."""

from __future__ import annotations

import json
import os
import re
import sqlite3
import subprocess
import sys
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlsplit

import medallion
import settings

PROJECT_DIR = settings.ROOT
LOG_DIR = PROJECT_DIR / "logs"
LOCK_FILE = LOG_DIR / "adhoc.lock"
SCHEDULE_SCRIPT = PROJECT_DIR / "schedule_task.ps1"
STALE_AFTER = timedelta(minutes=settings.get("adhoc.stale_run_minutes"))
MAX_POSTS = 5000  # upper bounds accepted by the Admin forms
MAX_SCROLLS = 2000
WEEKDAYS_MASK = 62  # Monday..Friday in the Task Scheduler bitmask
WEEKEND_MASK = 65  # Sunday + Saturday
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def db_path() -> Path:
    return settings.database_path()


def task_name() -> str:
    name = settings.task_name()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError("The scheduled task name may only contain letters, digits, '_' and '-'")
    return name


# ---------------------------------------------------------------- input checks


def validate_scrape_options(max_posts: int, max_scrolls: int, target_url: str = "") -> None:
    if not 1 <= max_posts <= MAX_POSTS:
        raise ValueError(f"Max new posts must be between 1 and {MAX_POSTS:,}.")
    if not 0 <= max_scrolls <= MAX_SCROLLS:
        raise ValueError(f"Max scrolls must be between 0 and {MAX_SCROLLS:,}.")
    if target_url:
        parts = urlsplit(target_url)
        if parts.scheme != "https" or parts.hostname not in ("x.com", "www.x.com"):
            raise ValueError("Feed URL must be an HTTPS URL on x.com.")


def parse_times(text: str) -> list[str]:
    """Parse '7:00, 11:30' into sorted, de-duplicated 'HH:MM' strings."""
    times = set()
    for item in re.split(r"[,\s]+", text.strip()):
        if not item:
            continue
        match = re.fullmatch(r"(\d{1,2}):(\d{2})", item)
        if not match or int(match.group(1)) > 23 or int(match.group(2)) > 59:
            raise ValueError(f"'{item}' is not a valid 24-hour time (use HH:MM).")
        times.add(f"{int(match.group(1)):02d}:{match.group(2)}")
    return sorted(times)


# --------------------------------------------------------------- ad hoc runs


def pid_alive(pid: int) -> bool:
    if os.name == "nt":
        output = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/NH", "/FO", "CSV"],
            capture_output=True,
            text=True,
            creationflags=_NO_WINDOW,
        ).stdout
        return f'"{pid}"' in output
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def active_pid() -> int | None:
    """PID of the ad hoc run in progress, clearing stale lock files."""
    try:
        lock = json.loads(LOCK_FILE.read_text(encoding="utf-8"))
        started = datetime.fromisoformat(lock["started_at"])
        pid = int(lock["pid"])
    except (OSError, ValueError, KeyError):
        return None
    if datetime.now(timezone.utc) - started > STALE_AFTER or not pid_alive(pid):
        LOCK_FILE.unlink(missing_ok=True)
        return None
    return pid


def launch_scrape(
    max_posts: int, max_scrolls: int, target_url: str = "", headless: bool | None = None
) -> tuple[int, Path]:
    """Start a detached scrape; `headless` defaults to config.toml [adhoc]."""
    validate_scrape_options(max_posts, max_scrolls, target_url)
    if active_pid() is not None:
        raise RuntimeError("A run is already in progress.")
    if headless is None:
        headless = settings.get("adhoc.headless")

    command = [
        sys.executable, "-u", "x_trade_scraper.py",
        "--max-posts", str(max_posts), "--max-scrolls", str(max_scrolls),
    ]
    if target_url:
        command += ["--target-url", target_url]
    command.append("--headless" if headless else "--no-headless")

    LOG_DIR.mkdir(exist_ok=True)
    log_path = LOG_DIR / f"adhoc_{datetime.now():%Y%m%d_%H%M%S}.log"
    flags = _NO_WINDOW | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    with log_path.open("ab") as log:
        process = subprocess.Popen(
            command,
            cwd=PROJECT_DIR,
            stdout=log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            creationflags=flags,
        )
    LOCK_FILE.write_text(
        json.dumps({
            "pid": process.pid,
            "started_at": medallion.utc_now(),
            "log": log_path.name,
            "max_posts": max_posts,
            "max_scrolls": max_scrolls,
        }),
        encoding="utf-8",
    )
    return process.pid, log_path


def active_limits() -> str | None:
    """'N posts / M scrolls' for the ad hoc run in progress, if known."""
    if active_pid() is None:
        return None
    try:
        lock = json.loads(LOCK_FILE.read_text(encoding="utf-8"))
        return f"max {lock['max_posts']} posts / {lock['max_scrolls']} scrolls"
    except (OSError, ValueError, KeyError):
        return None


def stop_run() -> bool:
    pid = active_pid()
    if pid is None:
        return False
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, creationflags=_NO_WINDOW)
    else:
        os.kill(pid, 15)
    LOCK_FILE.unlink(missing_ok=True)
    with closing(sqlite3.connect(db_path())) as database:
        medallion.init_schema(database)
        database.execute(
            "UPDATE runs SET status = 'cancelled', finished_at = ?, error = 'stopped from admin page' "
            "WHERE status = 'running'",
            (medallion.utc_now(),),
        )
        database.commit()
    return True


def _run_in_progress(database: sqlite3.Connection) -> bool:
    """True if an ad hoc run is alive or any run row (e.g. a scheduled one) is still fresh."""
    if active_pid() is not None:
        return True
    cutoff = (datetime.now(timezone.utc) - STALE_AFTER).isoformat(timespec="seconds")
    return database.execute(
        "SELECT 1 FROM runs WHERE status = 'running' AND started_at >= ? LIMIT 1", (cutoff,)
    ).fetchone() is not None


def purge_data(clear_runs: bool = True, path: Path | None = None) -> dict:
    """Empty bronze, silver and the seen-post list so the next run is a fresh load.

    The gold layer is made of views over those tables, so it empties too. A copy of
    the database is saved next to it first. With `clear_runs`, the run log (and so
    the Admin counters) restarts from zero as well. Refuses while a run is active.
    """
    target = path or db_path()
    with closing(sqlite3.connect(target)) as database:
        medallion.init_schema(database)
        if _run_in_progress(database):
            raise RuntimeError("A run is in progress. Stop it or wait for it to finish before purging.")
        tables = ["bronze_tweets", "silver_tips", "seen_tweets"] + (["runs"] if clear_runs else [])
        removed = {t: database.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in tables}
        backup = target.with_name(f"{target.name}.bak-{datetime.now():%Y%m%d-%H%M%S}")
        with closing(sqlite3.connect(backup)) as copy:
            database.backup(copy)
        with database:
            for table in tables:
                database.execute(f"DELETE FROM {table}")
            if clear_runs:
                database.execute("DELETE FROM sqlite_sequence WHERE name = 'runs'")
        database.execute("VACUUM")
    return {"removed": removed, "backup": backup}


def latest_log() -> Path | None:
    logs = sorted(LOG_DIR.glob("adhoc_*.log")) if LOG_DIR.exists() else []
    return logs[-1] if logs else None


def tail(path: Path, lines: int = 40) -> str:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    return "\n".join(text.splitlines()[-lines:])


# Per-run counts. Finished runs record their own totals; a run that is still in
# progress, was cancelled, or crashed has none, so they are derived from the rows
# captured inside the run's time window (up to the next run's start).
_RUN_COUNTS_SQL = """
SELECT
    r.run_id,
    r.status,
    COALESCE(r.posts_captured, (
        SELECT COUNT(*) FROM bronze_tweets b
        WHERE b.scraped_at >= r.started_at AND b.scraped_at <= COALESCE(
            r.finished_at, (SELECT MIN(n.started_at) FROM runs n WHERE n.run_id > r.run_id), '9999')
    )) AS posts,
    COALESCE(r.tips_found, (
        SELECT COUNT(*) FROM silver_tips s
        WHERE s.is_trading_tip = 1 AND s.processed_at >= r.started_at AND s.processed_at <= COALESCE(
            r.finished_at, (SELECT MIN(n.started_at) FROM runs n WHERE n.run_id > r.run_id), '9999')
    )) AS tips
FROM runs r
ORDER BY r.run_id
"""


def run_counters(path: Path | None = None) -> dict:
    """Cumulative runs / posts retrieved / tips made, plus the latest run's share.

    The latest run counts live while it is in progress, so the totals tick up as
    posts arrive and settle on the final numbers when it finishes.
    """
    with closing(sqlite3.connect(path or db_path())) as database:
        medallion.init_schema(database)
        rows = database.execute(_RUN_COUNTS_SQL).fetchall()
    runs = [{"run_id": i, "status": status, "posts": posts, "tips": tips} for i, status, posts, tips in rows]
    last = runs[-1] if runs else None
    if last:
        last = {**last, "running": last["status"] == "running"}
    return {
        "runs": sum(run["status"] != "running" for run in runs),
        "posts": sum(run["posts"] for run in runs),
        "tips": sum(run["tips"] for run in runs),
        "last": last,
    }


# ------------------------------------------------------------------ schedule


def _powershell(*arguments: str) -> str:
    result = subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", *arguments],
        capture_output=True,
        text=True,
        timeout=60,
        creationflags=_NO_WINDOW,
    )
    if result.returncode != 0:
        raise RuntimeError((result.stderr or result.stdout).strip() or "PowerShell command failed")
    return result.stdout.strip()


def get_schedule() -> dict:
    name = task_name()
    script = f"""
$ErrorActionPreference = 'Stop'
$task = Get-ScheduledTask -TaskName '{name}' -ErrorAction SilentlyContinue
if (-not $task) {{ '{{"exists":false}}'; return }}
$info = Get-ScheduledTaskInfo -TaskName '{name}'
function Stamp($value) {{ if ($value -and $value.Year -gt 2000) {{ $value.ToString('s') }} else {{ $null }} }}
[pscustomobject]@{{
    exists = $true
    enabled = [bool]$task.Settings.Enabled
    state = [string]$task.State
    next_run = Stamp $info.NextRunTime
    last_run = Stamp $info.LastRunTime
    last_result = [int64]$info.LastTaskResult
    triggers = @($task.Triggers | ForEach-Object {{
        [pscustomobject]@{{ time = ([datetime]$_.StartBoundary).ToString('HH:mm'); days = [int]$_.DaysOfWeek }}
    }})
    arguments = [string]$task.Actions[0].Arguments
}} | ConvertTo-Json -Compress -Depth 4
"""
    data = json.loads(_powershell("-Command", script))
    if not data.get("exists"):
        return {"exists": False}

    weekday, weekend = set(), set()
    for trigger in data.get("triggers", []):
        if trigger["days"] == WEEKDAYS_MASK:
            weekday.add(trigger["time"])
        elif trigger["days"] == WEEKEND_MASK:
            weekend.add(trigger["time"])
    posts = re.search(r"--max-posts (\d+)", data.get("arguments", ""))
    scrolls = re.search(r"--max-scrolls (\d+)", data.get("arguments", ""))
    return {
        "exists": True,
        "enabled": data["enabled"],
        "state": data["state"],
        "next_run": data["next_run"],
        "last_run": data["last_run"],
        "last_result": data["last_result"],
        "weekday_times": sorted(weekday),
        "weekend_times": sorted(weekend),
        "max_posts": int(posts.group(1)) if posts else None,
        "max_scrolls": int(scrolls.group(1)) if scrolls else None,
        "headless": "--headless" in data.get("arguments", ""),
    }


def save_schedule(
    weekday_times: list[str],
    weekend_times: list[str],
    max_posts: int,
    max_scrolls: int,
    headless: bool | None = None,
) -> None:
    validate_scrape_options(max_posts, max_scrolls)
    if headless is None:
        headless = settings.get("schedule.headless")
    if not weekday_times and not weekend_times:
        raise ValueError("Add at least one run time.")
    was_disabled = False
    existing = get_schedule()
    if existing["exists"]:
        was_disabled = not existing["enabled"]
    _powershell(
        "-File", str(SCHEDULE_SCRIPT),
        "-WeekdayTimes", ",".join(weekday_times),
        "-WeekendTimes", ",".join(weekend_times),
        "-MaxPosts", str(max_posts),
        "-MaxScrolls", str(max_scrolls),
        "-TaskName", task_name(),
        "-Headless" if headless else "-Visible",
    )
    if was_disabled:
        set_schedule_enabled(False)


def set_schedule_enabled(enabled: bool) -> None:
    verb = "Enable" if enabled else "Disable"
    _powershell("-Command", f"{verb}-ScheduledTask -TaskName '{task_name()}' | Out-Null")


def delete_schedule() -> None:
    _powershell("-File", str(SCHEDULE_SCRIPT), "-Unregister", "-TaskName", task_name())
