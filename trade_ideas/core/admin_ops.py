"""Operations behind the dashboard's Admin page: ad hoc runs and the Windows schedule."""

from __future__ import annotations

import ctypes
import json
import os
import re
import sqlite3
import subprocess
import sys
from contextlib import closing, contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlsplit

from trade_ideas.core import medallion
from trade_ideas.core import settings

PROJECT_DIR = settings.ROOT
LOG_DIR = PROJECT_DIR / "logs"
LOCK_FILE = LOG_DIR / "adhoc.lock"
SCHEDULE_SCRIPT = PROJECT_DIR / "scripts" / "scripts\schedule_task.ps1"
STALE_AFTER = timedelta(minutes=settings.get("adhoc.stale_run_minutes"))
MAX_POSTS = 5000  # upper bounds accepted by the Admin forms
MAX_SCROLLS = 2000
WEEKDAYS_MASK = 62  # Monday..Friday in the Task Scheduler bitmask
WEEKEND_MASK = 65  # Sunday + Saturday
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_STILL_ACTIVE = 259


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


def _process_created(pid: int) -> int | None:
    """Windows process creation timestamp (100ns FILETIME) to guard against PID reuse."""
    if os.name != "nt" or pid <= 0:
        return None
    kernel32 = ctypes.windll.kernel32
    handle = kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        return None
    try:
        created = ctypes.c_ulonglong()
        other = ctypes.c_ulonglong()
        if not kernel32.GetProcessTimes(
            handle, ctypes.byref(created), ctypes.byref(other), ctypes.byref(other), ctypes.byref(other)
        ):
            return None
        return int(created.value)
    finally:
        kernel32.CloseHandle(handle)


def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return False
        try:
            code = ctypes.c_ulong()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return False
            return code.value == _STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def active_lock() -> dict | None:
    """Lock metadata for the ad hoc run in progress, clearing stale or recycled-PID locks."""
    try:
        lock = json.loads(LOCK_FILE.read_text(encoding="utf-8"))
        started = datetime.fromisoformat(lock["started_at"])
        pid = int(lock["pid"])
    except (OSError, ValueError, KeyError):
        return None
    if datetime.now(timezone.utc) - started > STALE_AFTER or not pid_alive(pid):
        LOCK_FILE.unlink(missing_ok=True)
        return None
    expected_created = lock.get("process_created")
    if expected_created is not None and os.name == "nt":
        actual_created = _process_created(pid)
        if actual_created is not None and actual_created != expected_created:
            LOCK_FILE.unlink(missing_ok=True)
            return None
    return lock


def active_pid() -> int | None:
    """PID of the ad hoc run in progress, clearing stale lock files."""
    lock = active_lock()
    return int(lock["pid"]) if lock is not None else None


@contextmanager
def _scraper_profile_lock():
    """Acquire the shared scraper profile lock non-blockingly (same lock as x_trade_scraper)."""
    path = LOG_DIR / "scraper.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+b")
    locked = False
    try:
        if os.name == "nt":
            import msvcrt

            if handle.tell() == 0:
                handle.write(b"0")
                handle.flush()
            handle.seek(0)
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RuntimeError("A run is in progress. Stop it or wait for it to finish before purging.") from exc
        else:
            import fcntl

            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise RuntimeError("A run is in progress. Stop it or wait for it to finish before purging.") from exc
        locked = True
        yield
    finally:
        if locked:
            try:
                if os.name == "nt":
                    import msvcrt

                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
        handle.close()


def launch_scrape(
    max_posts: int, max_scrolls: int, target_url: str = "", headless: bool | None = None, *, older: bool = False,
) -> tuple[int, Path]:
    """Start a detached scrape; `headless` defaults to config.toml [adhoc]."""
    validate_scrape_options(max_posts, max_scrolls, target_url)
    with closing(medallion.connect(db_path())) as database:
        medallion.init_schema(database)
        if _run_in_progress(database):
            raise RuntimeError("A run is already in progress.")
    if headless is None:
        headless = settings.get("adhoc.headless")

    command = [
        sys.executable, "-u", "-m", "trade_ideas.x.x_trade_scraper",
        "--max-posts", str(max_posts), "--max-scrolls", str(max_scrolls),
    ]
    if target_url:
        command += ["--target-url", target_url]
    command.append("--headless" if headless else "--no-headless")
    if older:
        command.append("--older")

    LOG_DIR.mkdir(exist_ok=True)
    log_path = LOG_DIR / f"adhoc_{datetime.now():%Y%m%d_%H%M%S}.log"
    flags = _NO_WINDOW | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    with log_path.open("ab") as log:
        process = subprocess.Popen(
            command,
            cwd=PROJECT_DIR,
            env={**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"},
            stdout=log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            creationflags=flags,
        )
    lock_payload: dict[str, object] = {
        "pid": process.pid,
        "started_at": medallion.utc_now(),
        "log": log_path.name,
        "max_posts": max_posts,
        "max_scrolls": max_scrolls,
    }
    created = _process_created(process.pid)
    if created is not None:
        lock_payload["process_created"] = created
    tmp_lock = LOCK_FILE.with_suffix(".tmp")
    tmp_lock.write_text(json.dumps(lock_payload), encoding="utf-8")
    tmp_lock.replace(LOCK_FILE)
    return process.pid, log_path


def active_limits(lock: dict | None = None) -> str | None:
    """'N posts / M scrolls' for the ad hoc run in progress, if known."""
    data = lock if lock is not None else active_lock()
    if data is None:
        return None
    try:
        return f"max {data['max_posts']} posts / {data['max_scrolls']} scrolls"
    except KeyError:
        return None


def stop_run() -> bool:
    pid = active_pid()
    if pid is None:
        return False
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/PID", str(pid), "/T", "/F"],
            capture_output=True,
            timeout=15,
            creationflags=_NO_WINDOW,
        )
    else:
        os.kill(pid, 15)
    LOCK_FILE.unlink(missing_ok=True)
    with closing(medallion.connect(db_path())) as database:
        medallion.init_schema(database)
        database.execute(
            "UPDATE runs SET status = 'cancelled', finished_at = ?, error = 'stopped from admin page' "
            "WHERE run_id = (SELECT MAX(run_id) FROM runs WHERE status = 'running')",
            (medallion.utc_now(),),
        )
        database.commit()
    return True


def reap_stale_runs(path: Path | None = None) -> int:
    """Mark orphaned 'running' rows older than STALE_AFTER as error so the UI never stays stuck."""
    if active_pid() is not None:
        return 0
    cutoff = (datetime.now(timezone.utc) - STALE_AFTER).isoformat(timespec="seconds")
    with closing(medallion.connect(path or db_path())) as database:
        medallion.init_schema(database)
        stale = database.execute(
            "SELECT COUNT(*) FROM runs WHERE status = 'running' AND started_at < ?", (cutoff,)
        ).fetchone()[0]
        if not stale:
            return 0
        cursor = database.execute(
            "UPDATE runs SET status = 'error', finished_at = ?, error = 'run timed out or exited unexpectedly' "
            "WHERE status = 'running' AND started_at < ?",
            (medallion.utc_now(), cutoff),
        )
        database.commit()
        return cursor.rowcount


def clear_stale_run(path: Path | None = None) -> bool:
    """Clear orphaned 'running' rows manually after verifying no scraper process holds the profile lock."""
    if active_pid() is not None:
        raise RuntimeError("An ad hoc run is still active; use Stop run instead.")
    try:
        lock_ctx = _scraper_profile_lock()
        lock_ctx.__enter__()
    except RuntimeError as exc:
        raise RuntimeError("A scraper process is still actively running.") from exc
    try:
        with closing(medallion.connect(path or db_path())) as database:
            medallion.init_schema(database)
            cursor = database.execute(
                "UPDATE runs SET status = 'cancelled', finished_at = ?, "
                "error = 'cleared stale run from admin page' "
                "WHERE status = 'running'",
                (medallion.utc_now(),),
            )
            database.commit()
            return cursor.rowcount > 0
    finally:
        lock_ctx.__exit__(None, None, None)


def _run_in_progress(database: sqlite3.Connection) -> bool:
    """True if an ad hoc run is alive or any run row (e.g. a scheduled one) is still fresh."""
    if active_pid() is not None:
        return True
    cutoff = (datetime.now(timezone.utc) - STALE_AFTER).isoformat(timespec="seconds")
    return database.execute(
        "SELECT 1 FROM runs WHERE status = 'running' AND started_at >= ? LIMIT 1", (cutoff,)
    ).fetchone() is not None


def _unique_backup_path(target: Path) -> Path:
    stamp = f"{datetime.now():%Y%m%d-%H%M%S}"
    candidate = target.with_name(f"{target.name}.bak-{stamp}")
    counter = 1
    while candidate.exists():
        candidate = target.with_name(f"{target.name}.bak-{stamp}-{counter}")
        counter += 1
    return candidate


def purge_data(clear_runs: bool = True, path: Path | None = None) -> dict:
    """Empty bronze, silver and the seen-post list so the next run is a fresh load.

    The gold layer is made of views over those tables, so it empties too. A copy of
    the database is saved next to it first. With `clear_runs`, the run log (and so
    the Admin counters) restarts from zero as well. Refuses while a run is active.
    """
    target = path or db_path()
    with _scraper_profile_lock(), closing(medallion.connect(target)) as database:
        medallion.init_schema(database)
        if _run_in_progress(database):
            raise RuntimeError("A run is in progress. Stop it or wait for it to finish before purging.")
        tables = ["bronze_tweets", "silver_tips", "seen_tweets"] + (["runs"] if clear_runs else [])
        removed = {t: database.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in tables}
        backup = _unique_backup_path(target)
        with closing(medallion.connect(backup)) as copy:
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


def tail(path: Path, lines: int = 40, max_bytes: int = 65536) -> str:
    try:
        with path.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(0, size - max_bytes))
            raw = handle.read()
    except OSError:
        return ""
    text = raw.decode("utf-8", errors="replace")
    return "\n".join(text.splitlines()[-lines:])


# Per-run counts. Finished runs record their own totals; a run that is still in
# progress, was cancelled, or crashed has none, so they are derived from the rows
# captured inside the run's time window (strictly before the next run's start when
# finished_at is NULL, so boundary timestamps are never double-counted).
_RUN_COUNTS_SQL = """
SELECT
    r.run_id,
    r.status,
    COALESCE(r.posts_captured, (
        SELECT COUNT(*) FROM bronze_tweets b
        WHERE b.scraped_at >= r.started_at
          AND (
              (r.finished_at IS NOT NULL AND b.scraped_at <= r.finished_at)
              OR (
                  r.finished_at IS NULL
                  AND b.scraped_at < COALESCE(
                      (SELECT MIN(n.started_at) FROM runs n WHERE n.run_id > r.run_id),
                      '9999'
                  )
              )
          )
    )) AS posts,
    COALESCE(r.tips_found, (
        SELECT COUNT(*) FROM silver_tips s
        WHERE s.is_trading_tip = 1 AND s.processed_at >= r.started_at
          AND (
              (r.finished_at IS NOT NULL AND s.processed_at <= r.finished_at)
              OR (
                  r.finished_at IS NULL
                  AND s.processed_at < COALESCE(
                      (SELECT MIN(n.started_at) FROM runs n WHERE n.run_id > r.run_id),
                      '9999'
                  )
              )
          )
    )) AS tips
FROM runs r
ORDER BY r.run_id
"""


def run_counters(path: Path | None = None) -> dict:
    """Cumulative runs / posts retrieved / tips made, plus the latest run's share.

    The latest run counts live while it is in progress, so the totals tick up as
    posts arrive and settle on the final numbers when it finishes.
    """
    with closing(medallion.connect(path or db_path())) as database:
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
    args_text = data.get("arguments", "")
    posts = re.search(r"--max-posts (\d+)", args_text)
    scrolls = re.search(r"--max-scrolls (\d+)", args_text)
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
        "headless": bool(re.search(r"(?:^|\s)--headless(?:\s|$)", args_text)),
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


# ------------------------------------------------------- Stocktwits auto-sync schedule

STOCKTWITS_SCHEDULE_SCRIPT = PROJECT_DIR / "scripts" / "scripts\schedule_stocktwits.ps1"
MIN_INTERVAL_MINUTES = 5
MAX_INTERVAL_MINUTES = 1440


def stocktwits_task_name() -> str:
    name = str(settings.stocktwits()["auto_task_name"])
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError("The Stocktwits task name may only contain letters, digits, '_' and '-'")
    return name


def _interval_minutes(text: str | None) -> int | None:
    """Parse a Task Scheduler repetition interval such as 'PT30M' or 'PT1H30M' into minutes."""
    match = re.fullmatch(r"P(?:(\d+)D)?T?(?:(\d+)H)?(?:(\d+)M)?", text or "")
    if not match or not any(match.groups()):
        return None
    days, hours, minutes = (int(part or 0) for part in match.groups())
    return days * 1440 + hours * 60 + minutes


def _get_interval_schedule(name: str) -> dict:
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
    interval = [string]$task.Triggers[0].Repetition.Interval
}} | ConvertTo-Json -Compress
"""
    data = json.loads(_powershell("-Command", script))
    if not data.get("exists"):
        return {"exists": False}
    return {
        "exists": True,
        "enabled": data["enabled"],
        "state": data["state"],
        "next_run": data["next_run"],
        "last_run": data["last_run"],
        "last_result": data["last_result"],
        "interval_minutes": _interval_minutes(data.get("interval")),
    }


def _save_interval_schedule(name: str, script: Path, interval_minutes: int) -> None:
    if not MIN_INTERVAL_MINUTES <= interval_minutes <= MAX_INTERVAL_MINUTES:
        raise ValueError(f"Interval must be between {MIN_INTERVAL_MINUTES} and {MAX_INTERVAL_MINUTES} minutes.")
    existing = _get_interval_schedule(name)
    was_disabled = existing["exists"] and not existing["enabled"]
    _powershell("-File", str(script), "-IntervalMinutes", str(interval_minutes), "-TaskName", name)
    if was_disabled:
        _set_task_enabled(name, False)


def _set_task_enabled(name: str, enabled: bool) -> None:
    verb = "Enable" if enabled else "Disable"
    _powershell("-Command", f"{verb}-ScheduledTask -TaskName '{name}' | Out-Null")


def get_stocktwits_schedule() -> dict:
    return _get_interval_schedule(stocktwits_task_name())


def save_stocktwits_schedule(interval_minutes: int) -> None:
    _save_interval_schedule(stocktwits_task_name(), STOCKTWITS_SCHEDULE_SCRIPT, interval_minutes)


def set_stocktwits_schedule_enabled(enabled: bool) -> None:
    _set_task_enabled(stocktwits_task_name(), enabled)


def delete_stocktwits_schedule() -> None:
    _powershell("-File", str(STOCKTWITS_SCHEDULE_SCRIPT), "-Unregister", "-TaskName", stocktwits_task_name())


# ------------------------------------------------------- full pipeline schedule

PIPELINE_SCHEDULE_SCRIPT = PROJECT_DIR / "scripts" / "scripts\schedule_pipeline.ps1"


def pipeline_task_name() -> str:
    name = str(settings.pipeline()["task_name"])
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError("The pipeline task name may only contain letters, digits, '_' and '-'")
    return name


def get_pipeline_schedule() -> dict:
    return _get_interval_schedule(pipeline_task_name())


def save_pipeline_schedule(interval_minutes: int) -> list[str]:
    """Register the pipeline task, then disable the separate X and Stocktwits tasks it replaces.

    Returns the names of the tasks that were disabled (they are kept, so they can be turned back on).
    """
    _save_interval_schedule(pipeline_task_name(), PIPELINE_SCHEDULE_SCRIPT, interval_minutes)
    return retire_separate_schedules()


def retire_separate_schedules() -> list[str]:
    disabled = []
    for name, lookup in ((task_name(), get_schedule), (stocktwits_task_name(), get_stocktwits_schedule)):
        info = lookup()
        if info.get("exists") and info.get("enabled"):
            _set_task_enabled(name, False)
            disabled.append(name)
    return disabled


def set_pipeline_schedule_enabled(enabled: bool) -> None:
    _set_task_enabled(pipeline_task_name(), enabled)


def delete_pipeline_schedule() -> None:
    _powershell("-File", str(PIPELINE_SCHEDULE_SCRIPT), "-Unregister", "-TaskName", pipeline_task_name())
