"""Upcoming earnings dates, from Nasdaq's public earnings calendar, cached per day in SQLite.

One request covers every company reporting on a date, so checking the next two weeks costs at most
~10 requests, made once a day. Failures never raise into callers: an unknown date simply means
"no earnings known", and the day is retried later.
"""

from __future__ import annotations

import time
from contextlib import closing
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Callable

from trade_ideas.core import medallion

_URL = "https://api.nasdaq.com/api/calendar/earnings"
_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
}
_FRESH_SECONDS = 12 * 3600
_SCHEMA = """
CREATE TABLE IF NOT EXISTS earnings_calendar (
    day    TEXT NOT NULL,
    symbol TEXT NOT NULL,
    timing TEXT,               -- before open / after close / unknown, as Nasdaq states it
    PRIMARY KEY (day, symbol)
);
CREATE TABLE IF NOT EXISTS earnings_fetches (
    day        TEXT PRIMARY KEY,
    fetched_at REAL NOT NULL,
    status     TEXT NOT NULL
);
"""


def ensure_schema(database) -> None:
    present = database.execute(
        "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name IN ('earnings_calendar','earnings_fetches')"
    ).fetchone()[0]
    if present == 2:
        return
    database.executescript(_SCHEMA)
    database.commit()


def fetch_day(day: str, timeout: float = 8.0) -> list[tuple[str, str | None]]:
    """``[(symbol, timing)]`` reporting on `day`; raises RuntimeError on any failure."""
    import requests

    try:
        response = requests.get(_URL, params={"date": day}, headers=_HEADERS, timeout=timeout)
    except requests.RequestException as error:
        raise RuntimeError(f"network error: {error}") from error
    if response.status_code != 200:
        raise RuntimeError(f"HTTP {response.status_code}")
    try:
        rows = ((response.json() or {}).get("data") or {}).get("rows") or []
    except ValueError as error:
        raise RuntimeError(f"invalid response: {error}") from error
    out = []
    for row in rows:
        symbol = str(row.get("symbol") or "").strip().upper()
        if symbol:
            out.append((symbol, (row.get("time") or "").replace("time-", "").replace("-", " ") or None))
    return out


def _trading_days(start: date, days: int) -> list[str]:
    return [(start + timedelta(d)).isoformat() for d in range(days + 1) if (start + timedelta(d)).weekday() < 5]


def refresh(
    path: Path, start: date | None = None, days: int = 14, *,
    fetch: Callable[[str], list[tuple[str, str | None]]] = fetch_day, now: float | None = None,
) -> dict[str, Any]:
    """Fetch the calendar for weekdays in ``[start, start + days]`` that aren't cached recently."""
    start = start or date.today()
    now = time.time() if now is None else now
    wanted = _trading_days(start, days)
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        known = {d: (t, s) for d, t, s in db.execute("SELECT day, fetched_at, status FROM earnings_fetches")}
    summary: dict[str, Any] = {"fetched": 0, "failed": {}}
    for day in wanted:
        fetched_at, _ = known.get(day, (float("-inf"), ""))  # never fetched: always due
        if now - fetched_at < _FRESH_SECONDS:
            continue
        try:
            rows = fetch(day)
        except Exception as error:  # noqa: BLE001 - never block callers
            summary["failed"][day] = str(error)
            with closing(medallion.connect(path)) as db:
                db.execute("INSERT OR REPLACE INTO earnings_fetches VALUES (?,?,?)", (day, now, "error"))
                db.commit()
            continue
        with closing(medallion.connect(path)) as db:
            db.execute("DELETE FROM earnings_calendar WHERE day=?", (day,))
            db.executemany("INSERT OR REPLACE INTO earnings_calendar VALUES (?,?,?)", [(day, s, t) for s, t in rows])
            db.execute("INSERT OR REPLACE INTO earnings_fetches VALUES (?,?,?)", (day, now, "ok"))
            db.commit()
        summary["fetched"] += 1
    return summary


def upcoming(path: Path, symbols, start: date | None = None, days: int = 14) -> dict[str, str]:
    """``{symbol: first earnings day}`` within the window, from the cache only."""
    start = start or date.today()
    wanted = sorted({str(s).strip().upper() for s in symbols if s})
    if not wanted:
        return {}
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        rows = db.execute(
            f"SELECT symbol, MIN(day) FROM earnings_calendar WHERE day BETWEEN ? AND ? "
            f"AND symbol IN ({','.join('?' for _ in wanted)}) GROUP BY symbol",
            (start.isoformat(), (start + timedelta(days)).isoformat(), *wanted),
        ).fetchall()
    return {symbol: day for symbol, day in rows}


def fetched_ok(path: Path, start: date, end: date) -> set[str]:
    """Days in ``[start, end]`` whose calendar was fetched successfully at least once."""
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        return {row[0] for row in db.execute(
            "SELECT day FROM earnings_fetches WHERE status='ok' AND day BETWEEN ? AND ?",
            (start.isoformat(), end.isoformat()),
        )}


def backfill(
    path: Path, start: date, end: date, *, max_days: int = 30,
    fetch: Callable[[str], list[tuple[str, str | None]]] = fetch_day, now: float | None = None,
) -> dict[str, Any]:
    """Fetch past weekdays in ``[start, end]`` that were never fetched successfully, newest first.

    Unlike `refresh`, a past day that was fetched once is never fetched again (a past calendar doesn't
    change), so this costs nothing once the window is filled. At most `max_days` requests per call, and it
    stops after three failures in a row (the site is down or blocking: try again on the next run).
    """
    now = time.time() if now is None else now
    have = fetched_ok(path, start, end)
    missing = [d for d in reversed(_trading_days(start, (end - start).days)) if d not in have]
    summary: dict[str, Any] = {"fetched": 0, "failed": {}, "missing": len(missing)}
    streak = 0
    for day in missing[:max(0, int(max_days))]:
        try:
            rows = fetch(day)
        except Exception as error:  # noqa: BLE001 - never block callers
            summary["failed"][day] = str(error)
            streak += 1
            if streak >= 3:
                break
            continue
        streak = 0
        with closing(medallion.connect(path)) as db:
            ensure_schema(db)
            db.execute("DELETE FROM earnings_calendar WHERE day=?", (day,))
            db.executemany("INSERT OR REPLACE INTO earnings_calendar VALUES (?,?,?)", [(day, s, t) for s, t in rows])
            db.execute("INSERT OR REPLACE INTO earnings_fetches VALUES (?,?,?)", (day, now, "ok"))
            db.commit()
        summary["fetched"] += 1
    summary["missing"] -= summary["fetched"]
    return summary
