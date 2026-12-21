"""Short interest per stock from Nasdaq's free quote API, cached in the database.

Exchanges publish short interest twice a month (settlement mid-month and month-end), so a symbol is fetched
again only after `FRESH_DAYS`, and one run fetches at most `max_per_run` symbols, the stalest first. The Setups
page reads the cache only: it never waits on the network.

`days_to_cover` is short interest / average daily volume: how many days of normal volume shorts would need to
buy back. A high and rising number is squeeze fuel; for a short idea it is a warning.
"""

from __future__ import annotations

import time
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

import pandas as pd
import requests

from trade_ideas.core import medallion

URL = "https://api.nasdaq.com/api/quote/{symbol}/short-interest"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
}
FRESH_DAYS = 3
_SCHEMA = """
CREATE TABLE IF NOT EXISTS short_interest (
    symbol         TEXT PRIMARY KEY,
    settlement     TEXT,               -- settlement date of the latest report (YYYY-MM-DD)
    interest       REAL,               -- shares sold short
    previous       REAL,               -- the report before it
    days_to_cover  REAL,
    fetched_at     TEXT NOT NULL       -- UTC; also set when Nasdaq has no data, so it isn't asked every run
);
"""


def ensure_schema(db) -> None:
    db.executescript(_SCHEMA)


def _number(text) -> float | None:
    try:
        return float(str(text).replace(",", ""))
    except (TypeError, ValueError):
        return None


def parse(payload: dict[str, Any]) -> dict[str, Any] | None:
    """The latest report and the one before it from a Nasdaq short-interest response."""
    rows = (((payload or {}).get("data") or {}).get("shortInterestTable") or {}).get("rows") or []
    if not rows:
        return None
    latest = rows[0]
    try:
        settlement = datetime.strptime(latest["settlementDate"], "%m/%d/%Y").strftime("%Y-%m-%d")
    except (KeyError, ValueError):
        return None
    return {"settlement": settlement, "interest": _number(latest.get("interest")),
            "previous": _number(rows[1].get("interest")) if len(rows) > 1 else None,
            "days_to_cover": _number(latest.get("daysToCover"))}


def fetch(symbol: str, timeout: float = 20) -> dict[str, Any] | None:
    response = requests.get(URL.format(symbol=symbol), params={"assetClass": "stocks"}, headers=HEADERS,
                            timeout=timeout)
    response.raise_for_status()
    return parse(response.json())


def refresh(path: Path, symbols: list[str], *, max_per_run: int = 60, now: datetime | None = None,
            get: Callable[[str], dict[str, Any] | None] = fetch, pause: float = 0.3) -> dict[str, Any]:
    """Fetch the symbols not fetched in `FRESH_DAYS`, stalest first, at most `max_per_run`."""
    now = now or datetime.now(timezone.utc)
    cutoff = (now - timedelta(days=FRESH_DAYS)).isoformat(timespec="seconds")
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        known = dict(db.execute("SELECT symbol, fetched_at FROM short_interest").fetchall())
    due = sorted((s for s in set(symbols) if known.get(s, "") < cutoff), key=lambda s: known.get(s, ""))
    out: dict[str, Any] = {"fetched": 0, "empty": 0, "failed": {}, "left": max(0, len(due) - max_per_run)}
    for i, symbol in enumerate(due[:max_per_run]):
        if i and pause:
            time.sleep(pause)
        try:
            found = get(symbol)
        except Exception as error:  # noqa: BLE001 - one symbol never stops the rest
            out["failed"][symbol] = str(error)[:120]
            continue
        found = found or {}
        with closing(medallion.connect(path)) as db:
            ensure_schema(db)
            db.execute("INSERT OR REPLACE INTO short_interest VALUES (?, ?, ?, ?, ?, ?)",
                       (symbol, found.get("settlement"), found.get("interest"), found.get("previous"),
                        found.get("days_to_cover"), now.isoformat(timespec="seconds")))
            db.commit()
        out["fetched" if found else "empty"] += 1
    return out


def load(path: Path, symbols: list[str] | None = None) -> pd.DataFrame:
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        frame = pd.read_sql_query("SELECT * FROM short_interest WHERE interest IS NOT NULL", db)
    return frame[frame["symbol"].isin(symbols)] if symbols is not None else frame


def _shares(value: float) -> str:
    for size, unit in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if value >= size:
            return f"{value / size:.1f}{unit}"
    return f"{value:.0f}"


def describe(row) -> str:
    """'202.2M short · 4.1 days to cover · +0.6% vs prior (Nov 30)'."""
    if row is None or row.get("interest") is None or pd.isna(row.get("interest")):
        return ""
    parts = [f"{_shares(float(row['interest']))} short"]
    if row.get("days_to_cover") is not None and not pd.isna(row["days_to_cover"]):
        parts.append(f"{float(row['days_to_cover']):.1f} days to cover")
    previous = row.get("previous")
    if previous and not pd.isna(previous):
        parts.append(f"{(float(row['interest']) / float(previous) - 1) * 100:+.1f}% vs prior")
    when = pd.Timestamp(row["settlement"]).strftime("%b %d") if row.get("settlement") else ""
    return " · ".join(parts) + (f" ({when})" if when else "")
