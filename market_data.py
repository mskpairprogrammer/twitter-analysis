"""Daily price bars (Yahoo Finance chart endpoint) cached in SQLite, plus simple technicals.

Bars are keyed by the symbol as it appears in posts (``BTC.X``, ``NQ_F``) and downloaded
under the matching Yahoo symbol. Network failures never raise into the UI: a failed symbol is
recorded and retried later, and everything else keeps working from the cache.
"""

from __future__ import annotations

import time
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import pandas as pd

import medallion
import settings

_SCHEMA = """
CREATE TABLE IF NOT EXISTS price_bars (
    symbol   TEXT NOT NULL,
    bar_date TEXT NOT NULL,
    open     REAL,
    high     REAL,
    low      REAL,
    close    REAL NOT NULL,
    volume   REAL,
    PRIMARY KEY (symbol, bar_date)
);
CREATE TABLE IF NOT EXISTS price_bar_fetches (
    symbol     TEXT PRIMARY KEY,
    fetched_at REAL NOT NULL,
    status     TEXT NOT NULL,
    last_price REAL,
    error      TEXT
);
"""
BAR_COLUMNS = ["symbol", "bar_date", "open", "high", "low", "close", "volume"]
_FAILED_RETRY_SECONDS = 3600
_YAHOO_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
_ALIASES = {"SPX": "^GSPC", "NDX": "^NDX", "VIX": "^VIX", "DJI": "^DJI", "RUT": "^RUT"}


class MarketDataError(RuntimeError):
    pass


def ensure_schema(database) -> None:
    exists = database.execute(
        "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name IN ('price_bars','price_bar_fetches')"
    ).fetchone()[0]
    if exists == 2:
        return
    database.executescript(_SCHEMA)
    database.commit()


def yahoo_symbol(symbol: str) -> str:
    """Map a social-media ticker to Yahoo's symbol (crypto ``.X``, futures ``_F``, indices, classes)."""
    clean = symbol.strip().lstrip("$#").upper()
    if clean in _ALIASES:
        return _ALIASES[clean]
    if clean.endswith(".X"):
        return f"{clean[:-2]}-USD"
    if clean.endswith("_F"):
        return f"{clean[:-2]}=F"
    return clean.replace(".", "-")


def parse_chart(payload: dict[str, Any]) -> tuple[pd.DataFrame, float | None]:
    """Turn Yahoo's chart JSON into a bars frame (date, OHLCV) and the latest quoted price."""
    chart = (payload or {}).get("chart") or {}
    if chart.get("error"):
        raise MarketDataError(str(chart["error"].get("description") or chart["error"]))
    results = chart.get("result") or []
    if not results:
        raise MarketDataError("no data returned")
    result = results[0]
    meta = result.get("meta") or {}
    stamps = result.get("timestamp") or []
    quote = ((result.get("indicators") or {}).get("quote") or [{}])[0]
    offset = int(meta.get("gmtoffset") or 0)
    rows = []
    for position, stamp in enumerate(stamps):
        def pick(name: str) -> float | None:
            values = quote.get(name) or []
            return values[position] if position < len(values) else None

        close = pick("close")
        if close is None or pd.isna(close):
            continue
        day = datetime.fromtimestamp(int(stamp) + offset, tz=timezone.utc).date().isoformat()
        rows.append((day, pick("open"), pick("high"), pick("low"), float(close), pick("volume")))
    frame = pd.DataFrame(rows, columns=["bar_date", "open", "high", "low", "close", "volume"])
    frame = frame.drop_duplicates("bar_date", keep="last").sort_values("bar_date").reset_index(drop=True)
    price = meta.get("regularMarketPrice")
    return frame, float(price) if price is not None else None


def fetch_bars(symbol: str, range_: str = "1y", timeout: float = 8.0) -> tuple[pd.DataFrame, float | None]:
    """Download daily bars for one symbol. Raises MarketDataError on any failure."""
    import requests

    try:
        response = requests.get(
            _YAHOO_URL.format(symbol=yahoo_symbol(symbol)),
            params={"range": range_, "interval": "1d", "includePrePost": "false"},
            headers={"User-Agent": "Mozilla/5.0 (x_trade_scraper)"},
            timeout=timeout,
        )
    except requests.RequestException as error:
        raise MarketDataError(f"network error: {error}") from error
    if response.status_code == 404:
        raise MarketDataError("symbol not found")
    if response.status_code != 200:
        raise MarketDataError(f"HTTP {response.status_code}")
    try:
        return parse_chart(response.json())
    except ValueError as error:
        raise MarketDataError(f"invalid response: {error}") from error


def normalize_symbols(symbols) -> list[str]:
    seen: list[str] = []
    for raw in [] if symbols is None else symbols:
        clean = str(raw or "").strip().lstrip("$#").upper()
        if clean and clean not in seen:
            seen.append(clean)
    return seen


def refresh(
    path: Path,
    symbols,
    *,
    stale_hours: float | None = None,
    max_symbols: int | None = None,
    fetch: Callable[..., tuple[pd.DataFrame, float | None]] = fetch_bars,
    now: float | None = None,
) -> dict[str, Any]:
    """Download bars for symbols whose cache is stale. Returns fetched/skipped/failed counts."""
    cfg = settings.edge()
    stale_seconds = float(cfg["stale_hours"] if stale_hours is None else stale_hours) * 3600
    cap = int(cfg["max_symbols_per_refresh"] if max_symbols is None else max_symbols)
    now = time.time() if now is None else now
    wanted = normalize_symbols(symbols)
    summary: dict[str, Any] = {"fetched": 0, "skipped": 0, "failed": {}, "deferred": 0}
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        known = {
            row[0]: (row[1], row[2])
            for row in db.execute("SELECT symbol, fetched_at, status FROM price_bar_fetches")
        }
        todo: list[str] = []
        for symbol in wanted:
            fetched_at, state = known.get(symbol, (0.0, "none"))
            age = now - fetched_at
            if (state == "ok" and age < stale_seconds) or (state == "error" and age < _FAILED_RETRY_SECONDS):
                summary["skipped"] += 1
            else:
                todo.append(symbol)
        summary["deferred"] = max(len(todo) - cap, 0)
        for symbol in todo[:cap]:
            try:
                bars, price = fetch(symbol, cfg["bars_range"], float(cfg["request_timeout_s"]))
            except MarketDataError as error:
                summary["failed"][symbol] = str(error)
                db.execute(
                    "INSERT OR REPLACE INTO price_bar_fetches (symbol,fetched_at,status,last_price,error) "
                    "VALUES (?,?,'error',NULL,?)",
                    (symbol, now, str(error)),
                )
                db.commit()
                continue
            db.executemany(
                "INSERT OR REPLACE INTO price_bars (symbol,bar_date,open,high,low,close,volume) "
                "VALUES (?,?,?,?,?,?,?)",
                [
                    (symbol, r.bar_date, r.open, r.high, r.low, r.close, r.volume)
                    for r in bars.itertuples(index=False)
                ],
            )
            db.execute(
                "INSERT OR REPLACE INTO price_bar_fetches (symbol,fetched_at,status,last_price,error) "
                "VALUES (?,?,'ok',?,NULL)",
                (symbol, now, price),
            )
            db.commit()
            summary["fetched"] += 1
    return summary


def load_bars(path: Path, symbols=None, since: str | None = None) -> pd.DataFrame:
    """Cached bars (optionally for some symbols / from a date), oldest first per symbol."""
    wanted = normalize_symbols(symbols) if symbols is not None else None
    if wanted is not None and not wanted:
        return pd.DataFrame(columns=BAR_COLUMNS)
    clauses, params = [], []
    if wanted is not None:
        clauses.append(f"symbol IN ({','.join('?' for _ in wanted)})")
        params.extend(wanted)
    if since:
        clauses.append("bar_date >= ?")
        params.append(since)
    where = f"WHERE {' AND '.join(clauses)} " if clauses else ""
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        return pd.read_sql_query(
            f"SELECT {', '.join(BAR_COLUMNS)} FROM price_bars {where}ORDER BY symbol, bar_date",
            db,
            params=params,
        )


def quotes(path: Path, symbols) -> dict[str, dict[str, Any]]:
    """Latest known price per symbol: the last downloaded quote, else the last cached close."""
    wanted = normalize_symbols(symbols)
    if not wanted:
        return {}
    marks = ",".join("?" for _ in wanted)
    out: dict[str, dict[str, Any]] = {}
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        for symbol, close, day in db.execute(
            f"SELECT b.symbol, b.close, b.bar_date FROM price_bars b JOIN "
            f"(SELECT symbol, MAX(bar_date) AS d FROM price_bars WHERE symbol IN ({marks}) GROUP BY symbol) m "
            f"ON m.symbol=b.symbol AND m.d=b.bar_date",
            wanted,
        ):
            out[symbol] = {"price": float(close), "as_of": day}
        for symbol, price, fetched_at in db.execute(
            f"SELECT symbol, last_price, fetched_at FROM price_bar_fetches "
            f"WHERE status='ok' AND last_price IS NOT NULL AND symbol IN ({marks})",
            wanted,
        ):
            stamp = datetime.fromtimestamp(fetched_at, tz=timezone.utc).isoformat(timespec="minutes")
            out[symbol] = {"price": float(price), "as_of": stamp}
    return out


def technicals(bars: pd.DataFrame) -> dict[str, float | None]:
    """ATR%, moving averages and distance from them, from one symbol's bars (oldest first)."""
    empty: dict[str, float | None] = {
        "close": None, "atr_pct": None, "sma20": None, "sma50": None, "sma200": None,
        "dist_sma20_pct": None, "dist_sma50_pct": None, "dist_sma200_pct": None,
    }
    if bars is None or bars.empty:
        return empty
    frame = bars.sort_values("bar_date").reset_index(drop=True)
    close = frame["close"].astype(float)
    last = float(close.iloc[-1])
    out = dict(empty, close=last)
    if len(frame) >= 15 and frame[["high", "low"]].notna().all().all():
        prev = close.shift(1)
        true_range = pd.concat(
            [frame["high"] - frame["low"], (frame["high"] - prev).abs(), (frame["low"] - prev).abs()], axis=1
        ).max(axis=1)
        atr = float(true_range.iloc[-14:].mean())
        out["atr_pct"] = atr / last * 100 if last else None
    for window in (20, 50, 200):
        if len(close) >= window:
            average = float(close.iloc[-window:].mean())
            out[f"sma{window}"] = average
            out[f"dist_sma{window}_pct"] = (last / average - 1) * 100 if average else None
    return out
