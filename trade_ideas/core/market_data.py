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

from trade_ideas.core import medallion
from trade_ideas.core import settings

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
CREATE TABLE IF NOT EXISTS price_bars_intraday (
    symbol TEXT NOT NULL,
    ts     TEXT NOT NULL,          -- bar start, UTC ISO-8601
    open   REAL,
    high   REAL,
    low    REAL,
    close  REAL NOT NULL,
    volume REAL,
    PRIMARY KEY (symbol, ts)
);
CREATE TABLE IF NOT EXISTS price_intraday_fetches (
    symbol     TEXT PRIMARY KEY,
    fetched_at REAL NOT NULL,
    status     TEXT NOT NULL,
    error      TEXT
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
_ALIASES = {"SPX": "^GSPC", "NDX": "^NDX", "VIX": "^VIX", "DJI": "^DJI", "RUT": "^RUT", "TNX": "^TNX",
            "DXY": "DX-Y.NYB", "DE40": "^GDAXI", "NIFTY": "^NSEI", "BANKNIFTY": "^NSEBANK", "IBEX35": "^IBEX",
            "UK100": "^FTSE", "JP225": "^N225", "US03MY": "^IRX", "US10Y": "^TNX"}
# Forex pairs (TradingView's FX:EURUSD is stored as EURUSD): Yahoo writes them EURUSD=X.
_CURRENCIES = {"USD", "EUR", "JPY", "GBP", "AUD", "NZD", "CAD", "CHF", "CNH", "CNY", "HKD", "SGD", "SEK", "NOK",
               "MXN", "ZAR", "TRY", "INR"}


class MarketDataError(RuntimeError):
    pass


def ensure_schema(database) -> None:
    exists = database.execute(
        "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name IN "
        "('price_bars','price_bar_fetches','price_bars_intraday','price_intraday_fetches')"
    ).fetchone()[0]
    if exists == 4:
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
    if len(clean) == 6 and clean[:3] in _CURRENCIES and clean[3:] in _CURRENCIES and clean[:3] != clean[3:]:
        return f"{clean}=X"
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


def fetch_bars(
    symbol: str, range_: str = "1y", timeout: float = 8.0, *, session: Any = None
) -> tuple[pd.DataFrame, float | None]:
    """Download daily bars for one symbol. Raises MarketDataError on any failure."""
    import requests

    http = session if session is not None else requests
    try:
        response = http.get(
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


# Yahoo's daily bar for today keeps changing until the close; keep it out of the cache until then.
_SESSION_DONE = (16, 30)  # New York time, with a margin for the closing print
_RESCALE_TOLERANCE = 0.02  # a stored close this far from the new one means the history was re-scaled


def drop_unfinished(bars: pd.DataFrame, now: float) -> pd.DataFrame:
    """Bars without today's (New York) bar while the session is still running."""
    if bars.empty:
        return bars
    local = datetime.fromtimestamp(now, tz=timezone.utc).astimezone(medallion.EXCHANGE_TZ)
    if (local.hour, local.minute) >= _SESSION_DONE:
        return bars
    return bars[bars["bar_date"] < local.date().isoformat()].reset_index(drop=True)


def rescaled(stored: dict[str, float], bars: pd.DataFrame) -> bool:
    """True when stored closes disagree with the new download on days both have (a split or a
    re-scaled history). The newest stored day is left out: it may be a bar saved before the close."""
    if not stored or bars.empty:
        return False
    days = sorted(stored)[:-1]
    fresh = dict(zip(bars["bar_date"], bars["close"]))
    for day in days:
        old, new = stored[day], fresh.get(day)
        if old is None or new is None or pd.isna(old) or pd.isna(new) or not new:
            continue
        if abs(float(old) / float(new) - 1) > _RESCALE_TOLERANCE:
            return True
    return False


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
    workers: int | None = None,
    fetch: Callable[..., tuple[pd.DataFrame, float | None]] = fetch_bars,
    on_progress: Callable[[int, int, str], None] | None = None,
    now: float | None = None,
) -> dict[str, Any]:
    """Download bars in parallel for symbols whose cache is stale. Returns fetched/skipped/failed counts."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    cfg = settings.edge()
    stale_seconds = float(cfg["stale_hours"] if stale_hours is None else stale_hours) * 3600
    cap = int(cfg["max_symbols_per_refresh"] if max_symbols is None else max_symbols)
    pool_size = max(1, int(cfg.get("download_workers", 12) if workers is None else workers))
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
    batch = todo[:cap]
    if not batch:
        return summary

    # Cached closes for the batch, to spot a split: Yahoo re-scales the whole history after one, so the
    # new download disagrees with the stored bars and the stored history has to be replaced.
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        cached: dict[str, dict[str, float]] = {}
        marks = ",".join("?" for _ in batch)
        for sym, day, close in db.execute(
            f"SELECT symbol, bar_date, close FROM price_bars WHERE symbol IN ({marks})", batch
        ):
            cached.setdefault(sym, {})[day] = close

    bars_range = str(cfg["bars_range"])
    req_timeout = float(cfg["request_timeout_s"])
    session = None
    if fetch is fetch_bars:
        import requests
        from requests.adapters import HTTPAdapter

        session = requests.Session()
        adapter = HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size)
        session.mount("https://", adapter)
        session.mount("http://", adapter)

    def _get(sym: str, range_: str) -> tuple[pd.DataFrame, float | None]:
        if session is not None:
            return fetch_bars(sym, range_, req_timeout, session=session)
        return fetch(sym, range_, req_timeout)

    def _download_one(sym: str) -> tuple[str, pd.DataFrame | None, float | None, str | None, bool]:
        try:
            bars, price = _get(sym, bars_range)
            bars = drop_unfinished(bars, now)
            reset = rescaled(cached.get(sym, {}), bars)
            if reset:
                bars, price = _get(sym, "max")
                bars = drop_unfinished(bars, now)
            return sym, bars, price, None, reset
        except MarketDataError as error:
            return sym, None, None, str(error), False

    pending_bars: list[tuple] = []
    pending_fetches: list[tuple] = []
    pending_resets: list[str] = []

    def _flush() -> None:
        if not pending_fetches:
            return
        with closing(medallion.connect(path)) as db:
            ensure_schema(db)
            if pending_resets:
                db.executemany("DELETE FROM price_bars WHERE symbol=?", [(sym,) for sym in pending_resets])
            if pending_bars:
                db.executemany(
                    "INSERT OR REPLACE INTO price_bars (symbol,bar_date,open,high,low,close,volume) "
                    "VALUES (?,?,?,?,?,?,?)",
                    pending_bars,
                )
            db.executemany(
                "INSERT OR REPLACE INTO price_bar_fetches (symbol,fetched_at,status,last_price,error) "
                "VALUES (?,?,?,?,?)",
                pending_fetches,
            )
            db.commit()
        pending_bars.clear()
        pending_fetches.clear()
        pending_resets.clear()

    def _record(result: tuple[str, pd.DataFrame | None, float | None, str | None, bool]) -> str:
        symbol, bars, price, err, reset = result
        if err is not None:
            summary["failed"][symbol] = err
            pending_fetches.append((symbol, now, "error", None, err))
        else:
            assert bars is not None
            if reset:
                pending_resets.append(symbol)
                summary.setdefault("reloaded", []).append(symbol)
            pending_bars.extend(
                (symbol, r.bar_date, r.open, r.high, r.low, r.close, r.volume)
                for r in bars.itertuples(index=False)
            )
            pending_fetches.append((symbol, now, "ok", price, None))
            summary["fetched"] += 1
        return symbol

    total = len(batch)
    try:
        if pool_size == 1 or total == 1:
            for done, result in enumerate((_download_one(sym) for sym in batch), start=1):
                symbol = _record(result)
                if on_progress is not None:
                    on_progress(done, total, symbol)
                if len(pending_fetches) >= 25:
                    _flush()
        else:
            with ThreadPoolExecutor(max_workers=min(pool_size, total)) as executor:
                futures = {executor.submit(_download_one, sym): sym for sym in batch}
                for done, future in enumerate(as_completed(futures), start=1):
                    symbol = _record(future.result())
                    if on_progress is not None:
                        on_progress(done, total, symbol)
                    if len(pending_fetches) >= 25:
                        _flush()
        _flush()
    finally:
        if session is not None:
            session.close()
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


# ------------------------------------------------------------------ long daily history (market look-alikes)

_LONG_SCHEMA = """
CREATE TABLE IF NOT EXISTS price_bars_long (
    symbol   TEXT NOT NULL,
    bar_date TEXT NOT NULL,
    close    REAL NOT NULL,
    PRIMARY KEY (symbol, bar_date)
);
CREATE TABLE IF NOT EXISTS price_bars_long_fetches (
    symbol     TEXT PRIMARY KEY,
    fetched_at REAL NOT NULL,
    status     TEXT NOT NULL,
    error      TEXT
);
"""


def refresh_long(path: Path, symbol: str, *, max_age_days: float = 7.0, fetch: Callable[..., Any] = fetch_bars,
                 now: float | None = None) -> dict[str, Any]:
    """Download a symbol's whole daily history (Yahoo range "max") into its own table, at most once every
    `max_age_days`. Kept apart from ``price_bars`` so the usual one-year cache and everything reading it stay
    as they are. Never raises: ``{"fetched": bool, "error": str | None}``."""
    now = time.time() if now is None else now
    symbol = symbol.strip().upper()
    with closing(medallion.connect(path)) as db:
        db.executescript(_LONG_SCHEMA)
        row = db.execute("SELECT fetched_at, status FROM price_bars_long_fetches WHERE symbol=?", (symbol,)).fetchone()
    if row and row[1] == "ok" and now - float(row[0]) < max_age_days * 86400:
        return {"fetched": False, "error": None}
    try:
        bars, _price = fetch(symbol, "max", float(settings.edge().get("request_timeout_s", 8.0)) * 3)
        bars = drop_unfinished(bars, now)
    except Exception as error:  # noqa: BLE001 - never raise into the page
        with closing(medallion.connect(path)) as db:
            db.execute("INSERT OR REPLACE INTO price_bars_long_fetches VALUES (?,?,?,?)", (symbol, now, "error", str(error)))
            db.commit()
        return {"fetched": False, "error": str(error)}
    with closing(medallion.connect(path)) as db:
        db.execute("DELETE FROM price_bars_long WHERE symbol=?", (symbol,))
        db.executemany("INSERT OR REPLACE INTO price_bars_long VALUES (?,?,?)",
                       [(symbol, str(r.bar_date), float(r.close)) for r in bars.itertuples(index=False)])
        db.execute("INSERT OR REPLACE INTO price_bars_long_fetches VALUES (?,?,?,?)", (symbol, now, "ok", None))
        db.commit()
    return {"fetched": True, "error": None}


def load_long(path: Path, symbol: str) -> pd.DataFrame:
    """The longest daily close history saved for `symbol`: the long table where present, joined with the
    newer closes of the usual cache (so it runs up to the latest refresh)."""
    symbol = symbol.strip().upper()
    with closing(medallion.connect(path)) as db:
        db.executescript(_LONG_SCHEMA)
        ensure_schema(db)
        long = pd.read_sql_query("SELECT bar_date, close FROM price_bars_long WHERE symbol=? ORDER BY bar_date", db,
                                 params=(symbol,))
        recent = pd.read_sql_query("SELECT bar_date, close FROM price_bars WHERE symbol=? ORDER BY bar_date", db,
                                   params=(symbol,))
    if long.empty:
        return recent
    newer = recent[recent["bar_date"] > long["bar_date"].iloc[-1]]
    return pd.concat([long, newer], ignore_index=True)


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


# ------------------------------------------------------------------ intraday bars

INTRADAY_COLUMNS = ["symbol", "ts", "open", "high", "low", "close", "volume"]
# Yahoo serves 1m bars for ~7 days and 2m-30m bars for ~60 days.
_INTRADAY_RANGE = {"1m": "7d", "2m": "60d", "5m": "60d", "15m": "60d", "30m": "60d"}


def parse_intraday(payload: dict[str, Any]) -> pd.DataFrame:
    """Yahoo chart JSON at a minute interval -> bars keyed by their UTC start time."""
    chart = (payload or {}).get("chart") or {}
    if chart.get("error"):
        raise MarketDataError(str(chart["error"].get("description") or chart["error"]))
    results = chart.get("result") or []
    if not results:
        raise MarketDataError("no data returned")
    result = results[0]
    stamps = result.get("timestamp") or []
    quote = ((result.get("indicators") or {}).get("quote") or [{}])[0]
    rows = []
    for position, stamp in enumerate(stamps):
        values = [((quote.get(n) or [None] * (position + 1)) + [None])[position] for n in ("open", "high", "low", "close", "volume")]
        if values[3] is None or pd.isna(values[3]):
            continue
        when = datetime.fromtimestamp(int(stamp), tz=timezone.utc).isoformat(timespec="minutes")
        rows.append((when, *values))
    frame = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"])
    return frame.drop_duplicates("ts", keep="last").sort_values("ts").reset_index(drop=True)


def fetch_intraday(symbol: str, interval: str = "5m", timeout: float = 8.0, *, session: Any = None) -> pd.DataFrame:
    import requests

    http = session if session is not None else requests
    try:
        response = http.get(
            _YAHOO_URL.format(symbol=yahoo_symbol(symbol)),
            params={"range": _INTRADAY_RANGE.get(interval, "60d"), "interval": interval, "includePrePost": "false"},
            headers={"User-Agent": "Mozilla/5.0 (x_trade_scraper)"},
            timeout=timeout,
        )
    except requests.RequestException as error:
        raise MarketDataError(f"network error: {error}") from error
    if response.status_code != 200:
        raise MarketDataError("symbol not found" if response.status_code == 404 else f"HTTP {response.status_code}")
    try:
        return parse_intraday(response.json())
    except ValueError as error:
        raise MarketDataError(f"invalid response: {error}") from error


def refresh_intraday(
    path: Path,
    symbols,
    *,
    fetch: Callable[..., pd.DataFrame] = fetch_intraday,
    now: float | None = None,
    max_symbols: int | None = None,
) -> dict[str, Any]:
    """Download minute bars for symbols whose intraday cache is stale (best effort, never raises)."""
    from concurrent.futures import ThreadPoolExecutor

    cfg = settings.edge()
    interval = str(cfg["intraday_interval"])
    stale = float(cfg["intraday_stale_minutes"]) * 60
    cap = int(cfg["max_symbols_per_refresh"] if max_symbols is None else max_symbols)
    now = time.time() if now is None else now
    wanted = normalize_symbols(symbols)
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        known = {r[0]: (r[1], r[2]) for r in db.execute("SELECT symbol, fetched_at, status FROM price_intraday_fetches")}
    todo = []
    for symbol in wanted:
        fetched_at, state = known.get(symbol, (float("-inf"), "none"))  # never fetched: always due
        limit = stale if state == "ok" else _FAILED_RETRY_SECONDS
        if now - fetched_at >= limit:
            todo.append(symbol)
    summary: dict[str, Any] = {"fetched": 0, "skipped": len(wanted) - len(todo), "failed": {}}
    timeout = float(cfg["request_timeout_s"])

    def one(symbol: str) -> tuple[str, pd.DataFrame | None, str | None]:
        try:
            return symbol, fetch(symbol, interval, timeout), None
        except MarketDataError as error:
            return symbol, None, str(error)

    with ThreadPoolExecutor(max_workers=max(1, min(int(cfg["download_workers"]), len(todo) or 1))) as pool:
        results = list(pool.map(one, todo[:cap]))
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        for symbol, bars, error in results:
            if error is not None:
                summary["failed"][symbol] = error
                db.execute("INSERT OR REPLACE INTO price_intraday_fetches VALUES (?,?,?,?)", (symbol, now, "error", error))
                continue
            db.executemany(
                "INSERT OR REPLACE INTO price_bars_intraday (symbol,ts,open,high,low,close,volume) VALUES (?,?,?,?,?,?,?)",
                [(symbol, r.ts, r.open, r.high, r.low, r.close, r.volume) for r in bars.itertuples(index=False)],
            )
            db.execute("INSERT OR REPLACE INTO price_intraday_fetches VALUES (?,?,?,NULL)", (symbol, now, "ok"))
            summary["fetched"] += 1
        db.commit()
    return summary


def load_intraday(path: Path, symbols=None, since: str | None = None) -> pd.DataFrame:
    """Cached minute bars, oldest first per symbol (``ts`` is a UTC ISO string)."""
    wanted = normalize_symbols(symbols) if symbols is not None else None
    if wanted is not None and not wanted:
        return pd.DataFrame(columns=INTRADAY_COLUMNS)
    clauses, params = [], []
    if wanted is not None:
        clauses.append(f"symbol IN ({','.join('?' for _ in wanted)})")
        params.extend(wanted)
    if since:
        clauses.append("ts >= ?")
        params.append(since)
    where = f"WHERE {' AND '.join(clauses)} " if clauses else ""
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        return pd.read_sql_query(
            f"SELECT {', '.join(INTRADAY_COLUMNS)} FROM price_bars_intraday {where}ORDER BY symbol, ts", db, params=params
        )


def liquidity(bars: pd.DataFrame, days: int = 20) -> dict[str, float | None]:
    """Last close and the average daily volume / dollar volume over the last `days` bars."""
    if bars is None or bars.empty:
        return {"close": None, "avg_volume": None, "avg_dollar_volume": None}
    frame = bars.sort_values("bar_date").tail(days)
    volume = frame["volume"].astype(float)
    dollars = (frame["close"].astype(float) * volume).dropna()
    return {
        "close": float(frame["close"].iloc[-1]),
        "avg_volume": float(volume.mean()) if volume.notna().any() else None,
        "avg_dollar_volume": float(dollars.mean()) if not dollars.empty else None,
    }
