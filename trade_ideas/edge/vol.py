"""Implied volatility, expected move and earnings move per ticker, from the same Schwab option chain as gamma.

The options market prices how far a stock is likely to move. Three numbers come from that, once per
trading day per ticker (saved in ``vol_levels`` when the gamma snapshot runs):

* **ATM implied volatility**: the average of the call and put implied volatility at the strike nearest
  the price, for the expiration closest to `[edge] iv_target_days` calendar days out.
* **Expected move** for a swing: ``IV x sqrt(days / 252)``, one standard deviation over
  `[edge] expected_move_days` trading days. About two times in three the stock ends inside it.
* **Earnings move**: the at-the-money straddle (call + put) for the first expiration after the earnings
  day, as a % of the price. That's what the options market charges for the earnings gap.

Beside them, **realized volatility** (`[edge] rv_days` daily closes before the snapshot day,
annualized) shows whether options price more or less movement than the stock has actually had, and
**IV rank** places today's IV in its own range once `[edge] iv_rank_min_days` snapshots have been saved
(Schwab gives no IV history, so it builds up from the day this runs).

A call made on day D is only ever tagged with a snapshot from before D (see ``tag``).
"""

from __future__ import annotations

import math
import re
from contextlib import closing
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from trade_ideas.core import medallion
from trade_ideas.core import settings

_SCHEMA = """
CREATE TABLE IF NOT EXISTS vol_levels (
    day               TEXT NOT NULL,   -- market date (New York)
    symbol            TEXT NOT NULL,
    at                TEXT NOT NULL,
    spot              REAL,
    atm_iv            REAL,            -- annualized, as a fraction (0.45 = 45%)
    iv_days           REAL,            -- days to the expiration the IV came from
    rv                REAL,            -- realized volatility of the closes before `day`, annualized fraction
    earnings_day      TEXT,
    earnings_expiry   TEXT,
    earnings_move_pct REAL,            -- straddle / spot x 100 for the first expiration after earnings
    PRIMARY KEY (day, symbol)
);
"""
COLUMNS = ["day", "symbol", "at", "spot", "atm_iv", "iv_days", "rv", "earnings_day", "earnings_expiry",
           "earnings_move_pct"]
IV_RV_BUCKETS = ("IV below realized", "IV near realized", "IV above realized", "n/a")
TAG_MAX_AGE_DAYS = 5  # a call is tagged with a snapshot at most this many days older than the call
_PLAIN = re.compile(r"^[A-Z]{1,5}$")
# Plain-looking tickers posts use for an index, crypto or a rate: Schwab has no equity chain for them, so
# asking would fail on every pipeline run (the index ETFs SPY / QQQ / IWM / DIA are fetched instead).
NO_EQUITY_CHAIN = frozenset({"SPX", "NDX", "RUT", "DJI", "VIX", "BTC", "ETH", "DXY", "TNX", "WTI"})


def ensure_schema(db) -> None:
    db.executescript(_SCHEMA)
    db.commit()


def _number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _spot(chain: dict[str, Any]) -> float | None:
    return _number(chain.get("underlyingPrice")) or _number((chain.get("underlying") or {}).get("last"))


def _price(item: dict[str, Any]) -> float | None:
    """A contract's mid price: mark, else the bid/ask midpoint, else the last trade."""
    mark = _number(item.get("mark"))
    if mark is not None and mark > 0:
        return mark
    bid, ask = _number(item.get("bid")), _number(item.get("ask"))
    if bid is not None and ask is not None and ask > 0 and bid >= 0:
        return (bid + ask) / 2
    last = _number(item.get("last"))
    return last if last is not None and last > 0 else None


def _iv(item: dict[str, Any]) -> float | None:
    """Schwab's implied volatility in % (it sends -999 or NaN when it can't price a contract)."""
    value = _number(item.get("volatility"))
    return value / 100 if value is not None and 0 < value < 1000 else None


def expirations(chain: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """``{expiry date: {"days": d, "call": {strike: item}, "put": {strike: item}}}`` from Schwab's maps.

    Schwab keys each expiration as ``"2026-12-19:3"`` (date and days to expiry)."""
    out: dict[str, dict[str, Any]] = {}
    for key, side in (("callExpDateMap", "call"), ("putExpDateMap", "put")):
        for expiry_key, strikes in (chain.get(key) or {}).items():
            expiry = str(expiry_key).split(":")[0]
            entry = out.setdefault(expiry, {"days": None, "call": {}, "put": {}})
            for strike_key, items in (strikes or {}).items():
                for item in items or []:
                    strike = _number(item.get("strikePrice")) or _number(strike_key)
                    if strike is None:
                        continue
                    entry[side][strike] = item
                    days = _number(item.get("daysToExpiration"))
                    if days is not None and entry["days"] is None:
                        entry["days"] = days
            if entry["days"] is None:
                tail = str(expiry_key).split(":")[1:]
                entry["days"] = _number(tail[0]) if tail else None
    return out


def _atm(entry: dict[str, Any], spot: float) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """The call and put at the strike nearest the price (a strike both sides list)."""
    shared = set(entry["call"]) & set(entry["put"])
    if not shared:
        return None, None
    strike = min(shared, key=lambda s: (abs(s - spot), s))
    return entry["call"][strike], entry["put"][strike]


def atm_iv(chain: dict[str, Any], target_days: float = 30) -> tuple[float | None, float | None]:
    """``(IV, days)``: the at-the-money implied volatility of the expiration nearest `target_days`.

    Expirations under 2 days out are skipped (their IV swings wildly into the close)."""
    spot = _spot(chain)
    if not spot:
        return None, None
    usable = [(e["days"], e) for e in expirations(chain).values() if e["days"] is not None and e["days"] >= 2]
    for days, entry in sorted(usable, key=lambda pair: (abs(pair[0] - target_days), pair[0])):
        call, put = _atm(entry, spot)
        values = [v for v in (_iv(call or {}), _iv(put or {})) if v is not None]
        if values:
            return float(np.mean(values)), float(days)
    return None, None


def straddle_move(chain: dict[str, Any], after_day: str) -> tuple[float | None, str | None]:
    """``(move %, expiry)``: the ATM straddle of the first expiration *after* `after_day`, as % of the price.

    "After" (not on) so the expiration surely includes an earnings report made after that day's close."""
    spot = _spot(chain)
    if not spot:
        return None, None
    found = expirations(chain)
    for expiry in sorted(found):
        if expiry <= str(after_day)[:10]:
            continue
        call, put = _atm(found[expiry], spot)
        prices = (_price(call or {}), _price(put or {}))
        if None in prices:
            continue
        return round((prices[0] + prices[1]) / spot * 100, 2), expiry
    return None, None


def realized_vol(closes: pd.Series | list[float], days: int = 20) -> float | None:
    """Annualized standard deviation of the last `days` daily log returns (None with too few closes)."""
    values = pd.Series(closes, dtype=float).dropna()
    values = values[values > 0]
    if len(values) < days + 1:
        return None
    returns = np.log(values.iloc[-(days + 1):].to_numpy())
    returns = np.diff(returns)
    return float(np.std(returns, ddof=1) * math.sqrt(252))


def expected_move_pct(iv: float | None, days: float | None = None) -> float | None:
    """One-standard-deviation move in % over `days` trading days (default `[edge] expected_move_days`)."""
    if iv is None or iv <= 0:
        return None
    days = float(settings.edge()["expected_move_days"] if days is None else days)
    return iv * math.sqrt(max(days, 0) / 252) * 100


def iv_rank(history: list[float], current: float | None, min_days: int | None = None) -> float | None:
    """Where today's IV sits between its low and high over the saved history, 0-100 (None until enough days)."""
    min_days = int(settings.edge()["iv_rank_min_days"] if min_days is None else min_days)
    values = [v for v in history if v is not None and math.isfinite(v)]
    if current is None or len(values) < max(min_days, 2):
        return None
    low, high = min(values), max(values)
    return None if high <= low else round((current - low) / (high - low) * 100, 1)


def iv_rv_bucket(iv: float | None, rv: float | None, cfg: dict[str, Any] | None = None) -> str:
    cfg = cfg or settings.edge()
    if iv is None or rv is None or rv <= 0:
        return "n/a"
    ratio = iv / rv
    if ratio < float(cfg["iv_rv_low"]):
        return "IV below realized"
    return "IV above realized" if ratio > float(cfg["iv_rv_high"]) else "IV near realized"


# ------------------------------------------------------------------ storage


def market_day(moment: datetime | None = None) -> str:
    return (moment or datetime.now(timezone.utc)).astimezone(medallion.EXCHANGE_TZ).date().isoformat()


def measure(chain: dict[str, Any], *, closes: pd.Series | list[float] | None = None,
            earnings_day: str | None = None) -> dict[str, Any]:
    """Everything ``vol_levels`` stores, from one chain (plus the closes before today and an earnings day)."""
    cfg = settings.edge()
    iv, days = atm_iv(chain, float(cfg["iv_target_days"]))
    move, expiry = straddle_move(chain, earnings_day) if earnings_day else (None, None)
    return {
        "spot": _spot(chain), "atm_iv": iv, "iv_days": days,
        "rv": realized_vol(closes, int(cfg["rv_days"])) if closes is not None else None,
        "earnings_day": earnings_day if move is not None else None,
        "earnings_expiry": expiry, "earnings_move_pct": move,
    }


def save(path: Path, symbol: str, found: dict[str, Any], *, now: datetime | None = None) -> None:
    moment = now or datetime.now(timezone.utc)
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        db.execute(f"INSERT OR REPLACE INTO vol_levels VALUES ({','.join('?' for _ in COLUMNS)})",
                   (market_day(moment), symbol.upper(), moment.isoformat(timespec="seconds"),
                    *(found.get(c) for c in COLUMNS[3:])))
        db.commit()


def days_saved(path: Path, day: str) -> set[str]:
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        return {r[0] for r in db.execute("SELECT symbol FROM vol_levels WHERE day = ?", (day,))}


def record(path: Path, symbol: str, chain: dict[str, Any], *, now: datetime | None = None,
           earnings_lookahead_days: int | None = None) -> dict[str, Any]:
    """Measure and save one ticker's volatility from a chain the gamma snapshot already fetched."""
    from trade_ideas.core import earnings
    from trade_ideas.core import market_data

    moment = now or datetime.now(timezone.utc)
    day = market_day(moment)
    from trade_ideas.edge import hold_risk

    # The whole plan hold, so a "Hold may cross earnings" note can carry the options' earnings move too.
    lookahead = int(hold_risk.earnings_window_days() if earnings_lookahead_days is None else earnings_lookahead_days)
    try:
        upcoming = earnings.upcoming(path, [symbol], date.fromisoformat(day), lookahead).get(symbol.upper())
    except Exception:  # noqa: BLE001 - no earnings move without the calendar, the rest still saves
        upcoming = None
    closes = None
    try:
        bars = market_data.load_bars(path, [symbol.upper()])
        if not bars.empty:
            before = bars[(bars["symbol"] == symbol.upper()) & (bars["bar_date"].astype(str) < day)]
            closes = before.sort_values("bar_date")["close"]
    except Exception:  # noqa: BLE001 - no realized volatility without cached bars
        closes = None
    found = measure(chain, closes=closes, earnings_day=upcoming)
    save(path, symbol, found, now=moment)
    return found


def table(path: Path, symbols: list[str] | None = None) -> pd.DataFrame:
    """Every saved snapshot (optionally for some symbols), oldest first."""
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        if symbols:
            wanted = sorted({s.upper() for s in symbols if s})
            rows = db.execute(f"SELECT {','.join(COLUMNS)} FROM vol_levels WHERE symbol IN "
                              f"({','.join('?' for _ in wanted)}) ORDER BY day", wanted).fetchall()
        else:
            rows = db.execute(f"SELECT {','.join(COLUMNS)} FROM vol_levels ORDER BY day").fetchall()
    return pd.DataFrame(rows, columns=COLUMNS)


def latest(path: Path, symbols: list[str], *, today: str | None = None,
           max_age_days: int = TAG_MAX_AGE_DAYS) -> dict[str, dict[str, Any]]:
    """``{symbol: newest snapshot}`` no older than `max_age_days`, with ``iv_rank``, ``iv_rv`` and
    ``expected_move_pct`` added."""
    wanted = [s for s in dict.fromkeys(str(s).upper() for s in symbols if s)]
    if not wanted:
        return {}
    frame = table(path, wanted)
    if frame.empty:
        return {}
    today = today or market_day()
    oldest = date.fromordinal(date.fromisoformat(today).toordinal() - max_age_days).isoformat()
    out = {}
    for symbol, group in frame.groupby("symbol"):
        group = group[group["day"] <= today]
        if group.empty or group["day"].iloc[-1] < oldest:
            continue
        row = {k: (None if pd.isna(v) else v) for k, v in group.iloc[-1].to_dict().items()}
        iv = row["atm_iv"]
        history = group["atm_iv"].dropna().astype(float).tolist()
        row["iv_rank"] = iv_rank(history, iv)
        row["iv_rv"] = round(iv / row["rv"], 2) if iv and row["rv"] else None
        row["expected_move_pct"] = expected_move_pct(iv)
        out[str(symbol)] = row
    return out


def tag(vols: pd.DataFrame | None, tickers, days, cfg: dict[str, Any] | None = None) -> list[str]:
    """Per call: the IV-vs-realized bucket from the newest snapshot strictly *before* the call's day.

    A snapshot taken later the same day may have come after the post, so it never counts."""
    cfg = cfg or settings.edge()
    tickers, days = list(tickers), [str(d)[:10] for d in days]
    if vols is None or vols.empty:
        return ["n/a"] * len(tickers)
    by_symbol = {str(s): g.sort_values("day") for s, g in vols.groupby("symbol")}
    out = []
    for ticker, day in zip(tickers, days):
        group = by_symbol.get(str(ticker or "").upper())
        if group is None:
            out.append("n/a")
            continue
        dates = group["day"].to_numpy(dtype=str)
        position = int(np.searchsorted(dates, day, side="left")) - 1
        if position < 0:
            out.append("n/a")
            continue
        row = group.iloc[position]
        age = date.fromisoformat(day).toordinal() - date.fromisoformat(str(row["day"])).toordinal()
        if age > TAG_MAX_AGE_DAYS:
            out.append("n/a")
            continue
        iv, rv = _number(row["atm_iv"]), _number(row["rv"])
        out.append(iv_rv_bucket(iv, rv, cfg))
    return out


def idea_symbols(path: Path, limit: int) -> list[str]:
    """Tickers of the latest consolidated ideas, best rank first, so Setups gets their option data."""
    if limit <= 0:
        return []
    try:
        from trade_ideas.combined import combined_rankings
        from trade_ideas.edge import setups

        current = combined_rankings.latest(path)
        if current.job_id is None or current.status == "error":
            return []
        ideas, _ = combined_rankings.items_frame(path, current.job_id)
    except Exception:  # noqa: BLE001 - option data for ideas is a bonus, never a blocker
        return []
    if ideas.empty or "ticker" not in ideas:
        return []
    if "rank" in ideas:
        ideas = ideas.sort_values("rank", kind="stable")
    # Plain stock and ETF tickers only: futures, indexes and crypto have no Schwab equity chain.
    symbols = [s for s in (setups.normalize_symbol(t) for t in ideas["ticker"]) if s and _PLAIN.match(s)
               and s not in NO_EQUITY_CHAIN]
    return list(dict.fromkeys(symbols))[:limit]
