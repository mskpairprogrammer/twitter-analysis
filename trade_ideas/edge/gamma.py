"""Daily gamma levels (call wall, put wall, flip, regime) from Schwab's option chain, at no cost.

The standard dealer-gamma estimate the cheap platforms show:

* **Exposure per strike.** For every contract in the next `[schwab] gex_days`: gamma x open interest x 100
  shares x spot^2 x 1%, i.e. the dollars of stock dealers must trade for a 1% move. Dealers are assumed short
  the calls customers buy (+) and long the puts customers buy (-). That assumption isn't always true, and
  options opened and closed the same day never show in open interest, so treat the levels as context.
* **Call wall / put wall**: the strikes with the most call / put exposure.
* **Flip**: the price where total exposure changes sign, found by re-pricing every contract's gamma
  (Black-Scholes, its own implied volatility) across prices 15% either side of spot.
* **Regime**: positive when total exposure at spot is positive (dealers trade against moves: rotation,
  failed breakouts), negative otherwise (moves can extend).

Open interest updates once a day, overnight, so one snapshot per trading day is enough; it is saved and
used to pre-fill journal entries made that day.
"""

from __future__ import annotations

import math
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from trade_ideas.core import medallion
from trade_ideas.core import settings

_SCHEMA = """
CREATE TABLE IF NOT EXISTS gamma_levels (
    day        TEXT NOT NULL,          -- market date (New York)
    symbol     TEXT NOT NULL,
    at         TEXT NOT NULL,
    spot       REAL,
    call_wall  REAL,
    put_wall   REAL,
    flip       REAL,
    regime     TEXT,                   -- positive | negative
    net_gex    REAL,                   -- $ of stock dealers trade per 1% move (+ = against the move)
    contracts  INTEGER,
    PRIMARY KEY (day, symbol)
);
"""
SWEEP_PCT = 15.0
SWEEP_STEP_PCT = 0.25


def ensure_schema(db) -> None:
    db.executescript(_SCHEMA)
    db.commit()


def bs_gamma(spot: float, strike: float, years: float, vol: float) -> float:
    """Black-Scholes gamma (no rates or dividends; plenty for locating walls and the flip)."""
    if spot <= 0 or strike <= 0 or years <= 0 or vol <= 0:
        return 0.0
    root = vol * math.sqrt(years)
    d1 = (math.log(spot / strike) + 0.5 * vol * vol * years) / root
    return math.exp(-0.5 * d1 * d1) / math.sqrt(2 * math.pi) / (spot * root)


def _number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def contracts(chain: dict[str, Any]) -> list[dict[str, float | str]]:
    """Flatten Schwab's callExpDateMap / putExpDateMap into rows with the fields the estimate needs."""
    rows = []
    for key, side in (("callExpDateMap", "call"), ("putExpDateMap", "put")):
        for _expiry, strikes in (chain.get(key) or {}).items():
            for strike, items in (strikes or {}).items():
                for item in items or []:
                    oi = _number(item.get("openInterest"))
                    if not oi or oi <= 0:
                        continue
                    rows.append({
                        "side": side, "strike": _number(item.get("strikePrice")) or _number(strike) or 0.0,
                        "oi": oi, "gamma": _number(item.get("gamma")),
                        "vol": (_number(item.get("volatility")) or 0.0) / 100,
                        "days": max(_number(item.get("daysToExpiration")) or 0.0, 0.0),
                    })
    return rows


def levels(chain: dict[str, Any]) -> dict[str, Any]:
    """Call wall, put wall, flip, regime and net exposure from one option chain (see the module docstring)."""
    spot = _number(chain.get("underlyingPrice")) or _number((chain.get("underlying") or {}).get("last"))
    rows = contracts(chain)
    out: dict[str, Any] = {"spot": spot, "call_wall": None, "put_wall": None, "flip": None, "regime": None,
                           "net_gex": None, "contracts": len(rows)}
    if not spot or not rows:
        return out
    scale = 100 * spot * spot * 0.01
    by_strike: dict[tuple[str, float], float] = {}
    for row in rows:
        gamma = row["gamma"] if row["gamma"] is not None and row["gamma"] >= 0 else None
        if gamma is None:  # Schwab sends -999 / NaN for contracts it can't price: re-price them instead
            gamma = bs_gamma(spot, row["strike"], max(row["days"], 0.5) / 365, row["vol"])
        key = (row["side"], row["strike"])
        by_strike[key] = by_strike.get(key, 0.0) + gamma * row["oi"] * scale
    calls = {k[1]: v for k, v in by_strike.items() if k[0] == "call" and v > 0}
    puts = {k[1]: v for k, v in by_strike.items() if k[0] == "put" and v > 0}
    out["call_wall"] = max(calls, key=calls.get) if calls else None
    out["put_wall"] = max(puts, key=puts.get) if puts else None

    def total(price: float) -> float:
        value = 0.0
        for row in rows:
            sign = 1 if row["side"] == "call" else -1
            value += sign * row["oi"] * 100 * price * price * 0.01 * bs_gamma(
                price, row["strike"], max(row["days"], 0.5) / 365, row["vol"])
        return value

    at_spot = total(spot)
    out["net_gex"] = round(at_spot)
    out["regime"] = "positive" if at_spot > 0 else "negative"
    steps = int(SWEEP_PCT / SWEEP_STEP_PCT)
    grid = [spot * (1 + (i - steps) * SWEEP_STEP_PCT / 100) for i in range(2 * steps + 1)]
    values = [total(price) for price in grid]
    crossings = []
    for (p0, v0), (p1, v1) in zip(zip(grid, values), zip(grid[1:], values[1:])):
        if v0 == 0 or (v0 < 0) != (v1 < 0):
            crossings.append(p0 + (p1 - p0) * (abs(v0) / (abs(v0) + abs(v1)) if v0 != v1 else 0))
    if crossings:
        out["flip"] = round(min(crossings, key=lambda p: abs(p - spot)), 2)
    return out


def market_day(moment: datetime | None = None) -> str:
    return (moment or datetime.now(timezone.utc)).astimezone(medallion.EXCHANGE_TZ).date().isoformat()


def snapshot(path: Path, symbols: list[str], *, chain: Callable[..., dict[str, Any]] | None = None,
             now: datetime | None = None, force: bool = False) -> dict[str, dict[str, Any] | str]:
    """Save today's levels for symbols that don't have them yet; returns {symbol: levels or error text}.

    The same chain also gives the ticker's implied volatility, expected move and earnings move
    (``vol.record``), so a symbol is fetched again only while either snapshot is missing today."""
    from trade_ideas.core import schwab_client
    from trade_ideas.edge import vol

    cfg = settings.schwab()
    fetch = chain or (lambda s: schwab_client.option_chain(s, strike_count=int(cfg["gex_strikes"]),
                                                          days=int(cfg["gex_days"])))
    moment = now or datetime.now(timezone.utc)
    day = market_day(moment)
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        have = {r[0] for r in db.execute("SELECT symbol FROM gamma_levels WHERE day = ?", (day,))}
    try:
        have_vol = vol.days_saved(path, day)
    except Exception:  # noqa: BLE001 - volatility is extra; never let it stop the gamma snapshot
        have_vol = set(have)
    results: dict[str, dict[str, Any] | str] = {}
    for symbol in dict.fromkeys(s.upper() for s in symbols if s):
        if symbol in have and symbol in have_vol and not force:
            continue
        try:
            data = fetch(symbol)
            found = levels(data)
        except schwab_client.NotSignedIn:
            raise
        except Exception as error:  # noqa: BLE001 - one symbol's failure doesn't stop the others
            results[symbol] = f"{type(error).__name__}: {error}"[:200]
            continue
        if not found["spot"] or not found["contracts"]:
            results[symbol] = "no option chain"
            continue
        with closing(medallion.connect(path)) as db:
            db.execute("INSERT OR REPLACE INTO gamma_levels VALUES (?,?,?,?,?,?,?,?,?,?)",
                       (day, symbol, moment.isoformat(timespec="seconds"), found["spot"], found["call_wall"],
                        found["put_wall"], found["flip"], found["regime"], found["net_gex"], found["contracts"]))
            db.commit()
        try:
            vol.record(path, symbol, data, now=moment)
        except Exception:  # noqa: BLE001 - volatility is extra; the gamma levels are already saved
            pass
        results[symbol] = found
    return results


def latest(path: Path, symbol: str, *, on_or_before: str | None = None) -> dict[str, Any] | None:
    """The newest saved levels for a symbol, optionally as of a market date (for a journal entry's day)."""
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        row = db.execute(
            "SELECT day, symbol, at, spot, call_wall, put_wall, flip, regime, net_gex, contracts FROM gamma_levels "
            "WHERE symbol = ? AND day <= ? ORDER BY day DESC LIMIT 1",
            (symbol.upper(), on_or_before or "9999-12-31")).fetchone()
    keys = ("day", "symbol", "at", "spot", "call_wall", "put_wall", "flip", "regime", "net_gex", "contracts")
    return dict(zip(keys, row)) if row else None


def journal_fields(path: Path, symbol: str, day: str) -> dict[str, Any]:
    """The journal's gamma fields from that day's snapshot ({} when there is none for that exact day)."""
    found = latest(path, symbol, on_or_before=day)
    if not found or found["day"] != day:
        return {}
    return {"gamma_regime": found["regime"], "call_wall": found["call_wall"], "put_wall": found["put_wall"],
            "gamma_flip": found["flip"]}


def today(path: Path, symbols: list[str], *, now: datetime | None = None) -> list[dict[str, Any]]:
    day = market_day(now)
    return [found for s in symbols if (found := latest(path, s, on_or_before=day)) and found["day"] == day]
