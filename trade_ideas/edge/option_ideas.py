"""Option trades in the shape you sell them: a short put for a bullish view, a bear call spread for a bearish one.

From one option chain (Schwab's, or IBKR's in the same shape, see core/ibkr_client.py) and its price:

* **Short put**: the expiry nearest `[option_ideas] dte_target` days (between dte_min and dte_max), the put
  whose delta is nearest -target_delta. Credit = its mid; breakeven = strike - credit; return on risk =
  credit / (strike - credit) (cash-secured); chance it expires worthless ~ 1 - |delta|.
* **Bear call spread**: the call nearest +target_delta, bought back by the next strike at least `width_pct`%
  of the price higher. Credit = short mid - long mid; max loss = width - credit; breakeven = short + credit.
* **Max pain**: for the chosen expiry, the price at which option holders would collect the least (the
  strike minimizing the total intrinsic value of all open contracts).

Deltas come from the chain; where it has none, Black-Scholes from the contract's own implied volatility.
Ideas are saved per day in ``option_ideas``; Setups shows the one matching each idea's direction. They're
ideas to check, not orders: the app never trades.
"""

from __future__ import annotations

import json
import math
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from trade_ideas.core import medallion, settings
from trade_ideas.edge import vol

DEFAULTS: dict[str, Any] = {"enabled": True, "dte_min": 14, "dte_target": 30, "dte_max": 50,
                            "target_delta": 0.25, "width_pct": 2.5, "max_symbols": 12}

SCHEMA = """
CREATE TABLE IF NOT EXISTS option_ideas (
    day TEXT NOT NULL, symbol TEXT NOT NULL, side TEXT NOT NULL, at TEXT NOT NULL, source TEXT,
    text TEXT NOT NULL, data TEXT, max_pain REAL,
    PRIMARY KEY (day, symbol, side)
)
"""


def config() -> dict[str, Any]:
    try:
        return {**DEFAULTS, **settings.section("option_ideas")}
    except KeyError:
        return dict(DEFAULTS)


def ensure_schema(db) -> None:
    db.executescript(SCHEMA)


def bs_delta(spot: float, strike: float, years: float, iv: float, call: bool) -> float | None:
    if spot <= 0 or strike <= 0 or years <= 0 or iv <= 0:
        return None
    d1 = (math.log(spot / strike) + 0.5 * iv * iv * years) / (iv * math.sqrt(years))
    cdf = 0.5 * (1 + math.erf(d1 / math.sqrt(2)))
    return cdf if call else cdf - 1


def _contracts(entry: dict[str, Any], side: str, spot: float) -> list[dict[str, Any]]:
    out = []
    for strike, item in entry[side].items():
        price = vol._price(item)
        if price is None or price <= 0:
            continue
        delta = vol._number(item.get("delta"))
        if delta is None or delta == 0:
            iv = vol._iv(item)
            delta = bs_delta(spot, strike, max(entry["days"] or 1, 1) / 365, iv or 0, side == "call")
        if delta is None:
            continue
        out.append({"strike": float(strike), "mid": round(price, 2), "delta": round(delta, 3),
                    "oi": vol._number(item.get("openInterest")) or 0})
    return sorted(out, key=lambda c: c["strike"])


def _expiry(chain: dict[str, Any], cfg: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
    usable = [(e, d) for e, d in vol.expirations(chain).items()
              if d["days"] is not None and cfg["dte_min"] <= d["days"] <= cfg["dte_max"]]
    if not usable:
        return None
    return min(usable, key=lambda pair: (abs(pair[1]["days"] - cfg["dte_target"]), pair[1]["days"]))


def max_pain(entry: dict[str, Any]) -> float | None:
    """The strike where all open calls and puts of one expiry are worth the least in total at expiry."""
    calls = {k: vol._number(v.get("openInterest")) or 0 for k, v in entry["call"].items()}
    puts = {k: vol._number(v.get("openInterest")) or 0 for k, v in entry["put"].items()}
    strikes = sorted(set(calls) | set(puts))
    if not strikes or not (sum(calls.values()) + sum(puts.values())):
        return None

    def paid(price: float) -> float:
        return (sum(oi * max(price - k, 0) for k, oi in calls.items())
                + sum(oi * max(k - price, 0) for k, oi in puts.items()))

    return min(strikes, key=paid)


def short_put(chain: dict[str, Any], cfg: dict[str, Any] | None = None) -> dict[str, Any] | None:
    cfg = cfg or config()
    spot = vol._spot(chain)
    picked = _expiry(chain, cfg)
    if not spot or not picked:
        return None
    expiry, entry = picked
    puts = [c for c in _contracts(entry, "put", spot) if c["strike"] < spot]
    if not puts:
        return None
    put = min(puts, key=lambda c: abs(abs(c["delta"]) - cfg["target_delta"]))
    credit = put["mid"]
    risk = put["strike"] - credit
    return {"side": "bullish", "kind": "short put", "expiry": expiry, "days": int(entry["days"]),
            "strike": put["strike"], "credit": credit, "delta": put["delta"], "breakeven": round(put["strike"] - credit, 2),
            "return_on_risk": round(credit / risk * 100, 1) if risk > 0 else None,
            "chance_otm": round((1 - abs(put["delta"])) * 100), "max_pain": max_pain(entry), "spot": spot}


def bear_call_spread(chain: dict[str, Any], cfg: dict[str, Any] | None = None) -> dict[str, Any] | None:
    cfg = cfg or config()
    spot = vol._spot(chain)
    picked = _expiry(chain, cfg)
    if not spot or not picked:
        return None
    expiry, entry = picked
    calls = [c for c in _contracts(entry, "call", spot) if c["strike"] > spot]
    if len(calls) < 2:
        return None
    short = min(calls, key=lambda c: abs(c["delta"] - cfg["target_delta"]))
    higher = [c for c in calls if c["strike"] >= short["strike"] + spot * cfg["width_pct"] / 100]
    if not higher:
        return None
    long_ = higher[0]
    credit = round(short["mid"] - long_["mid"], 2)
    width = long_["strike"] - short["strike"]
    if credit <= 0 or credit >= width:
        return None
    return {"side": "bearish", "kind": "bear call spread", "expiry": expiry, "days": int(entry["days"]),
            "strike": short["strike"], "long_strike": long_["strike"], "credit": credit, "delta": short["delta"],
            "breakeven": round(short["strike"] + credit, 2), "max_loss": round(width - credit, 2),
            "return_on_risk": round(credit / (width - credit) * 100, 1),
            "chance_otm": round((1 - short["delta"]) * 100), "max_pain": max_pain(entry), "spot": spot}


def describe(idea: dict[str, Any]) -> str:
    when = f"{idea['expiry']} ({idea['days']}d)"
    if idea["kind"] == "short put":
        legs = f"sell {idea['strike']:g}P {when} for {idea['credit']:.2f}"
    else:
        legs = f"sell {idea['strike']:g}/{idea['long_strike']:g}C spread {when} for {idea['credit']:.2f}"
    pain = f", max pain {idea['max_pain']:g}" if idea.get("max_pain") else ""
    return (f"{legs}: Δ{abs(idea['delta']):.2f}, ~{idea['chance_otm']}% expires worthless, "
            f"{idea['return_on_risk']}% on risk, breakeven {idea['breakeven']:g}{pain}")


def refresh(path: Path, symbols: list[str], fetch: Callable[[str], dict[str, Any]], *, source: str = "",
            now: datetime | None = None) -> dict[str, str]:
    """Fetch each symbol's chain once and save today's short-put and bear-call-spread ideas."""
    cfg = config()
    moment = now or datetime.now(timezone.utc)
    day = vol.market_day(moment)
    results: dict[str, str] = {}
    for symbol in list(dict.fromkeys(s.upper() for s in symbols if s))[: int(cfg["max_symbols"])]:
        try:
            chain = fetch(symbol)
            ideas = [i for i in (short_put(chain, cfg), bear_call_spread(chain, cfg)) if i]
        except Exception as error:  # noqa: BLE001 - one symbol never stops the rest
            results[symbol] = f"{type(error).__name__}: {error}"[:200]
            continue
        with closing(medallion.connect(path)) as db:
            ensure_schema(db)
            db.executemany("INSERT OR REPLACE INTO option_ideas VALUES (?,?,?,?,?,?,?,?)",
                           [(day, symbol, i["side"], moment.isoformat(timespec="seconds"), source, describe(i),
                             json.dumps(i), i.get("max_pain")) for i in ideas])
            db.commit()
        results[symbol] = f"{len(ideas)} ideas" if ideas else "no expiry or strikes fit"
    return results


def latest(path: Path, symbols: list[str], *, max_age_days: int = 3) -> dict[tuple[str, str], dict[str, Any]]:
    """{(symbol, 'bullish'|'bearish'): {"text", "max_pain", "day"}} from the newest saved day per symbol."""
    wanted = sorted({s.upper() for s in symbols if s})
    if not wanted:
        return {}
    since = (datetime.now(timezone.utc).date().toordinal() - max_age_days)
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        rows = db.execute(f"SELECT symbol, side, day, text, max_pain FROM option_ideas WHERE symbol IN "
                          f"({','.join('?' * len(wanted))}) ORDER BY day", wanted).fetchall()
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for symbol, side, day, text, pain in rows:
        if datetime.fromisoformat(day).date().toordinal() >= since:
            out[(symbol, side)] = {"text": text, "max_pain": pain, "day": day}
    return out
