"""The levels you draw, computed from cached bars: VWAP, volume profile and the Fibonacci retracement pocket.

* **VWAP**: the latest session's volume-weighted average price, from 5-minute bars (typical price x volume).
* **Volume profile** over the last `[levels] profile_sessions` sessions: volume binned by price. The **point
  of control** (POC) is the busiest price; the **value area** is the band around it holding 70% of the volume.
* **Fibonacci pocket**: the 0.705-0.886 retracement of the swing over the last `[levels] swing_days` daily
  bars, measured from the high for a long (a pullback into the pocket) and from the low for a short.

Order flow (CVD, resting size) isn't in cached bars, so it isn't here: those still need Bookmap. A level counts
as "at" when the price is inside the pocket or the value area edge, or within `[levels] near_pct`% of VWAP or
the POC.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from trade_ideas.core import settings

DEFAULTS: dict[str, Any] = {"profile_sessions": 5, "bins": 40, "value_area": 0.70, "swing_days": 20,
                            "pocket": [0.705, 0.886], "near_pct": 0.5}


def config() -> dict[str, Any]:
    try:
        return {**DEFAULTS, **settings.section("levels")}
    except KeyError:
        return dict(DEFAULTS)


def _sessions(bars: pd.DataFrame) -> pd.Series:
    """New York trading date of each 5-minute bar."""
    return pd.to_datetime(bars["ts"], utc=True).dt.tz_convert("America/New_York").dt.date


def vwap(bars: pd.DataFrame) -> float | None:
    """The latest session's VWAP (bars with no volume are skipped)."""
    if bars.empty:
        return None
    days = _sessions(bars)
    last = bars[days == days.max()]
    last = last[last["volume"] > 0]
    if last.empty:
        return None
    typical = (last["high"] + last["low"] + last["close"]) / 3
    return round(float((typical * last["volume"]).sum() / last["volume"].sum()), 2)


def volume_profile(bars: pd.DataFrame, cfg: dict[str, Any] | None = None) -> dict[str, float] | None:
    """{"poc", "va_low", "va_high"} over the last `profile_sessions` sessions."""
    cfg = cfg or config()
    if bars.empty:
        return None
    days = _sessions(bars)
    keep = sorted(set(days))[-int(cfg["profile_sessions"]):]
    recent = bars[days.isin(keep) & (bars["volume"] > 0)]
    if len(recent) < 10:
        return None
    typical = ((recent["high"] + recent["low"] + recent["close"]) / 3).to_numpy()
    volume = recent["volume"].to_numpy(dtype=float)
    low, high = float(typical.min()), float(typical.max())
    if high <= low:
        return None
    edges = np.linspace(low, high, int(cfg["bins"]) + 1)
    hist, _ = np.histogram(typical, bins=edges, weights=volume)
    centers = (edges[:-1] + edges[1:]) / 2
    poc = int(hist.argmax())
    lo = hi = poc
    target = hist.sum() * float(cfg["value_area"])
    total = hist[poc]
    while total < target and (lo > 0 or hi < len(hist) - 1):
        below = hist[lo - 1] if lo > 0 else -1
        above = hist[hi + 1] if hi < len(hist) - 1 else -1
        if above >= below:
            hi += 1
            total += hist[hi]
        else:
            lo -= 1
            total += hist[lo]
    return {"poc": round(float(centers[poc]), 2), "va_low": round(float(edges[lo]), 2),
            "va_high": round(float(edges[hi + 1]), 2)}


def fib_pocket(daily: pd.DataFrame, side: str, cfg: dict[str, Any] | None = None) -> tuple[float, float] | None:
    """(low, high) of the 0.705-0.886 retracement of the recent swing: below the high for a long, above the low
    for a short."""
    cfg = cfg or config()
    recent = daily.sort_values("bar_date").tail(int(cfg["swing_days"]))
    if len(recent) < 5:
        return None
    high, low = float(recent["high"].max()), float(recent["low"].min())
    span = high - low
    if span <= 0:
        return None
    a, b = (float(x) for x in cfg["pocket"])
    if side == "long":
        return round(high - b * span, 2), round(high - a * span, 2)
    if side == "short":
        return round(low + a * span, 2), round(low + b * span, 2)
    return None


def compute(intraday: pd.DataFrame, daily: pd.DataFrame, side: str | None, price: float | None,
            cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """All levels for one symbol, plus `text` for the Setups column and `at` (the levels the price is at)."""
    cfg = cfg or config()
    out: dict[str, Any] = {"vwap": vwap(intraday), "profile": volume_profile(intraday, cfg),
                           "pocket": fib_pocket(daily, side or "", cfg) if side else None, "at": []}
    if price and out["vwap"] and abs(out["vwap"] / price - 1) > 0.25:
        out["vwap"] = out["profile"] = None  # cached bars are another instrument (or stale), not this price
    near = float(cfg["near_pct"]) / 100
    if price:
        if out["vwap"] and abs(price - out["vwap"]) <= price * near:
            out["at"].append("VWAP")
        if out["profile"] and abs(price - out["profile"]["poc"]) <= price * near:
            out["at"].append("POC")
        if out["pocket"] and out["pocket"][0] <= price <= out["pocket"][1]:
            out["at"].append("fib pocket")
    parts = []
    if out["vwap"]:
        parts.append(f"VWAP {out['vwap']:g}")
    if out["profile"]:
        p = out["profile"]
        parts.append(f"POC {p['poc']:g} (value {p['va_low']:g}-{p['va_high']:g})")
    if out["pocket"]:
        parts.append(f"fib pocket {out['pocket'][0]:g}-{out['pocket'][1]:g}")
    out["text"] = (("✓ at " + ", ".join(out["at"]) + " · ") if out["at"] else "") + " · ".join(parts)
    return out
