"""Price signals for each call: the stock's own recent move and its daily range, before the call.

* **Momentum.** The stock's return over the `momentum_days` sessions up to the last close before the
  call, signed by the call's direction: a long after a rise, or a short after a fall, is *with* the move.
  Beyond ±`momentum_strong_pct` it is *strongly* with or against.
* **Daily range.** The 14-session average true range as a % of that close: under `stock_vol_low_pct`,
  between, or over `stock_vol_high_pct`.

Both come from the close *before* the call's day (like the market regime), so a call never looks better
because of the day it was made. Signal lab tests them like any other signal, and the evidence score only
uses a bucket once it holds up on newer calls.
"""

from __future__ import annotations

from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from trade_ideas.core import settings

ATR_DAYS = 14
MAX_AGE_DAYS = 7  # a last close older than this (calendar days) is too stale to tag
MOMENTUM_ORDER = ["strongly against", "against", "with", "strongly with"]
VOL_ORDER = ["under {low:g}%", "{low:g}-{high:g}%", "over {high:g}%"]


def _cfg(cfg: dict[str, Any] | None = None) -> dict[str, float]:
    cfg = cfg or settings.edge()
    return {"days": int(cfg.get("momentum_days", 20)), "strong": float(cfg.get("momentum_strong_pct", 5.0)),
            "low": float(cfg.get("stock_vol_low_pct", 2.0)), "high": float(cfg.get("stock_vol_high_pct", 4.0))}


def vol_labels(cfg: dict[str, Any] | None = None) -> list[str]:
    """The daily-range buckets, lowest first, with the configured thresholds in their names."""
    c = _cfg(cfg)
    return [label.format(low=c["low"], high=c["high"]) for label in VOL_ORDER]


def table(bars: pd.DataFrame, cfg: dict[str, Any] | None = None) -> pd.DataFrame:
    """One row per symbol and close: ``ret_pct`` over the momentum window and ``atr_pct``, as of that close."""
    cols = ["symbol", "bar_date", "ret_pct", "atr_pct"]
    if bars is None or bars.empty or "close" not in bars:
        return pd.DataFrame(columns=cols)
    days = _cfg(cfg)["days"]
    parts = []
    for symbol, group in bars.groupby("symbol"):
        group = group.sort_values("bar_date").drop_duplicates("bar_date", keep="last")
        close = group["close"].astype(float).reset_index(drop=True)
        ret = (close / close.shift(days) - 1) * 100
        if {"high", "low"}.issubset(group.columns):
            high, low = group["high"].astype(float).reset_index(drop=True), group["low"].astype(float).reset_index(drop=True)
            prev = close.shift(1)
            true_range = pd.concat([high - low, (high - prev).abs(), (low - prev).abs()], axis=1).max(axis=1)
            true_range[prev.isna()] = np.nan  # the first bar has no previous close
            atr = true_range.rolling(ATR_DAYS, min_periods=ATR_DAYS).mean() / close * 100
        else:
            atr = pd.Series(np.nan, index=close.index)
        parts.append(pd.DataFrame({"symbol": str(symbol), "bar_date": group["bar_date"].astype(str).to_numpy(),
                                   "ret_pct": ret.to_numpy(), "atr_pct": atr.to_numpy()}))
    return pd.concat(parts, ignore_index=True)[cols] if parts else pd.DataFrame(columns=cols)


def momentum_bucket(ret_pct: float | None, direction: int, strong: float) -> str:
    if ret_pct is None or not np.isfinite(ret_pct) or not direction:
        return "unknown"
    aligned = ret_pct * (1 if direction > 0 else -1)
    if aligned >= strong:
        return "strongly with"
    if aligned >= 0:
        return "with"
    return "against" if aligned > -strong else "strongly against"


def vol_bucket(atr_pct: float | None, cfg: dict[str, Any] | None = None) -> str:
    if atr_pct is None or not np.isfinite(atr_pct):
        return "unknown"
    c, labels = _cfg(cfg), vol_labels(cfg)
    return labels[0] if atr_pct < c["low"] else labels[2] if atr_pct > c["high"] else labels[1]


def tag(prices: pd.DataFrame | None, tickers, days, directions,
        cfg: dict[str, Any] | None = None) -> tuple[list[str], list[str]]:
    """Per call: (momentum, stock_vol) from the symbol's last close strictly before the call's day."""
    tickers, days, directions = list(tickers), [str(d)[:10] for d in days], list(directions)
    if prices is None or prices.empty:
        return ["unknown"] * len(tickers), ["unknown"] * len(tickers)
    c = _cfg(cfg)
    # Per symbol: sorted close dates, and the momentum and range at each (built once, not per call).
    by_symbol = {}
    for symbol, group in prices.groupby("symbol"):
        group = group.sort_values("bar_date")
        by_symbol[str(symbol).upper()] = (group["bar_date"].astype(str).str[:10].to_numpy(),
                                          group["ret_pct"].to_numpy(dtype=float), group["atr_pct"].to_numpy(dtype=float))
    momentum, vol = [], []
    for ticker, day, direction in zip(tickers, days, directions):
        found = by_symbol.get(str(ticker or "").upper())
        position = -1 if found is None else int(np.searchsorted(found[0], day)) - 1
        try:
            stale = position < 0 or (date.fromisoformat(day).toordinal()
                                     - date.fromisoformat(found[0][position]).toordinal()) > MAX_AGE_DAYS
        except ValueError:  # a call or bar with no usable date
            stale = True
        if stale:
            momentum.append("unknown")
            vol.append("unknown")
            continue
        ret, atr = found[1][position], found[2][position]
        momentum.append(momentum_bucket(None if pd.isna(ret) else float(ret), int(direction or 0), c["strong"]))
        vol.append(vol_bucket(None if pd.isna(atr) else float(atr), cfg))
    return momentum, vol
