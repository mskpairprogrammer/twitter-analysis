"""IPO base template: where a recent IPO stands against its offer price and its day-1 high, and what past IPOs
did after reaching the same spot.

New listings tend to follow a few paths: they hold above the offer price, or dip under it and later win it
back, or clear the high of their first day. The offer price comes from Nasdaq's IPO calendar (saved by
``core.catalysts``), the bars from the app's own price cache.

For an idea on a recent IPO, the template gives its stage today and compares it with every saved IPO that
reached the same stage by the same path (with or without an earlier dip under the offer): what each did 10
and 20 sessions after the day it first got there. Only IPOs whose 20 sessions had ended before today count,
so the comparison never uses a future price. With a handful of past IPOs the spread is shown, not hidden.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from trade_ideas.core import settings

DEFAULTS: dict[str, Any] = {"ipo_recent_days": 120, "ipo_horizons": [10, 20], "ipo_compare_max": 60}
LISTING_GAP_DAYS = 7  # the first cached bar must be this close to the pricing day, or the start is missing

STAGES = {
    "holding": "holding above the offer",
    "under": "under the offer",
    "reclaimed": "reclaimed the offer",
    "above_day1": "above its day-1 high",
    "below_day1": "below its day-1 high",
}


def config(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    if cfg is None:
        try:
            cfg = settings.section("fractal")
        except KeyError:
            cfg = {}
    merged = {**DEFAULTS, **(cfg or {})}
    merged["ipo_horizons"] = [int(h) for h in merged["ipo_horizons"]]
    return merged


@dataclass(frozen=True)
class Path:
    symbol: str
    listed: str                 # first session
    sessions: int               # sessions traded so far (the first counts as 1)
    offer: float | None
    day1_high: float
    close: float
    low_since: float
    undercut: bool              # traded under the offer at some point
    stage: str                  # a key of STAGES
    stage_since: int            # sessions since it reached this stage (by this path)

    @property
    def key(self) -> str:
        """The stage plus how it got there: a reclaim and a hold are different paths to the same price."""
        if self.stage == "above_day1" and self.offer is not None:
            return "above_day1_after_dip" if self.undercut else "above_day1_no_dip"
        return self.stage

    def text(self) -> str:
        parts = [f"IPO {self.sessions} sessions ago"]
        if self.offer is not None:
            parts.append(f"offer {self.offer:,.2f}")
            if self.undercut:
                parts.append(f"dipped to {self.low_since:,.2f}")
        else:
            parts.append("offer price not saved")
        gap = (self.close / self.day1_high - 1) * 100 if self.day1_high else 0.0
        parts.append(f"day-1 high {self.day1_high:,.2f} ({gap:+.0f}%)")
        return f"{STAGES[self.stage]} · " + " · ".join(parts)


def _stages(frame: pd.DataFrame, offer: float | None) -> tuple[list[str], list[bool]]:
    """Stage and 'has dipped under the offer' at each close, from the listing on."""
    day1 = float(frame["high"].iloc[0]) if "high" in frame and pd.notna(frame["high"].iloc[0]) else float(frame["close"].iloc[0])
    lows = frame["low"].astype(float).fillna(frame["close"].astype(float)) if "low" in frame else frame["close"].astype(float)
    stages, dipped, undercut = [], [], False
    for low, close in zip(lows, frame["close"].astype(float)):
        if offer is not None and low < offer:
            undercut = True
        if close > day1:
            stage = "above_day1"
        elif offer is None:
            stage = "below_day1"
        elif close < offer:
            stage = "under"
        else:
            stage = "reclaimed" if undercut else "holding"
        stages.append(stage)
        dipped.append(undercut)
    return stages, dipped


def _listing(bars: pd.DataFrame | None, priced: str) -> pd.DataFrame | None:
    if bars is None or bars.empty:
        return None
    frame = bars.sort_values("bar_date").drop_duplicates("bar_date", keep="last")
    frame = frame[frame["bar_date"].astype(str) >= str(priced)[:10]].reset_index(drop=True)
    if frame.empty:
        return None
    gap = date.fromisoformat(str(frame["bar_date"].iloc[0])[:10]) - date.fromisoformat(str(priced)[:10])
    return frame if gap.days <= LISTING_GAP_DAYS else None


def _key(stage: str, dipped: bool, offer: float | None) -> str:
    if stage == "above_day1" and offer is not None:
        return "above_day1_after_dip" if dipped else "above_day1_no_dip"
    return stage


def path_of(symbol: str, bars: pd.DataFrame | None, priced: str, offer: float | None, *,
            as_of: str | None = None) -> Path | None:
    """The IPO's path up to the last close before `as_of` (every bar when None)."""
    frame = _listing(bars, priced)
    if frame is None:
        return None
    if as_of is not None:
        frame = frame[frame["bar_date"].astype(str) < str(as_of)[:10]].reset_index(drop=True)
        if frame.empty:
            return None
    stages, dipped = _stages(frame, offer)
    keys = [_key(s, d, offer) for s, d in zip(stages, dipped)]
    since = 1
    while since < len(keys) and keys[-since - 1] == keys[-1]:
        since += 1
    lows = frame["low"].astype(float).fillna(frame["close"].astype(float)) if "low" in frame else frame["close"].astype(float)
    day1 = float(frame["high"].iloc[0]) if "high" in frame and pd.notna(frame["high"].iloc[0]) else float(frame["close"].iloc[0])
    return Path(symbol, str(frame["bar_date"].iloc[0]), len(frame), offer, day1, float(frame["close"].iloc[-1]),
                float(lows.min()), bool(dipped[-1]), stages[-1], since)


@dataclass(frozen=True)
class Comparison:
    key: str
    horizons: tuple[int, ...]
    rows: pd.DataFrame = field(default_factory=pd.DataFrame)  # symbol, reached (day), session, ret_<h>d

    @property
    def count(self) -> int:
        return len(self.rows)

    def note(self) -> str:
        if self.rows.empty:
            return "No saved IPO reached this stage by the same path with 20 sessions after it yet."
        parts = []
        for h in self.horizons:
            values = self.rows[f"ret_{h}d"].dropna().astype(float)
            if len(values):
                parts.append(f"{h} sessions later median {values.median():+.1f}% "
                             f"({values.min():+.1f}% to {values.max():+.1f}%), {int((values > 0).sum())}/{len(values)} up")
        return f"{self.count} past IPOs reached this stage the same way: " + "; ".join(parts) + "."


def compare(path: Path, deals: list[tuple], bars: pd.DataFrame, *, today: str | None = None,
            cfg: dict[str, Any] | None = None) -> Comparison:
    """Past IPOs that reached `path`'s stage by the same path, and what they did afterwards.

    `deals` is ``catalysts.ipo_deals`` (symbol, priced day, offer, company). An IPO counts from the first close
    it reached the stage; its longest horizon has to have ended before `today`."""
    c = config(cfg)
    horizons = tuple(c["ipo_horizons"])
    longest = max(horizons)
    today = str(today or date.today().isoformat())[:10]
    by_symbol = {str(s): g for s, g in bars.groupby("symbol")} if bars is not None and not bars.empty else {}
    rows = []
    for symbol, priced, offer, _company in deals:
        if symbol == path.symbol:
            continue
        offer = None if offer is None or pd.isna(offer) else float(offer)
        if (offer is None) != (path.offer is None):
            continue  # a template with an offer price compares with IPOs that have one, and vice versa
        frame = _listing(by_symbol.get(str(symbol)), priced)
        if frame is None:
            continue
        stages, dipped = _stages(frame, offer)
        keys = [_key(s, d, offer) for s, d in zip(stages, dipped)]
        if path.key not in keys:
            continue
        first = keys.index(path.key)
        if first + longest >= len(frame) or str(frame["bar_date"].iloc[first + longest]) >= today:
            continue
        close = frame["close"].astype(float).to_numpy()
        rows.append({"symbol": symbol, "reached": str(frame["bar_date"].iloc[first]), "session": first + 1,
                     **{f"ret_{h}d": round((close[first + h] / close[first] - 1) * 100, 2) for h in horizons}})
    return Comparison(path.key, horizons, pd.DataFrame(rows))


def recent(deals: list[tuple], today: str | None = None, cfg: dict[str, Any] | None = None) -> dict[str, tuple[str, float | None]]:
    """``{symbol: (priced day, offer)}`` for IPOs priced within `ipo_recent_days`."""
    c = config(cfg)
    today = date.fromisoformat(str(today or date.today().isoformat())[:10])
    out = {}
    for symbol, priced, offer, _company in deals:
        try:
            age = (today - date.fromisoformat(str(priced)[:10])).days
        except ValueError:
            continue
        if 0 <= age <= int(c["ipo_recent_days"]):
            out[str(symbol)] = (str(priced)[:10], None if offer is None or pd.isna(offer) else float(offer))
    return out


def compare_symbols(deals: list[tuple], cfg: dict[str, Any] | None = None) -> list[str]:
    """The newest `ipo_compare_max` saved IPOs: their prices are refreshed with the ideas, for comparisons."""
    return [str(d[0]) for d in deals[: int(config(cfg)["ipo_compare_max"])]]


def returns_spread(rows: pd.DataFrame, horizon: int) -> dict[str, float] | None:
    column = f"ret_{horizon}d"
    if rows is None or rows.empty or column not in rows:
        return None
    values = rows[column].dropna().astype(float)
    if values.empty:
        return None
    return {"median": float(values.median()), "low": float(np.percentile(values, 25)),
            "high": float(np.percentile(values, 75)), "up": int((values > 0).sum()), "n": len(values)}
