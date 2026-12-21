"""The pullback check: a daily-bar version of the order-flow pullback from the Robbins Cup video
(Chris Creamer on IQCapital, "the strategy that won the Robbins Cup").

The video trades index futures intraday: gamma regime before the open, buy only at a discount inside the
0.705-0.886 retracement, enter when sellers fail there (absorption), stop below the failure, target the last
swing. Order flow (delta, bid/ask imbalances) isn't in daily bars, so each step here uses what a daily bar can
show. Everything comes from bars up to the close being judged, never a later one.

1. **Environment.** The stock is trending the trade's way: the close is above its `trend_ma`-day average and
   that average is higher than `slope_days` sessions ago (the mirror image for a short). A stock without a
   trend is the video's "balanced market" and fails. The gamma regime is shown as context where a snapshot
   exists (edge/gamma.py), but it isn't scored: there is no gamma history to test it on.
2. **Location.** The swing over the last `swing_days` bars (low then high for a long). The price must be
   inside the 0.705-0.886 retracement of it (the "pocket") and below the value the move built (volume
   profile of the `profile_days` bars up to the swing high, 70% of the volume), which is the video's
   "discount". The high must be at least `min_pullback_bars` bars back, so the pullback has some structure. A close beyond the 0.886 level
   cancels the idea.
3. **Confirmation** (the stand-in for absorption). A *test bar* in the last `confirm_days` bars whose low
   reached the pocket, with a lower wick of at least `wick_share` of its range, volume at least `vol_mult`
   times the average of the 20 bars before it, and a close in the upper half of its range: sellers pushed in
   and failed. A later bar that holds above the test bar's low and closes up is the second failure
   ("double failure"); the test bar alone is a "single failure".
4. **Plan.** Entry at the last close, stop `stop_atr` ATRs beyond the test bar's low (the whole pocket's far
   edge without a test bar), target the swing high. The reward:risk must be at least `min_rr` (the video
   aims for 1.5-2R).

**Pass** needs all four with a double failure. **Partial**: trending and in the pocket (not broken), but
something is missing. **Fail**: anything else.

`backtest` replays the rule on every cached stock: enter at the next open after a pass, exit at the stop
(at the open when a bar gaps past it), the target (from the bar after the fill on) or after `hold_days`
bars at the close. A bar that touches both counts as a stop.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from trade_ideas.core import settings

DEFAULTS: dict[str, Any] = {
    "trend_ma": 50, "slope_ma": 20, "slope_days": 10, "swing_days": 20, "pocket": [0.705, 0.886],
    "profile_days": 20, "bins": 30, "value_area": 0.70, "min_pullback_bars": 3, "confirm_days": 3,
    "wick_share": 0.4, "vol_mult": 1.2, "stop_atr": 0.1, "min_rr": 1.5, "hold_days": 15,
    "loss_streak": 3, "streak_days": 30,
}
VERDICTS = ["fail", "partial", "pass"]  # least to most, for Signal lab
ATR_DAYS = 14


def config(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    if cfg is not None:
        return {**DEFAULTS, **cfg}
    try:
        return {**DEFAULTS, **settings.section("pullback")}
    except KeyError:
        return dict(DEFAULTS)


def min_bars(cfg: dict[str, Any] | None = None) -> int:
    """Bars a check needs before the judged close."""
    c = config(cfg)
    return max(int(c["trend_ma"]), int(c["slope_ma"]) + int(c["slope_days"]),
               int(c["swing_days"]) + int(c["profile_days"]), 21 + int(c["confirm_days"])) + 1


@dataclass
class Check:
    verdict: str                        # pass | partial | fail | n/a
    side: str
    trend: bool = False
    location: str | None = None         # discount | value | premium (vs the daily value area)
    in_pocket: bool = False
    broken: bool = False                # closed beyond the 0.886 level
    confirmation: str = "none"          # double failure | single failure | none
    entry: float | None = None
    stop: float | None = None
    target: float | None = None
    rr: float | None = None
    pocket: tuple[float, float] | None = None
    value: tuple[float, float] | None = None
    missing: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        """One line for the Setups column."""
        if self.verdict == "n/a":
            return ""
        label = {"pass": "✅ Pass", "partial": "🟡 Partial", "fail": "❌ Fail"}[self.verdict]
        if self.verdict == "pass":
            return f"{label}: in pocket, {self.location}, {self.confirmation}, {self.rr:.1f}R"
        return f"{label}: " + ", ".join(self.missing[:3]) if self.missing else label

    def journal_fields(self) -> dict[str, str]:
        """The Trade journal checklist fields this check can fill (see flow_journal.CHECKLIST)."""
        out: dict[str, str] = {}
        if self.location:
            out["location"] = self.location
        if self.pocket is not None:
            out["fib_pocket"] = "yes" if self.in_pocket else "no"
            out["confirmation"] = self.confirmation
        return out


def _arrays(bars: pd.DataFrame) -> dict[str, np.ndarray]:
    ordered = bars.sort_values("bar_date")
    return {k: ordered[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close", "volume")} | {
        "bar_date": ordered["bar_date"].astype(str).str[:10].to_numpy()}


def _atr(h: np.ndarray, l: np.ndarray, c: np.ndarray, end: int) -> float | None:
    """Average true range of the `ATR_DAYS` bars ending at `end` (inclusive)."""
    start = end - ATR_DAYS + 1
    if start < 1:
        return None
    prev = c[start - 1:end]
    tr = np.maximum(h[start:end + 1], prev) - np.minimum(l[start:end + 1], prev)
    value = float(np.nanmean(tr))
    return value if value > 0 else None


def value_area(h: np.ndarray, l: np.ndarray, c: np.ndarray, v: np.ndarray, cfg: dict[str, Any]
               ) -> tuple[float, float] | None:
    """(low, high) of the band around the busiest price holding `value_area` of the volume (daily bars)."""
    typical = (h + l + c) / 3
    keep = np.isfinite(typical) & np.isfinite(v) & (v > 0)
    typical, v = typical[keep], v[keep]
    if len(typical) < 5 or typical.max() <= typical.min():
        return None
    edges = np.linspace(typical.min(), typical.max(), int(cfg["bins"]) + 1)
    hist, _ = np.histogram(typical, bins=edges, weights=v)
    lo = hi = int(hist.argmax())
    total, target = hist[lo], hist.sum() * float(cfg["value_area"])
    while total < target and (lo > 0 or hi < len(hist) - 1):
        below = hist[lo - 1] if lo > 0 else -1
        above = hist[hi + 1] if hi < len(hist) - 1 else -1
        if above >= below:
            hi += 1
            total += hist[hi]
        else:
            lo -= 1
            total += hist[lo]
    return float(edges[lo]), float(edges[hi + 1])


def check_arrays(a: dict[str, np.ndarray], end: int, side: str, cfg: dict[str, Any] | None = None,
                 price: float | None = None) -> Check:
    """The check as of bar `end` (inclusive) of the arrays from `_arrays`. `price` replaces that close (live)."""
    c_ = config(cfg)
    if side not in ("long", "short") or end + 1 < min_bars(c_):
        return Check("n/a", side)
    sign = 1 if side == "long" else -1
    o, h, l, c, v = a["open"], a["high"], a["low"], a["close"], a["volume"]
    last = float(price) if price else float(c[end])
    out = Check("fail", side, entry=round(last, 2))

    # 1. Environment
    ma = float(np.mean(c[end - int(c_["trend_ma"]) + 1:end + 1]))
    slope_now = float(np.mean(c[end - int(c_["slope_ma"]) + 1:end + 1]))
    then = end - int(c_["slope_days"])
    slope_then = float(np.mean(c[then - int(c_["slope_ma"]) + 1:then + 1]))
    out.trend = (last - ma) * sign > 0 and (slope_now - slope_then) * sign > 0
    if not out.trend:
        out.missing.append("no trend your way")

    # 2. Location
    s = end - int(c_["swing_days"]) + 1
    hs, ls = h[s:end + 1], l[s:end + 1]
    if sign > 0:
        ext = int(np.nanargmax(hs))
        far = float(np.nanmin(ls[:ext + 1]))
        near = float(hs[ext])
    else:
        ext = int(np.nanargmin(ls))
        far = float(np.nanmax(hs[:ext + 1]))
        near = float(ls[ext])
    span = (near - far) * sign
    a_, b_ = (float(x) for x in c_["pocket"])
    if span > 0:
        p1, p2 = near - sign * a_ * span, near - sign * b_ * span   # shallow edge, deep edge
        out.pocket = (round(min(p1, p2), 2), round(max(p1, p2), 2))
        out.broken = (last - p2) * sign < 0
        out.in_pocket = not out.broken and (last - p1) * sign <= 0
    bars_since = (end - s) - ext
    if out.pocket is None or not out.in_pocket:
        out.missing.append("broke below 0.886" if out.broken and sign > 0 else "broke above 0.886" if out.broken
                           else "not in the 0.705-0.886 pocket")
    elif bars_since < int(c_["min_pullback_bars"]):
        out.missing.append("pullback too new")
    top = s + ext  # the value the pullback left: profile of the bars up to the swing extreme
    p = top - int(c_["profile_days"]) + 1
    va = value_area(h[p:top + 1], l[p:top + 1], c[p:top + 1], v[p:top + 1], c_)
    if va:
        out.value = (round(va[0], 2), round(va[1], 2))
        below, above = last < va[0], last > va[1]
        out.location = ("discount" if below else "premium" if above else "value") if sign > 0 else \
            ("discount" if above else "premium" if below else "value")
        if out.location != "discount":
            out.missing.append(f"at {out.location}, not discount")
    else:
        out.missing.append("no value area")

    # 3. Confirmation: the newest qualifying test bar in the last `confirm_days` bars
    test = None
    if out.pocket is not None:
        shallow = near - sign * a_ * span
        for i in range(end, end - int(c_["confirm_days"]), -1):
            rng = h[i] - l[i]
            if rng <= 0 or i < 21:
                continue
            wick = (min(o[i], c[i]) - l[i]) if sign > 0 else (h[i] - max(o[i], c[i]))
            reach = (l[i] <= shallow) if sign > 0 else (h[i] >= shallow)
            avg_vol = float(np.nanmean(v[i - 20:i]))
            upper = (c[i] - l[i]) / rng >= 0.5 if sign > 0 else (h[i] - c[i]) / rng >= 0.5
            if reach and wick / rng >= float(c_["wick_share"]) and avg_vol > 0 and \
                    v[i] >= float(c_["vol_mult"]) * avg_vol and upper:
                test = i
                break
    if test is not None:
        out.confirmation = "single failure"
        for j in range(test + 1, end + 1):
            held = (l[j] > l[test]) if sign > 0 else (h[j] < h[test])
            closed_up = (c[j] - c[j - 1]) * sign > 0
            if held and closed_up:
                out.confirmation = "double failure"
                break
            if not held:
                out.confirmation = "none"  # the low was taken: the failure didn't hold
                break
    if out.confirmation != "double failure":
        out.missing.append("no second failure" if out.confirmation == "single failure" else "no seller failure yet")

    # 4. Plan
    atr = _atr(h, l, c, end)
    if out.pocket is not None and atr:
        anchor = (l[test] if sign > 0 else h[test]) if test is not None else near - sign * b_ * span
        out.stop = round(float(anchor) - sign * float(c_["stop_atr"]) * atr, 2)
        out.target = round(near, 2)
        risk, reward = (last - out.stop) * sign, (out.target - last) * sign
        out.rr = round(reward / risk, 2) if risk > 0 and reward > 0 else None
    if out.rr is None or out.rr < float(c_["min_rr"]):
        out.missing.append(f"reward under {float(c_['min_rr']):g}R" if out.rr is not None else "no room to target")

    if not out.missing:
        out.verdict = "pass"
    elif out.trend and out.in_pocket:
        out.verdict = "partial"
    return out


def check(daily: pd.DataFrame, side: str | None, price: float | None = None,
          cfg: dict[str, Any] | None = None) -> Check:
    """The check for one stock's daily bars (all of them up to the last close), and an optional live price."""
    if not side or daily is None or daily.empty:
        return Check("n/a", side or "")
    a = _arrays(daily)
    return check_arrays(a, len(a["close"]) - 1, side, cfg, price)


def tag(bars: pd.DataFrame | None, tickers, days, directions, cfg: dict[str, Any] | None = None) -> list[str]:
    """Per call: the check's verdict from the bars before the call's day (``unknown`` without enough bars)."""
    tickers, days, directions = list(tickers), [str(d)[:10] for d in days], list(directions)
    if bars is None or bars.empty:
        return ["unknown"] * len(tickers)
    c_ = config(cfg)
    by_symbol = {str(s): _arrays(g) for s, g in bars.groupby("symbol")}
    out = []
    for ticker, day, direction in zip(tickers, days, directions):
        a = by_symbol.get(str(ticker))
        if a is None or not direction or pd.isna(direction):
            out.append("unknown")
            continue
        end = int(np.searchsorted(a["bar_date"], day, side="left")) - 1
        result = check_arrays(a, end, "long" if int(direction) > 0 else "short", c_) if end >= 0 else None
        out.append(result.verdict if result is not None and result.verdict != "n/a" else "unknown")
    return out


def fields_before(bars: pd.DataFrame | None, side: str | None, day: str, cfg: dict[str, Any] | None = None
                  ) -> dict[str, str]:
    """The Trade journal checklist fields (location, fib_pocket, confirmation) from the daily bars before `day`:
    the close the trade was planned from, never the day's own bar."""
    if bars is None or bars.empty or side not in ("long", "short"):
        return {}
    a = _arrays(bars)
    end = int(np.searchsorted(a["bar_date"], str(day)[:10], side="left")) - 1
    return check_arrays(a, end, side, cfg).journal_fields() if end >= 0 else {}


def journal_fields(path, ticker: str, side: str | None, day: str) -> dict[str, str]:
    """`fields_before` for one ticker's cached daily bars (empty when there are none)."""
    from trade_ideas.core import market_data  # here: this module stays importable without the database

    try:
        return fields_before(market_data.load_bars(path, [ticker]), side, day)
    except Exception:  # noqa: BLE001 - the checklist is optional; a failure leaves it blank
        return {}


# ------------------------------------------------------------------ the rule on every cached stock


def _walk(a: dict[str, np.ndarray], fill: int, sign: int, stop: float, target: float, hold: int
          ) -> tuple[float, int, str]:
    """(exit price, exit bar, reason) from a fill at bar `fill`'s open."""
    o, h, l, c = a["open"], a["high"], a["low"], a["close"]
    last = len(c) - 1
    for j in range(fill, min(last, fill + hold) + 1):
        stop_hit = (l[j] <= stop) if sign > 0 else (h[j] >= stop)
        if stop_hit:
            gapped = j > fill and ((o[j] < stop) if sign > 0 else (o[j] > stop))
            return (float(o[j]) if gapped else stop), j, "stop"
        if j > fill and ((h[j] >= target) if sign > 0 else (l[j] <= target)):
            return target, j, "target"
    j = min(last, fill + hold)
    return float(c[j]), j, "time" if j == fill + hold else "open"


def _candidates(a: dict[str, np.ndarray], sign: int, c_: dict[str, Any]) -> np.ndarray:
    """Closes where a pass is possible at all (trend your way and a test-bar shape in the last `confirm_days`
    bars), so the full check only runs there. Same tests as `check_arrays`, minus the ones needing the swing."""
    o, h, l, c, v = (pd.Series(a[k]) for k in ("open", "high", "low", "close", "volume"))
    ma = c.rolling(int(c_["trend_ma"])).mean()
    slope = c.rolling(int(c_["slope_ma"])).mean()
    trend = ((c - ma) * sign > 0) & ((slope - slope.shift(int(c_["slope_days"]))) * sign > 0)
    rng = (h - l).where(h > l)
    wick = (pd.concat([o, c], axis=1).min(axis=1) - l) if sign > 0 else (h - pd.concat([o, c], axis=1).max(axis=1))
    upper = ((c - l) / rng >= 0.5) if sign > 0 else ((h - c) / rng >= 0.5)
    avg = v.shift(1).rolling(20).mean()
    shape = (wick / rng >= float(c_["wick_share"])) & upper & (v >= float(c_["vol_mult"]) * avg) & (avg > 0)
    recent = shape.astype(int).rolling(int(c_["confirm_days"]), min_periods=1).max() > 0
    return (trend & recent).to_numpy()


def backtest(bars: pd.DataFrame, cfg: dict[str, Any] | None = None, sides: tuple[str, ...] = ("long", "short"),
             exclude: set[str] | None = None) -> pd.DataFrame:
    """Every pass on every cached stock, traded: one row per trade (open trades at the data's end are left out)."""
    c_ = config(cfg)
    cols = ["symbol", "side", "signal_date", "entry_date", "entry", "stop", "target", "exit_date", "exit", "reason",
            "r_multiple", "return_pct", "bars_held"]
    if bars is None or bars.empty:
        return pd.DataFrame(columns=cols)
    need, hold, rows = min_bars(c_), int(c_["hold_days"]), []
    for symbol, group in bars.groupby("symbol"):
        if exclude and str(symbol) in exclude:
            continue
        a = _arrays(group)
        n = len(a["close"])
        for side in sides:
            sign, free_from = (1 if side == "long" else -1), 0
            possible = _candidates(a, sign, c_)
            for end in range(need - 1, n - 1):
                if end < free_from or not possible[end]:
                    continue
                found = check_arrays(a, end, side, c_)
                if found.verdict != "pass" or found.stop is None or found.target is None:
                    continue
                fill = end + 1
                entry = float(a["open"][fill])
                if not np.isfinite(entry) or (entry - found.stop) * sign <= 0 or (found.target - entry) * sign <= 0:
                    continue  # opened past the stop or the target: no trade
                exit_px, exit_bar, reason = _walk(a, fill, sign, found.stop, found.target, hold)
                free_from = exit_bar + 1
                if reason == "open":
                    continue
                risk = (entry - found.stop) * sign
                rows.append({"symbol": str(symbol), "side": side, "signal_date": a["bar_date"][end],
                             "entry_date": a["bar_date"][fill], "entry": round(entry, 2), "stop": found.stop,
                             "target": found.target, "exit_date": a["bar_date"][exit_bar], "exit": round(exit_px, 2),
                             "reason": reason, "r_multiple": round((exit_px - entry) * sign / risk, 2),
                             "return_pct": round((exit_px / entry - 1) * 100 * sign, 2),
                             "bars_held": exit_bar - fill})
    return pd.DataFrame(rows, columns=cols).sort_values("entry_date", ignore_index=True) if rows else \
        pd.DataFrame(columns=cols)


def summary(trades: pd.DataFrame) -> dict[str, Any]:
    """Win rate, average R, profit factor (on R) and holding time, overall and on the older vs newer half."""
    def one(frame: pd.DataFrame) -> dict[str, Any]:
        if frame.empty:
            return {"trades": 0, "win_rate": None, "avg_r": None, "profit_factor": None, "avg_return_pct": None,
                    "avg_bars": None}
        r = frame["r_multiple"].astype(float)
        losses = -r[r < 0].sum()
        return {"trades": len(frame), "win_rate": round(float((r > 0).mean()) * 100, 1),
                "avg_r": round(float(r.mean()), 2),
                "profit_factor": round(float(r[r > 0].sum() / losses), 2) if losses > 0 else None,
                "avg_return_pct": round(float(frame["return_pct"].mean()), 2),
                "avg_bars": round(float(frame["bars_held"].mean()), 1)}
    ordered = trades.sort_values("entry_date") if not trades.empty else trades
    half = len(ordered) // 2
    return {"all": one(ordered), "older": one(ordered.iloc[:half]), "newer": one(ordered.iloc[half:]),
            "by_side": {side: one(ordered[ordered["side"] == side]) for side in ("long", "short")}}


# ------------------------------------------------------------------ the bad-loss guard


def closed_results(paper: pd.DataFrame | None, real: pd.DataFrame | None) -> list[tuple[str, float]]:
    """(closed date, profit) for every closed trade in the paper journal (`edge_store.evaluate_journal`, P&L %)
    and the real-trade journal (`flow_journal.evaluate`, P&L in dollars): only the sign is used."""
    out: list[tuple[str, float]] = []
    for frame, profit in ((paper, "pnl_pct"), (real, "pnl")):
        if frame is None or frame.empty or profit not in frame or "closed_at" not in frame:
            continue
        done = frame[frame["status"].eq("closed") & frame[profit].notna() & frame["closed_at"].notna()]
        out.extend((str(d)[:10], float(p)) for d, p in zip(done["closed_at"], done[profit]))
    return out


def losing_streak(results: list[tuple[str, float]], cfg: dict[str, Any] | None = None,
                  today: str | None = None) -> dict[str, Any] | None:
    """{"losses", "since"} when the newest `loss_streak` or more closed trades (within `streak_days` of
    `today`) all lost, else None. `results` are (closed date, profit) pairs from any journal."""
    c_ = config(cfg)
    today = today or pd.Timestamp.now().date().isoformat()
    cutoff = (pd.Timestamp(today) - pd.Timedelta(days=int(c_["streak_days"]))).date().isoformat()
    recent = sorted(((str(d)[:10], float(p)) for d, p in results
                     if d is not None and p is not None and not pd.isna(p) and str(d)[:10] >= cutoff), reverse=True)
    streak = 0
    for _, profit in recent:
        if profit < 0:
            streak += 1
        else:
            break
    if streak < int(c_["loss_streak"]):
        return None
    return {"losses": streak, "since": recent[streak - 1][0]}
