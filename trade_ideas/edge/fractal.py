"""Fractal price tools: past look-alikes, the Hurst exponent, and measured-move targets from a base.

All three are read from daily bars the app already caches (``market_data.load_bars``), and every reading
is point in time: a call is tagged from the last close strictly *before* its day, and a look-alike only
counts when its own outcome had finished before that day.

* **Look-alikes.** The last `window` closes of a ticker are turned into a shape (log prices, minus their
  average, divided by their spread) and compared with every past window of every cached ticker by
  correlation. The best `matches` (no two from the same ticker closer than `window` bars) show what
  happened 5, 10 and 20 sessions later, scaled to this ticker's own volatility, as a spread of outcomes.
* **Hurst exponent.** How the spread of a ticker's moves grows with time over the last `hurst_window`
  sessions: about 0.5 for a random walk, above `hurst_trending` when moves tend to keep going (trade
  breakouts), below `hurst_reverting` when they tend to snap back (trade fades).
* **Measured move.** The most recent base: the longest stretch of `base_min_bars` to `base_max_bars`
  sessions, ending at most `breakout_window` sessions ago, whose high-to-low range is no wider than
  `base_tightness` × ATR × √(its length) (a random walk usually spans more). Targets are the base's height
  projected from the side it breaks, at 0.5× and 1×.

Signal lab tests the look-alike and measured-move calls (and whether a call fits the Hurst tendency)
like any other signal. They're measured there only and never added to an idea's evidence score.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from trade_ideas.core import settings

DEFAULTS: dict[str, Any] = {
    "window": 20, "horizons": [5, 10, 20], "matches": 10, "stride": 2, "agree_share": 0.7,
    "hurst_window": 100, "hurst_trending": 0.55, "hurst_reverting": 0.45,
    "base_min_bars": 10, "base_max_bars": 40, "base_tightness": 0.7, "breakout_window": 5,
    "market_symbol": "SPY", "market_window": 60, "market_matches": 5, "market_horizons": [20, 60],
    "long_history_days": 7,
}
ATR_DAYS = 14
MAX_AGE_DAYS = 7               # a last close older than this (calendar days) is too stale to tag
HURST_LAGS = (1, 2, 3, 4, 6, 8, 10)
VOL_RATIO_LIMITS = (0.25, 4.0)  # look-alike returns are scaled by at most this much

LOOKALIKE_ORDER = ["look-alikes against", "look-alikes mixed", "look-alikes agree"]
MEASURED_ORDER = ["against the base breakout", "inside the base", "with the base breakout"]
HURST_FIT_ORDER = ["fights the tendency", "no clear tendency", "fits the tendency"]


def config(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    if cfg is None:
        try:
            cfg = settings.section("fractal")
        except KeyError:
            cfg = {}
    merged = {**DEFAULTS, **(cfg or {})}
    merged["horizons"] = [int(h) for h in merged["horizons"]]
    merged["market_horizons"] = [int(h) for h in merged["market_horizons"]]
    return merged


def _series(bars: pd.DataFrame) -> pd.DataFrame:
    return bars.sort_values("bar_date").drop_duplicates("bar_date", keep="last").reset_index(drop=True)


def _atr_pct(frame: pd.DataFrame) -> np.ndarray:
    """14-session average true range in price units, as of each close (NaN until there are 14)."""
    close = frame["close"].astype(float)
    high = frame["high"].astype(float) if "high" in frame else close
    low = frame["low"].astype(float) if "low" in frame else close
    high, low = high.fillna(close), low.fillna(close)
    prev = close.shift(1)
    true_range = pd.concat([high - low, (high - prev).abs(), (low - prev).abs()], axis=1).max(axis=1)
    true_range[prev.isna()] = np.nan
    return true_range.rolling(ATR_DAYS, min_periods=ATR_DAYS).mean().to_numpy()


def _position_before(dates: np.ndarray, day: str) -> int:
    """Index of the last bar strictly before `day` (-1 when none)."""
    return int(np.searchsorted(dates, str(day)[:10])) - 1


def _fresh(bar_day: str, day: str) -> bool:
    try:
        gap = date.fromisoformat(str(day)[:10]).toordinal() - date.fromisoformat(str(bar_day)[:10]).toordinal()
    except ValueError:  # a call or bar with no usable date can't be tagged (and must not break the rest)
        return False
    return gap <= MAX_AGE_DAYS


# ------------------------------------------------------------------ Hurst exponent


def hurst_series(close: np.ndarray, window: int) -> np.ndarray:
    """Rolling Hurst exponent of log prices: the slope of log(spread of L-day moves) on log(L)."""
    n = len(close)
    out = np.full(n, np.nan)
    lags = [lag for lag in HURST_LAGS if lag < window // 2]
    if n < window + 1 or len(lags) < 3:
        return out
    logs = pd.Series(np.log(np.where(close > 0, close, np.nan)))
    spreads = []
    for lag in lags:
        moves = (logs - logs.shift(lag)) ** 2  # root-mean-square, not demeaned: a steady drift is a trend too
        spreads.append(np.sqrt(moves.rolling(window - lag, min_periods=window - lag).mean().to_numpy()))
    x = np.log(np.array(lags, dtype=float))
    xc = x - x.mean()
    with np.errstate(divide="ignore", invalid="ignore"):
        y = np.log(np.vstack(spreads))  # (lags, n)
    ready = np.isfinite(y).all(axis=0)
    if ready.any():
        part = y[:, ready]
        out[ready] = (xc[:, None] * (part - part.mean(axis=0))).sum(axis=0) / (xc ** 2).sum()
    return out


def hurst(bars: pd.DataFrame | None, cfg: dict[str, Any] | None = None) -> float | None:
    """The newest Hurst reading for one ticker's bars (None with too little history)."""
    if bars is None or bars.empty:
        return None
    c = config(cfg)
    value = hurst_series(_series(bars)["close"].astype(float).to_numpy(), int(c["hurst_window"]))[-1]
    return None if not np.isfinite(value) else round(float(value), 2)


def hurst_label(value: float | None, cfg: dict[str, Any] | None = None) -> str:
    if value is None or not np.isfinite(value):
        return "unknown"
    c = config(cfg)
    if value >= float(c["hurst_trending"]):
        return "trending"
    if value <= float(c["hurst_reverting"]):
        return "mean-reverting"
    return "random walk"


HURST_MEANING = {
    "trending": "moves tend to keep going: breakouts have worked better than fades",
    "mean-reverting": "moves tend to snap back: fades have worked better than breakouts",
    "random walk": "no clear tendency either way",
    "unknown": "not enough history",
}


# ------------------------------------------------------------------ bases and measured moves


@dataclass(frozen=True)
class Base:
    low: float
    high: float
    bars: int
    end_date: str
    state: str          # "above" | "below" | "inside": where the last close is relative to the base
    close: float

    @property
    def height(self) -> float:
        return self.high - self.low

    def targets(self, side: str) -> tuple[float, float]:
        """(0.5×, 1×) measured-move targets for a long (up from the high) or a short (down from the low)."""
        if side == "short":
            return round(self.low - 0.5 * self.height, 2), round(self.low - self.height, 2)
        return round(self.high + 0.5 * self.height, 2), round(self.high + self.height, 2)

    def stop(self, side: str) -> float:
        """The base's other side: where the breakout has failed."""
        return round(self.high if side == "short" else self.low, 2)

    def text(self, side: str | None) -> str:
        where = {"above": "broke out up", "below": "broke down", "inside": "still inside"}[self.state]
        base = f"{self.bars}-day base {self.low:,.2f}-{self.high:,.2f} ({where})"
        if side not in ("long", "short"):
            return base
        half, full = self.targets(side)
        return f"{base} · 0.5× {half:,.2f} · 1× {full:,.2f}"


def _base_arrays(frame: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, np.ndarray]:
    """Per close: the base found as of that close (NaN low/high when none)."""
    n = len(frame)
    close = frame["close"].astype(float).to_numpy()
    high = (frame["high"].astype(float).fillna(frame["close"].astype(float)) if "high" in frame
            else frame["close"].astype(float)).to_numpy()
    low = (frame["low"].astype(float).fillna(frame["close"].astype(float)) if "low" in frame
           else frame["close"].astype(float)).to_numpy()
    atr = _atr_pct(frame)
    lo_min, lo_max = int(cfg["base_min_bars"]), int(cfg["base_max_bars"])
    tight = float(cfg["base_tightness"])
    best_len = np.zeros(n, dtype=int)
    best_hi = np.full(n, np.nan)
    best_lo = np.full(n, np.nan)
    for length in range(lo_min, lo_max + 1):  # longer lengths overwrite: the longest valid base wins
        if n < length:
            break
        windows_hi = np.lib.stride_tricks.sliding_window_view(high, length).max(axis=1)
        windows_lo = np.lib.stride_tricks.sliding_window_view(low, length).min(axis=1)
        ends = np.arange(length - 1, n)
        allowed = tight * atr[ends] * math.sqrt(length)
        with np.errstate(invalid="ignore"):
            valid = (windows_hi - windows_lo) <= allowed
        valid &= np.isfinite(allowed)
        best_len[ends[valid]] = length
        best_hi[ends[valid]] = windows_hi[valid]
        best_lo[ends[valid]] = windows_lo[valid]
    lookback = int(cfg["breakout_window"])
    # The newest base ending at most `lookback` closes before each close.
    ends_seen = np.where(best_len > 0, np.arange(n), -1)
    padded = np.concatenate([np.full(lookback, -1), ends_seen])
    base_end = np.lib.stride_tricks.sliding_window_view(padded, lookback + 1).max(axis=1)
    has = base_end >= 0
    idx = np.where(has, base_end, 0)
    out_lo = np.where(has, best_lo[idx], np.nan)
    out_hi = np.where(has, best_hi[idx], np.nan)
    state = np.where(~has, "", np.where(close > out_hi, "above", np.where(close < out_lo, "below", "inside")))
    return {"base_low": out_lo, "base_high": out_hi, "base_bars": np.where(has, best_len[idx], 0),
            "base_end": idx, "base_state": state, "has_base": has}


def find_base(bars: pd.DataFrame | None, cfg: dict[str, Any] | None = None) -> Base | None:
    """The base as of the newest close (None when there isn't one)."""
    if bars is None or bars.empty:
        return None
    frame = _series(bars)
    arrays = _base_arrays(frame, config(cfg))
    if not arrays["has_base"][-1]:
        return None
    dates = frame["bar_date"].astype(str).to_numpy()
    return Base(float(arrays["base_low"][-1]), float(arrays["base_high"][-1]), int(arrays["base_bars"][-1]),
                dates[int(arrays["base_end"][-1])], str(arrays["base_state"][-1]), float(frame["close"].iloc[-1]))


# ------------------------------------------------------------------ the per-close table


TABLE_COLUMNS = ["symbol", "bar_date", "close", "ret_pct", "hurst", "base_low", "base_high", "base_bars", "base_state"]


def table(bars: pd.DataFrame | None, cfg: dict[str, Any] | None = None, momentum_days: int | None = None) -> pd.DataFrame:
    """One row per symbol and close, as of that close: the recent move, the Hurst exponent and the base."""
    if bars is None or bars.empty or "close" not in bars:
        return pd.DataFrame(columns=TABLE_COLUMNS)
    c = config(cfg)
    days = int(momentum_days or settings.edge().get("momentum_days", 20))
    parts = []
    for symbol, group in bars.groupby("symbol"):
        frame = _series(group)
        close = frame["close"].astype(float)
        arrays = _base_arrays(frame, c)
        parts.append(pd.DataFrame({
            "symbol": str(symbol), "bar_date": frame["bar_date"].astype(str).to_numpy(), "close": close.to_numpy(),
            "ret_pct": ((close / close.shift(days) - 1) * 100).to_numpy(),
            "hurst": hurst_series(close.to_numpy(), int(c["hurst_window"])),
            "base_low": arrays["base_low"], "base_high": arrays["base_high"], "base_bars": arrays["base_bars"],
            "base_state": arrays["base_state"],
        }))
    return pd.concat(parts, ignore_index=True)[TABLE_COLUMNS] if parts else pd.DataFrame(columns=TABLE_COLUMNS)


def _rows_before(frame: pd.DataFrame | None, tickers, days) -> list[Any]:
    """The table row for each (ticker, day): its last close strictly before the day, or None."""
    if frame is None or frame.empty:
        return [None] * len(list(tickers))
    # Each symbol's rows and sorted dates, built once rather than once per call.
    by_symbol = {}
    for s, g in frame.groupby("symbol"):
        g = g.sort_values("bar_date").reset_index(drop=True)
        by_symbol[str(s)] = (g, g["bar_date"].astype(str).to_numpy())
    rows = []
    for ticker, day in zip(tickers, days):
        found = by_symbol.get(str(ticker or "").upper())
        if found is None:
            rows.append(None)
            continue
        group, dates = found
        position = _position_before(dates, str(day))
        if position < 0 or not _fresh(dates[position], str(day)):
            rows.append(None)
            continue
        rows.append(group.iloc[position])
    return rows


def measured_tag(frame: pd.DataFrame | None, tickers, days, directions) -> list[str]:
    """Per call: is it with the base breakout, against it, inside the base, or is there no base?"""
    out = []
    for row, direction in zip(_rows_before(frame, list(tickers), [str(d)[:10] for d in days]), directions):
        if row is None or not direction:
            out.append("unknown")
            continue
        state = str(row["base_state"] or "")
        if not state:
            out.append("no base")
        elif state == "inside":
            out.append("inside the base")
        else:
            up = state == "above"
            out.append("with the base breakout" if up == (int(direction) > 0) else "against the base breakout")
    return out


def hurst_fit_tag(frame: pd.DataFrame | None, tickers, days, directions, cfg: dict[str, Any] | None = None) -> list[str]:
    """Per call: does it fit the stock's tendency (with the move in a trending stock, against it in a
    mean-reverting one), fight it, or is there no clear tendency?"""
    out = []
    for row, direction in zip(_rows_before(frame, list(tickers), [str(d)[:10] for d in days]), directions):
        if row is None or not direction or pd.isna(row["hurst"]) or pd.isna(row["ret_pct"]):
            out.append("unknown")
            continue
        label = hurst_label(float(row["hurst"]), cfg)
        if label == "random walk":
            out.append("no clear tendency")
            continue
        with_move = float(row["ret_pct"]) * (1 if int(direction) > 0 else -1) >= 0
        fits = with_move if label == "trending" else not with_move
        out.append("fits the tendency" if fits else "fights the tendency")
    return out


# ------------------------------------------------------------------ look-alikes


@dataclass
class Pool:
    """Every past window of every cached ticker, as a shape, with what happened after it."""
    window: int
    horizons: tuple[int, ...]
    shapes: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float32))  # (N, window)
    symbol: np.ndarray = field(default_factory=lambda: np.array([], dtype=object))
    end_date: np.ndarray = field(default_factory=lambda: np.array([], dtype=str))
    end_pos: np.ndarray = field(default_factory=lambda: np.array([], dtype=int))
    vol: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))   # daily log-return spread
    fwd: dict[int, np.ndarray] = field(default_factory=dict)                     # raw % return h bars later
    ready: np.ndarray = field(default_factory=lambda: np.array([], dtype=str))   # day the longest outcome ended

    @property
    def size(self) -> int:
        return len(self.symbol)


def _subset(pool: Pool, mask: np.ndarray) -> Pool:
    return Pool(pool.window, pool.horizons, pool.shapes[mask], pool.symbol[mask], pool.end_date[mask],
                pool.end_pos[mask], pool.vol[mask], {h: v[mask] for h, v in pool.fwd.items()}, pool.ready[mask])


def shape(closes: np.ndarray) -> tuple[np.ndarray | None, float | None]:
    """(normalized log-price path, daily log-return spread) or (None, None) for a flat or broken window."""
    closes = np.asarray(closes, dtype=float)
    if len(closes) < 3 or not np.isfinite(closes).all() or (closes <= 0).any():
        return None, None
    logs = np.log(closes)
    spread = logs.std()
    if spread <= 0:
        return None, None
    returns = np.diff(logs)
    vol = float(returns.std(ddof=1)) if len(returns) > 1 else None
    return ((logs - logs.mean()) / spread).astype(np.float32), vol


def not_tradable() -> set[str]:
    """Symbols cached only to read the market state (the VIX and the 10-year yield): levels, not prices anyone
    trades, so their shapes are no look-alike for a stock. The index (SPY) is tradable and stays."""
    try:
        cfg = settings.regime()
    except KeyError:
        return set()
    return {str(cfg.get(k) or "").strip().upper() for k in ("volatility", "rates")} - {""}


def build_pool(bars: pd.DataFrame | None, cfg: dict[str, Any] | None = None, *, window: int | None = None,
               horizons: tuple[int, ...] | None = None, stride: int | None = None,
               exclude: set[str] | None = None) -> Pool:
    """Every past window of every cached ticker but `exclude` (default: the market-state symbols, `not_tradable`)."""
    c = config(cfg)
    skip = not_tradable() if exclude is None else {str(x).upper() for x in exclude}
    window = int(window or c["window"])
    horizons = tuple(int(h) for h in (horizons or c["horizons"]))
    stride = max(1, int(stride or c["stride"]))
    pool = Pool(window, horizons)
    if bars is None or bars.empty:
        pool.fwd = {h: np.array([]) for h in horizons}
        return pool
    longest = max(horizons)
    shapes, symbols, ends, positions, vols, ready = [], [], [], [], [], []
    fwd: dict[int, list[np.ndarray]] = {h: [] for h in horizons}
    for symbol, group in bars.groupby("symbol"):
        if str(symbol).upper() in skip:
            continue
        frame = _series(group)
        close = frame["close"].astype(float).to_numpy()
        dates = frame["bar_date"].astype(str).to_numpy()
        n = len(close)
        if n < window + longest:
            continue
        stops = np.arange(window - 1, n - longest, stride)  # windows whose longest outcome is in the cache
        if not len(stops):
            continue
        with np.errstate(divide="ignore", invalid="ignore"):
            logs = np.log(np.where(close > 0, close, np.nan))
        views = np.lib.stride_tricks.sliding_window_view(logs, window)[stops - window + 1]
        spread = views.std(axis=1)
        returns = np.diff(views, axis=1)
        vol = returns.std(axis=1, ddof=1)
        keep = np.isfinite(views).all(axis=1) & (spread > 0) & np.isfinite(vol) & (vol > 0)
        if not keep.any():
            continue
        views, spread, vol, stops = views[keep], spread[keep], vol[keep], stops[keep]
        shapes.append(((views - views.mean(axis=1, keepdims=True)) / spread[:, None]).astype(np.float32))
        symbols.append(np.full(len(stops), str(symbol), dtype=object))
        ends.append(dates[stops])
        positions.append(stops)
        vols.append(vol)
        ready.append(dates[stops + longest])
        for h in horizons:
            fwd[h].append((close[stops + h] / close[stops] - 1) * 100)
    if not shapes:
        pool.fwd = {h: np.array([]) for h in horizons}
        return pool
    pool.shapes = np.vstack(shapes)
    pool.symbol = np.concatenate(symbols)
    pool.end_date = np.concatenate(ends)
    pool.end_pos = np.concatenate(positions)
    pool.vol = np.concatenate(vols)
    pool.ready = np.concatenate(ready)
    pool.fwd = {h: np.concatenate(fwd[h]) for h in horizons}
    return pool


@dataclass(frozen=True)
class Lookalikes:
    matches: pd.DataFrame          # symbol, end_date, similarity, and per horizon the scaled and raw return
    horizons: tuple[int, ...]
    note_horizon: int

    @property
    def found(self) -> int:
        return len(self.matches)

    def spread(self, horizon: int) -> dict[str, float] | None:
        column = f"ret_{horizon}d"
        if self.matches.empty or column not in self.matches:
            return None
        values = self.matches[column].astype(float)
        return {"median": float(values.median()), "low": float(values.quantile(0.25)),
                "high": float(values.quantile(0.75)), "worst": float(values.min()), "best": float(values.max()),
                "up": int((values > 0).sum())}

    def share_with(self, direction: int, horizon: int | None = None) -> float | None:
        """Share of the matches that moved the call's way at `horizon` (default: the note's)."""
        horizon = horizon or self.note_horizon
        column = f"ret_{horizon}d"
        if self.matches.empty or not direction or column not in self.matches:
            return None
        values = self.matches[column].astype(float) * (1 if direction > 0 else -1)
        return float((values > 0).mean())

    def note(self, horizon: int | None = None) -> str:
        horizon = horizon or self.note_horizon
        spread = self.spread(horizon)
        if not spread:
            return ""
        return (f"{horizon}d median {spread['median']:+.1f}% (middle half {spread['low']:+.1f}% to "
                f"{spread['high']:+.1f}%), {spread['up']}/{self.found} up")


def match(pool: Pool, closes: np.ndarray, *, as_of: str | None = None, k: int | None = None,
          cfg: dict[str, Any] | None = None, exclude_symbol: str | None = None) -> Lookalikes:
    """The `k` past windows most like the last `pool.window` closes, whose outcomes had all ended
    before `as_of` (every window in the pool when None). No two from one ticker within a window's length."""
    c = config(cfg)
    k = int(k or c["matches"])
    horizons = pool.horizons
    note_h = int(settings.edge().get("scorecard_horizon", 10))
    note_h = note_h if note_h in horizons else horizons[len(horizons) // 2]
    empty = Lookalikes(pd.DataFrame(), horizons, note_h)
    query, vol = shape(np.asarray(closes, dtype=float)[-pool.window:])
    if query is None or pool.size == 0 or len(closes) < pool.window:
        return empty
    eligible = np.ones(pool.size, dtype=bool) if as_of is None else pool.ready < str(as_of)[:10]
    if exclude_symbol:
        eligible &= pool.symbol != str(exclude_symbol)
    if not eligible.any():
        return empty
    picked = _top(pool, eligible, (pool.shapes @ query) / pool.window, k)
    return _lookalikes(pool, picked[0], picked[1], vol, horizons, note_h)


def _top(pool: Pool, eligible: np.ndarray, similarity: np.ndarray, k: int) -> tuple[list[int], list[float]]:
    scores = np.where(eligible, similarity, -np.inf)
    shortlist = min(len(scores), max(k * 30, 300))
    order = np.argpartition(-scores, shortlist - 1)[:shortlist] if shortlist < len(scores) else np.arange(len(scores))
    order = order[np.argsort(-scores[order], kind="stable")]
    chosen: list[int] = []
    taken: dict[str, list[int]] = {}
    for index in order:
        if not np.isfinite(scores[index]):
            break
        symbol, position = pool.symbol[index], int(pool.end_pos[index])
        if any(abs(position - other) < pool.window for other in taken.get(symbol, [])):
            continue
        chosen.append(int(index))
        taken.setdefault(symbol, []).append(position)
        if len(chosen) >= k:
            break
    return chosen, [float(scores[i]) for i in chosen]


def _lookalikes(pool: Pool, chosen: list[int], scores: list[float], vol: float | None, horizons, note_h) -> Lookalikes:
    if not chosen:
        return Lookalikes(pd.DataFrame(), tuple(horizons), note_h)
    ratio = np.clip((vol or 0) / pool.vol[chosen], *VOL_RATIO_LIMITS) if vol else np.ones(len(chosen))
    data: dict[str, Any] = {"symbol": pool.symbol[chosen], "end_date": pool.end_date[chosen],
                            "similarity": np.round(scores, 3)}
    for h in horizons:
        raw = pool.fwd[h][chosen]
        data[f"ret_{h}d"] = np.round(raw * ratio, 2)
        data[f"raw_{h}d"] = np.round(raw, 2)
    return Lookalikes(pd.DataFrame(data), tuple(horizons), note_h)


def lookalike_tag(pool: Pool, bars: pd.DataFrame | None, tickers, days, directions,
                  cfg: dict[str, Any] | None = None) -> list[str]:
    """Per call: did the look-alikes (whose outcomes had ended before the call) mostly move its way?"""
    c = config(cfg)
    tickers, days, directions = list(tickers), [str(d)[:10] for d in days], list(directions)
    out = ["unknown"] * len(tickers)
    if pool is None or pool.size == 0 or bars is None or bars.empty:
        return out
    agree = float(c["agree_share"])
    by_symbol = {str(s): _series(g) for s, g in bars.groupby("symbol")}
    note_h = int(settings.edge().get("scorecard_horizon", 10))
    note_h = note_h if note_h in pool.horizons else pool.horizons[len(pool.horizons) // 2]
    # Calls on the same day share one eligibility mask and one matrix product.
    queries: dict[str, list[tuple[int, np.ndarray, float]]] = {}
    for position, (ticker, day, direction) in enumerate(zip(tickers, days, directions)):
        group = by_symbol.get(str(ticker or "").upper())
        if group is None or not direction:
            continue
        dates = group["bar_date"].astype(str).to_numpy()
        last = _position_before(dates, day)
        if last < pool.window - 1 or not _fresh(dates[last], day):
            continue
        closes = group["close"].astype(float).to_numpy()[last - pool.window + 1:last + 1]
        query, vol = shape(closes)
        if query is None:
            continue
        queries.setdefault(day, []).append((position, query, vol))
    for day, items in queries.items():
        eligible = pool.ready < day
        if not eligible.any():
            continue
        block = pool.shapes @ np.vstack([q for _, q, _ in items]).T / pool.window  # (N, calls)
        for column, (position, _query, vol) in enumerate(items):
            chosen, scores = _top(pool, eligible, block[:, column], int(c["matches"]))
            found = _lookalikes(pool, chosen, scores, vol, pool.horizons, note_h)
            share = found.share_with(int(directions[position]), note_h)
            if share is None or found.found < max(3, int(c["matches"]) // 2):
                continue
            out[position] = (LOOKALIKE_ORDER[2] if share >= agree else LOOKALIKE_ORDER[0] if share <= 1 - agree
                             else LOOKALIKE_ORDER[1])
    return out


# ------------------------------------------------------------------ everything Signal lab needs at once


@dataclass
class Context:
    """What `scorecard.add_features` needs to tag calls with the fractal signals."""
    bars: pd.DataFrame
    table: pd.DataFrame
    pool: Pool


def context(bars: pd.DataFrame | None, cfg: dict[str, Any] | None = None) -> Context | None:
    if bars is None or bars.empty:
        return None
    return Context(bars, table(bars, cfg), build_pool(bars, cfg))


def tag(ctx: Context | None, tickers, days, directions) -> tuple[list[str], list[str], list[str]]:
    """Per call: (look-alike, measured-move, Hurst-fit) buckets, from closes before the call's day."""
    tickers, days, directions = list(tickers), list(days), list(directions)
    if ctx is None:
        unknown = ["unknown"] * len(tickers)
        return unknown, list(unknown), list(unknown)
    return (lookalike_tag(ctx.pool, ctx.bars, tickers, days, directions),
            measured_tag(ctx.table, tickers, days, directions),
            hurst_fit_tag(ctx.table, tickers, days, directions))


# ------------------------------------------------------------------ measured-move replays (for the odds)


def measured_history(calls: pd.DataFrame, frame: pd.DataFrame, bars: pd.DataFrame,
                     cfg: dict[str, Any] | None = None) -> pd.DataFrame:
    """Replay a measured-move plan for each past call that had a base the day before it.

    Entry is the last close before the call, the stop the base's other side, and the target 0.5× or 1×
    the base's height from the side the call bets on (one row per multiple). Rows are shaped like
    ``odds.history`` (plus ``multiple``), so ``odds.estimate`` gives target-before-stop odds for them."""
    from trade_ideas.edge import odds
    from trade_ideas.edge import scorecard
    from trade_ideas.edge import setups

    cols = ["message_id", "call_date", "last_date", "side", "rr", "stop_atr", "rr_bucket", "stop_bucket", "outcome",
            "r_multiple", "multiple", "ticker"]
    if calls is None or calls.empty or frame is None or frame.empty or bars is None or bars.empty:
        return pd.DataFrame(columns=cols)
    edge_cfg = settings.edge()
    by_symbol = {str(s): g.sort_values("bar_date") for s, g in bars.groupby("symbol")}
    days = [str(d)[:10] for d in calls["call_date"]]
    rows = []
    posted = calls["posted_at"] if "posted_at" in calls else pd.Series([None] * len(calls), index=calls.index)
    for row, call, day, stamp in zip(_rows_before(frame, list(calls["ticker"]), days), calls.itertuples(index=False),
                                     days, posted):
        if row is None or not str(row["base_state"] or "") or not call.direction:
            continue
        side = "long" if int(call.direction) > 0 else "short"
        base = Base(float(row["base_low"]), float(row["base_high"]), int(row["base_bars"]), "", str(row["base_state"]),
                    float(row["close"]))
        entry, stop = float(row["close"]), base.stop(side)
        sign = 1 if side == "long" else -1
        risk = (entry - stop) * sign
        if risk <= 0:
            continue  # the close is already past the base's other side: no measured-move plan
        group = by_symbol.get(str(call.ticker))
        entry_date, mode = scorecard.entry_timing(stamp, day)
        start = entry_date if mode == "open" else (date.fromisoformat(entry_date).toordinal() + 1)
        start = start if isinstance(start, str) else date.fromordinal(start).isoformat()
        atr = odds.atr_before(group, day)
        for multiple, target in zip((0.5, 1.0), base.targets(side)):
            if (target - entry) * sign <= 0:
                continue  # already past this target
            result = setups.replay_plan(group, side, entry, target, stop, start,
                                        fill_within=int(edge_cfg["plan_fill_bars"]),
                                        hold_for=int(edge_cfg["plan_hold_bars"]))
            if result.outcome not in odds.ENDINGS or result.exit_px is None:
                continue
            pnl = (result.exit_px / entry - 1) * sign * 100
            risk_pct = risk / entry * 100
            rr = (target - entry) * sign / risk
            stop_atr = risk_pct / atr if atr else np.nan
            rows.append({"message_id": f"{call.message_id}:{multiple:g}", "call_date": day,
                         "last_date": result.last_date, "side": side, "rr": rr, "stop_atr": stop_atr,
                         "rr_bucket": odds.rr_bucket(rr), "stop_bucket": odds.stop_bucket(stop_atr),
                         "outcome": result.outcome, "r_multiple": round(pnl / risk_pct, 2), "multiple": multiple,
                         "ticker": call.ticker})
    return pd.DataFrame(rows, columns=cols)


def measured_summary(history: pd.DataFrame) -> dict[float, dict[str, float]]:
    """``{multiple: {"plans", "target", "stop", "avg_r"}}``: how often each measured target came first."""
    out: dict[float, dict[str, float]] = {}
    if history is None or history.empty:
        return out
    for multiple, group in history.groupby("multiple"):
        out[float(multiple)] = {"plans": len(group), "target": float((group["outcome"] == "Target hit").mean()),
                                "stop": float((group["outcome"] == "Stopped out").mean()),
                                "avg_r": float(group["r_multiple"].astype(float).mean())}
    return out


# ------------------------------------------------------------------ market look-alike (Market brief)


def market_lookalikes(closes: pd.DataFrame, cfg: dict[str, Any] | None = None) -> pd.DataFrame:
    """The index's last `market_window` sessions against every earlier stretch of its own history.

    `closes` has bar_date and close (one symbol). Returns the best `market_matches` stretches (none within a
    window's length of each other or of today) with their end date, similarity and what followed."""
    c = config(cfg)
    window, horizons = int(c["market_window"]), tuple(c["market_horizons"])
    cols = ["start_date", "end_date", "similarity", *[f"ret_{h}d" for h in horizons]]
    if closes is None or closes.empty:
        return pd.DataFrame(columns=cols)
    frame = _series(closes.assign(symbol=c["market_symbol"]))
    if len(frame) < 2 * window + max(horizons):
        return pd.DataFrame(columns=cols)
    pool = build_pool(frame, window=window, horizons=horizons, stride=1, exclude=set())  # the index against itself
    pool = _subset(pool, pool.end_pos <= len(frame) - 1 - window)  # no stretch that overlaps today's
    found = match(pool, frame["close"].astype(float).to_numpy(), k=int(c["market_matches"]))
    if found.matches.empty:
        return pd.DataFrame(columns=cols)
    dates = frame["bar_date"].astype(str).tolist()
    out = found.matches.copy()
    out["start_date"] = [dates[max(0, dates.index(d) - window + 1)] for d in out["end_date"]]
    for h in horizons:
        out[f"ret_{h}d"] = out[f"raw_{h}d"]  # one index against itself: no volatility scaling
    return out[cols].reset_index(drop=True)
