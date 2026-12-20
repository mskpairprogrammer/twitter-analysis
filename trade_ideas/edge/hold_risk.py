"""Risks a swing hold carries for days or weeks, shown as warnings (nothing here changes a ranking).

* **Earnings inside the hold.** A report can gap the stock past the stop, so a plan that held through one
  is a different bet from one that didn't. Replays mark it; live ideas and open trades get a note.
* **Ideas that move together.** Two longs whose daily returns track each other are one bet sized twice.
  The top of a ranking, and a new idea next to your open trades, get a "moves with" note.
* **Shorts into strength.** A short against a strong uptrend (above rising 20- and 50-day averages, near
  its recent high after a climb, or a new listing near its day-1 high) is a bet on a reversal before any
  sign of one, and a squeeze has no ceiling. Such a short, and any short with no stop, gets a warning
  with a stop level and the size and dollar risk that stop gives.

The earnings calendar is Nasdaq's, cached per day (``core.earnings``). A hold whose days were never
fetched is marked ``unknown``, not clear: missing data is not the same as no report.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

from trade_ideas.core import earnings
from trade_ideas.core import medallion
from trade_ideas.core import settings
from trade_ideas.edge import setups

UNKNOWN = "unknown"


# ------------------------------------------------------------------ earnings


def hold_calendar_days(cfg: dict[str, Any] | None = None) -> int:
    """Calendar days a plan can stay open: fill window + hold + the entry day, plus a day for a holiday."""
    cfg = cfg or settings.edge()
    trading = int(cfg["plan_fill_bars"]) + int(cfg["plan_hold_bars"]) + 1
    return math.ceil(trading * 7 / 5) + 1


def earnings_window_days(edge_cfg: dict[str, Any] | None = None, safety_cfg: dict[str, Any] | None = None) -> int:
    """How far ahead to look for a report: the plan's whole hold, never less than ``earnings_lookahead_days``."""
    safety_cfg = safety_cfg or settings.safety()
    return max(int(safety_cfg["earnings_lookahead_days"]), hold_calendar_days(edge_cfg))


def _timing(text: object) -> str:
    """``before`` (reported before the open), ``after`` (after the close) or ``unknown``."""
    value = str(text or "").lower()
    if any(word in value for word in ("pre", "bmo", "before")):
        return "before"
    if any(word in value for word in ("after", "amc", "post")):
        return "after"
    return "unknown"


def _weekdays(first: str, last: str) -> list[str]:
    start, end = date.fromisoformat(first), date.fromisoformat(last)
    return [(start + timedelta(d)).isoformat() for d in range((end - start).days + 1)
            if (start + timedelta(d)).weekday() < 5]


@dataclass
class Calendar:
    """Cached report days for some symbols, and which days the calendar was actually fetched."""

    reports: dict[str, list[tuple[str, str]]] = field(default_factory=dict)  # symbol -> [(day, timing)]
    fetched: set[str] = field(default_factory=set)

    def crossing(self, symbol: object, fill_day: object, last_day: object) -> str | None:
        """The report day a hold from `fill_day` to `last_day` (both trading days) was exposed to.

        ``""`` when the calendar covers the whole hold and shows no report, ``"unknown"`` when some of
        its days were never fetched, ``None`` when there is no hold to judge. The entry is filled after
        the fill day's open, so a report before that open was already in the price; a report after the
        last day's close came after the exit. When Nasdaq doesn't say which, both ends count.
        """
        symbol = setups.normalize_symbol(symbol)
        if not symbol or not fill_day or not last_day or pd.isna(fill_day) or pd.isna(last_day):
            return None
        first, last = str(fill_day)[:10], str(last_day)[:10]
        if last < first:
            return None
        for day, timing in self.reports.get(symbol, []):
            lands = (first < day <= last if timing == "before"
                     else first <= day < last if timing == "after"
                     else first <= day <= last)
            if lands:
                return day
        if all(day in self.fetched for day in _weekdays(first, last)):
            return ""
        return UNKNOWN

    def next_report(self, symbol: object, start: object, days: int) -> str | None:
        """First report day for `symbol` from `start` through `days` calendar days later."""
        symbol = setups.normalize_symbol(symbol)
        if not symbol or not start:
            return None
        first = str(start)[:10]
        last = (date.fromisoformat(first) + timedelta(days)).isoformat()
        found = [day for day, _ in self.reports.get(symbol, []) if first <= day <= last]
        return min(found) if found else None


def load_calendar(path: Path, symbols, start: object, end: object) -> Calendar:
    """Report days for `symbols` between `start` and `end` (ISO dates), from the cache only."""
    wanted = sorted({s for s in (setups.normalize_symbol(x) for x in symbols) if s})
    if not wanted or not start or not end:
        return Calendar()
    first, last = date.fromisoformat(str(start)[:10]), date.fromisoformat(str(end)[:10])
    from contextlib import closing

    with closing(medallion.connect(path)) as db:
        earnings.ensure_schema(db)
        rows = db.execute(
            f"SELECT symbol, day, timing FROM earnings_calendar WHERE day BETWEEN ? AND ? "
            f"AND symbol IN ({','.join('?' for _ in wanted)}) ORDER BY day",
            (first.isoformat(), last.isoformat(), *wanted),
        ).fetchall()
    reports: dict[str, list[tuple[str, str]]] = {}
    for symbol, day, timing in rows:
        reports.setdefault(symbol, []).append((day, _timing(timing)))
    return Calendar(reports, earnings.fetched_ok(path, first, last))


def coverage(marks: pd.Series) -> str:
    """One sentence on how many holds could be checked, for a caption."""
    judged = marks.dropna()
    if judged.empty:
        return ""
    crossed = int((~judged.isin(["", UNKNOWN])).sum())
    unknown = int((judged == UNKNOWN).sum())
    text = f"{crossed} of {len(judged)} holds crossed an earnings report"
    if unknown:
        text += (f"; {unknown} couldn't be checked because the earnings calendar for their dates isn't saved yet "
                 "(the pipeline fills in past dates a few dozen days per run)")
    return text + "."


# ------------------------------------------------------------------ moving together


def correlated_pairs(bars: pd.DataFrame, symbols, threshold: float, *, lookback: int = 60,
                     min_overlap: int = 20) -> dict[tuple[str, str], float]:
    """``{(a, b): corr}`` for pairs whose last `lookback` daily returns correlate at or above `threshold`."""
    out: dict[tuple[str, str], float] = {}
    if bars is None or bars.empty:
        return out
    closes = bars.pivot_table(index="bar_date", columns="symbol", values="close").sort_index().tail(lookback + 1)
    returns = closes.pct_change(fill_method=None).dropna(how="all")
    present = [s for s in dict.fromkeys(symbols) if s in returns.columns]
    for i, a in enumerate(present):
        for b in present[i + 1:]:
            pair = returns[[a, b]].dropna()
            if len(pair) >= min_overlap:
                corr = float(pair[a].corr(pair[b]))
                if not math.isnan(corr) and corr >= threshold:
                    out[(a, b)] = out[(b, a)] = round(corr, 2)
    return out


def moves_with(frame: pd.DataFrame, bars: pd.DataFrame, *, held: pd.DataFrame | None = None,
               top: int | None = None, threshold: float | None = None) -> list[str]:
    """A note per row: which higher-ranked idea (or open trade) it is effectively the same bet as.

    Rows are read in their current order, so the first idea of a group stays clean and each later one
    names the earlier idea it duplicates. Only the same direction counts (a long and a short that move
    together offset each other). Only the first `top` rows are compared with each other; every row is
    compared with `held`, your open and watching journal trades. Rows without prices get no note.
    """
    cfg = settings.risk()
    threshold = float(cfg["correlation_threshold"] if threshold is None else threshold)
    top = int(cfg["correlation_top_n"] if top is None else top)
    if frame.empty:
        return []
    ideas = []
    for row in frame.itertuples(index=False):
        plan = setups.evaluate(getattr(row, "direction", None), getattr(row, "entry", None),
                               getattr(row, "target", None), getattr(row, "stop", None), None)
        ideas.append((setups.normalize_symbol(getattr(row, "ticker", None)), plan.side, getattr(row, "rank", None)))
    open_trades: list[tuple[str, str]] = []
    if held is not None and not held.empty:
        live = held[held["status"] != "closed"] if "status" in held.columns else held
        open_trades = [(setups.normalize_symbol(t), s) for t, s in zip(live["ticker"], live["side"])
                       if setups.normalize_symbol(t) and s in ("long", "short")]
    symbols = [s for s, _, _ in ideas if s] + [s for s, _ in open_trades]
    pairs = correlated_pairs(bars, symbols, threshold)
    notes: list[str] = []
    for position, (symbol, side, rank) in enumerate(ideas):
        parts: list[str] = []
        if symbol and side:
            if position < top:
                for earlier, (other, other_side, other_rank) in enumerate(ideas[:position]):
                    if other_side != side or not other:
                        continue
                    label = f"#{int(other_rank)} {other}" if other_rank is not None and not pd.isna(other_rank) \
                        else f"row {earlier + 1} {other}"
                    if other == symbol:
                        parts.append(f"same stock as {label}")
                        break
                    if (symbol, other) in pairs:
                        parts.append(f"{label} ({pairs[(symbol, other)]:.2f})")
            for other, other_side in dict.fromkeys(open_trades):
                if other_side != side:
                    continue
                if other == symbol:
                    parts.append(f"already in your journal ({side})")
                elif (symbol, other) in pairs:
                    parts.append(f"your journal {other} {side} ({pairs[(symbol, other)]:.2f})")
        notes.append("; ".join(parts[:3]))
    return notes


def moves_with_summary(notes: list[str], top: int | None = None) -> str:
    """A warning sentence when several of the top ideas are one bet, else ``""``."""
    top = int(settings.risk()["correlation_top_n"] if top is None else top)
    head = [n for n in notes[:top] if n and ("#" in n or "row " in n or "same stock" in n)]
    if not head:
        return ""
    return (f"{len(head)} of the top {min(top, len(notes))} ideas move with a higher-ranked one (see **moves with**): "
            "taking them all is closer to one bigger bet than to separate trades.")


# ------------------------------------------------------------------ shorts into strength

NEW_LISTING_BARS = 60     # fewer daily bars than this: treated as a new listing (an IPO's first months)
NEAR_HIGH_PCT = 5.0       # within this % of the 20-day high counts as "near" it
CLIMB_PCT = 10.0          # ... after at least this much of a rise over 20 sessions
NEAR_DAY1_PCT = 10.0      # a new listing within this % of its first day's high (or above it)
STOP_BUFFER_PCT = 1.0     # suggested stop: this % above the 20-day high


def uptrend_reasons(bars: pd.DataFrame | None) -> list[str]:
    """Why a stock is in a strong uptrend right now, in plain words (empty when it isn't, or no bars)."""
    if bars is None or bars.empty or "close" not in bars:
        return []
    frame = bars.sort_values("bar_date").drop_duplicates("bar_date", keep="last").reset_index(drop=True)
    close = frame["close"].astype(float)
    highs = frame["high"].astype(float) if "high" in frame else close
    last, n = float(close.iloc[-1]), len(frame)
    reasons = []
    if n >= 55:
        sma20, sma50 = close.rolling(20).mean(), close.rolling(50).mean()
        if last > sma20.iloc[-1] > sma50.iloc[-1] and sma20.iloc[-1] > sma20.iloc[-6]:
            reasons.append("above its rising 20- and 50-day averages")
    high20 = float(highs.iloc[-20:].max())
    climb = (last / float(close.iloc[-21]) - 1) * 100 if n >= 21 else (last / float(close.iloc[0]) - 1) * 100
    if high20 and last >= high20 * (1 - NEAR_HIGH_PCT / 100) and climb >= CLIMB_PCT:
        gap = (1 - last / high20) * 100
        where = "at its 20-day high" if gap < 0.5 else f"{gap:.0f}% under its 20-day high"
        reasons.append(f"{where} after a {climb:.0f}% climb")
    if n < NEW_LISTING_BARS:
        day1 = float(highs.iloc[0])
        if day1 and last >= day1 * (1 - NEAR_DAY1_PCT / 100):
            spot = "above" if last > day1 else f"{(1 - last / day1) * 100:.0f}% under"
            reasons.append(f"a new listing ({n} sessions) trading {spot} its day-1 high of {day1:,.2f}")
    return reasons


@dataclass(frozen=True)
class ShortCheck:
    warn: bool                 # True: show it (a short into strength, or a short with no stop)
    reasons: list[str]
    stop: float | None         # the post's stop, or the suggested one when it has none
    stop_source: str           # "post" or "suggested"
    shares: int
    risk_dollars: float
    note: str


def suggested_stop(bars: pd.DataFrame | None, entry: float) -> float | None:
    """Just above the 20-day high, or a new listing's high since it listed (the level a squeeze has to
    clear), never at or below the entry."""
    if bars is None or bars.empty:
        return None
    frame = bars.sort_values("bar_date")
    highs = frame["high"].astype(float) if "high" in frame else frame["close"].astype(float)
    window = highs if len(highs) < NEW_LISTING_BARS else highs.iloc[-20:]
    level = max(float(window.max()), float(entry)) * (1 + STOP_BUFFER_PCT / 100)
    return round(level, 2)


def short_check(side: str | None, entry: float | None, stop: float | None, bars: pd.DataFrame | None, *,
                cfg: dict[str, Any] | None = None, open_risk: float | None = None,
                held_shares: int | None = None) -> ShortCheck | None:
    """Warn on a short against a strong uptrend or with no stop, with a stop level and its size and $ risk.

    None for longs. `entry` defaults to the last close; the size comes from ``risk.position_size`` (so the
    portfolio cap applies when `open_risk` is given). For a trade you already hold, `held_shares` gives the
    $ risk of those shares to that stop instead of a new size."""
    from trade_ideas.edge import risk  # here: risk is the sizing layer, imported only when a short needs it

    if side != "short":
        return None
    if entry is None or not entry or pd.isna(entry):
        if bars is None or bars.empty:
            return None
        entry = float(bars.sort_values("bar_date")["close"].iloc[-1])
    entry = float(entry)
    reasons = uptrend_reasons(bars)
    tendency = _hurst_tendency(bars) if reasons else None
    if tendency and tendency[0] == "trending":
        reasons.append(f"its moves tend to keep going (Hurst {tendency[1]:.2f})")
    has_stop = stop is not None and not pd.isna(stop) and float(stop) > entry
    level = float(stop) if has_stop else suggested_stop(bars, entry)
    held = None if held_shares is None or pd.isna(held_shares) or int(held_shares) <= 0 else int(held_shares)
    if held and level:
        size = None
        shares, dollars = held, round(held * abs(level - entry), 2)
        sizing = f"your {shares:,} shares risk ${dollars:,.0f}"
    else:
        size = risk.position_size("short", entry, level, None, cfg, open_risk=open_risk) if level else None
        shares, dollars = (size.shares, size.risk_dollars) if size else (0, 0.0)
        sizing = (f"{shares:,} shares risk ${dollars:,.0f}" if shares else
                  "the portfolio risk cap leaves no room for it" if size and "cap" in size.note else "")
    suggestion = ("Set a stop before entering." if not level else
                  f"A stop just above the recent high at {level:,.2f} would mean {sizing}." if sizing else
                  f"A stop just above the recent high would be {level:,.2f}.")
    if reasons and has_stop:
        note = (f"Short against a strong uptrend: {'; '.join(reasons)}. With the stop at {level:,.2f}"
                + (f", {sizing}." if sizing else "."))
    elif reasons:
        note = f"Short against a strong uptrend with no stop: {'; '.join(reasons)}. A short's loss has no ceiling. {suggestion}"
    elif not has_stop:
        note = f"Short with no stop: a short's loss has no ceiling. {suggestion}"
    else:
        return ShortCheck(False, [], level, "post", shares, dollars, "")
    if tendency and tendency[0] == "mean-reverting":
        note += (f" It tends to snap back (Hurst {tendency[1]:.2f}), which helps a fade, but only a stop caps "
                 "the loss.")
    return ShortCheck(True, reasons, level, "post" if has_stop else "suggested", shares, dollars, note)


def _hurst_tendency(bars: pd.DataFrame | None) -> tuple[str, float] | None:
    """("trending" | "mean-reverting", Hurst) when the stock has a clear tendency, else None (see edge/fractal.py)."""
    from trade_ideas.edge import fractal  # here: fractal is optional context for the warning

    try:
        value = fractal.hurst(bars)
    except Exception:  # noqa: BLE001 - context must never break the warning
        return None
    label = fractal.hurst_label(value)
    return (label, float(value)) if value is not None and label in ("trending", "mean-reverting") else None
