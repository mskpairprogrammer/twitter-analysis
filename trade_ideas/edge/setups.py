"""Turn quoted entry/target/stop text into numbers and judge a setup against the live price.

The extracted fields are free-text quotes ("above 600", "605-610", "100k"). This module parses
them conservatively (anything ambiguous becomes ``None``), derives reward:risk, and labels where
price is relative to the plan: still actionable, already extended, or invalidated.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import pandas as pd

from trade_ideas.core import settings

_NUM = r"(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?([kK](?![A-Za-z]))?"
_RANGE = re.compile(rf"{_NUM}\s*(?:-|–|—|to)\s*\$?\s*{_NUM}(?![\d%])", re.I)
_SINGLE = re.compile(rf"(?<![\w.]){_NUM}(?![\d%]|\s*%|[pPcC]\b)")
_BULL = ("bull", "long", "buy", "call")
_BEAR = ("bear", "short", "sell", "put")
_SYMBOL = re.compile(r"^[A-Z][A-Z0-9._-]{0,11}$")

ACTIONABLE_STATES = ("At entry", "Waiting", "Triggered")
STATE_ORDER = {
    "At entry": 0, "Triggered": 1, "Waiting": 2, "Extended": 3,
    "No entry": 4, "No price": 5, "Bad levels": 6, "Target hit": 7, "Invalidated": 8,
}


def _value(whole: str, frac: str | None, kilo: str | None) -> float:
    number = float(whole.replace(",", "") + (frac or ""))
    return number * 1000 if kilo else number


def parse_level(text: object, *, midpoint: bool = True) -> float | None:
    """First price in a quote; a range like ``605-610`` becomes its midpoint (or low end)."""
    if text is None or (not isinstance(text, str) and pd.isna(text)):
        return None
    value = str(text).replace("$", " ")
    ranged = _RANGE.search(value)
    if ranged:
        low = _value(*ranged.group(1, 2, 3))
        high = _value(*ranged.group(4, 5, 6))
        if low > high:
            low, high = high, low
        return (low + high) / 2 if midpoint else low
    single = _SINGLE.search(value)
    if single:
        return _value(*single.group(1, 2, 3))
    return None


def normalize_symbol(value: object) -> str | None:
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return None
    clean = str(value).strip().lstrip("$#").strip().upper()
    return clean if _SYMBOL.fullmatch(clean) else None


def parse_side(direction: object) -> str | None:
    text = str(direction or "").lower()
    if any(word in text for word in _BULL):
        return "long"
    if any(word in text for word in _BEAR):
        return "short"
    return None


@dataclass(frozen=True)
class Setup:
    side: str | None = None
    entry_px: float | None = None
    target_px: float | None = None
    stop_px: float | None = None
    price: float | None = None
    rr: float | None = None
    dist_entry_pct: float | None = None
    progress_pct: float | None = None
    stop_atr: float | None = None
    state: str = "No price"
    flags: tuple[str, ...] = ()


def evaluate(
    direction: object,
    entry: object,
    target: object,
    stop: object,
    price: float | None,
    atr_pct: float | None = None,
    *,
    min_rr: float | None = None,
    near_entry_pct: float | None = None,
    tight_stop_atr: float | None = None,
    expected_move_pct: float | None = None,
) -> Setup:
    cfg = settings.edge()
    min_rr = float(cfg["min_rr"] if min_rr is None else min_rr)
    near = float(cfg["near_entry_pct"] if near_entry_pct is None else near_entry_pct)
    tight = float(cfg["tight_stop_atr"] if tight_stop_atr is None else tight_stop_atr)

    entry_px, target_px, stop_px = parse_level(entry), parse_level(target), parse_level(stop)
    side = parse_side(direction)
    if side is None and entry_px:
        if target_px is not None and target_px != entry_px:
            side = "long" if target_px > entry_px else "short"
        elif stop_px is not None and stop_px != entry_px:
            side = "long" if stop_px < entry_px else "short"
    sign = 1 if side == "long" else -1
    flags: list[str] = []

    rr = risk_pct = None
    bad_levels = False
    if side and entry_px:
        if target_px is not None and (target_px - entry_px) * sign <= 0:
            bad_levels = True
        if stop_px is not None and (entry_px - stop_px) * sign <= 0:
            bad_levels = True
        if not bad_levels and target_px is not None and stop_px is not None:
            risk = (entry_px - stop_px) * sign
            reward = (target_px - entry_px) * sign
            rr = reward / risk
            risk_pct = risk / entry_px * 100
        elif not bad_levels and stop_px is not None:
            risk_pct = (entry_px - stop_px) * sign / entry_px * 100
    stop_atr = risk_pct / atr_pct if risk_pct and atr_pct else None
    if rr is not None and rr < min_rr:
        flags.append(f"R:R below {min_rr:g}")
    if stop_atr is not None and stop_atr < tight:
        flags.append("Stop tighter than daily noise")
    if (expected_move_pct and side and entry_px and target_px is not None and not bad_levels
            and abs(target_px / entry_px - 1) * 100 > expected_move_pct):
        days = cfg["expected_move_days"]
        flags.append(f"Target beyond expected move (±{expected_move_pct:.1f}% in {days} days)")
    if stop_px is None:
        flags.append("No stop")

    dist = progress = None
    if bad_levels:
        state = "Bad levels"
    elif not side or not entry_px:  # an entry of 0 is a misread level, not a price
        state = "No entry"
    elif price is None:
        state = "No price"
    else:
        dist = (price / entry_px - 1) * 100
        moved = (price - entry_px) * sign
        if target_px is not None and (target_px - entry_px) * sign > 0:
            progress = moved / ((target_px - entry_px) * sign) * 100
        if stop_px is not None and (price - stop_px) * sign <= 0:
            state = "Invalidated"
        elif target_px is not None and (price - target_px) * sign >= 0:
            state = "Target hit"
        elif abs(dist) <= near:
            state = "At entry"
        elif moved > 0:
            extended = progress >= 50 if progress is not None else abs(dist) > 3
            state = "Extended" if extended else "Triggered"
        else:
            state = "Waiting"
    return Setup(side, entry_px, target_px, stop_px, price, rr, dist, progress, stop_atr, state, tuple(flags))


@dataclass(frozen=True)
class PlanResult:
    outcome: str
    exit_px: float | None = None
    fill_date: str | None = None
    bars_held: int = 0
    last_date: str | None = None  # the exit bar, or the last bar seen while still open (for earnings checks)


def stop_exit(sign: int, stop: float, bar_open: object, after_fill_bar: bool) -> float:
    """Where a stop really fills: at the open when the bar gaps past it, else at the stop.

    On the fill bar itself the entry came after the open, so a gap there can't apply."""
    if not after_fill_bar or bar_open is None or pd.isna(bar_open):
        return stop
    bar_open = float(bar_open)
    gapped = bar_open < stop if sign > 0 else bar_open > stop
    return bar_open if gapped else stop


_OPEN_MINUTES = 9 * 60 + 30


def replay_start(logged_at: object) -> str:
    """The first day whose whole bar came after a plan was logged at `logged_at` (an ISO time, UTC if naive).

    Logged before the New York open on a weekday: that day. Logged during the session, after the close
    or on a weekend: the next calendar day (the replay then finds the next session's bar). A daily bar
    can't show which of its moves came after the plan was logged, so the day it was logged in the
    middle of never counts: a stop hit that morning isn't charged to a plan made that afternoon.
    A bare date (no time) is taken as logged before that day's open."""
    from datetime import date, datetime, timedelta, timezone

    text = str(logged_at or "").strip()
    if len(text) <= 10:
        return text[:10]
    try:
        moment = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return text[:10]
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    from trade_ideas.core import medallion  # here: setups stays importable without the database layer

    local = moment.astimezone(medallion.EXCHANGE_TZ)
    day: date = local.date()
    if day.weekday() < 5 and local.hour * 60 + local.minute < _OPEN_MINUTES:
        return day.isoformat()
    return (day + timedelta(days=1)).isoformat()


def replay_plan(
    bars: pd.DataFrame | None,
    side: str,
    entry: float,
    target: float | None,
    stop: float | None,
    start_date: str,
    *,
    fill_within: int | None = None,
    hold_for: int | None = None,
) -> PlanResult:
    """Walk daily bars from `start_date`: fill at entry, then see whether stop or target is hit first.

    A bar that touches both stop and target counts as a stop (daily bars can't order them). On the
    bar that fills the entry only the stop counts: a daily bar can't show whether the target came
    before or after the fill, so the target is checked from the next bar on. A stop that the price
    gaps through (the bar opens past it) exits at that bar's open, not at the stop. A plan that isn't
    filled within `fill_within` bars is "Not triggered"; a filled plan still unresolved after
    `hold_for` bars is "Timed out" at that bar's close.
    """
    if bars is None or bars.empty:
        return PlanResult("No data")
    since = bars[bars["bar_date"] >= start_date].sort_values("bar_date")
    if since.empty:
        return PlanResult("No data")
    sign = 1 if side == "long" else -1
    fill_index: int | None = None
    outcome = "Not triggered"
    exit_px: float | None = None
    fill_date: str | None = None
    last_date: str | None = None
    held = 0
    for index, bar in enumerate(since.itertuples(index=False)):
        if pd.isna(bar.low) or pd.isna(bar.high):
            continue
        if fill_index is None:
            if fill_within is not None and index >= fill_within:
                break
            if not (bar.low <= entry <= bar.high):
                continue
            fill_index, fill_date = index, str(bar.bar_date)
        held = index - fill_index
        stop_hit = stop is not None and (bar.low <= stop if sign > 0 else bar.high >= stop)
        target_hit = held > 0 and target is not None and (bar.high >= target if sign > 0 else bar.low <= target)
        day = str(bar.bar_date)
        if stop_hit:
            return PlanResult("Stopped out", stop_exit(sign, float(stop), getattr(bar, "open", None), held > 0),
                              fill_date, held, day)
        if target_hit:
            return PlanResult("Target hit", float(target), fill_date, held, day)
        outcome, last_date = "Open", day
        if hold_for is not None and held >= hold_for:
            return PlanResult("Timed out", float(bar.close), fill_date, held, day)
    return PlanResult(outcome, exit_px, fill_date, held, last_date)


def annotate(
    frame: pd.DataFrame,
    quotes: dict[str, dict[str, Any]],
    technicals: dict[str, dict[str, Any]] | None = None,
    vols: dict[str, dict[str, Any]] | None = None,
) -> pd.DataFrame:
    """Add price/state/R:R columns to a frame with ticker, direction, entry, target, stop.

    With `vols` (``vol.latest``), also the options' expected move, IV, IV vs realized and IV rank, and a
    plan note when the target is beyond the expected move. Without it the columns are as before."""
    vol_cols = ("exp_move_pct", "iv_pct", "iv_rv", "iv_rank")
    if frame.empty:
        out = frame.assign(symbol=None, price=None, state=None, rr=None, dist_entry_pct=None,
                           progress_pct=None, stop_atr=None, flags=None)
        return out.assign(**{c: None for c in vol_cols}) if vols is not None else out
    technicals = technicals or {}
    rows = []
    for row in frame.itertuples(index=False):
        symbol = normalize_symbol(getattr(row, "ticker", None))
        quote = quotes.get(symbol or "") or {}
        atr = (technicals.get(symbol or "") or {}).get("atr_pct")
        options = (vols or {}).get(symbol or "") or {}
        move = options.get("expected_move_pct")
        setup = evaluate(
            getattr(row, "direction", None), getattr(row, "entry", None),
            getattr(row, "target", None), getattr(row, "stop", None),
            quote.get("price"), atr, expected_move_pct=move,
        )
        extra = {}
        if vols is not None:
            iv = options.get("atm_iv")
            extra = {"exp_move_pct": None if move is None else round(move, 1),
                     "iv_pct": None if iv is None else round(iv * 100, 1),
                     "iv_rv": options.get("iv_rv"), "iv_rank": options.get("iv_rank")}
        rows.append(
            {
                **extra,
                "symbol": symbol,
                "price": setup.price,
                "state": setup.state,
                "rr": None if setup.rr is None else round(setup.rr, 2),
                "dist_entry_pct": None if setup.dist_entry_pct is None else round(setup.dist_entry_pct, 2),
                "progress_pct": None if setup.progress_pct is None else round(setup.progress_pct, 1),
                "stop_atr": None if setup.stop_atr is None else round(setup.stop_atr, 2),
                "flags": "; ".join(setup.flags),
            }
        )
    extra = pd.DataFrame(rows, index=frame.index)
    return pd.concat([frame, extra], axis=1)
