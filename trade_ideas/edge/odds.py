"""Odds of target before stop: how often similar past plans reached their target before their stop.

Every reviewed post that stated an entry, a target and a stop is replayed on daily bars the usual way
(``scorecard.plan_outcomes``: fill within `plan_fill_bars`, then stop or target first, or a time-out after
`plan_hold_bars`). A filled plan ends one of three ways: target first, stop first, or timed out.

A new idea is matched with past plans that look like it, from the most alike to the least, until there
are `odds_min_similar` of them:

1. the same side, a similar reward:risk and a similar stop distance in ATRs;
2. the same side and a similar reward:risk;
3. the same side;
4. every plan.

From those plans: the chance of each ending (with one imaginary target and one imaginary stop added, so a
handful of plans can't say 0% or 100%), and the average R that each ending really paid (a stop that gapped
lost more than 1R; a time-out paid whatever the close was). The idea's expected R is

    P(target) × its own reward:risk  +  P(stop) × the average stopped R  +  P(time-out) × the average timed-out R,

before commissions and slippage. Stop distances use the 14-day ATR from the close before each post, and a
plan still open, or not yet replayed far enough, is left out, so nothing here uses prices from after the post.
``check`` re-runs the estimate on the newest plans using only plans that had ended before each was posted,
to show whether it held up.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from trade_ideas.core import settings

ENDINGS = ("Target hit", "Stopped out", "Timed out")
ATR_DAYS = 14
RR_EDGES = (1.5, 2.5)
STOP_ATR_EDGES = (1.0, 2.0)


def config(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = cfg or settings.edge()
    return {"min_similar": int(cfg.get("odds_min_similar", 20))}


def rr_bucket(rr: float | None) -> str:
    if rr is None or not np.isfinite(rr):
        return "n/a"
    return "R:R under 1.5" if rr < RR_EDGES[0] else "R:R 1.5-2.5" if rr < RR_EDGES[1] else "R:R 2.5+"


def stop_bucket(stop_atr: float | None) -> str:
    if stop_atr is None or not np.isfinite(stop_atr):
        return "n/a"
    return "stop under 1 ATR" if stop_atr < STOP_ATR_EDGES[0] else \
        "stop 1-2 ATRs" if stop_atr < STOP_ATR_EDGES[1] else "stop 2+ ATRs"


def atr_before(bars: pd.DataFrame | None, day: str) -> float | None:
    """14-day ATR as a % of the close, from the last close strictly before `day`."""
    if bars is None or len(bars) < ATR_DAYS + 1:
        return None
    frame = bars.sort_values("bar_date")
    frame = frame[frame["bar_date"].astype(str) < str(day)[:10]].tail(ATR_DAYS + 1)
    if len(frame) < ATR_DAYS + 1:
        return None
    close, high, low = (frame[c].astype(float).to_numpy() for c in ("close", "high", "low"))
    prev = close[:-1]
    true_range = np.maximum.reduce([high[1:] - low[1:], np.abs(high[1:] - prev), np.abs(low[1:] - prev)])
    last = close[-1]
    return float(true_range.mean() / last * 100) if last else None


def history(plans: pd.DataFrame, replayed: pd.DataFrame, bars: pd.DataFrame) -> pd.DataFrame:
    """Past plans with both a target and a stop that filled and ended, with what makes them alike.

    `replayed` is ``scorecard.plan_outcomes(plans, bars)``. Columns: message_id, call_date, side, rr, stop_atr,
    rr_bucket, stop_bucket, outcome, r_multiple, and last_date (the day the plan ended)."""
    cols = ["message_id", "call_date", "last_date", "side", "rr", "stop_atr", "rr_bucket", "stop_bucket", "outcome",
            "r_multiple"]
    if replayed is None or replayed.empty:
        return pd.DataFrame(columns=cols)
    done = replayed[replayed["outcome"].isin(ENDINGS) & replayed["target"].notna() & replayed["stop"].notna()
                    & replayed["r_multiple"].notna()].copy()
    if done.empty:
        return pd.DataFrame(columns=cols)
    sign = np.where(done["side"] == "long", 1.0, -1.0)
    risk = (done["entry"].astype(float) - done["stop"].astype(float)) * sign
    reward = (done["target"].astype(float) - done["entry"].astype(float)) * sign
    done["rr"] = np.where(risk > 0, reward / risk, np.nan)
    by_symbol = {s: g for s, g in bars.groupby("symbol")} if bars is not None and not bars.empty else {}
    stop_atr = []
    for ticker, day, entry, r in zip(done["ticker"], done["call_date"], done["entry"], risk):
        atr = atr_before(by_symbol.get(ticker), str(day))
        stop_atr.append(float(r) / float(entry) * 100 / atr if atr and r > 0 and entry else np.nan)
    done["stop_atr"] = stop_atr
    done["rr_bucket"] = done["rr"].map(rr_bucket)
    done["stop_bucket"] = done["stop_atr"].map(stop_bucket)
    done = done[done["rr"] > 0]
    return done[cols].reset_index(drop=True)


@dataclass(frozen=True)
class Odds:
    similar: int = 0
    match: str = ""  # how the similar plans were picked, in words
    target: float | None = None
    stop: float | None = None
    timeout: float | None = None
    stop_r: float | None = None
    timeout_r: float | None = None
    expected_r: float | None = None

    def note(self) -> str:
        if self.target is None:
            return ""
        return (f"{self.similar} similar past plans ({self.match}): {self.target:.0%} hit the target first, "
                f"{self.stop:.0%} the stop, {self.timeout:.0%} timed out. A stop lost {self.stop_r:+.2f}R on average"
                + (f", a time-out {self.timeout_r:+.2f}R" if self.timeout_r is not None else "") + ".")


def estimate(past: pd.DataFrame, side: str | None, rr: float | None, stop_atr: float | None,
             cfg: dict[str, Any] | None = None, *, exclude: str | None = None) -> Odds:
    """Odds and expected R for one idea (`rr` its reward:risk, `stop_atr` its stop distance in ATRs)."""
    c = config(cfg)
    if past is None or past.empty or side not in ("long", "short") or rr is None or not np.isfinite(rr) or rr <= 0:
        return Odds()
    pool = past[past["message_id"].astype(str) != str(exclude)] if exclude is not None else past
    steps = [
        ("same side, " + rr_bucket(rr) + ", " + stop_bucket(stop_atr),
         (pool["side"] == side) & (pool["rr_bucket"] == rr_bucket(rr)) & (pool["stop_bucket"] == stop_bucket(stop_atr))),
        ("same side, " + rr_bucket(rr), (pool["side"] == side) & (pool["rr_bucket"] == rr_bucket(rr))),
        ("same side", pool["side"] == side),
        ("all plans", pd.Series(True, index=pool.index)),
    ]
    if stop_bucket(stop_atr) == "n/a":
        steps = steps[1:]
    for match, mask in steps:
        group = pool[mask]
        if len(group) >= c["min_similar"] or match == "all plans":
            break
    if group.empty:
        return Odds()
    n = len(group)
    counts = group["outcome"].value_counts()
    hits, stops, outs = (int(counts.get(e, 0)) for e in ENDINGS)
    p_target, p_stop = (hits + 1) / (n + 2), (stops + 1) / (n + 2)
    p_out = max(0.0, 1 - p_target - p_stop)
    stop_r = float(group.loc[group["outcome"] == "Stopped out", "r_multiple"].astype(float).mean()) if stops else -1.0
    out_r = float(group.loc[group["outcome"] == "Timed out", "r_multiple"].astype(float).mean()) if outs else None
    expected = p_target * float(rr) + p_stop * stop_r + p_out * (out_r or 0.0)
    return Odds(n, match, p_target, p_stop, p_out, round(stop_r, 2), None if out_r is None else round(out_r, 2),
                round(expected, 2))


def check(past: pd.DataFrame, fraction: float = 0.3, cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Estimate each of the newest `fraction` of plans from older plans only, and compare with what happened.

    Returns ``{"plans", "predicted", "actual", "expected_r", "actual_r"}`` (empty when there are too few)."""
    c = config(cfg)
    if past is None or len(past) < 2 * c["min_similar"]:
        return {}
    ordered = past.sort_values("call_date").reset_index(drop=True)
    split = int(len(ordered) * (1 - fraction))
    rows = []
    for position in range(split, len(ordered)):
        plan = ordered.iloc[position]
        older = ordered.iloc[:position]
        older = older[older["last_date"].astype(str) < str(plan["call_date"])]  # plans that had ended by this post
        odds = estimate(older, plan["side"], float(plan["rr"]), float(plan["stop_atr"]) if pd.notna(plan["stop_atr"])
                        else None, cfg)
        if odds.target is not None:
            rows.append((odds.target, plan["outcome"] == "Target hit", odds.expected_r, float(plan["r_multiple"])))
    if not rows:
        return {}
    frame = pd.DataFrame(rows, columns=["p", "hit", "er", "r"])
    return {"plans": len(frame), "predicted": float(frame["p"].mean()), "actual": float(frame["hit"].mean()),
            "expected_r": float(frame["er"].mean()), "actual_r": float(frame["r"].mean())}
