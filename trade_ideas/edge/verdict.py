"""One take / careful / pass line per setup, with every warning behind it kept as a reason.

Setups can show up to half a dozen separate warnings for one idea (safety flags, short into strength, catalysts
in the hold, a correlated bet, weak odds, no room under the risk cap). ``judge`` folds them into one verdict:

* **pass**: the setup isn't actionable now (extended, invalidated, target already hit, unparseable levels, no
  price), or similar past plans lost money on average (expected R below zero).
* **careful**: actionable, but at least one warning applies: each one is a reason, listed under the verdict.
* **take**: actionable with nothing against it.

The verdict summarizes what the page already measured; it adds no new data and is a starting point for your own
checklist, not an instruction.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping

import pandas as pd

TAKE, CAREFUL, PASS = "take", "careful", "pass"
ICONS = {TAKE: "✅", CAREFUL: "⚠️", PASS: "⛔"}
LABELS = {TAKE: "Take", CAREFUL: "Careful", PASS: "Pass"}
ORDER = {TAKE: 0, CAREFUL: 1, PASS: 2}
ACTIONABLE = ("At entry", "Triggered", "Waiting")
NOT_NOW = {
    "Extended": "it has already run most of the way to the target",
    "Invalidated": "price went through the stop",
    "Target hit": "the target was already reached",
    "Bad levels": "the entry, target and stop don't make a valid plan",
    "No entry": "the post gives no entry level",
    "No price": "there's no price for it yet (refresh prices)",
}


@dataclass(frozen=True)
class Verdict:
    call: str                                   # take | careful | pass
    headline: str                               # one line, e.g. "Careful: earnings in the hold, moves with NVDA"
    reasons: list[tuple[str, str]] = field(default_factory=list)  # (short name, full warning text)

    @property
    def icon(self) -> str:
        return ICONS[self.call]

    @property
    def line(self) -> str:
        return f"{self.icon} {self.headline}"

    @property
    def why(self) -> str:
        """The short names, comma separated, for a table cell."""
        return ", ".join(name for name, _text in self.reasons)


def _text(value: Any) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return str(value).strip()


def _number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(number) else number


def judge(row: Mapping[str, Any], *, min_rr: float = 2.0) -> Verdict:
    """The verdict for one Setups row (a mapping with the page's columns; missing ones count as unknown)."""
    state = _text(row.get("state"))
    if state not in ACTIONABLE:
        why = NOT_NOW.get(state, f"its state is {state or 'unknown'}")
        return Verdict(PASS, f"{LABELS[PASS]}: {why}", [("not actionable", f"{state or 'Unknown'}: {why}.")])

    exp_r = _number(row.get("exp_r"))
    if exp_r is not None and exp_r < 0:
        note = _text(row.get("odds_note")) or "Similar past plans lost money on average."
        return Verdict(PASS, f"{LABELS[PASS]}: similar past plans averaged {exp_r:+.2f}R",
                       [("losing odds", note)])

    reasons: list[tuple[str, str]] = []
    if flags := _text(row.get("safety_flags")):
        reasons.append(("safety flags", flags))
    if short := _text(row.get("short_risk")):
        reasons.append(("short risk", short))
    if events := _text(row.get("catalysts")):
        reasons.append(("catalyst in the hold", f"Inside the planned hold: {events}. Any of these can gap the stock "
                                                "past the stop."))
    if together := _text(row.get("moves_with")):
        reasons.append(("same bet as another", f"Moves with {together}: adding it raises the size of one bet."))
    rr = _number(row.get("rr"))
    if rr is None:
        reasons.append(("no reward:risk", "No target or stop to measure reward against risk."))
    elif rr < min_rr:
        reasons.append(("low reward:risk", f"Reward:risk {rr:.2f} is under your {min_rr:g} minimum."))
    shares = _number(row.get("shares"))
    if shares is not None and shares <= 0:
        reasons.append(("no room to size", "The size is 0 shares: the open trades already use the portfolio risk cap."))

    if reasons:
        names = [name for name, _ in reasons]
        shown = ", ".join(names[:2]) + (f" and {len(names) - 2} more" if len(names) > 2 else "")
        return Verdict(CAREFUL, f"{LABELS[CAREFUL]}: {shown}", reasons)
    detail = [state]
    if rr is not None:
        detail.append(f"R:R {rr:.2f}")
    target_first = _number(row.get("target_first"))
    if target_first is not None:
        detail.append(f"{target_first:.0f}% reached the target first")
    return Verdict(TAKE, f"{LABELS[TAKE]}: {', '.join(detail)}, no warnings")


def frame(rows: pd.DataFrame, *, min_rr: float = 2.0) -> list[Verdict]:
    """``judge`` for every row of a Setups frame."""
    return [judge(row, min_rr=min_rr) for row in rows.to_dict("records")]


def top(rows: pd.DataFrame, verdicts: list[Verdict], n: int = 3) -> pd.DataFrame:
    """The day's best `n` setups: verdict take before careful (never pass), then state (at entry first), then rank.

    ``verdict`` is the one-line text (as on Setups) and ``reasons`` the warnings behind it, both plain text;
    ``_verdict`` keeps the Verdict itself."""
    if rows.empty:
        return rows.assign(verdict=[], reasons=[], _verdict=[])
    out = rows.assign(verdict=[v.line for v in verdicts],
                      reasons=[" · ".join(text.rstrip(".") for _name, text in v.reasons) for v in verdicts],
                      _verdict=verdicts, _call=[ORDER[v.call] for v in verdicts],
                      _state=[ACTIONABLE.index(s) if s in ACTIONABLE else 99 for s in rows["state"]])
    out = out[out["_call"] < ORDER[PASS]]
    sort = ["_call", "_state"] + (["rank"] if "rank" in out.columns else [])
    return out.sort_values(sort, kind="stable").head(n).drop(columns=["_call", "_state"])
