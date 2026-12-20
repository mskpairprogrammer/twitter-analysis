"""Last month's best authors: who made the most on calls posted over the last `days` days, for the For you page.

Uses the same author scoring as the Author scorecard (``scorecard.compute_outcomes``, the
`scorecard_horizon`-day hold, excess over the benchmark when its prices are there, each call capped at
`return_cap_pct`). A call counts only once its whole hold has closed, so the newest days of the month are
not in yet, and nothing is judged on prices that came after the board was made. Authors need at least
`min_calls` such calls; they are ranked by average return, then hit rate. Each row also carries the
author's all-time verdict (Follow / Fade / Neutral), so one lucky month stands next to the longer record.
"""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd

from trade_ideas.core import settings
from trade_ideas.edge import scorecard

COLUMNS = ["source", "author", "author_key", "calls", "hit_rate", "avg_return_pct", "best_ticker", "best_pct",
           "verdict", "basis"]


def board(outcomes: pd.DataFrame, *, today: date, days: int = 30, min_calls: int = 3, top: int = 10,
          horizon: int | None = None) -> pd.DataFrame:
    """The leaderboard from `outcomes` (``scorecard.compute_outcomes``): calls posted in the `days` up to
    `today` whose `horizon`-day hold had closed. Empty when nobody has `min_calls` scored calls."""
    cfg = settings.edge()
    horizon = int(cfg["scorecard_horizon"] if horizon is None else horizon)
    if outcomes is None or outcomes.empty or f"ret_{horizon}d" not in outcomes:
        return pd.DataFrame(columns=COLUMNS)
    column, label = scorecard.pick_basis(outcomes, horizon)
    cap = float(cfg["return_cap_pct"])
    first = (today - timedelta(days=int(days))).isoformat()
    dated = outcomes["call_date"].astype(str).str[:10]
    month = outcomes[(dated >= first) & (dated <= today.isoformat())]
    month = month[month[column].notna()].assign(_ret=lambda f: f[column].clip(-cap, cap))
    if month.empty:
        return pd.DataFrame(columns=COLUMNS)
    verdicts = scorecard.verdict_map(scorecard.author_scorecard(outcomes, horizon))
    rows = []
    for (source, key), group in month.groupby(["source", "author_key"]):
        if len(group) < int(min_calls):
            continue
        best = group.loc[group["_ret"].idxmax()]
        rows.append({"source": source, "author": group["author"].iloc[0], "author_key": key, "calls": len(group),
                     "hit_rate": float((group["_ret"] > 0).mean()), "avg_return_pct": round(float(group["_ret"].mean()), 2),
                     "best_ticker": best["ticker"], "best_pct": round(float(best["_ret"]), 1),
                     "verdict": verdicts.get((source, key), "Insufficient data"), "basis": label})
    out = pd.DataFrame(rows, columns=COLUMNS)
    if out.empty:
        return out
    out = out.sort_values(["avg_return_pct", "hit_rate", "calls"], ascending=False).head(int(top)).reset_index(drop=True)
    out.attrs.update(basis=label, horizon=horizon, first=first)
    return out
