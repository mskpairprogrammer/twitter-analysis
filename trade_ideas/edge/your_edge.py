"""Your edge versus the app's: do the trades you take beat the ideas the app ranked highest?

Both sides are scored the same way as the Track record (``idea_tracker.evaluate``): entered at the first
price someone could have traded after the moment that counts, with slippage both ways, and judged on the
return `horizon` trading days later, against SPY where its prices are cached.

* **Your trades**: journal entries marked open or closed (the ones you took, from Setups or by hand), from
  when you logged them. Entries only being watched don't count.
* **App's top 3**: ideas the consolidation ranked 1 to 3, from when they were first ranked, over the same
  period as your trades (from `match_days` before your first logged trade on).
* Your trades are matched with the ranked idea they came from (the same post, or else the same ticker and
  side ranked in the `match_days` before you logged it), which splits them into the app's picks and your own.
* **Passed on**: setups you passed on in Setups, from when you passed.

Your edge is your average minus the app's top 3. Inside the top 3, the ones you took against the ones you
skipped says whether your own filter adds or loses money. Nothing is scored until its whole horizon has passed.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from trade_ideas.core import medallion
from trade_ideas.core import settings
from trade_ideas.edge import idea_tracker
from trade_ideas.edge import scorecard
from trade_ideas.edge import setups

GROUPS = ("Your trades", "App's top 3", "Your trades the app ranked top 3", "Your own picks",
          "App's top 3 you didn't take", "Setups you passed on")
TAKEN = ("open", "closed")
MATCH_DAYS = 10


def _as_ideas(frame: pd.DataFrame, kind: str) -> pd.DataFrame:
    """Journal entries or decisions shaped like tracked ideas, so ``idea_tracker.evaluate`` scores them alike."""
    if frame is None or frame.empty:
        return pd.DataFrame()
    stamps = frame["created_at"].astype(str)
    return pd.DataFrame({
        "kind": kind, "row_id": frame["id"].to_numpy(), "ticker": frame["ticker"].map(setups.normalize_symbol).to_numpy(),
        "side": frame["side"].to_numpy(), "entry": frame["entry"].to_numpy(), "target": frame["target"].to_numpy(),
        "stop": frame["stop"].to_numpy(), "url": frame["url"].to_numpy() if "url" in frame else None,
        "posted_at": stamps.to_numpy(), "first_ranked": None, "asset_type": "stock",
        "market_date": [medallion.market_date(s, s) for s in stamps],
    })


def _match(trades: pd.DataFrame, ranked: pd.DataFrame, days: int) -> list[float | None]:
    """Each trade's app rank: the ranked idea with the same post, else the same ticker and side ranked in the
    `days` before the trade was logged (best rank wins)."""
    out: list[float | None] = []
    if ranked is None or ranked.empty:
        return [None] * len(trades)
    ranked = ranked[ranked["best_rank"].notna()]
    by_url = ranked.dropna(subset=["url"]).groupby("url")["best_rank"].min().to_dict()
    for trade in trades.itertuples(index=False):
        url = getattr(trade, "url", None)
        if isinstance(url, str) and url in by_url:
            out.append(float(by_url[url]))
            continue
        logged = str(trade.posted_at)
        since = _shift(logged, -days)
        near = ranked[(ranked["ticker"] == trade.ticker) & (ranked["side"] == trade.side)
                      & (ranked["first_ranked"].astype(str) <= logged) & (ranked["first_ranked"].astype(str) >= since)]
        out.append(float(near["best_rank"].min()) if not near.empty else None)
    return out


def _shift(stamp: str, days: int) -> str:
    try:
        moment = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
    except ValueError:
        return stamp
    return (moment + timedelta(days=days)).isoformat()


def _summary(name: str, group: pd.DataFrame, horizon: int) -> dict[str, Any]:
    ret, exc = f"ret_{horizon}d", f"exc_{horizon}d"
    basis = group[exc] if exc in group and group[exc].notna().any() else group.get(ret, pd.Series(dtype=float))
    basis = basis.dropna().astype(float)
    wins = int((basis > 0).sum())
    return {"group": name, "ideas": len(group), "scored": len(basis),
            "hit_rate": wins / len(basis) if len(basis) else None,
            "avg_excess_pct": round(float(group[exc].mean()), 2) if exc in group and group[exc].notna().any() else None,
            "avg_return_pct": round(float(group[ret].mean()), 2) if ret in group and group[ret].notna().any() else None,
            "se_pct": round(float(basis.std(ddof=1) / len(basis) ** 0.5), 2) if len(basis) > 1 else None}


def compare(path: Path, *, horizon: int | None = None, journal: pd.DataFrame | None = None,
            decisions: pd.DataFrame | None = None, ranked: pd.DataFrame | None = None,
            evaluate: Callable[..., pd.DataFrame] | None = None, match_days: int = MATCH_DAYS) -> dict[str, Any]:
    """``{"table", "trades", "horizon", "basis", "edge", "filter"}`` (see the module docstring).

    `edge` is your trades' average minus the app's top 3 (scored ones, same basis); `filter` is the top-3
    ideas you took minus the top-3 ideas you skipped. Either is None while a side has nothing scored."""
    from trade_ideas.edge import edge_store
    from trade_ideas.edge import risk

    horizon = int(settings.edge()["scorecard_horizon"] if horizon is None else horizon)
    evaluate = evaluate or (lambda frame: idea_tracker.evaluate(path, frame, horizons=[horizon]))
    journal = edge_store.journal(path) if journal is None else journal
    decisions = risk.decisions(path) if decisions is None else decisions
    empty = {"table": pd.DataFrame(columns=["group", "ideas", "scored", "hit_rate", "avg_excess_pct",
                                            "avg_return_pct", "se_pct"]),
             "trades": pd.DataFrame(), "horizon": horizon, "basis": "", "key": "avg_excess_pct", "edge": None,
             "filter": None}
    taken = journal[journal["status"].isin(TAKEN)] if not journal.empty else journal
    if taken.empty:
        return empty
    ranked = idea_tracker.evaluate(path, horizons=[horizon]) if ranked is None else ranked
    start = _shift(str(taken["created_at"].min()), -match_days)  # the ideas your first trade could have come from
    passes = decisions[decisions["decision"] == "pass"] if not decisions.empty else decisions
    mine = pd.concat([_as_ideas(taken, "trade"), _as_ideas(passes, "pass")], ignore_index=True)
    scored_mine = evaluate(mine)
    trades = scored_mine[scored_mine["kind"] == "trade"].reset_index(drop=True)
    trades["app_rank"] = _match(trades, ranked, match_days)
    passed = scored_mine[scored_mine["kind"] == "pass"]
    top = pd.DataFrame()
    if ranked is not None and not ranked.empty:
        stocks = ranked[ranked["best_rank"].notna()]
        if "asset_type" in stocks:
            stocks = stocks[stocks["asset_type"] != "option"]
        top = stocks[(stocks["best_rank"] <= 3) & (stocks["first_ranked"].astype(str) >= start)]
    picks = trades[trades["app_rank"].fillna(99) <= 3]  # your trades that came from a top-3 idea
    took_urls = set(picks["url"].dropna())
    took_keys = {(t, s) for t, s in zip(picks["ticker"], picks["side"])}
    top_taken_mask = (top["url"].isin(took_urls).to_numpy()
                      | np.array([(t, s) in took_keys for t, s in zip(top["ticker"], top["side"])], dtype=bool)) \
        if not top.empty else np.array([], dtype=bool)
    groups = [
        (GROUPS[0], trades),
        (GROUPS[1], top),
        (GROUPS[2], trades[trades["app_rank"].fillna(99) <= 3]),
        (GROUPS[3], trades[trades["app_rank"].fillna(99) > 3]),
        (GROUPS[4], top[~top_taken_mask] if not top.empty else top),
        (GROUPS[5], passed),
    ]
    table = pd.DataFrame([_summary(name, group, horizon) for name, group in groups])
    column, label = scorecard.pick_basis(pd.concat([trades, top], ignore_index=True) if not top.empty else trades, horizon)
    key = "avg_excess_pct" if column.startswith("exc_") else "avg_return_pct"
    rows = table.set_index("group")

    def gap(a: str, b: str) -> float | None:
        if not rows.loc[a, "scored"] or not rows.loc[b, "scored"]:
            return None
        x, y = rows.loc[a, key], rows.loc[b, key]
        return None if x is None or y is None or pd.isna(x) or pd.isna(y) else round(float(x) - float(y), 2)

    return {"table": table, "trades": trades, "horizon": horizon, "basis": label, "key": key,
            "edge": gap(GROUPS[0], GROUPS[1]), "filter": gap(GROUPS[2], GROUPS[4])}
