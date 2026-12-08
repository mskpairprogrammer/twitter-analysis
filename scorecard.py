"""Author track records (forward-return backtests) and ticker-level confluence.

A "call" is a dated, directional mention of one ticker by one author: a trading tip on X, or a
self-tagged Bullish/Bearish Stocktwits message about exactly one symbol. Each call is scored by
the signed forward return of the stock's daily close over several trading-day horizons, so an
author's hit rate and average return measure whether following them would actually have paid.
"""

from __future__ import annotations

import json
import math
from contextlib import closing
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import edge_store
import medallion
import settings
import setups
import stocktwits_store

CALL_COLUMNS = ["source", "author", "ticker", "direction", "call_date", "url"]


def collect_calls(path: Path, since: str | None = None, until: str | None = None) -> pd.DataFrame:
    """Directional single-ticker calls from X tips and Stocktwits messages, de-duplicated per day."""
    bounds, params = "", []
    if since:
        bounds += " AND market_date >= ?"
        params.append(since)
    if until:
        bounds += " AND market_date <= ?"
        params.append(until)
    rows: list[tuple] = []
    with closing(medallion.connect(path)) as db:
        medallion.init_schema(db)
        stocktwits_store.ensure_schema(db)
        for author, ticker, sentiment, day, url in db.execute(
            "SELECT author, ticker, sentiment, market_date, url FROM silver_tips "
            "WHERE is_trading_tip=1 AND LOWER(sentiment) IN ('bullish','bearish') "
            f"AND ticker IS NOT NULL AND market_date IS NOT NULL{bounds}",
            params,
        ):
            symbol = setups.normalize_symbol(ticker)
            if symbol:
                rows.append(("x", author, symbol, 1 if sentiment.lower() == "bullish" else -1, day, url))
        for username, symbols, sentiment, day, url in db.execute(
            "SELECT username, symbols, sentiment, market_date, url FROM st_messages "
            f"WHERE LOWER(sentiment) IN ('bullish','bearish') AND symbols != '[]'{bounds}",
            params,
        ):
            try:
                listed = json.loads(symbols)
            except (TypeError, ValueError):
                continue
            if len(listed) != 1:
                continue
            symbol = setups.normalize_symbol(listed[0])
            if symbol:
                rows.append(("stocktwits", username, symbol, 1 if sentiment.lower() == "bullish" else -1, day, url))
    frame = pd.DataFrame(rows, columns=CALL_COLUMNS)
    if frame.empty:
        return frame
    frame["author_key"] = frame["author"].map(edge_store.author_key)
    frame = frame[frame["author_key"] != ""]
    return frame.drop_duplicates(["source", "author_key", "ticker", "direction", "call_date"]).reset_index(drop=True)


def compute_outcomes(calls: pd.DataFrame, bars: pd.DataFrame, horizons: list[int] | None = None) -> pd.DataFrame:
    """Add ``ret_<h>d`` (signed % return from the call-day close) for each horizon; NaN if unknown."""
    horizons = [int(h) for h in (horizons or settings.edge()["horizons"])]
    out = calls.copy()
    for horizon in horizons:
        out[f"ret_{horizon}d"] = np.nan
    out["has_bars"] = False
    if calls.empty or bars.empty:
        return out
    by_symbol = {s: g.sort_values("bar_date") for s, g in bars.groupby("symbol")}
    for symbol, group in calls.groupby("ticker"):
        symbol_bars = by_symbol.get(symbol)
        if symbol_bars is None or symbol_bars.empty:
            continue
        dates = np.array(symbol_bars["bar_date"].tolist(), dtype=str)
        closes = symbol_bars["close"].to_numpy(dtype=float)
        first = str(dates[0])
        call_dates = np.array(group["call_date"].tolist(), dtype=str)
        starts = np.searchsorted(dates, call_dates)
        # A call before the cached history begins (or after its last bar) has no valid entry price.
        usable = (starts < len(dates)) & (call_dates >= first)
        base_idx = np.where(starts < len(dates), starts, len(dates) - 1)
        base = closes[base_idx]
        direction = group["direction"].to_numpy(dtype=float)
        out.loc[group.index, "has_bars"] = usable
        for horizon in horizons:
            target = starts + horizon
            ok = usable & (target < len(dates))
            values = np.full(len(group), np.nan)
            values[ok] = (closes[target[ok]] / base[ok] - 1) * 100 * direction[ok]
            out.loc[group.index, f"ret_{horizon}d"] = values
    return out


def wilson(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total <= 0:
        return 0.0, 1.0
    p = successes / total
    denom = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    margin = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return max(centre - margin, 0.0), min(centre + margin, 1.0)


def verdict_for(scored: int, hit_low: float, hit_high: float, avg_ret: float, min_calls: int) -> str:
    if scored < min_calls:
        return "Insufficient data"
    if hit_low > 0.5 and avg_ret > 0:
        return "Follow"
    if hit_high < 0.5 and avg_ret < 0:
        return "Fade"
    return "Neutral"


def author_scorecard(outcomes: pd.DataFrame, horizon: int | None = None, min_calls: int | None = None) -> pd.DataFrame:
    """Per-author hit rate, average return and a Follow / Fade / Neutral verdict at one horizon."""
    cfg = settings.edge()
    horizon = int(cfg["scorecard_horizon"] if horizon is None else horizon)
    min_calls = int(cfg["min_calls"] if min_calls is None else min_calls)
    column = f"ret_{horizon}d"
    cols = ["source", "author", "calls", "scored", "hit_rate", "avg_return_pct", "median_return_pct",
            "hit_low", "verdict", "tickers", "author_key"]
    if outcomes.empty or column not in outcomes:
        return pd.DataFrame(columns=cols)
    rows = []
    for (source, key), group in outcomes.groupby(["source", "author_key"]):
        returns = group[column].dropna()
        scored = len(returns)
        wins = int((returns > 0).sum())
        low, high = wilson(wins, scored)
        avg = float(returns.mean()) if scored else 0.0
        rows.append(
            {
                "source": source,
                "author": group["author"].iloc[0],
                "calls": len(group),
                "scored": scored,
                "hit_rate": wins / scored if scored else None,
                "avg_return_pct": round(avg, 2) if scored else None,
                "median_return_pct": round(float(returns.median()), 2) if scored else None,
                "hit_low": round(low, 3),
                "verdict": verdict_for(scored, low, high, avg, min_calls),
                "tickers": group["ticker"].nunique(),
                "author_key": key,
            }
        )
    frame = pd.DataFrame(rows, columns=cols)
    order = {"Follow": 0, "Neutral": 1, "Insufficient data": 2, "Fade": 3}
    frame["_o"] = frame["verdict"].map(order)
    frame = frame.sort_values(["_o", "hit_low", "scored"], ascending=[True, False, False]).drop(columns="_o")
    return frame.reset_index(drop=True)


def verdict_map(scorecard: pd.DataFrame) -> dict[tuple[str, str], str]:
    if scorecard.empty:
        return {}
    return {(r.source, r.author_key): r.verdict for r in scorecard.itertuples(index=False)}


def author_note(scorecard_row: Any) -> str | None:
    """Short prompt text describing an author's track record, or None without enough data."""
    if scorecard_row is None or scorecard_row.verdict == "Insufficient data":
        return None
    return (
        f"{scorecard_row.verdict.lower()}: {scorecard_row.hit_rate:.0%} hit rate, "
        f"{scorecard_row.avg_return_pct:+.2f}% avg over {int(scorecard_row.scored)} calls"
    )


# ------------------------------------------------------------------ confluence


def ticker_dossier(
    window: pd.DataFrame,
    baseline: pd.DataFrame,
    *,
    days: int,
    baseline_days: int = 14,
    verdicts: dict[tuple[str, str], str] | None = None,
    muted: dict[str, set[str]] | None = None,
    spike: float | None = None,
) -> pd.DataFrame:
    """Group recent calls by ticker: unique authors, agreement, velocity, smart-vs-crowd divergence."""
    cols = ["ticker", "calls", "authors", "bull_authors", "bear_authors", "consensus", "x_net",
            "st_net", "follow_net", "velocity", "flags"]
    if window.empty:
        return pd.DataFrame(columns=cols)
    spike = float(settings.edge()["velocity_spike"] if spike is None else spike)
    verdicts = verdicts or {}
    muted = muted or {}

    def clean(frame: pd.DataFrame) -> pd.DataFrame:
        if frame.empty:
            return frame
        keep = [k not in muted.get(s, set()) for s, k in zip(frame["source"], frame["author_key"])]
        return frame[keep]

    window, baseline = clean(window), clean(baseline)
    baseline_rate = baseline.groupby("ticker").size() / max(baseline_days, 1) if not baseline.empty else {}
    rows = []
    for ticker, group in window.groupby("ticker"):
        # One vote per author per ticker: their latest call in the window.
        votes = group.sort_values("call_date").drop_duplicates(["source", "author_key"], keep="last")
        bull = votes[votes["direction"] > 0]
        bear = votes[votes["direction"] < 0]
        x_net = int((votes[votes["source"] == "x"]["direction"]).sum())
        st_net = int((votes[votes["source"] == "stocktwits"]["direction"]).sum())
        follow_net = sum(
            int(d) for s, k, d in zip(votes["source"], votes["author_key"], votes["direction"])
            if verdicts.get((s, k)) == "Follow"
        ) - sum(
            int(d) for s, k, d in zip(votes["source"], votes["author_key"], votes["direction"])
            if verdicts.get((s, k)) == "Fade"
        )
        rate = len(group) / max(days, 1)
        base = float(baseline_rate.get(ticker, 0.0)) if len(baseline_rate) else 0.0
        velocity = rate / max(base, 1 / max(baseline_days, 1))
        flags = []
        if len(group) >= 3 and velocity >= spike:
            flags.append("Mention spike")
        if follow_net != 0 and abs(st_net) >= 2 and (follow_net > 0) != (st_net > 0):
            flags.append("Smart vs crowd divergence")
        if len(bull) >= 2 and len(bear) == 0:
            flags.append("Unanimous bullish")
        if len(bear) >= 2 and len(bull) == 0:
            flags.append("Unanimous bearish")
        consensus = "Bullish" if len(bull) > len(bear) else "Bearish" if len(bear) > len(bull) else "Mixed"
        rows.append(
            {
                "ticker": ticker, "calls": len(group), "authors": len(votes), "bull_authors": len(bull),
                "bear_authors": len(bear), "consensus": consensus, "x_net": x_net, "st_net": st_net,
                "follow_net": follow_net, "velocity": round(velocity, 1), "flags": "; ".join(flags),
            }
        )
    frame = pd.DataFrame(rows, columns=cols)
    return frame.sort_values(["authors", "calls"], ascending=False).reset_index(drop=True)


def load_dossier(path: Path, *, days: int, as_of: date | None = None,
                 verdicts: dict[tuple[str, str], str] | None = None) -> pd.DataFrame:
    end = as_of or date.today()
    start = end - timedelta(days=days - 1)
    baseline_days = 14
    calls = collect_calls(path, since=(start - timedelta(days=baseline_days)).isoformat(), until=end.isoformat())
    if calls.empty:
        return ticker_dossier(calls, calls, days=days)
    in_window = calls["call_date"] >= start.isoformat()
    return ticker_dossier(
        calls[in_window], calls[~in_window], days=days, baseline_days=baseline_days,
        verdicts=verdicts, muted=edge_store.muted_authors(path),
    )
