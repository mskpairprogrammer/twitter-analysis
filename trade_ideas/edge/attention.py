"""Unusual attention: is a ticker talked about far more than usual, and has the price already moved?

* **Attention ratio.** Mentions of a market (calls from X, Stocktwits and YouTube, either way) over the last
  `attention_days` days, against its own usual rate over the `attention_baseline_days` before that. At
  `attention_ratio` times the usual rate, with at least `attention_min_mentions` mentions, it is unusual.
* **Already moved.** The stock's move over the same `attention_days` sessions, in multiples of its 14-day
  ATR (as a % of price), signed by the way the crowd (or the call) leans.

Together they say whether the crowd is early or late:

* ``early``: unusual attention, and the price has moved less than `attention_late_atr` ATRs its way.
* ``late``: unusual attention, and the price already moved `attention_late_atr` ATRs or more its way.
* ``against the move``: unusual attention while the price moved that far the *other* way.
* ``usual attention``: not unusual. ``unknown`` without prices. On the live list, ``split crowd`` is unusual
  attention with no clear lean (neither side has twice the other's calls).

For a past call, mentions are counted on the days *before* the call's day and the move ends at the last
close before it, so nothing it is tagged with was unknown when it was posted. Signal lab tests the
buckets like any other signal.
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd

from trade_ideas.core import markets
from trade_ideas.core import settings

TIMING = ["early", "late", "against the move", "split crowd", "usual attention", "unknown"]
MAX_AGE_DAYS = 7  # a last close older than this (calendar days) is too stale to judge the move


def config(cfg: dict[str, Any] | None = None) -> dict[str, float]:
    cfg = cfg or settings.edge()
    return {"days": int(cfg.get("attention_days", 5)), "baseline": int(cfg.get("attention_baseline_days", 30)),
            "ratio": float(cfg.get("attention_ratio", 3.0)), "min": int(cfg.get("attention_min_mentions", 3)),
            "late": float(cfg.get("attention_late_atr", 1.5))}


def price_table(bars: pd.DataFrame, cfg: dict[str, Any] | None = None) -> pd.DataFrame:
    """Per symbol and close: the % move over `attention_days` sessions and the 14-day ATR %, as of that close."""
    from trade_ideas.edge import price_signals

    return price_signals.table(bars, {"momentum_days": config(cfg)["days"]})


def _ordinals(universe: pd.DataFrame) -> dict[str, np.ndarray]:
    """Sorted mention days (as ordinals) per market."""
    if universe is None or universe.empty:
        return {}
    frame = universe.assign(market=universe["market"].fillna(universe["ticker"].map(markets.market_of))
                            if "market" in universe else universe["ticker"].map(markets.market_of))
    days = frame["call_date"].map(lambda d: date.fromisoformat(str(d)[:10]).toordinal())
    return {str(m): np.sort(days.loc[idx].to_numpy()) for m, idx in frame.groupby("market").groups.items()}


def ratio(days: np.ndarray, end: int, cfg: dict[str, float]) -> tuple[int, float, float]:
    """``(recent, usual, ratio)`` for mentions in the `days` window ending before ordinal `end`.

    `usual` is the expected count for a window of that length at the baseline rate (at least 0.5, so a
    ticker nobody mentioned before needs a few mentions, not one, to count as unusual)."""
    recent = int(np.searchsorted(days, end, side="left") - np.searchsorted(days, end - cfg["days"], side="left"))
    before = int(np.searchsorted(days, end - cfg["days"], side="left")
                 - np.searchsorted(days, end - cfg["days"] - cfg["baseline"], side="left"))
    usual = max(before / cfg["baseline"] * cfg["days"], 0.5)
    return recent, usual, recent / usual


def move_atr(prices: pd.DataFrame | None, symbol: str, day: str) -> tuple[float | None, float | None]:
    """``(move %, move in ATRs)`` over the attention window, from the last close strictly before `day`."""
    if prices is None or prices.empty:
        return None, None
    group = prices[prices["symbol"] == str(symbol or "").upper()]
    if group.empty:
        return None, None
    dates = group["bar_date"].to_numpy(dtype=str)
    position = int(np.searchsorted(dates, str(day)[:10], side="left")) - 1
    if position < 0:
        return None, None
    row = group.iloc[position]
    if date.fromisoformat(str(day)[:10]).toordinal() - date.fromisoformat(str(row["bar_date"])).toordinal() > MAX_AGE_DAYS:
        return None, None
    move, atr = row["ret_pct"], row["atr_pct"]
    if pd.isna(move):
        return None, None
    move = float(move)
    return move, (move / float(atr) if not pd.isna(atr) and float(atr) > 0 else None)


def timing(recent: int, attention: float, moved_atr: float | None, lean: int, cfg: dict[str, float]) -> str:
    """The bucket for one market: early / late / against the move / usual attention / unknown."""
    if recent < cfg["min"] or attention < cfg["ratio"]:
        return "usual attention"
    if moved_atr is None or not lean:
        return "unknown"
    signed = moved_atr * (1 if lean > 0 else -1)
    if signed >= cfg["late"]:
        return "late"
    return "against the move" if signed <= -cfg["late"] else "early"


def tag(calls: pd.DataFrame, universe: pd.DataFrame, prices: pd.DataFrame | None,
        cfg: dict[str, Any] | None = None) -> list[str]:
    """Per call: its attention timing, from mentions on prior days and the close before the call's day."""
    if calls is None or calls.empty:
        return []
    if prices is None or prices.empty:
        return ["unknown"] * len(calls)
    c = config(cfg)
    by_market = _ordinals(universe)
    market_of = calls["market"].fillna(calls["ticker"].map(markets.market_of)) if "market" in calls \
        else calls["ticker"].map(markets.market_of)
    by_symbol = {str(s): g for s, g in prices.groupby("symbol")}
    out = []
    for market, ticker, day, direction in zip(market_of, calls["ticker"], calls["call_date"], calls["direction"]):
        end = date.fromisoformat(str(day)[:10]).toordinal()
        recent, _usual, attention = ratio(by_market.get(str(market), np.array([], dtype=int)), end, c)
        _move, moved = move_atr(by_symbol.get(str(ticker or "").upper()), str(ticker), str(day))
        out.append(timing(recent, attention, moved, int(direction or 0), c))
    return out


def live(universe: pd.DataFrame, prices: pd.DataFrame | None, today: date | None = None,
         cfg: dict[str, Any] | None = None, *, limit: int = 30) -> pd.DataFrame:
    """Markets with the most unusual attention right now (mentions through today, the latest close).

    Columns: market, ticker, mentions, usual, ratio, bullish, bearish, lean, move_pct, move_atr, timing."""
    cols = ["market", "ticker", "mentions", "usual", "ratio", "bullish", "bearish", "lean", "move_pct", "move_atr",
            "timing"]
    if universe is None or universe.empty:
        return pd.DataFrame(columns=cols)
    c = config(cfg)
    today = today or date.today()
    end = today.toordinal() + 1  # today's mentions count
    frame = universe.assign(market=universe["market"].fillna(universe["ticker"].map(markets.market_of))
                            if "market" in universe else universe["ticker"].map(markets.market_of))
    first = (today - timedelta(days=c["days"] - 1)).isoformat()
    recent_calls = frame[frame["call_date"].astype(str).str[:10].between(first, today.isoformat())]
    by_market = _ordinals(frame)
    tomorrow = (today + timedelta(days=1)).isoformat()
    rows = []
    for market, group in recent_calls.groupby("market"):
        mentions, usual, attention = ratio(by_market[str(market)], end, c)
        bulls, bears = int((group["direction"] > 0).sum()), int((group["direction"] < 0).sum())
        lean = 1 if bulls >= 2 * max(bears, 0.5) else -1 if bears >= 2 * max(bulls, 0.5) else 0
        ticker = markets.priced_as(str(market))
        move, moved = move_atr(prices, ticker, tomorrow)
        if move is None:
            ticker = str(group["ticker"].mode().iloc[0])
            move, moved = move_atr(prices, ticker, tomorrow)
        unusual = mentions >= c["min"] and attention >= c["ratio"]
        state = timing(mentions, attention, moved, lean, c) if lean or not unusual else "split crowd"
        rows.append({"market": market, "ticker": ticker, "mentions": mentions, "usual": round(usual, 1),
                     "ratio": round(attention, 1), "bullish": bulls, "bearish": bears,
                     "lean": {1: "bullish", -1: "bearish", 0: "split"}[lean],
                     "move_pct": None if move is None else round(move, 1),
                     "move_atr": None if moved is None else round(moved, 1), "timing": state})
    out = pd.DataFrame(rows, columns=cols)
    if out.empty:
        return out
    return out.sort_values(["ratio", "mentions"], ascending=False).head(limit).reset_index(drop=True)
