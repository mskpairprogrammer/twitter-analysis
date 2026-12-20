"""Strategy backtest: turn the scored calls into a portfolio you could have traded, and measure it.

A rule picks calls (feature buckets, direction, the author's record so far), and the simulator
trades them like a small account:

* **Entry and exit** follow the same honest timing as the scorecard: the first price someone could
  have acted on, then the close `horizon` sessions later (sessions from the benchmark's calendar).
* **No lookahead.** An author's record at a call only counts their earlier calls whose exit came
  before this entry. That record (shrunk toward zero, like `evidence`) also ranks calls on busy days.
* **A real account.** At most `max_positions` open at once, each sized at 1/`max_positions` of the
  equity at entry; at most `max_new_per_day` new trades a day; one position per ticker; slippage on
  entry and exit. Calls that don't fit are skipped (and the reason recorded), not squeezed in.
* **Older vs newer.** The same rule is also run separately on the older calls and the newest
  `oos_fraction`, so a rule that only worked on old data shows it.

* **Marked daily.** With the stocks' daily bars, open trades are marked at each close, so the curve,
  Sharpe and drawdown include swings while positions are open (without bars, equity only moves when a
  trade closes, and the drawdown understates them).
* **Optional ATR stop.** A stop `stop_atr` ATRs from the entry (ATR from the 14 sessions before the
  fill, so nothing from the trade itself). A bar that opens past the stop exits at that open, not at
  the stop price: gaps are charged in full. A call whose stock has too little history before the fill
  for an ATR is skipped (and the reason recorded), never traded without the stop.
* **Period by period.** The calls are also cut into `folds` stretches of equal size and the rule is run
  on each alone, so one lucky stretch can't carry the result.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from trade_ideas.core import settings
from trade_ideas.edge import scorecard

TRADING_DAYS = 252


@dataclass
class Rule:
    horizon: int = 5
    basis: str = "raw"                                  # raw: the stock's own move; excess: hedged with the benchmark
    direction: str = "both"                             # both | long | short
    allowed: dict[str, list[str]] = field(default_factory=dict)  # feature -> buckets kept (missing = all)
    min_prior_calls: int = 0                            # author's calls closed before this entry
    min_prior_score: float | None = None                # author's shrunk average return so far, %
    max_positions: int = 10
    max_new_per_day: int = 5
    slippage_bps: float = 10.0
    stop_atr: float = 0.0                               # stop this many ATRs from the entry (0 = hold to the end)
    folds: int = 4                                      # stretches the calls are cut into for the period check

ATR_DAYS = 14


def timing(frame: pd.DataFrame, calendar: list[str], horizon: int) -> pd.DataFrame:
    """Add fill_date and exit_date from the trading calendar, matching the scorecard's entry rule."""
    out = frame.copy()
    dates = np.array(sorted(calendar), dtype=str)
    out["fill_date"], out["exit_date"] = None, None
    if out.empty or not len(dates) or "entry_date" not in out:
        return out
    wanted = out["entry_date"].astype(str).to_numpy()
    start = np.searchsorted(dates, wanted)
    inside = start < len(dates)
    safe = np.where(inside, start, len(dates) - 1)
    open_mode = (out["entry_mode"].astype(str).to_numpy() == "open") | (dates[safe] != wanted)
    end = start + int(horizon) - open_mode.astype(int)
    ok = inside & (end >= 0) & (end < len(dates))
    out.loc[ok, "fill_date"] = dates[safe[ok]]
    out.loc[ok, "exit_date"] = dates[end[ok]]
    return out


def prior_record(frame: pd.DataFrame, column: str, *, k: float, cap: float) -> pd.DataFrame:
    """Add prior_calls and prior_score: the author's calls that closed before this one was entered."""
    out = frame.copy()
    out["prior_calls"], out["prior_score"] = 0, 0.0
    if out.empty:
        return out
    # Positional arrays, one pass per author: per-group DataFrame writes were most of the backtest's time.
    values = pd.to_numeric(out[column], errors="coerce").clip(-cap, cap).to_numpy(dtype=float)
    exits = out["exit_date"].to_numpy(dtype=object)
    fills = out["fill_date"].to_numpy(dtype=object)
    has_fill = pd.notna(fills)
    usable = ~np.isnan(values) & pd.notna(exits) & has_fill
    counts_all = np.zeros(len(out), dtype=int)
    scores_all = np.zeros(len(out), dtype=float)
    for positions in out.groupby(["source", "author_key"], sort=False).indices.values():
        mine = positions[usable[positions]]
        if not len(mine):
            continue
        mine = mine[np.argsort(exits[mine].astype(str), kind="stable")]
        sums = np.concatenate([[0.0], np.cumsum(values[mine])])
        known = positions[has_fill[positions]]
        counts = np.searchsorted(exits[mine].astype(str), fills[known].astype(str), side="left")
        counts_all[known] = counts
        scores_all[known] = np.round(np.divide(sums[counts], counts + k, out=np.zeros(len(counts)), where=counts > 0), 3)
    out["prior_calls"], out["prior_score"] = counts_all, scores_all
    return out


AUTHOR_RECORD_EDGE_PCT = 0.25  # shrunk record beyond +/- this % counts as winning / losing
AUTHOR_RECORD_MIN_CALLS = 3


def trading_calendar(bars: pd.DataFrame, benchmark: str | None = None) -> list[str]:
    """Sessions from the benchmark's bars, else every day any symbol traded."""
    if bars.empty:
        return []
    benchmark = (benchmark or str(settings.edge().get("benchmark") or "SPY")).upper()
    calendar = sorted(bars.loc[bars["symbol"] == benchmark, "bar_date"].astype(str).unique())
    return calendar or sorted(bars["bar_date"].astype(str).unique())


def add_author_record(frame: pd.DataFrame, calendar: list[str], *, horizon: int | None = None,
                      basis: str = "excess") -> pd.DataFrame:
    """Tag each call with the author's record at the time: ``author_record`` (bucket) and ``author_prior``.

    Only the author's calls whose `horizon`-day exit came before this call's entry count, shrunk toward
    zero as in the strategy backtest, so the tag never uses an outcome that wasn't known yet."""
    cfg = settings.edge()
    horizon = int(cfg["scorecard_horizon"] if horizon is None else horizon)
    out = frame.copy()
    if out.empty:
        return out.assign(author_record=pd.Series(dtype=object), author_prior=pd.Series(dtype=float))
    column, _label = scorecard.pick_basis(out, horizon, basis)
    if column not in out:
        return out.assign(author_record="fewer than 3 closed calls", author_prior=np.nan)
    timed = prior_record(timing(out, calendar, horizon), column, k=float(cfg["shrinkage_calls"]),
                         cap=float(cfg["return_cap_pct"]))
    calls, prior = timed["prior_calls"].to_numpy(), timed["prior_score"].to_numpy(dtype=float)
    enough = calls >= AUTHOR_RECORD_MIN_CALLS
    edge = AUTHOR_RECORD_EDGE_PCT
    out["author_record"] = np.where(~enough, f"fewer than {AUTHOR_RECORD_MIN_CALLS} closed calls",
                                    np.where(prior > edge, "winning record",
                                             np.where(prior < -edge, "losing record", "about flat")))
    out["author_prior"] = np.where(enough, prior, np.nan)
    return out


def candidates(frame: pd.DataFrame, rule: Rule, calendar: list[str]) -> pd.DataFrame:
    """Calls the rule would consider, with timing, P&L column `pnl_pct` and the point-in-time author record."""
    cfg = settings.edge()
    column, _label = scorecard.pick_basis(frame, rule.horizon, rule.basis)
    if frame.empty or column not in frame:
        return frame.iloc[0:0].assign(pnl_pct=[], fill_date=[], exit_date=[], prior_calls=[], prior_score=[])
    timed = timing(frame, calendar, rule.horizon)
    timed = prior_record(timed, column, k=float(cfg["shrinkage_calls"]), cap=float(cfg["return_cap_pct"]))
    keep = timed[column].notna() & timed["fill_date"].notna()
    if rule.direction == "long":
        keep &= timed["direction"] > 0
    elif rule.direction == "short":
        keep &= timed["direction"] < 0
    for feature, buckets in rule.allowed.items():
        if feature in timed:
            keep &= timed[feature].astype(str).isin([str(b) for b in buckets])
    keep &= timed["prior_calls"] >= int(rule.min_prior_calls)
    if rule.min_prior_score is not None:
        keep &= timed["prior_score"] >= float(rule.min_prior_score)
    out = timed[keep].copy()
    out["pnl_pct"] = out[column].astype(float) - 2 * float(rule.slippage_bps) / 100
    return out.sort_values(["fill_date", "prior_score"], ascending=[True, False], kind="stable")


def _bars_by_symbol(bars: pd.DataFrame) -> dict[str, dict[str, np.ndarray]]:
    """Each symbol's bars as plain arrays, sorted by date, built once per backtest (not once per trade)."""
    if bars.empty or "close" not in bars:
        return {}
    # One sort and plain arrays for all symbols, then split at each symbol's first row: much faster than
    # sorting group by group.
    frame = bars.assign(symbol=bars["symbol"].astype(str), bar_date=bars["bar_date"].astype(str))
    frame = frame.sort_values(["symbol", "bar_date"], kind="stable").drop_duplicates(["symbol", "bar_date"], keep="last")
    symbols = frame["symbol"].to_numpy(dtype=object)
    columns = {"date": frame["bar_date"].to_numpy(dtype=object), "close": frame["close"].to_numpy(dtype=float)}
    columns["open"] = frame["open"].to_numpy(dtype=float) if "open" in frame else columns["close"]
    if {"high", "low"}.issubset(frame.columns):
        columns["high"], columns["low"] = frame["high"].to_numpy(dtype=float), frame["low"].to_numpy(dtype=float)
    starts = np.flatnonzero(np.r_[True, symbols[1:] != symbols[:-1]]) if len(symbols) else np.array([], dtype=int)
    ends = np.r_[starts[1:], len(symbols)]
    return {str(symbols[a]): {name: values[a:b] for name, values in columns.items()} for a, b in zip(starts, ends)}


def _path(group: dict[str, np.ndarray] | None, fill: str, exit_: str, entry_date: str,
          mode: str) -> dict[str, Any] | None:
    """The bars a trade lives through: entry price (same rule as the scorecard), then fill..exit bars."""
    if group is None or not len(group["date"]):
        return None
    dates = group["date"]
    start = int(np.searchsorted(dates, fill))
    stop = int(np.searchsorted(dates, exit_, side="right"))
    if start >= len(dates) or dates[start] != fill or stop <= start:
        return None
    open_mode = mode == "open" or fill != entry_date
    opening = group["open"][start]
    base = float(opening) if open_mode and np.isfinite(opening) else float(group["close"][start])
    if not base or not np.isfinite(base):
        return None
    return {"group": group, "start": start, "stop": stop, "base": base, "open_mode": open_mode}


def _atr(group: dict[str, np.ndarray], before: int, days: int = ATR_DAYS) -> float | None:
    """Average true range of the `days` sessions before index `before` (None without highs and lows)."""
    if "high" not in group or before < days + 1:
        return None
    window = slice(before - days, before)
    high, low = group["high"][window], group["low"][window]
    prev = group["close"][before - days - 1:before - 1]
    true_range = np.maximum.reduce([high - low, np.abs(high - prev), np.abs(low - prev)])
    value = float(np.mean(true_range))
    return value if np.isfinite(value) and value > 0 else None


def _walk(path: dict[str, Any], direction: int, stop_atr: float) -> tuple[pd.Series, str | None]:
    """Signed % move from the entry at each close, cut at the stop. Returns (marks, stop_date or None).

    The stop is checked from the fill bar for an open entry (the low came after the open) and from the
    next bar for a close entry. A bar that opens beyond the stop exits at its open."""
    group, start, end, base = path["group"], path["start"], path["stop"], path["base"]
    window = slice(start, end)
    marks = (group["close"][window] / base - 1) * direction * 100
    dates = group["date"][window]
    atr = _atr(group, start) if stop_atr > 0 else None
    if atr is None:
        return pd.Series(marks, index=dates), None
    level = base - direction * stop_atr * atr
    opens, lows, highs = group["open"][window], group["low"][window], group["high"][window]
    first = 0 if path["open_mode"] else 1
    gapped = (opens <= level) if direction > 0 else (opens >= level)
    touched = (lows <= level) if direction > 0 else (highs >= level)
    hits = np.flatnonzero((gapped | touched)[first:])
    if not len(hits):
        return pd.Series(marks, index=dates), None
    i = int(hits[0]) + first
    price = opens[i] if gapped[i] else level
    marks = np.append(marks[:i], (price / base - 1) * direction * 100)
    return pd.Series(marks, index=dates[:i + 1]), str(dates[i])


def with_paths(picks: pd.DataFrame, bars: pd.DataFrame, rule: Rule, benchmark: str) -> pd.DataFrame:
    """Add each pick's daily `marks` (signed %, before costs) and apply the optional ATR stop.

    A stopped trade gets its new `exit_date`, `stopped` = True and a `pnl_pct` from the stop (or the
    gapped open), hedged with the benchmark over the shortened hold when the rule is hedged.

    With a stop in the rule, a pick whose stop can't be set (fewer than ``ATR_DAYS + 1`` sessions of the
    stock's bars before the fill, or no bars at all) gets ``no_stop`` = True and is skipped by `simulate`,
    so the result never mixes stopped trades with ones quietly held to the end."""
    out = picks.copy()
    out["marks"], out["stopped"] = None, False
    wants_stop = float(rule.stop_atr) > 0
    out["no_stop"] = wants_stop
    by_symbol = _bars_by_symbol(bars)
    if out.empty or not by_symbol:
        return out
    hedged = rule.basis == "excess" and "excess" in scorecard.pick_basis(picks, rule.horizon, rule.basis)[1]
    bench = by_symbol.get(benchmark)
    cost = 2 * float(rule.slippage_bps) / 100
    marks_col, stopped_col, no_stop_col = [], [], []
    exits, pnls = out["exit_date"].tolist(), out["pnl_pct"].astype(float).tolist()
    for position, row in enumerate(out.itertuples()):
        args = (str(row.fill_date), str(row.exit_date), str(row.entry_date), str(row.entry_mode))
        path = _path(by_symbol.get(str(row.ticker)), *args)
        marks, stop_date, no_stop = None, None, wants_stop
        if path is not None:
            if wants_stop:
                no_stop = _atr(path["group"], path["start"]) is None
            direction = int(np.sign(row.direction)) or 1
            marks, stop_date = _walk(path, direction, float(rule.stop_atr))
            if hedged:
                bench_path = _path(bench, *args)
                if bench_path is None:
                    # No benchmark bar to hedge the marks with. A trade the stop would have cut can't be
                    # scored here, so with a stop it is skipped rather than held to the end unstopped.
                    marks, stop_date, no_stop = None, None, wants_stop
                else:
                    moves, _ = _walk(bench_path, direction, 0.0)
                    marks = marks - moves.reindex(marks.index).ffill().fillna(0.0)
        if stop_date is not None:
            exits[position] = stop_date
            pnls[position] = float(marks.iloc[-1]) - cost
        marks_col.append(marks)
        stopped_col.append(stop_date is not None)
        no_stop_col.append(no_stop)
    out["marks"], out["stopped"], out["no_stop"] = marks_col, stopped_col, no_stop_col
    out["exit_date"], out["pnl_pct"] = exits, pnls
    return out.sort_values(["fill_date", "prior_score"], ascending=[True, False], kind="stable")


def simulate(picks: pd.DataFrame, rule: Rule, calendar: list[str]) -> dict[str, Any]:
    """Trade the picks in order; returns trades (with taken/skip reason), a daily equity curve and stats."""
    trades = picks.copy()
    trades["taken"], trades["skip"] = False, ""
    equity, start = 100.0, 100.0
    open_heap: list[tuple[str, int, float, float]] = []  # (exit_date, position, alloc, pnl_pct)
    held: dict[str, int] = {}
    closes: list[tuple[str, float]] = []
    open_counts: list[int] = []
    new_today: dict[str, int] = {}
    allocs: dict[Any, float] = {}

    tickers = trades["ticker"].tolist()
    taken_col, skip_col = [False] * len(trades), [""] * len(trades)
    no_stop = trades["no_stop"].astype(bool).tolist() if "no_stop" in trades else [False] * len(trades)

    def close_before(day: str | None) -> None:
        nonlocal equity
        while open_heap and (day is None or open_heap[0][0] < day):
            exit_date, position, alloc, pnl = heapq.heappop(open_heap)
            equity += alloc * pnl / 100
            ticker = tickers[position]
            held[ticker] -= 1
            if not held[ticker]:
                del held[ticker]
            closes.append((exit_date, equity))

    # Plain lists, not a DataFrame write per row: the backtest runs this once per period and stretch.
    rows = zip(trades.index, trades["fill_date"].astype(str), trades["exit_date"].astype(str),
               trades["pnl_pct"].astype(float))
    for position, (row, day, exit_date, pnl) in enumerate(rows):
        ticker = tickers[position]
        close_before(day)
        if no_stop[position]:
            skip_col[position] = f"no stop: under {ATR_DAYS + 1} sessions of prices before entry"
        elif new_today.get(day, 0) >= int(rule.max_new_per_day):
            skip_col[position] = "daily limit"
        elif len(open_heap) >= int(rule.max_positions):
            skip_col[position] = "account full"
        elif ticker in held:
            skip_col[position] = "already holding"
        else:
            alloc = equity / int(rule.max_positions)
            allocs[row] = alloc
            heapq.heappush(open_heap, (exit_date, position, alloc, pnl))
            held[ticker] = held.get(ticker, 0) + 1
            new_today[day] = new_today.get(day, 0) + 1
            taken_col[position] = True
            open_counts.append(len(open_heap))
    close_before(None)
    trades["taken"], trades["skip"] = taken_col, skip_col

    taken = trades[trades["taken"]]
    curve = pd.Series(dtype=float)
    if not taken.empty:
        days = [d for d in sorted(calendar) if str(taken["fill_date"].min()) <= d <= str(taken["exit_date"].max())]
        points = pd.Series({d: e for d, e in closes}).groupby(level=0).last()
        curve = pd.Series(np.nan, index=days, dtype=float)
        curve.iloc[0] = start
        curve.update(points)
        curve = curve.ffill()
        curve = curve + _open_marks(taken, allocs, days, float(rule.slippage_bps))
    marked = bool(len(taken)) and "marks" in taken and taken["marks"].map(lambda m: m is not None).all()
    return {"trades": trades, "curve": curve, "stats": stats(curve, taken, open_counts), "marked": marked}


def _open_marks(taken: pd.DataFrame, allocs: dict[Any, float], days: list[str], slippage_bps: float) -> pd.Series:
    """What open trades add to (or take from) the account at each close before they exit."""
    total = pd.Series(0.0, index=days)
    if "marks" not in taken:
        return total
    entry_cost = slippage_bps / 100
    for row, marks in taken["marks"].items():
        if marks is None or not len(marks):
            continue
        fill, exit_ = str(taken.at[row, "fill_date"]), str(taken.at[row, "exit_date"])
        held = [d for d in days if fill <= d < exit_]  # on the exit day the closed equity already has it
        if not held:
            continue
        values = marks.reindex(sorted(set(marks.index) | set(held))).ffill().reindex(held).fillna(0.0)
        total.loc[held] += allocs[row] * (values.to_numpy() - entry_cost) / 100
    return total


def curve_stats(curve: pd.Series) -> dict[str, float | None]:
    """Total and annualized return, Sharpe and worst drawdown of a daily value series."""
    if curve is None or len(curve) < 2:
        return {"total_pct": None, "annual_pct": None, "sharpe": None, "max_dd_pct": None}
    values = curve.to_numpy(dtype=float)
    daily = values[1:] / values[:-1] - 1
    years = max(len(values) - 1, 1) / TRADING_DAYS
    total = values[-1] / values[0] - 1
    sd = float(np.std(daily, ddof=1)) if len(daily) > 1 else 0.0
    peak = np.maximum.accumulate(values)
    return {
        "total_pct": round(total * 100, 2),
        "annual_pct": round(((1 + total) ** (1 / years) - 1) * 100, 2) if total > -1 else -100.0,
        "sharpe": round(float(np.mean(daily)) / sd * np.sqrt(TRADING_DAYS), 2) if sd > 0 else None,
        "max_dd_pct": round(float(np.min(values / peak - 1)) * 100, 2),
    }


def stats(curve: pd.Series, taken: pd.DataFrame, open_counts: list[int] | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {"trades": len(taken), **curve_stats(curve)}
    pnl = taken["pnl_pct"].astype(float) if not taken.empty else pd.Series(dtype=float)
    wins, losses = pnl[pnl > 0], pnl[pnl <= 0]
    out["win_rate"] = round(float((pnl > 0).mean()), 3) if len(pnl) else None
    out["avg_trade_pct"] = round(float(pnl.mean()), 2) if len(pnl) else None
    out["avg_win_pct"] = round(float(wins.mean()), 2) if len(wins) else None
    out["avg_loss_pct"] = round(float(losses.mean()), 2) if len(losses) else None
    out["profit_factor"] = round(float(wins.sum() / -losses.sum()), 2) if len(losses) and losses.sum() < 0 else None
    out["avg_open"] = round(float(np.mean(open_counts)), 1) if open_counts else None
    return out


def benchmark_curve(bars: pd.DataFrame, symbol: str, days: list[str]) -> pd.Series:
    """The benchmark's closes over `days`, rescaled to start at 100."""
    if bars.empty or not days:
        return pd.Series(dtype=float)
    closes = bars[bars["symbol"] == symbol].set_index("bar_date")["close"].astype(float)
    closes = closes[~closes.index.duplicated(keep="last")].reindex(days).ffill().dropna()
    return closes / closes.iloc[0] * 100 if len(closes) else closes


def backtest(frame: pd.DataFrame, bars: pd.DataFrame, rule: Rule) -> dict[str, Any]:
    """Run the rule on all calls and on older / newer calls separately.

    Returns: picks (all candidate calls with taken/skip), curve, bench (benchmark curve over the same days),
    stats, periods (a row per period: all, older, newer, with the benchmark's return), basis label."""
    cfg = settings.edge()
    benchmark = str(cfg.get("benchmark") or "SPY").upper()
    calendar = trading_calendar(bars, benchmark)
    _column, label = scorecard.pick_basis(frame, rule.horizon, rule.basis)
    picks = with_paths(candidates(frame, rule, calendar), bars, rule, benchmark)
    result = simulate(picks, rule, calendar)
    result["bench"] = benchmark_curve(bars, benchmark, list(result["curve"].index))
    result["basis"] = label
    result["benchmark"] = benchmark
    periods = [{"period": "All", **_period_row(result, bars, benchmark)}]
    if len(picks) >= 2:
        cut = str(picks["fill_date"].iloc[int(len(picks) * (1 - float(cfg["oos_fraction"])))])
        for name, part in (("Older", picks[picks["fill_date"] < cut]), (f"Newer (from {cut})", picks[picks["fill_date"] >= cut])):
            run = simulate(part, rule, calendar)
            run["bench"] = benchmark_curve(bars, benchmark, list(run["curve"].index))
            periods.append({"period": name, **_period_row(run, bars, benchmark)})
    result["periods"] = pd.DataFrame(periods)
    result["folds"] = _folds(picks, rule, calendar, bars, benchmark)
    return result


def _folds(picks: pd.DataFrame, rule: Rule, calendar: list[str], bars: pd.DataFrame, benchmark: str) -> pd.DataFrame:
    """The rule run alone on each of `rule.folds` stretches of calls (equal numbers of calls, by fill date)."""
    cols = ["period", "trades", "win_rate", "avg_trade_pct", "total_pct", "annual_pct", "sharpe", "max_dd_pct",
            "bench_total_pct", "bench_sharpe", "start", "end", "beat_benchmark"]
    folds = int(rule.folds)
    if folds < 2 or len(picks) < 2 * folds:
        return pd.DataFrame(columns=cols)
    days = picks["fill_date"].astype(str).to_numpy()
    # Many calls on one day can land two cuts on the same date: drop the repeat rather than run an empty stretch.
    cuts = sorted({str(days[int(len(days) * i / folds)]) for i in range(1, folds)} - {str(days[0])})
    edges = [None, *cuts, None]
    folds = len(edges) - 1
    rows = []
    for number, (lo, hi) in enumerate(zip(edges[:-1], edges[1:]), start=1):
        keep = pd.Series(True, index=picks.index)
        if lo is not None:
            keep &= picks["fill_date"].astype(str) >= lo
        if hi is not None:
            keep &= picks["fill_date"].astype(str) < hi
        run = simulate(picks[keep], rule, calendar)
        run["bench"] = benchmark_curve(bars, benchmark, list(run["curve"].index))
        row = {"period": f"{number} of {folds}", **_period_row(run, bars, benchmark)}
        total, bench = row["total_pct"], row["bench_total_pct"]
        row["beat_benchmark"] = None if total is None or bench is None else bool(total > bench)
        rows.append(row)
    return pd.DataFrame(rows, columns=cols)


def _period_row(run: dict[str, Any], bars: pd.DataFrame, benchmark: str) -> dict[str, Any]:
    s = run["stats"]
    bench = curve_stats(run["bench"])
    return {
        "trades": s["trades"], "win_rate": s["win_rate"], "avg_trade_pct": s["avg_trade_pct"],
        "total_pct": s["total_pct"], "annual_pct": s["annual_pct"], "sharpe": s["sharpe"],
        "max_dd_pct": s["max_dd_pct"], "bench_total_pct": bench["total_pct"], "bench_sharpe": bench["sharpe"],
        "start": run["curve"].index[0] if len(run["curve"]) else None,
        "end": run["curve"].index[-1] if len(run["curve"]) else None,
    }
