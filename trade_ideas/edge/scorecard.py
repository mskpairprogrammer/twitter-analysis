"""Author track records (forward-return backtests), trade-plan results, signal testing and confluence.

A "call" is a dated, directional mention of one ticker by one author: a trading tip on X, or a
self-tagged Bullish/Bearish Stocktwits message about exactly one symbol.

Honesty rules the backtest follows:
- **Entry timing.** A post is "entered" at the first price someone could have acted on: the open if it
  was posted before the bell (or on a non-trading day), the close if posted during the session, and the
  next open if posted after the close. Never a price that already reflected the move.
- **Market-adjusted.** Returns are reported in excess of a benchmark (SPY) over the same window, so a
  rising market doesn't make every bullish author look skilled.
- **Repeat calls count once.** Re-posting the same ticker/direction within a few days is one idea.
- **Persistence.** A Follow/Fade verdict also needs the author's most recent calls to agree.
"""

from __future__ import annotations

import json
import math
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from trade_ideas.edge import basis
from trade_ideas.edge import edge_store
from trade_ideas.core import markets
from trade_ideas.core import medallion
from trade_ideas.edge import fractal
from trade_ideas.edge import pullback
from trade_ideas.edge import price_signals
from trade_ideas.edge import regime
from trade_ideas.core import settings
from trade_ideas.edge import setups
from trade_ideas.stocktwits import stocktwits_store

CALL_COLUMNS = ["source", "author", "ticker", "direction", "call_date", "url", "message_id", "posted_at"]
_MARKET_OPEN, _MARKET_CLOSE = 9 * 60 + 30, 16 * 60


def entry_timing(posted_at: object, call_date: str) -> tuple[str, str]:
    """Return ``(entry_date, mode)`` where mode is ``open`` or ``close`` of that day's bar."""
    if not posted_at or (not isinstance(posted_at, str) and pd.isna(posted_at)):
        return call_date, "close"
    try:
        moment = datetime.fromisoformat(str(posted_at).replace("Z", "+00:00"))
    except ValueError:
        return call_date, "close"
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    local = moment.astimezone(medallion.EXCHANGE_TZ)  # the bell rings in New York time
    day = local.date()
    if day.weekday() >= 5:
        return day.isoformat(), "open"  # the next bar found is Monday's open
    minutes = local.hour * 60 + local.minute
    if minutes < _MARKET_OPEN:
        return day.isoformat(), "open"
    if minutes < _MARKET_CLOSE:
        return day.isoformat(), "close"
    return (day + timedelta(days=1)).isoformat(), "open"


def _cluster(frame: pd.DataFrame, days: int) -> pd.DataFrame:
    """Keep one call per (author, ticker, direction) per `days`-day span."""
    if days <= 1 or frame.empty:
        return frame
    keep: list[int] = []
    last: dict[tuple, date] = {}
    ordered = frame.sort_values("call_date", kind="stable")
    for index, source, key, ticker, direction, day in zip(
        ordered.index, ordered["source"], ordered["author_key"], ordered["ticker"],
        ordered["direction"], ordered["call_date"],
    ):
        stamp = date.fromisoformat(str(day))
        ident = (source, key, ticker, direction)
        if ident in last and (stamp - last[ident]).days < days:
            continue
        last[ident] = stamp
        keep.append(index)
    return frame.loc[sorted(keep)].reset_index(drop=True)


def collect_calls(
    path: Path, since: str | None = None, until: str | None = None, cluster_days: int = 0, *, youtube: bool = False
) -> pd.DataFrame:
    """Directional single-ticker calls from X tips, Stocktwits messages and TradingView ideas (the authors' own
    Long / Short label), de-duplicated per day.

    With `youtube`, also each summarized video's bullish or bearish view per instrument (author = the
    person who gave it when the summary names them, else the channel; see `_youtube_calls`). `market` is the shared symbol for comparing sources (SPY, SPX and ES_F are all SPX).
    `basis` is what the post's words say the call rests on (``basis.classify``; ``video`` for YouTube)."""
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
        # captured_at: when the app first saw the post (bronze scrape time / Stocktwits fetch time).
        for author, ticker, sentiment, day, url, tweet_id, posted_at, captured_at, text in db.execute(
            "SELECT s.author, s.ticker, s.sentiment, s.market_date, s.url, s.tweet_id, s.posted_at, b.scraped_at, "
            "s.text "
            "FROM silver_tips s LEFT JOIN bronze_tweets b ON b.tweet_id = s.tweet_id "
            "WHERE s.is_trading_tip=1 AND LOWER(s.sentiment) IN ('bullish','bearish') "
            f"AND s.ticker IS NOT NULL AND s.market_date IS NOT NULL{bounds.replace('market_date', 's.market_date')}",
            params,
        ):
            symbol = setups.normalize_symbol(ticker)
            if symbol:
                rows.append(("x", author, symbol, 1 if sentiment.lower() == "bullish" else -1, day, url,
                             str(tweet_id), posted_at, captured_at, basis.classify(text)))
        for username, symbols, sentiment, day, url, message_id, created_at, fetched_at, body in db.execute(
            "SELECT username, symbols, sentiment, market_date, url, message_id, created_at, fetched_at, body "
            "FROM st_messages "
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
                rows.append(("stocktwits", username, symbol, 1 if sentiment.lower() == "bullish" else -1, day,
                             url, str(message_id), created_at, fetched_at, basis.classify(body)))
        rows += _tradingview_calls(db, since, until)
        if youtube:
            rows += [(*row, "video") for row in _youtube_calls(db, since, until)]
    frame = pd.DataFrame(rows, columns=[*CALL_COLUMNS, "captured_at", "basis"])
    frame["market"] = frame["ticker"].map(markets.market_of)
    if frame.empty:
        return frame
    frame["author_key"] = frame["author"].map(edge_store.author_key)
    frame = frame[frame["author_key"] != ""]
    frame = frame.drop_duplicates(["source", "author_key", "ticker", "direction", "call_date"]).reset_index(drop=True)
    return _cluster(frame, cluster_days)


def _tradingview_calls(db, since: str | None, until: str | None) -> list[tuple]:
    """Ideas from the TradingView authors you follow that carry the author's own Long or Short label and name a
    ticker, dated by their publish day in market time (the read time when TradingView showed none)."""
    from trade_ideas.tradingview import tv_scraper  # its table, read only

    tv_scraper.ensure_schema(db)
    rows = []
    for idea_id, author, ticker, direction, url, published_at, scraped_at, title, text in db.execute(
        "SELECT id, author, ticker, direction, url, published_at, scraped_at, title, text FROM tv_ideas "
        "WHERE direction IN ('long', 'short') AND ticker IS NOT NULL AND author IS NOT NULL"
    ):
        day = medallion.market_date(published_at, scraped_at)
        symbol = setups.normalize_symbol(ticker)
        if not symbol or not day or (since and day < since) or (until and day > until):
            continue
        rows.append(("tradingview", author, symbol, 1 if direction == "long" else -1, day, url, str(idea_id),
                     published_at, scraped_at, basis.classify(f"{title or ''} {text or ''}")))
    return rows


def _youtube_calls(db, since: str | None, until: str | None) -> list[tuple]:
    """YouTube views (from video summaries) as calls, dated by the video's publish day in market time.

    The author is the person who gave the view when the summary names one (``yt_speakers``), so a guest's
    calls count as theirs on every channel; otherwise a known person named in the title; otherwise the channel.
    Each view is credited to one author only, so counts and source votes don't double. `captured_at` is
    when the app first saw the video in a feed (None if it only came from likes or a people search)."""
    from trade_ideas.youtube import yt_speakers
    from trade_ideas.youtube import yt_summary  # optional source: only its tables are read

    yt_summary.ensure_schema(db)
    if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='yt_videos'").fetchone():
        return []
    has_feed = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='yt_feed'").fetchone()
    seen = "(SELECT f.seen_at FROM yt_feed f WHERE f.video_id = w.video_id)" if has_feed else "NULL"
    found = db.execute(
        "SELECT w.video_id, w.symbol, w.direction, v.channel_title, v.published_at, v.title, s.kind, s.takeaways, "
        f"{seen} FROM yt_views w JOIN yt_videos v USING (video_id) LEFT JOIN yt_summaries s USING (video_id) "
        "WHERE v.published_at IS NOT NULL"
    ).fetchall()
    takeaways: dict[str, list] = {}
    for video_id, *_rest, kind, raw, _seen in found:
        if video_id not in takeaways:
            try:
                takeaways[video_id] = json.loads(raw or "[]")
            except ValueError:
                takeaways[video_id] = []
    spoken = {vid: yt_speakers.view_speakers(items) for vid, items in takeaways.items()}
    cfg = settings.youtube()
    names = yt_speakers.Names((n for views in spoken.values() for n in views.values()), cfg.get("speaker_aliases"))
    people = list(cfg.get("favorite_people") or [])
    rows = []
    for video_id, symbol, direction, channel, published_at, title, _kind, _raw, seen_at in found:
        day = medallion.market_date(published_at, published_at)
        if not channel or (since and day < since) or (until and day > until):
            continue
        author = names.resolve(spoken[video_id].get(symbol, ""))
        if not author and not yt_speakers.named_anyone(takeaways[video_id]):
            author = names.in_title(title, people)  # older summaries name nobody: a known name in the title
        rows.append(("youtube", author or channel, markets.priced_as(symbol), 1 if direction == "bullish" else -1,
                     day, f"https://www.youtube.com/watch?v={video_id}", video_id, published_at, seen_at))
    return rows


def backtest_calls(path: Path, *, fresh_hours: float | None = None, youtube: bool = False) -> pd.DataFrame:
    """Calls prepared for backtesting: repeat calls clustered per the configured span.

    With `fresh_hours` (default: the edge setting fresh_capture_hours; 0 = off), only calls the app saw
    within that many hours of the post count, so authors are scored on calls you could have acted on.
    With `youtube`, YouTube views count too (the Author scorecard); other callers keep X and Stocktwits only."""
    cfg = settings.edge()
    hours = float(cfg.get("fresh_capture_hours") or 0) if fresh_hours is None else float(fresh_hours)
    calls = collect_calls(path, youtube=youtube)
    if hours > 0:
        calls = fresh_calls(calls, hours)
    return _cluster(calls, int(cfg["cluster_days"]))


def fresh_calls(calls: pd.DataFrame, hours: float) -> pd.DataFrame:
    """Calls first seen by the app within `hours` of being posted (calls missing either time are dropped)."""
    if "captured_at" not in calls:
        return calls.iloc[0:0]
    if calls.empty:
        return calls
    posted = pd.to_datetime(calls["posted_at"], utc=True, errors="coerce", format="mixed")
    seen = pd.to_datetime(calls["captured_at"], utc=True, errors="coerce", format="mixed")
    lag = (seen - posted).dt.total_seconds() / 3600
    return calls[lag.notna() & (lag <= hours)].reset_index(drop=True)


def _forward_returns(
    bars: pd.DataFrame, entry_dates: list[str], modes: list[str], horizons: list[int]
) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    """Unsigned % return from the entry price to the close ``h`` sessions later, per entry."""
    dates = np.array(bars["bar_date"].tolist(), dtype=str)
    opens = bars["open"].to_numpy(dtype=float)
    closes = bars["close"].to_numpy(dtype=float)
    wanted = np.array(entry_dates, dtype=str)
    start = np.searchsorted(dates, wanted)
    # An entry before the cached history begins (or after its last bar) has no valid price.
    usable = (start < len(dates)) & (wanted >= str(dates[0]))
    safe = np.where(start < len(dates), start, len(dates) - 1)
    open_px = opens[safe]
    open_mode = (np.array([m == "open" for m in modes]) | (dates[safe] != wanted)) & np.isfinite(open_px)
    base = np.where(open_mode, open_px, closes[safe])
    out: dict[int, np.ndarray] = {}
    for horizon in horizons:
        end = start + horizon - open_mode.astype(int)
        ok = usable & (end >= 0) & (end < len(dates))
        values = np.full(len(start), np.nan)
        values[ok] = (closes[end[ok]] / base[ok] - 1) * 100
        out[horizon] = values
    return usable, out


def compute_outcomes(
    calls: pd.DataFrame,
    bars: pd.DataFrame,
    horizons: list[int] | None = None,
    benchmark: str | None = None,
) -> pd.DataFrame:
    """Add ``ret_<h>d`` (direction-signed %) and ``exc_<h>d`` (signed excess over the benchmark)."""
    horizons = [int(h) for h in (horizons or settings.edge()["horizons"])]
    benchmark = (benchmark or settings.edge()["benchmark"] or "").upper()
    out = calls.copy()
    for horizon in horizons:
        out[f"ret_{horizon}d"] = np.nan
        out[f"exc_{horizon}d"] = np.nan
    out["has_bars"] = False
    if calls.empty or bars.empty:
        return out
    by_symbol = {s: g.sort_values("bar_date") for s, g in bars.groupby("symbol")}
    bench_bars = by_symbol.get(benchmark) if benchmark else None
    posted = calls["posted_at"] if "posted_at" in calls else pd.Series([None] * len(calls), index=calls.index)
    timings = [entry_timing(p, d) for p, d in zip(posted, calls["call_date"])]
    out["entry_date"] = [t[0] for t in timings]
    out["entry_mode"] = [t[1] for t in timings]
    for symbol, group in out.groupby("ticker"):
        symbol_bars = by_symbol.get(symbol)
        if symbol_bars is None or symbol_bars.empty:
            continue
        usable, raw = _forward_returns(
            symbol_bars, group["entry_date"].tolist(), group["entry_mode"].tolist(), horizons
        )
        direction = group["direction"].to_numpy(dtype=float)
        bench_raw: dict[int, np.ndarray] = {}
        if bench_bars is not None and not bench_bars.empty:
            _, bench_raw = _forward_returns(
                bench_bars, group["entry_date"].tolist(), group["entry_mode"].tolist(), horizons
            )
        out.loc[group.index, "has_bars"] = usable
        for horizon in horizons:
            out.loc[group.index, f"ret_{horizon}d"] = raw[horizon] * direction
            if horizon in bench_raw:
                out.loc[group.index, f"exc_{horizon}d"] = (raw[horizon] - bench_raw[horizon]) * direction
    return out


def wilson(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total <= 0:
        return 0.0, 1.0
    p = successes / total
    denom = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    margin = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return max(centre - margin, 0.0), min(centre + margin, 1.0)


def verdict_for(
    scored: int, hit_low: float, hit_high: float, avg_ret: float, min_calls: int,
    recent_avg: float | None = None,
) -> str:
    if scored < min_calls:
        return "Insufficient data"
    if hit_low > 0.5 and avg_ret > 0 and (recent_avg is None or recent_avg > 0):
        return "Follow"
    if hit_high < 0.5 and avg_ret < 0 and (recent_avg is None or recent_avg < 0):
        return "Fade"
    return "Neutral"


def pick_basis(outcomes: pd.DataFrame, horizon: int, basis: str = "excess") -> tuple[str, str]:
    """Return ``(column, label)``: excess returns when a benchmark is available, else raw."""
    excess, raw = f"exc_{horizon}d", f"ret_{horizon}d"
    if basis == "excess" and excess in outcomes and outcomes[excess].notna().any():
        return excess, "excess vs benchmark"
    return raw, "raw (no benchmark prices)"


def author_scorecard(
    outcomes: pd.DataFrame, horizon: int | None = None, min_calls: int | None = None, basis: str = "excess"
) -> pd.DataFrame:
    """Per-author hit rate, average return and a Follow / Fade / Neutral verdict at one horizon."""
    cfg = settings.edge()
    horizon = int(cfg["scorecard_horizon"] if horizon is None else horizon)
    min_calls = int(cfg["min_calls"] if min_calls is None else min_calls)
    recent_fraction = float(cfg["recent_fraction"])
    cols = ["source", "author", "calls", "scored", "hit_rate", "avg_return_pct", "median_return_pct",
            "recent_avg_pct", "hit_low", "verdict", "tickers", "basis", "author_key"]
    if outcomes.empty or f"ret_{horizon}d" not in outcomes:
        return pd.DataFrame(columns=cols)
    column, label = pick_basis(outcomes, horizon, basis)
    rows = []
    for (source, key), group in outcomes.groupby(["source", "author_key"]):
        ordered = group.sort_values("call_date", kind="stable")
        returns = ordered[column].dropna()
        scored = len(returns)
        wins = int((returns > 0).sum())
        low, high = wilson(wins, scored)
        avg = float(returns.mean()) if scored else 0.0
        recent_n = max(3, math.ceil(scored * recent_fraction))
        recent_avg = float(returns.iloc[-recent_n:].mean()) if scored >= recent_n + 2 else None
        rows.append(
            {
                "source": source,
                "author": group["author"].iloc[0],
                "calls": len(group),
                "scored": scored,
                "hit_rate": wins / scored if scored else None,
                "avg_return_pct": round(avg, 2) if scored else None,
                "median_return_pct": round(float(returns.median()), 2) if scored else None,
                "recent_avg_pct": None if recent_avg is None else round(recent_avg, 2),
                "hit_low": round(low, 3),
                "verdict": verdict_for(scored, low, high, avg, min_calls, recent_avg),
                "tickers": group["ticker"].nunique(),
                "basis": label,
                "author_key": key,
            }
        )
    frame = pd.DataFrame(rows, columns=cols)
    order = {"Follow": 0, "Neutral": 1, "Insufficient data": 2, "Fade": 3}
    frame["_o"] = frame["verdict"].map(order)
    frame = frame.sort_values(
        ["_o", "hit_low", "avg_return_pct", "scored"],
        ascending=[True, False, False, False],
    ).drop(columns="_o")
    frame = frame.reset_index(drop=True)
    frame.attrs["basis"] = label
    return frame


def verdict_map(scorecard: pd.DataFrame) -> dict[tuple[str, str], str]:
    if scorecard.empty:
        return {}
    return {(r.source, r.author_key): r.verdict for r in scorecard.itertuples(index=False)}


def author_note(scorecard_row: Any) -> str | None:
    """Short prompt text describing an author's track record, or None without enough data."""
    if scorecard_row is None or scorecard_row.verdict == "Insufficient data":
        return None
    basis = "excess" if "excess" in str(getattr(scorecard_row, "basis", "")) else "raw"
    return (
        f"{scorecard_row.verdict.lower()}: {scorecard_row.hit_rate:.0%} hit rate, "
        f"{scorecard_row.avg_return_pct:+.2f}% avg {basis} return over {int(scorecard_row.scored)} calls"
    )


# ------------------------------------------------------------------ trade-plan results


def collect_plans(path: Path) -> pd.DataFrame:
    """Reviewed ideas that state an entry plus a target or stop (latest review per post)."""
    cols = ["source", "author", "author_key", "ticker", "side", "entry", "target", "stop", "score",
            "call_date", "posted_at", "url", "message_id"]
    rows: list[dict[str, Any]] = []
    with closing(medallion.connect(path)) as db:
        medallion.init_schema(db)
        stocktwits_store.ensure_schema(db)
        raw_rows = [
            ("x", *r) for r in db.execute(
                "SELECT q.message_id, m.author, COALESCE(NULLIF(q.ticker_quote,''), m.ticker), "
                "COALESCE(NULLIF(q.direction_quote,''), m.sentiment), q.entry_quote, q.target_quote, "
                "q.stop_quote, q.score, m.market_date, m.posted_at, m.url, MAX(q.rowid) "
                "FROM x_ranking_queue q JOIN silver_tips m ON m.tweet_id=q.message_id "
                "WHERE q.status='scored' AND q.entry_quote IS NOT NULL GROUP BY q.message_id"
            )
        ] + [
            ("stocktwits", *r) for r in db.execute(
                "SELECT q.message_id, m.username, COALESCE(NULLIF(q.ticker_quote,''), "
                "CASE WHEN json_array_length(m.symbols)=1 THEN json_extract(m.symbols,'$[0]') END), "
                "COALESCE(NULLIF(q.direction_quote,''), m.sentiment), q.entry_quote, q.target_quote, "
                "q.stop_quote, q.score, m.market_date, m.created_at, m.url, MAX(q.rowid) "
                "FROM st_ranking_queue q JOIN st_messages m ON m.message_id=q.message_id "
                "WHERE q.status='scored' AND q.entry_quote IS NOT NULL GROUP BY q.message_id"
            )
        ]
    for source, message_id, author, ticker, direction, entry, target, stop, score, day, posted, url, _ in raw_rows:
        symbol = setups.normalize_symbol(ticker)
        parsed = setups.evaluate(direction, entry, target, stop, None)
        if not symbol or not day or parsed.entry_px is None or parsed.side is None:
            continue
        if parsed.state == "Bad levels" or (parsed.target_px is None and parsed.stop_px is None):
            continue
        rows.append(
            {
                "source": source, "author": author, "author_key": edge_store.author_key(author),
                "ticker": symbol, "side": parsed.side, "entry": parsed.entry_px, "target": parsed.target_px,
                "stop": parsed.stop_px, "score": score, "call_date": day, "posted_at": posted,
                "url": url, "message_id": str(message_id),
            }
        )
    return pd.DataFrame(rows, columns=cols)


PLAN_COLUMNS = ("outcome", "pnl_pct", "r_multiple", "filled", "resolved", "fill_date", "last_date", "earnings_in_hold")


def plan_outcomes(plans: pd.DataFrame, bars: pd.DataFrame, calendar: Any = None) -> pd.DataFrame:
    """Replay each plan: fill within a few bars, then stop/target first (or time out).

    With `calendar` (``hold_risk.Calendar``), ``earnings_in_hold`` is the report day the filled hold was
    exposed to, ``""`` when the calendar shows none, ``"unknown"`` when its dates aren't saved."""
    cfg = settings.edge()
    out = plans.copy()
    for column in PLAN_COLUMNS:
        out[column] = pd.Series(dtype=object)
    if plans.empty:
        return out
    by_symbol = {s: g.sort_values("bar_date") for s, g in bars.groupby("symbol")} if not bars.empty else {}
    results = []
    for plan in plans.itertuples(index=False):
        entry_date, mode = entry_timing(plan.posted_at, plan.call_date)
        start = entry_date if mode == "open" else (date.fromisoformat(entry_date) + timedelta(days=1)).isoformat()
        result = setups.replay_plan(
            by_symbol.get(plan.ticker), plan.side, plan.entry,
            None if pd.isna(plan.target) else plan.target, None if pd.isna(plan.stop) else plan.stop, start,
            fill_within=int(cfg["plan_fill_bars"]), hold_for=int(cfg["plan_hold_bars"]),
        )
        sign = 1 if plan.side == "long" else -1
        mark = result.exit_px
        if result.outcome == "Open":
            group = by_symbol.get(plan.ticker)
            mark = float(group["close"].iloc[-1]) if group is not None and not group.empty else None
        pnl = (mark / plan.entry - 1) * sign * 100 if mark else None
        risk_pct = (
            (plan.entry - plan.stop) * sign / plan.entry * 100
            if not pd.isna(plan.stop) and (plan.entry - plan.stop) * sign > 0 else None
        )
        results.append(
            {
                "outcome": result.outcome,
                "pnl_pct": None if pnl is None else round(pnl, 2),
                "r_multiple": round(pnl / risk_pct, 2) if pnl is not None and risk_pct else None,
                "filled": result.outcome in ("Target hit", "Stopped out", "Timed out", "Open"),
                "resolved": result.outcome in ("Target hit", "Stopped out", "Timed out"),
                "fill_date": result.fill_date,
                "last_date": result.last_date,
                "earnings_in_hold": (calendar.crossing(plan.ticker, result.fill_date, result.last_date)
                                     if calendar is not None and result.fill_date else None),
            }
        )
    out[list(PLAN_COLUMNS)] = pd.DataFrame(results, index=out.index)
    return out


def crossed_earnings(marks: pd.Series) -> pd.Series:
    """True where a hold crossed a known report (not blank, not unknown, not unchecked)."""
    return marks.notna() & ~marks.isin(["", "unknown"])


def plan_scorecard(plans: pd.DataFrame, min_plans: int | None = None) -> pd.DataFrame:
    """Per author: how often their stated plans fill and what a trader following them would earn."""
    min_plans = int(settings.edge()["min_calls"] if min_plans is None else min_plans)
    cols = ["source", "author", "plans", "filled", "fill_rate", "resolved", "win_rate", "avg_r",
            "total_r", "win_low", "earnings_plans", "avg_r_no_earnings", "author_key"]
    if plans.empty:
        return pd.DataFrame(columns=cols)
    rows = []
    for (source, key), group in plans.groupby(["source", "author_key"]):
        filled = int(group["filled"].astype(bool).sum())
        done = group[group["resolved"].astype(bool) & group["pnl_pct"].notna()]
        wins = int((done["pnl_pct"].astype(float) > 0).sum())
        r_values = done["r_multiple"].dropna().astype(float)
        crossed = (crossed_earnings(done["earnings_in_hold"]) if "earnings_in_hold" in done
                   else pd.Series(False, index=done.index))
        clean_r = done.loc[~crossed, "r_multiple"].dropna().astype(float)
        rows.append(
            {
                "source": source, "author": group["author"].iloc[0], "plans": len(group), "filled": filled,
                "fill_rate": filled / len(group), "resolved": len(done),
                "win_rate": wins / len(done) if len(done) else None,
                "avg_r": round(float(r_values.mean()), 2) if len(r_values) else None,
                "total_r": round(float(r_values.sum()), 2) if len(r_values) else None,
                "win_low": round(wilson(wins, len(done))[0], 3) if len(done) else None,
                "earnings_plans": int(crossed.sum()),
                "avg_r_no_earnings": round(float(clean_r.mean()), 2) if len(clean_r) else None,
                "author_key": key,
            }
        )
    frame = pd.DataFrame(rows, columns=cols)
    frame = frame[frame["resolved"] >= min_plans]
    return frame.sort_values(["avg_r", "resolved"], ascending=False).reset_index(drop=True)


# ------------------------------------------------------------------ signal lab


def collect_scores(path: Path) -> pd.DataFrame:
    """Local setup-detail score and quoted levels per reviewed post (latest review)."""
    cols = ["source", "message_id", "score", "entry", "target", "stop", "direction_quote"]
    with closing(medallion.connect(path)) as db:
        medallion.init_schema(db)
        stocktwits_store.ensure_schema(db)
        rows = [
            ("x", str(r[0]), *r[1:]) for r in db.execute(
                "SELECT message_id, score, entry_quote, target_quote, stop_quote, direction_quote, MAX(rowid) "
                "FROM x_ranking_queue WHERE status='scored' GROUP BY message_id"
            )
        ] + [
            ("stocktwits", str(r[0]), *r[1:]) for r in db.execute(
                "SELECT message_id, score, entry_quote, target_quote, stop_quote, direction_quote, MAX(rowid) "
                "FROM st_ranking_queue WHERE status='scored' GROUP BY message_id"
            )
        ]
    return pd.DataFrame([r[:7] for r in rows], columns=cols)


FEATURES = {
    "source": "Source",
    "detail_score": "Setup-detail score",
    "plan": "Trade plan stated",
    "rr_bucket": "Reward:risk of stated plan",
    "confluence": "Other authors agreeing (prior 3 days)",
    "sources": "Other sources agreeing (X, Stocktwits, YouTube; prior 3 days)",
    "velocity": "Mention velocity",
    "with_market": "Call vs market trend",
    "vol_regime": "Market volatility",
    "vix_spike": "VIX spike vs its recent average",
    "basis": "What the call is based on",
    "iv_rv": "Implied vs realized volatility",
    "crowd_mood": "Other authors' lean on the market (prior 3 days)",
    "momentum": "Call vs the stock's own recent move",
    "stock_vol": "Stock's daily range (ATR % of price)",
    "author_record": "Author's record so far (calls closed before this one)",
    "attention": "Unusual attention: crowd early or late",
    "lookalike": "Past look-alikes: did the 10 closest price shapes move the call's way",
    "measured_move": "Call vs a base breakout (measured move)",
    "hurst_fit": "Call vs the stock's tendency to trend or snap back (Hurst)",
    "pullback": "Pullback check (Robbins Cup pullback on daily bars) at the call",
}

# Each feature's buckets from least to most, where there is a natural order. Rank correlation with the
# forward return (the information coefficient, IC) is measured over these; buckets not listed (such as
# "not reviewed" or "unknown") are left out of the IC. Features without an order only get a spread.
BUCKET_ORDER = {
    "detail_score": ["0-39", "40-59", "60-79", "80-100"],
    "plan": ["no levels", "partial levels", "entry + target/stop"],
    "rr_bucket": ["<1", "1-1.5", "1.5-2", "2-3", "3+"],
    "confluence": ["alone", "+1 author", "+2 or more"],
    "sources": ["this source only", "+1 source", "+2 sources"],
    "velocity": ["normal", "spike"],
    "with_market": ["against", "chop", "with"],
    "vol_regime": ["calm", "normal", "stressed"],
    "vix_spike": ["normal", "spike"],
    "iv_rv": ["IV below realized", "IV near realized", "IV above realized"],
    "crowd_mood": ["crowd against", "crowd split", "crowd agrees"],
    "momentum": price_signals.MOMENTUM_ORDER,
    "author_record": ["losing record", "about flat", "winning record"],
    "lookalike": fractal.LOOKALIKE_ORDER,
    "measured_move": fractal.MEASURED_ORDER,
    "hurst_fit": fractal.HURST_FIT_ORDER,
    "pullback": pullback.VERDICTS,
}
# Features whose IC is measured on a number rather than on bucket order (same calls as the ordered buckets).
NUMERIC_FEATURES = {"author_record": "author_prior"}


def _bucket_score(value: Any) -> str:
    if value is None or pd.isna(value):
        return "not reviewed"
    value = float(value)
    return "0-39" if value < 40 else "40-59" if value < 60 else "60-79" if value < 80 else "80-100"


def _bucket_rr(rr: float | None) -> str:
    if rr is None:
        return "n/a"
    return "<1" if rr < 1 else "1-1.5" if rr < 1.5 else "1.5-2" if rr < 2 else "2-3" if rr < 3 else "3+"


def add_features(
    calls: pd.DataFrame, universe: pd.DataFrame, scores: pd.DataFrame, regimes: pd.DataFrame | None = None,
    vols: pd.DataFrame | None = None, prices: pd.DataFrame | None = None,
    attention_prices: pd.DataFrame | None = None, fractal_context: Any = None,
    pullback_bars: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Tag each call with signals known at call time: detail score, plan, R:R, confluence, velocity,
    the market regime and VIX spike from the close before the call (`regimes` from `regime.table`),
    what the post says the call rests on (`basis`), and the ticker's implied vs realized volatility
    from the newest option snapshot before the call's day (`vols` from `vol.table`), the stock's own
    recent move and daily range from the close before the call (`prices` from `price_signals.table`), and
    whether attention on it was unusual and the price had already moved (`attention_prices` from
    `attention.price_table`; ``unknown`` without it), and the fractal calls from the closes before the call:
    the past look-alikes, the base breakout and the Hurst tendency (`fractal_context` from ``fractal.context``;
    ``unknown`` without it), and the pullback check's verdict from the daily bars before the call's day
    (`pullback_bars`, every cached daily bar; ``unknown`` without it).

    Agreement counts calls from the 3 days before and from earlier the same day. A same-day call
    counts only when both posts have a time and the other one came first, so a call made later that
    day (after this one was acted on) never makes this one look better."""
    out = calls.copy()
    if out.empty:
        for column in FEATURES:
            out[column] = None
        return out
    if regimes is not None and not regimes.empty:
        out["with_market"], out["vol_regime"] = regime.tag(regimes, out["call_date"], out["direction"])
        out["vix_spike"] = regime.spike_tag(regimes, out["call_date"])
    else:
        out["with_market"], out["vol_regime"], out["vix_spike"] = "unknown", "unknown", "unknown"
    out["basis"] = _basis(out, universe)
    from trade_ideas.edge import vol  # here, not at the top: vol is optional context

    out["iv_rv"] = vol.tag(vols, out["ticker"], out["call_date"])
    out["momentum"], out["stock_vol"] = price_signals.tag(prices, out["ticker"], out["call_date"], out["direction"])
    from trade_ideas.edge import attention  # here: attention reads price_signals, which this module imports

    out["attention"] = attention.tag(out, universe, attention_prices)
    out["lookalike"], out["measured_move"], out["hurst_fit"] = fractal.tag(
        fractal_context, out["ticker"], out["call_date"], out["direction"])
    out["pullback"] = pullback.tag(pullback_bars, out["ticker"], out["call_date"], out["direction"])
    spike = float(settings.edge()["velocity_spike"])
    score_map = {(r.source, r.message_id): r for r in scores.itertuples(index=False)} if not scores.empty else {}
    detail, plan, rr_bucket = [], [], []
    for source, message_id, direction in zip(out["source"], out["message_id"], out["direction"]):
        row = score_map.get((source, str(message_id)))
        detail.append(_bucket_score(row.score) if row is not None else "not reviewed")
        if row is None:
            plan.append("not reviewed")
            rr_bucket.append("n/a")
            continue
        parsed = setups.evaluate("long" if direction > 0 else "short", row.entry, row.target, row.stop, None)
        has_entry = parsed.entry_px is not None
        has_exit = parsed.target_px is not None or parsed.stop_px is not None
        plan.append("entry + target/stop" if has_entry and has_exit else "partial levels" if has_entry or has_exit else "no levels")
        rr_bucket.append(_bucket_rr(parsed.rr))
    out["detail_score"], out["plan"], out["rr_bucket"] = detail, plan, rr_bucket

    # Grouped by market, so a SPY call agrees with an S&P 500 view from YouTube.
    groups: dict[tuple[str, int], tuple[np.ndarray, list[str], list[str], list[datetime | None]]] = {}
    base_groups: dict[str, np.ndarray] = {}
    if not universe.empty:
        universe = universe.assign(market=_markets(universe))
        ordinals = universe["call_date"].map(lambda d: date.fromisoformat(str(d)).toordinal())
        for (market, direction), idx in universe.groupby(["market", "direction"]).groups.items():
            order = np.argsort(ordinals.loc[idx].to_numpy())
            posted = universe.loc[idx, "posted_at"] if "posted_at" in universe else pd.Series(None, index=idx)
            groups[(market, int(direction))] = (
                ordinals.loc[idx].to_numpy()[order], universe.loc[idx, "author_key"].to_numpy()[order].tolist(),
                universe.loc[idx, "source"].to_numpy()[order].tolist(),
                [_moment(p) for p in posted.to_numpy()[order]],
            )
        for market, idx in universe.groupby("market").groups.items():
            base_groups[market] = np.sort(ordinals.loc[idx].to_numpy())
    confluence, sources, velocity, crowd = [], [], [], []
    own_posted = out["posted_at"] if "posted_at" in out else pd.Series(None, index=out.index)
    for market, direction, day, key, source, posted in zip(_markets(out), out["direction"], out["call_date"],
                                                           out["author_key"], out["source"], own_posted):
        ordinal = date.fromisoformat(str(day)).toordinal()
        dates, authors, origins, times = groups.get((market, int(direction)), (np.array([]), [], [], []))
        lo, today = np.searchsorted(dates, ordinal - 3), np.searchsorted(dates, ordinal, side="left")
        hi = np.searchsorted(dates, ordinal, side="right")
        mine = _moment(posted)
        prior = list(range(lo, today)) + [i for i in range(today, hi)
                                          if mine is not None and times[i] is not None and times[i] < mine]
        others = {authors[i] for i in prior if authors[i] != key}
        crowd.append(_crowd_mood(len(others), _opposite_authors(groups.get((market, -int(direction))), ordinal,
                                                                    mine, key)))
        confluence.append("alone" if not others else "+1 author" if len(others) == 1 else "+2 or more")
        elsewhere = {origins[i] for i in prior if origins[i] != source}
        sources.append("this source only" if not elsewhere else f"+{len(elsewhere)} source"
                       + ("s" if len(elsewhere) > 1 else ""))
        all_dates = base_groups.get(market, np.array([]))
        recent = int(np.searchsorted(all_dates, ordinal, side="left") - np.searchsorted(all_dates, ordinal - 3))
        baseline = int(np.searchsorted(all_dates, ordinal - 3) - np.searchsorted(all_dates, ordinal - 17))
        expected = baseline / 14 * 3
        velocity.append("spike" if recent >= 3 and recent >= spike * max(expected, 0.5) else "normal")
    out["confluence"], out["sources"], out["velocity"] = confluence, sources, velocity
    out["crowd_mood"] = crowd
    return out


def _opposite_authors(group, ordinal: int, mine: datetime | None, key: str) -> int:
    """Other authors calling the other way on the market in the same prior window as `confluence`."""
    if group is None:
        return 0
    dates, authors, _origins, times = group
    lo, today = np.searchsorted(dates, ordinal - 3), np.searchsorted(dates, ordinal, side="left")
    hi = np.searchsorted(dates, ordinal, side="right")
    prior = list(range(lo, today)) + [i for i in range(today, hi)
                                      if mine is not None and times[i] is not None and times[i] < mine]
    return len({authors[i] for i in prior if authors[i] != key})


def _crowd_mood(same: int, opposite: int) -> str:
    """Which way the other authors lean relative to this call: two to one either way, or split."""
    if same + opposite == 0:
        return "no other calls"
    if same >= 2 * opposite:
        return "crowd agrees"
    return "crowd against" if opposite >= 2 * same else "crowd split"


def _basis(out: pd.DataFrame, universe: pd.DataFrame) -> list[str]:
    """Each call's own `basis`, else the stored post's (live ideas carry no text), else ``unclear``."""
    known: dict[tuple[str, str], str] = {}
    if not universe.empty and "basis" in universe:
        known = {(str(s), str(m)): str(b) for s, m, b in zip(universe["source"], universe["message_id"], universe["basis"])
                 if isinstance(b, str)}
    own = out["basis"] if "basis" in out else pd.Series([None] * len(out), index=out.index)
    return [b if isinstance(b, str) and b else known.get((str(s), str(m)), "unclear")
            for b, s, m in zip(own, out["source"], out["message_id"])]


def _moment(stamp: object) -> datetime | None:
    """A post time as an aware UTC datetime, or None when missing or unreadable."""
    if stamp is None or (not isinstance(stamp, str) and pd.isna(stamp)):
        return None
    try:
        moment = datetime.fromisoformat(str(stamp).replace("Z", "+00:00"))
    except ValueError:
        return None
    return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)


def _markets(frame: pd.DataFrame) -> pd.Series:
    """The `market` column, or one derived from `ticker` for frames built without it."""
    if "market" in frame:
        return frame["market"].fillna(frame["ticker"].map(markets.market_of))
    return frame["ticker"].map(markets.market_of)


def signal_table(outcomes: pd.DataFrame, horizon: int, basis: str = "excess") -> pd.DataFrame:
    """Hit rate and average return per bucket of each feature, with lift over the overall hit rate."""
    cols = ["feature", "bucket", "n", "hit_rate", "avg_return_pct", "hit_low", "lift_pp"]
    if outcomes.empty or f"ret_{horizon}d" not in outcomes:
        return pd.DataFrame(columns=cols)
    column, label = pick_basis(outcomes, horizon, basis)
    scored = outcomes[outcomes[column].notna()]
    if scored.empty:
        return pd.DataFrame(columns=cols)
    overall = float((scored[column] > 0).mean())
    rows = []
    for feature, title in FEATURES.items():
        if feature not in scored:
            continue
        for bucket, group in scored.groupby(feature, sort=True):
            returns = group[column]
            wins = int((returns > 0).sum())
            rows.append(
                {
                    "feature": title, "bucket": bucket, "n": len(group), "hit_rate": wins / len(group),
                    "avg_return_pct": round(float(returns.mean()), 2),
                    "hit_low": round(wilson(wins, len(group))[0], 3),
                    "lift_pp": round((wins / len(group) - overall) * 100, 1),
                }
            )
    frame = pd.DataFrame(rows, columns=cols)
    frame.attrs["basis"] = label
    frame.attrs["overall_hit_rate"] = overall
    frame.attrs["scored"] = len(scored)
    return frame


OOS_COLUMNS = ["feature", "bucket", "is_n", "is_avg_pct", "is_pf", "is_win", "oos_n", "oos_avg_pct", "oos_pf",
               "oos_win", "reads"]


def _period(returns: pd.Series) -> tuple[int, float | None, float | None, float | None]:
    """(calls, average return %, profit factor, win rate) of one bucket in one period."""
    if returns.empty:
        return 0, None, None, None
    gains, losses = float(returns[returns > 0].sum()), float(-returns[returns < 0].sum())
    return (len(returns), round(float(returns.mean()), 2), round(gains / losses, 2) if losses > 0 else None,
            round(float((returns > 0).mean()), 3))


def oos_reading(is_n: int, is_avg: float | None, is_pf: float | None, oos_n: int, oos_avg: float | None,
                oos_pf: float | None, min_calls: int) -> str:
    """How a bucket's newer calls compare with its older ones: the overfit check from out-of-sample testing."""
    if is_n < min_calls or oos_n < min_calls or is_avg is None or oos_avg is None:
        return "too few calls"
    if is_avg <= 0:
        return "no edge to begin with"
    if oos_avg <= 0 or (oos_pf is not None and oos_pf < 1):
        return "⚠️ gone out of sample"
    if oos_avg < 0.5 * is_avg or (is_pf is not None and oos_pf is not None and oos_pf < is_pf - 0.5):
        return "⚠️ dropped a lot"
    return "✅ held up"


def oos_table(outcomes: pd.DataFrame, horizon: int, basis: str = "excess", oos_fraction: float = 0.3,
              min_calls: int = 20) -> pd.DataFrame:
    """Each signal bucket in sample (older calls) next to out of sample (the newest `oos_fraction` of call
    dates): average trade, profit factor and win rate, and whether the newer calls held up.

    Every call is one trade on the same honest timing as the rest of the scorecard (first price someone could
    act on, out `horizon` sessions later). The split is by date, so the out-of-sample calls all come after
    the in-sample ones; `attrs["cutoff"]` is the first out-of-sample day."""
    if outcomes.empty or f"ret_{horizon}d" not in outcomes:
        return pd.DataFrame(columns=OOS_COLUMNS)
    column, label = pick_basis(outcomes, horizon, basis)
    scored = outcomes[outcomes[column].notna()]
    if scored.empty:
        return pd.DataFrame(columns=OOS_COLUMNS)
    days = scored["call_date"].astype(str).str[:10]
    ordered = sorted(days.unique())
    if len(ordered) < 2:
        return pd.DataFrame(columns=OOS_COLUMNS)
    cutoff = ordered[min(len(ordered) - 1, max(1, int(round(len(ordered) * (1 - float(oos_fraction))))))]
    newer = days >= cutoff
    rows = []
    for feature, title in FEATURES.items():
        if feature not in scored:
            continue
        for bucket, group in scored.groupby(feature, sort=True):
            if str(bucket) in ("unknown", "n/a", "not reviewed"):
                continue
            first = _period(group.loc[~newer.loc[group.index], column])
            second = _period(group.loc[newer.loc[group.index], column])
            rows.append({"feature": title, "bucket": bucket,
                         "is_n": first[0], "is_avg_pct": first[1], "is_pf": first[2], "is_win": first[3],
                         "oos_n": second[0], "oos_avg_pct": second[1], "oos_pf": second[2], "oos_win": second[3],
                         "reads": oos_reading(first[0], first[1], first[2], second[0], second[1], second[2],
                                              min_calls)})
    frame = pd.DataFrame(rows, columns=OOS_COLUMNS)
    frame.attrs.update({"basis": label, "cutoff": cutoff, "first_day": ordered[0], "last_day": ordered[-1],
                        "is_calls": int((~newer).sum()), "oos_calls": int(newer.sum())})
    return frame


SCORECARD_HORIZONS = (5, 10, 20)


def _spearman(x: pd.Series, y: pd.Series) -> float | None:
    """Rank correlation (ties share their average rank); None with fewer than 3 points or no spread."""
    pair = pd.DataFrame({"x": x, "y": y}).dropna()
    if len(pair) < 3:
        return None
    rx, ry = pair["x"].rank(method="average"), pair["y"].rank(method="average")
    if rx.std(ddof=0) == 0 or ry.std(ddof=0) == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


MIN_WEEK_CALLS = 5   # calls a week needs before its rank correlation counts
MIN_WEEKS = 4        # weeks with a correlation before an IC is shown


def _weekly_ic(x: pd.Series, y: pd.Series, days: pd.Series, horizon: int) -> tuple[float | None, float | None]:
    """``(ic, t)``: the average of each week's rank correlation, and how sure that average is.

    Calls made on the same days ride the same market moves, and holds longer than a week overlap, so
    pooling every call as if it were independent overstates the evidence. Each week is one reading
    instead, and the t-statistic counts only as many weeks as there are non-overlapping holds
    (a 20-day hold: one week in four)."""
    frame = pd.DataFrame({"x": x, "y": y, "day": days}).dropna()
    if frame.empty:
        return None, None
    week = pd.to_datetime(frame["day"], errors="coerce").dt.to_period("W")
    readings = []
    for _week, group in frame.groupby(week):
        if len(group) >= MIN_WEEK_CALLS:
            ic = _spearman(group["x"], group["y"])
            if ic is not None:
                readings.append(ic)
    if len(readings) < MIN_WEEKS:
        return None, None
    values = np.array(readings, dtype=float)
    mean = float(values.mean())
    sd = float(values.std(ddof=1))
    independent = len(values) * 5 / max(int(horizon), 5)  # non-overlapping holds among the weeks
    if sd == 0 or independent < 2:
        return mean, None
    return mean, mean / sd * math.sqrt(independent)


def signal_scorecard(outcomes: pd.DataFrame, horizons: tuple[int, ...] = SCORECARD_HORIZONS,
                     basis: str = "excess", *, min_bucket: int = 10, cap: float | None = None,
                     main_horizon: int | None = None) -> pd.DataFrame:
    """One row per feature: does it predict returns over 5, 10 and 20 trading days?

    * ``spread_<h>d``: average return of the best bucket minus the worst (buckets with `min_bucket` calls).
    * ``ic_<h>d``: rank correlation between the bucket order (or the number, for the author record) and
      the forward return, measured week by week and averaged (see `_weekly_ic`). Positive means more of
      the feature, better calls.
    * ``reads``: ``Steady`` when the IC has one sign at every hold and is at least 2 standard errors from
      zero at each, counting weeks (not calls) and only non-overlapping holds; ``Noisy`` otherwise; ``No order`` for features whose buckets have none (spread only);
      ``No IC yet`` for an ordered feature with no IC at any hold (all its calls in one bucket, or too few
      weeks with enough calls); ``Too few calls`` below twice `min_bucket`.
    Single-call returns are capped at ±`cap` % (default: the edge setting ``return_cap_pct``)."""
    cfg = settings.edge()
    cap = float(cfg["return_cap_pct"] if cap is None else cap)
    main = int(cfg["scorecard_horizon"] if main_horizon is None else main_horizon)
    horizons = tuple(h for h in horizons if f"ret_{h}d" in outcomes)
    if main not in horizons and horizons:
        main = horizons[len(horizons) // 2]
    cols = ["feature", "key", "calls", *[f"spread_{h}d" for h in horizons], *[f"ic_{h}d" for h in horizons],
            "ic_t", "best_bucket", "reads"]
    if outcomes.empty or not horizons:
        return pd.DataFrame(columns=cols)
    rows = []
    for feature, title in FEATURES.items():
        if feature not in outcomes or outcomes[feature].isna().all():
            continue
        row: dict[str, Any] = {"feature": title, "key": feature}
        order = price_signals.vol_labels() if feature == "stock_vol" else BUCKET_ORDER.get(feature)
        numeric = NUMERIC_FEATURES.get(feature)
        signs, strong, counts, best = [], [], [], None
        main_t = None
        for horizon in horizons:
            column, _label = pick_basis(outcomes, horizon, basis)
            scored = outcomes[outcomes[column].notna()]
            returns = scored[column].clip(-cap, cap)
            buckets = scored[feature].astype(str)
            means = returns.groupby(buckets).agg(["mean", "size"])
            means = means[means["size"] >= min_bucket]
            row[f"spread_{horizon}d"] = (round(float(means["mean"].max() - means["mean"].min()), 2)
                                         if len(means) >= 2 else None)
            if horizon == main and len(means):
                best = str(means["mean"].idxmax())
            ic = t = None
            if order:
                inside = buckets.isin(order)
                if numeric and numeric in scored:
                    x = scored.loc[inside, numeric].astype(float)
                else:
                    x = buckets[inside].map({b: i for i, b in enumerate(order)}).astype(float)
                n = int(inside.sum())
                ic, t = _weekly_ic(x, returns[inside], scored.loc[inside, "call_date"], horizon)
                counts.append(n)
                if ic is not None:
                    signs.append(np.sign(ic))
                    strong.append(t is not None and abs(t) >= 2)
            else:
                counts.append(len(scored))
            row[f"ic_{horizon}d"] = None if ic is None else round(ic, 3)
            if horizon == main:
                main_t = t
        row["calls"] = int(max(counts)) if counts else 0
        row["ic_t"] = None if main_t is None else round(main_t, 1)
        row["best_bucket"] = best
        if row["calls"] < 2 * min_bucket:
            row["reads"] = "Too few calls"
        elif not order:
            row["reads"] = "No order"
        elif not signs:
            row["reads"] = "No IC yet"  # ordered, but every call sits in one bucket or too few weeks have enough calls
        elif signs and len(signs) == len(horizons) and len(set(signs)) == 1 and all(strong):
            row["reads"] = "Steady"
        else:
            row["reads"] = "Noisy"
        rows.append(row)
    frame = pd.DataFrame(rows, columns=cols)
    rank = {"Steady": 0, "Noisy": 1, "No IC yet": 2, "No order": 3, "Too few calls": 4}
    strength = pd.to_numeric(frame[f"ic_{main}d"], errors="coerce").abs() if f"ic_{main}d" in frame else 0
    frame = frame.assign(_r=frame["reads"].map(rank), _s=strength).sort_values(["_r", "_s"], ascending=[True, False])
    return frame.drop(columns=["_r", "_s"]).reset_index(drop=True)


# ------------------------------------------------------------------ confluence


SOURCE_LABELS = ("X", "Stocktwits", "YouTube", "TradingView")  # in the order of the x/st/yt/tv_net columns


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
    """Group recent calls by market: unique authors, agreement, velocity, smart-vs-crowd divergence.

    SPY, SPX and ES_F calls and YouTube's S&P 500 views are one row ("S&P 500"); `sources_agree` counts
    the sources (X, Stocktwits, YouTube, TradingView) whose net vote is on the consensus side, `sources_against`
    those leaning the other way. "All N sources agree" needs 3 or more agreeing and none against."""
    cols = ["ticker", "calls", "authors", "bull_authors", "bear_authors", "consensus", "sources_agree",
            "sources_against", "x_net", "st_net", "yt_net", "tv_net", "follow_net", "velocity", "flags"]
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
    window = window.assign(market=_markets(window))
    baseline = baseline.assign(market=_markets(baseline)) if not baseline.empty else baseline
    baseline_rate = baseline.groupby("market").size() / max(baseline_days, 1) if not baseline.empty else {}
    rows = []
    for market, group in window.groupby("market"):
        # One vote per author per ticker: their latest call in the window.
        votes = group.sort_values("call_date").drop_duplicates(["source", "author_key"], keep="last")
        bull = votes[votes["direction"] > 0]
        bear = votes[votes["direction"] < 0]
        x_net = int((votes[votes["source"] == "x"]["direction"]).sum())
        st_net = int((votes[votes["source"] == "stocktwits"]["direction"]).sum())
        yt_net = int((votes[votes["source"] == "youtube"]["direction"]).sum())
        tv_net = int((votes[votes["source"] == "tradingview"]["direction"]).sum())
        follow_net = sum(
            int(d) for s, k, d in zip(votes["source"], votes["author_key"], votes["direction"])
            if verdicts.get((s, k)) == "Follow"
        ) - sum(
            int(d) for s, k, d in zip(votes["source"], votes["author_key"], votes["direction"])
            if verdicts.get((s, k)) == "Fade"
        )
        rate = len(group) / max(days, 1)
        base = float(baseline_rate.get(market, 0.0)) if len(baseline_rate) else 0.0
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
        side = 1 if consensus == "Bullish" else -1 if consensus == "Bearish" else 0
        nets = (x_net, st_net, yt_net, tv_net)
        sources_agree = sum(1 for net in nets if side and net * side > 0)
        sources_against = sum(1 for net in nets if side and net * side < 0)
        if sources_agree >= 3 and not sources_against:
            flags.insert(0, f"All {sources_agree} sources agree")
        elif sources_agree == 2 and not sources_against:
            flags.insert(0, "2 sources agree")
        # A split: one source clearly bullish while another is clearly bearish (net votes of 2 or more each).
        named = dict(zip(SOURCE_LABELS, nets))
        ups = [name for name, net in named.items() if net >= 2]
        downs = [name for name, net in named.items() if net <= -2]
        if ups and downs:
            flags.insert(0, f"Sources split: {' + '.join(ups)} up, {' + '.join(downs)} down")
        rows.append(
            {
                "ticker": markets.label(market), "calls": len(group), "authors": len(votes),
                "bull_authors": len(bull), "bear_authors": len(bear), "consensus": consensus,
                "sources_agree": sources_agree, "sources_against": sources_against, "x_net": x_net,
                "st_net": st_net, "yt_net": yt_net, "tv_net": tv_net,
                "follow_net": follow_net, "velocity": round(velocity, 1), "flags": "; ".join(flags),
            }
        )
    frame = pd.DataFrame(rows, columns=cols)
    return frame.sort_values(["sources_agree", "authors", "calls"], ascending=False).reset_index(drop=True)


def load_dossier(path: Path, *, days: int, as_of: date | None = None,
                 verdicts: dict[tuple[str, str], str] | None = None) -> pd.DataFrame:
    end = as_of or date.today()
    start = end - timedelta(days=days - 1)
    baseline_days = 14
    calls = collect_calls(path, since=(start - timedelta(days=baseline_days)).isoformat(), until=end.isoformat(),
                          youtube=True)
    if calls.empty:
        return ticker_dossier(calls, calls, days=days)
    in_window = calls["call_date"] >= start.isoformat()
    return ticker_dossier(
        calls[in_window], calls[~in_window], days=days, baseline_days=baseline_days,
        verdicts=verdicts, muted=edge_store.muted_authors(path),
    )
