"""Track record of the rankings: does a high rank actually predict a better outcome?

Every Gemini consolidation records its whole candidate pool, not just its picks:

* **picked** ideas with their rank,
* ideas **sent** to Gemini but not picked,
* reviewed ideas that were **not sent** (the "random idea from the same feed" baseline).

Each idea is then scored once, honestly:

* **Entry** is the open of the first 5-minute bar *after* the post (when intraday bars are cached),
  else the first daily price someone could have traded (see ``scorecard.entry_timing``).
* **Slippage** (`edge.slippage_bps`) is charged on entry and on exit.
* **Forward return** is direction-signed and also reported in excess of SPY.
* **Plan outcome** replays the post's own entry/stop/target on 5-minute bars first, then daily bars.
* **Options ideas** (calls, puts, strikes) are counted separately: stock bars can't price them.
"""

from __future__ import annotations

import re
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from trade_ideas.edge import edge_store
from trade_ideas.core import market_data
from trade_ideas.core import medallion
from trade_ideas.edge import scorecard
from trade_ideas.core import settings
from trade_ideas.edge import setups

GROUPS = ["Top 3", "Ranks 4-10", "Ranks 11+", "Sent, not picked", "Reviewed, not sent"]
BASELINE = "All reviewed ideas (random pick)"
_OPTION = re.compile(r"\b(calls?|puts?|strikes?|expir\w*|exp\b|0dte|leaps?|\d+(?:\.\d+)?\s?[cp])\b", re.I)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS idea_candidates (
    job_id        TEXT NOT NULL,
    source        TEXT NOT NULL,
    message_id    TEXT NOT NULL,
    ticker        TEXT,
    side          TEXT,
    entry         REAL,
    target        REAL,
    stop          REAL,
    detail_score  INTEGER,
    evidence      REAL,
    safety_flags  TEXT,
    author        TEXT,
    url           TEXT,
    posted_at     TEXT,
    market_date   TEXT,
    asset_type    TEXT NOT NULL DEFAULT 'stock',
    sent          INTEGER NOT NULL DEFAULT 0,
    picked_rank   INTEGER,
    recorded_at   TEXT NOT NULL,
    PRIMARY KEY (job_id, source, message_id)
);
CREATE INDEX IF NOT EXISTS idx_idea_candidates_idea ON idea_candidates(source, message_id);
"""


def ensure_schema(database) -> None:
    if database.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='idea_candidates'").fetchone():
        return
    database.executescript(_SCHEMA)
    database.commit()


def asset_type(*texts: object) -> str:
    joined = " ".join(str(t) for t in texts if t is not None and not (isinstance(t, float) and np.isnan(t)))
    return "option" if _OPTION.search(joined) else "stock"


def record_job(path: Path, job_id: str, pool: list[dict[str, Any]], *, sent: set[tuple[str, str]],
               ranks: dict[tuple[str, str], int], recorded_at: str | None = None) -> int:
    """Store one consolidation's candidate pool. Each pool item needs source, message_id and the idea fields.

    `recorded_at` is when the ranking was made (default now); the track record scores ideas from then."""
    now = recorded_at or medallion.utc_now()
    rows = []
    for idea in pool:
        key = (idea["source"], str(idea["message_id"]))
        plan = setups.evaluate(idea.get("direction"), idea.get("entry"), idea.get("target"), idea.get("stop"), None)
        rows.append((
            job_id, key[0], key[1], setups.normalize_symbol(idea.get("ticker")), plan.side,
            plan.entry_px, plan.target_px, plan.stop_px, idea.get("score"), idea.get("evidence"),
            idea.get("safety_flags") or None, idea.get("author"), idea.get("url"), idea.get("created_at"),
            idea.get("market_date"),
            asset_type(idea.get("direction"), idea.get("entry"), idea.get("target"), idea.get("stop"), idea.get("thesis")),
            int(key in sent), ranks.get(key), now,
        ))
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        db.executemany(
            "INSERT OR REPLACE INTO idea_candidates (job_id,source,message_id,ticker,side,entry,target,stop,"
            "detail_score,evidence,safety_flags,author,url,posted_at,market_date,asset_type,sent,picked_rank,"
            "recorded_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            rows,
        )
        db.commit()
    return len(rows)


def candidates(path: Path) -> pd.DataFrame:
    """One row per idea: its best treatment across every ranking it appeared in."""
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        # When the idea was first ranked: the ranking job's own time (imported past rankings keep their
        # date), else the time the row was recorded.
        has_jobs = db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='combined_ranking_jobs'"
        ).fetchone()
        ranked = "COALESCE(MIN(j.created_at), MIN(c.recorded_at))" if has_jobs else "MIN(c.recorded_at)"
        join = "LEFT JOIN combined_ranking_jobs j ON j.job_id = c.job_id " if has_jobs else ""
        frame = pd.read_sql_query(
            "SELECT c.source AS source, c.message_id AS message_id, MAX(c.ticker) AS ticker, MAX(c.side) AS side, "
            "MAX(c.entry) AS entry, MAX(c.target) AS target, MAX(c.stop) AS stop, "
            "MAX(c.detail_score) AS detail_score, MAX(c.evidence) AS evidence, MAX(c.safety_flags) AS safety_flags, "
            "MAX(c.author) AS author, MAX(c.url) AS url, MAX(c.posted_at) AS posted_at, "
            "MAX(c.market_date) AS market_date, MAX(c.asset_type) AS asset_type, MAX(c.sent) AS sent, "
            "MIN(c.picked_rank) AS best_rank, COUNT(DISTINCT c.job_id) AS rankings, "
            f"MIN(c.recorded_at) AS first_recorded, {ranked} AS first_ranked "
            f"FROM idea_candidates c {join}GROUP BY c.source, c.message_id",
            db,
        )
    frame["group"] = [group_of(r, s) for r, s in zip(frame["best_rank"], frame["sent"])]
    return frame


def group_of(rank: object, sent: object) -> str:
    if rank is not None and not pd.isna(rank):
        rank = int(rank)
        return GROUPS[0] if rank <= 3 else GROUPS[1] if rank <= 10 else GROUPS[2]
    return GROUPS[3] if sent else GROUPS[4]


# ------------------------------------------------------------------ honest entries and outcomes


def _utc(stamp: object) -> datetime | None:
    if stamp is None or (isinstance(stamp, float) and np.isnan(stamp)):
        return None
    try:
        moment = datetime.fromisoformat(str(stamp).replace("Z", "+00:00"))
    except ValueError:
        return None
    return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)


def _ny_day(ts: str) -> str:
    return datetime.fromisoformat(ts).astimezone(medallion.EXCHANGE_TZ).date().isoformat()


def honest_entry(daily: pd.DataFrame | None, intraday: pd.DataFrame | None, posted_at: object,
                 call_date: str) -> tuple[float | None, str | None, str, str | None]:
    """``(price, entry_day, how, entry_ts)``: first 5-minute open after the post, else the daily rule."""
    moment = _utc(posted_at)
    if intraday is not None and not intraday.empty and moment is not None:
        after = intraday[intraday["ts"] > moment.isoformat(timespec="minutes")]
        if not after.empty:
            first = after.iloc[0]
            gap = datetime.fromisoformat(first["ts"]) - moment
            if gap.days < 4 and pd.notna(first["open"]):
                return float(first["open"]), _ny_day(first["ts"]), "5m open after post", first["ts"]
    if daily is None or daily.empty:
        return None, None, "no prices", None
    day, mode = scorecard.entry_timing(posted_at, call_date)
    later = daily[daily["bar_date"] >= day]
    if later.empty:
        return None, None, "no prices", None
    bar = later.iloc[0]
    if bar["bar_date"] != day:
        mode = "open"
    price = bar["open"] if mode == "open" and pd.notna(bar["open"]) else bar["close"]
    return float(price), str(bar["bar_date"]), f"daily {mode}", None


def _window_end(daily: pd.DataFrame, entry_day: str, how: str, horizon: int) -> int | None:
    days = daily["bar_date"].tolist()
    if entry_day not in days:
        return None
    end = days.index(entry_day) + horizon - (1 if how.endswith("open") and not how.startswith("5m") else 0)
    return end if end < len(days) else None


def forward_return(daily: pd.DataFrame, entry_px: float, entry_day: str, how: str, horizon: int) -> float | None:
    """Unsigned % move from the entry price to the close `horizon` sessions later (day 1 = entry day if entered at the open)."""
    end = _window_end(daily, entry_day, how, horizon)
    return None if end is None else (float(daily.iloc[end]["close"]) / entry_px - 1) * 100


def window_end_day(daily: pd.DataFrame | None, entry_day: str | None, how: str | None, horizon: int) -> str | None:
    """The session whose close ends a `horizon`-day forward return (for checking earnings in the window)."""
    if daily is None or daily.empty or not entry_day or not how:
        return None
    end = _window_end(daily, entry_day, how, horizon)
    return None if end is None else str(daily.iloc[end]["bar_date"])


def replay(daily: pd.DataFrame | None, intraday: pd.DataFrame | None, side: str, entry: float,
           target: float | None, stop: float | None, posted_at: object, call_date: str,
           *, fill_days: int, hold_days: int, slip: float) -> dict[str, Any]:
    """Replay a stated plan on 5-minute bars after the post, then daily bars. Stop wins a same-bar tie.

    On the bar that fills the entry only the stop counts (the bar can't show whether the target came
    before the fill). A stop that the price gaps through exits at that bar's open (see setups.stop_exit)."""
    moment = _utc(posted_at)
    bars: list[tuple[str, float | None, float, float, float]] = []
    last_intraday_day = ""
    if intraday is not None and not intraday.empty and moment is not None:
        after = intraday[intraday["ts"] > moment.isoformat(timespec="minutes")]
        for r in after.itertuples(index=False):
            if pd.notna(r.high) and pd.notna(r.low):
                day = _ny_day(r.ts)
                bars.append((day, _num(getattr(r, "open", None)), float(r.high), float(r.low), float(r.close)))
                last_intraday_day = max(last_intraday_day, day)
    start_day = scorecard.entry_timing(posted_at, call_date)[0]
    if daily is not None and not daily.empty:
        for r in daily.itertuples(index=False):
            if r.bar_date >= start_day and r.bar_date > last_intraday_day and pd.notna(r.high) and pd.notna(r.low):
                bars.append((r.bar_date, _num(getattr(r, "open", None)), float(r.high), float(r.low), float(r.close)))
    if not bars:
        return {"plan_outcome": "No data"}
    sign = 1 if side == "long" else -1
    fill_px = entry * (1 + sign * slip)
    days_seen: list[str] = []
    filled_on: int | None = None
    fill_bar: int | None = None
    for position, (day, bar_open, high, low, close) in enumerate(bars):
        if not days_seen or days_seen[-1] != day:
            days_seen.append(day)
        index = len(days_seen) - 1
        if filled_on is None:
            if index >= fill_days:
                return {"plan_outcome": "Not triggered"}
            if not low <= entry <= high:
                continue
            filled_on, fill_bar = index, position
        after_fill = position > fill_bar
        stop_hit = stop is not None and (low <= stop if sign > 0 else high >= stop)
        target_hit = after_fill and target is not None and (high >= target if sign > 0 else low <= target)
        exit_px = (setups.stop_exit(sign, stop, bar_open, after_fill) if stop_hit
                   else target if target_hit else None)
        outcome = "Stopped out" if stop_hit else "Target hit" if target_hit else None
        if exit_px is None and index - filled_on >= hold_days:
            exit_px, outcome = close, "Timed out"
        if exit_px is not None:
            exit_px = exit_px * (1 - sign * slip)
            pnl = (exit_px / fill_px - 1) * sign * 100
            risk = (fill_px - stop) * sign / fill_px * 100 if stop is not None else None
            return {"plan_outcome": outcome, "plan_pnl_pct": round(pnl, 2),
                    "plan_r": round(pnl / risk, 2) if risk else None,
                    "plan_fill_date": days_seen[filled_on], "plan_last_date": day}
    if filled_on is None:
        return {"plan_outcome": "Not triggered (so far)"}
    return {"plan_outcome": "Open", "plan_fill_date": days_seen[filled_on], "plan_last_date": days_seen[-1]}


def ranked_start(posted_at: object, first_ranked: object) -> object:
    """The later of the post time and the first ranking time (the post time when either is missing)."""
    post, ranked = _utc(posted_at), _utc(first_ranked)
    if post is None or ranked is None or ranked <= post:
        return posted_at
    return ranked.isoformat(timespec="seconds")


def _returns(sym_daily: pd.DataFrame | None, sym_intra: pd.DataFrame | None, b_daily: pd.DataFrame | None,
             b_intra: pd.DataFrame | None, have_bench: bool, start_at: object, call_date: str, sign: int,
             slip: float, horizons: list[int]) -> dict[str, Any]:
    """Entry price and forward / excess returns for one idea entered at `start_at`."""
    out: dict[str, Any] = {"entry_px": None}
    price, day, how, _ = honest_entry(sym_daily, sym_intra, start_at, call_date)
    out["entry_how"] = how
    if price is None or day is None:
        return out
    out["entry_px"] = round(price * (1 + sign * slip), 4)
    out["entry_day"] = day
    b_price, b_day, b_how, _ = honest_entry(b_daily, b_intra, start_at, call_date)
    for horizon in horizons:
        move = forward_return(sym_daily, price, day, how, horizon) if sym_daily is not None else None
        if move is None:
            continue
        out[f"end_{horizon}d"] = window_end_day(sym_daily, day, how, horizon)
        # Slippage on both sides, against the trade.
        ret = ((1 + move / 100) * (1 - sign * slip) / (1 + sign * slip) - 1) * 100 * sign
        out[f"ret_{horizon}d"] = round(ret, 3)
        if b_price is not None and b_day is not None and have_bench:
            b_move = forward_return(b_daily, b_price, b_day, b_how, horizon)
            if b_move is not None:
                out[f"exc_{horizon}d"] = round(ret - b_move * sign, 3)
    return out


def _num(value: object) -> float | None:
    return None if value is None or pd.isna(value) else float(value)


def evaluate(path: Path, frame: pd.DataFrame | None = None, *, horizons: list[int] | None = None,
             daily: pd.DataFrame | None = None, intraday: pd.DataFrame | None = None,
             calendar: Any = None) -> pd.DataFrame:
    """Score every tracked idea: honest entry, slippage, forward and excess returns, plan replay.

    Each scored window and replayed plan is also checked against the cached earnings calendar:
    ``earn_<h>d`` and ``plan_earnings`` hold the report day it crossed, ``""`` for none, ``"unknown"``
    when those dates aren't saved (see ``hold_risk``)."""
    cfg = settings.edge()
    horizons = [int(h) for h in (horizons or [h for h in cfg["horizons"] if int(h) <= 20])]
    slip = float(cfg["slippage_bps"]) / 10_000
    bench = str(cfg["benchmark"] or "").upper()
    frame = candidates(path) if frame is None else frame.copy()
    if frame.empty:
        return frame
    symbols = sorted({s for s in frame["ticker"].dropna()} | ({bench} if bench else set()))
    daily = market_data.load_bars(path, symbols) if daily is None else daily
    intraday = market_data.load_intraday(path, symbols) if intraday is None else intraday
    d_by = {s: g.sort_values("bar_date").reset_index(drop=True) for s, g in daily.groupby("symbol")} if not daily.empty else {}
    i_by = {s: g.sort_values("ts").reset_index(drop=True) for s, g in intraday.groupby("symbol")} if not intraday.empty else {}
    rows = []
    for idea in frame.itertuples(index=False):
        row: dict[str, Any] = {"entry_px": None, "entry_how": None}
        if idea.asset_type == "option" or not idea.side or not idea.ticker:
            row["entry_how"] = "options idea (not priced)" if idea.asset_type == "option" else "no direction"
            rows.append(row)
            continue
        sign = 1 if idea.side == "long" else -1
        call_date = str(idea.market_date or str(idea.posted_at or "")[:10])
        sym_daily, sym_intra = d_by.get(idea.ticker), i_by.get(idea.ticker)
        # Score from when you could first have acted on the ranking: the later of the post and the
        # first ranking that showed it. The post-time numbers are kept beside it (post_* columns).
        start_at = ranked_start(idea.posted_at, getattr(idea, "first_ranked", None))
        row["scored_from"] = "post" if start_at == idea.posted_at else "ranking"
        row.update(_returns(sym_daily, sym_intra, d_by.get(bench), i_by.get(bench), bench in d_by,
                            start_at, call_date, sign, slip, horizons))
        if start_at != idea.posted_at:
            post = _returns(sym_daily, sym_intra, d_by.get(bench), i_by.get(bench), bench in d_by,
                            idea.posted_at, call_date, sign, slip, horizons)
            row.update({f"post_{k}": v for k, v in post.items() if k != "entry_how"})
        else:
            row.update({f"post_{k}": v for k, v in row.items() if k.startswith(("ret_", "exc_")) or k == "entry_px"})
        if row["entry_px"] is None:
            rows.append(row)
            continue
        if idea.entry and (idea.stop or idea.target):
            row.update(replay(
                sym_daily, sym_intra, idea.side, float(idea.entry),
                None if pd.isna(idea.target) else float(idea.target), None if pd.isna(idea.stop) else float(idea.stop),
                start_at, call_date, fill_days=int(cfg["plan_fill_bars"]),
                hold_days=int(cfg["plan_hold_bars"]), slip=slip,
            ))
        rows.append(row)
    out = pd.concat([frame.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    return _mark_earnings(path, out, horizons, calendar)


def _mark_earnings(path: Path, out: pd.DataFrame, horizons: list[int], calendar: Any) -> pd.DataFrame:
    from trade_ideas.edge import hold_risk

    if out.empty or "entry_day" not in out.columns:
        return out
    if calendar is None:
        days = [d for c in ["entry_day", *[f"end_{h}d" for h in horizons], "plan_last_date"] if c in out
                for d in out[c].dropna().astype(str)]
        try:
            calendar = hold_risk.load_calendar(path, out["ticker"].dropna(), min(days), max(days)) if days \
                else hold_risk.Calendar()
        except Exception:  # noqa: BLE001 - a warning must never break the track record
            calendar = hold_risk.Calendar()
    for horizon in horizons:
        if f"end_{horizon}d" in out:
            out[f"earn_{horizon}d"] = [
                calendar.crossing(t, d, e) if isinstance(e, str) else None
                for t, d, e in zip(out["ticker"], out["entry_day"], out[f"end_{horizon}d"])
            ]
    if "plan_fill_date" in out:
        out["plan_earnings"] = [
            calendar.crossing(t, f, e) if isinstance(f, str) else None
            for t, f, e in zip(out["ticker"], out["plan_fill_date"], out.get("plan_last_date", out["plan_fill_date"]))
        ]
    return out


def rank_table(evaluated: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Hit rate and average return per rank group, plus the all-ideas random-pick baseline."""
    cols = ["group", "ideas", "scored", "hit_rate", "hit_low", "avg_excess_pct", "avg_return_pct",
            "plans_closed", "target_hit_rate", "avg_r", "earnings_share", "avg_excess_no_earnings"]
    if evaluated.empty:
        return pd.DataFrame(columns=cols)
    stocks = evaluated[evaluated["asset_type"] != "option"]
    ret, exc = f"ret_{horizon}d", f"exc_{horizon}d"
    rows = []
    for name, group in [(g, stocks[stocks["group"] == g]) for g in GROUPS] + [(BASELINE, stocks)]:
        basis = group[exc] if exc in group and group[exc].notna().any() else group.get(ret, pd.Series(dtype=float))
        basis = basis.dropna()
        wins = int((basis > 0).sum())
        closed = group[group.get("plan_outcome", pd.Series(dtype=object)).isin(["Target hit", "Stopped out", "Timed out"])] \
            if "plan_outcome" in group else group.iloc[0:0]
        rows.append({
            "group": name, "ideas": len(group), "scored": len(basis),
            "hit_rate": wins / len(basis) if len(basis) else None,
            "hit_low": round(scorecard.wilson(wins, len(basis))[0], 3) if len(basis) else None,
            "avg_excess_pct": round(float(group[exc].mean()), 2) if exc in group and group[exc].notna().any() else None,
            "avg_return_pct": round(float(group[ret].mean()), 2) if ret in group and group[ret].notna().any() else None,
            "plans_closed": len(closed),
            "target_hit_rate": float((closed["plan_outcome"] == "Target hit").mean()) if len(closed) else None,
            "avg_r": round(float(closed["plan_r"].dropna().mean()), 2) if len(closed) and closed["plan_r"].notna().any() else None,
            **_earnings_split(group, basis, exc, ret),
        })
    return pd.DataFrame(rows, columns=cols)


def _earnings_split(group: pd.DataFrame, basis: pd.Series, exc: str, ret: str) -> dict[str, Any]:
    """Share of scored windows that crossed a known report, and the average without them."""
    mark = f"earn_{exc.split('_')[1]}"
    if mark not in group or basis.empty:
        return {"earnings_share": None, "avg_excess_no_earnings": None}
    marks = group.loc[basis.index, mark]
    crossed = scorecard.crossed_earnings(marks)
    column = exc if exc in group and group[exc].notna().any() else ret
    clean = group.loc[basis.index[~crossed.to_numpy()], column].dropna()
    return {"earnings_share": float(crossed.mean()),
            "avg_excess_no_earnings": round(float(clean.mean()), 2) if len(clean) else None}


def verdict(table: pd.DataFrame, min_scored: int = 30) -> str:
    """One plain sentence: do the top ranks beat a random reviewed idea yet?"""
    if table.empty:
        return "No tracked rankings yet."
    top = table[table["group"].isin(GROUPS[:2])]
    base = table[table["group"] == BASELINE].iloc[0]
    scored = int(top["scored"].sum())
    if scored < min_scored or not base["scored"]:
        return f"Not enough data yet: {scored} scored top-10 ideas (need {min_scored}). Keep the pipeline running."
    top_avg = float(np.average(top["avg_excess_pct"].fillna(0), weights=top["scored"].clip(lower=1)))
    base_avg = float(base["avg_excess_pct"] or 0)
    if top_avg > base_avg + 0.25:
        return f"Top-10 picks beat a random reviewed idea: {top_avg:+.2f}% vs {base_avg:+.2f}% (market-adjusted)."
    if top_avg < base_avg - 0.25:
        return f"Top-10 picks did WORSE than a random reviewed idea: {top_avg:+.2f}% vs {base_avg:+.2f}%. Don't trust the ranking."
    return f"Top-10 picks are no better than a random reviewed idea ({top_avg:+.2f}% vs {base_avg:+.2f}%): treat the ranking as noise."


def tracked_symbols(path: Path) -> list[str]:
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        return [r[0] for r in db.execute("SELECT DISTINCT ticker FROM idea_candidates WHERE ticker IS NOT NULL")]


def auto_journal(path: Path, job_id: str, top: int | None = None) -> int:
    """Add the job's top picks with usable levels to the Journal as 'watching' paper trades."""
    top = int(settings.edge()["auto_journal_top"] if top is None else top)
    if top <= 0:
        return 0
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        picks = db.execute(
            "SELECT c.picked_rank, c.ticker, c.side, c.entry, c.target, c.stop, c.source, c.author, c.url, "
            "c.asset_type, i.thesis FROM idea_candidates c LEFT JOIN combined_ranking_items i "
            "ON i.job_id=c.job_id AND i.rank=c.picked_rank WHERE c.job_id=? AND c.picked_rank<=? "
            "ORDER BY c.picked_rank",
            (job_id, top),
        ).fetchall()
    added = 0
    for rank, ticker, side, entry, target, stop, source, author, url, kind, thesis in picks:
        if kind == "option" or not (ticker and side and entry and (target or stop)):
            continue
        try:
            edge_store.add_trade(
                path, ticker=ticker, side=side, entry=entry, target=target, stop=stop, source=source,
                author=author, url=url, thesis=thesis, notes=f"auto: Gemini rank {rank}",
            )
            added += 1
        except ValueError:
            continue
    return added


def import_past_rankings(path: Path) -> int:
    """Record rankings made before tracking existed: their picks, plus the reviewed ideas from the same
    dates as the not-sent baseline (which ideas were sent wasn't stored, so that group stays empty)."""
    from trade_ideas.stocktwits import stocktwits_rankings

    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        jobs = db.execute(
            "SELECT job_id, x_start_date, x_end_date, st_start_date, st_end_date, created_at FROM combined_ranking_jobs "
            "WHERE status='completed' AND job_id NOT IN (SELECT DISTINCT job_id FROM idea_candidates) "
            "ORDER BY created_at"
        ).fetchall()
    pool_size = int(settings.edge()["candidate_pool"])
    done = 0
    for job_id, x_start, x_end, st_start, st_end, created_at in jobs:
        with closing(medallion.connect(path)) as db:
            db.row_factory = lambda cursor, row: {c[0]: v for c, v in zip(cursor.description, row)}
            picks = db.execute(
                "SELECT i.rank, i.source, i.message_id, i.score, i.ticker, i.direction, i.entry, i.target, i.stop, "
                "i.thesis, i.url, i.author, i.created_at, i.evidence, i.safety_flags, "
                "COALESCE(x.market_date, s.market_date) AS market_date FROM combined_ranking_items i "
                "LEFT JOIN silver_tips x ON i.source='x' AND x.tweet_id=i.message_id "
                "LEFT JOIN st_messages s ON i.source='stocktwits' AND i.message_id GLOB '[0-9]*' "
                "AND s.message_id=CAST(i.message_id AS INTEGER) WHERE i.job_id=?",
                (job_id,),
            ).fetchall()
        pool = {(p["source"], str(p["message_id"])): p for p in picks}
        for source, first, last in (("x", x_start, x_end), ("stocktwits", st_start, st_end)):
            try:
                ideas = stocktwits_rankings.top_ideas(path, source=source, limit=pool_size, start_date=first, end_date=last)
            except ValueError:
                ideas = []
            for idea in ideas:
                pool.setdefault((source, str(idea["message_id"])), dict(idea, source=source))
        ranks = {(p["source"], str(p["message_id"])): int(p["rank"]) for p in picks}
        record_job(path, job_id, list(pool.values()), sent=set(ranks), ranks=ranks, recorded_at=created_at)
        done += 1
    return done
