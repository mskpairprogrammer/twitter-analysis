"""For you next to the Gemini ranking, and the test that decides whether your taste gets a say.

1. ``annotate``: a "taste" score (0-100) for each ranked idea, plus a ⭐🎯 badge when Gemini ranked it
   in the top 10 and it matches your taste. Display only: the order doesn't change.
2. ``missed``: posts in the ranking's period that match your taste but weren't ranked, each with the
   reason (not a trade idea, too little detail, safety flags, weaker evidence than the picks, ...).
3. ``evaluate``: does your taste make money? It measures, with the same honest entries as the Track
   record (first 5-minute bar after the post, slippage, vs SPY):
     * the calls in posts you liked vs every other call in your feeds, and
     * the gate: among feed calls you did NOT like, do the ones the taste model scores highest beat
       the rest? (The model learned only from likes, never from prices, so this is a fair test.)
   Only if the gate passes (enough calls, and the gap clears a one-sided 95% bar) does taste break
   ties in the ranked table and, if ``[alerts] taste_min`` is set, let an idea alert on taste.
"""

from __future__ import annotations

import json
import math
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from trade_ideas.edge import edge_store
from trade_ideas.edge import idea_tracker
from trade_ideas.taste import likes
from trade_ideas.core import market_data
from trade_ideas.core import medallion
from trade_ideas.edge import scorecard
from trade_ideas.core import settings
from trade_ideas.edge import setups
from trade_ideas.stocktwits import stocktwits_store
from trade_ideas.taste import taste

RESULT_KEY = "taste_edge"
BADGE = "⭐🎯"


def _cfg() -> dict[str, Any]:
    return settings.taste()


# ------------------------------------------------------------------ 1. taste column + badge


def annotate(path: Path, job_id: str, frame: pd.DataFrame, *,
             score: Callable[..., dict] = taste.score_keys) -> pd.DataFrame:
    """Add `taste` (0-100, blank when unknown) and `both` (the badge) to a ranked-items frame."""
    out = frame.copy()
    out["taste"] = np.nan
    out["both"] = ""
    if out.empty or "rank" not in out:
        return out
    with closing(medallion.connect(path)) as db:
        ids = dict(db.execute("SELECT rank, message_id FROM combined_ranking_items WHERE job_id=?", (job_id,)).fetchall())
    keys = [(source, str(ids.get(int(rank), ""))) for source, rank in zip(out["source"], out["rank"])]
    scores = score(path, [k for k in keys if k[1]])
    out["taste"] = [round(scores[k] * 100, 1) if k in scores else np.nan for k in keys]
    threshold = float(_cfg()["agree_threshold"]) * 100
    out["both"] = [BADGE if pd.notna(t) and t >= threshold and int(r) <= 10 else ""
                   for t, r in zip(out["taste"], out["rank"])]
    return out


def tie_break(frame: pd.DataFrame, *, tier_pct: float | None = None) -> pd.DataFrame:
    """Within runs of ideas whose evidence is in the same tier, put the better taste match first."""
    if frame.empty or "taste" not in frame or "evidence" not in frame:
        return frame
    width = float(tier_pct if tier_pct is not None else _cfg()["tie_tier_pct"]) or 0.5
    tiers = [None if pd.isna(e) else math.floor(float(e) / width) for e in frame["evidence"]]
    groups, current, previous = [], 0, object()
    for tier in tiers:
        if tier != previous:
            current += 1
            previous = tier
        groups.append(current)
    ordered = frame.assign(_group=groups, _taste=frame["taste"].fillna(-1))
    ordered = ordered.sort_values(["_group", "_taste"], ascending=[True, False], kind="stable")
    return ordered.drop(columns=["_group", "_taste"]).reset_index(drop=True)


# ------------------------------------------------------------------ 2. liked-style posts that weren't ranked


def _job(db, job_id: str) -> dict[str, Any] | None:
    row = db.execute("SELECT x_start_date, x_end_date, st_start_date, st_end_date, tickers FROM combined_ranking_jobs "
                     "WHERE job_id=?", (job_id,)).fetchone()
    return None if row is None else dict(zip(("x_start", "x_end", "st_start", "st_end", "tickers"), row))


def _bounds(job: dict[str, Any], today: str) -> dict[str, tuple[str, str]]:
    default = ((datetime.fromisoformat(today) - timedelta(days=int(_cfg()["lookback_days"]) - 1)).date().isoformat(), today)
    return {
        "x": (job["x_start"], job["x_end"]) if job["x_start"] and job["x_end"] else default,
        "stocktwits": (job["st_start"], job["st_end"]) if job["st_start"] and job["st_end"] else default,
    }


def why_not(db, job_id: str, source: str, post_id: str, *, job: dict[str, Any], muted: set[str], author: str,
            text: str = "") -> str:
    """The plain reason a post isn't in this ranking."""
    row = db.execute("SELECT sent, evidence, safety_flags FROM idea_candidates WHERE job_id=? AND source=? AND message_id=?",
                     (job_id, source, post_id)).fetchone()
    if row is not None:
        sent, evidence_pct, flags = row
        parts = ["Gemini saw it but picked others" if sent else "weaker evidence than the ideas sent to Gemini"]
        if evidence_pct is not None:
            parts.append(f"evidence {evidence_pct:+.2f}%")
        if flags:
            parts.append(f"flags: {flags}")
        return " · ".join(parts)
    if edge_store.author_key(author) in muted:
        return "author is muted (Edge › Author scorecard)"
    floor = int(settings.edge()["min_detail_score"])
    if source == "x":
        tip = db.execute("SELECT is_trading_tip, ticker FROM silver_tips WHERE tweet_id=?", (post_id,)).fetchone()
        if tip is None:
            return "not classified by the local AI yet"
        if not tip[0]:
            return "not a trade idea (local AI)"
        ticker = tip[1]
        review = db.execute("SELECT MAX(score) FROM x_ranking_cache WHERE message_id=?", (post_id,)).fetchone()[0]
    else:
        tip = db.execute("SELECT is_trading_tip, inferred_ticker FROM st_message_analysis WHERE message_id=?",
                         (int(post_id),)).fetchone()
        if tip is None:
            return "not classified by the local AI yet"
        if not tip[0]:
            return "not a trade idea (local AI)"
        ticker = tip[1]
        review = db.execute("SELECT MAX(score) FROM st_ranking_cache WHERE message_id=?", (int(post_id),)).fetchone()[0]
    wanted = {t for t in (job.get("tickers") or "").split(",") if t}
    symbol = setups.normalize_symbol(ticker)
    if wanted and symbol not in wanted:
        return f"this ranking was limited to {', '.join('$' + t for t in sorted(wanted))}"
    if review is None:
        return "a trade idea, but not reviewed yet (it will be on the next review)"
    if review < floor:
        return f"too little detail to rank ({review}/100, needs {floor}): no clear entry, stop or target"
    if symbol is None:
        return "no tradeable ticker"
    return f"outside the {settings.edge()['candidate_pool']} best-reviewed ideas considered"


def missed(path: Path, job_id: str, *, limit: int = 15, today: str | None = None,
           embed: Callable | None = None) -> list[dict[str, Any]]:
    """Posts in the ranking's period that match your taste (>= agree_threshold) but weren't ranked.

    Only the newest `[taste] missed_scan` posts per source are scored, so the page stays quick."""
    threshold = float(_cfg()["agree_threshold"])
    day = today or datetime.now(medallion.market_tz()).date().isoformat()
    with closing(medallion.connect(path)) as db:
        stocktwits_store.ensure_schema(db)
        idea_tracker.ensure_schema(db)
        loaded = taste.load(db)
        job = _job(db, job_id)
        if loaded is None or job is None:
            return []
        metrics, params = loaded
        ranked = {(s, str(m)) for s, m in db.execute(
            "SELECT source, message_id FROM combined_ranking_items WHERE job_id=?", (job_id,))}
        dismissed = {k for k, v in taste.feedback(db).items() if v == "dismiss"}
        liked_keys = {p.key for p in taste.liked(db)}
        # Newest posts only: a 30-day ranking holds thousands, and each new one needs an embedding.
        posts = [p for p in taste.window_posts(db, metrics.get("sources") or likes.SOURCES, _bounds(job, day),
                                               limit=int(_cfg()["missed_scan"]))
                 if (p.source, p.post_id) not in ranked and p.key not in dismissed and p.text.strip()]
        if not posts:
            return []
        scores, _ = taste._score(db, params, posts, embed)
        muted = edge_store.muted_authors(path)
        order = [i for i in np.argsort(-scores, kind="mergesort") if scores[i] >= threshold][:limit]
        out = []
        for i in order:
            post = posts[int(i)]
            out.append({
                "source": post.source, "post_id": post.post_id, "author": post.author, "text": post.text,
                "url": post.url, "posted_at": post.posted_at, "taste": round(float(scores[int(i)]) * 100, 1),
                "liked": post.key in liked_keys,
                "why_not": why_not(db, job_id, post.source, post.post_id, job=job,
                                   muted=muted.get(post.source, set()), author=post.author),
            })
    return out


# ------------------------------------------------------------------ 3. does your taste make money?


def liked_calls(path: Path) -> pd.DataFrame:
    """Single-ticker bullish/bearish calls in posts you liked (Stocktwits tag or the local AI's reading)."""
    rows = []
    with closing(medallion.connect(path)) as db:
        stocktwits_store.ensure_schema(db)
        taste.ensure_schema(db)
        for post in taste.liked(db):
            ticker, sentiment = None, None
            if post.source == "stocktwits":
                if len(post.symbols) == 1 and (post.sentiment or "").lower() in ("bullish", "bearish"):
                    ticker, sentiment = post.symbols[0], post.sentiment
                elif post.post_id.isdigit():
                    row = db.execute("SELECT inferred_ticker, inferred_sentiment FROM st_message_analysis "
                                     "WHERE message_id=? AND is_trading_tip=1", (int(post.post_id),)).fetchone()
                    if row:
                        ticker, sentiment = row
            else:
                row = db.execute("SELECT ticker, sentiment FROM silver_tips WHERE tweet_id=? AND is_trading_tip=1",
                                 (post.post_id,)).fetchone()
                if row:
                    ticker, sentiment = row
            symbol = setups.normalize_symbol(ticker)
            if not symbol or (sentiment or "").lower() not in ("bullish", "bearish") or not post.posted_at:
                continue
            rows.append({"source": post.source, "message_id": post.post_id, "author": post.author, "ticker": symbol,
                         "side": "long" if sentiment.lower() == "bullish" else "short", "posted_at": post.posted_at,
                         "market_date": medallion.market_date(post.posted_at, post.posted_at), "url": post.url})
    return pd.DataFrame(rows, columns=["source", "message_id", "author", "ticker", "side", "posted_at", "market_date", "url"])


def feed_calls(path: Path, exclude: set[tuple[str, str]]) -> pd.DataFrame:
    calls = scorecard.collect_calls(path)
    if calls.empty:
        return pd.DataFrame(columns=["source", "message_id", "author", "ticker", "side", "posted_at", "market_date", "url"])
    calls = calls[[(s, str(m)) not in exclude for s, m in zip(calls["source"], calls["message_id"])]]
    return pd.DataFrame({
        "source": calls["source"], "message_id": calls["message_id"].astype(str), "author": calls["author"],
        "ticker": calls["ticker"], "side": np.where(calls["direction"] > 0, "long", "short"),
        "posted_at": calls["posted_at"], "market_date": calls["call_date"], "url": calls["url"],
    }).reset_index(drop=True)


def _price_missing(path: Path, symbols: list[str]) -> None:
    with closing(medallion.connect(path)) as db:
        market_data.ensure_schema(db)
        have = {r[0] for r in db.execute("SELECT DISTINCT symbol FROM price_bars")}
    missing = [s for s in symbols if s not in have]
    if missing:
        try:
            market_data.refresh(path, missing)
        except Exception:  # noqa: BLE001 - prices are best effort; unpriced calls are just left out
            pass


def _outcomes(path: Path, frame: pd.DataFrame, horizon: int, evaluator: Callable) -> pd.Series:
    if frame.empty:
        return pd.Series(dtype=float)
    ready = frame.assign(asset_type="stock", entry=np.nan, target=np.nan, stop=np.nan)
    scored = evaluator(path, ready, horizons=[horizon])
    column = f"exc_{horizon}d" if f"exc_{horizon}d" in scored else f"ret_{horizon}d"
    cap = float(settings.edge()["return_cap_pct"])
    return pd.to_numeric(scored.get(column, pd.Series(np.nan, index=scored.index)), errors="coerce").clip(-cap, cap)


def _summary(values: pd.Series) -> dict[str, Any]:
    clean = values.dropna()
    return {"calls": int(len(clean)), "avg_pct": round(float(clean.mean()), 3) if len(clean) else None,
            "hit_rate": round(float((clean > 0).mean()), 3) if len(clean) else None}


def _gap(a: pd.Series, b: pd.Series) -> dict[str, Any]:
    """Mean difference a - b with its standard error (Welch)."""
    a, b = a.dropna(), b.dropna()
    if len(a) < 2 or len(b) < 2:
        return {"gap_pct": None, "se": None}
    se = math.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    return {"gap_pct": round(float(a.mean() - b.mean()), 3), "se": round(se, 3)}


def evaluate(path: Path, *, now: datetime | None = None, evaluator: Callable = idea_tracker.evaluate,
             score: Callable[..., dict] = taste.score_keys, fetch_prices: bool = False) -> dict[str, Any]:
    """Measure whether your taste makes money; store and return the result.

    `fetch_prices` first downloads daily bars for liked-call tickers that have none (needs the internet)."""
    cfg = _cfg()
    horizon = int(settings.edge()["scorecard_horizon"])
    liked = liked_calls(path)
    if fetch_prices and not liked.empty:
        _price_missing(path, sorted(set(liked["ticker"])))
    feed = feed_calls(path, {(s, str(m)) for s, m in zip(liked["source"], liked["message_id"])})
    liked_ret = _outcomes(path, liked, horizon, evaluator)
    feed_ret = _outcomes(path, feed, horizon, evaluator)
    result: dict[str, Any] = {
        "computed_at": (now or datetime.now(timezone.utc)).isoformat(timespec="seconds"),
        "horizon": horizon,
        "liked": _summary(liked_ret), "feed": _summary(feed_ret),
        "liked_vs_feed": _gap(liked_ret, feed_ret),
    }
    feed = feed.assign(ret=feed_ret.values if len(feed_ret) else np.nan)
    scores = score(path, list(zip(feed["source"], feed["message_id"])))
    feed["taste"] = [scores.get((s, str(m))) for s, m in zip(feed["source"], feed["message_id"])]
    rated = feed.dropna(subset=["taste", "ret"])
    min_calls = int(cfg["edge_min_calls"])
    if len(rated) >= 4:
        cut = float(rated["taste"].quantile(0.75))
        high, rest = rated[rated["taste"] >= cut]["ret"], rated[rated["taste"] < cut]["ret"]
        gap = _gap(high, rest)
        result["taste_test"] = {"high": _summary(high), "rest": _summary(rest), **gap, "cutoff": round(cut * 100, 1)}
        passes = bool(len(high) >= min_calls and gap["gap_pct"] is not None and gap["se"] is not None
                      and gap["gap_pct"] - 1.645 * gap["se"] > 0)
    else:
        result["taste_test"] = None
        passes = False
    result["passes"] = passes
    result["verdict"] = _verdict(result, min_calls)
    with closing(medallion.connect(path)) as db:
        likes.ensure_schema(db)
        likes.set_setting(db, RESULT_KEY, json.dumps(result))
    return result


def _verdict(result: dict[str, Any], min_calls: int) -> str:
    test = result.get("taste_test")
    horizon = result["horizon"]
    if not test or test["high"]["calls"] < min_calls:
        have = test["high"]["calls"] if test else 0
        return (f"Not enough data yet: {have} priced feed calls in your top taste quarter (need {min_calls}). "
                "Taste stays display-only.")
    gap, se = test["gap_pct"], test["se"]
    if result["passes"]:
        return (f"Your taste picks better calls: the feed calls it rates highest beat the rest by {gap:+.2f}% over "
                f"{horizon} days vs SPY (±{1.645 * se:.2f}%). Taste now breaks ties in the ranking.")
    if gap is not None and se is not None and gap + 1.645 * se < 0:
        return (f"Your taste picks WORSE calls: its top-rated feed calls trailed the rest by {gap:+.2f}% over "
                f"{horizon} days vs SPY. Taste stays display-only; don't trade on it.")
    return (f"Your taste doesn't predict returns yet ({gap:+.2f}% ± {1.645 * (se or 0):.2f}% over {horizon} days vs "
            "SPY). Taste stays display-only.")


def result(path: Path) -> dict[str, Any] | None:
    with closing(medallion.connect(path)) as db:
        likes.ensure_schema(db)
        stored = likes.get_setting(db, RESULT_KEY)
    return json.loads(stored) if stored else None


def passes(path: Path) -> bool:
    stored = result(path)
    return bool(stored and stored.get("passes"))
