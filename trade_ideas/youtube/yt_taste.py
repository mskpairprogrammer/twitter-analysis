"""YouTube for you: learns from your liked videos and ranks your subscriptions' new uploads.

It reuses the For you model (taste.py): hashed words and word pairs from the title, tags and the
start of the description, the channel, length, plus a cached nomic-embed-text embedding, fitted by
class-balanced logistic regression and checked first on the newest 25% it never saw.

    Positives: every video you liked on YouTube, plus ones marked "Good pick" here.
    Negatives: subscription uploads you didn't like (published at least `_GRACE_DAYS` ago, so you
    had time to watch them), with "Not for me" ones counting 3x.

All likes teach the model, whatever the topic. With ``[youtube] markets_only`` the suggestions are
limited to videos the local model tagged as trading, investing, markets or the economy.
"""

from __future__ import annotations

import json
import re
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from trade_ideas.core import gemini_rerank
from trade_ideas.core import medallion
from trade_ideas.core import settings
from trade_ideas.taste import taste
from trade_ideas.youtube import yt_store

SOURCE = "youtube"
_GRACE_DAYS = 3
_MODEL_SCHEMA = """
CREATE TABLE IF NOT EXISTS yt_models (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    trained_at  TEXT NOT NULL,
    positives   INTEGER NOT NULL,
    negatives   INTEGER NOT NULL,
    embed_model TEXT,
    metrics     TEXT NOT NULL,
    params      BLOB NOT NULL
);
"""
_SELECT = ("SELECT v.video_id, v.channel_title, v.title, v.description, v.tags, v.published_at, v.duration_s, "
           "v.thumbnail FROM yt_videos v ")


def ensure_schema(db) -> None:
    yt_store.ensure_schema(db)
    db.executescript(_MODEL_SCHEMA)


def _length(seconds: int | None) -> str:
    if not seconds:
        return "dur:unknown"
    return "dur:short" if seconds < 600 else "dur:medium" if seconds < 2400 else "dur:long"


def _post(row: Sequence[Any]) -> taste.Post:
    video_id, channel, title, description, tags, published, duration, _thumb = row[:8]
    tag_list = json.loads(tags or "[]")
    text = f"{title}\n{' '.join(tag_list[:15])}\n{(description or '')[:600]}"
    post = taste.Post(SOURCE, video_id, channel or "", text, f"https://www.youtube.com/watch?v={video_id}",
                      published)
    post.tokens = taste.tokens(post) + [_length(duration)]
    return post


def _posts(db, where: str, args: Sequence[Any] = ()) -> list[taste.Post]:
    return [_post(row) for row in db.execute(_SELECT + where, args)]


def _favorite_clause(favorites: list[str]) -> tuple[str, list[str]]:
    """SQL boolean expression + params matching favorite channels by id, exact name, or title prefix."""
    if not favorites:
        return "0", []
    parts: list[str] = []
    params: list[str] = []
    for fav in favorites:
        parts.append(
            "(lower(trim(v.channel_title)) = ? OR lower(v.channel_id) = ? "
            "OR lower(trim(v.channel_title)) LIKE ? OR lower(trim(v.channel_title)) LIKE ? "
            "OR lower(trim(v.channel_title)) LIKE ?)"
        )
        params.extend([fav, fav, f"{fav} -%", f"{fav} |%", f"{fav}:%"])
    return "(" + " OR ".join(parts) + ")", params


def training_set(db, max_negatives: int, *, now: datetime | None = None) -> tuple[list[taste.Post], np.ndarray, np.ndarray]:
    cutoff = ((now or datetime.now(timezone.utc)) - timedelta(days=_GRACE_DAYS)).isoformat(timespec="seconds")
    markets_only = bool(settings.youtube().get("markets_only", True))
    exclude_non_markets = (
        " AND v.video_id NOT IN (SELECT video_id FROM yt_markets WHERE is_markets = 0)"
        if markets_only
        else ""
    )
    positives = _posts(
        db,
        "WHERE (v.video_id IN (SELECT video_id FROM yt_likes) "
        "OR v.video_id IN (SELECT video_id FROM yt_feedback WHERE verdict = 'liked'))"
        + exclude_non_markets,
    )
    liked = {p.post_id for p in positives}
    explicit_likes = {
        r[0] for r in db.execute("SELECT video_id FROM yt_feedback WHERE verdict = 'liked'")
    }
    sub_channels = {
        str(r[0] or "").strip().lower()
        for r in db.execute("SELECT DISTINCT title FROM yt_channels WHERE subscribed = 1 AND title IS NOT NULL")
    }
    liked_channels = {p.author.strip().lower() for p in positives if p.author}

    dismissed = _posts(db, "WHERE v.video_id IN (SELECT video_id FROM yt_feedback WHERE verdict = 'dismiss')")
    dismissed = [p for p in dismissed if p.post_id not in liked]
    skip = liked | {p.post_id for p in dismissed}
    others = [p for p in _posts(db, "JOIN yt_feed f USING (video_id) WHERE v.published_at < ? "
                                    "ORDER BY v.published_at DESC LIMIT ?", (cutoff[:19], max_negatives + len(skip)))
              if p.post_id not in skip][:max_negatives]

    pos_weights = [
        2.0 if (p.post_id in explicit_likes or p.author.strip().lower() in sub_channels) else 0.5
        for p in positives
    ]
    other_weights = [
        0.35 if p.author.strip().lower() in liked_channels else 1.0
        for p in others
    ]
    posts = positives + dismissed + others
    y = np.array([1] * len(positives) + [0] * (len(dismissed) + len(others)))
    weights = np.array(pos_weights + [3.0] * len(dismissed) + other_weights, dtype=float)
    return posts, y, weights


def _dense(db, posts: Sequence[taste.Post], log: Callable[[str], None]) -> tuple[np.ndarray | None, str | None]:
    cfg = settings.taste()
    model = str(cfg["embed_model"] or "")
    if not (cfg["use_embeddings"] and model and taste.embed_model_available(model)):
        return None, None
    log(f"Embedding {len(posts)} videos with {model} (cached after the first time)...")
    try:
        return taste.embeddings(db, posts, model), model
    except (OSError, KeyError, ValueError) as error:
        log(f"Embeddings unavailable ({error}); using words only.")
        return None, None


def train(path: Path, *, log: Callable[[str], None] = lambda _m: None,
          dense_for: Callable[..., tuple[np.ndarray | None, str | None]] = _dense) -> dict[str, Any]:
    """Check on a time holdout, retrain on everything, save. Returns the metrics."""
    cfg = settings.youtube()
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        posts, y, weights = training_set(db, int(cfg["max_negatives"]))
        n_pos = int(y.sum())
        if n_pos < int(cfg["min_likes"]):
            raise ValueError(f"only {n_pos} liked videos stored; sync at least {cfg['min_likes']} first")
        if n_pos == len(y):
            raise ValueError("no unliked subscription uploads to compare with yet; sync again in a few days")
        dense, embed_model = dense_for(db, posts, log)
        X = taste.Sparse([taste._row(p.tokens) for p in posts])
        train_idx, test_idx = taste.time_split(posts, y, float(cfg["holdout_fraction"]))
        metrics: dict[str, Any] = {"positives": n_pos, "negatives": int(len(y) - n_pos), "embed_model": embed_model}
        if len(test_idx) and y[train_idx].min() == 0 and y[train_idx].max() == 1 and y[test_idx].min() == 0:
            held = taste.fit(X.take(train_idx), y[train_idx], weights[train_idx],
                             dense[train_idx] if dense is not None else None)
            scores = taste.predict(held, X.take(test_idx), dense[test_idx] if dense is not None else None)
            yt = y[test_idx]
            base = float(yt.mean())
            metrics.update({"holdout_videos": int(len(yt)), "holdout_likes": int(yt.sum()), "base_rate": base,
                            "auc": taste.auc(yt, scores), **taste.top_hits(yt, scores, int(cfg.get("eval_top", 50)))})
        log("Training on everything...")
        params = taste.fit(X, y, weights, dense)
        names: dict[str, str] = {}
        for post in posts:
            for token in post.tokens:
                names.setdefault(str(taste._slot(token)), token)
        trained_at = medallion.utc_now()
        metrics["trained_at"] = trained_at
        db.execute("DELETE FROM yt_models")
        db.execute("INSERT INTO yt_models(trained_at, positives, negatives, embed_model, metrics, params) "
                   "VALUES (?, ?, ?, ?, ?, ?)",
                   (trained_at, n_pos, int(len(y) - n_pos), embed_model, json.dumps(metrics),
                    taste._pack(params, {"names": taste._top_names(params["w"], names)})))
        db.commit()
    return metrics


def load(db) -> tuple[dict[str, Any], dict[str, Any]] | None:
    ensure_schema(db)
    row = db.execute("SELECT metrics, params, embed_model FROM yt_models ORDER BY id DESC LIMIT 1").fetchone()
    if row is None:
        return None
    params = taste._unpack(row[1])
    params["embed_model"] = row[2]
    return json.loads(row[0]), params


def load_metrics(path: Path) -> dict[str, Any] | None:
    with closing(medallion.connect(path)) as db:
        loaded = load(db)
    return loaded[0] if loaded else None


def needs_training(path: Path, *, max_age_hours: float = 24, now: datetime | None = None) -> bool:
    """True when likes, feedback or uploads changed since the last model, or it is a day old."""
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        row = db.execute("SELECT trained_at FROM yt_models ORDER BY id DESC LIMIT 1").fetchone()
        if row is None:
            return True
        newest = max(db.execute("SELECT MAX(collected_at) FROM yt_likes").fetchone()[0] or "",
                     db.execute("SELECT MAX(at) FROM yt_feedback").fetchone()[0] or "")
    moment = now or datetime.now(timezone.utc)
    return newest >= row[0] or moment - datetime.fromisoformat(row[0]) > timedelta(hours=max_age_hours)


def _score(db, params: dict[str, Any], posts: Sequence[taste.Post]) -> np.ndarray:
    dense = None
    if params.get("embed_model") and params["v"].size:
        try:
            dense = taste.embeddings(db, posts, params["embed_model"])
        except (OSError, KeyError, ValueError):
            dense = None
    if dense is None:
        params = {**params, "v": np.zeros(0)}
    return taste.predict(params, taste.Sparse([taste._row(p.tokens) for p in posts]), dense)


def _active_buzz_tickers(db, *, now: datetime | None = None) -> set[str]:
    """Recent tickers discussed on X / Stocktwits (last 3 days); best-effort, never raises."""
    since_day = ((now or datetime.now(timezone.utc)) - timedelta(days=3)).date().isoformat()
    found: set[str] = set()
    try:
        for (ticker,) in db.execute(
            "SELECT DISTINCT UPPER(LTRIM(TRIM(ticker), '$')) FROM silver_tips "
            "WHERE is_trading_tip = 1 AND ticker IS NOT NULL AND market_date >= ?",
            (since_day,),
        ):
            if ticker:
                found.add(str(ticker))
    except Exception:  # noqa: BLE001
        pass
    try:
        for (raw,) in db.execute(
            "SELECT symbols FROM st_messages WHERE symbols != '[]' AND market_date >= ?",
            (since_day,),
        ):
            for sym in json.loads(raw or "[]"):
                clean = str(sym or "").strip().lstrip("$").upper()
                if clean:
                    found.add(clean)
    except Exception:  # noqa: BLE001
        pass
    return found


def _summary_and_rerank_signals(
    db, video_ids: list[str], *, apply_rerank: bool
) -> tuple[dict[str, tuple[str, str]], dict[str, set[str]], dict[str, tuple[float, str, bool]]]:
    """Return `(summaries_meta, view_symbols, cached_rerank)` for `video_ids` (best-effort)."""
    if not video_ids:
        return {}, {}, {}
    marks = ", ".join("?" * len(video_ids))
    summaries_meta: dict[str, tuple[str, str]] = {}
    view_symbols: dict[str, set[str]] = {}
    reranked: dict[str, tuple[float, str, bool]] = {}
    try:
        for vid, kind, promo in db.execute(
            f"SELECT video_id, kind, promo FROM yt_summaries WHERE status = 'ok' AND video_id IN ({marks})",
            video_ids,
        ):
            summaries_meta[vid] = (str(kind or ""), str(promo or ""))
    except Exception:  # noqa: BLE001
        pass
    try:
        for vid, sym in db.execute(f"SELECT video_id, symbol FROM yt_views WHERE video_id IN ({marks})", video_ids):
            view_symbols.setdefault(vid, set()).add(str(sym or "").upper())
    except Exception:  # noqa: BLE001
        pass
    if apply_rerank:
        try:
            for vid, score, reason, keep in db.execute(
                f"SELECT video_id, score, reason, keep FROM yt_rerank_cache WHERE video_id IN ({marks})",
                video_ids,
            ):
                reranked[vid] = (float(score), str(reason or ""), bool(keep))
        except Exception:  # noqa: BLE001
            pass
    return summaries_meta, view_symbols, reranked


_MONTH = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?"
_DATE = re.compile(
    r"\b(?:\d{1,4}[/.\-]\d{1,2}(?:[/.\-]\d{2,4})?"          # 12/15/26, 2026-12-15, 15.12.
    rf"|{_MONTH}\s*\d{{1,2}}(?:st|nd|rd|th)?(?:,?\s*\d{{4}})?"  # Dec 15, December 15th, 2026
    rf"|\d{{1,2}}(?:st|nd|rd|th)?\s+{_MONTH}(?:\s*\d{{4}})?"    # 15 Dec 2026
    r"|(?:mon|tues|wednes|thurs|fri|satur|sun)day)\b", re.IGNORECASE)


def series_key(channel: str, title: str) -> str | None:
    """Channel plus title with the date taken out, for titles that carry a date ("UPDATE FOR 12/15/26"); else None."""
    if not _DATE.search(title or ""):
        return None
    rest = re.sub(r"[^a-z]+", " ", _DATE.sub(" ", title.lower())).strip()
    return f"{(channel or '').lower()}|{rest}" if rest else None


def latest_of_series(rows: Sequence[Sequence[Any]]) -> list[Sequence[Any]]:
    """Drop older episodes of a dated series (same channel, same title but the date): yesterday's update is stale."""
    newest: dict[str, tuple[str, str]] = {}
    for row in rows:
        key = series_key(row[1], row[2])
        if key and (key not in newest or (row[5] or "") > newest[key][0]):
            newest[key] = (row[5] or "", row[0])
    return [row for row in rows if (key := series_key(row[1], row[2])) is None or newest[key][1] == row[0]]


def match_scores(path: Path, video_ids: list[str]) -> dict[str, float]:
    """How much each video looks like the ones you like (0-1, 0.5 neutral), as on Recommended: the taste model,
    blended with Gemini's rerank score where one is cached. {} without a trained model."""
    if not video_ids:
        return {}
    cfg = settings.youtube()
    with closing(medallion.connect(path)) as db:
        loaded = load(db)
        if loaded is None:
            return {}
        _metrics, params = loaded
        marks = ", ".join("?" * len(video_ids))
        posts = [_post(row) for row in db.execute(_SELECT + f"WHERE v.video_id IN ({marks})", video_ids)]
        if not posts:
            return {}
        scores = _score(db, params, posts).astype(float)
        _meta, _views, reranked = _summary_and_rerank_signals(db, [p.post_id for p in posts],
                                                              apply_rerank=bool(cfg.get("rerank", True)))
    out = {}
    for post, score in zip(posts, scores):
        s = float(np.clip(score, 0.01, 0.99))
        if post.post_id in reranked:
            llm_score, _reason, keep = reranked[post.post_id]
            s = gemini_rerank.blend(s, llm_score, keep)
        out[post.post_id] = s
    return out


def suggestions(path: Path, *, days: int | None = None, top: int | None = None,
                now: datetime | None = None, apply_rerank: bool = True) -> list[dict[str, Any]]:
    """Recent subscription uploads you haven't liked or dismissed, best match first."""
    cfg = settings.youtube()
    window = int(days or cfg["lookback_days"])
    since = ((now or datetime.now(timezone.utc)) - timedelta(days=window)).isoformat(timespec="seconds")
    use_rerank = apply_rerank and bool(cfg.get("rerank", True))
    fav_boost = float(cfg.get("favorite_boost", 0.10))
    with closing(medallion.connect(path)) as db:
        loaded = load(db)
        if loaded is None:
            return []
        _metrics, params = loaded
        favorites = sorted({str(name).strip().lower() for name in cfg.get("favorite_channels") or [] if str(name).strip()})
        is_favorite, fav_params = _favorite_clause(favorites)
        people = [str(n).strip() for n in cfg.get("favorite_people") or [] if str(n).strip()]
        is_person = ("(" + " OR ".join(["instr(lower(v.title), ?) > 0 OR instr(lower(v.description), ?) > 0"] * len(people))
                     + ")") if people else "0"
        person_params = [n.lower() for n in people for _ in (0, 1)]
        people_since = ((now or datetime.now(timezone.utc))
                        - timedelta(days=max(window, int(cfg["people_search_days"])))).isoformat(timespec="seconds")
        markets = (f"AND (m.is_markets = 1 OR {is_favorite} OR {is_person}) " if cfg["markets_only"] else "")
        rows = db.execute(
            _SELECT.replace(" FROM", f", {is_favorite} FROM") + "JOIN yt_feed f USING (video_id) "
            "LEFT JOIN yt_markets m USING (video_id) "
            # Favorite people's videos stay for the whole people_search_days window, not just the page's.
            f"WHERE (v.published_at >= ? OR ({is_person} AND v.published_at >= ?)) "
            "AND COALESCE(v.duration_s, 0) >= ? AND v.live = 'none' "
            "AND v.video_id NOT IN (SELECT video_id FROM yt_likes) "
            f"AND v.video_id NOT IN (SELECT video_id FROM yt_feedback) {markets}",
            (*fav_params, since[:19], *person_params, people_since[:19], int(cfg["min_duration_seconds"]),
             *((*fav_params, *person_params) if markets else ())),
        ).fetchall()
        rows = latest_of_series(rows)
        if not rows:
            return []
        posts = [_post(row) for row in rows]
        person_of = {row[0]: yt_store.people_text_match(people, row[2], row[3]) for row in rows} if people else {}
        scores = _score(db, params, posts).astype(float).copy()
        vids = [p.post_id for p in posts]
        summaries_meta, view_symbols, reranked = _summary_and_rerank_signals(db, vids, apply_rerank=use_rerank)
        buzz = _active_buzz_tickers(db, now=now) if view_symbols else set()

    extra_reasons: dict[str, list[str]] = {}
    for idx, (row, post) in enumerate(zip(rows, posts)):
        vid = post.post_id
        s = float(scores[idx])
        notes: list[str] = []
        if row[8] and fav_boost:
            s += fav_boost
        if vid in summaries_meta:
            kind, promo = summaries_meta[vid]
            if kind == "outlook":
                s += 0.06
                notes.append("market outlook")
            elif kind == "other":
                s -= 0.10
            if promo:
                s -= 0.12
                notes.append("promo penalty")
        if buzz and (view_symbols.get(vid, set()) & buzz):
            s += 0.06
            notes.append("matches active ticker")
        s = float(np.clip(s, 0.01, 0.99))
        if vid in reranked:
            llm_score, _reason, keep = reranked[vid]
            s = gemini_rerank.blend(s, llm_score, keep)
        scores[idx] = s
        if notes:
            extra_reasons[vid] = notes

    # Favorite people first, newest first, outside every cap: they're the highest priority. Then the usual pick.
    limit = int(top or cfg["top_n"])
    starred = sorted((i for i, row in enumerate(rows) if person_of.get(row[0])), key=lambda i: rows[i][5] or "",
                     reverse=True)[:limit]
    others = [i for i in range(len(rows)) if not person_of.get(rows[i][0])]
    picked = _pick([rows[i] for i in others], np.array([scores[i] for i in others], dtype=float),
                   max(limit - len(starred), 0), int(cfg["per_channel"]), float(cfg["favorites_share"])) if others else []
    order = starred + [others[j] for j in picked]
    out = []
    for i in order:
        row, post = rows[int(i)], posts[int(i)]
        vid = post.post_id
        reasons = taste._reasons(post, params) + extra_reasons.get(vid, [])
        entry = {
            "video_id": vid, "title": row[2], "channel": row[1], "url": post.url,
            "published_at": row[5], "duration_s": row[6], "thumbnail": row[7],
            "score": float(scores[int(i)]), "reasons": reasons,
            "favorite": bool(row[8]),
        }
        if person_of.get(vid):
            entry["person"] = person_of[vid]
            entry["reasons"] = [f"🎯 {person_of[vid]}", *entry["reasons"]]
        if vid in reranked:
            entry["reranked"] = True
            entry["rerank_reason"] = reranked[vid][1]
        out.append(entry)
    return out


def _pick(rows: list, scores: np.ndarray, top: int, per_channel: int, favorites_share: float) -> list[int]:
    """Row indexes to show, in order: favorite channels' best videos pinned first (at most `per_channel` each and
    `favorites_share` of the list), then the best of everything else, favorites' other videos included, with at most
    `per_channel` from one channel overall (topped up past that only if the list is short)."""
    ranked = [int(i) for i in np.argsort(-scores, kind="mergesort")]
    channel = lambda i: str(rows[i][1] or "").strip().lower()  # noqa: E731
    pin_cap = max(int(top * favorites_share), 0)
    taken: dict[str, int] = {}
    pinned: list[int] = []
    for i in ranked:
        if len(pinned) >= pin_cap:
            break
        if rows[i][8] and taken.get(channel(i), 0) < per_channel:
            taken[channel(i)] = taken.get(channel(i), 0) + 1
            pinned.append(i)
    chosen = set(pinned)
    rest: list[int] = []
    overflow: list[int] = []
    for i in ranked:
        if len(pinned) + len(rest) >= top:
            break
        if i in chosen:
            continue
        if taken.get(channel(i), 0) < per_channel:
            taken[channel(i)] = taken.get(channel(i), 0) + 1
            rest.append(i)
        else:
            overflow.append(i)
    rest += overflow[: max(top - len(pinned) - len(rest), 0)]
    return pinned + rest


def mark(path: Path, video_id: str, verdict: str) -> None:
    """'liked' (a good pick: learned as a like) or 'dismiss' (not for you: learned 3x as a dislike)."""
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        db.execute("INSERT OR REPLACE INTO yt_feedback(video_id, verdict, at) VALUES (?, ?, ?)",
                   (video_id, verdict, medallion.utc_now()))
        db.commit()


def marked(path: Path, verdict: str) -> list[dict[str, Any]]:
    """Videos you marked here ('liked' = 👍 Good pick, 'dismiss' = 👎 Not for me), newest mark first."""
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        rows = db.execute(
            "SELECT v.video_id, v.title, v.channel_title, v.published_at, v.duration_s, v.thumbnail, f.at "
            "FROM yt_feedback f JOIN yt_videos v USING (video_id) WHERE f.verdict = ? ORDER BY f.at DESC",
            (verdict,)).fetchall()
    return [{"video_id": vid, "title": title, "channel": channel, "published_at": published, "duration_s": duration,
             "thumbnail": thumb, "marked_at": at, "url": f"https://www.youtube.com/watch?v={vid}"}
            for vid, title, channel, published, duration, thumb, at in rows]


def good_picks(path: Path, *, days: int | None = None, now: datetime | None = None) -> list[dict[str, Any]]:
    """👍 Good picks: videos marked here, plus videos you liked on YouTube that were published in the last `days`
    (config liked_in_good_picks_days; 0 = none), newest addition first. Likes carry youtube_like=True.

    Likes follow the Recommended rules: no Shorts, and with markets_only only ones tagged about markets (or from a
    favorite channel); an untagged like waits for the next sync to tag it."""
    cfg = settings.youtube()
    window = int(cfg["liked_in_good_picks_days"] if days is None else days)
    picks = marked(path, "liked")
    if window <= 0:
        return picks
    since = ((now or datetime.now(timezone.utc)) - timedelta(days=window)).isoformat(timespec="seconds")[:19]
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        favorites = sorted({str(n).strip().lower() for n in cfg.get("favorite_channels") or [] if str(n).strip()})
        is_favorite, fav_params = _favorite_clause(favorites)
        markets = f"AND (m.is_markets = 1 OR {is_favorite}) " if cfg["markets_only"] else ""
        rows = db.execute(
            "SELECT v.video_id, v.title, v.channel_title, v.published_at, v.duration_s, v.thumbnail, "
            "MIN(l.collected_at) FROM yt_likes l JOIN yt_videos v USING (video_id) "
            "LEFT JOIN yt_markets m USING (video_id) "
            "WHERE v.published_at >= ? AND COALESCE(v.duration_s, 0) >= ? "
            f"AND v.video_id NOT IN (SELECT video_id FROM yt_feedback WHERE verdict = 'dismiss') {markets}"
            "GROUP BY v.video_id",
            (since, int(cfg["min_duration_seconds"]), *(fav_params if markets else ()))).fetchall()
    seen = {p["video_id"]: p for p in picks}
    for vid, title, channel, published, duration, thumb, at in rows:
        if vid in seen:
            seen[vid]["youtube_like"] = True
            continue
        picks.append({"video_id": vid, "title": title, "channel": channel, "published_at": published,
                      "duration_s": duration, "thumbnail": thumb, "marked_at": at, "youtube_like": True, "marked_here": False,
                      "url": f"https://www.youtube.com/watch?v={vid}"})
    # Newest addition first; likes found by the same sync (the first backfill) newest upload first.
    picks.sort(key=lambda p: (p.get("marked_at") or "", p.get("published_at") or ""), reverse=True)
    return picks


def unmark(path: Path, video_id: str) -> None:
    """Forget a 👍 / 👎: the video can be suggested again and stops teaching the model."""
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        db.execute("DELETE FROM yt_feedback WHERE video_id = ?", (video_id,))
        db.commit()


def likes_by_account(path: Path) -> dict[str, int]:
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        return dict(db.execute("SELECT account, COUNT(*) FROM yt_likes GROUP BY account").fetchall())


def counts(path: Path) -> dict[str, int]:
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        one = lambda sql: db.execute(sql).fetchone()[0]  # noqa: E731
        return {"likes": one("SELECT COUNT(DISTINCT video_id) FROM yt_likes"),
                "channels": one("SELECT COUNT(DISTINCT channel_id) FROM yt_channels WHERE subscribed = 1"),
                "uploads": one("SELECT COUNT(*) FROM yt_feed"),
                "markets": one("SELECT COUNT(*) FROM yt_markets WHERE is_markets = 1"),
                "feedback": one("SELECT COUNT(*) FROM yt_feedback")}
