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
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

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


def training_set(db, max_negatives: int, *, now: datetime | None = None) -> tuple[list[taste.Post], np.ndarray, np.ndarray]:
    cutoff = ((now or datetime.now(timezone.utc)) - timedelta(days=_GRACE_DAYS)).isoformat(timespec="seconds")
    positives = _posts(db, "WHERE v.video_id IN (SELECT video_id FROM yt_likes) "
                           "OR v.video_id IN (SELECT video_id FROM yt_feedback WHERE verdict = 'liked')")
    liked = {p.post_id for p in positives}
    dismissed = _posts(db, "WHERE v.video_id IN (SELECT video_id FROM yt_feedback WHERE verdict = 'dismiss')")
    dismissed = [p for p in dismissed if p.post_id not in liked]
    skip = liked | {p.post_id for p in dismissed}
    others = [p for p in _posts(db, "JOIN yt_feed f USING (video_id) WHERE v.published_at < ? "
                                    "ORDER BY v.published_at DESC LIMIT ?", (cutoff[:19], max_negatives + len(skip)))
              if p.post_id not in skip][:max_negatives]
    posts = positives + dismissed + others
    y = np.array([1] * len(positives) + [0] * (len(dismissed) + len(others)))
    weights = np.array([1.0] * len(positives) + [3.0] * len(dismissed) + [1.0] * len(others))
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


def suggestions(path: Path, *, days: int | None = None, top: int | None = None,
                now: datetime | None = None) -> list[dict[str, Any]]:
    """Recent subscription uploads you haven't liked or dismissed, best match first."""
    cfg = settings.youtube()
    window = int(days or cfg["lookback_days"])
    since = ((now or datetime.now(timezone.utc)) - timedelta(days=window)).isoformat(timespec="seconds")
    with closing(medallion.connect(path)) as db:
        loaded = load(db)
        if loaded is None:
            return []
        _metrics, params = loaded
        favorites = sorted({str(name).strip().lower() for name in cfg.get("favorite_channels") or [] if str(name).strip()})
        marks = ", ".join("?" * len(favorites)) or "NULL"
        is_favorite = f"(lower(trim(v.channel_title)) IN ({marks}) OR lower(v.channel_id) IN ({marks}))"
        markets = f"AND (m.is_markets = 1 OR {is_favorite}) " if cfg["markets_only"] else ""
        rows = db.execute(
            _SELECT.replace(" FROM", f", {is_favorite} FROM") + "JOIN yt_feed f USING (video_id) "
            "LEFT JOIN yt_markets m USING (video_id) "
            "WHERE v.published_at >= ? AND COALESCE(v.duration_s, 0) >= ? AND v.live = 'none' "
            "AND v.video_id NOT IN (SELECT video_id FROM yt_likes) "
            f"AND v.video_id NOT IN (SELECT video_id FROM yt_feedback) {markets}",
            (*favorites, *favorites, since[:19], int(cfg["min_duration_seconds"]),
             *((*favorites, *favorites) if markets else ()))).fetchall()
        if not rows:
            return []
        posts = [_post(row) for row in rows]
        scores = _score(db, params, posts)
    ranked = np.argsort(-scores, kind="mergesort")
    pinned = [int(i) for i in ranked if rows[int(i)][8]]  # favorite channels first, best match first
    rest = taste._diverse(posts, np.array([int(i) for i in ranked if not rows[int(i)][8]], dtype=int),
                          max(int(top or cfg["top_n"]) - len(pinned), 0), per_author=int(cfg["per_channel"]))
    order = pinned[: int(top or cfg["top_n"])] + rest
    out = []
    for i in order:
        row, post = rows[int(i)], posts[int(i)]
        out.append({"video_id": post.post_id, "title": row[2], "channel": row[1], "url": post.url,
                    "published_at": row[5], "duration_s": row[6], "thumbnail": row[7],
                    "score": float(scores[int(i)]), "reasons": taste._reasons(post, params),
                    "favorite": bool(row[8])})
    return out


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
        marks = ", ".join("?" * len(favorites)) or "NULL"
        markets = (f"AND (m.is_markets = 1 OR lower(trim(v.channel_title)) IN ({marks}) "
                   f"OR lower(v.channel_id) IN ({marks})) ") if cfg["markets_only"] else ""
        rows = db.execute(
            "SELECT v.video_id, v.title, v.channel_title, v.published_at, v.duration_s, v.thumbnail, "
            "MIN(l.collected_at) FROM yt_likes l JOIN yt_videos v USING (video_id) "
            "LEFT JOIN yt_markets m USING (video_id) "
            "WHERE v.published_at >= ? AND COALESCE(v.duration_s, 0) >= ? "
            f"AND v.video_id NOT IN (SELECT video_id FROM yt_feedback WHERE verdict = 'dismiss') {markets}"
            "GROUP BY v.video_id",
            (since, int(cfg["min_duration_seconds"]), *((*favorites, *favorites) if markets else ()))).fetchall()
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
