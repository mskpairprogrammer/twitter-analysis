"""The "For you" taste model: learns from your liked posts and scores new feed posts you'd like.

Training data
    Positives: posts you liked (likes.py), plus ones you marked "I liked it" in the app.
    Negatives: feed posts you saw but didn't like (X ``bronze_tweets``, Stocktwits ``st_messages``),
    a recent sample of up to ``[taste] max_negatives``; posts you marked "Not for me" count 3x.

Features (all local; nothing leaves this PC)
    Hashed words and word pairs, $tickers, the author, the source, the post's sentiment and shape
    (length, price levels, percentages, links), plus an Ollama embedding of the text when the
    ``[taste] embed_model`` is installed (``ollama pull nomic-embed-text``), which adds meaning
    beyond exact words.

Model
    Logistic regression in numpy with balanced class weights and L2. It is checked honestly first:
    trained on the older 75% of likes and of feed posts, then scored on the newest 25% it never saw.
    The page shows that holdout's precision@`[taste] eval_top` (default 50) against the base rate; if the lift is near 1x the
    model hasn't learned your taste yet. The saved model is then retrained on everything.
"""

from __future__ import annotations

import html
import io
import json
import math
import os
import re
import sqlite3
import urllib.request
import zlib
from contextlib import closing
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np

from trade_ideas.core import gemini_rerank
from trade_ideas.taste import images
from trade_ideas.taste import likes
from trade_ideas.core import medallion
from trade_ideas.core import settings

DIM = 1 << 17
TEXT_WEIGHT_TOKENS = ("w:", "b:")
_WORD = re.compile(r"\$[A-Za-z][A-Za-z.]{0,6}|[a-z][a-z']{1,}|\d+(?:\.\d+)?%?")
_LEVEL = re.compile(r"\$?\d{1,5}\.\d{1,2}\b|\b\d{2,5}\b(?=\s*(?:support|resistance|target|stop|pt|level))", re.I)
_STOP = frozenset(
    "the a an and or of to in on for is it this that with at by from as be are was were will just i im you we they "
    "my me our your so if but not no yes do does did have has had can could would should what when who how all "
    "its it's i'm".split()
)
_SCHEMA = """
CREATE TABLE IF NOT EXISTS taste_models (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    trained_at  TEXT NOT NULL,
    positives   INTEGER NOT NULL,
    negatives   INTEGER NOT NULL,
    embed_model TEXT,
    metrics     TEXT NOT NULL,
    params      BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS taste_embeddings (
    key    TEXT NOT NULL,
    model  TEXT NOT NULL,
    vector BLOB NOT NULL,
    PRIMARY KEY (key, model)
);
CREATE TABLE IF NOT EXISTS taste_hidden_tickers (
    ticker   TEXT PRIMARY KEY,
    added_at TEXT NOT NULL
);
"""


@dataclass
class Post:
    source: str
    post_id: str
    author: str
    text: str
    url: str
    posted_at: str | None
    symbols: tuple[str, ...] = ()
    sentiment: str | None = None
    tokens: list[str] = field(default_factory=list)
    image_text: str = ""  # alt text and vision-model descriptions of the post's images (images.py)

    @property
    def key(self) -> str:
        return f"{self.source}:{self.post_id}"

    @property
    def full_text(self) -> str:
        """The post's text plus what its images show: what the model reads."""
        return f"{self.text}\n[image] {self.image_text}" if self.image_text else self.text

    @property
    def embed_key(self) -> str:
        """Embedding cache key: a new image description means a new embedding."""
        if not self.image_text:
            return self.key
        return f"{self.key}#img{zlib.crc32(self.image_text.encode('utf-8')):08x}"


def ensure_schema(db) -> None:
    likes.ensure_schema(db)
    db.executescript(_SCHEMA)


# ------------------------------------------------------------------ features


def post_tickers(post: Post) -> set[str]:
    """The post's tickers: its $cashtags plus the symbols its source tagged it with."""
    text = html.unescape(post.text or "")
    tickers = {t[1:].upper().rstrip(".") for t in re.findall(r"\$[A-Za-z][A-Za-z.]{0,6}", text)}
    return tickers | {s.upper() for s in post.symbols}


def tokens(post: Post) -> list[str]:
    """Readable feature names for one post (hashed into the model; kept for explanations)."""
    text = html.unescape(post.full_text or "")
    lowered = text.lower()
    words = [w for w in _WORD.findall(lowered) if w not in _STOP and not w.startswith("$")]
    out = [f"w:{w}" for w in dict.fromkeys(words)]
    out += [f"b:{a}_{b}" for a, b in dict.fromkeys(zip(words, words[1:]))]
    tickers = post_tickers(post)
    out += [f"$:{t}" for t in sorted(tickers)]
    out.append(f"a:{post.source}:{post.author.lower().lstrip('@')}")
    out.append(f"src:{post.source}")
    if post.sentiment:
        out.append(f"sent:{post.sentiment.lower()}")
    length = len(text)
    out.append("len:short" if length < 80 else "len:medium" if length < 280 else "len:long")
    if _LEVEL.search(text):
        out.append("shape:levels")
    if "%" in text:
        out.append("shape:percent")
    if "http" in lowered:
        out.append("shape:link")
    if len(tickers) > 3:
        out.append("shape:many_tickers")
    if post.image_text:
        out.append("shape:image")
    return out


def _slot(token: str) -> int:
    return zlib.crc32(token.encode("utf-8")) & (DIM - 1)


def _row(token_list: list[str]) -> dict[int, float]:
    text = [t for t in token_list if t.startswith(TEXT_WEIGHT_TOKENS)]
    text_value = 1.0 / math.sqrt(len(text)) if text else 0.0
    row: dict[int, float] = {}
    for token in token_list:
        slot = _slot(token)
        row[slot] = row.get(slot, 0.0) + (text_value if token.startswith(TEXT_WEIGHT_TOKENS) else 1.0)
    return row


class Sparse:
    """Rows of hashed features as CSR arrays, with the two products logistic regression needs."""

    def __init__(self, rows: Sequence[dict[int, float]], dim: int = DIM):
        self.dim = dim
        self.lengths = np.array([len(r) for r in rows], dtype=np.int64)
        self.indptr = np.concatenate([[0], np.cumsum(self.lengths)]).astype(np.int64)
        self.indices = np.fromiter((i for r in rows for i in r), dtype=np.int64, count=int(self.lengths.sum()))
        self.data = np.fromiter((v for r in rows for v in r.values()), dtype=np.float64, count=int(self.lengths.sum()))
        self.n = len(rows)

    def dot(self, w: np.ndarray) -> np.ndarray:
        out = np.zeros(self.n)
        filled = self.lengths > 0
        if self.data.size:
            out[filled] = np.add.reduceat(self.data * w[self.indices], self.indptr[:-1][filled])
        return out

    def tdot(self, g: np.ndarray) -> np.ndarray:
        return np.bincount(self.indices, weights=self.data * np.repeat(g, self.lengths), minlength=self.dim)

    def take(self, picks: np.ndarray) -> "Sparse":
        rows = [dict(zip(self.indices[self.indptr[i]:self.indptr[i + 1]].tolist(),
                         self.data[self.indptr[i]:self.indptr[i + 1]].tolist())) for i in picks]
        return Sparse(rows, self.dim)


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def fit(
    X: Sparse, y: np.ndarray, weights: np.ndarray | None = None, dense: np.ndarray | None = None, *,
    l2: float = 1e-3, steps: int = 200, rate: float = 0.05,
) -> dict[str, Any]:
    """Weighted, class-balanced logistic regression by Adam on the full batch."""
    y = y.astype(np.float64)
    weights = np.ones(len(y)) if weights is None else weights.astype(np.float64)
    pos, neg = weights[y == 1].sum(), weights[y == 0].sum()
    if pos == 0 or neg == 0:
        raise ValueError("need both liked and not-liked posts to learn from")
    balanced = weights * np.where(y == 1, 0.5 / pos, 0.5 / neg)
    w = np.zeros(X.dim)
    v = np.zeros(0 if dense is None else dense.shape[1])
    b = 0.0
    state = {name: [np.zeros_like(p), np.zeros_like(p)] for name, p in (("w", w), ("v", v))}
    mb = vb = 0.0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    for step in range(1, steps + 1):
        z = X.dot(w) + b + (dense @ v if dense is not None else 0.0)
        err = (sigmoid(z) - y) * balanced
        grads = {"w": X.tdot(err) + l2 * w, "v": (dense.T @ err + l2 * v) if dense is not None else v}
        gb = err.sum()
        for name, param in (("w", w), ("v", v)):
            m, s = state[name]
            m *= beta1
            m += (1 - beta1) * grads[name]
            s *= beta2
            s += (1 - beta2) * grads[name] ** 2
            param -= rate * (m / (1 - beta1**step)) / (np.sqrt(s / (1 - beta2**step)) + eps)
        mb = beta1 * mb + (1 - beta1) * gb
        vb = beta2 * vb + (1 - beta2) * gb * gb
        b -= rate * (mb / (1 - beta1**step)) / (math.sqrt(vb / (1 - beta2**step)) + eps)
    return {"w": w, "v": v, "b": b}


def predict(params: dict[str, Any], X: Sparse, dense: np.ndarray | None = None) -> np.ndarray:
    z = X.dot(params["w"]) + params["b"]
    if dense is not None and params["v"].size:
        z = z + dense @ params["v"]
    return sigmoid(z)


def auc(y: np.ndarray, scores: np.ndarray) -> float | None:
    pos, neg = scores[y == 1], scores[y == 0]
    if not len(pos) or not len(neg):
        return None
    allv = np.concatenate([pos, neg])
    order = np.argsort(allv, kind="mergesort")
    ranks = np.empty(len(order))
    ranks[order] = np.arange(1, len(order) + 1)
    _, inverse, tie_counts = np.unique(allv, return_inverse=True, return_counts=True)  # average tied ranks
    if (tie_counts > 1).any():
        sums = np.bincount(inverse, weights=ranks)
        ranks = (sums / tie_counts)[inverse]
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def top_hits(y: np.ndarray, scores: np.ndarray, k: int) -> dict[str, Any]:
    """Hit rate of the top `k` held-back items (and the old top-10 one, for comparing with earlier models)."""
    base = float(y.mean()) if len(y) else 0.0
    k = max(min(int(k), len(y)), 1)
    p_top, p10 = precision_at(y, scores, k), precision_at(y, scores, 10)
    return {"top_k": k, "precision_at_top": p_top, "lift_at_top": (p_top / base) if base and p_top is not None else None,
            "precision_at_10": p10, "lift_at_10": (p10 / base) if base and p10 is not None else None}


def top_summary(metrics: dict[str, Any] | None) -> tuple[int, float | None, float | None]:
    """(k, hit rate, lift) for display: the top-k figures, or top-10 for models saved before them."""
    metrics = metrics or {}
    if metrics.get("top_k"):
        return int(metrics["top_k"]), metrics.get("precision_at_top"), metrics.get("lift_at_top")
    return 10, metrics.get("precision_at_10"), metrics.get("lift_at_10")


def precision_at(y: np.ndarray, scores: np.ndarray, k: int) -> float | None:
    if not len(y):
        return None
    top = np.argsort(-scores, kind="mergesort")[: min(k, len(y))]
    return float(y[top].mean())


# ------------------------------------------------------------------ embeddings (optional)


def _ollama_root() -> str:
    from urllib.parse import urlsplit

    parts = urlsplit(os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"))
    return f"{parts.scheme}://{parts.netloc}"


def embed_model_available(model: str, *, opener: Callable[..., Any] = urllib.request.urlopen) -> bool:
    try:
        with opener(f"{_ollama_root()}/api/tags", timeout=3) as response:
            names = {m.get("name", "") for m in json.loads(response.read()).get("models", [])}
    except (OSError, ValueError):
        return False
    return any(name == model or name.split(":")[0] == model.split(":")[0] for name in names)


def pull_embed_model(model: str, *, opener: Callable[..., Any] = urllib.request.urlopen, timeout: float = 1800) -> None:
    """Download the embedding model into the local Ollama (about 270 MB for nomic-embed-text)."""
    body = json.dumps({"model": model, "stream": False}).encode("utf-8")
    request = urllib.request.Request(f"{_ollama_root()}/api/pull", data=body, headers={"Content-Type": "application/json"})
    with opener(request, timeout=timeout) as response:
        result = json.loads(response.read() or b"{}")
    if result.get("status") != "success":
        raise RuntimeError(f"Ollama couldn't download {model}: {result.get('error') or result}")


def ensure_embed_model(
    *, available: Callable[[str], bool] = embed_model_available, pull: Callable[[str], None] = pull_embed_model,
) -> str | None:
    """Download `[taste] embed_model` if embeddings are on and it's missing; returns what was done."""
    cfg = settings.taste()
    model = str(cfg["embed_model"] or "")
    if not (cfg["use_embeddings"] and cfg.get("auto_pull_embed_model", True) and model) or available(model):
        return None
    pull(model)
    return f"downloaded {model}"


def _ollama_embed(model: str, texts: list[str]) -> list[list[float]]:
    body = json.dumps({"model": model, "input": texts, "truncate": True}).encode("utf-8")
    request = urllib.request.Request(f"{_ollama_root()}/api/embed", data=body,
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=300) as response:
        return json.loads(response.read())["embeddings"]


def embeddings(
    db, posts: Sequence[Post], model: str, *,
    embed: Callable[[str, list[str]], list[list[float]]] = _ollama_embed, batch: int = 64,
) -> np.ndarray:
    """Unit-length text embeddings, cached in the database so each post is embedded once."""
    cached: dict[str, np.ndarray] = {}
    keys = [p.embed_key for p in posts]
    for start in range(0, len(keys), 500):
        chunk = keys[start:start + 500]
        marks = ",".join("?" * len(chunk))
        for key, blob in db.execute(f"SELECT key, vector FROM taste_embeddings WHERE model = ? AND key IN ({marks})",
                                    (model, *chunk)):
            cached[key] = np.frombuffer(blob, dtype=np.float32)
    missing = list({p.embed_key: p for p in posts if p.embed_key not in cached}.values())
    for start in range(0, len(missing), batch):
        group = missing[start:start + batch]
        vectors = embed(model, [f"search_document: {p.full_text[:2000]}" for p in group])
        for post, vector in zip(group, vectors):
            array = np.asarray(vector, dtype=np.float32)
            array /= np.linalg.norm(array) or 1.0
            cached[post.embed_key] = array
            db.execute("INSERT OR REPLACE INTO taste_embeddings(key, model, vector) VALUES (?, ?, ?)",
                       (post.embed_key, model, array.tobytes()))
        db.commit()
    return np.vstack([cached[k] for k in keys]).astype(np.float64) if keys else np.zeros((0, 0))


# ------------------------------------------------------------------ data


def _feed_posts(
    db, *, since: str | None = None, limit: int | None = None, sources: Sequence[str] = likes.SOURCES,
) -> list[Post]:
    """Feed posts from the given sources, newest first (`limit` is per source)."""
    clause_x = "WHERE COALESCE(posted_at, scraped_at) >= ?" if since else ""
    clause_st = "WHERE created_at >= ?" if since else ""
    lim = f"LIMIT {int(limit)}" if limit else ""
    args = (since,) if since else ()
    posts = [] if "x" not in sources else [
        Post("x", tid, author.lstrip("@"), text, url, likes.iso_utc(posted or scraped))
        for tid, author, text, url, posted, scraped in db.execute(
            f"SELECT tweet_id, author, text, url, posted_at, scraped_at FROM bronze_tweets {clause_x} "
            f"ORDER BY COALESCE(posted_at, scraped_at) DESC {lim}", args)
    ]
    if "stocktwits" in sources and db.execute(
            "SELECT name FROM sqlite_master WHERE name = 'st_messages'").fetchone():
        posts += [
            Post("stocktwits", str(mid), user, body, url, likes.iso_utc(created),
                 tuple(json.loads(symbols or "[]")), sentiment)
            for mid, user, body, url, created, symbols, sentiment in db.execute(
                f"SELECT message_id, username, body, url, created_at, symbols, sentiment FROM st_messages {clause_st} "
                f"ORDER BY created_at DESC {lim}", args)
        ]
    return posts


def liked(db) -> list[Post]:
    return [
        Post(source, pid, author, text, url, posted, tuple(json.loads(symbols or "[]")), sentiment)
        for source, pid, author, text, url, posted, symbols, sentiment in db.execute(
            "SELECT source, post_id, author, text, url, posted_at, symbols, sentiment FROM liked_posts")
    ]


def describe_images(
    path: Path, *, limit: int | None = None, log: Callable[[str], None] = lambda _m: None,
    available: Callable[[str], bool] | None = None,
    fetcher: Callable[[str], bytes] | None = None, asker: Callable[[str, bytes], str] | None = None,
) -> str:
    """Describe new images of the posts the model learns from and suggests (liked posts first).

    Covers your likes, the feed posts sampled for training and the posts For you can suggest, so
    liked and unliked posts get descriptions alike. Returns a one-line summary."""
    cfg = settings.taste()
    model = str(cfg.get("vision_model") or "")
    if not (cfg.get("use_images", True) and model):
        return "image descriptions are off"
    if not (available or embed_model_available)(model):
        return f"vision model {model} not installed (ollama pull {model})"
    cap = int(limit if limit is not None else cfg["max_images_per_run"])
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        images.ensure_schema(db)
        posts, y, _ = training_set(db, int(cfg["max_negatives"]))
        since = (datetime.now(timezone.utc) - timedelta(days=max(int(cfg["lookback_days"]), 1))).isoformat(
            timespec="seconds")
        recent = _feed_posts(db, since=since[:19])
        liked_first = [p for p, label in zip(posts, y) if label] + sorted(
            [p for p, label in zip(posts, y) if not label] + recent, key=lambda p: p.posted_at or "", reverse=True)
        keys = [(p.source, p.post_id) for p in images.eligible(db, liked_first)]
        todo = images.pending(db, list(dict.fromkeys(keys)))
        if not todo:
            return "no new images to describe"
        log(f"Describing {min(cap, len(todo))} of {len(todo)} new images with {model}...")
        extra = {k: v for k, v in (("fetcher", fetcher), ("asker", asker)) if v is not None}
        done, failed = images.describe(db, todo[:cap], model, log=log, **extra)
    left = max(len(todo) - cap, 0)
    return f"described {done} images" + (f", {failed} failed" if failed else "") + (f", {left} left" if left else "")


def attach_images(db, posts: Sequence[Post], *, use: bool | None = None) -> None:
    """Give posts their image, quote and link text when `[taste] use_images` is on (and `use` allows)."""
    if (use is None or use) and settings.taste().get("use_images", True):
        images.attach(db, posts)
    else:
        for post in posts:
            post.image_text = ""


def extras_waiting(db, posts: Sequence[Post]) -> dict[str, int]:
    """Work left before image/quote text is fair to train on: images not yet described and old X posts
    not yet filled in, among these posts. Both jobs do liked posts first, so while either is unfinished
    liked posts have extra text far more often than the rest, and the model would learn that instead of
    your taste."""
    eligible = images.eligible(db, posts)
    waiting = {"images": len(images.pending(db, [(p.source, p.post_id) for p in eligible]))}
    since = images.x_since(db) or "9999"
    done = {i for (i,) in db.execute("SELECT post_id FROM x_backfill WHERE status IN ('ok', 'gone')")}
    waiting["x_posts"] = sum(1 for p in posts if p.source == "x" and (p.posted_at or "") < since
                             and p.post_id.isdigit() and p.post_id not in done)
    return waiting


def feedback(db) -> dict[str, str]:
    return {f"{s}:{p}": v for s, p, v in db.execute("SELECT source, post_id, verdict FROM taste_feedback")}


def _clean_ticker(ticker: str) -> str:
    return ticker.strip().lstrip("$").upper().rstrip(".")


def hidden_tickers(path: Path) -> list[str]:
    """Tickers you never want suggested, sorted."""
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        return [t for (t,) in db.execute("SELECT ticker FROM taste_hidden_tickers ORDER BY ticker")]


def set_hidden_tickers(path: Path, tickers: Iterable[str]) -> list[str]:
    """Replace the hidden list (`mu`, `$MU` and `MU` are the same ticker). Returns the saved list."""
    wanted = sorted({t for t in map(_clean_ticker, tickers) if t})
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        db.execute("DELETE FROM taste_hidden_tickers")
        db.executemany("INSERT INTO taste_hidden_tickers(ticker, added_at) VALUES (?, ?)",
                       [(t, medallion.utc_now()) for t in wanted])
        db.commit()
    return wanted


def training_set(db, max_negatives: int) -> tuple[list[Post], np.ndarray, np.ndarray]:
    """Posts, labels (1 liked) and sample weights.

    Negatives are the newest unliked feed posts, only from sources you have likes on: otherwise the
    model would just learn "X vs Stocktwits" instead of your taste. The budget is split by likes."""
    positives = liked(db)
    liked_keys = {p.key for p in positives}
    verdicts = feedback(db)
    per_source = {s: sum(1 for p in positives if p.source == s) for s in likes.SOURCES}
    sources = [s for s, n in per_source.items() if n]
    others: list[Post] = []
    disliked: list[Post] = []
    for source in sources:
        budget = max(int(round(max_negatives * per_source[source] / len(positives))), 1)
        feed = [p for p in _feed_posts(db, sources=(source,), limit=budget + len(liked_keys))
                if p.key not in liked_keys and p.text.strip()]
        disliked += [p for p in feed if verdicts.get(p.key) == "dismiss"]
        others += [p for p in feed if verdicts.get(p.key) != "dismiss"][:budget]
    marked = {k for k, v in verdicts.items() if v == "dismiss"} - {p.key for p in disliked}
    if marked:  # dismissed posts older than the sampled window
        disliked += [p for p in _feed_posts(db, sources=sources) if p.key in marked]
    negatives = disliked + others
    posts = positives + negatives
    y = np.array([1] * len(positives) + [0] * len(negatives))
    weights = np.array([1.0] * len(positives) + [3.0] * len(disliked) + [1.0] * len(others))
    attach_images(db, posts)
    for post in posts:
        post.tokens = tokens(post)
    return posts, y, weights


def source_offsets(
    db, posts: Sequence[Post], y: np.ndarray, *, until: str | None = None, days: int = 60, min_feed: int = 50,
) -> dict[str, float]:
    """Log-odds shift per source, so X and Stocktwits posts compare by how often you really like each.

    Training gives every source the same like rate (negatives are split by likes), but in your feed
    you may like, say, 1.5% of X posts and 0.2% of Stocktwits posts. Without this, a Stocktwits post
    scores as if it were as likely to be liked as a similar X post. The shift is
    log(real odds / training odds), measured over the `days` before `until` (default now), and is
    scaled so the best source keeps its scores (shift 0) and the others move down. Sources with
    fewer than `min_feed` feed posts in that window are left unshifted.
    """
    end = datetime.fromisoformat(until) if until else datetime.now(timezone.utc)
    if end.tzinfo is None:
        end = end.replace(tzinfo=timezone.utc)
    start = (end - timedelta(days=days)).astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
    stop = end.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
    # Feed posts in the window, and how many of those exact posts you liked. Likes on posts that never
    # reached the stored feed (found by search, on a profile...) say nothing about this feed's rate.
    feed_sql = {
        "x": ("SELECT COUNT(*), COUNT(l.post_id) FROM bronze_tweets b "
              "LEFT JOIN liked_posts l ON l.source = 'x' AND l.post_id = b.tweet_id "
              "WHERE COALESCE(b.posted_at, b.scraped_at) >= ? AND COALESCE(b.posted_at, b.scraped_at) < ?"),
        "stocktwits": ("SELECT COUNT(*), COUNT(l.post_id) FROM st_messages m "
                       "LEFT JOIN liked_posts l ON l.source = 'stocktwits' AND l.post_id = CAST(m.message_id AS TEXT) "
                       "WHERE m.created_at >= ? AND m.created_at < ?"),
    }
    shifts: dict[str, float] = {}
    for source in sorted({p.source for p in posts}):
        mask = np.array([p.source == source for p in posts])
        train_likes, train_other = int(y[mask].sum()), int((1 - y[mask]).sum())
        try:
            feed, liked_n = db.execute(feed_sql[source], (start, stop)).fetchone()
        except sqlite3.OperationalError:  # feed table missing
            continue
        if feed < min_feed or not train_likes or not train_other:
            continue
        real = (liked_n + 1) / (feed + 2)  # smoothed so a quiet month can't send it to zero
        shifts[source] = math.log(real / (1 - real)) - math.log(train_likes / train_other)
    if len(shifts) < 2:
        return {}
    best = max(shifts.values())
    return {source: round(shift - best, 4) for source, shift in shifts.items()}


def _shift(scores: np.ndarray, posts: Sequence[Post], offsets: dict[str, float] | None) -> np.ndarray:
    """Apply per-source log-odds offsets to would-like probabilities."""
    if not offsets:
        return scores
    clipped = np.clip(scores, 1e-9, 1 - 1e-9)
    z = np.log(clipped / (1 - clipped)) + np.array([offsets.get(p.source, 0.0) for p in posts])
    return sigmoid(z)


def time_split(posts: Sequence[Post], y: np.ndarray, holdout: float) -> tuple[np.ndarray, np.ndarray]:
    """Index arrays (train, test): the newest `holdout` share of each class is held back."""
    train, test = [], []
    for label in (1, 0):
        members = [i for i in range(len(posts)) if y[i] == label]
        members.sort(key=lambda i: posts[i].posted_at or "")
        cut = len(members) - max(int(round(len(members) * holdout)), 1) if len(members) > 1 else len(members)
        train += members[:cut]
        test += members[cut:]
    return np.array(sorted(train), dtype=np.int64), np.array(sorted(test), dtype=np.int64)


# ------------------------------------------------------------------ train / load


def _pack(params: dict[str, Any], extra: dict[str, Any]) -> bytes:
    buffer = io.BytesIO()
    w = params["w"]
    nz = np.flatnonzero(np.abs(w) > 1e-9)
    names = extra.get("names", {})
    np.savez_compressed(buffer, idx=nz, val=w[nz], v=params["v"], b=np.array([params["b"]]),
                        names=np.array(json.dumps(names)))
    return buffer.getvalue()


def _unpack(blob: bytes) -> dict[str, Any]:
    data = np.load(io.BytesIO(blob))
    w = np.zeros(DIM)
    w[data["idx"]] = data["val"]
    return {"w": w, "v": data["v"], "b": float(data["b"][0]), "names": json.loads(str(data["names"]))}


def train(
    path: Path, *, log: Callable[[str], None] = lambda _m: None,
    embed: Callable[[str, list[str]], list[list[float]]] | None = None,
    embed_available: Callable[[str], bool] = embed_model_available,
) -> dict[str, Any]:
    """Check the model on a time holdout, retrain on everything, and save it. Returns the metrics."""
    cfg = settings.taste()
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        posts, y, weights = training_set(db, int(cfg["max_negatives"]))
        waiting = extras_waiting(db, posts) if cfg.get("use_images", True) else {}
        uses_extras = bool(cfg.get("use_images", True)) and not any(waiting.values())
        if not uses_extras:  # train on plain text until image and quote text is complete for every post
            for post in posts:
                post.image_text = ""
                post.tokens = tokens(post)
        n_pos = int(y.sum())
        if n_pos < int(cfg["min_likes"]):
            raise ValueError(f"only {n_pos} liked posts stored; collect at least {cfg['min_likes']} first")
        if n_pos == len(y):
            raise ValueError("no feed posts to compare your likes with; sync or scrape a feed first")
        model = str(cfg["embed_model"] or "")
        use_dense = bool(cfg["use_embeddings"]) and bool(model) and (embed is not None or embed_available(model))
        dense = None
        if use_dense:
            log(f"Embedding {len(posts)} posts with {model} (cached after the first time)...")
            try:
                dense = embeddings(db, posts, model, **({"embed": embed} if embed else {}))
            except (OSError, KeyError, ValueError) as error:
                log(f"Embeddings unavailable ({error}); using words only.")
                dense, use_dense = None, False
        X = Sparse([_row(p.tokens) for p in posts])

        train_idx, test_idx = time_split(posts, y, float(cfg["holdout_fraction"]))
        metrics: dict[str, Any] = {"positives": n_pos, "negatives": int(len(y) - n_pos),
                                   "uses_extras": uses_extras, "extras_waiting": waiting,
                                   "embed_model": model if use_dense else None,
                                   "by_source": {s: int(sum(1 for p, l in zip(posts, y) if l and p.source == s))
                                                 for s in likes.SOURCES}}
        metrics["sources"] = [s for s, n in metrics["by_source"].items() if n]
        # One per-source shift for the check and the saved model. It uses your recent feed (two numbers,
        # not individual answers): the held-back likes reach back further than the stored feed does.
        offsets = source_offsets(db, posts, y)
        metrics["source_offset"] = offsets
        if len(test_idx) and y[train_idx].min() == 0 and y[train_idx].max() == 1:
            held = fit(X.take(train_idx), y[train_idx], weights[train_idx],
                       dense[train_idx] if dense is not None else None)
            scores = predict(held, X.take(test_idx), dense[test_idx] if dense is not None else None)
            metrics["auc_without_source_adjust"] = auc(y[test_idx], scores)
            scores = _shift(scores, [posts[int(i)] for i in test_idx], offsets)
            yt = y[test_idx]
            base = float(yt.mean())
            p_n = precision_at(yt, scores, max(int(yt.sum()), 1))
            metrics.update({
                "holdout_posts": int(len(yt)), "holdout_likes": int(yt.sum()), "base_rate": base,
                "auc": auc(yt, scores), "precision_at_likes": p_n,
                **top_hits(yt, scores, int(cfg.get("eval_top", 50))),
                "holdout_by_source": {
                    source: {"likes": int(yt[mask].sum()), "posts": int(mask.sum()), "auc": auc(yt[mask], scores[mask])}
                    for source in likes.SOURCES
                    if (mask := np.array([posts[int(i)].source == source for i in test_idx])).any()
                },
            })
        log("Training on everything...")
        params = fit(X, y, weights, dense)
        names: dict[str, str] = {}
        for post in posts:
            for token in post.tokens:
                names.setdefault(str(_slot(token)), token)
        trained_at = medallion.utc_now()
        metrics["trained_at"] = trained_at
        db.execute("DELETE FROM taste_models")
        db.execute(
            "INSERT INTO taste_models(trained_at, positives, negatives, embed_model, metrics, params) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (trained_at, n_pos, int(len(y) - n_pos), model if use_dense else None, json.dumps(metrics),
             _pack(params, {"names": _top_names(params["w"], names)})),
        )
        db.commit()
    return metrics


def _top_names(w: np.ndarray, names: dict[str, str], keep: int = 4000) -> dict[str, str]:
    """Readable names for the most influential slots (enough to explain scores)."""
    slots = [int(s) for s in names]
    slots.sort(key=lambda s: -abs(w[s]))
    return {str(s): names[str(s)] for s in slots[:keep]}


def load(db) -> tuple[dict[str, Any], dict[str, Any]] | None:
    ensure_schema(db)
    row = db.execute("SELECT metrics, params, embed_model FROM taste_models ORDER BY id DESC LIMIT 1").fetchone()
    if row is None:
        return None
    params = _unpack(row[1])
    params["embed_model"] = row[2]
    metrics = json.loads(row[0])
    params["source_offset"] = metrics.get("source_offset") or {}  # older models: no shift
    params["uses_extras"] = bool(metrics.get("uses_extras"))  # score the way the model was trained
    return metrics, params


def load_metrics(path: Path) -> dict[str, Any] | None:
    """The saved model's metrics, or None before the first training."""
    with closing(medallion.connect(path)) as db:
        loaded = load(db)
    return loaded[0] if loaded else None


def status(path: Path) -> dict[str, Any]:
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        loaded = load(db)
        return {
            "likes": likes.counts(db),
            "collections": {s: likes.last_collection(db, s) for s in likes.SOURCES},
            "metrics": loaded[0] if loaded else None,
        }


def needs_training(path: Path, *, max_age_hours: float = 24, now: datetime | None = None) -> bool:
    """True when likes or feedback changed since the last model, or the model is old."""
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        row = db.execute("SELECT trained_at, positives FROM taste_models ORDER BY id DESC LIMIT 1").fetchone()
        if row is None:
            return True
        newest = db.execute("SELECT MAX(at) FROM taste_feedback").fetchone()[0] or ""
        newest_like = db.execute("SELECT MAX(collected_at) FROM liked_posts").fetchone()[0] or ""
        images.ensure_schema(db)
        newest_image = db.execute(
            "SELECT MAX(described_at) FROM image_captions WHERE caption IS NOT NULL").fetchone()[0] or ""
    trained = datetime.fromisoformat(row[0])
    moment = now or datetime.now(timezone.utc)
    newest_change = max(newest, newest_like, newest_image if settings.taste().get("use_images", True) else "")
    return newest_change >= row[0] or moment - trained > timedelta(hours=max_age_hours)


# ------------------------------------------------------------------ suggestions


def _overlap(a: set[str], b: set[str]) -> float:
    return len(a & b) / math.sqrt(len(a) * len(b)) if a and b else 0.0


def _reasons(post: Post, params: dict[str, Any], limit: int = 3) -> list[str]:
    contributions: dict[str, float] = {}
    text = [t for t in post.tokens if t.startswith(TEXT_WEIGHT_TOKENS)]
    text_value = 1.0 / math.sqrt(len(text)) if text else 0.0
    for token in post.tokens:
        value = text_value if token.startswith(TEXT_WEIGHT_TOKENS) else 1.0
        contributions[token] = contributions.get(token, 0.0) + value * params["w"][_slot(token)]
    best = sorted((c, t) for t, c in contributions.items() if c > 0.05)[::-1][:limit]
    return [_label(t) for _, t in best]


def _label(token: str) -> str:
    kind, _, rest = token.partition(":")
    if kind == "a":
        source, _, author = rest.partition(":")
        return {"x": f"@{author}", "stocktwits": f"{author} (Stocktwits)"}.get(source, author)
    return {
        "$": f"${rest}", "w": f"“{rest}”", "b": f"“{rest.replace('_', ' ')}”", "sent": f"{rest} posts",
        "shape": {"levels": "price levels", "percent": "percent moves", "link": "links",
                  "many_tickers": "many tickers"}.get(rest, rest),
        "len": f"{rest} posts", "src": "X" if rest == "x" else "Stocktwits",
    }.get(kind, token)


def _diverse(posts: Sequence[Post], ranked: np.ndarray, top: int, per_author: int = 2) -> list[int]:
    """The best `top`, at most `per_author` from one author (filled from the rest if too few)."""
    picked, overflow, seen = [], [], {}
    for i in ranked.tolist():
        who = (posts[i].source, posts[i].author.lower())
        if seen.get(who, 0) < per_author:
            seen[who] = seen.get(who, 0) + 1
            picked.append(i)
        else:
            overflow.append(i)
        if len(picked) >= top:
            return picked
    return picked + overflow[: top - len(picked)]


def _score(db, params: dict[str, Any], posts: Sequence[Post],
           embed: Callable[[str, list[str]], list[list[float]]] | None = None) -> tuple[np.ndarray, dict[str, Any]]:
    """Would-like probabilities for posts; without the embedding model (Ollama down) words alone count."""
    attach_images(db, posts, use=params.get("uses_extras", False))
    for post in posts:
        post.tokens = tokens(post)
    dense = None
    if params.get("embed_model") and params["v"].size:
        try:
            dense = embeddings(db, posts, params["embed_model"], **({"embed": embed} if embed else {}))
        except (OSError, KeyError, ValueError):
            dense = None
    if dense is None and params["v"].size:
        params = {**params, "v": np.zeros(0)}
    scores = predict(params, Sparse([_row(p.tokens) for p in posts]), dense)
    return _shift(scores, posts, params.get("source_offset")), params


def posts_by_keys(db, keys: Sequence[tuple[str, str]]) -> list[Post]:
    """Stored posts by (source, id): feed tables first, then your liked posts."""
    found: dict[tuple[str, str], Post] = {}
    x_ids = [k[1] for k in keys if k[0] == "x"]
    st_ids = [int(k[1]) for k in keys if k[0] == "stocktwits" and str(k[1]).isdigit()]
    for start in range(0, len(x_ids), 500):
        chunk = x_ids[start:start + 500]
        for tid, author, text, url, posted, scraped in db.execute(
                f"SELECT tweet_id, author, text, url, posted_at, scraped_at FROM bronze_tweets "
                f"WHERE tweet_id IN ({','.join('?' * len(chunk))})", chunk):
            found[("x", tid)] = Post("x", tid, author.lstrip("@"), text, url, likes.iso_utc(posted or scraped))
    has_st = db.execute("SELECT name FROM sqlite_master WHERE name = 'st_messages'").fetchone()
    for start in range(0, len(st_ids) if has_st else 0, 500):
        chunk = st_ids[start:start + 500]
        for mid, user, body, url, created, symbols, sentiment in db.execute(
                f"SELECT message_id, username, body, url, created_at, symbols, sentiment FROM st_messages "
                f"WHERE message_id IN ({','.join('?' * len(chunk))})", chunk):
            found[("stocktwits", str(mid))] = Post("stocktwits", str(mid), user, body, url, likes.iso_utc(created),
                                                   tuple(json.loads(symbols or "[]")), sentiment)
    for post in liked(db):
        found.setdefault((post.source, post.post_id), post)
    return [found[(s, str(i))] for s, i in keys if (s, str(i)) in found]


def score_keys(path: Path, keys: Sequence[tuple[str, str]], *,
               embed: Callable[[str, list[str]], list[list[float]]] | None = None) -> dict[tuple[str, str], float]:
    """Taste score (0-1) for each stored post; posts from a source you have no likes on get none."""
    keys = [(s, str(i)) for s, i in keys]
    if not keys:
        return {}
    with closing(medallion.connect(path)) as db:
        loaded = load(db)
        if loaded is None:
            return {}
        metrics, params = loaded
        trained = set(metrics.get("sources") or likes.SOURCES)
        posts = [p for p in posts_by_keys(db, keys) if p.source in trained and p.text.strip()]
        if not posts:
            return {}
        scores, _ = _score(db, params, posts, embed)
    return {(p.source, p.post_id): float(score) for p, score in zip(posts, scores)}


def window_posts(db, sources: Sequence[str], bounds: dict[str, tuple[str, str]], *,
                 limit: int | None = None) -> list[Post]:
    """Feed posts whose market date falls in each source's (start, end) window; newest `limit` per source."""
    keys: list[tuple[str, str]] = []
    cap = f" LIMIT {int(limit)}" if limit else ""
    if "x" in sources and "x" in bounds:
        keys += [("x", r[0]) for r in db.execute(
            "SELECT tweet_id FROM bronze_tweets WHERE market_date BETWEEN ? AND ? "
            f"ORDER BY COALESCE(posted_at, scraped_at) DESC{cap}", bounds["x"])]
    if "stocktwits" in sources and "stocktwits" in bounds and db.execute(
            "SELECT name FROM sqlite_master WHERE name = 'st_messages'").fetchone():
        keys += [("stocktwits", str(r[0])) for r in db.execute(
            f"SELECT message_id FROM st_messages WHERE market_date BETWEEN ? AND ? ORDER BY created_at DESC{cap}",
            bounds["stocktwits"])]
    return posts_by_keys(db, keys)


def _candidates(
    db, metrics: dict[str, Any], liked_posts: Sequence[Post], *, source: str | None, days: int | None,
    now: datetime | None,
) -> list[Post]:
    """Feed posts in the window from trained sources, not liked, dismissed or hidden by ticker."""
    window = int(days or settings.taste()["lookback_days"])
    since = ((now or datetime.now(timezone.utc)) - timedelta(days=window)).isoformat(timespec="seconds")
    skip = {p.key for p in liked_posts} | set(feedback(db))
    ensure_schema(db)
    hidden = {t for (t,) in db.execute("SELECT ticker FROM taste_hidden_tickers")}
    trained = metrics.get("sources") or list(likes.SOURCES)
    wanted = [s for s in trained if source in (None, s)]
    # SQL compares the stored text form; X stores ...000Z, Stocktwits ...Z, both sort as ISO.
    return [p for p in _feed_posts(db, since=since[:19], sources=wanted)
            if p.key not in skip and p.text.strip() and (p.posted_at or "") >= since
            and not (hidden and post_tickers(p) & hidden)]


def window_tickers(
    path: Path, *, source: str | None = None, days: int | None = None, now: datetime | None = None,
) -> list[str]:
    """Tickers in the posts For you could suggest right now, most mentioned first."""
    with closing(medallion.connect(path)) as db:
        loaded = load(db)
        if loaded is None:
            return []
        counts: dict[str, int] = {}
        for post in _candidates(db, loaded[0], liked(db), source=source, days=days, now=now):
            for ticker in post_tickers(post):
                counts[ticker] = counts.get(ticker, 0) + 1
    return sorted(counts, key=lambda t: (-counts[t], t))


def cached_rerank(db, posts: Sequence[Post]) -> dict[str, tuple[float, str, bool]]:
    """Gemini's cached Stage-2 verdicts (`taste_rerank`) for these posts: key -> (score, reason, keep). Best-effort."""
    found: dict[str, tuple[float, str, bool]] = {}
    by_source: dict[str, list[str]] = {}
    for post in posts:
        by_source.setdefault(post.source, []).append(post.post_id)
    try:
        for source, ids in by_source.items():
            for start in range(0, len(ids), 500):
                chunk = ids[start:start + 500]
                for post_id, score, reason, keep in db.execute(
                        f"SELECT post_id, score, reason, keep FROM taste_rerank_cache "
                        f"WHERE source = ? AND post_id IN ({','.join('?' * len(chunk))})", (source, *chunk)):
                    found[f"{source}:{post_id}"] = (float(score), str(reason or ""), bool(keep))
    except Exception:  # noqa: BLE001 - no cache table yet (never reranked) or a busy database: words alone count
        return {}
    return found


def _style_hits(path: Path, posts: Sequence[Post], boost: float) -> dict[tuple[str, str], tuple[str, int]]:
    """{post key: (ticker, style score)} for posts naming a liquid stock whose style score clears
    `[style] min_score`. Posts with no ticker are never touched (general market posts keep their place,
    the boost is small and only ever added). Empty when the style model is off, untrained or failing."""
    style_cfg = settings.style()
    if boost <= 0 or not style_cfg.get("enabled", True):
        return {}
    try:
        from trade_ideas.edge import style_model

        wanted = {t for p in posts for t in post_tickers(p)} - set(style_model.NOT_STOCKS)
        if not wanted:
            return {}
        scored = style_model.score(path, sorted(wanted))
    except Exception:  # noqa: BLE001 - For you never breaks over the style model
        return {}
    good = {r.symbol: int(round(r.style_score * 100)) for r in scored.itertuples()
            if r.liquid and r.style_score * 100 >= float(style_cfg["min_score"])}
    hits = {}
    for post in posts:
        matches = [(good[t], t) for t in post_tickers(post) if t in good]
        if matches:
            score, ticker = max(matches)
            hits[post.key] = (ticker, score)
    return hits


def suggestions(
    path: Path, *, source: str | None = None, days: int | None = None, top: int | None = None,
    only: Iterable[str] | None = None,
    embed: Callable[[str, list[str]], list[list[float]]] | None = None, now: datetime | None = None,
    apply_rerank: bool = True,
) -> list[dict[str, Any]]:
    """Recent feed posts you haven't liked or dismissed, best match first, with the reasons.

    `only` keeps posts that mention at least one of those tickers. Like hidden tickers, it is applied
    before the best `top` are picked, so the list stays full.

    With `apply_rerank` (and `[taste] rerank` on), posts Gemini already scored (`taste_rerank`) get the
    blended score, like YouTube for you, before the per-author cap picks the list.
    """
    cfg = settings.taste()
    use_rerank = apply_rerank and bool(cfg.get("rerank", True))
    wanted_tickers = {t for t in map(_clean_ticker, only or ()) if t}
    with closing(medallion.connect(path)) as db:
        loaded = load(db)
        if loaded is None:
            return []
        _metrics, params = loaded
        liked_posts = liked(db)
        candidates = _candidates(db, _metrics, liked_posts, source=source, days=days, now=now)
        if wanted_tickers:
            candidates = [p for p in candidates if post_tickers(p) & wanted_tickers]
        if not candidates:
            return []
        scores, params = _score(db, params, candidates, embed)
        reranked = cached_rerank(db, candidates) if use_rerank else {}
        if reranked:
            scores = scores.astype(float).copy()
            for i, post in enumerate(candidates):
                if post.key in reranked:
                    llm_score, _reason, keep = reranked[post.key]
                    scores[i] = gemini_rerank.blend(float(scores[i]), llm_score, keep)
        style_hits = _style_hits(path, candidates, float(cfg.get("style_boost", 0.0)))
        if style_hits:
            scores = scores.astype(float).copy()
            boost = float(cfg["style_boost"])
            for i, post in enumerate(candidates):
                if post.key in style_hits:
                    scores[i] = min(1.0, float(scores[i]) + boost)
        order = _diverse(candidates, np.argsort(-scores, kind="mergesort"), int(top or cfg["top_n"]),
                         per_author=int(cfg["per_author"]))
        for post in liked_posts:
            post.tokens = tokens(post)
        liked_words = [(p, {t for t in p.tokens if t.startswith(("w:", "$:"))}) for p in liked_posts]
        out = []
        for i in order:
            post = candidates[int(i)]
            words = {t for t in post.tokens if t.startswith(("w:", "$:"))}
            nearest = max(liked_words, key=lambda pair: _overlap(words, pair[1]), default=(None, set()))
            similar = nearest[0] if nearest[0] is not None and _overlap(words, nearest[1]) > 0.15 else None
            out.append({
                "source": post.source, "post_id": post.post_id, "author": post.author, "text": post.text,
                "url": post.url, "posted_at": post.posted_at, "score": float(scores[int(i)]),
                "tickers": sorted(post_tickers(post)), "reasons": _reasons(post, params),
                "because": None if similar is None else {
                    "author": similar.author, "text": similar.text, "url": similar.url, "source": similar.source},
            })
            if post.key in style_hits:
                out[-1]["style_match"] = style_hits[post.key]
            if post.key in reranked:
                out[-1]["reranked"] = True
                out[-1]["rerank_reason"] = reranked[post.key][1]
        return out


def profile(path: Path, limit: int = 12) -> dict[str, list[tuple[str, float]]]:
    """What the model learned: the strongest likes and dislikes, by kind (authors, tickers, words)."""
    with closing(medallion.connect(path)) as db:
        loaded = load(db)
    if loaded is None:
        return {}
    params = loaded[1]
    groups: dict[str, list[tuple[str, float]]] = {"authors": [], "tickers": [], "words": [], "style": []}
    for slot, token in params["names"].items():
        weight = float(params["w"][int(slot)])
        kind = token.split(":", 1)[0]
        group = {"a": "authors", "$": "tickers", "w": "words", "b": "words"}.get(kind, "style")
        groups[group].append((_label(token), weight))
    return {name: sorted(items, key=lambda item: -item[1])[:limit] for name, items in groups.items()}


def _feed_post(db, source: str, post_id: str) -> tuple | None:
    """(author, text, url, posted_at) of a feed post, from the X or Stocktwits feed tables."""
    table = "bronze_tweets" if source == "x" else "st_messages"
    if not db.execute("SELECT name FROM sqlite_master WHERE name = ?", (table,)).fetchone():
        return None
    if source == "x":
        return db.execute("SELECT author, text, url, posted_at FROM bronze_tweets WHERE tweet_id = ?",
                          (post_id,)).fetchone()
    return db.execute("SELECT username, body, url, created_at FROM st_messages WHERE CAST(message_id AS TEXT) = ?",
                      (post_id,)).fetchone()


def marked(path: Path, verdict: str, *, limit: int = 50) -> list[dict[str, Any]]:
    """Your likes ('liked', newest first: collected from X / Stocktwits or 👍 here) or the posts you 👎 ('dismiss')."""
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        if verdict == "liked":
            rows = db.execute("SELECT source, post_id, author, text, url, posted_at, origin, collected_at "
                              "FROM liked_posts ORDER BY collected_at DESC, posted_at DESC LIMIT ?", (limit,)).fetchall()
            return [{"source": s, "post_id": p, "author": a, "text": t, "url": u, "posted_at": when,
                     "origin": o, "marked_at": at} for s, p, a, t, u, when, o, at in rows]
        out = []
        for source, post_id, at in db.execute("SELECT source, post_id, at FROM taste_feedback WHERE verdict = ? "
                                              "ORDER BY at DESC LIMIT ?", (verdict, limit)).fetchall():
            author, text, url, when = _feed_post(db, source, post_id) or ("", "(post no longer stored)", "", None)
            out.append({"source": source, "post_id": post_id, "author": author, "text": text, "url": url,
                        "posted_at": when, "origin": verdict, "marked_at": at})
        return out


def unmark(path: Path, source: str, post_id: str) -> None:
    """Undo a 👍 or 👎 made here: the post can be suggested again. Likes collected from X / Stocktwits stay."""
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        db.execute("DELETE FROM taste_feedback WHERE source = ? AND post_id = ?", (source, str(post_id)))
        db.execute("DELETE FROM liked_posts WHERE source = ? AND post_id = ? AND origin = 'marked'",
                   (source, str(post_id)))
        db.commit()


def mark(path: Path, post: dict[str, Any], verdict: str) -> None:
    """Record your verdict on a suggestion: 'liked' stores it as a like now; 'dismiss' as not for you."""
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        if verdict == "liked":
            likes.save(db, [likes.LikedPost(post["source"], str(post["post_id"]), post["author"], post["text"],
                                            post["url"], post.get("posted_at"))], origin="marked")
        else:
            db.execute("INSERT OR REPLACE INTO taste_feedback(source, post_id, verdict, at) VALUES (?, ?, ?, ?)",
                       (post["source"], str(post["post_id"]), verdict, medallion.utc_now()))
            db.commit()
