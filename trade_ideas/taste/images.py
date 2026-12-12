"""Words for the pictures in posts, so the taste model can learn from charts, not just captions.

A post whose value is a chart ("Nasdaq 100: 2026 vs 2018 analog") with a one-line caption looks
almost empty to a text model. Each image is described once by a local Ollama vision model
(``[taste] vision_model``, e.g. ``qwen2.5vl:3b``) and the description, plus any alt text the author
wrote, is read by taste.py alongside the post's text. Nothing leaves this PC except the image
download itself, from the post's own image host.

Where images come from
    X: the scraper and the likes collector store each post's photo links and alt text in
    ``post_images`` (X keeps only text in bronze_tweets).
    Stocktwits: ``st_messages.image_url``, plus ``post_images`` for liked posts outside your feed.

Descriptions are cached per image in ``image_captions``; a failed image is not retried.

Fairness: the model must not learn "has a picture, so liked". X posts stored before image capture
began have no image links while your liked posts get theirs from the likes page, so X image text
only counts for posts made on or after the first image the scraper captured. Stocktwits stored
image links all along, so all its posts count.
"""

from __future__ import annotations

import base64
import io
import json
import os
import urllib.request
from typing import Any, Callable, Iterable, Protocol, Sequence
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from trade_ideas.core import medallion

_SCHEMA = """
CREATE TABLE IF NOT EXISTS post_images (
    source     TEXT NOT NULL,
    post_id    TEXT NOT NULL,
    image_url  TEXT NOT NULL,
    alt        TEXT,
    origin      TEXT NOT NULL DEFAULT 'feed',   -- feed (scraper) or likes (likes collector)
    captured_at TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (source, post_id, image_url)
);
CREATE TABLE IF NOT EXISTS image_captions (
    image_url    TEXT PRIMARY KEY,
    model        TEXT NOT NULL,
    caption      TEXT,
    error        TEXT,
    described_at TEXT NOT NULL
);
"""

PROMPT = (
    "This image is attached to a post on a stock trading feed. Describe it in two to four plain "
    "sentences for search: what kind of image it is (price chart, comparison chart, table, "
    "screenshot, meme, photo), which market, index or tickers it covers, the timeframe, any title "
    "or key text, and what it shows or argues. No preamble, no advice."
)
MAX_SIDE = 1024  # longest side sent to the model; charts stay legible and inference stays quick
MAX_BYTES = 8_000_000
# X's own "this is an image" filler alt text carries no information.
_EMPTY_ALT = {"", "image", "photo", "picture"}


class _HasImageText(Protocol):
    source: str
    post_id: str
    image_text: str


def ensure_schema(db) -> None:
    db.executescript(_SCHEMA)


def x_image_url(src: str) -> str:
    """An X photo link at the "medium" size (the timeline shows "small"; a chart needs more pixels)."""
    parts = urlsplit(src)
    if parts.hostname != "pbs.twimg.com" or not parts.path.startswith("/media/"):
        return src
    query = dict(parse_qsl(parts.query))
    query["name"] = "medium"
    return urlunsplit(parts._replace(query=urlencode(query)))


def save(db, source: str, post_id: str, images: Iterable[tuple[str, str | None]], *,
         origin: str = "feed", now: str | None = None) -> int:
    """Remember a post's image links and alt text; returns how many were new."""
    ensure_schema(db)
    before = db.total_changes
    stamp = now or medallion.utc_now()
    db.executemany(
        "INSERT OR IGNORE INTO post_images(source, post_id, image_url, alt, origin, captured_at) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        [(source, str(post_id), url, (alt or "").strip() or None, origin, stamp) for url, alt in images if url],
    )
    db.commit()
    return db.total_changes - before


def for_posts(db, keys: Sequence[tuple[str, str]]) -> dict[tuple[str, str], list[tuple[str, str | None]]]:
    """Image links (with alt text) per (source, post_id)."""
    ensure_schema(db)
    found: dict[tuple[str, str], list[tuple[str, str | None]]] = {}
    wanted = {(s, str(p)) for s, p in keys}
    by_source: dict[str, list[str]] = {}
    for source, post_id in wanted:
        by_source.setdefault(source, []).append(post_id)
    for source, ids in by_source.items():
        for start in range(0, len(ids), 500):
            chunk = ids[start:start + 500]
            marks = ",".join("?" * len(chunk))
            for post_id, url, alt in db.execute(
                    f"SELECT post_id, image_url, alt FROM post_images WHERE source = ? AND post_id IN ({marks}) "
                    "ORDER BY rowid", (source, *chunk)):
                found.setdefault((source, post_id), []).append((url, alt))
            if source == "stocktwits" and db.execute(
                    "SELECT name FROM sqlite_master WHERE name = 'st_messages'").fetchone():
                numeric = [int(i) for i in chunk if i.isdigit()]
                if numeric:
                    for mid, url in db.execute(
                            f"SELECT message_id, image_url FROM st_messages WHERE image_url IS NOT NULL "
                            f"AND image_url <> '' AND message_id IN ({','.join('?' * len(numeric))})", numeric):
                        have = found.setdefault(("stocktwits", str(mid)), [])
                        if all(url != u for u, _ in have):
                            have.append((url, None))
    return found


def captions(db, urls: Iterable[str]) -> dict[str, str]:
    """Stored descriptions by image link (failed images are left out)."""
    ensure_schema(db)
    urls = list(dict.fromkeys(urls))
    out: dict[str, str] = {}
    for start in range(0, len(urls), 500):
        chunk = urls[start:start + 500]
        out.update(db.execute(
            f"SELECT image_url, caption FROM image_captions WHERE caption IS NOT NULL "
            f"AND image_url IN ({','.join('?' * len(chunk))})", chunk).fetchall())
    return out


def x_since(db) -> str | None:
    """When the X scraper captured its first image: X posts from before then have no image links."""
    ensure_schema(db)
    return db.execute("SELECT MIN(captured_at) FROM post_images WHERE source = 'x' AND origin = 'feed'").fetchone()[0]


def eligible(db, posts: Sequence[Any]) -> list[Any]:
    """Posts whose images were captured the same way whether you liked them or not (see the module doc)."""
    since = x_since(db)
    return [p for p in posts if p.source != "x" or (since is not None and (p.posted_at or "") >= since)]


def attach(db, posts: Sequence[_HasImageText]) -> None:
    """Set each eligible post's `image_text` from its images' alt text and stored descriptions."""
    for post in posts:
        post.image_text = ""
    posts = eligible(db, posts)
    images = for_posts(db, [(p.source, p.post_id) for p in posts])
    described = captions(db, [url for found in images.values() for url, _ in found])
    for post in posts:
        parts = []
        for url, alt in images.get((post.source, post.post_id), []):
            if alt and alt.strip().lower() not in _EMPTY_ALT:
                parts.append(alt.strip())
            if url in described:
                parts.append(described[url])
        post.image_text = " ".join(parts)


def pending(db, keys: Sequence[tuple[str, str]]) -> list[str]:
    """Image links of these posts that have no description yet (in the order given)."""
    images = for_posts(db, keys)
    urls = list(dict.fromkeys(url for key in keys for url, _ in images.get((key[0], str(key[1])), [])))
    done: set[str] = set()
    for start in range(0, len(urls), 500):
        chunk = urls[start:start + 500]
        done.update(u for (u,) in db.execute(
            f"SELECT image_url FROM image_captions WHERE image_url IN ({','.join('?' * len(chunk))})", chunk))
    return [u for u in urls if u not in done]


# ------------------------------------------------------------------ the vision model


def _ollama_root() -> str:
    parts = urlsplit(os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"))
    return f"{parts.scheme}://{parts.netloc}"


def fetch(url: str, *, opener: Callable[..., Any] = urllib.request.urlopen) -> bytes:
    """Download an image and return it as a PNG no larger than MAX_SIDE (WebP etc. converted)."""
    from PIL import Image

    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with opener(request, timeout=20) as response:
        raw = response.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("image larger than 8 MB")
    with Image.open(io.BytesIO(raw)) as image:
        image.seek(0)  # first frame of a GIF
        picture = image.convert("RGB")
    picture.thumbnail((MAX_SIDE, MAX_SIDE))
    out = io.BytesIO()
    picture.save(out, format="PNG")
    return out.getvalue()


def ask(model: str, png: bytes, *, opener: Callable[..., Any] = urllib.request.urlopen) -> str:
    """One description from the local Ollama vision model."""
    body = json.dumps({
        "model": model, "stream": False,
        "messages": [{"role": "user", "content": PROMPT, "images": [base64.b64encode(png).decode("ascii")]}],
        "options": {"temperature": 0, "num_predict": 220},
    }).encode("utf-8")
    request = urllib.request.Request(f"{_ollama_root()}/api/chat", data=body,
                                     headers={"Content-Type": "application/json"})
    with opener(request, timeout=300) as response:
        text = (json.loads(response.read()).get("message") or {}).get("content") or ""
    text = " ".join(text.split())
    if not text:
        raise ValueError("the vision model returned no text")
    return text[:1200]


def _permanent(error: Exception) -> bool:
    """A broken image (gone, not an image, too big), as opposed to a hiccup worth retrying later."""
    import urllib.error

    from PIL import UnidentifiedImageError

    if isinstance(error, urllib.error.HTTPError):
        return error.code in (400, 401, 403, 404, 410)
    return isinstance(error, (UnidentifiedImageError, ValueError))


def describe(
    db, urls: Sequence[str], model: str, *,
    fetcher: Callable[[str], bytes] = fetch,
    asker: Callable[[str, bytes], str] = ask,
    log: Callable[[str], None] = lambda _m: None,
    max_hiccups: int = 5,
) -> tuple[int, int]:
    """Describe and store each image; returns (described, failed).

    Broken images are stored as failed and never retried. Temporary trouble (a timeout, Ollama busy
    or erroring) stores nothing, so the image is tried again next run; after `max_hiccups` in a row
    it stops with RuntimeError instead of burning through the queue."""
    ensure_schema(db)
    done = failed = hiccups = 0
    for index, url in enumerate(urls, start=1):
        caption = problem = None
        temporary = False
        try:
            png = fetcher(url)
        except Exception as error:  # noqa: BLE001 - sorted into broken vs temporary
            temporary = not _permanent(error)
            problem = f"download: {error}"[:300]
        else:
            try:
                caption = asker(model, png)
            except ValueError as error:  # the model answered, but with nothing usable
                problem = f"model: {error}"[:300]
            except OSError as error:  # refused, timed out, HTTP 500 from Ollama: try again later
                temporary = True
                problem = f"model: {error}"[:300]
        if temporary:
            failed += 1
            hiccups += 1
            if hiccups >= max_hiccups:
                raise RuntimeError(f"stopped after {hiccups} temporary errors in a row; last: {problem}")
            continue
        hiccups = 0
        db.execute(
            "INSERT OR REPLACE INTO image_captions(image_url, model, caption, error, described_at) VALUES (?, ?, ?, ?, ?)",
            (url, model, caption, problem, medallion.utc_now()),
        )
        db.commit()
        if caption is None:
            failed += 1
        else:
            done += 1
        if index % 25 == 0:
            log(f"Described {index}/{len(urls)} images...")
    return done, failed
