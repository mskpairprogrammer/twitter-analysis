"""Fill in images, quoted posts and link previews for X posts stored before the scraper kept them.

    python -m trade_ideas.taste.x_backfill              # your liked X posts, then the X posts For you trains on
    python -m trade_ideas.taste.x_backfill --limit 200

Uses X's public embed service (``cdn.syndication.twimg.com/tweet-result``, what websites use to show
an embedded post): no sign-in, one request per post, paced. It is unofficial and X can change or
rate-limit it; on repeated errors the run stops and the rest waits for the next one.

Each post tried is recorded in ``x_backfill`` (ok, gone, error). Posts filled in this way count for
image and quote features just like posts the scraper captured (images.eligible), so liked and unliked
X posts are treated alike. "gone" (deleted or protected posts) also counts: they have nothing to add.
"""

from __future__ import annotations

import argparse
import math
import random
import time
from contextlib import closing
from pathlib import Path
from typing import Any, Callable, Sequence

import requests

from trade_ideas.core import medallion
from trade_ideas.core import settings
from trade_ideas.taste import images

URL = "https://cdn.syndication.twimg.com/tweet-result"
_DIGITS = "0123456789abcdefghijklmnopqrstuvwxyz"


def token(post_id: str) -> str:
    """The embed service's token for a post: (id / 1e15 * pi) in base 36, zeros and point dropped."""
    value = int(post_id) / 1e15 * math.pi
    whole, fraction = int(value), value - int(value)
    head = ""
    while whole:
        head = _DIGITS[whole % 36] + head
        whole //= 36
    tail = ""
    for _ in range(10):
        fraction *= 36
        digit = int(fraction)
        tail += _DIGITS[digit]
        fraction -= digit
    return ((head or "0") + tail).replace("0", "")


def fetch(post_id: str) -> dict[str, Any] | None:
    """The embed JSON for a post, or None if it is deleted, protected or unavailable (404)."""
    response = requests.get(URL, params={"id": post_id, "token": token(post_id), "lang": "en"}, timeout=20,
                            headers={"User-Agent": "Mozilla/5.0"})
    if response.status_code == 404:
        return None
    response.raise_for_status()
    payload = response.json()
    return None if payload.get("__typename") == "TweetTombstone" or not payload.get("id_str") else payload


def parse(payload: dict[str, Any]) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """(images as (link, alt text), context as [("quote", text), ("card", text)]) from embed JSON."""
    pictures = []
    for media in payload.get("mediaDetails") or []:
        link = media.get("media_url_https") or ""
        if media.get("type") == "photo" and link.startswith("https://pbs.twimg.com/media/"):
            base, _, ext = link.rpartition(".")
            pictures.append((images.x_image_url(f"{base}?format={ext}&name=small"), media.get("ext_alt_text") or ""))
    context = []
    quoted = payload.get("quoted_tweet") or {}
    if quoted.get("text"):
        context.append(("quote", quoted["text"]))
    values = (payload.get("card") or {}).get("binding_values") or {}
    title = (values.get("title") or {}).get("string_value") or ""
    domain = (values.get("vanity_url") or values.get("domain") or {}).get("string_value") or ""
    if title:
        context.append(("card", f"{domain} {title}".strip()))
    return pictures, context


def targets(db) -> list[str]:
    """X posts For you learns from or suggests that have no details yet: liked ones first, newest first."""
    from trade_ideas.taste import taste  # late: taste imports images, which this module also uses

    cfg = settings.taste()
    posts, y, _ = taste.training_set(db, int(cfg["max_negatives"]))
    since = images.x_since(db) or "9999"
    done = {i for (i,) in db.execute("SELECT post_id FROM x_backfill WHERE status IN ('ok', 'gone')")}
    liked = [p for p, label in zip(posts, y) if label and p.source == "x"]
    rest = sorted((p for p, label in zip(posts, y) if not label and p.source == "x"),
                  key=lambda p: p.posted_at or "", reverse=True)
    ordered = [p.post_id for p in liked + rest if (p.posted_at or "") < since and p.post_id.isdigit()]
    return [i for i in dict.fromkeys(ordered) if i not in done]


def run(path: Path, *, limit: int | None = None, log: Callable[[str], None] = lambda _m: None,
        fetcher: Callable[[str], dict[str, Any] | None] = fetch, pause: Callable[[float], None] = time.sleep,
        ids: Sequence[str] | None = None, max_errors: int = 5) -> dict[str, int]:
    """Fill in up to `limit` posts; returns counts (ok, gone, error, images, quotes, cards, left)."""
    counts = {"ok": 0, "gone": 0, "error": 0, "images": 0, "quotes": 0, "cards": 0}
    with closing(medallion.connect(path)) as db:
        images.ensure_schema(db)
        todo = list(ids) if ids is not None else targets(db)
        batch = todo[:limit] if limit else todo
        log(f"Filling in {len(batch)} of {len(todo)} X posts from the embed service...")
        errors_in_a_row = 0
        for index, post_id in enumerate(batch, start=1):
            try:
                payload = fetcher(post_id)
            except (requests.RequestException, ValueError) as error:
                counts["error"] += 1
                errors_in_a_row += 1
                db.execute("INSERT OR REPLACE INTO x_backfill(post_id, status, fetched_at) VALUES (?, 'error', ?)",
                           (post_id, medallion.utc_now()))
                db.commit()
                if errors_in_a_row >= max_errors:
                    log(f"Stopped after {errors_in_a_row} errors in a row (last: {error}); the rest waits.")
                    break
                pause(10.0)
                continue
            errors_in_a_row = 0
            status = "gone" if payload is None else "ok"
            if payload is not None:
                pictures, context = parse(payload)
                images.save(db, "x", post_id, pictures, origin="backfill")
                images.save_context(db, "x", post_id, context, origin="backfill")
                counts["images"] += len(pictures)
                counts["quotes"] += sum(kind == "quote" for kind, _ in context)
                counts["cards"] += sum(kind == "card" for kind, _ in context)
            counts[status] += 1
            db.execute("INSERT OR REPLACE INTO x_backfill(post_id, status, fetched_at) VALUES (?, ?, ?)",
                       (post_id, status, medallion.utc_now()))
            db.commit()
            if index % 100 == 0:
                log(f"{index}/{len(batch)}: {counts}")
            pause(random.uniform(0.6, 1.2))
        counts["left"] = len(todo) - counts["ok"] - counts["gone"]
    return counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limit", type=int, default=None, help="posts to fill in this run (default: all)")
    args = parser.parse_args(argv)
    print(run(settings.database_path(), limit=args.limit, log=print))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
