"""Feed summary: what the accounts you follow on X, Stocktwits and TradingView are saying, grouped by ticker.

Shown on the Market brief page (the app's front page) under "What your feeds are saying". Built in two steps
and saved, so loading the page never waits on Gemini:

1. **Gather** (no AI, no network): the posts already stored by the X scrape (`bronze_tweets`, with the
   ticker / sentiment / level the classifier found in `silver_tips`) and the Stocktwits following-feed sync
   (`st_messages`, with its classifier's guesses in `st_message_analysis`) and the TradingView ideas read from
   the authors you follow (`tv_ideas`, with their own Long / Short label) from the last `window_hours`.
   When that window holds fewer than `min_posts` posts (overnight, weekends) it widens up to
   `max_window_hours`. Posts that name a ticker go first; at most `max_posts`, newest first.
2. **Write**: ONE Gemini call turns those posts into a one-line mood and up to `max_groups` ticker groups,
   each with a few points naming which accounts said what. Account names the model returns that aren't in
   the posts are dropped, so a point can't be pinned on someone who didn't post.

Cost control: a summary is cached with a hash of the posts it was written from. When the posts haven't
changed, `make` reuses the saved summary and makes no Gemini call. The pipeline's `digest` step writes one at
most every `interval_market_minutes` while the US market is open and every `interval_minutes` otherwise; the
page's button makes one any time. `[digest] enabled = false` turns off both the step and the page section.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Literal

from pydantic import BaseModel, Field

from trade_ideas.core import extractors
from trade_ideas.core import markets
from trade_ideas.core import medallion
from trade_ideas.core import settings

GEMINI_TRIES = 3  # attempts when Gemini is busy, times out or is rate-limited
GEMINI_RETRY_PAUSE_S = 10
PROMPT_VERSION = "2"  # part of the cache key: bump when PROMPT or the post format changes
_LOCK = threading.Lock()
_sleep = time.sleep  # tests replace it
_CASHTAG = re.compile(r"\$([A-Za-z][A-Za-z0-9.]{0,9})\b")
_SCHEMA = """
CREATE TABLE IF NOT EXISTS feed_digests (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    at           TEXT NOT NULL,           -- when it was written (or the attempt failed)
    checked_at   TEXT NOT NULL,           -- last time the posts were checked (a reuse moves this, not `at`)
    status       TEXT NOT NULL,           -- ok | error
    trigger      TEXT NOT NULL,           -- auto | manual
    model        TEXT,
    window_start TEXT,
    window_end   TEXT,
    x_posts      INTEGER,
    st_posts     INTEGER,
    tv_posts     INTEGER,
    inputs_hash  TEXT,
    digest       TEXT,                    -- JSON: Digest (after the author check)
    error        TEXT
);
"""

PROMPT = """You summarize what the accounts one swing trader follows on X, Stocktwits and TradingView posted over
a time window. The input is JSON: `window` (start and end) and `posts`. Each post has `src` (X, Stocktwits or
TradingView; a TradingView post is a published idea, its text the title and description),
`by` (the account handle), `at` (post time), `tickers` (when known), `tag` (bullish / bearish when the post or
a classifier gave one), `level` (an entry or level a classifier pulled out, when any) and `text`.

Write:
- `mood`: one sentence on the overall mood across the posts (risk-on or risk-off, what dominates, any split).
- `groups`: up to {max_groups} groups, the most-discussed first. Put tickers that posters discuss together in
  one group (for example SPY and QQQ, or MRNA and MRK). For each group:
  * `tickers`: the tickers, as written in the posts, without the $.
  * `lean`: bullish | bearish | mixed | neutral, from what the posts say.
  * `points`: 1 to 4 points. Each point has `authors` (the handles exactly as given in `by`, with the @),
    `source` (X, Stocktwits, TradingView, or several when the authors are on more than one) and `text`: what they said, in under 30 words: their view, levels,
    targets, stops, buys or sells, and catalysts like earnings.
Use only what the posts say: no prices, news or levels that aren't in them. Report views as the posters'
("@a is bullish above 600", "@b bought calls"), never as fact or advice. Skip jokes, ads and posts with no
market content. Plain language, no hype, no disclaimers."""


class Point(BaseModel):
    authors: list[str] = Field(default_factory=list)
    source: Literal["X", "Stocktwits", "TradingView", "both", "several"]
    text: str


class Group(BaseModel):
    tickers: list[str] = Field(default_factory=list)
    lean: Literal["bullish", "bearish", "mixed", "neutral"]
    points: list[Point] = Field(default_factory=list)


class Digest(BaseModel):
    mood: str
    groups: list[Group] = Field(default_factory=list)


Ask = Callable[[str, dict[str, Any], int], Digest]


def ensure_schema(db) -> None:
    db.executescript(_SCHEMA)
    columns = {row[1] for row in db.execute("PRAGMA table_info(feed_digests)")}
    if "tv_posts" not in columns:  # saved before TradingView was a source
        db.execute("ALTER TABLE feed_digests ADD COLUMN tv_posts INTEGER")
    db.commit()


# ------------------------------------------------------------------ gather


def _moment(stamp: str | None) -> datetime | None:
    if not stamp:
        return None
    try:
        moment = datetime.fromisoformat(str(stamp).replace("Z", "+00:00"))
    except ValueError:
        return None
    return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)


def _handle(author: object) -> str:
    name = str(author or "").strip().lstrip("@")
    return f"@{name}" if name else ""


def _clip(text: str, limit: int) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= limit else text[: max(limit - 1, 0)].rstrip() + "…"


def _tickers(*sources: object, text: str = "") -> list[str]:
    found: list[str] = []
    for source in sources:
        for item in source if isinstance(source, (list, tuple)) else [source]:
            cleaned = medallion.clean_ticker(str(item)) if item else None
            if cleaned:
                found.append(cleaned)
    found += [t.upper() for t in _CASHTAG.findall(text or "")]
    return list(dict.fromkeys(found))


def _tag(value: object) -> str | None:
    word = str(value or "").strip().lower()
    return word if word in ("bullish", "bearish") else None


def _x_posts(db, since_day: str) -> list[dict[str, Any]]:
    rows = db.execute(
        "SELECT b.tweet_id, b.author, b.text, b.url, b.posted_at, b.scraped_at, s.ticker, s.sentiment, "
        "s.entry_or_level, s.is_trading_tip "
        "FROM bronze_tweets b LEFT JOIN silver_tips s ON s.tweet_id = b.tweet_id "
        "WHERE b.market_date >= ?", (since_day,)).fetchall()
    out = []
    for tweet_id, author, text, url, posted_at, scraped_at, ticker, sentiment, level, is_tip in rows:
        moment = _moment(posted_at) or _moment(scraped_at)
        if moment is None or not _handle(author):
            continue
        tip = bool(is_tip)
        out.append({"key": f"x:{tweet_id}", "src": "X", "by": _handle(author), "moment": moment, "url": url,
                    "tickers": _tickers(ticker if tip else None, text=text), "tag": _tag(sentiment) if tip else None,
                    "level": medallion.clean_text(level) if tip else None, "text": text or ""})
    return out


def _st_posts(db, since_day: str) -> list[dict[str, Any]]:
    from trade_ideas.stocktwits import stocktwits_store

    stocktwits_store.ensure_schema(db)
    rows = db.execute(
        "SELECT m.message_id, m.username, m.body, m.url, m.created_at, m.fetched_at, m.sentiment, m.symbols, "
        "a.inferred_ticker, a.inferred_sentiment "
        "FROM st_messages m LEFT JOIN st_message_analysis a ON a.message_id = m.message_id "
        "WHERE m.market_date >= ?", (since_day,)).fetchall()
    out = []
    for message_id, username, body, url, created_at, fetched_at, sentiment, symbols, inferred, inferred_tag in rows:
        moment = _moment(created_at) or _moment(fetched_at)
        if moment is None or not _handle(username):
            continue
        try:
            listed = json.loads(symbols or "[]")
        except (TypeError, ValueError):
            listed = []
        out.append({"key": f"st:{message_id}", "src": "Stocktwits", "by": _handle(username), "moment": moment,
                    "url": url, "tickers": _tickers(listed, inferred, text=body),
                    "tag": _tag(sentiment) or _tag(inferred_tag), "level": None, "text": body or ""})
    return out


def _tv_posts(db, since_day: str) -> list[dict[str, Any]]:
    from trade_ideas.tradingview import tv_scraper

    tv_scraper.ensure_schema(db)
    rows = db.execute(
        "SELECT id, author, title, text, url, published_at, scraped_at, ticker, direction FROM tv_ideas "
        "WHERE COALESCE(published_at, scraped_at) >= ?", (since_day,)).fetchall()
    out = []
    for idea_id, author, title, text, url, published_at, scraped_at, ticker, direction in rows:
        moment = _moment(published_at) or _moment(scraped_at)
        if moment is None or not _handle(author):
            continue
        words = " — ".join(x for x in (title, text) if x)
        out.append({"key": f"tv:{idea_id}", "src": "TradingView", "by": _handle(author), "moment": moment,
                    "url": url, "tickers": _tickers(ticker, text=words),
                    "tag": {"long": "bullish", "short": "bearish"}.get(str(direction or "")), "level": None,
                    "text": words})
    return out


def gather(path: Path, *, now: datetime | None = None, cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """The posts a summary is written from: {"window": {start, end, hours}, "posts": [...], "x_posts", "st_posts",
    "tv_posts"}.

    Posts are newest first; ones that name a ticker come before ones that don't. Each keeps `key` (source:id)
    for the cache hash and `url` for the page; neither is sent to Gemini."""
    cfg = cfg or settings.digest()
    end = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    widest = max(int(cfg["max_window_hours"]), int(cfg["window_hours"]))
    since_day = (end - timedelta(hours=widest, days=1)).astimezone(medallion.market_tz()).date().isoformat()
    with closing(medallion.connect(path)) as db:
        medallion.init_schema(db)
        everything = _x_posts(db, since_day) + _st_posts(db, since_day) + _tv_posts(db, since_day)
    everything = [p for p in everything if p["moment"] <= end]
    hours = int(cfg["window_hours"])
    chosen: list[dict[str, Any]] = []
    for hours in dict.fromkeys((int(cfg["window_hours"]), widest)):
        start = end - timedelta(hours=hours)
        chosen = [p for p in everything if p["moment"] > start]
        if len(chosen) >= int(cfg["min_posts"]):
            break
    chosen.sort(key=lambda p: (not p["tickers"], -p["moment"].timestamp()))
    chosen = chosen[: int(cfg["max_posts"])]
    chosen.sort(key=lambda p: -p["moment"].timestamp())
    return {
        "window": {"start": (end - timedelta(hours=hours)).isoformat(timespec="seconds"),
                   "end": end.isoformat(timespec="seconds"), "hours": hours},
        "posts": chosen,
        "x_posts": sum(p["src"] == "X" for p in chosen),
        "st_posts": sum(p["src"] == "Stocktwits" for p in chosen),
        "tv_posts": sum(p["src"] == "TradingView" for p in chosen),
    }


def prompt_payload(gathered: dict[str, Any], max_chars: int) -> dict[str, Any]:
    """What Gemini sees: the window and the posts, without ids or links."""
    posts = []
    for post in gathered["posts"]:
        item: dict[str, Any] = {"src": post["src"], "by": post["by"],
                                "at": post["moment"].isoformat(timespec="minutes")}
        if post["tickers"]:
            item["tickers"] = post["tickers"]
        if post["tag"]:
            item["tag"] = post["tag"]
        if post["level"]:
            item["level"] = post["level"]
        item["text"] = _clip(post["text"], max_chars)
        posts.append(item)
    return {"window": {k: gathered["window"][k] for k in ("start", "end")}, "posts": posts}


def inputs_hash(gathered: dict[str, Any], model: str, cfg: dict[str, Any]) -> str:
    """Same posts, model and prompt settings -> same hash -> the saved summary is reused."""
    key = {"posts": sorted(p["key"] for p in gathered["posts"]), "model": model, "prompt": PROMPT_VERSION,
           "max_groups": int(cfg["max_groups"]), "max_chars": int(cfg["max_chars"])}
    return hashlib.sha256(json.dumps(key, sort_keys=True).encode("utf-8")).hexdigest()


# ------------------------------------------------------------------ write, check and store


def ask_gemini(model: str, payload: dict[str, Any], max_groups: int) -> Digest:
    from google import genai
    from google.genai import types

    if missing := extractors.missing_key("gemini"):
        raise ValueError(f"Set {missing} in .env to summarize your feeds")
    client = genai.Client(http_options=types.HttpOptions(timeout=180_000))
    for attempt in range(GEMINI_TRIES):
        try:
            response = client.models.generate_content(
                model=model, contents=json.dumps(payload, separators=(",", ":"), ensure_ascii=False),
                config=types.GenerateContentConfig(system_instruction=PROMPT.format(max_groups=max_groups),
                                                   response_mime_type="application/json", response_schema=Digest,
                                                   temperature=0.2),
            )
            break
        except Exception as error:
            # Busy, timed out (5xx such as 503 / 504) or rate-limited (429): usually fine a little later.
            # Not 402 (prepaid credits used up) or other 4xx: those fail the same way again.
            code = getattr(error, "code", None)
            if not (isinstance(code, int) and (code >= 500 or code == 429)) or attempt == GEMINI_TRIES - 1:
                raise
            _sleep(GEMINI_RETRY_PAUSE_S * (attempt + 1))
    if not response.text:
        raise ValueError("Gemini returned no summary")
    return Digest.model_validate_json(response.text)


def checked(digest: Digest, gathered: dict[str, Any], max_groups: int) -> dict[str, Any]:
    """The summary as saved: authors that didn't post are dropped (and points left with none), tickers are
    cleaned, and each group gets `posts`: how many of the gathered posts named one of its tickers."""
    posters = {p["by"].lower(): p["by"] for p in gathered["posts"]}
    groups = []
    for group in digest.groups:
        tickers = list(dict.fromkeys(t for t in (medallion.clean_ticker(x) for x in group.tickers) if t))
        points = []
        for point in group.points:
            authors = list(dict.fromkeys(posters[a] for a in (_handle(x).lower() for x in point.authors) if a in posters))
            if authors and point.text.strip():
                points.append({"authors": authors, "source": point.source, "text": point.text.strip()})
        if not points:
            continue
        wanted = {markets.market_of(t) for t in tickers}
        count = sum(1 for p in gathered["posts"] if wanted & {markets.market_of(t) for t in p["tickers"]})
        groups.append({"tickers": tickers, "lean": group.lean, "points": points, "posts": count})
    return {"mood": digest.mood.strip(), "groups": groups[:max_groups]}


def model_name(cfg: dict[str, Any] | None = None) -> str:
    """`[digest] model`, else the app's Gemini model (`[llm.models] gemini`, or GEMINI_MODEL)."""
    cfg = cfg or settings.digest()
    return str(cfg.get("model") or "").strip() or extractors.resolve_settings("gemini")[1]


def make(path: Path, *, trigger: str = "manual", now: datetime | None = None,
         gather_fn: Callable[..., dict[str, Any]] | None = None, ask: Ask = ask_gemini) -> dict[str, Any]:
    """Gather, then write and save a summary, or reuse the saved one when the posts haven't changed.

    Returns it as `load` would, plus `reused` (True when no Gemini call was made). A failure is saved, then raised."""
    if not _LOCK.acquire(blocking=False):
        raise RuntimeError("a feed summary is already being written")
    try:
        cfg = settings.digest()
        moment = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
        stamp = moment.isoformat(timespec="seconds")
        model = model_name(cfg)
        gathered: dict[str, Any] | None = None
        try:
            gathered = (gather_fn or gather)(path, now=moment, cfg=cfg)
            key = inputs_hash(gathered, model, cfg)
            previous = latest(path)
            if previous and previous["inputs_hash"] == key:
                with closing(medallion.connect(path)) as db:
                    db.execute("UPDATE feed_digests SET checked_at = ? WHERE id = ?", (stamp, previous["id"]))
                    db.commit()
                return {**latest(path), "reused": True}  # type: ignore[dict-item]
            if not gathered["posts"]:
                body = {"mood": "", "groups": []}
            else:
                payload = prompt_payload(gathered, int(cfg["max_chars"]))
                body = checked(ask(model, payload, int(cfg["max_groups"])), gathered, int(cfg["max_groups"]))
            status, error = "ok", None
        except Exception as failure:  # noqa: BLE001 - recorded, then re-raised for the caller
            status, body, key, error = "error", None, None, f"{type(failure).__name__}: {failure}"[:500]
        window = (gathered or {}).get("window") or {}
        with closing(medallion.connect(path)) as db:
            ensure_schema(db)
            db.execute(
                "INSERT INTO feed_digests(at, checked_at, status, trigger, model, window_start, window_end, x_posts, "
                "st_posts, tv_posts, inputs_hash, digest, error) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (stamp, stamp, status, trigger, model if body and body["groups"] else None, window.get("start"),
                 window.get("end"), (gathered or {}).get("x_posts"), (gathered or {}).get("st_posts"),
                 (gathered or {}).get("tv_posts"), key,
                 json.dumps(body) if body is not None else None, error))
            db.commit()
        if error:
            raise RuntimeError(error)
        return {**latest(path), "reused": False}  # type: ignore[dict-item]
    finally:
        _LOCK.release()


_COLUMNS = ("id", "at", "checked_at", "status", "trigger", "model", "window_start", "window_end", "x_posts",
            "st_posts", "tv_posts", "inputs_hash", "digest", "error")


def _row(row: tuple) -> dict[str, Any]:
    out = dict(zip(_COLUMNS, row))
    out["digest"] = json.loads(out["digest"]) if out["digest"] else None
    return out


def latest(path: Path, *, ok_only: bool = True) -> dict[str, Any] | None:
    """The newest saved summary (or attempt, with `ok_only=False`)."""
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        row = db.execute(f"SELECT {', '.join(_COLUMNS)} FROM feed_digests "
                         + ("WHERE status = 'ok' " if ok_only else "") + "ORDER BY id DESC LIMIT 1").fetchone()
    return _row(row) if row else None


def minutes_until_due(path: Path, *, market_open: bool, now: datetime | None = None) -> float:
    """0 when a scheduled summary is due; else minutes until it is (failures and reuses count, so it can't spin)."""
    cfg = settings.digest()
    interval = float(cfg["interval_market_minutes"] if market_open else cfg["interval_minutes"])
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        last = db.execute("SELECT MAX(checked_at) FROM feed_digests").fetchone()
    if not last or not last[0]:
        return 0.0
    age = ((now or datetime.now(timezone.utc)) - datetime.fromisoformat(last[0])).total_seconds() / 60
    return max(0.0, interval - age)


def job(path: Path, args: dict[str, Any], log: Callable[[str], None]) -> tuple[str, str]:
    """The page's 🔄 button as a background job (see trade_ideas.core.bg_jobs)."""
    log("Reading your stored X, Stocktwits and TradingView posts, then summarizing them…")
    try:
        made = make(path, trigger="manual")
    except Exception as error:  # noqa: BLE001 - shown on the page
        return "error", f"Couldn't summarize your feeds: {error}"
    if made.get("reused"):
        return "info", "No new posts since the last summary, so it was kept (no Gemini call)."
    return "success", "Feed summary updated."
