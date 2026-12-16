"""Favorite people (`[youtube] favorite_people`): their videos over any date range, and their calls against prices.

A person is "in" a video when their name is in its title or description. Only videos with the name in the
title (they're the guest or the subject) count toward their track record: a description mention is often
someone else quoting them, and the summary's calls are then that speaker's, not theirs.

    python -m trade_ideas.youtube.yt_people backfill "Felix Zulauf" --months 24
"""

from __future__ import annotations

import argparse
import sys
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from trade_ideas.core import market_data
from trade_ideas.core import markets
from trade_ideas.core import medallion
from trade_ideas.core import settings
from trade_ideas.youtube import yt_client
from trade_ideas.youtube import yt_store
from trade_ideas.youtube import yt_summary

_SCHEMA = """
CREATE TABLE IF NOT EXISTS yt_people_backfill (
    name    TEXT PRIMARY KEY,         -- lower-cased person name
    months  INTEGER NOT NULL,         -- how far back the search went
    found   INTEGER NOT NULL,
    at      TEXT NOT NULL
);
"""


def people() -> list[str]:
    return [str(n).strip() for n in settings.youtube().get("favorite_people") or [] if str(n).strip()]


def search_url(name: str) -> str:
    """YouTube's own search for the exact name, newest first."""
    from urllib.parse import quote_plus

    return f"https://www.youtube.com/results?search_query={quote_plus(chr(34) + name + chr(34))}&sp=CAI%253D"


def backfilled(path: Path, name: str) -> dict[str, Any] | None:
    with closing(medallion.connect(path)) as db:
        db.executescript(_SCHEMA)
        row = db.execute("SELECT months, found, at FROM yt_people_backfill WHERE name = ?",
                         (name.lower(),)).fetchone()
    return {"months": row[0], "found": row[1], "at": row[2]} if row else None


def backfill(path: Path, name: str, *, months: int = 24, get: Callable[..., dict[str, Any]] | None = None,
             log: Callable[[str], None] = lambda _m: None, now: datetime | None = None) -> int:
    """Search YouTube month by month for videos naming `name` (100 quota units a month searched) and store
    the ones that name them in the title or description. Returns how many new videos were stored."""
    if get is None:
        accounts = yt_client.accounts()
        if not accounts:
            raise RuntimeError("sign in to YouTube first")
        get = yt_client.getter(accounts[0])
    end = (now or datetime.now(timezone.utc)).replace(microsecond=0)
    with closing(medallion.connect(path)) as db:
        db.executescript(_SCHEMA)
        known = {v for (v,) in db.execute("SELECT video_id FROM yt_videos")}
        found: list[str] = []
        for month in range(int(months)):
            after, before = end - timedelta(days=30 * (month + 1)), end - timedelta(days=30 * month)
            payload = get("search", {"part": "id", "q": f'"{name}"', "type": "video", "order": "date",
                                     "maxResults": 50, "publishedAfter": after.strftime("%Y-%m-%dT%H:%M:%SZ"),
                                     "publishedBefore": before.strftime("%Y-%m-%dT%H:%M:%SZ")})
            ids = [item["id"]["videoId"] for item in payload.get("items") or []
                   if (item.get("id") or {}).get("videoId")]
            found += [v for v in ids if v not in known and v not in found]
            log(f"{after:%b %Y}: {len(ids)} results ({len(found)} new so far)")
        rows = [row for row in yt_client.video_details(found, get=get)
                if yt_store.people_text_match([name], row.get("title"), row.get("description"))] if found else []
        if rows:
            yt_store.save_videos(db, rows)
            stamp = medallion.utc_now()
            db.executemany("INSERT OR IGNORE INTO yt_feed(video_id, channel_id, seen_at) VALUES (?, ?, ?)",
                           [(row["video_id"], row["channel_id"], stamp) for row in rows])
        db.execute("INSERT OR REPLACE INTO yt_people_backfill(name, months, found, at) VALUES (?, ?, ?, ?)",
                   (name.lower(), int(months), len(rows), medallion.utc_now()))
        db.commit()
    log(f"Stored {len(rows)} new videos naming {name} (of {len(found)} search results not seen before).")
    return len(rows)


def _in_title(key: str, title: str | None) -> bool:
    """The full name, or the surname alone ("Gundlach vs. Zulauf"), is in the title."""
    words = (title or "").lower()
    surname = key.split()[-1] if key.split() else key
    return key in words or (len(surname) >= 4 and f" {surname}" in f" {words}".replace(":", " ").replace(",", " "))


def videos(path: Path, name: str, *, days: int | None = None, shorts: bool = False,
           now: datetime | None = None) -> list[dict[str, Any]]:
    """Stored videos naming `name`, newest first, liked ones included (marked)."""
    key = name.lower()
    clauses = ["(instr(lower(v.title), ?) > 0 OR instr(lower(v.description), ?) > 0)", "v.live = 'none'"]
    params: list[Any] = [key, key]
    if days:
        clauses.append("v.published_at >= ?")
        params.append(((now or datetime.now(timezone.utc)) - timedelta(days=int(days))).isoformat(timespec="seconds")[:19])
    if not shorts:
        clauses.append("COALESCE(v.duration_s, 0) >= ?")
        params.append(int(settings.youtube()["min_duration_seconds"]))
    with closing(medallion.connect(path)) as db:
        yt_store.ensure_schema(db)
        rows = db.execute(
            "SELECT v.video_id, v.title, v.channel_title, v.published_at, v.duration_s, v.thumbnail, "
            "v.video_id IN (SELECT video_id FROM yt_likes) "
            f"FROM yt_videos v WHERE {' AND '.join(clauses)} ORDER BY v.published_at DESC", params).fetchall()
    return [{"video_id": vid, "title": title, "channel": channel, "published_at": published,
             "duration_s": duration, "thumbnail": thumb, "youtube_like": bool(liked),
             "in_title": _in_title(key, title), "person_key": key, "url": f"https://www.youtube.com/watch?v={vid}"}
            for vid, title, channel, published, duration, thumb, liked in rows]


def calls(path: Path, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Bullish or bearish calls from the summaries of the videos with the person in the title, newest first.
    When a summary says who gave each view (several guests), only this person's views count."""
    titled = {i["video_id"]: i for i in items if i["in_title"]}
    surname = (items[0]["person_key"] if items else "").split()[-1:] or [""]
    out = []
    for vid, summary in yt_summary.load(path, list(titled)).items():
        if summary["status"] != "ok":
            continue
        seen = set()
        named = any(p.get("speaker") for p in summary["takeaways"])
        for point in summary["takeaways"]:
            if named and surname[0] not in str(point.get("speaker") or "").lower():
                continue
            symbol = point.get("symbol") or ""
            if point.get("direction") not in ("bullish", "bearish") or not symbol or symbol in seen:
                continue
            seen.add(symbol)
            item = titled[vid]
            out.append({"video_id": vid, "title": item["title"], "url": item["url"],
                        "published_at": item["published_at"], "symbol": symbol,
                        "name": markets.label(symbol), "direction": point["direction"],
                        "text": point.get("text") or "", "start_s": int(point.get("start_s") or 0)})
    return sorted(out, key=lambda c: c["published_at"] or "", reverse=True)


def price_history(symbols: list[str], *, range_: str = "5y",
                  fetch: Callable[..., tuple[pd.DataFrame, float | None]] = market_data.fetch_bars
                  ) -> dict[str, pd.DataFrame]:
    """Daily bars per symbol (YouTube symbols: GOLD, BTC, SPX, stock tickers), long enough for old calls."""
    out = {}
    for symbol in dict.fromkeys(symbols):
        try:
            bars, _price = fetch(markets.priced_as(symbol), range_)
        except market_data.MarketDataError:
            continue
        if not bars.empty:
            out[symbol] = bars.sort_values("bar_date").reset_index(drop=True)
    return out


def track_record(found: list[dict[str, Any]], bars: dict[str, pd.DataFrame], *, month_days: int = 21
                 ) -> list[dict[str, Any]]:
    """Each call with the move since: from the close on the video's day (or the next session) to a month
    later and to the latest close, and whether the move so far went the called way."""
    out = []
    for call in found:
        row = dict(call, entry=None, month_pct=None, now_pct=None, right=None)
        series = bars.get(call["symbol"])
        day = medallion.market_date(call["published_at"], call["published_at"]) if call["published_at"] else None
        if series is not None and day:
            later = series[series["bar_date"] >= day]
            if len(later) > 1:
                entry = float(later["close"].iloc[0])
                sign = 1 if call["direction"] == "bullish" else -1
                row["entry"] = entry
                row["now_pct"] = (float(later["close"].iloc[-1]) / entry - 1) * 100
                if len(later) > month_days:
                    row["month_pct"] = (float(later["close"].iloc[month_days]) / entry - 1) * 100
                row["right"] = sign * row["now_pct"] > 0
        out.append(row)
    return out


def summarize_missing(path: Path, items: list[dict[str, Any]], *, log: Callable[[str], None] = lambda _m: None,
                      summarize: Callable[..., dict[str, Any]] | None = None) -> dict[str, int]:
    """Summarize the person's videos that have none yet (captions, else Gemini watches the video)."""
    summarize = summarize or yt_summary.summarize_video
    done = yt_summary.load(path, [i["video_id"] for i in items])
    todo = [i for i in items if (done.get(i["video_id"]) or {}).get("status") != "ok"]
    counts = {"ok": 0, "failed": 0}
    for index, item in enumerate(todo, start=1):
        try:
            result = summarize(path, item["video_id"], from_video=True)
            ok = result.get("status") == "ok"
        except Exception as error:  # noqa: BLE001 - one video must not stop the rest
            ok = False
            log(f"{item['title'][:60]}: {type(error).__name__}: {error}"[:200])
        counts["ok" if ok else "failed"] += 1
        log(f"{index}/{len(todo)} {'✓' if ok else '✗'} {item['title'][:70]}")
    return counts


def job(path: Path, args: dict[str, Any], log: Callable[[str], None]) -> tuple[str, str]:
    """🎯 People: find older videos and/or summarize them, as a background job (see trade_ideas.core.bg_jobs)."""
    name = str(args["name"])
    messages = []
    if args.get("backfill"):
        messages.append(f"{backfill(path, name, months=int(args.get('months', 24)), log=log)} older videos found")
    if args.get("summarize"):
        items = videos(path, name, days=args.get("days"), shorts=False)
        counts = summarize_missing(path, items, log=log)
        messages.append(f"{counts['ok']} summarized" + (f", {counts['failed']} failed" if counts["failed"] else ""))
    return "success", f"{name}: " + "; ".join(messages) + "."


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["backfill"])
    parser.add_argument("name")
    parser.add_argument("--months", type=int, default=24)
    args = parser.parse_args(argv)
    print(backfill(settings.database_path(), args.name, months=args.months, log=print), "new videos")
    return 0


if __name__ == "__main__":
    sys.exit(main())
