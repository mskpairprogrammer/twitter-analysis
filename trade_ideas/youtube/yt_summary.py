"""Video summaries from transcripts, and alerts when YouTube channels agree on a market's direction.

Each summary follows YouTube's "Ask about this video" layout: a short overview, then one takeaway per
instrument (its view, the reasoning, and the transcript time range it comes from). Lessons and other
videos with no market view are summarized the same way; they just don't vote on direction.

Transcripts come from YouTube's player captions (youtube-transcript-api: no quota, no sign-in); the
summary is written by Gemini (GEMINI_API_KEY in .env), so transcripts are sent to Google. Only videos
the YouTube page shows are summarized, at most `[youtube] summaries_per_day`, and each only once.

Alignment: for each instrument, every channel's latest bullish or bearish view in the last
`align_hours` is one vote. At least `align_min_channels` channels on one side, making up at least
`align_agreement` of the votes, is an alignment; it alerts once until the direction changes.

    python -m trade_ideas.youtube.yt_summary            # summarize today's picks, then check alignment
    python -m trade_ideas.youtube.yt_summary VIDEO_ID   # summarize one video and print it
"""

from __future__ import annotations

import argparse
import json
import sys
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Literal

from pydantic import BaseModel, Field

from trade_ideas.core import extractors
from trade_ideas.core import markets
from trade_ideas.core import medallion
from trade_ideas.core import settings

_SCHEMA = """
CREATE TABLE IF NOT EXISTS yt_summaries (
    video_id  TEXT PRIMARY KEY,
    status    TEXT NOT NULL,          -- ok | no_transcript | error
    kind      TEXT,                   -- outlook | lesson | news | other
    overview  TEXT,
    takeaways TEXT,                   -- JSON list of takeaways (see Takeaway)
    promo     TEXT,
    model     TEXT,
    error     TEXT,
    at        TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS yt_views (
    video_id  TEXT NOT NULL,
    symbol    TEXT NOT NULL,
    direction TEXT NOT NULL,          -- bullish | bearish
    PRIMARY KEY (video_id, symbol)
);
CREATE TABLE IF NOT EXISTS yt_align_alerts (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol    TEXT NOT NULL,
    direction TEXT NOT NULL,
    channels  TEXT NOT NULL,          -- JSON list of channel titles
    message   TEXT NOT NULL,
    delivered TEXT,
    at        TEXT NOT NULL
);
"""

# Instruments with several names map to one symbol, so "S&P 500", "SPY" and "ES" are one vote.
ALIASES = {
    "SPX": ("S&P 500", "S&P", "SP500", "SPY", "ES", "/ES", "SPX", "$SPX", "SPXL", "VOO", "US500"),
    "NDX": ("NASDAQ", "NASDAQ 100", "NASDAQ-100", "NAS100", "QQQ", "NQ", "/NQ", "NDX", "US100", "TQQQ"),
    "RUT": ("RUSSELL", "RUSSELL 2000", "IWM", "RTY", "/RTY", "RUT", "SMALL CAPS"),
    "DJI": ("DOW", "DOW JONES", "DJIA", "DIA", "YM", "/YM", "DJI", "US30"),
    "GOLD": ("GOLD", "XAUUSD", "XAU", "GC", "/GC", "GLD"),
    "SILVER": ("SILVER", "XAGUSD", "XAG", "SI", "/SI", "SLV"),
    "OIL": ("OIL", "CRUDE", "CRUDE OIL", "WTI", "CL", "/CL", "USO", "BRENT"),
    "BTC": ("BITCOIN", "BTC", "BTCUSD", "IBIT"),
    "ETH": ("ETHEREUM", "ETH", "ETHUSD"),
    "DXY": ("DOLLAR", "US DOLLAR", "DOLLAR INDEX", "DXY", "USD"),
    "US10Y": ("10-YEAR YIELD", "10 YEAR YIELD", "10Y", "TNX", "US10Y", "YIELDS", "TREASURY YIELDS"),
    "VIX": ("VIX", "VOLATILITY", "UVXY", "VXX"),
}
_ALIAS = {name: symbol for symbol, names in ALIASES.items() for name in names}
NAMES = markets.NAMES

PROMPT = """You summarize a trading or markets YouTube video from its transcript, like YouTube's
"Ask about this video" panel. Transcript lines start with [seconds].

Return JSON:
- overview: 1-3 sentences. Who is speaking (if said), what the video covers and which instruments.
  Mention any course, subscription, discount or sponsor the speaker promotes.
- kind: "outlook" (the speaker gives market or stock views), "lesson" (strategy, setup, education,
  trade recap), "news" (news or interview without the speaker's own call), or "other".
- promo: a few words naming what is promoted, or null.
- takeaways: 2-5 bullets, the most important first. For an outlook, one per instrument discussed;
  for a lesson, the setup, the rules and the instrument it is traded on. Each has:
  - instrument: display name, e.g. "S&P 500", "Nvidia", "Gold", "ES order-flow setup".
  - symbol: one of SPX (S&P 500, SPY, ES), NDX (Nasdaq, QQQ, NQ), RUT (Russell, IWM), DJI (Dow),
    GOLD, SILVER, OIL, BTC, ETH, DXY (US dollar), US10Y (yields), VIX; otherwise the stock ticker
    (e.g. NVDA); or "" when the takeaway is not about one instrument.
  - direction: the speaker's OWN expected direction for that instrument over the coming days to
    weeks: "bullish" or "bearish". Use "neutral" when they see a range or are undecided, and "none"
    for lessons, news or anything that is not their call. A question in a title is not a call:
    use what the speaker concludes. A bounce expected inside a bigger decline is "bearish".
  - text: 1-2 sentences in plain words: the view and the main reason.
  - start_s, end_s: where in the transcript it is discussed, in whole seconds.
"""


class Takeaway(BaseModel):
    instrument: str
    symbol: str = ""
    direction: Literal["bullish", "bearish", "neutral", "none"] = "none"
    text: str
    start_s: int = 0
    end_s: int = 0


class Summary(BaseModel):
    overview: str
    kind: Literal["outlook", "lesson", "news", "other"] = "other"
    promo: str | None = None
    takeaways: list[Takeaway] = Field(default_factory=list)


class TranscriptBlocked(RuntimeError):
    """YouTube refused transcript requests from this IP for now: stop and try next time."""


def ensure_schema(db) -> None:
    db.executescript(_SCHEMA)


def normalize_symbol(symbol: str, instrument: str = "") -> str:
    """One symbol per instrument: SPY, ES and "S&P 500" all become SPX; stock tickers stay as they are."""
    for raw in (symbol, instrument):
        key = (raw or "").strip().upper().lstrip("$")
        if key in _ALIAS:
            return _ALIAS[key]
    key = (symbol or "").strip().upper().lstrip("$")
    return key if key.isalnum() and 1 <= len(key) <= 6 else ""


# ------------------------------------------------------------------ transcripts and Gemini


def fetch_transcript(video_id: str) -> list[tuple[float, str]] | None:
    """(start seconds, text) captions in English, or None when the video has none."""
    from youtube_transcript_api import YouTubeTranscriptApi
    from youtube_transcript_api import _errors as errors

    try:
        fetched = YouTubeTranscriptApi().fetch(video_id, languages=["en", "en-US", "en-GB"])
    except (errors.TranscriptsDisabled, errors.NoTranscriptFound, errors.VideoUnavailable):
        return None
    except (errors.RequestBlocked, errors.IpBlocked) as error:
        raise TranscriptBlocked("YouTube is limiting transcript requests from this PC for now") from error
    return [(float(s.start), s.text) for s in fetched]


def transcript_text(snippets: list[tuple[float, str]], *, every: float = 20.0, max_words: int = 30000) -> str:
    """Captions joined into lines of about `every` seconds, each starting with [seconds]."""
    lines: list[str] = []
    start, words, used = None, [], 0
    for at, text in snippets:
        if start is None:
            start = at
        words.append(" ".join(text.split()))
        if at - start >= every:
            lines.append(f"[{int(start)}] " + " ".join(words))
            used += sum(len(w.split()) for w in words)
            start, words = None, []
            if used >= max_words:
                break
    if words and used < max_words:
        lines.append(f"[{int(start or 0)}] " + " ".join(words))
    return "\n".join(lines)


_GEMINI_CLIENT: tuple[str, Any] | None = None


def _gemini() -> Any:
    """Reuse one Gemini client across a batch of summaries (rebuilt if GEMINI_API_KEY changes)."""
    global _GEMINI_CLIENT
    import os
    from google import genai
    from google.genai import types

    key = os.getenv("GEMINI_API_KEY", "")
    if _GEMINI_CLIENT is None or _GEMINI_CLIENT[0] != key:
        _GEMINI_CLIENT = (key, genai.Client(http_options=types.HttpOptions(timeout=180_000)))
    return _GEMINI_CLIENT[1]


def ask_gemini(model: str, text: str) -> Summary:
    from google.genai import types

    response = _gemini().models.generate_content(
        model=model, contents=text,
        config=types.GenerateContentConfig(system_instruction=PROMPT, response_mime_type="application/json",
                                           response_schema=Summary, temperature=0.2),
    )
    if not response.text:
        raise ValueError("Gemini returned no summary")
    return Summary.model_validate_json(response.text)


# ------------------------------------------------------------------ store


def summarize_video(
    path: Path, video_id: str, *,
    transcript: Callable[[str], list[tuple[float, str]] | None] = fetch_transcript,
    ask: Callable[[str, str], Summary] = ask_gemini,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Summarize one video (transcript, then Gemini), save it, and return it as `load` would."""
    model = settings.youtube()["summary_model"]
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        row = db.execute("SELECT title, channel_title FROM yt_videos WHERE video_id = ?", (video_id,)).fetchone()
    title, channel = row or ("", "")
    status, summary, problem = "no_transcript", None, None
    try:
        snippets = transcript(video_id)  # TranscriptBlocked propagates: the caller stops the run
    except TranscriptBlocked:
        raise
    except Exception as error:  # noqa: BLE001 - transient transcript/network failure on one video
        snippets = None
        status, problem = "error", f"{type(error).__name__}: {error}"[:300]
    if snippets:
        try:
            summary = ask(model, f"Title: {title}\nChannel: {channel}\n\n{transcript_text(snippets)}")
            status = "ok"
        except Exception as error:  # noqa: BLE001 - recorded; one bad answer must not stop the rest
            status, problem = "error", f"{type(error).__name__}: {error}"[:300]
    save(path, video_id, status, summary, model=model, error=problem, now=now)
    return load(path, [video_id]).get(video_id, {"status": status, "error": problem})


def save(path: Path, video_id: str, status: str, summary: Summary | None, *, model: str,
         error: str | None = None, now: datetime | None = None) -> None:
    takeaways = summary.takeaways if summary else []
    views = {}
    if summary and summary.kind == "outlook":
        for item in takeaways:
            symbol = normalize_symbol(item.symbol, item.instrument)
            if symbol and item.direction in ("bullish", "bearish"):
                views.setdefault(symbol, item.direction)  # the first (most important) takeaway wins
    stamp = now.isoformat(timespec="seconds") if now is not None else medallion.utc_now()
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        db.execute(
            "INSERT OR REPLACE INTO yt_summaries(video_id, status, kind, overview, takeaways, promo, model, error, at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (video_id, status, summary.kind if summary else None, summary.overview if summary else None,
             json.dumps([t.model_dump() for t in takeaways]), summary.promo if summary else None,
             model, error, stamp))
        db.execute("DELETE FROM yt_views WHERE video_id = ?", (video_id,))
        db.executemany("INSERT INTO yt_views(video_id, symbol, direction) VALUES (?, ?, ?)",
                       [(video_id, s, d) for s, d in views.items()])
        db.commit()


def load(path: Path, video_ids: list[str]) -> dict[str, dict[str, Any]]:
    """Saved summaries for these videos: {video_id: {status, kind, overview, takeaways, promo, ...}}."""
    if not video_ids:
        return {}
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        marks = ", ".join("?" * len(video_ids))
        rows = db.execute(f"SELECT video_id, status, kind, overview, takeaways, promo, error, at FROM yt_summaries "
                          f"WHERE video_id IN ({marks})", video_ids).fetchall()
    out = {}
    for vid, status, kind, overview, takeaways, promo, error, at in rows:
        items = json.loads(takeaways or "[]")
        for item in items:
            item["symbol"] = normalize_symbol(item.get("symbol", ""), item.get("instrument", ""))
        out[vid] = {"status": status, "kind": kind, "overview": overview, "takeaways": items,
                    "promo": promo, "error": error, "at": at}
    return out


def made_today(path: Path, *, now: datetime | None = None) -> int:
    """Gemini summaries made in the last 24 hours (videos without captions cost nothing and don't count)."""
    since = ((now or datetime.now(timezone.utc)) - timedelta(days=1)).isoformat(timespec="seconds")
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        return db.execute("SELECT COUNT(*) FROM yt_summaries WHERE status != 'no_transcript' AND at >= ?",
                          (since,)).fetchone()[0]


def _parse_utc(stamp: str | None) -> datetime | None:
    if not stamp:
        return None
    try:
        dt = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _needs_summary(pick: dict[str, Any], existing: dict[str, Any] | None, moment: datetime) -> bool:
    if existing is None:
        return True
    status = existing.get("status")
    tried_at = _parse_utc(existing.get("at"))
    if status == "error":
        return tried_at is None or (moment - tried_at) >= timedelta(hours=1)
    if status == "no_transcript":
        published = _parse_utc(pick.get("published_at"))
        return (
            published is not None
            and (moment - published) <= timedelta(hours=6)
            and (tried_at is None or (moment - tried_at) >= timedelta(minutes=30))
        )
    return False


def summarize_picks(
    path: Path, picks: list[dict[str, Any]], *, log: Callable[[str], None] = lambda _m: None,
    transcript: Callable[[str], list[tuple[float, str]] | None] = fetch_transcript,
    ask: Callable[[str, str], Summary] = ask_gemini, now: datetime | None = None,
) -> dict[str, int]:
    """Summarize the picks that have no summary yet (in list order), within the daily cap."""
    cfg = settings.youtube()
    moment = now or datetime.now(timezone.utc)
    room = max(0, int(cfg["summaries_per_day"]) - made_today(path, now=moment))
    done = load(path, [p["video_id"] for p in picks])
    todo = [p["video_id"] for p in picks if _needs_summary(p, done.get(p["video_id"]), moment)]
    counts = {"ok": 0, "no_transcript": 0, "error": 0, "left": 0}
    for index, video_id in enumerate(todo):
        if room <= 0:
            counts["left"] = len(todo) - index
            break
        try:
            result = summarize_video(path, video_id, transcript=transcript, ask=ask, now=moment)
        except TranscriptBlocked as blocked:
            log(str(blocked))
            counts["left"] = len(todo) - index
            break
        counts[result["status"]] += 1
        room -= result["status"] != "no_transcript"
    log(f"Summaries: {counts['ok']} made, {counts['no_transcript']} without captions"
        + (f", {counts['error']} failed" if counts["error"] else "")
        + (f", {counts['left']} left for later" if counts["left"] else ""))
    return counts


# ------------------------------------------------------------------ alignment


def alignment(path: Path, *, now: datetime | None = None, hours: float | None = None) -> list[dict[str, Any]]:
    """Instruments where enough channels agree in the window ending at `now`, most channels first.

    Pass a past `now` to replay what the panel showed then (videos published after it are left out).
    Each: symbol, name, direction, channels (agreeing), against (channels on the other side), videos."""
    cfg = settings.youtube()
    window = float(cfg["align_hours"] if hours is None else hours)
    until = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    since = (until - timedelta(hours=window)).isoformat(timespec="seconds")
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        rows = db.execute(
            "SELECT w.symbol, w.direction, v.channel_id, v.channel_title, v.video_id, v.title, v.published_at "
            "FROM yt_views w JOIN yt_videos v USING (video_id) "
            "WHERE v.published_at >= ? AND substr(v.published_at, 1, 19) <= ? "
            "ORDER BY v.published_at DESC", (since[:19], until.isoformat(timespec="seconds")[:19])).fetchall()
    latest: dict[tuple[str, str], tuple] = {}
    for row in rows:  # newest first: each channel's latest view per symbol is its vote
        latest.setdefault((row[0], row[2]), row)
    by_symbol: dict[str, list[tuple]] = {}
    for (symbol, _channel), row in latest.items():
        by_symbol.setdefault(symbol, []).append(row)
    out = []
    for symbol, votes in by_symbol.items():
        for direction in ("bullish", "bearish"):
            side = [r for r in votes if r[1] == direction]
            other = [r for r in votes if r[1] != direction]
            if len(side) >= int(cfg["align_min_channels"]) and len(side) / len(votes) >= float(cfg["align_agreement"]):
                out.append({
                    "symbol": symbol, "name": NAMES.get(symbol, symbol), "direction": direction,
                    "channels": [r[3] for r in side], "against": [r[3] for r in other],
                    "videos": [{"video_id": r[4], "title": r[5], "channel": r[3], "published_at": r[6],
                                "url": f"https://www.youtube.com/watch?v={r[4]}"} for r in side],
                })
    return sorted(out, key=lambda a: (-len(a["channels"]), a["symbol"]))


def alert_history(path: Path, *, limit: int = 50) -> list[dict[str, Any]]:
    """Alignment alerts sent so far, newest first: symbol, name, direction, channels, delivered, at."""
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        rows = db.execute("SELECT symbol, direction, channels, delivered, at FROM yt_align_alerts "
                          "ORDER BY id DESC LIMIT ?", (int(limit),)).fetchall()
    return [{"symbol": r[0], "name": NAMES.get(r[0], r[0]), "direction": r[1], "channels": json.loads(r[2]),
             "delivered": r[3] or "", "at": r[4]} for r in rows]


def alert_message(item: dict[str, Any]) -> str:
    arrow = "up" if item["direction"] == "bullish" else "down"
    against = f" ({len(item['against'])} disagree)" if item["against"] else ""
    return (f"{item['name']} {item['direction']} ({arrow}): {len(item['channels'])} channels agree{against}: "
            + ", ".join(item["channels"]))


def send_alerts(path: Path, *, channels: dict[str, Callable[[str, str], bool]] | None = None,
                now: datetime | None = None) -> list[str]:
    """Alert on new alignments; one per instrument until its direction changes or the window passes."""
    cfg = settings.youtube()
    if not cfg["align_alerts"]:
        return []
    moment = now or datetime.now(timezone.utc)
    since = (moment - timedelta(hours=float(cfg["align_hours"]))).isoformat(timespec="seconds")
    fresh = []
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        for item in alignment(path, now=moment):
            last = db.execute("SELECT direction, at FROM yt_align_alerts WHERE symbol = ? ORDER BY id DESC LIMIT 1",
                              (item["symbol"],)).fetchone()
            if last and last[0] == item["direction"] and last[1] >= since:
                continue
            fresh.append(item)
    if not fresh:
        return []
    if channels is None:
        from trade_ideas.combined import alerts

        channels = alerts.delivery_channels()
    messages = [alert_message(item) for item in fresh]
    title = "YouTube channels agree: " + ", ".join(f"{i['name']} {i['direction']}" for i in fresh)
    delivered = [name for name, deliver in channels.items() if deliver(title[:120], "\n".join(messages))]
    with closing(medallion.connect(path)) as db:
        db.executemany(
            "INSERT INTO yt_align_alerts(symbol, direction, channels, message, delivered, at) VALUES (?, ?, ?, ?, ?, ?)",
            [(i["symbol"], i["direction"], json.dumps(i["channels"]), m, ",".join(delivered),
              moment.isoformat(timespec="seconds")) for i, m in zip(fresh, messages)])
        db.commit()
    return messages


def run(path: Path, *, log: Callable[[str], None] = lambda _m: None) -> str:
    """Summarize the page's current picks, then alert on alignments; a one-line note for the pipeline."""
    from trade_ideas.youtube import yt_taste

    cfg = settings.youtube()
    if not cfg["summaries"]:
        return ""
    if extractors.missing_key("gemini"):
        return "summaries need GEMINI_API_KEY in .env"
    counts = summarize_picks(path, yt_taste.suggestions(path), log=log)
    sent = send_alerts(path)
    return (f"{counts['ok']} summaries" + (f", {counts['left']} left" if counts["left"] else "")
            + (f", {len(sent)} alignment alert{'s' if len(sent) != 1 else ''}" if sent else ""))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video_id", nargs="?", help="summarize just this video and print it")
    args = parser.parse_args(argv)
    path = settings.database_path()
    if args.video_id:
        print(json.dumps(summarize_video(path, args.video_id), indent=2, ensure_ascii=False))
        return 0
    print(run(path, log=print))
    for item in alignment(path):
        print(alert_message(item))
    return 0


if __name__ == "__main__":
    sys.exit(main())
