"""Video summaries from transcripts, and alerts when YouTube channels agree on a market's direction.

Each summary follows YouTube's "Ask about this video" layout: a short overview, then one takeaway per
instrument (its view, the reasoning, and the transcript time range it comes from). Lessons and other
videos with no market view are summarized the same way; they just don't vote on direction.

Transcripts come from YouTube's player captions (youtube-transcript-api: no quota, no sign-in); the
summary is written by Gemini (GEMINI_API_KEY in .env), so transcripts are sent to Google. When YouTube
blocks caption requests or a video has no English captions, Gemini watches the video from its link
instead (`summary_from_video`): slower and more tokens (about 5,500 a minute of video), so the automatic
run does at most `video_summaries_per_day` of those; the Summarize button always may.

Local engine (`summary_engine = "local"`, free and private, slower and less exact): captions when YouTube
allows, otherwise the audio is downloaded (yt-dlp) and transcribed on this PC (faster-whisper, GPU), and an
Ollama model (`summary_local_model`) writes the summary. If that fails, Gemini does it
(`summary_local_fallback`). The Summarize button uses `summary_button_engine`. Only videos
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
    For US10Y the direction is the YIELD's: bullish on bonds (prices up) means yields down, so "bearish".
  - speaker: the name of the person giving this view, if the video or its description says who
    (e.g. "Felix Zulauf"); "" if unknown. With several guests, each takeaway is ONE person's view.
  - text: 1-2 sentences in plain words: the view and the main reason.
  - start_s, end_s: where in the transcript it is discussed, in whole seconds.
"""


VIDEO_NOTE = """
You are given the video itself instead of a transcript. start_s and end_s are whole SECONDS from the
start of the video (12:30 into the video is 750, not 1230). Always write in English, whatever language
the video is in."""


class Takeaway(BaseModel):
    instrument: str
    symbol: str = ""
    direction: Literal["bullish", "bearish", "neutral", "none"] = "none"
    speaker: str = ""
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


GEMINI_TRIES = 3
GEMINI_RETRY_PAUSE_S = 10


def _generate(**request: Any) -> Any:
    """generate_content, retried when Gemini is busy (503 "high demand", 5xx) or rate-limited (429)."""
    import time

    from google.genai import errors

    for attempt in range(GEMINI_TRIES):
        try:
            return _gemini().models.generate_content(**request)
        except errors.APIError as error:
            busy = isinstance(error, errors.ServerError) or getattr(error, "code", None) == 429
            if not busy or attempt == GEMINI_TRIES - 1:
                raise
            time.sleep(GEMINI_RETRY_PAUSE_S * (attempt + 1))


def friendly_error(error: str | None) -> str:
    """A saved error in plain words."""
    text = str(error or "unknown error")
    if "503" in text or "UNAVAILABLE" in text or "high demand" in text:
        return "Gemini is overloaded right now (503), even after retrying. Try again in a few minutes."
    if "429" in text or "RESOURCE_EXHAUSTED" in text:
        return "Gemini's rate limit or daily quota is used up (429)."
    if "audio transcription" in text and "403" in text:
        return "YouTube refused the audio download (403), even after retrying."
    return text


def ask_gemini(model: str, text: str) -> Summary:
    from google.genai import types

    response = _generate(
        model=model, contents=text,
        config=types.GenerateContentConfig(system_instruction=PROMPT, response_mime_type="application/json",
                                           response_schema=Summary, temperature=0.2),
    )
    if not response.text:
        raise ValueError("Gemini returned no summary")
    return Summary.model_validate_json(response.text)


VIDEO_TAG = " (video)"  # appended to the model name of summaries made from the video, not captions


def ask_gemini_video(model: str, video_id: str, header: str) -> Summary:
    """Gemini watches the public video from its YouTube link (low resolution: the talk matters, not the pixels)."""
    from google.genai import types

    response = _generate(
        model=model,
        contents=types.Content(parts=[
            types.Part(file_data=types.FileData(file_uri=f"https://www.youtube.com/watch?v={video_id}")),
            types.Part(text=header),
        ]),
        config=types.GenerateContentConfig(system_instruction=PROMPT + VIDEO_NOTE, response_mime_type="application/json",
                                           response_schema=Summary, temperature=0.2,
                                           media_resolution=types.MediaResolution.MEDIA_RESOLUTION_LOW),
    )
    if not response.text:
        raise ValueError("Gemini returned no summary")
    return Summary.model_validate_json(response.text)


def fix_times(summary: Summary, duration_s: int | None) -> Summary:
    """Times past the end of the video were written as minutes and seconds run together (2401 for 24:01)."""
    if not duration_s:
        return summary
    for item in summary.takeaways:
        for field in ("start_s", "end_s"):
            value = getattr(item, field)
            if value > duration_s and value % 100 < 60 and (value // 100) * 60 + value % 100 <= duration_s:
                setattr(item, field, (value // 100) * 60 + value % 100)
            elif value > duration_s:
                setattr(item, field, 0)
    return summary


def video_summaries_today(path: Path, *, now: datetime | None = None) -> int:
    since = ((now or datetime.now(timezone.utc)) - timedelta(days=1)).isoformat(timespec="seconds")
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        return db.execute("SELECT COUNT(*) FROM yt_summaries WHERE model LIKE ? AND at >= ?",
                          (f"%{VIDEO_TAG}", since)).fetchone()[0]


# ------------------------------------------------------------------ local: Whisper + Ollama

LOCAL_TAG = " (local)"  # appended to the model name of summaries written on this PC


def _cuda_libraries() -> None:
    """Let faster-whisper find the CUDA DLLs installed by pip (nvidia-cublas-cu12, nvidia-cudnn-cu12)."""
    import glob
    import os
    import site

    for root in site.getsitepackages():
        for folder in glob.glob(os.path.join(root, "nvidia", "*", "bin")):
            if folder not in os.environ.get("PATH", ""):
                os.add_dll_directory(folder)
                os.environ["PATH"] = folder + os.pathsep + os.environ.get("PATH", "")


AUDIO_TRIES = 3
AUDIO_RETRY_PAUSE_S = 5


def local_transcript(video_id: str) -> list[tuple[float, str]] | None:
    """Download the audio track (no video) and transcribe it on this PC; any language. The audio is deleted after."""
    import gc
    import tempfile
    import time

    import yt_dlp

    cfg = settings.youtube()
    with tempfile.TemporaryDirectory(prefix="yt-audio-") as folder:
        options = {"format": "bestaudio[ext=m4a]/bestaudio", "outtmpl": f"{folder}/%(id)s.%(ext)s",
                   "quiet": True, "no_warnings": True, "noprogress": True}
        for attempt in range(AUDIO_TRIES):
            try:
                with yt_dlp.YoutubeDL(options) as ydl:
                    audio = ydl.prepare_filename(ydl.extract_info(f"https://www.youtube.com/watch?v={video_id}",
                                                                  download=True))
                break
            except yt_dlp.utils.DownloadError as error:
                if "confirm you" in str(error).lower() or "429" in str(error):
                    raise TranscriptBlocked("YouTube is blocking audio downloads from this PC for now") from error
                if "403" not in str(error) or attempt == AUDIO_TRIES - 1:
                    raise
                time.sleep(AUDIO_RETRY_PAUSE_S * (attempt + 1))  # a refused download often works a moment later
        _cuda_libraries()
        import ctranslate2
        from faster_whisper import WhisperModel

        gpu = ctranslate2.get_cuda_device_count() > 0
        model = WhisperModel(str(cfg.get("whisper_model") or "large-v3-turbo"), device="cuda" if gpu else "cpu",
                             compute_type="float16" if gpu else "int8")
        try:
            segments, _info = model.transcribe(audio, vad_filter=True)
            snippets = [(float(s.start), s.text) for s in segments]
        finally:
            del model  # free the GPU for the Ollama model that writes the summary
            gc.collect()
    return snippets or None


def ask_ollama(model: str, text: str) -> Summary:
    """The summary from a local Ollama model, in the same JSON shape as Gemini's."""
    import os

    import requests

    base = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1").removesuffix("/").removesuffix("/v1")
    context = min(32768, ((len(text.split()) * 3 // 2 + 3000) // 4096 + 1) * 4096)
    response = requests.post(f"{base}/api/chat", timeout=900, json={
        "model": model, "stream": False, "keep_alive": 0,  # unloaded at once: Whisper needs the GPU next
        "format": Summary.model_json_schema(),
        "options": {"temperature": 0.2, "num_ctx": context},
        "messages": [{"role": "system", "content": PROMPT}, {"role": "user", "content": text}],
    })
    response.raise_for_status()
    return Summary.model_validate_json(response.json()["message"]["content"])


def _summarize_local(video_id: str, header: str, cfg: dict[str, Any], transcript: Callable, audio: Callable,
                     ask_local: Callable[[str, str], Summary]) -> tuple[str, Summary | None, str | None, str]:
    """(status, summary, problem, model) from captions or this PC's own transcription, and the local model."""
    name = str(cfg.get("summary_local_model") or "qwen2.5:7b")
    try:
        snippets = transcript(video_id)
    except Exception:  # noqa: BLE001 - blocked or a network problem: transcribing the audio is the way round it
        snippets = None
    if not snippets:
        try:
            snippets = audio(video_id)
        except Exception as error:  # noqa: BLE001 - recorded; Gemini may still do it
            return "error", None, f"audio transcription: {type(error).__name__}: {error}"[:300], name + LOCAL_TAG
    if not snippets:
        return "no_transcript", None, None, name + LOCAL_TAG
    try:
        return "ok", ask_local(name, f"{header}\n\n{transcript_text(snippets, max_words=20000)}"), None, name + LOCAL_TAG
    except Exception as error:  # noqa: BLE001 - e.g. Ollama not running
        return "error", None, f"{type(error).__name__}: {error}"[:300], name + LOCAL_TAG


# ------------------------------------------------------------------ store


def summarize_video(
    path: Path, video_id: str, *,
    transcript: Callable[[str], list[tuple[float, str]] | None] = fetch_transcript,
    ask: Callable[[str, str], Summary] = ask_gemini,
    ask_video: Callable[[str, str, str], Summary] = ask_gemini_video,
    from_video: bool | None = None,
    engine: str | None = None, fallback: bool = True,
    audio: Callable[[str], list[tuple[float, str]] | None] = local_transcript,
    ask_local: Callable[[str, str], Summary] = ask_ollama,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Summarize one video (transcript, then Gemini), save it, and return it as `load` would.

    Without usable captions (blocked, or none in English) Gemini watches the video instead when
    `from_video` (default: the `summary_from_video` setting) and it isn't longer than
    `summary_video_max_minutes`. Otherwise TranscriptBlocked propagates, so a batch stops."""
    cfg = settings.youtube()
    model = cfg["summary_model"]
    if from_video is None:
        from_video = bool(cfg.get("summary_from_video", True))
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        row = db.execute("SELECT title, channel_title, duration_s, description FROM yt_videos WHERE video_id = ?",
                         (video_id,)).fetchone()
    title, channel, duration, description = row or ("", "", None, "")
    # The description usually names the guests, which a transcript alone doesn't.
    header = f"Title: {title}\nChannel: {channel}" + (f"\nDescription: {description[:1500]}" if description else "")
    if (engine or cfg.get("summary_engine", "gemini")) == "local":
        status, summary, problem, local_model = _summarize_local(video_id, header, cfg, transcript, audio, ask_local)
        if status == "ok" or not (fallback and cfg.get("summary_local_fallback", True)):
            save(path, video_id, status, summary, model=local_model, error=problem, now=now)
            return load(path, [video_id]).get(video_id, {"status": status, "error": problem})
    watchable = from_video and (not duration or duration <= 60 * float(cfg.get("summary_video_max_minutes", 90)))
    status, summary, problem = "no_transcript", None, None
    try:
        snippets = transcript(video_id)
    except TranscriptBlocked:
        if not watchable:
            raise  # the caller stops the run
        snippets = None
    except Exception as error:  # noqa: BLE001 - transient transcript/network failure on one video
        snippets = None
        status, problem = "error", f"{type(error).__name__}: {error}"[:300]
    if snippets:
        try:
            summary = ask(model, f"{header}\n\n{transcript_text(snippets)}")
            status = "ok"
        except Exception as error:  # noqa: BLE001 - recorded; one bad answer must not stop the rest
            status, problem = "error", f"{type(error).__name__}: {error}"[:300]
    elif watchable:
        model += VIDEO_TAG
        try:
            summary = fix_times(ask_video(cfg["summary_model"], video_id, header), duration)
            status, problem = "ok", None
        except Exception as error:  # noqa: BLE001 - e.g. a private or age-restricted video Gemini can't open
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
        rows = db.execute(f"SELECT video_id, status, kind, overview, takeaways, promo, error, at, model FROM yt_summaries "
                          f"WHERE video_id IN ({marks})", video_ids).fetchall()
    out = {}
    for vid, status, kind, overview, takeaways, promo, error, at, model in rows:
        items = json.loads(takeaways or "[]")
        for item in items:
            item["symbol"] = normalize_symbol(item.get("symbol", ""), item.get("instrument", ""))
        out[vid] = {"status": status, "kind": kind, "overview": overview, "takeaways": items,
                    "promo": promo, "error": error, "at": at, "model": model}
    return out


def made_today(path: Path, *, now: datetime | None = None) -> int:
    """Gemini summaries made in the last 24 hours (videos without captions and local summaries cost nothing)."""
    since = ((now or datetime.now(timezone.utc)) - timedelta(days=1)).isoformat(timespec="seconds")
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        return db.execute("SELECT COUNT(*) FROM yt_summaries WHERE status != 'no_transcript' AND at >= ? "
                          "AND COALESCE(model, '') NOT LIKE ?", (since, f"%{LOCAL_TAG}")).fetchone()[0]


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
    ask: Callable[[str, str], Summary] = ask_gemini,
    ask_video: Callable[[str, str, str], Summary] = ask_gemini_video,
    audio: Callable[[str], list[tuple[float, str]] | None] = local_transcript,
    ask_local: Callable[[str, str], Summary] = ask_ollama, now: datetime | None = None,
) -> dict[str, int]:
    """Summarize the picks that have no summary yet (in list order), within the daily caps (Gemini) or the
    per-run cap (local: each takes minutes, so one pipeline run does at most `local_summaries_per_run`)."""
    cfg = settings.youtube()
    local = cfg.get("summary_engine", "gemini") == "local"
    local_room = int(cfg.get("local_summaries_per_run", 10))
    moment = now or datetime.now(timezone.utc)
    room = max(0, int(cfg["summaries_per_day"]) - made_today(path, now=moment))
    video_room = (max(0, int(cfg.get("video_summaries_per_day", 10)) - video_summaries_today(path, now=moment))
                  if cfg.get("summary_from_video", True) else 0)
    done = load(path, [p["video_id"] for p in picks])
    todo = [p["video_id"] for p in picks if _needs_summary(p, done.get(p["video_id"]), moment)]
    counts = {"ok": 0, "no_transcript": 0, "error": 0, "left": 0}
    for index, video_id in enumerate(todo):
        if (local_room if local else room) <= 0:
            counts["left"] = len(todo) - index
            break
        try:
            result = summarize_video(path, video_id, transcript=transcript, ask=ask, ask_video=ask_video,
                                     from_video=video_room > 0, engine="local" if local else "gemini",
                                     fallback=room > 0, audio=audio, ask_local=ask_local, now=moment)
        except TranscriptBlocked as blocked:
            log(str(blocked) + ("; the daily video summaries are used up" if cfg.get("summary_from_video", True) else ""))
            counts["left"] = len(todo) - index
            break
        counts[result["status"]] += 1
        made_by = str(result.get("model") or "")
        if made_by.endswith(LOCAL_TAG):
            local_room -= 1
        else:
            local_room -= local  # a Gemini fallback also took this run's time
            room -= result["status"] != "no_transcript"
            video_room -= made_by.endswith(VIDEO_TAG)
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


def job(path: Path, args: dict[str, Any], log: Callable[[str], None]) -> tuple[str, str]:
    """📝 Summarize given videos as a background job (see trade_ideas.core.bg_jobs); args: video_ids, engine."""
    ids = [str(v) for v in args.get("video_ids") or []]
    engine = str(args.get("engine") or settings.youtube().get("summary_engine", "gemini"))
    made = 0
    for index, video_id in enumerate(ids, start=1):
        log(f"{index}/{len(ids)}: summarizing {video_id} ({'on this PC' if engine == 'local' else 'with Gemini'})...")
        try:
            result = summarize_video(path, video_id, engine=engine, from_video=True)
        except TranscriptBlocked as blocked:
            log(str(blocked))
            continue
        made += result.get("status") == "ok"
        if result.get("status") != "ok":
            log(f"{video_id}: {friendly_error(result.get('error'))}")
    return ("success" if made == len(ids) else "error"), f"{made} of {len(ids)} summarized."


def run(path: Path, *, log: Callable[[str], None] = lambda _m: None) -> str:
    """Summarize the page's current picks, then alert on alignments; a one-line note for the pipeline."""
    from trade_ideas.youtube import yt_taste

    cfg = settings.youtube()
    if not cfg["summaries"]:
        return ""
    if cfg.get("summary_engine", "gemini") != "local" and extractors.missing_key("gemini"):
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
