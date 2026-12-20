"""Who gave each YouTube view, so a person's calls are scored as theirs on any channel.

The summary prompt names the speaker of every takeaway (summaries since Dec 16, 2026). This module turns
those names into one author per person: it cleans them ("Dr. Nick Colas (DataTrek)" -> "Nick Colas"),
treats nicknames and middle initials as the same person ("Nicholas J. Colas" = "Nick Colas"), applies
`[youtube] speaker_aliases`, and drops names that aren't one person ("the host", "Colas and Rabe").

Older summaries name nobody. Two free ways fill some of them in: a known speaker (or favorite person) whose
full name is in the video's title, and a cheap text-only pass (`backfill`) that asks the model to name each
takeaway's speaker from the saved summary, title and description, without the transcript or the video:

    python -m trade_ideas.youtube.yt_speakers backfill --limit 200
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from contextlib import closing
from pathlib import Path
from typing import Any, Callable, Iterable

from pydantic import BaseModel, Field

from trade_ideas.core import medallion
from trade_ideas.core import settings

_HONORIFICS = {"dr", "mr", "mrs", "ms", "miss", "prof", "professor", "sir", "dame"}
_CREDENTIALS = {"cfa", "cmt", "phd", "cpa", "mba", "cfp", "md", "esq"}
# A name with one of these words is a role or a group, not a person.
_ROLE_WORDS = {
    "host", "hosts", "cohost", "co-host", "anchor", "anchors", "narrator", "speaker", "speakers", "guest", "guests",
    "interviewer", "presenter", "moderator", "reporter", "panel", "panelist", "panelists", "caller", "callers",
    "viewer", "viewers", "audience", "team", "channel", "author", "unknown", "unnamed", "unidentified", "various",
    "multiple", "everyone", "n/a", "none", "null", "analyst", "analysts", "strategist", "economist", "trader",
    "traders", "investor", "investors", "staff", "editor", "editors", "news", "network", "tv", "show", "podcast",
}
_JOINERS = re.compile(r"\s(?:and|&|with|vs\.?|versus|plus)\s|[/;+]", re.IGNORECASE)
# What follows the name: "Nick Colas, co-founder of DataTrek", "Nick Colas of DataTrek", "Nick Colas - DataTrek".
_TAIL = re.compile(r"\s*(?:,|\(|\[|\||\s[-–—]\s|\s(?:of|from|at|on|for)\s).*$", re.IGNORECASE)

NICKNAMES = {
    "nick": "nicholas", "nic": "nicholas", "mike": "michael", "mick": "michael", "tom": "thomas",
    "tommy": "thomas", "jim": "james", "jimmy": "james", "jamie": "james", "bob": "robert", "rob": "robert",
    "bobby": "robert", "robbie": "robert", "bill": "william", "will": "william", "billy": "william",
    "liam": "william", "dan": "daniel", "danny": "daniel", "dave": "david", "joe": "joseph", "joey": "joseph",
    "tony": "anthony", "chris": "christopher", "matt": "matthew", "ben": "benjamin", "jeff": "jeffrey",
    "geoff": "jeffrey", "steve": "steven", "stephen": "steven", "rick": "richard", "rich": "richard",
    "dick": "richard", "andy": "andrew", "drew": "andrew", "sam": "samuel", "ed": "edward", "eddie": "edward",
    "ted": "edward", "jon": "jonathan", "johnny": "john", "jack": "john", "greg": "gregory", "larry": "lawrence",
    "pete": "peter", "phil": "philip", "ron": "ronald", "ken": "kenneth", "alex": "alexander", "fred": "frederick",
    "charlie": "charles", "chuck": "charles", "doug": "douglas", "ray": "raymond", "tim": "timothy",
    "zach": "zachary", "josh": "joshua", "nate": "nathan", "liz": "elizabeth", "beth": "elizabeth",
    "betsy": "elizabeth", "kate": "katherine", "katie": "katherine", "kathy": "katherine", "cathy": "katherine",
    "jess": "jessica", "jen": "jennifer", "jenny": "jennifer", "sue": "susan", "becky": "rebecca",
    "meg": "margaret", "maggie": "margaret", "peggy": "margaret", "patty": "patricia", "trish": "patricia",
    "vicky": "victoria", "abby": "abigail", "mandy": "amanda", "sandy": "sandra",
}


def clean(raw: object) -> str:
    """One person's name as written, without titles, credentials or what follows it; "" if it isn't one."""
    text = re.sub(r"\s+", " ", str(raw or "")).strip().strip("\"'“”‘’").strip()
    if not text or _JOINERS.search(f" {text} "):
        return ""
    text = _TAIL.sub("", text).strip()
    words = [w for w in text.replace(".", ". ").split() if w]
    while words and words[0].lower().rstrip(".") in _HONORIFICS:
        words = words[1:]
    while words and words[-1].lower().rstrip(".,") in _CREDENTIALS:
        words = words[:-1]
    name = " ".join(words).replace(" .", ".").strip(" ,.")
    tokens = name.lower().replace(".", " ").split()
    if not tokens or len(tokens) > 4 or any(ch.isdigit() for ch in name):
        return ""
    if any(t in _ROLE_WORDS for t in tokens) or tokens[0] in {"the", "a", "an", "our", "my", "their"}:
        return ""
    if not all(re.fullmatch(r"[\w'’-]+", t) for t in tokens):
        return ""
    return name


def key(name: str) -> str:
    """One key per person: lower case, middle names and initials dropped, the nickname's full form first."""
    tokens = [t for t in re.sub(r"[.]", " ", name.lower()).replace("’", "'").split() if t]
    if not tokens:
        return ""
    if len(tokens) == 1:
        return tokens[0]
    first, last = tokens[0], tokens[-1]
    if last in {"jr", "sr", "ii", "iii", "iv"} and len(tokens) > 2:
        last = tokens[-2]
    return f"{NICKNAMES.get(first, first)} {last}"


def _alias_map(aliases: dict[str, Any] | None) -> dict[str, str]:
    """`[youtube] speaker_aliases` ({"Nicholas Colas" = "Nick Colas"}): every spelling's key -> the name shown."""
    out = {}
    for alias, canonical in (aliases or {}).items():
        shown = clean(canonical) or str(canonical).strip()
        if not shown:
            continue
        for spelling in (alias, canonical):
            spelled = clean(spelling) or str(spelling).strip()
            if spelled:
                out[key(spelled)] = shown
    return out


class Names:
    """Resolves raw speaker names to one display name per person.

    The name shown for a person is their alias (if set), else the spelling the summaries use most. A surname
    alone ("Colas") counts only when exactly one known person has that surname; other one-word names are dropped."""

    def __init__(self, raw_names: Iterable[object], aliases: dict[str, Any] | None = None) -> None:
        self.aliases = _alias_map(aliases)
        spellings: dict[str, Counter] = {}
        for raw in raw_names:
            name = clean(raw)
            if name and len(key(name).split()) == 2:
                spellings.setdefault(key(name), Counter())[name] += 1
        for k, shown in self.aliases.items():
            if len(k.split()) == 2:
                spellings.setdefault(k, Counter())
        self.shown = {}
        for k, counts in spellings.items():
            if k in self.aliases:
                self.shown[k] = self.aliases[k]
            elif counts:
                self.shown[k] = sorted(counts.items(), key=lambda kv: (-kv[1], -len(kv[0]), kv[0]))[0][0]
        surnames: dict[str, set[str]] = {}
        for k in self.shown:
            surnames.setdefault(k.split()[-1], set()).add(k)
        self.by_surname = {s: next(iter(ks)) for s, ks in surnames.items() if len(ks) == 1}

    def resolve(self, raw: object) -> str:
        name = clean(raw)
        if not name:
            return ""
        k = key(name)
        if k in self.aliases:
            return self.aliases[k]
        if len(k.split()) == 1:
            full = self.by_surname.get(k)
            return self.shown.get(full, "") if full else ""
        return self.shown.get(k, name)

    def in_title(self, title: object, extra: Iterable[str] = ()) -> str:
        """The one known person whose full name is in the title ("" if none or several)."""
        def words(text: object) -> str:
            return " " + " ".join(re.sub(r"[^\w]+", " ", str(text or "").lower()).split()) + " "

        text = words(title)
        candidates = dict(self.shown)
        for person in extra:
            name = clean(person)
            if name and len(key(name).split()) == 2:
                candidates.setdefault(key(name), self.resolve(name) or name)
        found = {shown for k, shown in candidates.items() if words(shown) in text or words(k) in text}
        return next(iter(found)) if len(found) == 1 else ""


def view_speakers(takeaways: list[dict[str, Any]] | None, kind: str | None = "outlook") -> dict[str, str]:
    """{symbol: raw speaker} for the views `yt_summary.save` stores: per symbol, the first bullish or bearish
    takeaway of an outlook (the same choice save makes)."""
    from trade_ideas.youtube import yt_summary

    out: dict[str, str] = {}
    if kind not in (None, "outlook"):
        return out
    for item in takeaways or []:
        symbol = yt_summary.normalize_symbol(item.get("symbol", ""), item.get("instrument", ""))
        if symbol and item.get("direction") in ("bullish", "bearish") and symbol not in out:
            out[symbol] = str(item.get("speaker") or "")
    return out


def named_anyone(takeaways: list[dict[str, Any]] | None) -> bool:
    return any(str(item.get("speaker") or "").strip() for item in takeaways or [])


# ------------------------------------------------------------------ backfill for older summaries

_SCHEMA = """
CREATE TABLE IF NOT EXISTS yt_speaker_checks (
    video_id TEXT PRIMARY KEY,        -- older summary the backfill asked about (named or not)
    found    INTEGER NOT NULL,        -- takeaways that got a speaker
    model    TEXT NOT NULL,
    at       TEXT NOT NULL
);
"""

PROMPT = """You are given a YouTube video's title, channel, description and a saved summary of it: an
overview and numbered takeaways. For each takeaway, name the ONE person who gives that view, using only
what the title, description, overview or takeaway text say. Use their full name as written there
(e.g. "Nick Colas"). Answer "" when it doesn't say, when it could be more than one person, or when the
view is the channel's or the host's and the host isn't named. Never guess.

Return JSON: {"speakers": ["name or empty", ...]} with exactly one entry per takeaway, in order."""


class Speakers(BaseModel):
    speakers: list[str] = Field(default_factory=list)


def pending(path: Path) -> list[str]:
    """Summaries with views (scored calls) where no takeaway names a speaker and the backfill hasn't asked yet."""
    from trade_ideas.youtube import yt_summary

    with closing(medallion.connect(path)) as db:
        yt_summary.ensure_schema(db)
        db.executescript(_SCHEMA)
        rows = db.execute(
            "SELECT s.video_id, s.takeaways FROM yt_summaries s "
            "WHERE s.status = 'ok' AND s.kind = 'outlook' "
            "AND s.video_id IN (SELECT video_id FROM yt_views) "
            "AND s.video_id NOT IN (SELECT video_id FROM yt_speaker_checks) "
            "ORDER BY s.at DESC").fetchall()
    out = []
    for vid, takeaways in rows:
        try:
            items = json.loads(takeaways or "[]")
        except ValueError:
            continue
        if items and not named_anyone(items):
            out.append(vid)
    return out


def _request(title: str, channel: str, description: str, overview: str, items: list[dict[str, Any]]) -> str:
    lines = [f"Title: {title}", f"Channel: {channel}"]
    if description:
        lines.append(f"Description: {description[:1500]}")
    lines.append(f"Overview: {overview}")
    lines += [f"{i}. {item.get('instrument', '')}: {item.get('text', '')}" for i, item in enumerate(items, start=1)]
    return "\n".join(lines)


def ask_gemini(model: str, text: str) -> list[str]:
    from google.genai import types

    from trade_ideas.youtube import yt_summary

    response = yt_summary._generate(
        model=model, contents=text,
        config=types.GenerateContentConfig(system_instruction=PROMPT, response_mime_type="application/json",
                                           response_schema=Speakers, temperature=0.0))
    return Speakers.model_validate_json(response.text or "{}").speakers


def ask_ollama(model: str, text: str) -> list[str]:
    import os

    import requests

    base = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1").removesuffix("/").removesuffix("/v1")
    response = requests.post(f"{base}/api/chat", timeout=300, json={
        "model": model, "stream": False, "format": Speakers.model_json_schema(), "options": {"temperature": 0.0},
        "messages": [{"role": "system", "content": PROMPT}, {"role": "user", "content": text}],
    })
    response.raise_for_status()
    return Speakers.model_validate_json(response.json()["message"]["content"]).speakers


def backfill(path: Path, *, limit: int = 200, engine: str | None = None,
             ask: Callable[[str, str], list[str]] | None = None,
             log: Callable[[str], None] = lambda _m: None) -> dict[str, int]:
    """Ask the model who gave each takeaway of up to `limit` older summaries, from the saved text only (about
    2,000 tokens a video, no transcript). Names go into the summary's takeaways; empty answers are recorded
    too, so each video is asked once. With `[youtube] summary_engine = "local"` Ollama answers (free)."""
    cfg = settings.youtube()
    engine = engine or cfg.get("summary_engine", "gemini")
    if ask is None:
        ask = ask_ollama if engine == "local" else ask_gemini
    model = cfg["summary_local_model"] if engine == "local" else cfg["summary_model"]
    todo = pending(path)[: max(int(limit), 0)]
    counts = {"asked": 0, "named": 0, "failed": 0}
    for index, vid in enumerate(todo, start=1):
        with closing(medallion.connect(path)) as db:
            row = db.execute(
                "SELECT v.title, v.channel_title, v.description, s.overview, s.takeaways FROM yt_summaries s "
                "LEFT JOIN yt_videos v USING (video_id) WHERE s.video_id = ?", (vid,)).fetchone()
        if not row:
            continue
        title, channel, description, overview, takeaways = row
        items = json.loads(takeaways or "[]")
        try:
            names = ask(model, _request(title or "", channel or "", description or "", overview or "", items))
        except Exception as error:  # noqa: BLE001 - one bad answer must not stop the rest
            counts["failed"] += 1
            log(f"{index}/{len(todo)} ✗ {(title or vid)[:60]}: {type(error).__name__}: {error}"[:200])
            continue
        found = 0
        for item, name in zip(items, names):
            if not str(item.get("speaker") or "").strip() and clean(name):
                item["speaker"] = clean(name)
                found += 1
        with closing(medallion.connect(path)) as db:
            db.executescript(_SCHEMA)
            if found:
                db.execute("UPDATE yt_summaries SET takeaways = ? WHERE video_id = ?", (json.dumps(items), vid))
            db.execute("INSERT OR REPLACE INTO yt_speaker_checks(video_id, found, model, at) VALUES (?, ?, ?, ?)",
                       (vid, found, model, medallion.utc_now()))
            db.commit()
        counts["asked"] += 1
        counts["named"] += bool(found)
        log(f"{index}/{len(todo)} {'✓' if found else '–'} {(title or vid)[:70]}")
    return counts


def job(path: Path, args: dict[str, Any], log: Callable[[str], None]) -> tuple[str, str]:
    """Author scorecard's "Find speakers in older videos", as a background job (see trade_ideas.core.bg_jobs)."""
    counts = backfill(path, limit=int(args.get("limit", 200)), log=log)
    message = f"Asked about {counts['asked']} older videos; {counts['named']} now name their speakers."
    if counts["failed"]:
        message += f" {counts['failed']} failed."
    return ("success" if counts["asked"] or not counts["failed"] else "error"), message


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["backfill", "pending"])
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--engine", choices=["gemini", "local"], default=None)
    args = parser.parse_args(argv)
    path = settings.database_path()
    if args.action == "pending":
        print(len(pending(path)), "older summaries don't name their speakers")
        return 0
    print(backfill(path, limit=args.limit, engine=args.engine, log=print))
    return 0


if __name__ == "__main__":
    sys.exit(main())
