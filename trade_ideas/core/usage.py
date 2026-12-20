"""Which parts of the app you actually use, so you can decide what to keep, learn or drop. Stays on this PC.

What is recorded (`app_usage` in the database), from app.py around every page run:

* **visit**: you opened a page (a new page in this browser session, not every rerun);
* **action**: you used a control on it: a button, filter, slider or box whose value changed since the last run,
  named by its key (e.g. ``yt_sync`` is YouTube's "Sync now"). Controls without a key aren't named, but the page
  still counts as used;
* **question**: you asked the page's 🤖 assistant something (a sign the page needs explaining).

Nothing is recorded about what a page shows or what you typed: only page names, control keys and times.
`summary()` turns it into one row per page with a suggestion; your keep / learn / drop choices are kept in
`app_feature_decisions`, and pages you drop are hidden from the sidebar (the Usage page brings them back).
"""

from __future__ import annotations

import uuid
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

from trade_ideas.core import medallion
from trade_ideas.core import settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS app_usage (
    id      INTEGER PRIMARY KEY AUTOINCREMENT,
    at      TEXT NOT NULL,
    session TEXT NOT NULL,
    page    TEXT NOT NULL,
    kind    TEXT NOT NULL CHECK (kind IN ('visit', 'action', 'question')),
    name    TEXT
);
CREATE INDEX IF NOT EXISTS idx_app_usage_page_at ON app_usage(page, at);
CREATE TABLE IF NOT EXISTS app_feature_decisions (
    page     TEXT PRIMARY KEY,
    decision TEXT NOT NULL CHECK (decision IN ('keep', 'learn', 'drop')),
    at       TEXT NOT NULL
);
"""
DECISIONS = ("keep", "learn", "drop")
# Session-state keys that are the app's own plumbing, not you using a feature.
_IGNORE_PREFIXES = ("_", "FormSubmitter:", "assistant_", "$$")
_IGNORE_KEYS = {"source_toggle", "last_page"}
_SNAPSHOT = "_usage_snapshot"
_PAGE = "_usage_page"
_SESSION = "_usage_session"


def ensure_schema(db) -> None:
    db.executescript(SCHEMA)


def enabled() -> bool:
    return bool(settings.usage()["enabled"])


def _simple(value: Any) -> bool:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return True
    return isinstance(value, (tuple, list)) and len(value) <= 50 and all(
        isinstance(v, (str, int, float, bool)) or v is None for v in value)


def snapshot(state: Any) -> dict[str, Any]:
    """The values of your controls (simple values only; the app's own keys left out)."""
    out = {}
    for key in list(state.keys()):
        name = str(key)
        if name in _IGNORE_KEYS or name.startswith(_IGNORE_PREFIXES):
            continue
        try:
            value = state[key]
        except Exception:  # noqa: BLE001 - a key removed mid-run
            continue
        if _simple(value):
            out[name] = list(value) if isinstance(value, tuple) else value
    return out


def used_controls(before: dict[str, Any] | None, now: dict[str, Any]) -> list[str]:
    """Controls you used since the last run: values that changed, and buttons pressed this run (True)."""
    if before is None:
        return []
    return sorted(key for key, value in now.items()
                  if (key in before and before[key] != value) or (value is True and before.get(key) is not True))


def record(path: Path, session: str, page: str, kind: str, names: Iterable[str | None] = (None,),
           *, now: datetime | None = None) -> None:
    stamp = (now or datetime.now(timezone.utc)).isoformat(timespec="seconds")
    rows = [(stamp, session, page, kind, name) for name in names]
    if not rows:
        return
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        db.executemany("INSERT INTO app_usage(at, session, page, kind, name) VALUES (?, ?, ?, ?, ?)", rows)
        db.commit()


def before_page(state: Any, page: str) -> None:
    """Call before a page runs: records the visit (if the page changed) and the controls you used."""
    if not enabled():
        return
    session = state.setdefault(_SESSION, uuid.uuid4().hex[:12])
    path = settings.database_path()
    if state.get(_PAGE) != page:
        state[_PAGE] = page
        record(path, session, page, "visit")
        return  # what changed came from switching pages, not from using this one
    used = used_controls(state.get(_SNAPSHOT), snapshot(state))
    if used:
        record(path, session, page, "action", used)


def after_page(state: Any) -> None:
    """Call after a page ran (also when it stopped early): remembers the controls' values for the next run."""
    if enabled():
        state[_SNAPSHOT] = snapshot(state)


def question(state: Any, page: str) -> None:
    """You asked the page's assistant something."""
    if enabled():
        record(settings.database_path(), state.setdefault(_SESSION, uuid.uuid4().hex[:12]), page, "question")


def decisions(path: Path) -> dict[str, str]:
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        return dict(db.execute("SELECT page, decision FROM app_feature_decisions"))


def decide(path: Path, page: str, decision: str | None) -> None:
    """Remember keep / learn / drop for a page; None forgets the choice."""
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        if decision is None:
            db.execute("DELETE FROM app_feature_decisions WHERE page = ?", (page,))
        elif decision in DECISIONS:
            db.execute("INSERT INTO app_feature_decisions(page, decision, at) VALUES (?, ?, ?) "
                       "ON CONFLICT(page) DO UPDATE SET decision = excluded.decision, at = excluded.at",
                       (page, decision, medallion.utc_now()))
        db.commit()


def hidden_pages(path: Path) -> set[str]:
    """Pages you dropped: left out of the sidebar (still reachable from the Usage page)."""
    try:
        return {page for page, decision in decisions(path).items() if decision == "drop"}
    except Exception:  # noqa: BLE001 - never let this break the sidebar
        return set()


def suggestion(visits: int, days_used: int, actions: int, questions: int, *, tracked_days: float, window: int) -> str:
    """A plain suggestion from how a page was used over the window."""
    if tracked_days < min(7, window):
        return "⏳ Too early to tell"
    if visits == 0:
        return "🗑️ Unused: drop it, or learn it if it sounds useful"
    if questions >= 2 and days_used <= 2:
        return "🎓 Learn it: you opened it and had questions"
    if days_used <= 1 and actions == 0:
        return "🎓 Learn it: opened but never used"
    if days_used >= max(3, window // 7):
        return "✅ Keep: you use it regularly"
    return "🤏 Rarely used"


def summary(path: Path, catalog: list[dict[str, str]], *, days: int = 30,
            now: datetime | None = None) -> list[dict[str, Any]]:
    """One row per page (every page in `catalog`, used or not): use over the last `days` and a suggestion."""
    moment = now or datetime.now(timezone.utc)
    since = (moment - timedelta(days=days)).isoformat(timespec="seconds")
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        first = db.execute("SELECT MIN(at) FROM app_usage").fetchone()[0]
        stats = {row[0]: row[1:] for row in db.execute(
            "SELECT page, SUM(kind = 'visit'), COUNT(DISTINCT substr(at, 1, 10)), SUM(kind = 'action'), "
            "SUM(kind = 'question'), MAX(at) FROM app_usage WHERE at >= ? GROUP BY page", (since,))}
        controls = {}
        for page, name, count in db.execute(
                "SELECT page, name, COUNT(*) FROM app_usage WHERE kind = 'action' AND at >= ? AND name IS NOT NULL "
                "GROUP BY page, name ORDER BY COUNT(*) DESC", (since,)):
            controls.setdefault(page, []).append(f"{name} ×{count}")
        chosen = dict(db.execute("SELECT page, decision FROM app_feature_decisions"))
    started = datetime.fromisoformat(first) if first else moment
    tracked_days = (moment - started).total_seconds() / 86400
    known = {item["page"] for item in catalog}
    rows = []
    for item in [*catalog, *({"page": p, "title": p, "section": "?"} for p in stats if p not in known)]:
        visits, days_used, actions, questions, last = stats.get(item["page"], (0, 0, 0, 0, None))
        rows.append({
            "section": item.get("section", ""), "title": item.get("title", item["page"]), "page": item["page"],
            "visits": int(visits or 0), "days_used": int(days_used or 0), "actions": int(actions or 0),
            "questions": int(questions or 0), "last_used": last,
            "top_controls": ", ".join(controls.get(item["page"], [])[:5]),
            "suggestion": suggestion(int(visits or 0), int(days_used or 0), int(actions or 0), int(questions or 0),
                                     tracked_days=tracked_days, window=days),
            "decision": chosen.get(item["page"], ""),
        })
    return rows
