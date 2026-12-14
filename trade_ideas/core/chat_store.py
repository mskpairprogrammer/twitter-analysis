"""Saved Gemini chat conversations (Combined ideas page), kept for `[chat] retention_days`.

Each conversation has a stable id, so it can be opened from a link (``/chat-history?id=<id>``).
Attached chart images are stored with the messages so a saved chat reads exactly as it was.
Anything older than the retention period (by last activity) is deleted the next time a chat is
saved or the history is opened.
"""

from __future__ import annotations

import uuid
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from trade_ideas.core import medallion
from trade_ideas.core import settings

_SCHEMA = """
CREATE TABLE IF NOT EXISTS chat_conversations (
    id         TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    title      TEXT NOT NULL,
    model      TEXT
);
CREATE TABLE IF NOT EXISTS chat_messages (
    conversation_id TEXT NOT NULL REFERENCES chat_conversations(id) ON DELETE CASCADE,
    seq             INTEGER NOT NULL,
    role            TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    text            TEXT,
    model           TEXT,
    created_at      TEXT NOT NULL,
    PRIMARY KEY (conversation_id, seq)
);
CREATE TABLE IF NOT EXISTS chat_images (
    conversation_id TEXT NOT NULL,
    seq             INTEGER NOT NULL,
    position        INTEGER NOT NULL,
    name            TEXT,
    mime            TEXT,
    data            BLOB NOT NULL,
    PRIMARY KEY (conversation_id, seq, position)
);
CREATE INDEX IF NOT EXISTS idx_chat_conversations_updated ON chat_conversations(updated_at);
"""
_TITLE_LENGTH = 80


def retention_days() -> int:
    try:
        return max(int(settings.section("chat").get("retention_days", 30)), 1)
    except KeyError:
        return 30


def ensure_schema(database) -> None:
    present = database.execute(
        "SELECT COUNT(*) FROM sqlite_master WHERE type='table' "
        "AND name IN ('chat_conversations','chat_messages','chat_images')"
    ).fetchone()[0]
    if present == 3:
        return
    database.executescript(_SCHEMA)
    database.commit()


def _title(text: str, images: int) -> str:
    line = " ".join((text or "").split())
    if not line:
        return f"Chart question ({images} image{'s' if images != 1 else ''})"
    return line if len(line) <= _TITLE_LENGTH else line[: _TITLE_LENGTH - 1].rstrip() + "…"


def purge(path: Path, days: int | None = None, now: datetime | None = None) -> int:
    """Delete conversations with no activity in the last `days` days; returns how many."""
    days = retention_days() if days is None else days
    cutoff = ((now or datetime.now(timezone.utc)) - timedelta(days=days)).isoformat(timespec="seconds")
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        old = [r[0] for r in db.execute("SELECT id FROM chat_conversations WHERE updated_at < ?", (cutoff,))]
        for table, column in (("chat_images", "conversation_id"), ("chat_messages", "conversation_id"),
                              ("chat_conversations", "id")):
            db.executemany(f"DELETE FROM {table} WHERE {column} = ?", [(i,) for i in old])
        db.commit()
    return len(old)


def save_turn(
    path: Path,
    conversation_id: str | None,
    *,
    role: str,
    text: str,
    images: list[tuple[str, str, bytes]] | None = None,
    model: str | None = None,
    now: datetime | None = None,
    title: str | None = None,
) -> str:
    """Append one message, creating the conversation on its first message. Returns the conversation id."""
    stamp = (now or datetime.now(timezone.utc)).isoformat(timespec="seconds")
    images = images or []
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        if conversation_id is None or not db.execute(
            "SELECT 1 FROM chat_conversations WHERE id=?", (conversation_id,)
        ).fetchone():
            conversation_id = conversation_id or uuid.uuid4().hex[:12]
            db.execute(
                "INSERT INTO chat_conversations (id, created_at, updated_at, title, model) VALUES (?,?,?,?,?)",
                (conversation_id, stamp, stamp, _title(title or text, len(images)), model),
            )
        seq = db.execute(
            "SELECT COALESCE(MAX(seq), 0) + 1 FROM chat_messages WHERE conversation_id=?", (conversation_id,)
        ).fetchone()[0]
        db.execute(
            "INSERT INTO chat_messages (conversation_id, seq, role, text, model, created_at) VALUES (?,?,?,?,?,?)",
            (conversation_id, seq, role, text, model, stamp),
        )
        db.executemany(
            "INSERT INTO chat_images (conversation_id, seq, position, name, mime, data) VALUES (?,?,?,?,?,?)",
            [(conversation_id, seq, i, name, mime, raw) for i, (name, mime, raw) in enumerate(images)],
        )
        db.execute(
            "UPDATE chat_conversations SET updated_at=?, model=COALESCE(?, model) WHERE id=?",
            (stamp, model, conversation_id),
        )
        db.commit()
    return conversation_id


def conversations(path: Path, search: str = "") -> list[dict[str, Any]]:
    """Saved conversations, newest activity first (after removing expired ones)."""
    purge(path)
    like = f"%{search.strip()}%"
    with closing(medallion.connect(path)) as db:
        rows = db.execute(
            "SELECT c.id, c.created_at, c.updated_at, c.title, c.model, COUNT(m.seq) "
            "FROM chat_conversations c LEFT JOIN chat_messages m ON m.conversation_id = c.id "
            "WHERE ? = '%%' OR c.title LIKE ? OR c.id IN "
            "(SELECT conversation_id FROM chat_messages WHERE text LIKE ?) "
            "GROUP BY c.id ORDER BY c.updated_at DESC",
            (like, like, like),
        ).fetchall()
    keys = ("id", "created_at", "updated_at", "title", "model", "messages")
    return [dict(zip(keys, row)) for row in rows]


def load(path: Path, conversation_id: str) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """``(conversation, messages)``; messages use the chat page's turn format (role, text, images, model)."""
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        head = db.execute(
            "SELECT id, created_at, updated_at, title, model FROM chat_conversations WHERE id=?", (conversation_id,)
        ).fetchone()
        if head is None:
            return None, []
        images: dict[int, list[tuple[str, str, bytes]]] = {}
        for seq, name, mime, data in db.execute(
            "SELECT seq, name, mime, data FROM chat_images WHERE conversation_id=? ORDER BY seq, position",
            (conversation_id,),
        ):
            images.setdefault(seq, []).append((name, mime, bytes(data)))
        messages = [
            {"role": role, "text": text or "", "model": model, "created_at": created, "images": images.get(seq, [])}
            for seq, role, text, model, created in db.execute(
                "SELECT seq, role, text, model, created_at FROM chat_messages WHERE conversation_id=? ORDER BY seq",
                (conversation_id,),
            )
        ]
    return dict(zip(("id", "created_at", "updated_at", "title", "model"), head)), messages


def delete(path: Path, conversation_id: str) -> None:
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        for table, column in (("chat_images", "conversation_id"), ("chat_messages", "conversation_id"),
                              ("chat_conversations", "id")):
            db.execute(f"DELETE FROM {table} WHERE {column}=?", (conversation_id,))
        db.commit()


PAGE_FILE = "trade_ideas/pages/combined/chat_history_page.py"
PAGE_URL = "chat-history"


def show_link(container: Any, label: str, conversation_id: str | None = None) -> None:
    """In-app link to the Chat history page (one chat when an id is given); same tab, bookmarkable URL.

    Falls back to a plain markdown link when the page isn't registered (a page run on its own).
    """
    from streamlit.errors import StreamlitAPIException

    params = {"id": conversation_id} if conversation_id else None
    try:
        container.page_link(PAGE_FILE, label=label, query_params=params)
    except (StreamlitAPIException, KeyError):
        suffix = f"?id={conversation_id}" if conversation_id else ""
        container.markdown(f"[{label}](/{PAGE_URL}{suffix})")
