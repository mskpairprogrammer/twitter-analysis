"""Small settings that belong to this PC, not to the public repository: folder and file paths you pick in the app.

They live in the app database (git-ignored), in ``local_prefs``. config.toml is committed, so a path like your
screenshot folder or a broker export never goes there."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path

from trade_ideas.core import medallion

SCREENSHOT_FOLDER = "screenshot_folder"
MORNINGSTAR_CSV = "morningstar_csv"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS local_prefs (
    key        TEXT PRIMARY KEY,
    value      TEXT NOT NULL,
    updated_at TEXT NOT NULL
)
"""


def get(path: Path, key: str, default: str = "") -> str:
    with closing(medallion.connect(path)) as db:
        db.execute(_SCHEMA)
        row = db.execute("SELECT value FROM local_prefs WHERE key = ?", (key,)).fetchone()
    return row[0] if row else default


def put(path: Path, key: str, value: str) -> None:
    """Save `value` under `key`; an empty value removes it."""
    with closing(medallion.connect(path)) as db:
        db.execute(_SCHEMA)
        if value:
            db.execute("INSERT INTO local_prefs (key, value, updated_at) VALUES (?, ?, ?) ON CONFLICT(key) DO UPDATE "
                       "SET value = excluded.value, updated_at = excluded.updated_at", (key, value, medallion.utc_now()))
        else:
            db.execute("DELETE FROM local_prefs WHERE key = ?", (key,))
        db.commit()
