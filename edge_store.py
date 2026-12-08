"""Persistent edge-tool state: per-author tiers (mute list) and the paper-trade journal."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path
from typing import Any

import pandas as pd

import medallion
import setups

TIERS = ("tier1", "normal", "muted")
TIER_LABELS = {"tier1": "⭐ Tier 1", "normal": "Normal", "muted": "🔇 Muted"}
JOURNAL_COLUMNS = [
    "id", "created_at", "source", "author", "ticker", "side", "entry", "target", "stop",
    "url", "thesis", "status", "notes", "closed_at", "exit_price",
]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS author_prefs (
    source     TEXT NOT NULL CHECK (source IN ('x', 'stocktwits')),
    author     TEXT NOT NULL,
    tier       TEXT NOT NULL CHECK (tier IN ('tier1', 'normal', 'muted')),
    updated_at TEXT NOT NULL,
    PRIMARY KEY (source, author)
);
CREATE TABLE IF NOT EXISTS trade_journal (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    source     TEXT,
    author     TEXT,
    ticker     TEXT NOT NULL,
    side       TEXT NOT NULL CHECK (side IN ('long', 'short')),
    entry      REAL NOT NULL,
    target     REAL,
    stop       REAL,
    url        TEXT,
    thesis     TEXT,
    status     TEXT NOT NULL DEFAULT 'watching' CHECK (status IN ('watching', 'open', 'closed')),
    notes      TEXT,
    closed_at  TEXT,
    exit_price REAL
);
"""


def author_key(author: object) -> str:
    return str(author or "").strip().lstrip("@").lower()


def ensure_schema(database) -> None:
    present = database.execute(
        "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name IN ('author_prefs','trade_journal')"
    ).fetchone()[0]
    if present == 2:
        return
    database.executescript(_SCHEMA)
    database.commit()


# ------------------------------------------------------------------ author tiers


def set_tier(path: Path, source: str, author: object, tier: str) -> None:
    if tier not in TIERS:
        raise ValueError(f"tier must be one of {', '.join(TIERS)}")
    key = author_key(author)
    if not key:
        raise ValueError("author is required")
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        if tier == "normal":
            db.execute("DELETE FROM author_prefs WHERE source=? AND author=?", (source, key))
        else:
            db.execute(
                "INSERT OR REPLACE INTO author_prefs (source,author,tier,updated_at) VALUES (?,?,?,?)",
                (source, key, tier, medallion.utc_now()),
            )
        db.commit()


def tiers(path: Path) -> dict[tuple[str, str], str]:
    """``{(source, author_key): tier}`` for every non-normal author."""
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        return {(s, a): t for s, a, t in db.execute("SELECT source, author, tier FROM author_prefs")}


def muted_authors(path: Path) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {"x": set(), "stocktwits": set()}
    for (source, author), tier in tiers(path).items():
        if tier == "muted":
            out.setdefault(source, set()).add(author)
    return out


# ------------------------------------------------------------------ journal


def add_trade(
    path: Path,
    *,
    ticker: str,
    side: str,
    entry: float,
    target: float | None = None,
    stop: float | None = None,
    source: str | None = None,
    author: str | None = None,
    url: str | None = None,
    thesis: str | None = None,
    notes: str | None = None,
    status: str = "watching",
) -> int:
    symbol = setups.normalize_symbol(ticker)
    if symbol is None:
        raise ValueError("a valid ticker is required")
    if side not in ("long", "short"):
        raise ValueError("side must be long or short")
    sign = 1 if side == "long" else -1
    if not entry or entry <= 0:
        raise ValueError("entry must be a positive price")
    if target is not None and (target - entry) * sign <= 0:
        raise ValueError("target must be beyond entry in the trade direction")
    if stop is not None and (entry - stop) * sign <= 0:
        raise ValueError("stop must be on the losing side of entry")
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        if url:
            duplicate = db.execute(
                "SELECT id FROM trade_journal WHERE url=? AND ticker=? AND status!='closed'", (url, symbol)
            ).fetchone()
            if duplicate:
                return int(duplicate[0])
        cursor = db.execute(
            "INSERT INTO trade_journal (created_at,source,author,ticker,side,entry,target,stop,url,thesis,status,notes) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (medallion.utc_now(), source, author, symbol, side, entry, target, stop, url, thesis, status, notes),
        )
        db.commit()
        return int(cursor.lastrowid)


def update_trade(path: Path, trade_id: int, *, status: str | None = None, notes: str | None = None,
                 exit_price: float | None = None) -> None:
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        if status is not None:
            if status not in ("watching", "open", "closed"):
                raise ValueError("invalid status")
            closed_at = medallion.utc_now() if status == "closed" else None
            db.execute(
                "UPDATE trade_journal SET status=?, closed_at=?, exit_price=COALESCE(?, exit_price) WHERE id=?",
                (status, closed_at, exit_price, trade_id),
            )
        if notes is not None:
            db.execute("UPDATE trade_journal SET notes=? WHERE id=?", (notes, trade_id))
        db.commit()


def delete_trade(path: Path, trade_id: int) -> None:
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        db.execute("DELETE FROM trade_journal WHERE id=?", (trade_id,))
        db.commit()


def journal(path: Path) -> pd.DataFrame:
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        return pd.read_sql_query(
            f"SELECT {', '.join(JOURNAL_COLUMNS)} FROM trade_journal ORDER BY "
            "CASE status WHEN 'open' THEN 0 WHEN 'watching' THEN 1 ELSE 2 END, id DESC",
            db,
        )


def evaluate_journal(entries: pd.DataFrame, bars: pd.DataFrame, quotes: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """Replay each tracked plan over bars since it was logged and mark its outcome and P&L."""
    if entries.empty:
        return entries.assign(price=None, outcome=None, pnl_pct=None, r_multiple=None, alert=None)
    by_symbol = {s: g.sort_values("bar_date") for s, g in bars.groupby("symbol")} if not bars.empty else {}
    rows: list[dict[str, Any]] = []
    for entry in entries.itertuples(index=False):
        sign = 1 if entry.side == "long" else -1
        group = by_symbol.get(entry.ticker)
        since = group[group["bar_date"] >= str(entry.created_at)[:10]] if group is not None else None
        price = (quotes.get(entry.ticker) or {}).get("price")
        if entry.status == "closed" and pd.notna(entry.exit_price):
            outcome, exit_px = "Closed", float(entry.exit_price)
        else:
            outcome, exit_px = "No data", None
            if since is not None and not since.empty:
                outcome = "Not triggered"
                entered = False
                for bar in since.itertuples(index=False):
                    if not entered:
                        if bar.low is not None and bar.high is not None and bar.low <= entry.entry <= bar.high:
                            entered = True
                        else:
                            continue
                    stop_hit = pd.notna(entry.stop) and (bar.low <= entry.stop if sign > 0 else bar.high >= entry.stop)
                    target_hit = pd.notna(entry.target) and (
                        bar.high >= entry.target if sign > 0 else bar.low <= entry.target
                    )
                    if stop_hit:
                        outcome, exit_px = "Stopped out", float(entry.stop)
                        break
                    if target_hit:
                        outcome, exit_px = "Target hit", float(entry.target)
                        break
                    outcome = "Open"
        mark = exit_px if exit_px is not None else (price if outcome == "Open" else None)
        pnl = (mark / entry.entry - 1) * sign * 100 if mark else None
        risk_pct = (entry.entry - entry.stop) * sign / entry.entry * 100 if pd.notna(entry.stop) else None
        r_mult = pnl / risk_pct if pnl is not None and risk_pct else None
        setup = setups.evaluate(entry.side, entry.entry, entry.target, entry.stop, price)
        alert = None
        if entry.status != "closed":
            if outcome in ("Stopped out", "Target hit"):
                alert = f"{outcome} — close the journal entry"
            elif outcome == "Not triggered" and setup.state == "At entry":
                alert = "Price is at your entry"
        rows.append(
            {
                "price": price,
                "outcome": outcome,
                "pnl_pct": None if pnl is None else round(pnl, 2),
                "r_multiple": None if r_mult is None else round(r_mult, 2),
                "alert": alert,
            }
        )
    return pd.concat([entries.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
