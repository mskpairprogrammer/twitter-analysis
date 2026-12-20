"""Persistent edge-tool state: per-author tiers (mute list) and the paper-trade journal."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path
from typing import Any

import pandas as pd

from trade_ideas.core import medallion
from trade_ideas.edge import setups

TIERS = ("tier1", "normal", "muted")
TIER_LABELS = {"tier1": "⭐ Tier 1", "normal": "Normal", "muted": "🔇 Muted"}
JOURNAL_COLUMNS = [
    "id", "created_at", "source", "author", "ticker", "side", "entry", "target", "stop",
    "url", "thesis", "status", "notes", "closed_at", "exit_price", "shares",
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
    exit_price REAL,
    shares     INTEGER
);
"""


def author_key(author: object) -> str:
    return str(author or "").strip().lstrip("@").lower()


def ensure_schema(database) -> None:
    present = database.execute(
        "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name IN ('author_prefs','trade_journal')"
    ).fetchone()[0]
    if present != 2:
        database.executescript(_SCHEMA)
        database.commit()
    # Journals made before shares were saved get the column (empty: sized from the stop until set).
    if "shares" not in {row[1] for row in database.execute("PRAGMA table_info(trade_journal)")}:
        database.execute("ALTER TABLE trade_journal ADD COLUMN shares INTEGER")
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
    shares: int | None = None,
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
    if status not in ("watching", "open"):
        raise ValueError("a new trade is watching or open")
    if shares is not None and int(shares) < 0:
        raise ValueError("shares can't be negative")
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        if url:
            duplicate = db.execute(
                "SELECT id, status FROM trade_journal WHERE url=? AND ticker=? AND status!='closed'", (url, symbol)
            ).fetchone()
            if duplicate:
                if status == "open" and duplicate[1] == "watching":
                    # Taking an idea that was only being watched (an auto-journaled pick, say) opens it.
                    db.execute("UPDATE trade_journal SET status='open', shares=COALESCE(?, shares) WHERE id=?",
                               (shares, duplicate[0]))
                    db.commit()
                return int(duplicate[0])
        cursor = db.execute(
            "INSERT INTO trade_journal (created_at,source,author,ticker,side,entry,target,stop,url,thesis,status,notes,"
            "shares) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (medallion.utc_now(), source, author, symbol, side, entry, target, stop, url, thesis, status, notes,
             None if shares is None else int(shares)),
        )
        db.commit()
        return int(cursor.lastrowid)


def update_trade(path: Path, trade_id: int, *, status: str | None = None, notes: str | None = None,
                 exit_price: float | None = None, shares: int | None = None) -> None:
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
        if shares is not None:
            if int(shares) < 0:
                raise ValueError("shares can't be negative")
            db.execute("UPDATE trade_journal SET shares=? WHERE id=?", (int(shares), trade_id))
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


def evaluate_journal(entries: pd.DataFrame, bars: pd.DataFrame, quotes: dict[str, dict[str, Any]],
                     calendar: Any = None, today: str | None = None) -> pd.DataFrame:
    """Replay each tracked plan over bars since it was logged and mark its outcome and P&L.

    With `calendar` (``hold_risk.Calendar``), ``earnings`` notes a report coming while a trade is still
    live, or one a finished trade was held through, and a live open trade with a report ahead gets an alert.
    """
    if entries.empty:
        return entries.assign(price=None, outcome=None, pnl_pct=None, r_multiple=None, alert=None, earnings=None)
    by_symbol = {s: g.sort_values("bar_date") for s, g in bars.groupby("symbol")} if not bars.empty else {}
    rows: list[dict[str, Any]] = []
    for entry in entries.itertuples(index=False):
        sign = 1 if entry.side == "long" else -1
        group = by_symbol.get(entry.ticker)
        price = (quotes.get(entry.ticker) or {}).get("price")
        result = None
        if entry.status == "closed" and pd.notna(entry.exit_price):
            outcome, exit_px = "Closed", float(entry.exit_price)
        else:
            outcome, exit_px = "No data", None
            result = setups.replay_plan(
                group, entry.side, entry.entry,
                None if pd.isna(entry.target) else float(entry.target),
                None if pd.isna(entry.stop) else float(entry.stop),
                setups.replay_start(entry.created_at),
            )
            outcome, exit_px = result.outcome, result.exit_px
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
        note = _journal_earnings(entry, outcome, result, calendar, today)
        if alert is None and note and outcome == "Open" and entry.status != "closed" and "while you hold" in note:
            alert = f"{note}: a gap on the report can jump past your stop"
        rows.append(
            {
                "price": price,
                "outcome": outcome,
                "pnl_pct": None if pnl is None else round(pnl, 2),
                "r_multiple": None if r_mult is None else round(r_mult, 2),
                "alert": alert,
                "earnings": note,
            }
        )
    return pd.concat([entries.reset_index(drop=True), pd.DataFrame(rows)], axis=1)


def _journal_earnings(entry: Any, outcome: str, result: Any, calendar: Any, today: str | None) -> str | None:
    """A report ahead of a live trade, or one a replayed trade was held through."""
    if calendar is None:
        return None
    from datetime import date

    from trade_ideas.edge import hold_risk

    today = today or date.today().isoformat()
    if entry.status != "closed" and outcome in ("Open", "Not triggered"):
        ahead = calendar.next_report(entry.ticker, today, hold_risk.earnings_window_days())
        if ahead:
            return (f"Earnings {ahead} while you hold it" if outcome == "Open"
                    else f"Earnings {ahead} inside the hold if it fills")
    if result is not None and result.fill_date and outcome != "Not triggered":
        crossed = calendar.crossing(entry.ticker, result.fill_date, result.last_date)
        if crossed == hold_risk.UNKNOWN:
            return "Earnings not checked (calendar not saved for these dates)"
        if crossed:
            return f"Held through earnings {crossed}"
    return None
