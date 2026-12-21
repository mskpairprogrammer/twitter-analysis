"""Persistent edge-tool state: per-author tiers (mute list) and the paper-trade journal."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path
from typing import Any

import pandas as pd

from trade_ideas.core import medallion
from trade_ideas.core import settings
from trade_ideas.edge import setups

TIERS = ("tier1", "normal", "muted")
TIER_LABELS = {"tier1": "⭐ Tier 1", "normal": "Normal", "muted": "🔇 Muted"}
JOURNAL_COLUMNS = [
    "id", "created_at", "source", "author", "ticker", "side", "entry", "target", "stop",
    "url", "thesis", "status", "notes", "closed_at", "exit_price", "shares", "initial_stop", "levels_set_at",
]
# Notes that mark how an entry got into the journal (risk.log_decision and idea_tracker.auto_journal write them).
TAKEN_WAITING = "taken (waiting for entry)"
AUTO = "auto:"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS author_prefs (
    source     TEXT NOT NULL CHECK (source IN ('x', 'stocktwits', 'tradingview')),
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
    _allow_tradingview_tiers(database)
    # Journals made before shares were saved get the column (empty: sized from the stop until set).
    columns = {row[1] for row in database.execute("PRAGMA table_info(trade_journal)")}
    if "shares" not in columns:
        database.execute("ALTER TABLE trade_journal ADD COLUMN shares INTEGER")
        database.commit()
    # A moved stop or target: the first stop (R is measured against it) and when the levels last changed (the
    # replay uses the old levels before that day and the new ones from it).
    for column, kind in (("initial_stop", "REAL"), ("levels_set_at", "TEXT")):
        if column not in columns:
            database.execute(f"ALTER TABLE trade_journal ADD COLUMN {column} {kind}")
            database.commit()


def _allow_tradingview_tiers(database) -> None:
    """Databases made before TradingView authors could be starred or muted only accept X and Stocktwits in
    author_prefs: rebuild the table once with the wider check, keeping every row."""
    sql = database.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name='author_prefs'").fetchone()
    if not sql or "tradingview" in sql[0]:
        return
    database.executescript(
        """
        BEGIN;
        ALTER TABLE author_prefs RENAME TO author_prefs_old;
        CREATE TABLE author_prefs (
            source     TEXT NOT NULL CHECK (source IN ('x', 'stocktwits', 'tradingview')),
            author     TEXT NOT NULL,
            tier       TEXT NOT NULL CHECK (tier IN ('tier1', 'normal', 'muted')),
            updated_at TEXT NOT NULL,
            PRIMARY KEY (source, author)
        );
        INSERT INTO author_prefs SELECT source, author, tier, updated_at FROM author_prefs_old;
        DROP TABLE author_prefs_old;
        COMMIT;
        """
    )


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
    out: dict[str, set[str]] = {"x": set(), "stocktwits": set(), "tradingview": set()}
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
                    db.execute("UPDATE trade_journal SET status='open', shares=COALESCE(?, shares), "
                               "notes=COALESCE(?, notes) WHERE id=?", (shares, notes, duplicate[0]))
                    db.commit()
                elif status == "watching" and duplicate[1] == "watching" and notes:
                    # Taking a watched pick before price reaches its entry: it's yours now (not an auto pick that
                    # settles by itself), waiting for its fill.
                    db.execute("UPDATE trade_journal SET shares=COALESCE(?, shares), notes=? WHERE id=?",
                               (shares, notes, duplicate[0]))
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
                 exit_price: float | None = None, shares: int | None = None, stop: float | None = None,
                 target: float | None = None, now: str | None = None) -> None:
    """Change a journal entry. A new `stop` or `target` (a trailed stop, say) counts from today: the replay keeps
    the old levels before today, and R stays measured against the first stop."""
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        if stop is not None or target is not None:
            row = db.execute("SELECT side, entry, stop, target FROM trade_journal WHERE id=?", (trade_id,)).fetchone()
            if row is None:
                raise ValueError("no such journal entry")
            side, entry, old_stop, old_target = row
            sign = 1 if side == "long" else -1
            new_stop = old_stop if stop is None else float(stop)
            new_target = old_target if target is None else float(target)
            if new_target is not None and (new_target - entry) * sign <= 0:
                raise ValueError("target must be beyond entry in the trade direction")
            if new_stop is not None and new_target is not None and (new_target - new_stop) * sign <= 0:
                raise ValueError("stop must be on the losing side of the target")
            if new_stop != old_stop or new_target != old_target:
                db.execute("UPDATE trade_journal SET initial_stop=COALESCE(initial_stop, stop), stop=?, target=?, "
                           "levels_set_at=? WHERE id=?", (new_stop, new_target, now or medallion.utc_now(), trade_id))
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
            result = replay_entry(group, entry)
            outcome, exit_px = result.outcome, result.exit_px
        mark = exit_px if exit_px is not None else (price if outcome == "Open" else None)
        pnl = (mark / entry.entry - 1) * sign * 100 if mark else None
        first_stop = _first_stop(entry)
        risk_pct = (entry.entry - first_stop) * sign / entry.entry * 100 if first_stop is not None else None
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
                "exit_px": exit_px,
            }
        )
    return pd.concat([entries.reset_index(drop=True), pd.DataFrame(rows)], axis=1)


def _num(value) -> float | None:
    return None if value is None or pd.isna(value) else float(value)


def _first_stop(entry: Any) -> float | None:
    """The stop R is measured against: the first one, when the stop was moved since."""
    first = _num(getattr(entry, "initial_stop", None))
    return first if first is not None else _num(entry.stop)


def replay_entry(bars: pd.DataFrame | None, entry: Any, *, fill_within: int | None = None,
                 hold_for: int | None = None) -> setups.PlanResult:
    """Replay a journal entry. Levels moved on a later day (``levels_set_at``) apply from that day: before it the
    first stop and the old target count, so a stop trailed up today never "hits" on a dip from last week."""
    target, stop = _num(entry.target), _num(entry.stop)
    start = setups.replay_start(entry.created_at)
    moved = getattr(entry, "levels_set_at", None)
    if not moved or pd.isna(moved) or bars is None or bars.empty:
        return setups.replay_plan(bars, entry.side, entry.entry, target, stop, start,
                                  fill_within=fill_within, hold_for=hold_for)
    switch = max(start, setups.replay_start(moved))
    before = bars[bars["bar_date"] < switch]
    # The old target isn't saved; before the move only the first stop can end the trade (a target hit before the
    # move would have been closed, not moved).
    first = setups.replay_plan(before, entry.side, entry.entry, None, _first_stop(entry), start,
                               fill_within=fill_within)
    if first.outcome in ("Stopped out", "Target hit"):
        return first
    after = bars[bars["bar_date"] >= switch].sort_values("bar_date")
    if first.fill_date is None:  # not filled before the move: replay the new plan from the move on
        return setups.replay_plan(after, entry.side, entry.entry, target, stop, switch,
                                  fill_within=fill_within, hold_for=hold_for)
    sign = 1 if entry.side == "long" else -1
    held, last_date = first.bars_held or 0, first.last_date
    for bar in after.itertuples(index=False):
        if pd.isna(bar.low) or pd.isna(bar.high):
            continue
        held += 1
        day = str(bar.bar_date)
        if stop is not None and (bar.low <= stop if sign > 0 else bar.high >= stop):
            return setups.PlanResult("Stopped out", setups.stop_exit(sign, stop, getattr(bar, "open", None), True),
                                     first.fill_date, held, day)
        if target is not None and (bar.high >= target if sign > 0 else bar.low <= target):
            return setups.PlanResult("Target hit", target, first.fill_date, held, day)
        last_date = day
        if hold_for is not None and held >= hold_for:
            return setups.PlanResult("Timed out", float(bar.close), first.fill_date, held, day)
    return setups.PlanResult("Open", None, first.fill_date, held, last_date)


def settle(path: Path, bars: pd.DataFrame, quotes: dict[str, dict[str, Any]], calendar: Any = None,
           today: str | None = None, *, fill_within: int | None = None, hold_for: int | None = None,
           ) -> tuple[pd.DataFrame, list[str]]:
    """Bring the journal up to date with prices, then evaluate it. Returns (evaluated journal, what changed).

    * A setup you took before price reached its entry (status watching, notes start "taken (waiting…") turns
      **open** once a bar fills the entry, so it counts as money at risk only from then on.
    * An auto-journaled pick (notes start "auto:", still watching) **closes by itself** when its plan ends the way
      the scorecards replay plans: target or stop hit, timed out after `[edge] plan_hold_bars`, or never filled
      within `plan_fill_bars`. Those are the app's paper picks, not your trades, so they shouldn't wait for you.
    Trades you opened yourself never change here."""
    cfg = settings.edge()
    fill_within = int(cfg["plan_fill_bars"]) if fill_within is None else fill_within
    hold_for = int(cfg["plan_hold_bars"]) if hold_for is None else hold_for
    entries = journal(path)
    by_symbol = {s: g.sort_values("bar_date") for s, g in bars.groupby("symbol")} if not bars.empty else {}
    changes: list[str] = []
    for entry in entries.itertuples(index=False):
        if entry.status != "watching":
            continue
        notes = str(entry.notes or "")
        group = by_symbol.get(entry.ticker)
        if group is None or group.empty:
            continue
        if notes.startswith(TAKEN_WAITING):
            result = replay_entry(group, entry)
            if result.fill_date:
                update_trade(path, int(entry.id), status="open")
                changes.append(f"{entry.ticker} {entry.side} filled at {entry.entry:g} on {result.fill_date}: now open")
        elif notes.startswith(AUTO):
            result = replay_entry(group, entry, fill_within=fill_within, hold_for=hold_for)
            since = group[group["bar_date"] >= setups.replay_start(entry.created_at)]
            expired = result.outcome == "Not triggered" and len(since) >= fill_within
            if result.outcome in ("Target hit", "Stopped out", "Timed out") or expired:
                why = "never reached its entry" if expired else result.outcome.lower()
                update_trade(path, int(entry.id), status="closed", exit_price=result.exit_px,
                             notes=f"{notes} · closed by itself: {why}")
                changes.append(f"{entry.ticker} {entry.side} (auto pick) closed: {why}")
    fresh = journal(path) if changes else entries
    return evaluate_journal(fresh, bars, quotes, calendar, today), changes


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
