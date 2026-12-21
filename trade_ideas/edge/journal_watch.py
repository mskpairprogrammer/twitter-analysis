"""What needs you on your journal trades: one read shared by the Journal page, the Market brief and the alerts.

``check`` settles the journal against cached prices (a taken setup that filled turns open, an auto pick whose plan
ended closes itself: ``edge_store.settle``), then lists what needs attention: entries reached, stops and targets
hit, earnings coming while you hold, and shorts running into strength. It never downloads anything: prices come
from the cache that Refresh all, the pipeline and the pages' refresh buttons fill.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

from trade_ideas.core import market_data
from trade_ideas.core import settings
from trade_ideas.edge import edge_store
from trade_ideas.edge import hold_risk
from trade_ideas.edge import risk


@dataclass
class Item:
    """One thing on a journal trade that needs you."""

    trade_id: int
    ticker: str
    side: str
    entry: float
    kind: str          # "stop", "target", "entry", "earnings" or "short"
    text: str          # what happened, in words
    exit_px: float | None = None   # where the trade ended, for a stop or target
    status: str = ""


@dataclass
class Watch:
    evaluated: pd.DataFrame
    items: list[Item] = field(default_factory=list)
    changes: list[str] = field(default_factory=list)   # what settling changed just now
    summary: dict[str, Any] = field(default_factory=dict)  # risk.exposure of the journal
    bars: pd.DataFrame = field(default_factory=pd.DataFrame)
    quotes: dict[str, dict[str, Any]] = field(default_factory=dict)


def kind_of(alert: str) -> str:
    text = str(alert or "")
    if text.startswith("Stopped out"):
        return "stop"
    if text.startswith("Target hit"):
        return "target"
    if text.startswith("Price is at your entry"):
        return "entry"
    return "earnings"


def calendar(path: Path, frame: pd.DataFrame, column: str = "created_at"):
    """Saved earnings days from the oldest row through a full hold ahead (cache only, never downloads)."""
    if frame.empty:
        return None
    try:
        start = str(frame[column].min())[:10]
        end = (date.today() + timedelta(days=hold_risk.earnings_window_days())).isoformat()
        return hold_risk.load_calendar(path, frame["ticker"].dropna().unique(), start, end)
    except Exception:  # noqa: BLE001 - a warning must never break a page
        return None


def short_warnings(entries: pd.DataFrame, bars: pd.DataFrame) -> list[tuple[int, str, float, str]]:
    """Open or watching shorts that fight a strong uptrend or have no stop: (id, ticker, entry, warning)."""
    if entries.empty:
        return []
    live = entries[(entries["status"] != "closed") & (entries["side"] == "short")]
    out = []
    for row in live.itertuples(index=False):
        symbol_bars = bars[bars["symbol"] == row.ticker] if not bars.empty else bars
        try:  # sized without the portfolio cap: this trade's own risk is already part of the open risk
            check = hold_risk.short_check("short", float(row.entry), None if pd.isna(row.stop) else float(row.stop),
                                          symbol_bars, held_shares=getattr(row, "shares", None))
        except Exception:  # noqa: BLE001 - a warning must never break a page
            continue
        if check is not None and check.warn:
            out.append((int(row.id), row.ticker, float(row.entry), check.note))
    return out


def mine(row: Any) -> bool:
    """A trade you made or took (not an auto-journaled pick still being watched)."""
    return not (row.status == "watching" and str(row.notes or "").startswith(edge_store.AUTO))


def check(path: Path, *, settle: bool = True) -> Watch:
    entries = edge_store.journal(path)
    if entries.empty:
        return Watch(evaluated=edge_store.evaluate_journal(entries, pd.DataFrame(), {}))
    symbols = market_data.normalize_symbols(entries["ticker"])
    benchmark = str(settings.edge().get("benchmark") or "SPY").upper()
    bars = market_data.load_bars(path, sorted(set(symbols) | {benchmark}))
    quotes = market_data.quotes(path, symbols)
    cal = calendar(path, entries)
    if settle:
        evaluated, changes = edge_store.settle(path, bars, quotes, cal)
    else:
        evaluated, changes = edge_store.evaluate_journal(entries, bars, quotes, cal), []
    live = evaluated[evaluated["status"] != "closed"] if not evaluated.empty else evaluated
    items: list[Item] = []
    for row in live.itertuples(index=False):
        if row.alert is None or (isinstance(row.alert, float) and pd.isna(row.alert)) or not mine(row):
            continue
        exit_px = None if row.exit_px is None or pd.isna(row.exit_px) else float(row.exit_px)
        items.append(Item(int(row.id), row.ticker, row.side, float(row.entry), kind_of(row.alert), str(row.alert),
                          exit_px, row.status))
    by_id = {int(r.id): r for r in live.itertuples(index=False)}
    for trade_id, ticker, entry, note in short_warnings(live, bars):
        row = by_id.get(trade_id)
        if row is not None and mine(row):
            items.append(Item(trade_id, ticker, "short", entry, "short", note, status=row.status))
    summary = risk.exposure(edge_store.journal(path) if changes else entries, bars)
    return Watch(evaluated=evaluated, items=items, changes=changes, summary=summary, bars=bars, quotes=quotes)


def message(item: Item) -> str:
    """"NVDA long (entry 120): Stopped out — close the journal entry" for an alert or a page line."""
    return f"{item.ticker} {item.side} (entry {item.entry:g}): {item.text}"
