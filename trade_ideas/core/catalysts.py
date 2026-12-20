"""Catalysts besides earnings that can gap a stock during a swing hold: IPO lock-up expiries and S&P 500 changes.

Both come from free public pages that need no sign-up, cached in SQLite so a page load never waits on them:

* **Lock-up expiry.** Nasdaq's public IPO calendar lists each IPO's pricing date. Insiders are usually barred
  from selling for `lockup_days` (most often 180) after that, and the day they may sell often weighs on the
  stock. The calendar doesn't state the lock-up, so the day is an estimate and is shown as one.
* **S&P 500 changes.** Wikipedia's "List of S&P 500 companies" keeps a table of index changes with their
  effective dates, usually added when S&P announces them, about a week ahead. Index funds buy an added stock
  and sell a removed one on that day.

Failures never raise into callers: a source that can't be read is retried on the next refresh, and
``coverage`` says which sources are saved, so missing data is never shown as "no catalyst". Earnings stay in
``core.earnings``; ``in_hold`` joins all three for one list per symbol.
"""

from __future__ import annotations

import html
import re
import time
from contextlib import closing
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Callable

from trade_ideas.core import earnings
from trade_ideas.core import medallion
from trade_ideas.core import settings

_IPO_URL = "https://api.nasdaq.com/api/ipo/calendar"
_SP500_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131 Safari/537.36",
    "Accept": "application/json, text/html, */*",
}
_SCHEMA = """
CREATE TABLE IF NOT EXISTS catalyst_events (
    day    TEXT NOT NULL,          -- the day it takes effect (an estimate for lock-ups)
    symbol TEXT NOT NULL,
    kind   TEXT NOT NULL,          -- lockup | index_add | index_remove
    detail TEXT,
    PRIMARY KEY (day, symbol, kind)
);
CREATE TABLE IF NOT EXISTS ipo_deals (
    symbol     TEXT PRIMARY KEY,
    priced_day TEXT NOT NULL,      -- the day the IPO priced (it usually starts trading the next session)
    price      REAL,               -- the offer price, when the calendar gives one
    company    TEXT
);
CREATE TABLE IF NOT EXISTS catalyst_fetches (
    source     TEXT NOT NULL,      -- ipo | sp500
    key        TEXT NOT NULL,      -- the IPO month (YYYY-MM), or "list" for the S&P 500 page
    fetched_at REAL NOT NULL,
    status     TEXT NOT NULL,      -- ok | error
    PRIMARY KEY (source, key)
);
"""
DEFAULTS: dict[str, Any] = {"enabled": True, "lockup_days": 180, "ipo_refresh_days": 7, "index_refresh_hours": 24,
                            "ipo_history_days": 365}
KIND_LABELS = {"lockup": "lock-up ends", "index_add": "joins the S&P 500", "index_remove": "leaves the S&P 500"}


def config() -> dict[str, Any]:
    try:
        return {**DEFAULTS, **settings.section("catalysts")}
    except KeyError:
        return dict(DEFAULTS)


def ensure_schema(database) -> None:
    present = database.execute(
        "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name IN ('catalyst_events','catalyst_fetches','ipo_deals')"
    ).fetchone()[0]
    if present == 3:
        return
    database.executescript(_SCHEMA)
    database.commit()


def _weekday_on_or_after(day: date) -> date:
    while day.weekday() >= 5:
        day += timedelta(days=1)
    return day


def _get(url: str, params: dict[str, str] | None, timeout: float):
    import requests

    try:
        response = requests.get(url, params=params, headers=_HEADERS, timeout=timeout)
    except requests.RequestException as error:
        raise RuntimeError(f"network error: {error}") from error
    if response.status_code != 200:
        raise RuntimeError(f"HTTP {response.status_code}")
    return response


# ------------------------------------------------------------------ IPO lock-ups


def parse_ipo_month(payload: dict[str, Any]) -> list[tuple[str, str, str]]:
    """``[(symbol, priced day ISO, company)]`` from one month of Nasdaq's IPO calendar (priced deals only)."""
    priced = ((payload or {}).get("data") or {}).get("priced") or {}
    out = []
    for row in priced.get("rows") or []:
        symbol = str(row.get("proposedTickerSymbol") or "").strip().upper()
        stamp = str(row.get("pricedDate") or "").strip()
        try:
            day = datetime.strptime(stamp, "%m/%d/%Y").date().isoformat()
        except ValueError:
            continue
        if symbol and re.fullmatch(r"[A-Z][A-Z0-9.\-]{0,9}", symbol):
            out.append((symbol, day, html.unescape(str(row.get("companyName") or "")).strip()))
    return out


def parse_ipo_deals(payload: dict[str, Any]) -> list[tuple[str, str, str, float | None]]:
    """``[(symbol, priced day ISO, company, offer price or None)]``: `parse_ipo_month` plus the offer price."""
    prices: dict[str, float | None] = {}
    priced = ((payload or {}).get("data") or {}).get("priced") or {}
    for row in priced.get("rows") or []:
        symbol = str(row.get("proposedTickerSymbol") or "").strip().upper()
        text = str(row.get("proposedSharePrice") or "").replace("$", "").replace(",", "").strip()
        try:
            value = float(text.split("-")[-1]) if text else None  # a range (not yet final) counts at its top
        except ValueError:
            value = None
        prices[symbol] = value if value and value > 0 else None
    return [(symbol, day, company, prices.get(symbol)) for symbol, day, company in parse_ipo_month(payload)]


def fetch_ipo_month(month: str, timeout: float = 8.0) -> list[tuple[str, str, str, float | None]]:
    """IPOs priced in `month` (YYYY-MM), with offer prices; raises RuntimeError on any failure."""
    response = _get(_IPO_URL, {"date": month}, timeout)
    try:
        return parse_ipo_deals(response.json())
    except ValueError as error:
        raise RuntimeError(f"invalid response: {error}") from error


def lockup_day(priced: str, lockup_days: int | None = None) -> str:
    """The estimated lock-up expiry: `lockup_days` after pricing, moved to the next weekday."""
    days = int(config()["lockup_days"] if lockup_days is None else lockup_days)
    return _weekday_on_or_after(date.fromisoformat(priced) + timedelta(days=days)).isoformat()


def ipo_months(start: date, end: date, lockup_days: int) -> list[str]:
    """The pricing months whose lock-ups can end between `start` and `end`."""
    first = start - timedelta(days=lockup_days + 3)  # a weekend can push the expiry a couple of days later
    last = end - timedelta(days=lockup_days)
    months, cursor = [], date(first.year, first.month, 1)
    while cursor <= last:
        months.append(f"{cursor.year:04d}-{cursor.month:02d}")
        cursor = date(cursor.year + (cursor.month == 12), cursor.month % 12 + 1, 1)
    return months


# ------------------------------------------------------------------ S&P 500 changes


class _Tables(HTMLParser):
    """Every <table> as rows of cell text, with rowspan and colspan expanded."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tables: list[tuple[dict[str, str], list[list[str]]]] = []
        self._stack: list[dict[str, Any]] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        attrs = {k: v or "" for k, v in attrs}
        if tag == "table":
            self._stack.append({"attrs": attrs, "rows": [], "row": None, "cell": None, "spans": {}})
            return
        if not self._stack:
            return
        table = self._stack[-1]
        if tag == "tr":
            table["row"] = []
        elif tag in ("td", "th") and table["row"] is not None:
            table["cell"] = {"text": [], "rowspan": _span(attrs.get("rowspan")), "colspan": _span(attrs.get("colspan"))}
        elif tag == "br" and table["cell"] is not None:
            table["cell"]["text"].append(" ")

    def handle_endtag(self, tag: str) -> None:
        if not self._stack:
            return
        table = self._stack[-1]
        if tag in ("td", "th") and table["cell"] is not None and table["row"] is not None:
            table["row"].append(table["cell"])
            table["cell"] = None
        elif tag == "tr" and table["row"] is not None:
            table["rows"].append(self._place(table, table["row"]))
            table["row"] = None
        elif tag == "table":
            done = self._stack.pop()
            self.tables.append((done["attrs"], done["rows"]))

    def handle_data(self, data: str) -> None:
        if self._stack and self._stack[-1]["cell"] is not None:
            self._stack[-1]["cell"]["text"].append(data)

    @staticmethod
    def _place(table: dict[str, Any], cells: list[dict[str, Any]]) -> list[str]:
        """Lay out one row, filling columns still covered by a rowspan from an earlier row."""
        spans: dict[int, list[Any]] = table["spans"]  # column -> [text, rows left]
        out: list[str] = []
        column = 0
        queue = list(cells)
        while queue or any(c >= column for c in spans):
            if column in spans:
                text, left = spans[column]
                out.append(text)
                if left <= 1:
                    del spans[column]
                else:
                    spans[column][1] = left - 1
                column += 1
                continue
            if not queue:  # a gap before a later rowspan: keep the columns lined up
                out.append("")
                column += 1
                continue
            cell = queue.pop(0)
            text = " ".join("".join(cell["text"]).split())
            for _ in range(cell["colspan"]):
                out.append(text)
                if cell["rowspan"] > 1:
                    spans[column] = [text, cell["rowspan"] - 1]
                column += 1
        return out


def _span(value: str | None) -> int:
    try:
        return max(1, min(int(str(value).strip()), 500))
    except (TypeError, ValueError):
        return 1


def _parse_day(text: str) -> str | None:
    text = re.sub(r"\[[^\]]*\]", "", text).strip()  # drop footnote marks like [5]
    for fmt in ("%B %d, %Y", "%b %d, %Y", "%Y-%m-%d", "%d %B %Y"):
        try:
            return datetime.strptime(text, fmt).date().isoformat()
        except ValueError:
            continue
    return None


def parse_sp500_changes(page: str) -> list[tuple[str, str, str, str]]:
    """``[(effective day, symbol, kind, detail)]`` from the changes table on Wikipedia's S&P 500 page.

    The table has two header rows (Date | Added: Ticker, Security | Removed: Ticker, Security | Reason)."""
    parser = _Tables()
    parser.feed(page)
    out: list[tuple[str, str, str, str]] = []
    for attrs, rows in parser.tables:
        if attrs.get("id") != "changes" and not any("Removed" in " ".join(r) for r in rows[:2]):
            continue
        for row in rows:
            if len(row) < 5:
                continue
            day = _parse_day(row[0])
            if day is None:
                continue  # a header row
            reason = row[5] if len(row) > 5 else ""
            for ticker, company, kind in ((row[1], row[2], "index_add"), (row[3], row[4], "index_remove")):
                symbol = re.sub(r"\[[^\]]*\]", "", ticker).strip().upper()
                if symbol and re.fullmatch(r"[A-Z][A-Z0-9.\-]{0,9}", symbol):
                    detail = company + (f" ({reason})" if reason and kind == "index_add" and len(reason) < 160 else "")
                    out.append((day, symbol, kind, detail))
        if out:
            break
    return out


def fetch_sp500_changes(timeout: float = 10.0) -> list[tuple[str, str, str, str]]:
    """S&P 500 changes from Wikipedia; raises RuntimeError on any failure or an unreadable page."""
    found = parse_sp500_changes(_get(_SP500_URL, None, timeout).text)
    if not found:
        raise RuntimeError("no changes table found on the page")
    return found


# ------------------------------------------------------------------ cache


def _fetched(path: Path) -> dict[tuple[str, str], tuple[float, str]]:
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        return {(s, k): (t, st) for s, k, t, st in db.execute("SELECT source, key, fetched_at, status FROM catalyst_fetches")}


def _save(path: Path, source: str, key: str, now: float, status: str,
          rows: list[tuple[str, str, str, str]] | None = None, replace_kinds: tuple[str, ...] = (),
          replace_from: str | None = None, deals: list[tuple[str, str, str, float | None]] | None = None) -> None:
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        if deals:
            db.executemany("INSERT OR REPLACE INTO ipo_deals VALUES (?,?,?,?)",
                           [(symbol, day, price, company) for symbol, day, company, price in deals])
        if rows is not None:
            if replace_kinds:
                marks = ",".join("?" for _ in replace_kinds)
                db.execute(f"DELETE FROM catalyst_events WHERE kind IN ({marks}) AND day >= ?",
                           (*replace_kinds, replace_from or "0000"))
            db.executemany("INSERT OR REPLACE INTO catalyst_events VALUES (?,?,?,?)", rows)
        db.execute("INSERT OR REPLACE INTO catalyst_fetches VALUES (?,?,?,?)", (source, key, now, status))
        db.commit()


def refresh(
    path: Path, today: date | None = None, days: int | None = None, *,
    fetch_ipo: Callable[[str], list[tuple[str, str, str]]] = fetch_ipo_month,
    fetch_index: Callable[[], list[tuple[str, str, str, str]]] = fetch_sp500_changes,
    now: float | None = None,
) -> dict[str, Any]:
    """Fetch what's due: IPO months whose lock-ups can end in ``[today, today + days]``, and the S&P 500 changes.

    A month is refetched after `ipo_refresh_days` (deals get priced during the month); the S&P page after
    `index_refresh_hours`. Never raises; failures are listed in the summary and retried next time."""
    cfg = config()
    summary: dict[str, Any] = {"fetched": 0, "failed": {}}
    if not cfg["enabled"]:
        return summary
    today = today or date.today()
    days = int(days if days is not None else _hold_days())
    now = time.time() if now is None else now
    known = _fetched(path)
    lockup = int(cfg["lockup_days"])
    _fetch_ipo_months(path, ipo_months(today, today + timedelta(days=days), lockup), today, now, known, fetch_ipo,
                      summary)
    at, _ = known.get(("sp500", "list"), (float("-inf"), ""))
    if now - at >= float(cfg["index_refresh_hours"]) * 3600:
        try:
            changes = fetch_index()
        except Exception as error:  # noqa: BLE001
            summary["failed"]["S&P 500 changes"] = str(error)
            _save(path, "sp500", "list", now, "error")
        else:
            # The page is the whole list: replace what's saved from 60 days back, so a cancelled change disappears.
            since = (today - timedelta(days=60)).isoformat()
            _save(path, "sp500", "list", now, "ok", [c for c in changes if c[0] >= since],
                  replace_kinds=("index_add", "index_remove"), replace_from=since)
            summary["fetched"] += 1
    return summary


def _fetch_ipo_months(path: Path, months: list[str], today: date, now: float, known: dict, fetch_ipo: Callable,
                      summary: dict[str, Any]) -> None:
    """Fetch the IPO months that are due; save each deal (with its offer price) and its estimated lock-up."""
    cfg = config()
    lockup = int(cfg["lockup_days"])
    for month in months:
        at, status = known.get(("ipo", month), (float("-inf"), ""))
        settled = month < f"{today.year:04d}-{today.month:02d}" and status == "ok" and \
            at >= datetime.fromisoformat(month + "-01").timestamp() + 40 * 86400  # fetched after the month ended
        if settled or now - at < float(cfg["ipo_refresh_days"]) * 86400:
            continue
        try:
            deals = [(*d[:3], d[3] if len(d) > 3 else None) for d in fetch_ipo(month)]
        except Exception as error:  # noqa: BLE001 - never block callers
            summary["failed"][f"IPO calendar {month}"] = str(error)
            _save(path, "ipo", month, now, "error")
            continue
        rows = [(lockup_day(day, lockup), symbol, "lockup",
                 f"{company or symbol} IPO priced {day}; lock-up of {lockup} days assumed")
                for symbol, day, company, _price in deals]
        _save(path, "ipo", month, now, "ok", rows, deals=deals)
        # A second mark says this month's deals (offer prices) are saved too: months fetched before the
        # ipo_deals table existed only saved lock-ups, and `refresh_ipo_history` fetches those once more.
        _save(path, "ipo_deals", month, now, "ok")
        known[("ipo", month)] = (now, "ok")
        known[("ipo_deals", month)] = (now, "ok")
        summary["fetched"] += 1


def refresh_ipo_history(
    path: Path, today: date | None = None, *, fetch_ipo: Callable[[str], list[tuple]] = fetch_ipo_month,
    now: float | None = None,
) -> dict[str, Any]:
    """Fetch the IPO months of the last `ipo_history_days` (for the IPO base template on Setups).

    Shares the month cache with `refresh`, so a month already fetched for lock-ups isn't fetched again, and a
    month fetched after it ended is never fetched again. Never raises."""
    cfg = config()
    summary: dict[str, Any] = {"fetched": 0, "failed": {}}
    if not cfg["enabled"]:
        return summary
    today = today or date.today()
    now = time.time() if now is None else now
    first = today - timedelta(days=int(cfg["ipo_history_days"]))
    months, cursor = [], date(first.year, first.month, 1)
    while cursor <= today:
        months.append(f"{cursor.year:04d}-{cursor.month:02d}")
        cursor = date(cursor.year + (cursor.month == 12), cursor.month % 12 + 1, 1)
    try:
        known = _fetched(path)
        # A month fetched only for lock-ups (before offer prices were saved) doesn't count as fetched here.
        known = {k: v for k, v in known.items() if k[0] != "ipo" or ("ipo_deals", k[1]) in known}
        _fetch_ipo_months(path, months, today, now, known, fetch_ipo, summary)
    except Exception as error:  # noqa: BLE001 - never block callers
        summary["failed"]["IPO history"] = str(error)
    return summary


def ipo_deals(path: Path, since: str | None = None) -> list[tuple[str, str, float | None, str]]:
    """Saved IPOs: ``[(symbol, priced day, offer price or None, company)]``, newest first."""
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        return [tuple(r) for r in db.execute(
            "SELECT symbol, priced_day, price, company FROM ipo_deals WHERE priced_day >= ? ORDER BY priced_day DESC",
            (since or "0000",))]


def _hold_days() -> int:
    from trade_ideas.edge import hold_risk  # edge imports core, not the other way round at import time

    return hold_risk.hold_calendar_days()


def coverage(path: Path, today: date | None = None, days: int | None = None) -> dict[str, bool]:
    """Whether each source is saved for the window: ``{"lockup": bool, "index": bool}``."""
    cfg = config()
    today = today or date.today()
    days = int(days if days is not None else _hold_days())
    known = _fetched(path)
    months = ipo_months(today, today + timedelta(days=days), int(cfg["lockup_days"]))
    return {"lockup": all(known.get(("ipo", m), (0, ""))[1] == "ok" for m in months),
            "index": known.get(("sp500", "list"), (0, ""))[1] == "ok"}


@dataclass(frozen=True)
class Catalyst:
    day: str
    kind: str  # earnings | lockup | index_add | index_remove
    detail: str = ""

    def text(self) -> str:
        when = date.fromisoformat(self.day).strftime("%b %d")
        if self.kind == "earnings":
            return f"earnings {when}" + (f" ({self.detail})" if self.detail and self.detail != "unknown" else "")
        if self.kind == "lockup":
            return f"lock-up ends ~{when} (est.)"
        return f"{KIND_LABELS.get(self.kind, self.kind)} {when}"


def in_hold(path: Path, symbols, today: date | None = None, days: int | None = None) -> dict[str, list[Catalyst]]:
    """``{symbol: [Catalyst]}`` for earnings, lock-up expiries and S&P 500 changes from today through the hold.

    Cache only (run `refresh` and ``earnings.refresh`` first). Symbols with nothing known are left out; use
    `coverage` to tell "none" from "not saved"."""
    today = today or date.today()
    days = int(days if days is not None else _hold_days())
    wanted = sorted({str(s).strip().upper() for s in symbols if s})
    if not wanted:
        return {}
    first, last = today.isoformat(), (today + timedelta(days=days)).isoformat()
    marks = ",".join("?" for _ in wanted)
    out: dict[str, list[Catalyst]] = {}
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        earnings.ensure_schema(db)
        for symbol, day, timing in db.execute(
            f"SELECT symbol, day, timing FROM earnings_calendar WHERE day BETWEEN ? AND ? AND symbol IN ({marks}) "
            "ORDER BY day", (first, last, *wanted)):
            out.setdefault(symbol, []).append(Catalyst(day, "earnings", str(timing or "")))
        for symbol, day, kind, detail in db.execute(
            f"SELECT symbol, day, kind, detail FROM catalyst_events WHERE day BETWEEN ? AND ? AND symbol IN ({marks}) "
            "ORDER BY day", (first, last, *wanted)):
            out.setdefault(symbol, []).append(Catalyst(day, kind, str(detail or "")))
    for symbol in out:
        out[symbol].sort(key=lambda c: (c.day, c.kind))
        if sum(c.kind == "earnings" for c in out[symbol]) > 1:  # keep the first report only
            first_report = next(c for c in out[symbol] if c.kind == "earnings")
            out[symbol] = [c for c in out[symbol] if c.kind != "earnings" or c is first_report]
    return out


def note(found: list[Catalyst] | None) -> str:
    """One cell of text: ``earnings Jan 28 (after close) · lock-up ends ~Feb 02 (est.)``."""
    return " · ".join(c.text() for c in found or [])
