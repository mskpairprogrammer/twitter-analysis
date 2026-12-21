"""Ratings from a screener export, for the Setups page: Morningstar's from Schwab, and TradingView's own.

Schwab's stock screener can show Morningstar's star rating (and, depending on the columns you pick, the economic
moat and fair value) and export the list as CSV. This reads that file: no Schwab or Morningstar API is called.
The columns are found by name, so it doesn't matter which other columns the export has or in what order:

* the ticker: a column called "Symbol" (or "Ticker");
* the rating: a column whose name has "Morningstar" and "Rating" or "Star" in it (else any "Rating" column);
  values like ``4``, ``4.0``, ``4 stars`` or ``★★★★`` all read as 4;
* optional: a "Moat" column (Wide / Narrow / None) and a "Fair Value" column (a price).

A TradingView screener export works too: its "Symbol" column (``NASDAQ:NVDA`` reads as NVDA) and its "Technical
Rating" and "Analyst Rating" columns (Strong buy ... Strong sell). A file needs at least one rating column. A newer
file only replaces the values it has, so a TradingView export doesn't wipe the Morningstar stars, or the reverse.

Rows are saved to ``morningstar_ratings`` (one per ticker; a newer export replaces a ticker's row). The file's
path is kept in the local database (``local_prefs``) so Setups can read it again whenever you export a new one.
"""

from __future__ import annotations

import csv
import io
import json
import re
from contextlib import closing
from pathlib import Path
from typing import Any

import pandas as pd

from trade_ideas.core import local_prefs
from trade_ideas.core import medallion

_SCHEMA = """
CREATE TABLE IF NOT EXISTS morningstar_ratings (
    symbol      TEXT PRIMARY KEY,
    rating      INTEGER,
    moat        TEXT,
    fair_value  REAL,
    imported_at TEXT NOT NULL,
    source      TEXT
)
"""
_EXTRA = (("tv_technical", "TEXT"), ("tv_analyst", "TEXT"))
_STAR = re.compile(r"(\d(?:\.\d+)?)")


def ensure_schema(db) -> None:
    db.execute(_SCHEMA)
    have = {row[1] for row in db.execute("PRAGMA table_info(morningstar_ratings)")}
    for column, kind in _EXTRA:
        if column not in have:
            db.execute(f"ALTER TABLE morningstar_ratings ADD COLUMN {column} {kind}")


def _norm(name: str) -> str:
    return re.sub(r"[^a-z]+", " ", str(name).lower()).strip()


def _find(header: list[str], *needles: tuple[str, ...]) -> int | None:
    """Index of the first column whose name holds every word of one of the `needles` groups, tried in order."""
    names = [_norm(h) for h in header]
    for group in needles:
        for index, name in enumerate(names):
            if all(word in name.split() or word in name for word in group):
                return index
    return None


def stars(value: Any) -> int | None:
    """4 from 4, '4.0', '4 stars', '★★★★' or '****'; None when it holds no rating 1-5."""
    text = str(value or "").strip()
    if not text:
        return None
    if set(text) <= {"★", "☆", " "} and "★" in text:
        count = text.count("★")
    elif set(text) <= {"*", " "}:
        count = text.count("*")
    else:
        match = _STAR.search(text)
        if not match:
            return None
        count = round(float(match.group(1)))
    return count if 1 <= count <= 5 else None


def _price(value: Any) -> float | None:
    text = re.sub(r"[^\d.\-]", "", str(value or ""))
    try:
        return float(text) if text not in ("", "-", ".") else None
    except ValueError:
        return None


def tv_rating(value: Any) -> str | None:
    """'Strong buy', 'Buy', 'Neutral', 'Sell' or 'Strong sell' from TradingView's text or its -1..1 number."""
    text = str(value or "").strip()
    if not text or text in ("-", "—"):
        return None
    try:
        number = float(text)
    except ValueError:
        words = text.replace("_", " ").lower()
        for label in ("strong buy", "strong sell", "buy", "sell", "neutral"):
            if label in words:
                return label.capitalize()
        return None
    return ("Strong buy" if number > 0.5 else "Buy" if number > 0.1 else "Neutral" if number >= -0.1
            else "Sell" if number >= -0.5 else "Strong sell")


def parse(text: str) -> pd.DataFrame:
    """symbol, rating, moat, fair_value, tv_technical, tv_analyst from a screener export's text (Schwab or
    TradingView). Raises ValueError if it has no symbol column or no rating column. Header lines above the
    table (a title, a date) are skipped."""
    rows = list(csv.reader(io.StringIO(text.lstrip("\ufeff"))))
    for start, header in enumerate(rows):
        symbol_at = _find(header, ("symbol",), ("ticker",))
        if symbol_at is None:
            continue
        technical_at = _find(header, ("technical", "rating"))
        analyst_at = _find(header, ("analyst", "rating"))
        rating_at = _find(header, ("morningstar", "rating"), ("morningstar", "star"), ("star", "rating"))
        if rating_at is None and technical_at is None and analyst_at is None:
            rating_at = _find(header, ("rating",))
        if rating_at is None and technical_at is None and analyst_at is None:
            raise ValueError("the export has a Symbol column but no rating column: add the Morningstar rating "
                             "(Schwab) or the Technical or Analyst rating (TradingView) to the screener and export again")
        moat_at = _find(header, ("moat",))
        value_at = _find(header, ("fair", "value"))
        def cell(row: list[str], at: int | None) -> str | None:
            return row[at] if at is not None and at < len(row) else None

        out = []
        for row in rows[start + 1:]:
            if len(row) <= symbol_at:
                continue
            raw = str(row[symbol_at]).upper().split(":")[-1]  # TradingView: NASDAQ:NVDA
            symbol = re.sub(r"[^A-Z.]", "", raw).replace(".", "-")
            if not symbol or not 1 <= len(symbol) <= 6:
                continue
            moat = cell(row, moat_at)
            out.append({"symbol": symbol, "rating": stars(cell(row, rating_at)),
                        "moat": (str(moat).strip() or None) if moat is not None else None,
                        "fair_value": _price(cell(row, value_at)),
                        "tv_technical": tv_rating(cell(row, technical_at)),
                        "tv_analyst": tv_rating(cell(row, analyst_at))})
        frame = pd.DataFrame(out, columns=["symbol", "rating", "moat", "fair_value", "tv_technical", "tv_analyst"])
        return frame.drop_duplicates("symbol", keep="first").reset_index(drop=True)
    raise ValueError("no Symbol column found: is this a Schwab screener export (CSV)?")


def save(path: Path, frame: pd.DataFrame, source: str = "") -> int:
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        now = medallion.utc_now()
        def blank(value) -> bool:
            return value is None or (isinstance(value, float) and pd.isna(value))

        for column in ("tv_technical", "tv_analyst"):
            if column not in frame.columns:
                frame = frame.assign(**{column: None})
        db.executemany(
            "INSERT INTO morningstar_ratings (symbol, rating, moat, fair_value, imported_at, source, tv_technical, "
            "tv_analyst) VALUES (?,?,?,?,?,?,?,?) ON CONFLICT(symbol) DO UPDATE SET "
            "rating=COALESCE(excluded.rating, rating), moat=COALESCE(excluded.moat, moat), "
            "fair_value=COALESCE(excluded.fair_value, fair_value), imported_at=excluded.imported_at, "
            "source=excluded.source, tv_technical=COALESCE(excluded.tv_technical, tv_technical), "
            "tv_analyst=COALESCE(excluded.tv_analyst, tv_analyst)",
            [(r.symbol, None if blank(r.rating) else int(r.rating), None if blank(r.moat) else r.moat,
              None if blank(r.fair_value) else float(r.fair_value), now, source,
              None if blank(r.tv_technical) else r.tv_technical, None if blank(r.tv_analyst) else r.tv_analyst)
             for r in frame.itertuples(index=False)])
        db.commit()
    return len(frame)


def _files(text: str) -> list[Path]:
    return [Path(part.strip().strip('"')) for part in str(text or "").split(";") if part.strip().strip('"')]


def _mtimes(path: Path) -> dict[str, float]:
    try:
        return json.loads(local_prefs.get(path, local_prefs.MORNINGSTAR_CSV + "_mtimes", "{}"))
    except ValueError:
        return {}


def import_file(path: Path, file: Path) -> int:
    """Read and save one export from disk and note its time, so it's read again only when it changes."""
    file = Path(file)
    count = save(path, parse(file.read_text(encoding="utf-8-sig", errors="replace")), source=file.name)
    seen = _mtimes(path)
    seen[str(file)] = file.stat().st_mtime
    local_prefs.put(path, local_prefs.MORNINGSTAR_CSV + "_mtimes", json.dumps(seen))
    return count


def remember(path: Path, text: str) -> int:
    """Remember export paths (several separated by ;) and read each now. Raises OSError / ValueError on a file
    that can't be read, before anything is remembered."""
    files = _files(text)
    for file in files:
        parse(file.read_text(encoding="utf-8-sig", errors="replace"))  # check every file first
    local_prefs.put(path, local_prefs.MORNINGSTAR_CSV, "; ".join(str(f) for f in files))
    return sum(import_file(path, file) for file in files)


def refresh_if_changed(path: Path) -> int | None:
    """Re-read each remembered export that changed since it was last read. Returns the rows read, or None when
    nothing is remembered or nothing changed. Never raises: a missing or broken file is skipped."""
    files = _files(local_prefs.get(path, local_prefs.MORNINGSTAR_CSV))
    if not files:
        return None
    seen, total, read = _mtimes(path), 0, False
    for file in files:
        try:
            if seen.get(str(file)) == file.stat().st_mtime:
                continue
            total += import_file(path, file)
            read = True
        except (OSError, ValueError):
            continue
    return total if read else None


def ratings(path: Path) -> dict[str, dict[str, Any]]:
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        rows = db.execute("SELECT symbol, rating, moat, fair_value, imported_at, tv_technical, tv_analyst "
                          "FROM morningstar_ratings").fetchall()
    return {r[0]: {"rating": r[1], "moat": r[2], "fair_value": r[3], "imported_at": r[4], "tv_technical": r[5],
                   "tv_analyst": r[6]} for r in rows}


def tv_label(item: dict[str, Any] | None) -> str:
    """'Technical: Buy · Analysts: Strong buy' for a Setups cell; empty without TradingView ratings."""
    if not item:
        return ""
    parts = []
    if item.get("tv_technical"):
        parts.append(f"Technical: {item['tv_technical']}")
    if item.get("tv_analyst"):
        parts.append(f"Analysts: {item['tv_analyst']}")
    return " · ".join(parts)


def label(item: dict[str, Any] | None, price: float | None = None) -> str:
    """'★★★★ · Wide moat · fair value 120 (18% below)' for a Setups cell; empty without a rating."""
    if not item or not item.get("rating"):
        return ""
    parts = ["★" * int(item["rating"])]
    if item.get("moat") and str(item["moat"]).lower() not in ("none", "n/a", "-", "--"):
        parts.append(f"{str(item['moat']).title()} moat")
    value = item.get("fair_value")
    if value:
        text = f"fair value {value:,.2f}"
        if price:
            gap = (price / value - 1) * 100
            text += f" ({abs(gap):.0f}% {'above' if gap > 0 else 'below'})"
        parts.append(text)
    return " · ".join(parts)
