"""Book and flow from Schwab's stream: the resting bid walls and the CVD that Bookmap shows, for the wall bounce.

A background job (`book_flow`, started by the pipeline's Schwab step on weekdays from `start_from` New York time)
streams Level 1 and the Level 2 book (`core/schwab_stream.py`) for the stocks the wall bounce watches, until
`stop_at`. Each minute it saves:

- **flow** (`flow_minutes`): buy and sell volume. Each rise in the day's total volume is one or more trades at
  the last price, called a buy above the quote's midpoint and a sell below it; at the midpoint, a buy when the
  price ticked up and a sell when it ticked down (the Lee-Ready rule, against the quote standing before the
  trade). Schwab doesn't say who was the aggressor, so this is an estimate, but from every quote and trade
  rather than from 5-minute bars, which got the delta wrong.
- **walls** (`book_walls`): the biggest price levels on each side of the book (Nasdaq and NYSE books added up)
  holding at least `wall_mult` times that side's median level and at least `min_wall_shares` shares, from the
  book standing at the end of the minute. A wall seen minute after minute is a bid that rested; one that
  vanishes was pulled.

`confirm` reads them back for a wall bounce: is there a big bid at the wall now, for how long, and what CVD did
since the session low. It is shown beside the check and in the alert; it doesn't change the verdict until there
is enough history to test whether it helps. Schwab's book shows a limited number of levels, and there is no
history from before the job first ran.
"""

from __future__ import annotations

import argparse
import asyncio
import math
import statistics
import time
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterable
from zoneinfo import ZoneInfo

import pandas as pd

from trade_ideas.core import medallion, settings

NY = ZoneInfo("America/New_York")
JOB = "book_flow"

DEFAULTS: dict[str, Any] = {
    "enabled": True,
    "start_from": "07:00",
    "stop_at": "16:00",
    "max_symbols": 40,
    "symbols": [],
    "wall_mult": 3.0,
    "min_wall_shares": 5000,
    "walls_per_side": 3,
    "resubscribe_minutes": 30,
    "keep_days": 30,
}

_SCHEMA = """
CREATE TABLE IF NOT EXISTS flow_minutes (
    symbol   TEXT NOT NULL,
    minute   TEXT NOT NULL,          -- UTC, YYYY-MM-DDTHH:MM
    buy_vol  REAL NOT NULL,
    sell_vol REAL NOT NULL,
    last     REAL,
    low      REAL,
    high     REAL,
    PRIMARY KEY (symbol, minute)
);
CREATE TABLE IF NOT EXISTS book_walls (
    symbol   TEXT NOT NULL,
    minute   TEXT NOT NULL,          -- UTC, YYYY-MM-DDTHH:MM
    side     TEXT NOT NULL,          -- bid | ask
    price    REAL NOT NULL,
    size     REAL NOT NULL,
    ratio    REAL NOT NULL,          -- size / the median level on that side
    PRIMARY KEY (symbol, minute, side, price)
);
"""


def config(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    if cfg is not None:
        return {**DEFAULTS, **cfg}
    try:
        return {**DEFAULTS, **settings.section("book_flow")}
    except KeyError:
        return dict(DEFAULTS)


def ensure_schema(database) -> None:
    database.executescript(_SCHEMA)
    database.commit()


def _minute(ms: float) -> str:
    return datetime.fromtimestamp(ms / 1000, timezone.utc).strftime("%Y-%m-%dT%H:%M")


def _num(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


# ------------------------------------------------------------------ the tape: trades into buys and sells


class Tape:
    """Turns Level 1 updates into (symbol, minute, price, buy shares, sell shares)."""

    def __init__(self) -> None:
        self.state: dict[str, dict[str, float]] = {}

    def update(self, row: dict[str, Any], stamp_ms: int) -> tuple[str, str, float, float, float] | None:
        symbol = str(row.get("key") or row.get("0") or "").upper()
        if not symbol:
            return None
        old = self.state.setdefault(symbol, {})
        bid, ask = old.get("bid"), old.get("ask")  # the quote standing before this update
        for field, name in (("1", "bid"), ("2", "ask"), ("3", "last")):
            value = _num(row.get(field))
            if value is not None and value > 0:
                old[name] = value
        total = _num(row.get("8"))
        if total is None:
            return None
        before = old.get("volume")
        old["volume"] = total
        if before is None or total <= before:
            return None  # the first snapshot, or a new day's reset
        shares, price = total - before, old.get("last")
        if price is None:
            return None
        side = 0
        if bid and ask and ask >= bid:
            mid = (bid + ask) / 2
            side = 1 if price > mid else -1 if price < mid else 0
        if side == 0:
            prior = old.get("trade")
            side = (1 if price > prior else -1 if price < prior else int(old.get("side", 0))) if prior else 0
        old["trade"], old["side"] = price, side
        stamp = _num(row.get("35")) or stamp_ms or time.time() * 1000
        return (symbol, _minute(stamp), price, shares if side > 0 else 0.0, shares if side < 0 else 0.0)


# ------------------------------------------------------------------ the book: walls


def _levels(side: Any) -> list[tuple[float, float]]:
    out = []
    for level in side or []:
        price, size = _num(level.get("0")), _num(level.get("1"))
        if price and size and size > 0:
            out.append((price, size))
    return out


def walls(levels: list[tuple[float, float]], cfg: dict[str, Any]) -> list[tuple[float, float, float]]:
    """(price, size, size / median) of the biggest levels standing out of one side of the book."""
    if len(levels) < 3:
        return []
    median = statistics.median(size for _, size in levels)
    big = [(p, s, s / median) for p, s in levels
           if median > 0 and s >= float(cfg["wall_mult"]) * median and s >= float(cfg["min_wall_shares"])]
    return sorted(big, key=lambda w: -w[1])[: int(cfg["walls_per_side"])]


class Collector:
    """Gathers the stream into minutes and saves each minute once it's over."""

    def __init__(self, path: Path, cfg: dict[str, Any] | None = None, *, clock: Callable[[], float] = time.time):
        self.path, self.cfg, self.clock = Path(path), config(cfg), clock
        self.tape = Tape()
        self.minutes: dict[tuple[str, str], list[float]] = {}  # (symbol, minute) -> buy, sell, last, low, high
        self.books: dict[tuple[str, str], tuple[list, list]] = {}  # (symbol, service) -> bids, asks
        self.last_minute = _minute(clock() * 1000)
        self.saved = 0
        self.seen: set[str] = set()

    def on_data(self, service: str, stamp: int, rows: list[dict[str, Any]]) -> None:
        if service.endswith("_BOOK"):
            for row in rows:
                symbol = str(row.get("key") or row.get("0") or "").upper()
                if symbol:
                    self.books[(symbol, service)] = (_levels(row.get("2")), _levels(row.get("3")))
            return
        for row in rows:
            trade = self.tape.update(row, stamp)
            if trade is None:
                continue
            symbol, minute, price, buy, sell = trade
            self.seen.add(symbol)
            bucket = self.minutes.setdefault((symbol, minute), [0.0, 0.0, price, price, price])
            bucket[0] += buy
            bucket[1] += sell
            bucket[2] = price
            bucket[3] = min(bucket[3], price)
            bucket[4] = max(bucket[4], price)

    def book_walls(self) -> list[tuple[str, str, float, float, float]]:
        """(symbol, side, price, size, ratio) from the books standing now, the exchanges' books added up."""
        merged: dict[str, tuple[dict[float, float], dict[float, float]]] = {}
        for (symbol, _), (bids, asks) in self.books.items():
            sides = merged.setdefault(symbol, ({}, {}))
            for book, levels in zip(sides, (bids, asks)):
                for price, size in levels:
                    book[price] = book.get(price, 0.0) + size
        out = []
        for symbol, (bids, asks) in merged.items():
            for side, book in (("bid", bids), ("ask", asks)):
                out += [(symbol, side, p, s, r) for p, s, r in walls(sorted(book.items()), self.cfg)]
        return out

    def tick(self) -> None:
        """Called about once a second: when the minute turns, save the minutes that ended and the walls."""
        now = _minute(self.clock() * 1000)
        if now != self.last_minute:
            self.flush(before=now, walls_at=self.last_minute)
            self.last_minute = now

    def flush(self, *, before: str | None = None, walls_at: str | None = None) -> None:
        done = [(k, v) for k, v in self.minutes.items() if before is None or k[1] < before]
        wall_rows = self.book_walls() if walls_at else []
        if not done and not wall_rows:
            return
        with closing(medallion.connect(self.path)) as db:
            ensure_schema(db)
            db.executemany(
                "INSERT INTO flow_minutes (symbol, minute, buy_vol, sell_vol, last, low, high) VALUES (?,?,?,?,?,?,?) "
                "ON CONFLICT(symbol, minute) DO UPDATE SET buy_vol = buy_vol + excluded.buy_vol, "
                "sell_vol = sell_vol + excluded.sell_vol, last = excluded.last, low = MIN(low, excluded.low), "
                "high = MAX(high, excluded.high)",
                [(s, m, *v) for (s, m), v in done])
            db.executemany("INSERT OR REPLACE INTO book_walls (symbol, minute, side, price, size, ratio) "
                           "VALUES (?,?,?,?,?,?)", [(s, walls_at, side, p, z, r) for s, side, p, z, r in wall_rows])
            db.commit()
        for key, _ in done:
            self.minutes.pop(key, None)
        self.saved += len(done)


def prune(path: Path, keep_days: int, *, now: datetime | None = None) -> None:
    cutoff = ((now or datetime.now(timezone.utc)) - timedelta(days=int(keep_days))).strftime("%Y-%m-%dT%H:%M")
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        db.execute("DELETE FROM flow_minutes WHERE minute < ?", (cutoff,))
        db.execute("DELETE FROM book_walls WHERE minute < ?", (cutoff,))
        db.commit()


# ------------------------------------------------------------------ reading it back


def _session_utc(day: str) -> tuple[str, str]:
    """The UTC minute range of a New York regular session."""
    base = datetime.strptime(day, "%Y-%m-%d")
    open_, close = (base.replace(hour=9, minute=30, tzinfo=NY), base.replace(hour=16, tzinfo=NY))
    fmt = "%Y-%m-%dT%H:%M"
    return (open_.astimezone(ZoneInfo("UTC")).strftime(fmt), close.astimezone(ZoneInfo("UTC")).strftime(fmt))


def load_flow(path: Path, symbol: str, day: str) -> pd.DataFrame:
    """A session's minutes with `delta` and `cvd` (cumulated from the open)."""
    first, last = _session_utc(day)
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        frame = pd.read_sql_query("SELECT * FROM flow_minutes WHERE symbol = ? AND minute >= ? AND minute < ? "
                                  "ORDER BY minute", db, params=(symbol.upper(), first, last))
    frame["delta"] = frame["buy_vol"] - frame["sell_vol"]
    frame["cvd"] = frame["delta"].cumsum()
    return frame


def load_walls(path: Path, symbol: str, day: str) -> pd.DataFrame:
    first, last = _session_utc(day)
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        return pd.read_sql_query("SELECT * FROM book_walls WHERE symbol = ? AND minute >= ? AND minute < ? "
                                 "ORDER BY minute", db, params=(symbol.upper(), first, last))


def _short(n: float) -> str:
    size = abs(n)
    text = f"{size / 1e6:.1f}M" if size >= 1e6 else f"{size / 1e3:.0f}K" if size >= 1e3 else f"{size:.0f}"
    return text


def _ny_clock(minute: str) -> str:
    return datetime.strptime(minute, "%Y-%m-%dT%H:%M").replace(tzinfo=ZoneInfo("UTC")).astimezone(NY).strftime("%H:%M")


@dataclass
class Flow:
    low_at: str                       # New York time of the session low's minute
    cvd_since_low: float
    book_seen: bool = False
    bid_price: float | None = None
    bid_size: float | None = None
    bid_minutes: int = 0
    bid_live: bool = False

    @property
    def text(self) -> str:
        cvd = f"CVD {'+' if self.cvd_since_low >= 0 else '−'}{_short(self.cvd_since_low)} since the {self.low_at} low"
        if not self.book_seen:
            return f"Schwab: {cvd} (no book data)"
        if self.bid_price is None:
            return f"Schwab: no big bid at the wall, {cvd}"
        state = "still there" if self.bid_live else "gone now"
        return f"Schwab: bid {_short(self.bid_size or 0)} at {self.bid_price:g} for {self.bid_minutes} min ({state}), {cvd}"


def confirm(path: Path, symbol: str, day: str, wall: float, tol: float) -> Flow | None:
    """What the stream saw at a wall: the biggest bid within `tol` of it, and CVD since the session low.
    None when nothing was streamed for the stock that day."""
    flow = load_flow(path, symbol, day)
    if flow.empty:
        return None
    at = int(flow["low"].fillna(flow["last"]).values.argmin())
    since = float(flow["cvd"].iloc[-1] - flow["cvd"].iloc[at] + flow["delta"].iloc[at])
    found = Flow(low_at=_ny_clock(str(flow["minute"].iloc[at])), cvd_since_low=since)
    book = load_walls(path, symbol, day)
    if book.empty:
        return found
    found.book_seen = True
    near = book[(book["side"] == "bid") & ((book["price"] - wall).abs() <= tol)]
    if near.empty:
        return found
    latest = near[near["minute"] == near["minute"].max()].sort_values("size").iloc[-1]
    found.bid_price, found.bid_size = float(latest["price"]), float(latest["size"])
    found.bid_minutes = int(near["minute"].nunique())
    found.bid_live = str(near["minute"].max()) == str(book["minute"].max())
    return found


def annotate(path: Path, checks: Iterable[tuple[str, Any]], day: str) -> None:
    """Fill `flow` on wall bounce checks (pass or watch, with a wall) from what the stream saw. Never raises."""
    from trade_ideas.edge import wall_bounce

    tol_pct = float(wall_bounce.config()["tol_pct"])
    for symbol, check in checks:
        if check.verdict not in ("pass", "partial") or check.wall is None:
            continue
        try:
            found = confirm(path, symbol, day, check.wall, max(check.wall * tol_pct / 100, 0.01))
        except Exception:  # noqa: BLE001 - extra detail never breaks the check
            continue
        if found is not None:
            check.flow = found.text


# ------------------------------------------------------------------ the job


def _ny_today(moment: datetime, clock: str) -> datetime:
    hour, minute = (int(x) for x in clock.split(":"))
    return moment.astimezone(NY).replace(hour=hour, minute=minute, second=0, microsecond=0)


def watched(path: Path, cfg: dict[str, Any], extra: list[str] | None = None) -> list[str]:
    from trade_ideas.edge import wall_bounce

    found = [s.upper() for s in [*(extra or []), *(cfg.get("symbols") or [])]]
    try:
        found += wall_bounce.universe(path)
    except Exception:  # noqa: BLE001 - the configured symbols still stream
        pass
    plain = [s for s in dict.fromkeys(found) if s and not any(c in s for c in ".=^/")]
    return plain[: int(cfg["max_symbols"])]


def job(path: Path, args: dict[str, Any], log: Callable[[str], None]) -> tuple[str, str]:
    """Stream until `stop_at` New York time, saving flow and walls each minute (the bg_jobs worker runs this)."""
    from trade_ideas.core import schwab_client, schwab_stream

    cfg = config()
    state = schwab_client.status()
    if not state["configured"] or not state["signed_in"]:
        return "warning", "Schwab isn't signed in: sign in on Edge > Journal (Real trades)"
    until = _ny_today(datetime.now(NY), str(cfg["stop_at"]))
    if datetime.now(NY) >= until:
        return "info", "the session is over"
    prune(path, int(cfg["keep_days"]))
    collector = Collector(path, cfg)
    extra = [str(s) for s in args.get("symbols") or []]
    said = [time.time()]

    def every() -> None:
        collector.tick()
        if time.time() - said[0] >= 600:  # a line every 10 minutes, so the activity panel sees it's alive
            said[0] = time.time()
            log(f"{collector.saved} minutes of flow saved for {len(collector.seen)} stocks")

    try:
        asyncio.run(schwab_stream.stream(lambda: watched(path, cfg, extra), collector.on_data,
                                         until=until.timestamp(), every=every,
                                         resubscribe_s=float(cfg["resubscribe_minutes"]) * 60, log=log))
    finally:
        collector.flush(walls_at=collector.last_minute)
    return "success", f"saved {collector.saved} minutes of flow for {len(collector.seen)} stocks"


def ensure_running(path: Path, *, now: datetime | None = None,
                   start: Callable[..., Any] | None = None) -> str | None:
    """Start the job on a weekday between `start_from` and `stop_at` New York time when Schwab is signed in and
    it isn't already running. A note for the pipeline's log when it started it, else None."""
    from trade_ideas.core import bg_jobs, schwab_client

    cfg = config()
    moment = (now or datetime.now(NY)).astimezone(NY)
    if not cfg["enabled"] or moment.weekday() >= 5:
        return None
    if not (_ny_today(moment, str(cfg["start_from"])) <= moment < _ny_today(moment, str(cfg["stop_at"]))):
        return None
    state = schwab_client.status()
    if not state["configured"] or not state["signed_in"]:
        return None
    if bg_jobs.status(path, JOB)["state"] == "running":
        return None
    return "book flow stream started" if (start or bg_jobs.start)(path, JOB, {}) else None


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m trade_ideas.edge.book_flow")
    parser.add_argument("command", choices=["run", "show"])
    parser.add_argument("symbols", nargs="*")
    parser.add_argument("--db", default=str(settings.database_path()))
    parser.add_argument("--day", default=datetime.now(NY).strftime("%Y-%m-%d"))
    options = parser.parse_args(argv)
    path = Path(options.db)
    if options.command == "run":
        kind, text = job(path, {"symbols": options.symbols}, print)
        print(f"{kind}: {text}")
        return
    for symbol in options.symbols:
        flow = load_flow(path, symbol, options.day)
        book = load_walls(path, symbol, options.day)
        print(f"{symbol} {options.day}: {len(flow)} minutes, CVD {flow['cvd'].iloc[-1]:+,.0f}" if not flow.empty
              else f"{symbol} {options.day}: no flow")
        if not book.empty:
            bids = book[book["side"] == "bid"].groupby("price").agg(minutes=("minute", "nunique"),
                                                                     size=("size", "max"))
            print(bids.sort_values("minutes", ascending=False).head(8).to_string())


if __name__ == "__main__":
    main()
