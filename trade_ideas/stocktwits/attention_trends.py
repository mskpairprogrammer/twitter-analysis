"""Is attention on Stocktwits building or fading? Watchers and message volume for Signal lab's attention tab.

Your own feeds say a ticker is unusually busy (``trade_ideas.edge.attention``). This adds what all of
Stocktwits is doing with it:

* **Chatter.** Stocktwits' daily message-volume score (0-100, normalized per symbol) from
  ``get_message_volume_history``: the average of the last `trend_recent_days` closed days against the
  `trend_base_days` before them. `trend_min_points` or more up is ``building``, as much down ``fading``,
  else ``steady``.
* **Watchers.** How many people watch the symbol (``get_symbol``'s watchlist count) now, against the oldest
  count saved at least `trend_watch_days` days earlier: from earlier checks here, and from the trending
  lists saved with each Market brief. `trend_watch_pct` % or more up is ``building``, as much down
  ``fading``; with no older count it's ``new``.

Only days that had closed before each check count, and a watcher change compares saved counts only, so a
check never uses anything it couldn't have known then. Checks are saved in ``st_attention`` (one row per
symbol per check). The page never calls Stocktwits on load: its button runs ``job`` in the background.
"""

from __future__ import annotations

import json
import time
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from trade_ideas.core import medallion
from trade_ideas.core import settings

_SCHEMA = """
CREATE TABLE IF NOT EXISTS st_attention (
    symbol      TEXT NOT NULL,
    checked_at  TEXT NOT NULL,            -- UTC, when Stocktwits was asked
    watchers    INTEGER,                  -- get_symbol watchlist_count
    volume      TEXT,                     -- JSON: the 1M message-volume series as returned
    PRIMARY KEY (symbol, checked_at)
);
"""
DEFAULTS = {"trend_symbols": 8, "trend_budget_s": 90, "trend_recent_days": 5, "trend_base_days": 20,
            "trend_min_points": 10.0, "trend_watch_days": 5, "trend_watch_pct": 1.0}
COLUMNS = ["symbol", "checked_at", "chatter_now", "chatter_before", "chatter", "watchers", "watchers_before",
           "watchers_since", "watchers_pct", "watching", "attention"]


def config() -> dict[str, Any]:
    cfg = settings.edge()
    return {k: type(v)(cfg.get(k, v)) for k, v in DEFAULTS.items()}


def ensure_schema(db) -> None:
    db.executescript(_SCHEMA)
    db.commit()


def _moment(stamp: object) -> datetime | None:
    try:
        moment = datetime.fromisoformat(str(stamp).replace("Z", "+00:00"))
    except ValueError:
        return None
    return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)


# ------------------------------------------------------------------ fetch


def fetch(symbols: list[str], *, run: Callable | None = None, cfg: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Watchers and the message-volume series for each symbol, in one Stocktwits session (read-only calls)."""
    from trade_ideas.stocktwits import stocktwits_client

    c = cfg or config()
    run = run or stocktwits_client.run
    wanted = list(dict.fromkeys(str(s).upper() for s in symbols if s))[: int(c["trend_symbols"])]

    async def work(session) -> list[dict[str, Any]]:
        if hasattr(session, "deadline"):
            session.deadline = time.monotonic() + float(c["trend_budget_s"])
        out = []
        for symbol in wanted:
            row: dict[str, Any] = {"symbol": symbol, "watchers": None, "volume": None}
            try:
                found = await session.call("get_symbol", symbol=symbol)
                if isinstance(found, dict) and isinstance(found.get("watchlist_count"), int):
                    row["watchers"] = int(found["watchlist_count"])
                series = await session.call("get_message_volume_history", symbol=symbol, zoom="1M")
                if isinstance(series, dict):
                    row["volume"] = series.get("series") or None
            except stocktwits_client.BudgetExceededError:
                break
            except stocktwits_client.StocktwitsError:
                pass
            if row["watchers"] is not None or row["volume"]:
                out.append(row)
        return out

    return run(work)


def save(path: Path, rows: list[dict[str, Any]], at: datetime) -> int:
    stamp = at.astimezone(timezone.utc).isoformat(timespec="seconds")
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        db.executemany("INSERT OR REPLACE INTO st_attention(symbol, checked_at, watchers, volume) VALUES (?,?,?,?)",
                       [(r["symbol"], stamp, r["watchers"], json.dumps(r["volume"]) if r["volume"] else None)
                        for r in rows])
        db.commit()
    return len(rows)


def targets(now: pd.DataFrame | None, limit: int) -> list[str]:
    """Tickers worth a Stocktwits check, from Signal lab's live attention table: unusual ones first, then the
    busiest. Used by the 📡 Check Stocktwits button and by 🔄 Refresh all."""
    if now is None or now.empty:
        return []
    unusual = now[~now["timing"].isin(["usual attention"])]["ticker"].tolist()
    busiest = now.sort_values("mentions", ascending=False)["ticker"].tolist()
    return list(dict.fromkeys(str(t).upper() for t in [*unusual, *busiest] if t))[:limit]


def job(path: Path, args: dict[str, Any], log: Callable[[str], None], *, fetcher: Callable | None = None,
        now: datetime | None = None) -> tuple[str, str]:
    """📡 Check Stocktwits as a background job (see trade_ideas.core.bg_jobs): args = {"symbols": [...]}."""
    symbols = [str(s) for s in args.get("symbols") or []]
    if not symbols:
        return "error", "No tickers to check."
    log(f"Asking Stocktwits about {', '.join(symbols[: int(config()['trend_symbols'])])}…")
    try:
        rows = (fetcher or fetch)(symbols)
    except Exception as error:  # noqa: BLE001 - shown on the page
        return "error", f"Couldn't read Stocktwits: {error}"
    saved = save(path, rows, now or datetime.now(timezone.utc))
    return "success", f"Checked {saved} ticker{'' if saved == 1 else 's'} on Stocktwits."


# ------------------------------------------------------------------ trends


def chatter_trend(series: list[dict[str, Any]] | None, checked: datetime, cfg: dict[str, Any]
                  ) -> tuple[float | None, float | None, str]:
    """``(recent avg, earlier avg, building | fading | steady | unknown)`` from closed days before `checked`."""
    values = []
    for bucket in series or []:
        at = _moment(bucket.get("time"))
        if at is not None and at < checked and bucket.get("value") is not None:
            values.append((at, float(bucket["value"])))
    values.sort()
    recent_n, base_n = int(cfg["trend_recent_days"]), int(cfg["trend_base_days"])
    if len(values) < recent_n + max(base_n // 2, 3):
        return None, None, "unknown"
    recent = [v for _, v in values[-recent_n:]]
    base = [v for _, v in values[-recent_n - base_n:-recent_n]]
    now, before = sum(recent) / len(recent), sum(base) / len(base)
    step = float(cfg["trend_min_points"])
    label = "building" if now - before >= step else "fading" if before - now >= step else "steady"
    return round(now, 1), round(before, 1), label


def _brief_watchers(path: Path, since: str) -> list[tuple[str, str, int]]:
    """(symbol, at, watchers) from the trending lists saved with Market briefs since `since`."""
    out: list[tuple[str, str, int]] = []
    with closing(medallion.connect(path)) as db:
        if not db.execute("SELECT name FROM sqlite_master WHERE name = 'market_briefs'").fetchone():
            return out
        for at, snapshot in db.execute("SELECT at, snapshot FROM market_briefs WHERE status = 'ok' AND at >= ? "
                                       "AND snapshot IS NOT NULL", (since,)):
            try:
                trending = (json.loads(snapshot) or {}).get("trending") or []
            except ValueError:
                continue
            for item in trending:
                if item.get("symbol") and isinstance(item.get("watchers"), int):
                    out.append((str(item["symbol"]).upper(), str(at), int(item["watchers"])))
    return out


def trends(path: Path, symbols: list[str] | None = None, *, cfg: dict[str, Any] | None = None) -> pd.DataFrame:
    """The latest check per symbol, with its chatter and watcher trends and one overall word.

    `attention` is ``building`` when either trend is building and neither is fading, ``fading`` the other
    way round, ``mixed`` when they disagree, else ``steady`` (or ``unknown`` with nothing to go on)."""
    c = cfg or config()
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        checks = pd.read_sql_query("SELECT symbol, checked_at, watchers, volume FROM st_attention ORDER BY checked_at",
                                   db)
    if symbols is not None:
        checks = checks[checks["symbol"].isin({str(s).upper() for s in symbols})]
    if checks.empty:
        return pd.DataFrame(columns=COLUMNS)
    oldest = (_moment(checks["checked_at"].min()) - timedelta(days=60)).isoformat(timespec="seconds")
    counts = [(s, a, w) for s, a, w in checks[["symbol", "checked_at", "watchers"]].itertuples(index=False)
              if pd.notna(w)] + _brief_watchers(path, oldest)
    rows = []
    for symbol, group in checks.groupby("symbol"):
        last = group.iloc[-1]
        checked = _moment(last["checked_at"])
        series = json.loads(last["volume"]) if last["volume"] else None
        now, before, chatter = chatter_trend(series, checked, c)
        watchers = int(last["watchers"]) if pd.notna(last["watchers"]) else None
        cutoff = checked - timedelta(days=int(c["trend_watch_days"]))
        older = sorted((_moment(a), int(w)) for s, a, w in counts
                       if s == symbol and _moment(a) is not None and _moment(a) <= cutoff)
        then_at, then = older[0] if older else (None, None)
        pct = round((watchers / then - 1) * 100, 2) if watchers is not None and then else None
        step = float(c["trend_watch_pct"])
        watching = ("unknown" if watchers is None else "new" if pct is None
                    else "building" if pct >= step else "fading" if pct <= -step else "steady")
        rows.append({"symbol": symbol, "checked_at": last["checked_at"], "chatter_now": now, "chatter_before": before,
                     "chatter": chatter, "watchers": watchers, "watchers_before": then,
                     "watchers_since": then_at.date().isoformat() if then_at else None, "watchers_pct": pct,
                     "watching": watching, "attention": overall(chatter, watching)})
    return pd.DataFrame(rows, columns=COLUMNS)


def overall(chatter: str, watching: str) -> str:
    moves = {chatter, watching} & {"building", "fading"}
    if moves == {"building", "fading"}:
        return "mixed"
    if moves:
        return moves.pop()
    return "steady" if {chatter, watching} & {"steady"} else "unknown"
