"""Risk layer: position size from the stop, exposure and correlation warnings, and a take/pass checklist.

* **Size.** Shares = (account x risk %) / distance to the stop. With no stop in the post, a stop at
  `atr_stop_multiple` x ATR is assumed and labelled as such. The risk budget is cut to whatever room is
  left under `max_portfolio_risk_pct` of the account across trades marked open (watching entries aren't
  money at risk). Each open trade counts its saved shares (else the size this layer gives it) to its stop;
  one with no stop counts at an ATR stop, or a full trade's budget, never at zero.
* **Exposure.** Open and watching journal trades: count, net long/short, total $ at risk, and same-side pairs
  whose 60-day daily returns correlate above `correlation_threshold` (several longs in one theme are one bet;
  a long and a short that move together are a hedge). Correlated trades are grouped, so the summary says how many *separate* bets there really are, and the
  book's net exposure is weighted by each stock's beta to the benchmark (a long in a 2-beta stock moves
  like two of the index).
* **Checklist.** Plain yes/no checks computed from data, recorded with each take/pass decision so the
  Journal can later show whether passing or taking was right.
"""

from __future__ import annotations

import json
import math
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from trade_ideas.edge import edge_store
from trade_ideas.core import medallion
from trade_ideas.core import settings
from trade_ideas.edge import setups

_SCHEMA = """
CREATE TABLE IF NOT EXISTS trade_decisions (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    decision   TEXT NOT NULL CHECK (decision IN ('take', 'pass')),
    source     TEXT,
    author     TEXT,
    ticker     TEXT NOT NULL,
    side       TEXT NOT NULL CHECK (side IN ('long', 'short')),
    entry      REAL NOT NULL,
    target     REAL,
    stop       REAL,
    shares     INTEGER,
    checklist  TEXT,
    reason     TEXT,
    url        TEXT
);
"""


def ensure_schema(database) -> None:
    if database.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='trade_decisions'").fetchone():
        return
    database.executescript(_SCHEMA)
    database.commit()


@dataclass(frozen=True)
class Size:
    shares: int
    position_value: float
    risk_dollars: float
    stop_used: float | None
    stop_source: str  # "post", "ATR" or "none"
    note: str


def risk_room(open_risk: float, cfg: dict[str, Any] | None = None) -> float:
    """Dollars of risk still allowed under the portfolio cap, given the risk already open (never below 0)."""
    cfg = cfg or settings.risk()
    cap = float(cfg["account_size"]) * float(cfg.get("max_portfolio_risk_pct", 6.0)) / 100
    return max(cap - float(open_risk or 0.0), 0.0)


def position_size(side: str, entry: float, stop: float | None, atr_pct: float | None,
                  cfg: dict[str, Any] | None = None, open_risk: float | None = None, *,
                  stop_label: str = "post") -> Size:
    """Shares for one trade. With `open_risk` (the $ already at risk in open trades), the trade's budget is
    cut to fit under the portfolio cap. `stop_label` names a given stop in the note (``post`` by default;
    ``suggested`` for one this app proposed)."""
    cfg = cfg or settings.risk()
    budget = float(cfg["account_size"]) * float(cfg["risk_per_trade_pct"]) / 100
    capped = False
    if open_risk is not None:
        room = risk_room(open_risk, cfg)
        if room < budget:
            budget, capped = room, True
    sign = 1 if side == "long" else -1
    source = "post"
    if stop is None or (entry - stop) * sign <= 0:
        if not atr_pct:
            return Size(0, 0.0, 0.0, None, "none", "No stop in the post and no ATR yet: refresh prices to size it.")
        stop = entry * (1 - sign * float(cfg["atr_stop_multiple"]) * atr_pct / 100)
        source = "ATR"
    per_share = abs(entry - stop)
    shares = int(math.floor(budget / per_share)) if per_share > 0 else 0
    # Never more than the whole account in one position.
    shares = min(shares, int(float(cfg["account_size"]) // entry)) if entry > 0 else 0
    value = shares * entry
    label = stop_label if source == "post" else source
    article = "an" if label[:1].lower() in "aeiou" else "a"
    note = f"{shares} shares (${value:,.0f}) risks ${shares * per_share:,.0f} to {article} {label} stop at {stop:,.2f}"
    if capped:
        cap_pct = float(cfg.get("max_portfolio_risk_pct", 6.0))
        note += (f", cut to fit the {cap_pct:g}% portfolio risk cap (${budget:,.0f} of room left)" if budget > 0 else
                 f": none, because open trades already use the {cap_pct:g}% portfolio risk cap")
    return Size(shares, round(value, 2), round(shares * per_share, 2), round(stop, 4), source, note)


def _held_shares(row: Any) -> int | None:
    """The shares the journal says you hold, or None when it doesn't say (older entries)."""
    shares = getattr(row, "shares", None)
    if shares is None or pd.isna(shares) or int(shares) <= 0:
        return None
    return int(shares)


def trade_risk(row: Any, atr_pct: float | None, cfg: dict[str, Any]) -> tuple[float, str]:
    """``(dollars, stop_kind)`` one open trade can lose to its stop.

    The shares are the ones saved with the trade, else the size this layer would give it. A trade with no
    usable stop is counted at an `atr_stop_multiple` x ATR stop (``"ATR"``); with no ATR either, at a full
    per-trade risk budget (``"none"``), never at zero: a trade with no stop can lose the most."""
    entry = float(row.entry)
    sign = 1 if row.side == "long" else -1
    stop = None if pd.isna(row.stop) else float(row.stop)
    kind = "post"
    if stop is None or (entry - stop) * sign <= 0:
        if not atr_pct:
            # Without a stop or an ATR, assume a full trade's budget is at risk.
            return float(cfg["account_size"]) * float(cfg["risk_per_trade_pct"]) / 100, "none"
        stop = entry * (1 - sign * float(cfg["atr_stop_multiple"]) * float(atr_pct) / 100)
        kind = "ATR"
    held = _held_shares(row)
    shares = held if held is not None else position_size(row.side, entry, stop, None, cfg).shares
    return shares * abs(entry - stop), kind


def _atr_by_symbol(bars: pd.DataFrame, symbols: list[str]) -> dict[str, float | None]:
    if bars is None or bars.empty:
        return {}
    from trade_ideas.core import market_data  # here: the sizing layer only needs it for no-stop trades

    return {s: market_data.technicals(g).get("atr_pct") for s, g in bars.groupby("symbol") if s in symbols}


def exposure(trades: pd.DataFrame, bars: pd.DataFrame, cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Summary of the open/watching journal: counts, net direction, $ at risk, correlated pairs.

    Only trades marked *open* count toward ``risk_dollars`` and the portfolio cap: watching entries (auto-journaled
    picks, ideas you haven't entered) are not money at risk. Correlated pairs only link trades on the same side,
    since a long and a short that move together offset each other."""
    cfg = cfg or settings.risk()
    live = trades[trades["status"] != "closed"] if not trades.empty else trades
    out: dict[str, Any] = {"open": 0, "long": 0, "short": 0, "risk_dollars": 0.0, "pairs": [], "warnings": [],
                           "bets": 0, "clusters": [], "beta_net_pct": None, "betas": {}, "in_position": 0,
                           "no_stop": []}
    if live.empty:
        return out
    out["open"] = len(live)
    out["long"] = int((live["side"] == "long").sum())
    out["short"] = int((live["side"] == "short").sum())
    held = live[live["status"] == "open"]
    out["in_position"] = len(held)
    atr = _atr_by_symbol(bars, list(dict.fromkeys(held["ticker"])))
    total = 0.0
    for row in held.itertuples(index=False):
        dollars, kind = trade_risk(row, atr.get(row.ticker), cfg)
        total += dollars
        if kind != "post":
            out["no_stop"].append(row.ticker)
    out["risk_dollars"] = round(total, 2)
    sides = {s: set(live.loc[live["ticker"] == s, "side"]) for s in dict.fromkeys(live["ticker"])}
    symbols: list[str] = []
    if not bars.empty:
        closes = bars.pivot_table(index="bar_date", columns="symbol", values="close").sort_index().tail(61)
        returns = closes.pct_change(fill_method=None).dropna(how="all")
        symbols = [s for s in dict.fromkeys(live["ticker"]) if s in returns.columns]
        threshold = float(cfg["correlation_threshold"])
        for i, a in enumerate(symbols):
            for b in symbols[i + 1:]:
                if not sides[a] & sides[b]:
                    continue  # a long and a short that move together are a hedge, not one bet
                pair = returns[[a, b]].dropna()
                if len(pair) >= 20:
                    corr = float(pair[a].corr(pair[b]))
                    if corr >= threshold:
                        out["pairs"].append((a, b, round(corr, 2)))
        out["betas"] = betas(returns, symbols, str(settings.edge().get("benchmark") or "SPY").upper())
        out["beta_net_pct"] = beta_net_pct(held, out["betas"], cfg, atr)
    out["clusters"] = clusters(list(dict.fromkeys(live["ticker"])), out["pairs"])
    out["bets"] = len(dict.fromkeys(live["ticker"])) - sum(len(c) - 1 for c in out["clusters"])
    limit = int(cfg["max_open_positions"])
    if out["open"] > limit:
        out["warnings"].append(f"{out['open']} open/watching trades, above your limit of {limit}.")
    if out["open"] >= 3 and max(out["long"], out["short"]) == out["open"]:
        out["warnings"].append(f"All {out['open']} trades are {'long' if out['long'] else 'short'}: one market move hits them all.")
    if out["pairs"]:
        listed = ", ".join(f"{a}/{b} ({c:.2f})" for a, b, c in out["pairs"][:6])
        out["warnings"].append(f"Highly correlated positions, effectively the same bet: {listed}.")
        groups = "; ".join("/".join(c) for c in out["clusters"][:4])
        out["warnings"].append(f"{len(dict.fromkeys(live['ticker']))} tickers are really {out['bets']} separate "
                               f"bets: {groups} move together.")
    if out["no_stop"]:
        out["warnings"].append(f"No stop on {', '.join(dict.fromkeys(out['no_stop']))}: counted at a "
                               f"{float(cfg['atr_stop_multiple']):g} ATR stop (or a full trade's risk without prices).")
    budget = float(cfg["account_size"]) * float(cfg["risk_per_trade_pct"]) / 100
    if total > budget * limit:
        out["warnings"].append(f"${total:,.0f} at risk across trades, more than {limit} full-risk positions.")
    cap_pct = float(cfg.get("max_portfolio_risk_pct", 6.0))
    if total > float(cfg["account_size"]) * cap_pct / 100:
        out["warnings"].append(f"${total:,.0f} at risk to stops, above your {cap_pct:g}% portfolio risk cap: new "
                               "trades size to zero until some close.")
    return out


def clusters(symbols: list[str], pairs: list[tuple[str, str, float]]) -> list[list[str]]:
    """Groups of tickers linked by correlated pairs (a moves with b, b with c: one group), 2 or more each."""
    parent = {s: s for s in symbols}

    def root(s: str) -> str:
        while parent[s] != s:
            parent[s] = parent[parent[s]]
            s = parent[s]
        return s

    for a, b, _ in pairs:
        if a in parent and b in parent:
            parent[root(a)] = root(b)
    groups: dict[str, list[str]] = {}
    for s in symbols:
        groups.setdefault(root(s), []).append(s)
    return sorted((g for g in groups.values() if len(g) > 1), key=len, reverse=True)


def betas(returns: pd.DataFrame, symbols: list[str], benchmark: str, min_days: int = 20) -> dict[str, float]:
    """Each symbol's beta to the benchmark from the daily returns given (symbols with too few days are left out)."""
    if benchmark not in returns:
        return {}
    out = {}
    for symbol in symbols:
        if symbol == benchmark:
            out[symbol] = 1.0
            continue
        pair = returns[[symbol, benchmark]].dropna()
        variance = float(pair[benchmark].var(ddof=1)) if len(pair) >= min_days else 0.0
        if variance > 0:
            out[symbol] = round(float(pair[symbol].cov(pair[benchmark])) / variance, 2)
    return out


def beta_net_pct(live: pd.DataFrame, beta: dict[str, float], cfg: dict[str, Any],
                 atr: dict[str, float | None] | None = None) -> float | None:
    """Net market exposure of the open book as % of the account: sum of side x beta x position value.

    Position value is the shares saved with each trade times its entry, else the size this layer would give
    it (from its stop, or an ATR stop when it has none). None when no trade has a size and a beta."""
    account = float(cfg["account_size"])
    atr = atr or {}
    total, counted = 0.0, 0
    for row in live.itertuples(index=False):
        b = beta.get(row.ticker)
        if b is None:
            continue
        shares = _held_shares(row)
        if shares is None:
            stop = None if pd.isna(row.stop) else float(row.stop)
            shares = position_size(row.side, float(row.entry), stop, atr.get(row.ticker), cfg).shares
        if not shares:
            continue
        total += (1 if row.side == "long" else -1) * b * shares * float(row.entry)
        counted += 1
    return round(total / account * 100, 1) if counted and account else None


def checklist(row: Any, *, regime: dict[str, float | None] | None = None, flags: str = "",
              author_verdict: str | None = None, min_rr: float | None = None,
              uptrend: list[str] | None = None) -> list[tuple[str, bool | None]]:
    """``[(check, passed)]``; ``None`` means unknown. `row` needs direction/entry/target/stop/price.

    For a short, `uptrend` (``hold_risk.uptrend_reasons`` of the stock's bars; None = not checked) adds
    "Not shorting into a strong uptrend"."""
    min_rr = float(settings.edge()["min_rr"] if min_rr is None else min_rr)
    plan = setups.evaluate(getattr(row, "direction", None), getattr(row, "entry", None),
                           getattr(row, "target", None), getattr(row, "stop", None), getattr(row, "price", None),
                           getattr(row, "atr_pct", None))
    trend = None
    if regime and regime.get("dist_sma50_pct") is not None and plan.side:
        trend = (regime["dist_sma50_pct"] > 0) == (plan.side == "long")
    checks = [
        ("Entry, stop and target are all stated", bool(plan.entry_px and plan.stop_px and plan.target_px)),
        (f"Reward:risk at least {min_rr:g}", None if plan.rr is None else plan.rr >= min_rr),
        ("Price is at or before the entry (not chasing)", None if plan.state == "No price" else plan.state in ("At entry", "Waiting")),
        ("Stop is wider than daily noise", None if plan.stop_atr is None else "Stop tighter than daily noise" not in plan.flags),
        ("Trade is with the market trend (SPY vs 50-day)", trend),
        ("No safety flags (earnings, liquidity, hype, stale)", not flags),
        ("Author's record is not 'Fade'", None if author_verdict in (None, "Insufficient data") else author_verdict != "Fade"),
    ]
    if plan.side == "short":
        checks.append(("Not shorting into a strong uptrend", None if uptrend is None else not uptrend))
    return checks


def log_decision(path: Path, *, decision: str, ticker: str, side: str, entry: float, target: float | None,
                 stop: float | None, shares: int | None, checks: list[tuple[str, bool | None]], reason: str = "",
                 source: str | None = None, author: str | None = None, url: str | None = None,
                 state: str | None = None) -> int:
    """Save a take or pass. A take goes to the Journal: as **open** when price has reached the entry, or as
    **watching** ("taken (waiting for entry)") when the setup is still Waiting, so an order that hasn't filled
    isn't counted as money at risk. ``edge_store.settle`` opens it once a bar fills the entry."""
    if decision not in ("take", "pass"):
        raise ValueError("decision must be take or pass")
    symbol = setups.normalize_symbol(ticker)
    if symbol is None or side not in ("long", "short") or not entry:
        raise ValueError("a ticker, side and entry are required")
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        cursor = db.execute(
            "INSERT INTO trade_decisions (created_at,decision,source,author,ticker,side,entry,target,stop,shares,"
            "checklist,reason,url) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (medallion.utc_now(), decision, source, author, symbol, side, entry, target, stop, shares,
             json.dumps([[name, ok] for name, ok in checks]), reason or None, url),
        )
        db.commit()
    if decision == "take":
        # Taking a trade puts money at risk: it is journaled as open, with its shares, so the portfolio cap counts it.
        waiting = state == "Waiting"
        head = edge_store.TAKEN_WAITING if waiting else "taken"
        edge_store.add_trade(path, ticker=symbol, side=side, entry=entry, target=target, stop=stop, source=source,
                             author=author, url=url, status="watching" if waiting else "open", shares=shares or None,
                             notes=f"{head}: {shares or 0} shares" + (f" - {reason}" if reason else ""))
    return int(cursor.lastrowid)


def decisions(path: Path) -> pd.DataFrame:
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        return pd.read_sql_query("SELECT * FROM trade_decisions ORDER BY id DESC", db)


def decided(path: Path, *, days: int | None = None, now: str | None = None) -> dict[tuple[str, str], str]:
    """{(ticker, side): "✅ took Dec 20" | "⛔ passed Dec 20"} for setups you decided on in the last `days` days
    (``[edge] decided_days``), newest decision first. Setups and Today's plan use it to hide what you've done."""
    from datetime import datetime, timedelta, timezone

    days = int(settings.edge().get("decided_days", 3) if days is None else days)
    if days <= 0:
        return {}
    moment = datetime.fromisoformat(now.replace("Z", "+00:00")) if now else datetime.now(timezone.utc)
    since = (moment - timedelta(days=days)).isoformat(timespec="seconds")
    out: dict[tuple[str, str], str] = {}
    for row in decisions(path).itertuples(index=False):
        if str(row.created_at) < since:
            continue
        key = (str(row.ticker), str(row.side))
        if key in out:
            continue
        when = datetime.fromisoformat(str(row.created_at).replace("Z", "+00:00")).astimezone(medallion.market_tz())
        out[key] = f"{'✅ took' if row.decision == 'take' else '⛔ passed'} {when:%b %d}".replace(" 0", " ")
    return out


def review_decisions(frame: pd.DataFrame, bars: pd.DataFrame, calendar: Any = None) -> pd.DataFrame:
    """Replay each decision's plan: was taking (or passing) right in hindsight?

    With `calendar` (``hold_risk.Calendar``), ``earnings_in_hold`` names a report the replayed hold crossed
    (a win or loss that came from a report is luck either way)."""
    if frame.empty:
        return frame.assign(outcome=None, hindsight=None, earnings_in_hold=None)
    by_symbol = {s: g.sort_values("bar_date") for s, g in bars.groupby("symbol")} if not bars.empty else {}
    cfg = settings.edge()
    outcomes, verdicts, marks = [], [], []
    for row in frame.itertuples(index=False):
        result = setups.replay_plan(
            by_symbol.get(row.ticker), row.side, float(row.entry),
            None if pd.isna(row.target) else float(row.target), None if pd.isna(row.stop) else float(row.stop),
            setups.replay_start(row.created_at), fill_within=int(cfg["plan_fill_bars"]), hold_for=int(cfg["plan_hold_bars"]),
        )
        outcomes.append(result.outcome)
        marks.append(calendar.crossing(row.ticker, result.fill_date, result.last_date)
                     if calendar is not None and result.fill_date else None)
        won = result.outcome == "Target hit" or (
            result.outcome == "Timed out" and result.exit_px is not None
            and (result.exit_px - row.entry) * (1 if row.side == "long" else -1) > 0
        )
        lost = result.outcome == "Stopped out" or (result.outcome == "Timed out" and not won)
        if not (won or lost):
            verdicts.append("Too early to tell" if result.outcome in ("Open", "No data") else "Never triggered")
        elif row.decision == "take":
            verdicts.append("✅ Good take" if won else "❌ Taking lost")
        else:
            verdicts.append("✅ Good pass" if lost else "❌ Missed a winner")
    return frame.assign(outcome=outcomes, hindsight=verdicts, earnings_in_hold=marks)
