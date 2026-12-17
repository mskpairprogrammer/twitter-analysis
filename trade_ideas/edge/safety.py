"""Safety flags for trade ideas: penny stocks, thin volume, upcoming earnings, stale setups, hype bursts,
and calls against the market trend.

Flags are warnings, not verdicts. Ranking pushes flagged ideas down, alerts skip them, and the pages
show them, but nothing is hidden silently. A ticker with no cached prices gets no liquidity flag
(unknown is not the same as illiquid).

"Against market" (a long while the index is in a down trend, or a short in an up trend) is always
shown, but only counts as serious (kept out of alerts, ranked lower) when `[regime] hard_filter` is on.
"""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

from trade_ideas.core import earnings
from trade_ideas.edge import edge_store
from trade_ideas.edge import hold_risk
from trade_ideas.edge import regime
from trade_ideas.core import market_data
from trade_ideas.core import medallion
from trade_ideas.edge import scorecard
from trade_ideas.core import settings
from trade_ideas.edge import setups
from trade_ideas.stocktwits import stocktwits_store

STALE_STATES = {"Extended": "already ran toward target", "Target hit": "target already hit",
                "Invalidated": "stop already hit"}
# Flags that keep an idea out of alerts and push it to the bottom of the candidate pool.
# A ticker trading this many $ a day can't be pumped by a few accounts.
MEGA_LIQUID = 1_000_000_000
# Below this a burst of calls looks like a pump even when the authors aren't new.
SMALL_LIQUID = 50_000_000
SERIOUS = ("Penny stock", "Thinly traded", "Earnings", "Stale", "Possible hype")
AGAINST = "Against market"
# A report past `earnings_lookahead_days` but still inside a full plan hold: shown, not counted as serious.
HOLD_EARNINGS = "Hold may cross earnings"


def market_flag(direction: Any, state: regime.Regime) -> str | None:
    """'Against market (...)' when the idea's direction fights the index trend, else None."""
    side = setups.parse_side(direction)
    if side is None or regime.alignment(state.trend, 1 if side == "long" else -1) != "against":
        return None
    return f"{AGAINST} ({side} in a {settings.regime()['index']} {state.trend} trend)"


def earnings_flag(day: str, options: dict[str, Any] | None = None) -> str:
    """``Earnings <day>``, plus the move the options price in when the snapshot priced that same report.

    It keeps its ``Earnings`` start, so it still counts as a serious flag."""
    move = (options or {}).get("earnings_move_pct")
    if move and (options or {}).get("earnings_day") == day:
        return f"Earnings {day}, options price ±{move:.1f}%"
    return f"Earnings {day}"


def hold_earnings_flag(day: str, options: dict[str, Any] | None = None) -> str:
    """``Hold may cross earnings <day>``: a report later than the serious window but inside the plan hold."""
    return HOLD_EARNINGS + earnings_flag(day, options)[len("Earnings"):]


def liquidity_flags(liq: dict[str, Any], cfg: dict[str, Any] | None = None) -> list[str]:
    cfg = cfg or settings.safety()
    flags = []
    close, dollars = liq.get("close"), liq.get("avg_dollar_volume")
    if close is not None and close < float(cfg["min_price"]):
        flags.append(f"Penny stock (${close:,.2f})")
    if dollars is not None and dollars < float(cfg["min_dollar_volume"]):
        flags.append(f"Thinly traded (${dollars / 1e6:,.1f}M/day)")
    return flags


@dataclass(frozen=True)
class Burst:
    calls: int
    authors: int
    new_authors: int | None  # None when your history is too short to tell who is new

    def flag(self, avg_dollar_volume: float | None, window: int) -> str | None:
        """'Possible hype' text, or None when the burst looks like ordinary news flow."""
        if avg_dollar_volume is not None and avg_dollar_volume >= MEGA_LIQUID:
            return None  # a handful of accounts can't move a mega-cap
        if self.new_authors is not None and self.new_authors / self.authors >= 0.5:
            return f"Possible hype ({self.new_authors} of {self.authors} authors new, {self.calls} calls in {window}d)"
        if avg_dollar_volume is not None and avg_dollar_volume < SMALL_LIQUID:
            return f"Possible hype ({self.calls} calls in {window}d on a thinly traded stock)"
        return None


def hype_tickers(path: Path, today: date | None = None, cfg: dict[str, Any] | None = None) -> dict[str, Burst]:
    """Tickers whose calls in the last few days burst to at least 3x their prior 14-day rate.

    X and Stocktwits don't give account ages here, so "new" means first seen in *your* data within
    `hype_new_author_days`, and it is only judged once that source's history is long enough to tell
    a new account from one you simply started following.
    """
    cfg = cfg or settings.safety()
    today = today or date.today()
    window = int(cfg["hype_window_days"])
    new_days = int(cfg["hype_new_author_days"])
    start = today - timedelta(days=window - 1)
    calls = scorecard.collect_calls(path, since=(start - timedelta(days=14)).isoformat(), until=today.isoformat())
    if calls.empty:
        return {}
    first_seen: dict[tuple[str, str], str] = {}
    with closing(medallion.connect(path)) as db:
        medallion.init_schema(db)
        stocktwits_store.ensure_schema(db)
        for source, sql in (("x", "SELECT author, MIN(market_date) FROM bronze_tweets GROUP BY author"),
                            ("stocktwits", "SELECT username, MIN(market_date) FROM st_messages GROUP BY username")):
            for author, day in db.execute(sql):
                first_seen[(source, edge_store.author_key(author))] = day
    cutoff = (today - timedelta(days=new_days)).isoformat()
    history_ok = {
        source: bool(days) and min(days) <= (today - timedelta(days=2 * new_days)).isoformat()
        for source in ("x", "stocktwits")
        for days in [[d for (s, _), d in first_seen.items() if s == source and d]]
    }
    recent = calls[calls["call_date"] >= start.isoformat()]
    baseline = calls[calls["call_date"] < start.isoformat()]
    out: dict[str, Burst] = {}
    for ticker, group in recent.groupby("ticker"):
        authors = group.drop_duplicates(["source", "author_key"])
        if len(authors) < int(cfg["hype_min_authors"]):
            continue
        expected = len(baseline[baseline["ticker"] == ticker]) / 14 * window
        if len(group) < 3 * max(expected, 1):
            continue
        judged = [(s, k) for s, k in zip(authors["source"], authors["author_key"]) if history_ok.get(s)]
        new = sum(1 for key in judged if (first_seen.get(key) or "") >= cutoff) if judged else None
        out[ticker] = Burst(len(group), len(judged) if judged else len(authors), new)
    return out


def flag_frame(
    path: Path,
    frame: pd.DataFrame,
    *,
    today: date | None = None,
    bars: pd.DataFrame | None = None,
    quotes: dict[str, dict[str, Any]] | None = None,
    hype: dict[str, Burst] | None = None,
    market: regime.Regime | None = None,
) -> pd.DataFrame:
    """Add ``symbol``, ``safety_flags`` (text) and ``flag_count`` (serious flags) to an ideas frame.

    The frame needs ``ticker`` and, for the stale check, ``direction``/``entry``/``target``/``stop``.
    Uses cached prices and earnings only (call the refresh functions first for fresh data).
    """
    cfg = settings.safety()
    today = today or date.today()
    out = frame.copy()
    if out.empty:
        return out.assign(symbol=None, safety_flags=None, flag_count=0)
    symbols = [setups.normalize_symbol(t) for t in out["ticker"]]
    wanted = sorted({s for s in symbols if s})
    bars = market_data.load_bars(path, wanted) if bars is None else bars
    quotes = market_data.quotes(path, wanted) if quotes is None else quotes
    by_symbol = {s: g for s, g in bars.groupby("symbol")} if not bars.empty else {}
    # Look across a whole plan hold; only reports within `earnings_lookahead_days` count as serious.
    upcoming = earnings.upcoming(path, wanted, today, hold_risk.earnings_window_days(safety_cfg=cfg))
    near = (today + timedelta(days=int(cfg["earnings_lookahead_days"]))).isoformat()
    try:  # what the options price in for the report, from the daily Schwab snapshot
        from trade_ideas.edge import vol

        moves = vol.latest(path, [s for s in wanted if s in upcoming], today=today.isoformat())
    except Exception:  # noqa: BLE001 - a flag must never break a page
        moves = {}
    if hype is None:
        try:
            hype = hype_tickers(path, today, cfg)
        except Exception:  # noqa: BLE001 - a flag must never break a page
            hype = {}
    if market is None:
        try:
            market = regime.current(path, today.isoformat())
        except Exception:  # noqa: BLE001
            market = regime.Regime()
    serious = SERIOUS + ((AGAINST,) if settings.regime()["hard_filter"] else ())
    texts, counts = [], []
    for position, symbol in enumerate(symbols):
        flags: list[str] = []
        if symbol:
            flags += liquidity_flags(market_data.liquidity(by_symbol.get(symbol)), cfg)
            if symbol in upcoming:
                maker = earnings_flag if upcoming[symbol] <= near else hold_earnings_flag
                flags.append(maker(upcoming[symbol], moves.get(symbol)))
            if symbol in hype:
                text = hype[symbol].flag(market_data.liquidity(by_symbol.get(symbol))["avg_dollar_volume"],
                                         int(cfg["hype_window_days"]))
                if text:
                    flags.append(text)
            row = out.iloc[position]
            price = (quotes.get(symbol) or {}).get("price")
            if price is not None and {"direction", "entry"} <= set(out.columns):
                state = setups.evaluate(row.get("direction"), row.get("entry"), row.get("target"), row.get("stop"), price).state
                if state in STALE_STATES:
                    flags.append(f"Stale: {STALE_STATES[state]}")
        if "direction" in out.columns:
            text = market_flag(out.iloc[position].get("direction"), market)
            if text:
                flags.append(text)
        texts.append("; ".join(flags))
        counts.append(sum(1 for f in flags if f.startswith(serious)))
    out["symbol"] = symbols
    out["safety_flags"] = texts
    out["flag_count"] = counts
    return out
