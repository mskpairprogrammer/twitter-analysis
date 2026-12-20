"""Market brief: trade ideas from your Stocktwits watchlist and trending list, checked against your own data.

Each brief is built in two steps and saved, so the Market brief page always has the latest one:

1. **Gather** (no AI): Stocktwits trending symbols, the messages on your watchlist (which symbols it is
   talking about, and which way), Stocktwits sentiment for the busiest names, then for each candidate:
   your stored X / Stocktwits-feed / YouTube calls over the last `calls_days`, price action from daily
   bars (1-day and 5-day change, distance from the 50-day average and the 52-week high), and upcoming
   earnings. The market backdrop adds SPY, QQQ, the YouTube channel agreement panel and the market
   regime (calm / choppy / stressed, with any side that has lost money in that state muted). For the top
   `why_symbols` trending names it also reads their most-engaged Stocktwits posts right now, and it puts
   candidates whose daily moves have tracked each other over the last `theme_days` sessions into theme
   groups (average correlation of daily returns at least `theme_min_corr`). For the `mood_symbols` busiest
   names it reads Stocktwits' daily mood history, so each has how far its mood moved over `mood_days`
   sessions and whether that agrees with the price move (see `mood_read`).
2. **Write**: Gemini turns that snapshot into a short backdrop and a handful of ideas (stance, the signal
   behind it, what argues against it, and a plan with a trigger and a stop), using only the numbers given,
   plus one line per trending name on why people are talking about it, from those posts only, and a name
   and one shared summary for each theme group. The posts
   themselves are not saved with the brief (only how many were read), since they can hold anything.

If Stocktwits can't be reached (sign-in expired, rate limit), the brief is still written from your stored
calls and prices, and says so. The pipeline refreshes it every `interval_market_minutes` while the US
market is open and every `interval_minutes` otherwise; the page's Refresh button makes one any time.
"""

from __future__ import annotations

import json
import threading
from collections import Counter
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Literal

import pandas as pd
from pydantic import BaseModel, Field

from trade_ideas.core import earnings
from trade_ideas.core import extractors
from trade_ideas.core import market_data
from trade_ideas.core import markets
from trade_ideas.core import medallion
from trade_ideas.core import settings

POST_CHARS = 280  # each top post is clipped to this many characters before Gemini reads it
_SCHEMA = """
CREATE TABLE IF NOT EXISTS market_briefs (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    at        TEXT NOT NULL,
    status    TEXT NOT NULL,          -- ok | error
    trigger   TEXT NOT NULL,          -- auto | manual
    model     TEXT,
    snapshot  TEXT,                   -- JSON: everything the brief was written from
    brief     TEXT,                   -- JSON: Brief
    error     TEXT
);
"""
BACKDROP = ("SPY", "QQQ")
_LOCK = threading.Lock()

PROMPT = """You write a short market brief for one active trader, from a JSON snapshot of data.

The snapshot has: Stocktwits trending symbols (price, % change, watchers); what the trader's Stocktwits
watchlist is talking about (mentions, bullish/bearish tags); Stocktwits sentiment scores (0-100 with a
label); and per candidate symbol the trader's own stored calls over the last few days by source (X,
stocktwits = their followed feed, youtube = channel views), daily price action (1d and 5d % change,
% from the 50-day average, % from the 52-week high, ATR %), upcoming earnings dates, and (when known) dealer
gamma levels from the option chain: regime (positive = dealers trade against moves, expect rotation and
failed breakouts; negative = moves can extend), flip, call wall and put wall. `backdrop` has SPY/QQQ price
action and gamma, and which way YouTube channels agree on markets. Use walls as likely targets or stops.
`backdrop.market_regime` has today's market state (calm, choppy or stressed, from the index trend, the VIX
and the 10-year yield) and `muted`: sides (long or short) whose past calls lost money in this state. When a
side is muted, don't give it high confidence; prefer the other stance, `watch` or `avoid`, and say why.
`trending_posts` has, for some trending symbols, their most-engaged Stocktwits posts right now (`text`,
`likes`). `themes` lists groups of candidate symbols whose daily moves have tracked each other lately
(`corr`: average correlation of daily returns; `chg_5d_pct`: the group's average 5-day move).
Per candidate, `mood` (when known) has the Stocktwits mood score now (0-100), `change`: how many points it
moved over `days` sessions, and `vs_price`: `momentum` when the mood moved with the 5-day price move,
`contrarian` when it moved against it (the crowd buying a falling stock or souring on a rising one). Treat
momentum as support for trading with the trend and contrarian as a warning or a fade setup, and say which.

Write:
- `backdrop`: 2-3 sentences on the market (index trend, risk mood, this week's key events from the data).
- `ideas`: 4 to 7 of the most actionable ideas, best first. Prefer names where several sources agree, or
  where sources clearly disagree with each other or with the price trend (say which is likely right and
  why). Event setups around earnings are useful; so are "avoid" calls on falling knives.
  For each idea:
  * `symbol`: the ticker as given.
  * `stance`: long | short | event | avoid | watch.
  * `headline`: under 12 words.
  * `signal`: the evidence for it, citing the actual numbers (calls by source, sentiment score, % moves).
  * `caution`: what argues against it, with numbers.
  * `plan`: a concrete trigger, where the stop goes (a price or level derived from the data, e.g. the
    last close, the 50-day average, a % below), and when to exit. Never hold through earnings unless
    the stance is `event`, and then prefer defined-risk options.
  * `confidence`: low | medium | high. High only when 3+ independent signals agree with the trend.
- `trending_why`: one entry per symbol in `trending_posts`: `symbol` as given, and `why`: under 15 words on
  why people are talking about it, from those posts only (for example "earnings beat and raised guidance",
  "valuation worries after the run", "short squeeze talk"). Say what the posters say, not whether it's true.
  When the posts give no reason (jokes, tickers only), write "no clear reason in the posts". Never repeat
  names, addresses or other details about private people, insults or links.
- `theme_notes`: one entry per group in `themes`, in the same order: `tickers` exactly as given for that
  group, `name`: 2 to 4 words for what ties them together (for example "AI infrastructure", "regional
  banks", "crypto miners"; "moving together" when nothing in the data says why), and `summary`: one
  sentence on what the group is doing as a whole, from the numbers and posts given.
Use only the data given; don't invent news, prices or levels. Plain language, no hype, no disclaimers."""


class Idea(BaseModel):
    symbol: str
    stance: Literal["long", "short", "event", "avoid", "watch"]
    headline: str
    signal: str
    caution: str
    plan: str
    confidence: Literal["low", "medium", "high"]


class TrendingWhy(BaseModel):
    symbol: str
    why: str


class ThemeNote(BaseModel):
    tickers: list[str] = Field(default_factory=list)
    name: str
    summary: str


class Brief(BaseModel):
    backdrop: str
    ideas: list[Idea] = Field(default_factory=list)
    trending_why: list[TrendingWhy] = Field(default_factory=list)  # older briefs have none
    theme_notes: list[ThemeNote] = Field(default_factory=list)  # older briefs have none


def ensure_schema(db) -> None:
    db.executescript(_SCHEMA)
    db.commit()


# ------------------------------------------------------------------ gather


def _mentions(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Per symbol on the watchlist feed: messages, and how many were tagged bullish / bearish."""
    counts, bulls, bears = Counter(), Counter(), Counter()
    for message in messages:
        symbols = {str(s).upper() for s in message.get("symbols") or [] if s}
        for symbol in symbols:
            counts[symbol] += 1
            bulls[symbol] += message.get("sentiment") == "Bullish"
            bears[symbol] += message.get("sentiment") == "Bearish"
    return [{"symbol": s, "messages": n, "bullish": bulls[s], "bearish": bears[s]} for s, n in counts.most_common()]


def top_posts(page: Any, keep: int) -> list[dict[str, Any]]:
    """The posts worth reading from a `get_symbol_messages(filter="top")` page: text clipped to POST_CHARS,
    with likes; posts that are only cashtags or a few words are dropped, most-liked first."""
    import re

    out = []
    for message in (page or {}).get("messages") or []:
        text = " ".join(str(message.get("body") or "").split())
        words = re.sub(r"\$[A-Za-z][A-Za-z0-9.]{0,9}", "", text).split()
        if len(words) < 4:
            continue
        clipped = text if len(text) <= POST_CHARS else text[: POST_CHARS - 1].rstrip() + "…"
        out.append({"text": clipped, "likes": int(message.get("likes") or 0)})
    return sorted(out, key=lambda p: -p["likes"])[: int(keep)]


def stocktwits_data(cfg: dict[str, Any], local_symbols: list[str], *, run: Callable | None = None) -> dict[str, Any]:
    """Trending, watchlist mentions and sentiment from Stocktwits in one MCP session."""
    import time

    from trade_ideas.stocktwits import stocktwits_client

    run = run or stocktwits_client.run

    async def work(session) -> dict[str, Any]:
        if hasattr(session, "deadline"):
            session.deadline = time.monotonic() + float(cfg["stocktwits_budget_s"])
        out: dict[str, Any] = {"trending": [], "watchlist": None, "mentions": [], "sentiment": {}}
        trending = await session.call("get_trending_symbols", asset_class="all", limit=int(cfg["trending_limit"]))
        out["trending"] = [
            {"symbol": t.get("symbol"), "title": t.get("title"), "price": t.get("price"),
             "change_pct": round(float(t["change"]), 2) if t.get("change") is not None else None,
             "watchers": t.get("watchers"), "rank": t.get("rank")}
            for t in (trending or {}).get("symbols") or [] if t.get("symbol")]
        listing = await session.call("get_watchlist_feed")
        lists = (listing or {}).get("watchlists") or []
        wanted = str(cfg.get("watchlist") or "").strip().lower()
        chosen = next((w for w in lists if str(w.get("name", "")).lower() == wanted), lists[0] if lists else None)
        messages: list[dict[str, Any]] = []
        if chosen:
            out["watchlist"] = chosen.get("name")
            cursor = None
            for _ in range(int(cfg["watchlist_pages"])):
                page = await session.call("get_watchlist_feed", watchlist_id=int(chosen["id"]), limit=50, max=cursor)
                batch = (page or {}).get("messages") or []
                messages += batch
                cursor = ((page or {}).get("cursor") or {}).get("max")
                if not batch or not (page or {}).get("more") or not cursor:
                    break
        out["watchlist_messages"] = len(messages)
        out["mentions"] = _mentions(messages)
        order = [m["symbol"] for m in out["mentions"][:10]] + [t["symbol"] for t in out["trending"]] + local_symbols
        for symbol in list(dict.fromkeys(order))[: int(cfg["sentiment_symbols"])]:
            try:
                found = await session.call("get_sentiment", symbol=symbol)
            except stocktwits_client.BudgetExceededError:
                break
            except stocktwits_client.StocktwitsError:
                continue
            if isinstance(found, dict):
                out["sentiment"][symbol] = {"score": found.get("score"), "label": found.get("label"),
                                            "bullish_pct": found.get("bullish_pct")}
        out["trending_posts"] = {}
        for item in out["trending"][: int(cfg["why_symbols"])]:
            try:
                page = await session.call("get_symbol_messages", symbol=item["symbol"], filter="top",
                                          limit=int(cfg["why_fetch"]))
            except stocktwits_client.BudgetExceededError:
                break
            except stocktwits_client.StocktwitsError:
                continue
            if posts := top_posts(page, int(cfg["why_posts"])):
                out["trending_posts"][item["symbol"]] = posts
        out["mood_history"] = {}
        for symbol in list(out["sentiment"])[: int(cfg["mood_symbols"])]:
            try:
                found = await session.call("get_sentiment_history", symbol=symbol, zoom="1M")
            except stocktwits_client.BudgetExceededError:
                break
            except stocktwits_client.StocktwitsError:
                continue
            if isinstance(found, dict) and found.get("series"):
                out["mood_history"][symbol] = found["series"]
        return out

    return run(work)


def local_calls(path: Path, days: int, today: date) -> dict[str, dict[str, dict[str, int]]]:
    """{market: {source: {"bullish": n, "bearish": n}}} from stored X, Stocktwits-feed and YouTube calls."""
    from trade_ideas.edge import scorecard

    calls = scorecard.collect_calls(path, youtube=True)
    if calls.empty:
        return {}
    recent = calls[calls["call_date"].astype(str) >= (today - timedelta(days=days)).isoformat()]
    out: dict[str, dict[str, dict[str, int]]] = {}
    for (ticker, source, direction), n in recent.groupby(["ticker", "source", "direction"]).size().items():
        side = out.setdefault(markets.market_of(ticker), {}).setdefault(str(source), {"bullish": 0, "bearish": 0})
        side["bullish" if int(direction) > 0 else "bearish"] += int(n)
    return out


def price_action(path: Path, symbols: list[str]) -> dict[str, dict[str, float | None]]:
    """Per symbol from cached daily bars: last close and date, 1d/5d %, % from the 50-day average and 52-week high."""
    bars = market_data.load_bars(path, symbols)
    out: dict[str, dict[str, float | None]] = {}
    for symbol, group in bars.groupby("symbol"):
        frame = group.sort_values("bar_date")
        close = frame["close"].astype(float).dropna()
        if len(close) < 2:
            continue
        last = float(close.iloc[-1])
        tech = market_data.technicals(frame)

        def pct(a: float, b: float) -> float | None:
            return round((a / b - 1) * 100, 1) if b else None

        out[str(symbol)] = {
            "close": round(last, 2), "as_of": str(frame["bar_date"].iloc[-1]),
            "chg_1d_pct": pct(last, float(close.iloc[-2])),
            "chg_5d_pct": pct(last, float(close.iloc[-6])) if len(close) >= 6 else None,
            "vs_50d_pct": round(tech["dist_sma50_pct"], 1) if tech["dist_sma50_pct"] is not None else None,
            "from_52w_high_pct": pct(last, float(close.tail(252).max())),
            "atr_pct": round(tech["atr_pct"], 1) if tech["atr_pct"] is not None else None,
        }
    return out


def mood_change(series: list[dict[str, Any]] | None, now: float | None, moment: datetime,
                days: int) -> dict[str, Any] | None:
    """How far the mood moved: `now` (the live score) against the daily bucket `days` sessions back.

    Only buckets that had closed before `moment` count (Stocktwits stamps each day at 23:59:59 New York
    time, so today's unfinished bucket is never used). Returns ``{"then", "then_at", "change"}`` or None."""
    if now is None or not series:
        return None
    done = []
    for bucket in series:
        try:
            at = datetime.fromisoformat(str(bucket.get("time")).replace("Z", "+00:00"))
        except ValueError:
            continue
        if at.tzinfo and at < moment and bucket.get("value") is not None:
            done.append((at, float(bucket["value"])))
    done.sort()
    if len(done) < int(days):
        return None
    at, then = done[-int(days)]
    return {"then": round(then), "then_at": at.date().isoformat(), "change": round(float(now) - then)}


def mood_read(change: float | None, price_5d_pct: float | None, *, min_move: float,
              min_price_pct: float) -> dict[str, str] | None:
    """Does the mood move agree with the price move? ``{"vs_price": momentum | contrarian, "text"}`` or None
    when either move is too small to say (under `min_move` points or `min_price_pct` %)."""
    if change is None or price_5d_pct is None or abs(change) < min_move or abs(price_5d_pct) < min_price_pct:
        return None
    mood_up, price_up = change > 0, price_5d_pct > 0
    if mood_up and price_up:
        return {"vs_price": "momentum", "text": "the crowd grew more bullish as the price rose"}
    if not mood_up and not price_up:
        return {"vs_price": "momentum", "text": "the crowd grew more bearish as the price fell"}
    if mood_up:
        return {"vs_price": "contrarian", "text": "the crowd grew more bullish while the price fell"}
    return {"vs_price": "contrarian", "text": "the crowd grew more bearish while the price rose"}


def themes(bars: pd.DataFrame, symbols: list[str], *, as_of: str, days: int, min_corr: float,
           max_groups: int, max_size: int = 6) -> list[dict[str, Any]]:
    """Groups of symbols whose daily returns tracked each other over the last `days` sessions up to `as_of`.

    Average-linkage clustering: two groups join while the average correlation between their members is at
    least `min_corr`. Only groups of two or more come back, the most tightly linked first, each with its
    average pairwise correlation and average 5-day move. Uses closes on or before `as_of` only."""
    if bars is None or bars.empty or len(symbols) < 2:
        return []
    frame = bars[(bars["symbol"].isin(symbols)) & (bars["bar_date"].astype(str) <= as_of)]
    closes = frame.pivot_table(index="bar_date", columns="symbol", values="close", aggfunc="last").sort_index()
    returns = closes.tail(int(days) + 1).pct_change(fill_method=None).iloc[1:]
    need = max(int(days * 2 / 3), 10)
    returns = returns.loc[:, returns.notna().sum() >= need]
    if returns.shape[1] < 2:
        return []
    corr = returns.corr(min_periods=need)
    names = [s for s in symbols if s in corr.columns]
    groups: list[list[str]] = [[s] for s in names]

    def link(a: list[str], b: list[str]) -> float:
        values = [corr.at[x, y] for x in a for y in b]
        values = [v for v in values if pd.notna(v)]
        return sum(values) / len(values) if len(values) == len(a) * len(b) else float("nan")

    while True:
        best, pair = min_corr, None
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                if len(groups[i]) + len(groups[j]) > max_size:
                    continue
                value = link(groups[i], groups[j])
                if pd.notna(value) and value >= best:
                    best, pair = value, (i, j)
        if pair is None:
            break
        i, j = pair
        groups[i] = groups[i] + groups[j]
        del groups[j]
    out = []
    for group in groups:
        if len(group) < 2:
            continue
        pairs = [corr.at[x, y] for n, x in enumerate(group) for y in group[n + 1:]]
        five = [float(closes[s].dropna().iloc[-1] / closes[s].dropna().iloc[-6] - 1) * 100
                for s in group if closes[s].dropna().size >= 6]
        out.append({"tickers": group, "corr": round(float(sum(pairs) / len(pairs)), 2),
                    "chg_5d_pct": round(sum(five) / len(five), 1) if five else None})
    return sorted(out, key=lambda g: -g["corr"])[: int(max_groups)]


def regime_view(path: Path, today: str | None = None) -> dict[str, Any]:
    """Today's market state and how past calls did in each state (see ``edge.regime``).

    Returns ``{"regime": Regime, "stats": by_state frame, "muted": {side: reason}, "signals": frame,
    "horizon": int, "basis": label}``. Past calls are tagged with the state from the close before each
    call, and only calls whose whole horizon has passed are scored, so nothing here peeks ahead."""
    from trade_ideas.edge import regime
    from trade_ideas.edge import scorecard

    cfg = settings.edge()
    horizon = int(cfg["scorecard_horizon"])
    bars = market_data.load_bars(path)
    regimes = regime.table(bars)
    current = regime.as_of(regimes, today or date.today().isoformat())
    out: dict[str, Any] = {"regime": current, "stats": regime.by_state(pd.DataFrame(), ""), "muted": {},
                           "signals": pd.DataFrame(), "horizon": horizon, "basis": ""}
    calls = scorecard.backtest_calls(path)
    if calls.empty or bars.empty:
        return out
    outcomes = scorecard.compute_outcomes(calls, bars, [horizon])
    try:
        from trade_ideas.edge import vol

        vols = vol.table(path)
    except Exception:  # noqa: BLE001 - option data is optional
        vols = pd.DataFrame()
    featured = scorecard.add_features(outcomes, scorecard.collect_calls(path, youtube=True),
                                      scorecard.collect_scores(path), regimes, vols)
    featured["market_state"] = regime.state_tag(regimes, featured["call_date"])
    column, label = scorecard.pick_basis(featured, horizon)
    cap = float(cfg["return_cap_pct"])
    featured[column] = featured[column].clip(-cap, cap)
    out["stats"] = regime.by_state(featured, column)
    out["muted"] = regime.muted_sides(out["stats"], current.state)
    out["signals"] = regime.signals_by_state(featured, horizon)
    out["basis"] = label
    return out


def regime_snapshot(view: dict[str, Any]) -> dict[str, Any]:
    """The part of `regime_view` the brief is written from (JSON-safe)."""
    current = view["regime"]
    return {"state": current.state, "as_of": current.as_of, "summary": current.summary(),
            "muted": dict(view["muted"])}


def mood_row(st: dict[str, Any], symbol: str, price: dict[str, Any] | None, moment: datetime,
             cfg: dict[str, Any]) -> dict[str, Any] | None:
    """A candidate's `mood`: score and bull/bear split now, the change over `mood_days`, and mood vs price."""
    now = (st.get("sentiment") or {}).get(symbol) or {}
    if now.get("score") is None:
        return None
    days = int(cfg["mood_days"])
    moved = mood_change((st.get("mood_history") or {}).get(symbol), now.get("score"), moment, days)
    bull = now.get("bullish_pct")
    out: dict[str, Any] = {"score": now["score"], "days": days, "change": moved["change"] if moved else None,
                           "since": moved["then_at"] if moved else None,
                           "bullish_pct": round(float(bull)) if bull is not None else None}
    read = mood_read(out["change"], (price or {}).get("chg_5d_pct"), min_move=float(cfg["mood_min_move"]),
                     min_price_pct=float(cfg["mood_min_price_pct"]))
    out["vs_price"], out["read"] = (read["vs_price"], read["text"]) if read else (None, None)
    return out


def latest_moods(path: Path) -> tuple[str | None, dict[str, dict[str, Any]]]:
    """``(when, {symbol: mood})`` from the newest brief, for pages that show the crowd's mood without calling
    Stocktwits. Empty when no brief has moods yet."""
    brief = latest(path)
    if not brief or not brief["snapshot"]:
        return None, {}
    moods = {}
    for row in brief["snapshot"].get("candidates") or []:
        if row.get("mood"):
            moods[str(row["symbol"]).upper()] = row["mood"]
            moods.setdefault(markets.market_of(str(row["symbol"])), row["mood"])
    return brief["at"], moods


def gather(path: Path, *, now: datetime | None = None, stocktwits: Callable[..., dict[str, Any]] | None = None,
           refresh_prices: bool = True) -> dict[str, Any]:
    """The snapshot a brief is written from (see the module docstring). Never raises for one bad source."""
    cfg = settings.brief()
    moment = now or datetime.now(timezone.utc)
    today = moment.astimezone(medallion.market_tz()).date()
    notes: list[str] = []
    calls = local_calls(path, int(cfg["calls_days"]), today)
    busiest = sorted(calls, key=lambda m: -sum(v for side in calls[m].values() for v in side.values()))
    st: dict[str, Any] = {"trending": [], "watchlist": None, "mentions": [], "sentiment": {}, "watchlist_messages": 0,
                          "trending_posts": {}, "mood_history": {}}
    try:
        st = (stocktwits or stocktwits_data)(cfg, busiest[:10])
    except Exception as error:  # noqa: BLE001 - the brief still works from stored data
        notes.append(f"Stocktwits unavailable ({error}); trending, watchlist and sentiment are missing.")
    candidates = list(dict.fromkeys(
        [m["symbol"] for m in st["mentions"][: int(cfg["watchlist_symbols"])]]
        + [t["symbol"] for t in st["trending"][: int(cfg["trending_symbols"])]]
        + busiest[: int(cfg["local_symbols"])]))
    index_markets = {markets.market_of(b) for b in BACKDROP}  # SPY/SPX/ES and QQQ/NDX/NQ go in the backdrop
    seen: set[str] = set(index_markets)
    unique = []
    for symbol in candidates:  # BTC.X from Stocktwits and BTC from your calls are one market: keep the first
        if symbol and (market := markets.market_of(symbol)) not in seen:
            seen.add(market)
            unique.append(symbol)
    candidates = unique[: int(cfg["max_candidates"])]
    priced = [markets.priced_as(c) for c in candidates]
    if refresh_prices:
        try:
            from trade_ideas.edge import regime

            market_data.refresh(path, list(dict.fromkeys([*BACKDROP, *regime.symbols(), *priced])))
            earnings.refresh(path, today, days=10)
        except Exception as error:  # noqa: BLE001
            notes.append(f"Price refresh failed ({error}); using cached prices.")
    prices = price_action(path, [*BACKDROP, *priced])
    upcoming = earnings.upcoming(path, priced, start=today, days=10)
    levels = gamma_today(path, [*BACKDROP, *priced], moment)
    trending = {t["symbol"]: t for t in st["trending"]}
    mentions = {m["symbol"]: m for m in st["mentions"]}
    rows = []
    for symbol, quoted in zip(candidates, priced):
        rows.append({
            "symbol": symbol,
            "trending": {k: trending[symbol].get(k) for k in ("rank", "change_pct", "watchers")} if symbol in trending else None,
            "watchlist": {k: mentions[symbol][k] for k in ("messages", "bullish", "bearish")} if symbol in mentions else None,
            "stocktwits_sentiment": st["sentiment"].get(symbol),
            "your_calls": calls.get(markets.market_of(symbol), {}),
            "price": prices.get(quoted),
            "earnings": upcoming.get(quoted),
            "gamma": levels.get(quoted),
            "mood": mood_row(st, symbol, prices.get(quoted), moment, cfg),
        })
    groups: list[dict[str, Any]] = []
    try:
        quoted_as = dict(zip(priced, candidates))
        found = themes(market_data.load_bars(path, priced), priced, as_of=today.isoformat(),
                       days=int(cfg["theme_days"]), min_corr=float(cfg["theme_min_corr"]),
                       max_groups=int(cfg["max_themes"]))
        groups = [{**g, "tickers": [quoted_as[t] for t in g["tickers"]]} for g in found]
    except Exception as error:  # noqa: BLE001 - themes are context; the brief still works without them
        notes.append(f"Theme groups unavailable ({error}).")
    market_regime: dict[str, Any] | None = None
    try:
        market_regime = regime_snapshot(regime_view(path, today.isoformat()))
    except Exception as error:  # noqa: BLE001 - the regime is context; the brief still works without it
        notes.append(f"Market regime unavailable ({error}).")
    alignment: list[dict[str, Any]] = []
    try:
        from trade_ideas.youtube import yt_summary

        alignment = [{"market": a["name"], "direction": a["direction"], "channels": len(a["channels"]),
                      "disagree": len(a["against"])} for a in yt_summary.alignment(path, now=moment)]
    except Exception:  # noqa: BLE001 - YouTube is optional
        pass
    return {
        "at": moment.isoformat(timespec="seconds"), "today": today.isoformat(), "notes": notes,
        "watchlist": st.get("watchlist"), "watchlist_messages": st.get("watchlist_messages", 0),
        "trending": st["trending"], "mentions": st["mentions"][:20],
        "trending_posts": st.get("trending_posts") or {},
        "themes": groups,
        "backdrop": {"prices": {s: prices.get(s) for s in BACKDROP},
                     "gamma": {s: levels[s] for s in BACKDROP if s in levels},
                     "your_calls": {m: calls.get(m, {}) for m in ("SPX", "NDX")},
                     "youtube_agreement": alignment, "market_regime": market_regime},
        "candidates": rows,
    }


def gamma_today(path: Path, symbols: list[str], moment: datetime) -> dict[str, dict[str, Any]]:
    """Today's saved gamma levels (from Schwab's option chain) for the symbols that have them."""
    try:
        from trade_ideas.edge import gamma

        keep = ("regime", "flip", "call_wall", "put_wall")
        return {g["symbol"]: {k: g[k] for k in keep} for g in gamma.today(path, symbols, now=moment)}
    except Exception:  # noqa: BLE001 - gamma is optional context
        return {}


# ------------------------------------------------------------------ write and store


def ask_gemini(model: str, snapshot: dict[str, Any]) -> Brief:
    from google import genai
    from google.genai import types

    if missing := extractors.missing_key("gemini"):
        raise ValueError(f"Set {missing} in .env to write market briefs")
    client = genai.Client(http_options=types.HttpOptions(timeout=180_000))
    response = client.models.generate_content(
        model=model, contents=json.dumps(snapshot, separators=(",", ":")),
        config=types.GenerateContentConfig(system_instruction=PROMPT, response_mime_type="application/json",
                                           response_schema=Brief, temperature=0.3),
    )
    if not response.text:
        raise ValueError("Gemini returned no brief")
    return Brief.model_validate_json(response.text)


def model_name() -> str:
    cfg = settings.brief()
    chosen = str(cfg.get("model") or "").strip() or settings.gemini_chat_default()
    return extractors.resolve_settings("gemini", chosen or None)[1]


def checked(brief: Brief, snapshot: dict[str, Any]) -> Brief:
    """Keep only the why-lines for symbols whose posts were actually read (one each, first wins), and one theme
    note per theme group in the snapshot (notes for groups that weren't computed are dropped)."""
    read = set((snapshot or {}).get("trending_posts") or {})
    seen: set[str] = set()
    kept = []
    for line in brief.trending_why:
        symbol = str(line.symbol).upper().lstrip("$")
        if symbol in read and symbol not in seen and line.why.strip():
            seen.add(symbol)
            kept.append(TrendingWhy(symbol=symbol, why=" ".join(line.why.split())))
    # One note per computed theme group, matched by its tickers; a group the model skipped gets a plain name.
    notes = {frozenset(str(t).upper().lstrip("$") for t in n.tickers): n for n in brief.theme_notes}
    themed = []
    for group in (snapshot or {}).get("themes") or []:
        note = notes.get(frozenset(group["tickers"]))
        themed.append(ThemeNote(tickers=list(group["tickers"]), name=" ".join(note.name.split()) if note else "Moving together",
                                summary=" ".join(note.summary.split()) if note else ""))
    return brief.model_copy(update={"trending_why": kept, "theme_notes": themed})


def saved(snapshot: dict[str, Any]) -> dict[str, Any]:
    """The snapshot as stored: post texts dropped (strangers' words), how many were read per symbol kept."""
    out = dict(snapshot)
    out.pop("mood_history", None)  # already boiled down into each candidate's `mood`
    if "trending_posts" in out:
        out["trending_posts_read"] = {s: len(p) for s, p in (out.pop("trending_posts") or {}).items()}
    return out


def make(path: Path, *, trigger: str = "manual", gather_fn: Callable[[Path], dict[str, Any]] | None = None,
         ask: Callable[[str, dict[str, Any]], Brief] = ask_gemini, now: datetime | None = None) -> dict[str, Any]:
    """Gather, write and save one brief; returns it as `load` would. A failure is saved too, then raised."""
    if not _LOCK.acquire(blocking=False):
        raise RuntimeError("a market brief is already being written")
    try:
        model = model_name()
        snapshot: dict[str, Any] | None = None
        try:
            snapshot = (gather_fn or gather)(path)
            brief = checked(ask(model, snapshot), snapshot)
            status, body, error = "ok", brief.model_dump_json(), None
        except Exception as failure:  # noqa: BLE001 - recorded, then re-raised for the caller
            status, body, error = "error", None, f"{type(failure).__name__}: {failure}"[:500]
        at = (now or datetime.now(timezone.utc)).isoformat(timespec="seconds")
        with closing(medallion.connect(path)) as db:
            ensure_schema(db)
            db.execute("INSERT INTO market_briefs(at, status, trigger, model, snapshot, brief, error) VALUES (?,?,?,?,?,?,?)",
                       (at, status, trigger, model, json.dumps(saved(snapshot)) if snapshot else None, body, error))
            db.commit()
        if error:
            raise RuntimeError(error)
        return latest(path)  # type: ignore[return-value]
    finally:
        _LOCK.release()


def _row(row: tuple) -> dict[str, Any]:
    keys = ("id", "at", "status", "trigger", "model", "snapshot", "brief", "error")
    out = dict(zip(keys, row))
    out["snapshot"] = json.loads(out["snapshot"]) if out["snapshot"] else None
    out["brief"] = json.loads(out["brief"]) if out["brief"] else None
    return out


def latest(path: Path, *, ok_only: bool = True) -> dict[str, Any] | None:
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        row = db.execute("SELECT id, at, status, trigger, model, snapshot, brief, error FROM market_briefs "
                         + ("WHERE status = 'ok' " if ok_only else "") + "ORDER BY id DESC LIMIT 1").fetchone()
    return _row(row) if row else None


def history(path: Path, limit: int = 30) -> list[dict[str, Any]]:
    """Recent briefs (newest first), without their snapshots: id, at, status, trigger, error."""
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        rows = db.execute("SELECT id, at, status, trigger, error FROM market_briefs ORDER BY id DESC LIMIT ?",
                          (int(limit),)).fetchall()
    return [dict(zip(("id", "at", "status", "trigger", "error"), r)) for r in rows]


def load(path: Path, brief_id: int) -> dict[str, Any] | None:
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        row = db.execute("SELECT id, at, status, trigger, model, snapshot, brief, error FROM market_briefs "
                         "WHERE id = ?", (int(brief_id),)).fetchone()
    return _row(row) if row else None


def minutes_until_due(path: Path, *, market_open: bool, now: datetime | None = None) -> float:
    """0 when a scheduled brief is due; else minutes until it is (failed attempts count, so it can't spin)."""
    cfg = settings.brief()
    interval = float(cfg["interval_market_minutes"] if market_open else cfg["interval_minutes"])
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        last = db.execute("SELECT at FROM market_briefs ORDER BY id DESC LIMIT 1").fetchone()
    if not last:
        return 0.0
    age = ((now or datetime.now(timezone.utc)) - datetime.fromisoformat(last[0])).total_seconds() / 60
    return max(0.0, interval - age)


def auto_due(path: Path, *, market_open: bool, running: bool, pipeline_running: bool,
             now: datetime | None = None) -> bool:
    """True when the open app should start a scheduled brief in the background: briefs and the app schedule are on,
    one is due (failed attempts count, so a failing brief can't restart every few seconds), and neither a brief job
    nor a pipeline run (which writes its own) is under way."""
    cfg = settings.brief()
    if not cfg["enabled"] or not cfg.get("app_schedule", True) or running or pipeline_running:
        return False
    return minutes_until_due(path, market_open=market_open, now=now) <= 0


def job(path: Path, args: dict[str, Any], log: Callable[[str], None]) -> tuple[str, str]:
    """🔄 Refresh now (or the app's schedule, with args {"trigger": "auto"}) as a background job (see
    trade_ideas.core.bg_jobs)."""
    log("Reading Stocktwits and your data, then writing the brief…")
    try:
        make(path, trigger=str(args.get("trigger") or "manual"))
    except Exception as error:  # noqa: BLE001 - shown on the page
        return "error", f"Couldn't write a brief: {error}"
    return "success", "New brief written."
