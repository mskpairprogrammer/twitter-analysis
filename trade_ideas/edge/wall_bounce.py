"""The wall bounce: a 5-minute-bar version of the long you take at a big resting bid in Bookmap.

The trade (your favorite): a stock sells off into a level where a large bid has rested all session, the selling
dries up hour by hour, then buyers take over at the level and the price lifts off it. Bookmap shows the resting
bid and the real CVD; cached 5-minute bars show neither. Each step here uses what the bars can show, so a pass
is a **candidate** to check in Bookmap, never a trade on its own.

1. **Wall.** The session low, snapped to a nearby round number (135.00, 42.50, ...) within `tol_pct`% of the
   price, tested at least `min_tests` times (touches at least `touch_gap` bars apart; lows of the
   `prior_sessions` sessions before at the same price count too), with no 5-minute close below it by more than
   the tolerance. A low that holds is the bars' stand-in for a resting bid that never got pulled.
2. **Sell-off.** From the session high before the low down to the wall: at least `min_drop_atr` daily ATRs.
3. **Exhaustion.** Volume dries up on the last leg: the median bar volume in the hour of the low is under
   `fade_share` of the busiest hour of the decline. Bars can't show delta (buys minus sells): estimates from
   5-minute bars call a drifting-down hour heavy selling even when the footprint shows it nearly flat, so delta
   is left to Bookmap or the footprint chart.
4. **Trigger.** Price lifts off the wall: the low is in the last `trigger_hours` hours, and the price is back
   at least `bounce_share` of the sell-off above the wall and above the high of the bar that made the low. Or the
   second chance: after that first lift, price comes back to within `retest_pct`% of the wall without touching it
   (a higher low, in the last `trigger_hours` hours) and lifts `retest_bounce_share` of the sell-off off that low
   and closes above its bar's high. The stop stays under the wall, so the retest risks less for the same target.
5. **Plan.** Entry at the price, stop `stop_atr` daily ATRs (at least the tolerance) under the wall, target the
   nearest volume node above (the busiest prices of the last `profile_sessions` sessions, the session high
   otherwise) giving at least `min_rr` reward:risk.

**Pass**: all five. **Watch**: a wall held after a sell-off, still waiting on the rest (a stock to open in
Bookmap). **Fail**: anything else. Hours are New York clock hours, like a 1-hour chart. Yahoo's 5-minute volume
has the odd late block print 50-100x its neighbours, so each bar is capped at `volume_cap` times its session's
median first.

`replay` runs the rule on every cached session: enter at the open of the bar after a pass, exit at the stop,
the target or the session close (a bar that touches both counts as a stop); up to `replay_trades` trades a
session, each after the last one ended, so retests get measured too.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from trade_ideas.core import settings

DEFAULTS: dict[str, Any] = {
    "tol_pct": 0.25, "min_tests": 1, "touch_gap": 3, "prior_sessions": 2, "min_drop_atr": 0.5,
    "fade_share": 0.6, "bounce_share": 0.15, "retest_pct": 0.75, "retest_bounce_share": 0.075, "replay_trades": 2, "trigger_hours": 2, "stop_atr": 0.1,
    "min_rr": 1.5, "profile_sessions": 5, "bins": 40, "node_share": 0.5, "min_session_bars": 12, "volume_cap": 10,
    "alert": True, "alert_from": "09:45", "alert_until": "15:30", "fresh_minutes": 45, "symbols": [],
}
VERDICTS = ["fail", "partial", "pass"]
NY = "America/New_York"
ATR_DAYS = 14


def config(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    if cfg is not None:
        return {**DEFAULTS, **cfg}
    try:
        return {**DEFAULTS, **settings.section("wall_bounce")}
    except KeyError:
        return dict(DEFAULTS)


@dataclass
class Check:
    verdict: str                          # pass | partial | fail | n/a
    session: str | None = None            # New York date of the bars judged
    wall: float | None = None
    tests: int = 0
    drop_atr: float | None = None
    fade: float | None = None             # median bar volume in the low's hour / the decline's busiest hour
    retest: float | None = None           # the higher low of a retest of the wall that triggered
    entry: float | None = None
    stop: float | None = None
    target: float | None = None
    rr: float | None = None
    missing: list[str] = field(default_factory=list)
    flow: str = ""                        # what Schwab's stream saw at the wall (edge/book_flow.py), if anything

    @property
    def text(self) -> str:
        """One line for the Setups column."""
        if self.verdict == "n/a":
            return ", ".join(self.missing[:1])
        label = {"pass": "✅ Pass", "partial": "🟡 Watch", "fail": "❌ Fail"}[self.verdict]
        wall = f"wall {self.wall:g} ({self.tests} test{'' if self.tests == 1 else 's'})" if self.wall is not None else ""
        if self.verdict == "pass":
            again = f", higher low {self.retest:g}" if self.retest is not None else ""
            return (f"{label}: {wall}{again}, volume down to {self.fade:.0%} on the last leg, {self.rr:.1f}R to "
                    f"{self.target:g}; {self.flow or 'check delta in Bookmap'}")
        bits = [b for b in [wall if self.verdict == "partial" else "", *self.missing[:2],
                            self.flow if self.verdict == "partial" else ""] if b]
        return f"{label}: " + ", ".join(bits) if bits else label

    @property
    def plan(self) -> str:
        if self.entry is None or self.stop is None:
            return ""
        return (f"long {self.entry:g}, stop {self.stop:g}" + (f", target {self.target:g}" if self.target else ""))


# ------------------------------------------------------------------ pieces


def round_step(price: float) -> float:
    return 1.0 if price >= 50 else 0.5 if price >= 10 else 0.1


def snap(level: float, price: float, tol: float) -> float:
    """The round number nearest `level` when it is within `tol`, else the level itself (2 decimals)."""
    step = round_step(price)
    near = round(level / step) * step
    return round(near if abs(near - level) <= tol else level, 2)


def daily_atr(daily: pd.DataFrame | None, before: str | None = None) -> float | None:
    """Average true range of the last `ATR_DAYS` daily bars (before the day `before`, when given)."""
    if daily is None or daily.empty:
        return None
    d = daily.sort_values("bar_date")
    if before:
        d = d[d["bar_date"].astype(str).str[:10] < before]
    d = d.tail(ATR_DAYS + 1)
    if len(d) < 5:
        return None
    h, l, c = (d[k].to_numpy(dtype=float) for k in ("high", "low", "close"))
    tr = np.maximum(h[1:], c[:-1]) - np.minimum(l[1:], c[:-1])
    value = float(np.nanmean(tr))
    return value if value > 0 else None


def volume_nodes(typical: np.ndarray, volume: np.ndarray, cfg: dict[str, Any]) -> list[float]:
    """Prices of the busiest bins (local peaks at least `node_share` of the top one), lowest first."""
    keep = np.isfinite(typical) & np.isfinite(volume) & (volume > 0)
    typical, volume = typical[keep], volume[keep]
    if len(typical) < 10:
        return []
    lo, hi = float(typical.min()), float(typical.max())
    if hi <= lo:
        return []
    edges = np.linspace(lo, hi, int(cfg["bins"]) + 1)
    hist, _ = np.histogram(typical, bins=edges, weights=volume)
    centers = (edges[:-1] + edges[1:]) / 2
    floor = hist.max() * float(cfg["node_share"])
    padded = np.concatenate([[-1.0], hist, [-1.0]])
    peaks = [i for i in range(len(hist)) if hist[i] >= floor and hist[i] >= padded[i] and hist[i] >= padded[i + 2]]
    return [round(float(centers[i]), 2) for i in peaks]


def with_session(bars: pd.DataFrame, volume_cap: float = 10.0) -> pd.DataFrame:
    """Regular-hours bars (09:30-16:00 New York) with their New York `day` and clock `hour`, oldest first."""
    if bars is None or bars.empty:
        return pd.DataFrame(columns=["ts", "open", "high", "low", "close", "volume", "day", "hour"])
    out = bars.sort_values("ts").copy()
    local = pd.to_datetime(out["ts"], utc=True).dt.tz_convert(NY)
    minutes = local.dt.hour * 60 + local.dt.minute
    out["day"] = local.dt.strftime("%Y-%m-%d")
    out["hour"] = local.dt.strftime("%H:00")
    # Yahoo leaves the live snapshot of an unfinished bar behind at an odd minute with no volume (20:14, 20:56):
    # drop those, except the newest bar, which is the live price.
    stray = (local.dt.minute % 5 != 0) & (out["volume"].fillna(0) <= 0)
    stray.iloc[-1:] = False
    out = out[(minutes >= 9 * 60 + 30) & (minutes < 16 * 60) & ~stray].reset_index(drop=True)
    # Yahoo's 5-minute volume carries the odd late block print (a bar 80-100x its neighbours): cap each bar at
    # `cap` times its session's median so one print can't decide an hour's volume or a volume node.
    cap = out.groupby("day")["volume"].transform("median") * float(volume_cap)
    out["volume"] = out["volume"].fillna(0).clip(upper=cap.where(cap > 0))
    return out


# ------------------------------------------------------------------ the check


def check(intraday: pd.DataFrame, daily: pd.DataFrame | None = None, price: float | None = None,
          cfg: dict[str, Any] | None = None, *, today: str | None = None) -> Check:
    """The check for one stock's cached 5-minute bars (several sessions) as of its newest bar.

    `price` replaces the newest close (a live quote). With `today` (a New York date), bars from an older session
    give ``n/a``: an alert must never fire on yesterday's tape."""
    c_ = config(cfg)
    bars = with_session(intraday, float(c_["volume_cap"]))
    if bars.empty:
        return Check("n/a", missing=["no 5-minute bars"])
    session = str(bars["day"].iloc[-1])
    if today and session != today:
        return Check("n/a", session, missing=[f"no bars today (last {session})"])
    day, history = _split(bars, session, c_)
    return _judge(_arrays(day), len(day), _Past(history, c_), session, daily_atr(daily, session), price, c_)


def _day_slices(bars: pd.DataFrame) -> dict[str, slice]:
    """Each session's rows in `bars` (sorted by time, so a session is one run of rows)."""
    days = bars["day"].to_numpy(dtype=object)
    if not len(days):
        return {}
    starts = np.flatnonzero(np.r_[True, days[1:] != days[:-1]])
    ends = np.r_[starts[1:], len(days)]
    return {str(days[s]): slice(int(s), int(e)) for s, e in zip(starts, ends)}


def _split(bars: pd.DataFrame, session: str, c_: dict[str, Any], slices: dict[str, slice] | None = None
           ) -> tuple[pd.DataFrame, list[pd.DataFrame]]:
    """(the session's bars, each session before it that the wall tests and the volume profile use, oldest first)."""
    slices = slices if slices is not None else _day_slices(bars)
    days = list(slices)
    keep = days[:days.index(session)][-max(int(c_["prior_sessions"]), int(c_["profile_sessions"]) - 1, 0):]
    return bars.iloc[slices[session]].reset_index(drop=True), [bars.iloc[slices[d]] for d in keep]


def _arrays(day: pd.DataFrame) -> dict[str, np.ndarray]:
    out = {k: day[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close", "volume")}
    out["hour"] = day["hour"].str[:2].astype(int).to_numpy() if len(day) else np.zeros(0, dtype=int)
    out["typical"] = (out["high"] + out["low"] + out["close"]) / 3
    return out


class _Past:
    """What the check needs from the sessions before: their lows (newest last) and their volume profile bars."""

    def __init__(self, history: list[pd.DataFrame], c_: dict[str, Any]):
        self.lows = [float(d["low"].min()) for d in history]
        keep = history[-(int(c_["profile_sessions"]) - 1):] if int(c_["profile_sessions"]) > 1 and history else []
        part = pd.concat(keep) if keep else pd.DataFrame(columns=["high", "low", "close", "volume"])
        self.typical = ((part["high"] + part["low"] + part["close"]) / 3).to_numpy(dtype=float)
        self.volume = part["volume"].to_numpy(dtype=float)


def _judge(a: dict[str, np.ndarray], n: int, past: _Past, session: str, atr: float | None, price: float | None,
           c_: dict[str, Any]) -> Check:
    """The check on the first `n` bars of a session (`a` from `_arrays`), with the sessions before it."""
    out = Check("fail", session)
    if n < int(c_["min_session_bars"]):
        out.verdict = "n/a"
        out.missing.append("session too young")
        return out
    h, l, c, v, hour = a["high"][:n], a["low"][:n], a["close"][:n], a["volume"][:n], a["hour"][:n]
    last = float(price) if price else float(c[-1])
    out.entry = round(last, 2)
    tol = last * float(c_["tol_pct"]) / 100

    # 1. Wall: the session low, snapped to a round number, tested and held
    low_at = int(np.nanargmin(l))
    wall = snap(float(l[low_at]), last, tol)
    out.wall = wall
    prior_lows = past.lows[-int(c_["prior_sessions"]):] if int(c_["prior_sessions"]) else []
    touches = np.flatnonzero(l <= wall + tol)
    tests, last_touch = 0, -10**9
    for i in touches:
        if i - last_touch >= int(c_["touch_gap"]):
            tests += 1
        last_touch = i
    tests += sum(1 for p in prior_lows if abs(p - wall) <= tol)
    out.tests = tests
    held = not bool((c < wall - tol).any()) and last >= wall - tol
    if tests < int(c_["min_tests"]):
        out.missing.append(f"low tested {tests}x, need {int(c_['min_tests'])}")
    if not held:
        out.missing.append(f"closed below {wall:g}")

    # 2. Sell-off into it
    top_at = int(np.nanargmax(h[:low_at + 1]))
    drop = float(h[top_at]) - wall
    if atr:
        out.drop_atr = round(drop / atr, 2)
        sold_off = drop >= float(c_["min_drop_atr"]) * atr
    else:
        sold_off = drop >= last * 0.02  # no daily bars: a 2% drop
    if not sold_off:
        out.missing.append("no sell-off into it")
    if not held or tests < int(c_["min_tests"]) or not sold_off:
        return out
    out.verdict = "partial"

    # 3. Exhaustion: the median bar volume in the low's hour against the decline's busiest hour
    low_hour = int(hour[low_at])
    leg_h, leg_v = hour[top_at:], v[top_at:]
    per_bar = {int(x): float(np.median(leg_v[leg_h == x])) for x in np.unique(leg_h)}  # median: one print can't move it
    busiest = max((per_bar[x] for x in per_bar if x < low_hour), default=0.0)
    if busiest <= 0:
        out.missing.append("no earlier hour of the sell-off to compare")
        faded = False
    else:
        out.fade = round(float(per_bar[low_hour]) / float(busiest), 2)
        faded = out.fade < float(c_["fade_share"])
        if not faded:
            out.missing.append(f"volume still {out.fade:.0%} of the heaviest hour")

    # 4. Trigger: a fresh low and the price lifting off it, or a higher-low retest of the wall lifting again
    recent = sorted(set(hour.tolist()))[-int(c_["trigger_hours"]):]
    bounce = float(c_["bounce_share"]) * drop
    fresh = low_hour in recent
    lifted = last >= wall + bounce and last > float(h[low_at])
    away = np.flatnonzero(c[low_at + 1:] >= wall + bounce)  # the first lift off the wall
    if not (fresh and lifted) and len(away) and low_at + 1 + int(away[0]) + 1 < len(l):
        after = low_at + 1 + int(away[0]) + 1
        back = after + int(np.nanargmin(l[after:]))
        retest = float(l[back])
        if (wall + tol < retest <= wall * (1 + float(c_["retest_pct"]) / 100) and int(hour[back]) in recent
                and last >= retest + float(c_["retest_bounce_share"]) * drop and last > float(h[back])):
            out.retest = round(retest, 2)
    if out.retest is None:
        if not fresh:
            out.missing.append("the low is old, no higher-low retest")
        elif not lifted:
            out.missing.append("waiting for the lift off the wall")
    if not (faded and (out.retest is not None or (fresh and lifted))):
        return out

    # 5. Plan
    pad = max(tol, float(c_["stop_atr"]) * atr) if atr else tol
    out.stop = round(wall - pad, 2)
    risk = last - out.stop
    nodes = volume_nodes(np.concatenate([past.typical, a["typical"][:n]]), np.concatenate([past.volume, v]), c_)
    targets = [x for x in nodes if x > last] + [round(float(h.max()), 2)]
    for target in sorted(set(targets)):
        if risk > 0 and (target - last) / risk >= float(c_["min_rr"]):
            out.target, out.rr = target, round((target - last) / risk, 2)
            break
    if out.target is None:
        out.missing.append(f"less than {float(c_['min_rr']):g}R to the next volume node")
        return out
    out.verdict = "pass"
    return out


# ------------------------------------------------------------------ the rule on every cached session


def replay(intraday: pd.DataFrame, daily: pd.DataFrame | None = None, cfg: dict[str, Any] | None = None
           ) -> pd.DataFrame:
    """One row per trade: entry at the next bar's open after a pass (skipped when that open has already used up
    over half the room to the stop), exit at the stop, the target or the session's last close; a new trade only
    after the last one ended, at most `replay_trades` a session per symbol. `retest` marks a higher-low entry.
    Columns: symbol, day, wall, retest, entry, stop, target, exit, reason, r."""
    c_ = config(cfg)
    rows = []
    for symbol, group in intraday.groupby("symbol"):
        bars = with_session(group, float(c_["volume_cap"]))
        own = daily[daily["symbol"] == symbol].sort_values("bar_date") if daily is not None and not daily.empty else None
        slices = _day_slices(bars)
        for session in list(slices)[1:]:  # the first cached session has no prior sessions to profile
            full, history = _split(bars, session, c_, slices)
            atr = daily_atr(own, session)
            arrays, past = _arrays(full), _Past(history, c_)
            o, hi, lo, cl = arrays["open"], arrays["high"], arrays["low"], arrays["close"]
            last = len(full) - 1
            end, trades = int(c_["min_session_bars"]) - 1, 0
            while end < last and trades < int(c_["replay_trades"]):  # a pass needs a next bar to fill
                found = _judge(arrays, end + 1, past, session, atr, None, c_)
                if found.verdict != "pass":
                    end += 1
                    continue
                fill = end + 1
                entry = float(o[fill])
                risk = entry - found.stop
                if risk < 0.5 * (found.entry - found.stop):
                    end += 1  # the next open already gave back over half the room to the stop: no trade
                    continue
                exit_px, reason, j = float(cl[last]), "close", last
                for j in range(fill, last + 1):
                    if lo[j] <= found.stop:
                        exit_px, reason = min(found.stop, float(o[j])), "stop"
                        break
                    if hi[j] >= found.target:
                        exit_px, reason = max(found.target, float(o[j])), "target"
                        break
                rows.append({"symbol": symbol, "day": session, "wall": found.wall, "retest": found.retest is not None,
                             "entry": round(entry, 2), "stop": found.stop, "target": found.target,
                             "exit": round(exit_px, 2), "reason": reason, "r": round((exit_px - entry) / risk, 2)})
                trades += 1
                end = j + 1  # the next trade starts after this one ended
    return pd.DataFrame(rows, columns=["symbol", "day", "wall", "retest", "entry", "stop", "target", "exit", "reason",
                                       "r"])


def summary(results: pd.DataFrame) -> str:
    if results.empty:
        return "no passes in the cached sessions"
    wins = float((results["r"] > 0).mean())
    return (f"{len(results)} passes, {wins:.0%} winners, average {results['r'].mean():+.2f}R "
            f"(median {results['r'].median():+.2f}R; {int((results['reason'] == 'target').sum())} targets, "
            f"{int((results['reason'] == 'stop').sum())} stops, {int((results['reason'] == 'close').sum())} at the close)")




# ------------------------------------------------------------------ live scan (the alert's list)


def universe(path) -> list[str]:
    """Stocks the live scan watches: the latest consolidation's ideas, your most-screenshotted stocks
    (`[style] core_symbols`) and `[wall_bounce] symbols`. Indices, futures, crypto and broad ETFs are left out."""
    from trade_ideas.edge import style_model

    found: list[str] = [str(s).upper() for s in config().get("symbols", []) or []]
    try:
        from trade_ideas.combined import combined_rankings
        from trade_ideas.edge import setups

        current = combined_rankings.latest(path)
        if current.job_id is not None and current.status != "error":
            ideas, _ = combined_rankings.items_frame(path, current.job_id)
            found += [x for x in (setups.normalize_symbol(t) for t in ideas.get("ticker", [])) if x]
    except Exception:  # noqa: BLE001 - a missing ranking leaves the other symbols
        pass
    try:
        found += style_model.favorites(path, int(settings.style().get("core_symbols", 0) or 0))
    except Exception:  # noqa: BLE001
        pass
    return [s for s in dict.fromkeys(found) if s and s not in style_model.NOT_STOCKS]


def live(path, *, now: pd.Timestamp | None = None, symbols: list[str] | None = None,
         refresh: bool = False) -> list[tuple[str, Check]]:
    """(symbol, check) for each watched stock passing on today's bars, when its newest bar is at most
    `fresh_minutes` old. With `refresh`, the watched stocks' 5-minute bars are downloaded first where the cache is
    older than `[edge] intraday_stale_minutes` (the pipeline's prices step runs far less often than the alerts)."""
    from trade_ideas.core import market_data

    c_ = config()
    moment = (now if now is not None else pd.Timestamp.now(tz="UTC")).tz_convert("UTC")
    symbols = universe(path) if symbols is None else symbols
    if not symbols:
        return []
    if refresh:
        market_data.refresh_intraday(path, symbols)  # best effort, never raises
    since = (moment - pd.Timedelta(days=14)).strftime("%Y-%m-%dT%H:%M")
    intraday = market_data.load_intraday(path, symbols, since=since)
    if intraday.empty:
        return []
    daily = market_data.load_bars(path, symbols)
    today = moment.tz_convert(NY).strftime("%Y-%m-%d")
    out = []
    for symbol, group in intraday.groupby("symbol"):
        newest = pd.Timestamp(str(group["ts"].max()))
        if moment - newest > pd.Timedelta(minutes=float(c_["fresh_minutes"])):
            continue  # stale bars: the wall may be long gone
        found = check(group, daily[daily["symbol"] == symbol] if not daily.empty else None, None, c_, today=today)
        if found.verdict == "pass":
            out.append((str(symbol), found))
    from trade_ideas.edge import book_flow

    book_flow.annotate(path, out, today)
    return out


def message(symbol: str, found: Check) -> str:
    drop = f" after a {found.drop_atr:g}-ATR sell-off" if found.drop_atr else ""
    lift = (f"a higher low at {found.retest:g} and price lifting again" if found.retest is not None
            else "price lifting off it")
    return (f"{symbol} wall bounce: {found.wall:g} held{drop}, volume down to {found.fade:.0%} on the last leg, "
            f"{lift}. Long {found.entry:g}, stop {found.stop:g}, target {found.target:g} "
            f"({found.rr:.1f}R). " + (f"{found.flow}. Confirm in Bookmap." if found.flow else
                                      "Check the resting bid and the delta in Bookmap first."))

def main(argv: list[str] | None = None) -> None:
    """``python -m trade_ideas.edge.wall_bounce replay [SYMBOL ...]``: the rule on every cached session."""
    import argparse
    from pathlib import Path

    from trade_ideas.core import market_data

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["replay", "check"])
    parser.add_argument("symbols", nargs="*")
    parser.add_argument("--db", default=str(settings.database_path()))
    args = parser.parse_args(argv)
    path = Path(args.db)
    from trade_ideas.edge import style_model

    symbols = [s.upper() for s in args.symbols] or None
    intraday = market_data.load_intraday(path, symbols)
    intraday = intraday[~intraday["symbol"].isin(style_model.NOT_STOCKS) & ~intraday["symbol"].str.contains(r"[.=^]")]
    daily = market_data.load_bars(path, sorted(set(intraday["symbol"])))
    if args.command == "check":
        for symbol, group in intraday.groupby("symbol"):
            found = check(group, daily[daily["symbol"] == symbol])
            print(f"{symbol}: {found.text}  {found.plan}")
        return
    results = replay(intraday, daily)
    print(summary(results))
    if not results.empty:
        print(results.groupby("reason")["r"].describe().round(2).to_string())
        print(results.groupby("retest")["r"].agg(["count", "mean", "median"]).round(2).to_string())
        print(results.tail(20).to_string(index=False))


if __name__ == "__main__":
    main()
