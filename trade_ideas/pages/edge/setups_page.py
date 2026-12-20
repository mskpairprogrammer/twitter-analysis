"""Setups: the latest Gemini-ranked ideas validated against live prices (state, R:R, ATR, regime)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from pathlib import Path

from trade_ideas.combined import combined_rankings
from trade_ideas.core import catalysts
from trade_ideas.core import earnings
from trade_ideas.edge import edge_store
from trade_ideas.edge import evidence
from trade_ideas.edge import hold_risk
from trade_ideas.edge import odds
from trade_ideas.edge import regime
from trade_ideas.core import market_data
from trade_ideas.edge import risk
from trade_ideas.edge import safety
from trade_ideas.core import settings
from trade_ideas.edge import setups
from trade_ideas.edge import vol
from trade_ideas.pages.edge import _common

CFG = settings.edge()
RISK = settings.risk()
HIDDEN_BY_DEFAULT = {"Invalidated", "Target hit", "Bad levels"}


def _regime(path) -> None:
    quotes = market_data.quotes(path, ["SPY", "QQQ"])
    bars = market_data.load_bars(path, ["SPY", "QQQ"])
    cols = st.columns(2)
    for column, symbol in zip(cols, ("SPY", "QQQ")):
        tech = market_data.technicals(bars[bars["symbol"] == symbol]) if not bars.empty else {}
        quote = quotes.get(symbol)
        if not quote:
            column.metric(symbol, "n/a", help="Click Refresh prices to load market regime.")
            continue
        parts = []
        for window in (50, 200):
            dist = tech.get(f"dist_sma{window}_pct")
            if dist is not None:
                parts.append(f"{dist:+.1f}% vs {window}d")
        column.metric(symbol, f"${quote['price']:,.2f}", delta=" · ".join(parts) or None, delta_color="off")
    st.caption(f"**Market regime:** {regime.current(path).summary()}")


def main() -> None:
    path = _common.page_setup("Setups", "🎯")
    st.title("🎯 Setups")
    st.markdown(
        "**Check which of your Gemini-ranked ideas are still actionable right now:**\n"
        "1. Click **🔄 Refresh prices** to check current market prices and SPY/QQQ trend.\n"
        "2. Focus on **At entry**, **Waiting**, and **Triggered** ideas — skip **Extended** or **Invalidated** ones.\n"
        "3. Check the **safety** flags and **size**, then use the checklist below to **Take** (journal it) or **Pass** — "
        "both are logged so you can later see whether your decisions were right."
    )
    current = combined_rankings.latest(path)
    if current.job_id is None or current.status == "error":
        st.info("Run **Consolidate with Gemini** on the Combined ideas page first.")
        return
    ideas, _ = combined_rankings.items_frame(path, current.job_id)
    if ideas.empty:
        st.info("The latest consolidation has no ideas.")
        return

    symbols = _common.symbols_of(ideas) + ["SPY", "QQQ"]
    top_left, top_right = st.columns([4, 1], vertical_alignment="bottom")
    top_left.caption(f"{len(ideas)} ideas · {len(set(symbols)) - 2} tickers")
    if top_right.button("🔄 Refresh prices", key="setups_refresh", width="stretch"):
        market = settings.regime()
        _common.refresh_prices(path, sorted(set(symbols) | {str(market["index"]), str(market["volatility"])}), "setups")
        _refresh_catalysts(path)
        st.rerun()
    _common.show_refresh_result("setups")
    _regime(path)

    bars = market_data.load_bars(path, symbols)
    technicals = {s: market_data.technicals(g) for s, g in bars.groupby("symbol")} if not bars.empty else {}
    quotes = market_data.quotes(path, symbols)
    try:  # options data from the daily Schwab snapshot (empty without Schwab: the columns stay blank)
        vols = vol.latest(path, [s for s in symbols if s])
    except Exception:  # noqa: BLE001 - option data must never break the page
        vols = {}
    frame = setups.annotate(ideas, quotes, technicals, vols)
    # Live flags (prices and earnings change after the ranking was made).
    frame = safety.flag_frame(path, frame.drop(columns=["safety_flags"], errors="ignore"), bars=bars, quotes=quotes)
    frame["atr_pct"] = [(technicals.get(s or "") or {}).get("atr_pct") for s in frame["symbol"]]
    open_risk = _exposure(path)  # $ already at risk in open trades: new sizes fit under the portfolio cap
    shorts = _short_checks(frame, bars, open_risk)
    sizes = []
    for row, short in zip(frame.itertuples(index=False), shorts):
        plan = setups.evaluate(row.direction, row.entry, row.target, row.stop, None)
        stop, label = _sizing_stop(plan.stop_px, short)
        sizes.append(risk.position_size(plan.side, plan.entry_px, stop, row.atr_pct, open_risk=open_risk,
                                        stop_label=label).shares if plan.side and plan.entry_px else None)
    frame["shares"] = sizes
    frame["short_risk"] = [c.note if c is not None and c.warn else "" for c in shorts]
    past = _odds_history(str(path), _common.bars_version(path))
    chances = [odds.estimate(past, setups.evaluate(r.direction, r.entry, r.target, r.stop, None).side,
                             None if pd.isna(r.rr) else float(r.rr), None if pd.isna(r.stop_atr) else float(r.stop_atr))
               for r in frame.itertuples(index=False)]
    frame["target_first"] = [None if o.target is None else round(o.target * 100, 0) for o in chances]
    frame["exp_r"] = [o.expected_r for o in chances]
    frame["odds_note"] = [o.note() for o in chances]
    upcoming = _catalysts(path, frame)
    frame["catalysts"] = [catalysts.note(upcoming.get(s or "")) for s in frame["symbol"]]
    frame["moves_with"] = _moves_with(path, frame)
    together = hold_risk.moves_with_summary(list(frame["moves_with"]))
    if together:
        st.warning(together)
    if not quotes:
        st.warning("No cached prices yet — click **Refresh prices** to validate these setups.")

    states = sorted(frame["state"].dropna().unique(), key=lambda s: setups.STATE_ORDER.get(s, 99))
    left, right = st.columns([3, 2])
    chosen = left.multiselect(
        "Setup state",
        options=states,
        default=[s for s in states if s not in HIDDEN_BY_DEFAULT],
        key="setups_states",
        help="At entry / Triggered / Waiting are still actionable; Extended has already run toward target.",
    )
    only_rr = right.checkbox(
        f"Only R:R ≥ {CFG['min_rr']:g}", value=False, key="setups_min_rr",
        help="Hides setups with a worse reward:risk or without a computable one.",
    )
    hide_flagged = right.checkbox(
        "Hide flagged ideas", value=False, key="setups_hide_flagged",
        help="Penny stocks, thin volume, earnings within the hold, stale setups and possible hype.",
    )
    view = frame[frame["state"].isin(chosen)]
    if only_rr:
        view = view[view["rr"].fillna(0) >= float(CFG["min_rr"])]
    if hide_flagged:
        view = view[view["flag_count"] == 0]
    view = view.sort_values("state", key=lambda s: s.map(lambda v: setups.STATE_ORDER.get(v, 99)), kind="stable")

    shown = view[
        ["rank", "source", "ticker", "direction", "state", "evidence", "safety_flags", "short_risk", "catalysts", "moves_with",
         "price", "entry",
         "target", "stop", "rr", "target_first", "exp_r", "shares", "dist_entry_pct", "progress_pct", "stop_atr", "exp_move_pct", "iv_pct",
         "iv_rv", "iv_rank", "flags", "score", "author", "url"]
    ]
    st.caption(f"Showing {len(shown)} of {len(frame)}.")
    st.dataframe(
        _common.with_author_links(shown),
        hide_index=True,
        width="stretch",
        column_config={
            "author": _common.AUTHOR_LINK,
            "url": _common.POST_LINK,
            "price": st.column_config.NumberColumn(format="$%.2f"),
            "rr": st.column_config.NumberColumn("R:R", format="%.2f"),
            "target_first": st.column_config.NumberColumn(
                "target first", format="%.0f%%",
                help="How often similar past plans (same side, reward:risk and stop distance in ATRs, loosened until "
                     f"there are {odds.config()['min_similar']}) reached the target before the stop. Needs a target "
                     "and a stop. The take/pass panel says which plans were used."),
            "exp_r": st.column_config.NumberColumn(
                "exp. R", format="%+.2f",
                help="Expected result per trade in R (multiples of the risk to the stop), before costs: the chance of "
                     "the target times this idea's R:R, plus the chance of the stop and of a time-out times what "
                     "those really paid in similar past plans."),
            "dist_entry_pct": st.column_config.NumberColumn("vs entry %", format="%+.2f%%"),
            "progress_pct": st.column_config.NumberColumn("to target %", format="%.0f%%"),
            "stop_atr": st.column_config.NumberColumn("stop (ATRs)", format="%.2f"),
            "exp_move_pct": st.column_config.NumberColumn(
                "exp. move", format="±%.1f%%",
                help=f"One-standard-deviation move the options price in over {CFG['expected_move_days']} trading days "
                     "(from the daily Schwab snapshot; blank without one)."),
            "iv_pct": st.column_config.NumberColumn("IV", format="%.0f%%", help="At-the-money implied volatility."),
            "iv_rv": st.column_config.NumberColumn(
                "IV / realized", format="%.2f",
                help=f"Above 1: options price more movement than the last {CFG['rv_days']} days had."),
            "iv_rank": st.column_config.NumberColumn(
                "IV rank", format="%.0f",
                help=f"Today's IV in its saved range, 0-100. Shows after {CFG['iv_rank_min_days']} daily snapshots."),
            "evidence": st.column_config.NumberColumn("evidence", format="%+.2f%%",
                                                      help=f"Expected {CFG['scorecard_horizon']}-day return vs SPY from measured history."),
            "safety_flags": st.column_config.TextColumn("safety"),
            "shares": st.column_config.NumberColumn(
                "size", help=f"Shares risking {RISK['risk_per_trade_pct']:g}% of ${RISK['account_size']:,.0f} to the stop "
                             f"(or {RISK['atr_stop_multiple']:g} ATR when the post has none). Set in [risk]."),
            "flags": st.column_config.TextColumn("plan notes"),
            "short_risk": st.column_config.TextColumn(
                "short risk", help="A short against a strong uptrend (above rising 20/50-day averages, near its recent "
                                   "high after a climb, or a new listing near its day-1 high), or a short with no stop. "
                                   "Shows a stop level and the size and $ risk it gives."),
            "catalysts": st.column_config.TextColumn(
                "catalysts in hold",
                help="Events from today to the end of a full plan hold that can gap the stock: earnings (Nasdaq "
                     "calendar), an estimated IPO lock-up expiry (pricing date from Nasdaq's IPO calendar + "
                     f"{catalysts.config()['lockup_days']} days) and S&P 500 adds or removals (Wikipedia's change list)."),
            "moves_with": st.column_config.TextColumn(
                "moves with", help=f"A higher-ranked idea or an open journal trade in the same direction whose last 60 "
                                   f"daily returns correlate ≥ {RISK['correlation_threshold']:g} with this one "
                                   f"(top {RISK['correlation_top_n']} ideas compared). Taking both is one bigger bet."),
        },
    )

    held_up = odds.check(past)
    if held_up:
        st.caption(f"**Target-first odds, checked:** on the newest {held_up['plans']} past plans, each estimated from "
                   f"plans that had ended before it was posted, the odds said {held_up['predicted']:.0%} would reach the "
                   f"target first and {held_up['actual']:.0%} did; expected {held_up['expected_r']:+.2f}R per trade, "
                   f"actual {held_up['actual_r']:+.2f}R.")
    st.subheader("Decide: take or pass")
    trackable = view[view["state"] != "Bad levels"].reset_index(drop=True)
    labels = [f"#{int(r.rank)} {r.ticker} · {r.direction} · {r.state}" for r in trackable.itertuples(index=False)]
    if not labels:
        st.caption("No trackable setups in the current view.")
        return
    pick = st.selectbox("Setup", labels, key="setups_track_pick")
    row = trackable.iloc[labels.index(pick)]
    parsed = setups.evaluate(row["direction"], row["entry"], row["target"], row["stop"], row["price"])
    if parsed.side is None or parsed.entry_px is None:
        st.warning("This idea has no parseable entry level, so it can't be journaled automatically.")
        return
    spy = market_data.technicals(bars[bars["symbol"] == "SPY"]) if not bars.empty else {}
    verdict = scorecard_verdicts(path).get((row["source"], edge_store.author_key(row["author"])))
    symbol_bars = bars[bars["symbol"] == row["symbol"]] if not bars.empty else bars
    checks = risk.checklist(row, regime=spy, flags=row["safety_flags"] or "", author_verdict=verdict,
                            uptrend=hold_risk.uptrend_reasons(symbol_bars) if not symbol_bars.empty else None)
    short = hold_risk.short_check(parsed.side, parsed.entry_px, parsed.stop_px, symbol_bars, open_risk=open_risk)
    stop, label = _sizing_stop(parsed.stop_px, short)
    size = risk.position_size(parsed.side, parsed.entry_px, stop, row["atr_pct"], open_risk=open_risk, stop_label=label)
    left, right = st.columns([3, 2])
    with left:
        st.markdown("**Would I take this?**")
        for name, ok in checks:
            st.markdown(f"{'✅' if ok else '⬜ unknown —' if ok is None else '❌'} {name}")
    with right:
        if row["target_first"] is not None and not pd.isna(row["target_first"]):
            st.metric("Target before stop", f"{row['target_first']:.0f}%", delta=f"{row['exp_r']:+.2f}R expected",
                      delta_color="normal", help=row["odds_note"])
            st.caption(row["odds_note"] + " Before costs.")
        else:
            st.caption("No odds: the idea needs both a target and a stop, and past plans to compare with.")
        st.metric("Position size", f"{size.shares:,} shares", help=size.note)
        st.caption(size.note)
        if short is not None and short.warn:
            st.error(short.note)
        if row["safety_flags"]:
            st.warning(row["safety_flags"])
        if row["moves_with"]:
            st.warning(f"Moves with {row['moves_with']}: adding it raises the size of one bet.")
        if row["catalysts"]:
            st.warning(f"Inside the planned hold: {row['catalysts']}. Any of these can gap the stock past the stop.")
    reason = st.text_input("Why? (kept with the decision, so you can review your own calls later)",
                           key="setups_reason")
    take_col, pass_col, _ = st.columns([1, 1, 3])
    decision = "take" if take_col.button("✅ Take (journal it)", key="setups_take", type="primary") else \
        "pass" if pass_col.button("⛔ Pass", key="setups_pass") else None
    if decision:
        try:
            risk.log_decision(
                path, decision=decision, ticker=row["symbol"], side=parsed.side, entry=parsed.entry_px,
                target=parsed.target_px, stop=parsed.stop_px, shares=size.shares, checks=checks, reason=reason,
                source=row["source"], author=row["author"], url=row["url"],
            )
        except ValueError as error:
            st.error(str(error))
        else:
            st.success(
                f"Took {row['symbol']} {parsed.side} @ {parsed.entry_px:g} ({size.shares} shares) — it's in the Journal."
                if decision == "take" else f"Logged a pass on {row['symbol']}. The Journal will show if passing was right."
            )


@st.cache_data(ttl=300, show_spinner=False)
def _odds_history(db_path: str, version: tuple) -> pd.DataFrame:
    """Past plans with a target and a stop that filled and ended (see edge/odds.py), from cached prices."""
    del version
    from trade_ideas.edge import scorecard

    path = Path(db_path)
    try:
        plans = scorecard.collect_plans(path)
        if plans.empty:
            return odds.history(plans, plans, plans)
        bars = market_data.load_bars(path, sorted(plans["ticker"].unique()))
        return odds.history(plans, scorecard.plan_outcomes(plans, bars), bars)
    except Exception:  # noqa: BLE001 - odds must never break the page
        return odds.history(pd.DataFrame(), pd.DataFrame(), pd.DataFrame())


@st.cache_data(ttl=300, show_spinner=False)
def _verdicts(db_path: str, version: tuple) -> dict:
    del version
    return evidence.build(Path(db_path)).verdicts


def scorecard_verdicts(path) -> dict:
    return _verdicts(str(path), _common.bars_version(path))


def _refresh_catalysts(path) -> None:
    """Earnings, lock-up and S&P 500 dates for the hold window (cached; a failure only shows as a note)."""
    days = hold_risk.hold_calendar_days()
    failed: dict[str, str] = {}
    try:
        failed.update({f"earnings {d}": e for d, e in earnings.refresh(path, days=days)["failed"].items()})
        failed.update(catalysts.refresh(path, days=days)["failed"])
    except Exception as error:  # noqa: BLE001 - catalysts must never break the page
        failed["catalysts"] = str(error)
    if failed:
        st.session_state["setups_catalyst_failed"] = failed


def _catalysts(path, frame: pd.DataFrame) -> dict:
    """``{symbol: [Catalyst]}`` inside a full plan hold, from the cache; notes what isn't saved yet."""
    try:
        found = catalysts.in_hold(path, [s for s in frame["symbol"] if s])
        saved = catalysts.coverage(path)
    except Exception:  # noqa: BLE001 - catalysts must never break the page
        return {}
    missing = [name for name, ok in (("IPO lock-up dates", saved["lockup"]), ("S&P 500 changes", saved["index"])) if not ok]
    failed = st.session_state.pop("setups_catalyst_failed", None)
    if missing and catalysts.config()["enabled"]:
        st.caption(f"Catalysts: {' and '.join(missing)} aren't saved yet, so a blank **catalysts in hold** cell doesn't "
                   "rule them out. Click **🔄 Refresh prices** to fetch them."
                   + (f" Last try failed: {'; '.join(f'{k}: {v}' for k, v in list(failed.items())[:3])}." if failed else ""))
    return found


def _moves_with(path, frame: pd.DataFrame) -> list[str]:
    """'moves with' notes from cached prices (no download): top ideas vs each other and your open trades."""
    try:
        held = edge_store.journal(path)
        symbols = _common.symbols_of(frame) + (list(held["ticker"].dropna().unique()) if not held.empty else [])
        return hold_risk.moves_with(frame, market_data.load_bars(path, symbols), held=held)
    except Exception:  # noqa: BLE001 - a warning must never break the page
        return [""] * len(frame)


def _short_checks(frame: pd.DataFrame, bars: pd.DataFrame, open_risk: float) -> list:
    """``hold_risk.short_check`` per idea (None for longs, or when the check fails)."""
    by_symbol = {s: g for s, g in bars.groupby("symbol")} if not bars.empty else {}
    checks = []
    for row in frame.itertuples(index=False):
        plan = setups.evaluate(row.direction, row.entry, row.target, row.stop, None)
        try:
            checks.append(hold_risk.short_check(plan.side, plan.entry_px, plan.stop_px, by_symbol.get(row.symbol),
                                                open_risk=open_risk))
        except Exception:  # noqa: BLE001 - a warning must never break the page
            checks.append(None)
    return checks


def _sizing_stop(post_stop: float | None, short) -> tuple[float | None, str]:
    """The stop a size uses: the post's, or for a short without one the stop the short check suggests, so the
    size column, the size on the take/pass panel and the short-risk warning all agree."""
    if post_stop is None and short is not None and short.stop_source == "suggested" and short.stop:
        return float(short.stop), "suggested"
    return post_stop, "post"


def _exposure(path) -> float:
    """Show the open book's exposure and return the $ it already has at risk to stops."""
    trades = edge_store.journal(path)
    if trades.empty:
        return 0.0
    live = trades[trades["status"] != "closed"]
    benchmark = str(settings.edge().get("benchmark") or "SPY").upper()
    bars = market_data.load_bars(path, [*live["ticker"].unique(), benchmark]) if not live.empty else live
    summary = risk.exposure(trades, bars)
    room = risk.risk_room(summary["risk_dollars"])
    beta = f", beta-weighted net {summary['beta_net_pct']:+.0f}% of the account" if summary["beta_net_pct"] is not None else ""
    line = (f"{summary['open']} open/watching trades ({summary['long']} long, {summary['short']} short) in "
            f"{summary['bets']} separate bets{beta}; ${summary['risk_dollars']:,.0f} at risk in the "
            f"{summary['in_position']} marked open, ${room:,.0f} of room "
            f"left under the {float(RISK.get('max_portfolio_risk_pct', 6.0)):g}% portfolio cap.")
    if summary["warnings"]:
        st.warning("**Exposure:** " + " ".join(summary["warnings"]) + " " + line)
    elif summary["open"]:
        st.caption("Exposure: " + line)
    return float(summary["risk_dollars"])

main()
