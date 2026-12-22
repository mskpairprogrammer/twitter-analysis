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
from trade_ideas.edge import fractal
from trade_ideas.edge import hold_risk
from trade_ideas.edge import ipo_base
from trade_ideas.edge import levels
from trade_ideas.edge import odds
from trade_ideas.edge import pullback
from trade_ideas.edge import option_ideas
from trade_ideas.edge import regime
from trade_ideas.core import market_data
from trade_ideas.core import morningstar
from trade_ideas.core import tradingview
from trade_ideas.edge import risk
from trade_ideas.edge import safety
from trade_ideas.core import settings
from trade_ideas.edge import setups
from trade_ideas.edge import style_model
from trade_ideas.edge import verdict
from trade_ideas.edge import vol
from trade_ideas.edge import wall_bounce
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
        st.info("No ranked ideas yet. Click **🔄 Refresh all** in the sidebar (it consolidates with Gemini first, then "
                "loads prices), or **Consolidate with Gemini** on Combined ideas.")
        return
    ideas, _ = combined_rankings.items_frame(path, current.job_id)
    if ideas.empty:
        st.info("The latest consolidation has no ideas.")
        return

    symbols = _common.symbols_of(ideas) + ["SPY", "QQQ"]
    top_left, top_right = st.columns([4, 1], vertical_alignment="bottom")
    top_left.caption(f"{len(ideas)} ideas · {len(set(symbols)) - 2} tickers")
    if top_right.button("🔄 Refresh prices", key="setups_refresh", width="stretch"):
        _refresh_catalysts(path)  # first: the IPO calendar names the recent IPOs whose prices the template compares
        extra = {*regime.symbols(), *_ipo_compare_symbols(path)}  # index, VIX and the 10-year yield
        _common.refresh_prices(path, sorted(set(symbols) | extra), "setups")
        st.rerun()
    _common.show_refresh_result("setups")
    _regime(path)
    _morningstar_loader(path)

    exposure = exposure_summary(path)
    _show_exposure(exposure)
    built = build(path, ideas, exposure=exposure)
    frame, bars, quotes, past, detail = built["frame"], built["bars"], built["quotes"], built["past"], built["detail"]
    open_risk = built["open_risk"]
    for note in built["notes"]:
        st.caption(note)
    st.session_state.pop("setups_catalyst_failed", None)  # shown once (in the catalysts note), then cleared
    together = hold_risk.moves_with_summary(list(frame["moves_with"]))
    if together:
        st.warning(together)
    if not quotes:
        st.warning("No cached prices yet — click **🔄 Refresh prices** above or **🔄 Refresh all** in the sidebar to "
                   "validate these setups.")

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
    min_style = int(settings.style()["min_score"])
    only_style = right.checkbox(
        f"Only my style (≥ {min_style})", value=False, key="setups_only_style",
        help="Ideas whose stock looks like the ones you take screenshots of (your style model; [style] min_score).",
    )
    min_stars = int(settings.morningstar()["min_rating"])
    only_stars = right.checkbox(
        f"Only Morningstar ≥ {min_stars}★", value=False, key="setups_only_stars",
        help="Ideas whose stock has at least this Morningstar rating in your latest Schwab screener export "
             "([morningstar] min_rating). Load the export under ⭐ Morningstar ratings above.",
    )
    only_pullback = right.checkbox(
        "Only pullback check passes", value=False, key="setups_only_pullback",
        help="Ideas whose stock passes all four steps of the pullback check (see the pullback check column).",
    )
    only_wall = right.checkbox(
        "Only wall bounces", value=False, key="setups_only_wall",
        help="Stocks that sold off into today's low, held it on drying-up volume and are lifting off it: your "
             "Bookmap long at a resting bid, from 5-minute bars (see the wall bounce column). Check the bid and the "
             "delta in Bookmap before taking one.",
    )
    hide_decided = left.checkbox(
        "Hide setups I already took or passed", value=True, key="setups_hide_decided",
        help=f"Setups you decided on in the last {int(CFG.get('decided_days', 3))} days ([edge] decided_days). "
             "Untick to see them again, marked in the decided column.",
    )
    all_columns = left.checkbox(
        "Show all columns", value=False, key="setups_all_columns",
        help="The table starts with the columns you need to decide. Tick this for the odds, fractal, options and "
             "plan-detail columns too.",
    )
    each_warning = left.checkbox(
        "Show each warning as a column", value=False, key="setups_each_warning",
        help="The verdict folds the safety, short-risk, catalyst and moves-with warnings into one line (listed under "
             "why). Tick this to see each one in its own column too.",
    )
    view = frame[frame["state"].isin(chosen)]
    decided_count = int(frame["decided"].astype(bool).sum())
    if hide_decided:
        view = view[~view["decided"].astype(bool)]
    if only_stars:
        view = view[view["ms_rating"].fillna(0) >= min_stars]
    if only_rr:
        view = view[view["rr"].fillna(0) >= float(CFG["min_rr"])]
    if hide_flagged:
        view = view[view["flag_count"] == 0]
    if only_style:
        view = view[view["style"].fillna(-1) >= min_style]
    if only_pullback:
        view = view[[c.verdict == "pass" for c in view["_pullback"]]]
    if only_wall:
        view = view[[c.verdict == "pass" for c in view["_wall"]]]
    view = view.assign(_call=[verdict.ORDER[v.call] for v in view["_verdict"]],
                       _state=view["state"].map(lambda v: setups.STATE_ORDER.get(v, 99)))
    view = view.sort_values(["_call", "_state"], kind="stable").drop(columns=["_call", "_state"])
    counts = pd.Series([v.call for v in view["_verdict"]]).value_counts()
    st.caption(" · ".join(f"{verdict.ICONS[c]} {int(counts.get(c, 0))} {verdict.LABELS[c].lower()}"
                          for c in (verdict.TAKE, verdict.CAREFUL, verdict.PASS)))

    warnings = ["safety_flags", "short_risk", "catalysts", "moves_with"] if each_warning else []
    shown = view[table_columns(all_columns, warnings, decided=not hide_decided, wall=only_wall)]
    st.caption(f"Showing {len(shown)} of {len(frame)}."
               + (f" {decided_count} you already took or passed are hidden." if hide_decided and decided_count else ""))
    st.dataframe(
        _common.with_author_links(shown),
        hide_index=True,
        width="stretch",
        column_config={
            "author": _common.AUTHOR_LINK,
            "url": _common.POST_LINK,
            "verdict": st.column_config.TextColumn(
                "verdict", width="medium",
                help="One line per idea. ⛔ Pass: not actionable now (extended, invalidated, target hit, bad levels) or "
                     "similar past plans lost money. ⚠️ Careful: actionable with at least one warning (listed under "
                     "why; the take/pass panel shows each in full). ✅ Take: actionable with nothing against it."),
            "why": st.column_config.TextColumn("why", help="The warnings behind a Careful or Pass verdict."),
            "style": st.column_config.NumberColumn(
                "my style", format="%d",
                help="0-100: how much this stock, as of today's open, looks like the stocks you took screenshots of "
                     "(trend, averages, volatility, volume, gap, 52-week range). It says nothing about the order-flow "
                     "trigger: open Bookmap for that. Blank without a trained style model or for a thinly traded stock."),
            "your_levels": st.column_config.TextColumn(
                "your levels", width="large",
                help="Levels you usually draw, computed from cached bars: the latest session's VWAP, the 5-session "
                     "volume profile (point of control and 70% value area) and the 0.705-0.886 Fibonacci pocket of "
                     "the 20-day swing (from the high for a long, the low for a short). ✓ marks the ones the price is "
                     "at. Order flow (CVD, resting size) still needs Bookmap."),
            "option_idea": st.column_config.TextColumn(
                "option idea", width="large",
                help="Premium-selling version of the idea from the latest option chain (Schwab, or IBKR through TWS): "
                     "a short put if bullish, a bear call spread if bearish, at about 0.25 delta and ~30 days "
                     "([option_ideas]). An idea to check, not an order."),
            "max_pain": st.column_config.NumberColumn(
                "max pain", format="$%.2f",
                help="The price at which that expiry's open options would pay holders the least. Context only."),
            "short_interest": st.column_config.TextColumn(
                "short interest", width="medium",
                help="Latest exchange short-interest report (Nasdaq, twice a month): shares short, days to cover "
                     "(short interest / average daily volume) and the change from the report before. High and "
                     "rising is squeeze fuel, and a warning for a short idea. Refreshed by the pipeline."),
            "style_like": st.column_config.TextColumn(
                "like your", help="Your past ticker-days (screenshots) most like this stock today."),
            "pullback": st.column_config.TextColumn(
                "pullback check",
                help="A daily-bar version of the Robbins Cup order-flow pullback: trend your way, price inside the "
                     "0.705-0.886 retracement and below the value the move built, sellers failing twice at the low, "
                     "and at least 1.5R to the swing high. Pass, partial (trending and in the pocket) or fail. Signal "
                     "lab tests how past calls that passed did."),
            "wall_bounce": st.column_config.TextColumn(
                "wall bounce", width="large",
                help="Your favorite long, from today's 5-minute bars: a sell-off into the session low (snapped to a "
                     "round number), the low holding, volume drying up on the last leg, and price lifting back off "
                     "it, with a stop under the wall and at least 1.5R to the next volume node. ✅ Pass, 🟡 Watch "
                     "(holding after a sell-off: open it in Bookmap) or ❌ Fail. Bars can't see the resting bid or the "
                     "delta: confirm both in Bookmap. A long setup whatever the idea's direction ([wall_bounce])."),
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
            "decided": st.column_config.TextColumn("decided", help="Your take or pass on this ticker and side, and when."),
            "chart": st.column_config.LinkColumn("chart", display_text="📈 TradingView",
                                                 help="Opens the ticker's chart in your TradingView account."),
            "tradingview": st.column_config.TextColumn(
                "TradingView", help="Technical and analyst ratings from your latest TradingView screener export. "
                                    "Blank: not in the export."),
            "morningstar": st.column_config.TextColumn(
                "Morningstar", help="Star rating (and moat and fair value, when the export has them) from your latest "
                                    "Schwab screener export. Blank: not in the export."),
            "short_risk": st.column_config.TextColumn(
                "short risk", help="A short against a strong uptrend (above rising 20/50-day averages, near its recent "
                                   "high after a climb, or a new listing near its day-1 high), or a short with no stop. "
                                   "Shows a stop level and the size and $ risk it gives."),
            "catalysts": st.column_config.TextColumn(
                "catalysts in hold",
                help="Events from today to the end of a full plan hold that can gap the stock: earnings (Nasdaq "
                     "calendar), an estimated IPO lock-up expiry (pricing date from Nasdaq's IPO calendar + "
                     f"{catalysts.config()['lockup_days']} days) and S&P 500 adds or removals (Wikipedia's change list)."),
            "lookalikes": st.column_config.TextColumn(
                "look-alikes",
                help=f"The {fractal.config()['matches']} past {fractal.config()['window']}-session price shapes (any "
                     "cached ticker, its own past included) most like this ticker's last ones, and what they did next, "
                     "scaled to this ticker's volatility. A spread, not a forecast; the take/pass panel lists them. "
                     "Signal lab tests whether these calls beat chance."),
            "measured_move": st.column_config.TextColumn(
                "measured move",
                help="The newest base (a tight sideways stretch) and targets at 0.5× and 1× its height from the side "
                     "this idea bets on."),
            "mm_first": st.column_config.NumberColumn(
                "1× first", format="%.0f%%",
                help="How often similar past measured-move plans (entry at the close, stop at the base's other side, "
                     "target at 1× its height; same side, reward:risk and stop distance) reached the target before "
                     "the stop, in the same replay as **target first**."),
            "ipo_path": st.column_config.TextColumn(
                "IPO path",
                help=f"IPOs priced in the last {ipo_base.config()['ipo_recent_days']} days (Nasdaq's IPO calendar): "
                     "the stage against the offer price and the day-1 high. The take/pass panel compares it with past "
                     "IPOs that got there the same way."),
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
    use_pullback = _pullback_panel(row["_pullback"])
    check = row["_pullback"]
    parsed = setups.evaluate(row["direction"], check.entry if use_pullback else row["entry"],
                             check.target if use_pullback else row["target"],
                             check.stop if use_pullback else row["stop"], row["price"])
    if parsed.side is None or parsed.entry_px is None:
        st.warning("This idea has no parseable entry level, so it can't be journaled automatically.")
        return
    spy = market_data.technicals(bars[bars["symbol"] == "SPY"]) if not bars.empty else {}
    author = scorecard_verdicts(path).get((row["source"], edge_store.author_key(row["author"])))
    symbol_bars = bars[bars["symbol"] == row["symbol"]] if not bars.empty else bars
    checks = risk.checklist(row, regime=spy, flags=row["safety_flags"] or "", author_verdict=author,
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
    _verdict_panel(row["_verdict"])
    _fractal_panel(detail.get(row["symbol"]) or {}, parsed.side)
    from trade_ideas.ui import tradingview_ui

    tradingview_ui.lookup_panel(path, row["symbol"])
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
                source=row["source"], author=row["author"], url=row["url"], state=row["state"],
            )
        except ValueError as error:
            st.error(str(error))
        else:
            st.success(
                (f"Took {row['symbol']} {parsed.side} @ {parsed.entry_px:g} ({size.shares} shares). It's in the Journal as "
                 "watching until price fills the entry, then it turns open by itself."
                 if row["state"] == "Waiting" else
                 f"Took {row['symbol']} {parsed.side} @ {parsed.entry_px:g} ({size.shares} shares) — it's in the Journal.")
                if decision == "take" else f"Logged a pass on {row['symbol']}. The Journal will show if passing was right."
            )


def _verdict_panel(judged: verdict.Verdict) -> None:
    """The take/pass panel's verdict: one line, with every warning behind it folded underneath."""
    box = {verdict.TAKE: st.success, verdict.CAREFUL: st.warning, verdict.PASS: st.error}[judged.call]
    box(f"**{judged.headline}**", icon=judged.icon)
    if judged.reasons:
        with st.expander(f"Why: {len(judged.reasons)} warning{'' if len(judged.reasons) == 1 else 's'}"):
            for name, text in judged.reasons:
                st.markdown(f"- **{name.capitalize()}.** {text}")


def build(path, ideas: pd.DataFrame, *, exposure: dict | None = None, fractals: bool = True) -> dict:
    """The Setups frame for the ideas of the latest consolidation: live state, safety flags, size, odds, catalysts,
    correlated bets, fractal columns (optional: the Market brief's top 3 skips them) and one verdict per idea.

    Draws nothing, so the Market brief can use it too. Returns frame, bars, quotes, past (odds history), detail
    (the take/pass panel's fractal detail), open_risk and notes (captions the page shows)."""
    symbols = _common.symbols_of(ideas) + ["SPY", "QQQ"]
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
    exposure = exposure if exposure is not None else exposure_summary(path)
    open_risk = float(exposure["risk_dollars"]) if exposure else 0.0  # new sizes fit under the portfolio cap
    shorts = _short_checks(frame, bars, open_risk)
    sizes, size_stops, size_sources = [], [], []
    for row, short in zip(frame.itertuples(index=False), shorts):
        plan = setups.evaluate(row.direction, row.entry, row.target, row.stop, None)
        stop, label = _sizing_stop(plan.stop_px, short)
        size = (risk.position_size(plan.side, plan.entry_px, stop, row.atr_pct, open_risk=open_risk, stop_label=label)
                if plan.side and plan.entry_px else None)
        # No stop and no ATR sizes nothing: blank, not 0 shares (0 means the portfolio risk cap is used up).
        unsized = size is None or size.stop_source == "none"
        sizes.append(None if unsized else size.shares)
        size_stops.append(None if unsized else size.stop_used)
        size_sources.append(None if unsized else ("suggested" if size.stop_source == "post" and label == "suggested"
                                                  else size.stop_source))
    frame["shares"] = sizes
    frame["size_stop"] = size_stops       # the stop the size risks to: the post's, a suggested one, or an ATR stop
    frame["size_stop_source"] = size_sources
    frame["short_risk"] = [c.note if c is not None and c.warn else "" for c in shorts]
    past = _odds_history(str(path), _common.bars_version(path))
    chances = [odds.estimate(past, setups.evaluate(r.direction, r.entry, r.target, r.stop, None).side,
                             None if pd.isna(r.rr) else float(r.rr), None if pd.isna(r.stop_atr) else float(r.stop_atr))
               for r in frame.itertuples(index=False)]
    frame["target_first"] = [None if o.target is None else round(o.target * 100, 0) for o in chances]
    frame["exp_r"] = [o.expected_r for o in chances]
    frame["odds_note"] = [o.note() for o in chances]
    upcoming, note = _catalysts(path, frame)
    notes = [note] if note else []
    frame["catalysts"] = [catalysts.note(upcoming.get(s or "")) for s in frame["symbol"]]
    frame["moves_with"] = _moves_with(path, frame)
    frame["style"], frame["style_like"] = _style_columns(path, frame, bars)
    frame["decided"] = decided_column(path, frame)
    rated = _ratings(path)
    frame["ms_rating"] = [(rated.get(s or "") or {}).get("rating") for s in frame["symbol"]]
    frame["morningstar"] = [morningstar.label(rated.get(s or ""), None if pd.isna(p) else float(p))
                            for s, p in zip(frame["symbol"], frame["price"])]
    frame["tradingview"] = [morningstar.tv_label(rated.get(s or "")) for s in frame["symbol"]]
    frame["chart"] = [tradingview.chart_url(s) for s in frame["symbol"]]
    frame["option_idea"], frame["max_pain"] = _option_columns(path, frame)
    frame["your_levels"] = _level_column(path, frame, bars)
    frame["_pullback"] = pullback_checks(frame, bars)
    frame["pullback"] = [c.text for c in frame["_pullback"]]
    frame["_wall"] = wall_checks(path, frame, bars)
    frame["wall_bounce"] = [c.text for c in frame["_wall"]]
    frame["short_interest"] = _short_interest_column(path, frame)
    detail: dict = {}
    if fractals:
        shapes = _fractal_columns(path, frame, bars)
        for column, values in shapes.items():
            if column != "_detail":
                frame[column] = values
        detail = shapes["_detail"]
    judged = verdict.frame(frame, min_rr=float(CFG["min_rr"]))
    frame["verdict"] = [v.line for v in judged]
    frame["why"] = [v.why for v in judged]
    frame["_verdict"] = judged
    return {"frame": frame, "bars": bars, "quotes": quotes, "past": past, "detail": detail, "open_risk": open_risk,
            "notes": notes}


COMPACT = ["rank", "verdict", "why", "ticker", "chart", "direction", "style", "morningstar", "tradingview", "state",
           "price", "pullback", "entry", "stop", "target", "rr", "exp_r", "shares", "url"]
FULL = ["rank", "verdict", "why", "source", "ticker", "chart", "direction", "style", "morningstar", "tradingview",
        "state", "evidence",
        "price", "pullback", "wall_bounce", "your_levels", "entry", "target", "stop", "rr", "target_first", "exp_r", "shares", "lookalikes",
        "measured_move", "mm_first", "ipo_path", "dist_entry_pct", "progress_pct", "stop_atr", "exp_move_pct", "iv_pct",
        "iv_rv", "iv_rank", "option_idea", "max_pain", "short_interest", "style_like", "flags", "score", "author", "url"]


def table_columns(full: bool, warnings: list[str], *, decided: bool = False, wall: bool = False) -> list[str]:
    """The Setups table's columns: the ones needed to decide, or all of them; warnings go after the state. The
    wall bounce column joins the compact table when you filter on it."""
    columns = list(FULL if full else COMPACT)
    if wall and "wall_bounce" not in columns:
        columns.insert(columns.index("pullback") + 1, "wall_bounce")
    at = columns.index("state") + 1
    columns[at:at] = warnings
    if decided:
        columns.insert(columns.index("verdict") + 1, "decided")
    return columns


def decided_column(path, frame: pd.DataFrame) -> list[str]:
    """"✅ took Dec 20" / "⛔ passed Dec 20" per idea you decided on lately (same ticker and side), else ""."""
    try:
        recent = risk.decided(path)
    except Exception:  # noqa: BLE001 - a marker must never break the page
        return [""] * len(frame)
    if not recent:
        return [""] * len(frame)
    sides = [setups.evaluate(r.direction, r.entry, r.target, r.stop, None).side for r in frame.itertuples(index=False)]
    return [recent.get((s or "", side or ""), "") for s, side in zip(frame["symbol"], sides)]


def _ratings(path) -> dict:
    try:
        morningstar.refresh_if_changed(path)  # a new export at the remembered path is read again
        return morningstar.ratings(path)
    except Exception:  # noqa: BLE001 - ratings are extra: they must never break the page
        return {}


def _morningstar_loader(path) -> None:
    """⭐ Morningstar ratings: load a Schwab screener export (upload, or a file path that's re-read when it changes)."""
    from trade_ideas.core import local_prefs

    rated = _ratings(path)
    remembered = local_prefs.get(path, local_prefs.MORNINGSTAR_CSV)
    newest = max((v["imported_at"] for v in rated.values()), default="")
    title = (f"⭐ Screener ratings ({len(rated)} tickers, last read {newest[:10]})" if rated
             else "⭐ Screener ratings (load a Schwab or TradingView export)")
    with st.expander(title):
        st.caption("Schwab: in the stock screener, add the Morningstar rating column (moat and fair value too, if you "
                   "like) and export to CSV. TradingView: in the stock screener, show the Technical Rating and "
                   "Analyst Rating columns and export. Upload a file here, or give its path so the page re-reads it "
                   "whenever you export again. Nothing is sent anywhere; the path is kept in the local database.")
        upload = st.file_uploader("Screener export (CSV)", type=["csv"], key="setups_ms_upload")
        if upload is not None and st.button("Read this file", key="setups_ms_read"):
            try:
                count = morningstar.save(path, morningstar.parse(upload.getvalue().decode("utf-8-sig", "replace")),
                                         source=upload.name)
            except ValueError as error:
                st.error(str(error))
            else:
                st.success(f"Read {count} tickers from {upload.name}.")
                st.rerun()
        where = st.text_input("Or file paths to re-read when they change (separate several with ;)", value=remembered,
                              key="setups_ms_path", placeholder=r"C:\Users\you\Downloads\screener.csv")
        if st.button("Save and read", key="setups_ms_save"):
            try:
                count = morningstar.remember(path, where)
            except (OSError, ValueError) as error:
                st.error(f"Couldn't read that file: {error}")
            else:
                st.success(f"Read {count} rows. The page reads each file again whenever it changes."
                           if where.strip() else "Forgot the saved paths.")
                st.rerun()


def _style_columns(path, frame: pd.DataFrame, bars: pd.DataFrame) -> tuple[list, list]:
    """'Looks like what you trade' (0-100) per idea from your style model, and your most similar past ticker-days.
    Blank without a trained model, for a stock thinner than nearly all you looked at, or with too little history."""
    blank = [None] * len(frame), [""] * len(frame)
    cfg = settings.style()
    if not cfg["enabled"] or bars.empty:
        return blank
    try:
        model = style_model.latest(path)
        if not model:
            return blank
        scored = style_model.score(path, [s for s in frame["symbol"] if s], model=model, bars=bars,
                                   k=int(cfg["similar"]))
    except Exception:  # noqa: BLE001 - the style column is extra: it must never break the page
        return blank
    by = {r.symbol: r for r in scored.itertuples(index=False) if r.liquid and r.symbol not in style_model.NOT_STOCKS}
    return ([round(float(by[s].style_score) * 100) if s in by else None for s in frame["symbol"]],
            [by[s].like if s in by else "" for s in frame["symbol"]])


def _short_interest_column(path, frame: pd.DataFrame) -> list[str]:
    """The cached short-interest report for each idea (the pipeline fetches it; the page never waits)."""
    try:
        from trade_ideas.core import short_interest

        cache = short_interest.load(path).set_index("symbol")
    except Exception:  # noqa: BLE001
        return [""] * len(frame)
    return [short_interest.describe(cache.loc[s].to_dict()) if s in cache.index else "" for s in frame["symbol"]]


def _level_column(path, frame: pd.DataFrame, bars: pd.DataFrame) -> list[str]:
    """VWAP, volume profile and the fib pocket for each idea, from cached bars (no download)."""
    try:
        symbols = [s for s in frame["symbol"] if s]
        since = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=14)).strftime("%Y-%m-%dT%H:%M")
        intraday = market_data.load_intraday(path, symbols, since=since)
    except Exception:  # noqa: BLE001 - extra column never breaks the page
        return [""] * len(frame)
    cfg = levels.config()
    out = []
    for row in frame.itertuples(index=False):
        if not row.symbol:
            out.append("")
            continue
        try:
            found = levels.compute(intraday[intraday["symbol"] == row.symbol], bars[bars["symbol"] == row.symbol],
                                   setups.parse_side(row.direction), None if pd.isna(row.price) else float(row.price), cfg)
            out.append(found["text"])
        except Exception:  # noqa: BLE001
            out.append("")
    return out


def pullback_checks(frame: pd.DataFrame, bars: pd.DataFrame) -> list[pullback.Check]:
    """The pullback check (edge/pullback.py) for each idea, from its cached daily bars and the live price."""
    cfg = pullback.config()
    by_symbol = {str(s): g for s, g in bars.groupby("symbol")} if not bars.empty else {}
    out = []
    for row in frame.itertuples(index=False):
        side = setups.parse_side(row.direction)
        daily = by_symbol.get(str(row.symbol or ""))
        price = None if row.price is None or pd.isna(row.price) else float(row.price)
        try:
            out.append(pullback.check(daily, side, price, cfg) if daily is not None and side else pullback.Check("n/a", ""))
        except Exception:  # noqa: BLE001 - an extra column never breaks the page
            out.append(pullback.Check("n/a", side or ""))
    return out


def wall_checks(path, frame: pd.DataFrame, bars: pd.DataFrame) -> list[wall_bounce.Check]:
    """The wall bounce check (edge/wall_bounce.py) for each idea's stock, from today's cached 5-minute bars."""
    blank = wall_bounce.Check("n/a")
    symbols = sorted({str(s) for s in frame["symbol"] if s})
    try:
        cfg = wall_bounce.config()
        since = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=14)).strftime("%Y-%m-%dT%H:%M")
        intraday = market_data.load_intraday(path, symbols, since=since)
    except Exception:  # noqa: BLE001 - an extra column never breaks the page
        return [blank] * len(frame)
    minutes = {str(s): g for s, g in intraday.groupby("symbol")} if not intraday.empty else {}
    daily = {str(s): g for s, g in bars.groupby("symbol")} if not bars.empty else {}
    today = pd.Timestamp.now(tz=wall_bounce.NY).strftime("%Y-%m-%d")
    found: dict[str, wall_bounce.Check] = {}
    for symbol in symbols:
        try:
            found[symbol] = (wall_bounce.check(minutes[symbol], daily.get(symbol), None, cfg, today=today)
                             if symbol in minutes else blank)
        except Exception:  # noqa: BLE001
            found[symbol] = blank
    try:
        from trade_ideas.edge import book_flow

        book_flow.annotate(path, [(s, c) for s, c in found.items() if c is not blank], today)
    except Exception:  # noqa: BLE001
        pass
    return [found.get(str(s), blank) if s else blank for s in frame["symbol"]]


def _pullback_panel(check: pullback.Check) -> bool:
    """The take/pass panel's pullback check: the four steps, and whether to use its stop and target."""
    if check.verdict == "n/a":
        return False
    with st.expander(f"Pullback check: {check.text}", expanded=check.verdict == "pass"):
        steps = [
            ("Trend your way", check.trend),
            (f"In the 0.705-0.886 pocket{f' ({check.pocket[0]:g}-{check.pocket[1]:g})' if check.pocket else ''}",
             check.in_pocket),
            (f"At a discount (below the value {check.value[0]:g}-{check.value[1]:g})" if check.value and check.side == "long"
             else f"At a premium for a short (above the value {check.value[0]:g}-{check.value[1]:g})" if check.value
             else "At a discount", check.location == "discount"),
            (f"Sellers failed twice ({check.confirmation})" if check.side == "long"
             else f"Buyers failed twice ({check.confirmation})", check.confirmation == "double failure"),
            (f"Reward at least {float(pullback.config()['min_rr']):g}R"
             + (f" ({check.rr:.1f}R)" if check.rr is not None else ""),
             check.rr is not None and check.rr >= float(pullback.config()["min_rr"])),
        ]
        for name, ok in steps:
            st.markdown(f"{'✅' if ok else '❌'} {name}")
        if check.stop is None or check.target is None:
            st.caption("No pullback plan: the swing or the ATR isn't there yet.")
            return False
        st.caption(f"Pullback plan: entry {check.entry:g}, stop {check.stop:g} (below the low where sellers failed, "
                   f"or the pocket's far edge), target {check.target:g} (the swing extreme). Daily bars stand in for "
                   "order flow, so treat it as a plan to check on the chart. The gamma regime isn't scored: there's no "
                   "gamma history to test it on.")
        return st.checkbox("Use the pullback stop and target for the size and the journal", value=False,
                           key="setups_use_pullback")


def _option_columns(path, frame: pd.DataFrame) -> tuple[list, list]:
    """The saved option idea matching each idea's direction (short put if bullish, bear call spread if bearish),
    and max pain for its expiry. Blank until the pipeline has fetched a chain for the ticker."""
    try:
        saved = option_ideas.latest(path, [s for s in frame["symbol"] if s])
    except Exception:  # noqa: BLE001 - extra columns never break the page
        saved = {}
    texts, pains = [], []
    for symbol, direction in zip(frame["symbol"], frame["direction"]):
        side = {"long": "bullish", "short": "bearish"}.get(setups.parse_side(direction) or "")
        found = saved.get((symbol, side)) if side else None
        texts.append(found["text"] if found else "")
        pains.append(found["max_pain"] if found else None)
    return texts, pains


def top_setups(path, n: int = 3) -> tuple[pd.DataFrame, str | None]:
    """(today's best `n` setups, why there are none) for the Market brief: verdict take before careful, then state
    and rank, from the latest consolidation and cached prices (no download)."""
    current = combined_rankings.latest(path)
    if current.job_id is None or current.status == "error":
        return pd.DataFrame(), "No ranked ideas yet."
    ideas, _ = combined_rankings.items_frame(path, current.job_id)
    if ideas.empty:
        return pd.DataFrame(), "The latest consolidation has no ideas."
    frame = build(path, ideas, fractals=False)["frame"]
    frame = frame[~frame["decided"].astype(bool)]  # taken or passed already: today's plan moves on to the next
    best = verdict.top(frame, list(frame["_verdict"]), n)
    if best.empty:
        return best, "None of the latest ideas is actionable right now (all extended, invalidated or passed)."
    return best, None


def style_matches(path) -> pd.DataFrame:
    """Actionable setups (Take or Careful, at entry / triggered / waiting) whose stock matches your style
    ([style] min_score), best style first: the style alert's list. Cached prices only, no download."""
    current = combined_rankings.latest(path)
    if current.job_id is None or current.status == "error":
        return pd.DataFrame()
    ideas, _ = combined_rankings.items_frame(path, current.job_id)
    if ideas.empty:
        return pd.DataFrame()
    frame = build(path, ideas, fractals=False)["frame"]
    calls = [v.call for v in frame["_verdict"]]
    keep = (frame["style"].fillna(-1) >= int(settings.style()["min_score"])) & frame["state"].isin(verdict.ACTIONABLE)
    keep &= pd.Series([c in (verdict.TAKE, verdict.CAREFUL) for c in calls], index=frame.index)
    keep &= ~frame["decided"].astype(bool)  # you already took or passed it
    return frame[keep].sort_values("style", ascending=False).drop_duplicates("symbol")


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


@st.cache_resource(ttl=300, show_spinner=False, max_entries=2)
def _lookalike_pool(db_path: str, version: tuple) -> fractal.Pool:
    """Every past window of every cached ticker (see edge/fractal.py), rebuilt when the price cache changes."""
    del version
    return fractal.build_pool(market_data.load_bars(Path(db_path)))


@st.cache_data(ttl=300, show_spinner=False)
def _measured_history(db_path: str, version: tuple) -> pd.DataFrame:
    """Measured-move plans replayed for past calls (for the 1× first odds), from cached prices."""
    del version
    from trade_ideas.edge import scorecard

    path = Path(db_path)
    try:
        calls = scorecard.backtest_calls(path)
        if calls.empty:
            return fractal.measured_history(calls, pd.DataFrame(), pd.DataFrame())
        bars = market_data.load_bars(path, sorted(calls["ticker"].dropna().unique()))
        return fractal.measured_history(calls, fractal.table(bars), bars)
    except Exception:  # noqa: BLE001 - odds must never break the page
        return fractal.measured_history(pd.DataFrame(), pd.DataFrame(), pd.DataFrame())


@st.cache_data(ttl=300, show_spinner=False)
def _ipo_deals(db_path: str, version: tuple) -> list[tuple]:
    del version
    try:
        return catalysts.ipo_deals(Path(db_path))
    except Exception:  # noqa: BLE001 - the template is optional
        return []


def _ipo_compare_symbols(path) -> list[str]:
    try:
        return ipo_base.compare_symbols(catalysts.ipo_deals(path))
    except Exception:  # noqa: BLE001
        return []


def _fractal_columns(path, frame: pd.DataFrame, bars: pd.DataFrame) -> dict:
    """Look-alikes, measured-move targets with their odds, and the IPO path per idea, plus the detail the
    take/pass panel shows (``_detail``: {symbol: {...}}). Every part is optional and never breaks the page."""
    n = len(frame)
    out: dict = {"lookalikes": [""] * n, "measured_move": [""] * n, "mm_first": [None] * n, "ipo_path": [""] * n,
                 "_detail": {}}
    version = _common.bars_version(path)
    try:
        pool = _lookalike_pool(str(path), version)
        history = _measured_history(str(path), version)
        deals = _ipo_deals(str(path), version)
    except Exception:  # noqa: BLE001
        return out
    full = history[history["multiple"] == 1.0] if not history.empty else history
    recent = ipo_base.recent(deals)
    ipo_bars = None
    by_symbol = {s: g for s, g in bars.groupby("symbol")} if not bars.empty else {}
    for position, row in enumerate(frame.itertuples(index=False)):
        symbol = row.symbol
        group = by_symbol.get(symbol)
        if not symbol or group is None or group.empty:
            continue
        detail = out["_detail"].setdefault(symbol, {})
        plan = setups.evaluate(row.direction, row.entry, row.target, row.stop, None)
        try:
            found = detail.get("lookalikes") or fractal.match(pool, group.sort_values("bar_date")["close"].astype(float).to_numpy())
            detail["lookalikes"] = found
            out["lookalikes"][position] = found.note()
        except Exception:  # noqa: BLE001
            pass
        try:
            base = fractal.find_base(group)
            if base is not None:
                detail["base"] = base
                out["measured_move"][position] = base.text(plan.side)
                mm = _measured_odds(base, plan, row, full)
                if mm is not None:
                    out["mm_first"][position] = round(mm.target * 100, 0)
                    detail.setdefault("mm_odds", {})[plan.side] = mm  # per side: a ticker can have a long and a short
        except Exception:  # noqa: BLE001
            pass
        if symbol in recent:
            try:
                if ipo_bars is None:
                    ipo_bars = market_data.load_bars(path, [d[0] for d in deals])
                priced, offer = recent[symbol]
                ipo_path = ipo_base.path_of(symbol, group, priced, offer)
                if ipo_path is not None:
                    out["ipo_path"][position] = ipo_path.text()
                    detail["ipo"] = (ipo_path, ipo_base.compare(ipo_path, deals, ipo_bars))
            except Exception:  # noqa: BLE001
                pass
    return out


def _measured_odds(base, plan, row, history: pd.DataFrame):
    """Target-before-stop odds for this idea's 1× measured-move target (entry: the post's, else the price;
    stop: the post's, else the base's other side)."""
    from trade_ideas.edge import odds

    side = plan.side
    entry = plan.entry_px or (None if pd.isna(row.price) else float(row.price))
    if side not in ("long", "short") or not entry or history is None or history.empty:
        return None
    sign = 1 if side == "long" else -1
    stop = plan.stop_px if plan.stop_px is not None else base.stop(side)
    target = base.targets(side)[1]
    risk_px, reward = (entry - stop) * sign, (target - entry) * sign
    if risk_px <= 0 or reward <= 0:
        return None
    atr = None if pd.isna(row.atr_pct) else float(row.atr_pct)
    stop_atr = risk_px / entry * 100 / atr if atr else None
    found = odds.estimate(history, side, reward / risk_px, stop_atr)
    return found if found.target is not None else None


def _fractal_panel(detail: dict, side: str | None) -> None:
    """The take/pass panel's fractal part: measured move, IPO template and the look-alikes themselves."""
    base, ipo, found = detail.get("base"), detail.get("ipo"), detail.get("lookalikes")
    mm = (detail.get("mm_odds") or {}).get(side)
    if base is None and ipo is None and (found is None or not found.found):
        return
    st.markdown("**Fractals: what similar price paths did**")
    if base is not None:
        line = f"Measured move: {base.text(side)}."
        if mm is not None:
            line += f" Similar past measured-move plans: {mm.note()}"
        st.caption(line)
    if ipo is not None:
        path_now, comparison = ipo
        st.info(f"IPO base template: {path_now.text()}. {comparison.note()}")
        if comparison.count:
            st.dataframe(comparison.rows, hide_index=True, width="stretch",
                         column_config={"reached": "reached the stage", "session": "on session",
                                        **{f"ret_{h}d": st.column_config.NumberColumn(f"{h} sessions later",
                                                                                      format="%+.1f%%")
                                           for h in comparison.horizons}})
    if found is not None and found.found:
        direction = 1 if side == "long" else -1 if side == "short" else 0
        share = found.share_with(direction) if direction else None
        lines = [f"{h}d: median {sp['median']:+.1f}%, middle half {sp['low']:+.1f}% to {sp['high']:+.1f}%, "
                 f"{sp['up']}/{found.found} up" for h in found.horizons if (sp := found.spread(h))]
        with st.expander(f"Past look-alikes ({found.found})"
                         + (f": {share:.0%} moved this idea's way over {found.note_horizon} days" if share is not None else "")):
            st.caption("Scaled to this ticker's volatility. " + " · ".join(lines) + ". Outcomes after each match, "
                       "not a forecast; Signal lab shows whether look-alike calls have beaten chance.")
            st.dataframe(found.matches, hide_index=True, width="stretch",
                         column_config={"end_date": "shape ended", "similarity": st.column_config.NumberColumn(
                             "similarity", format="%.2f", help="Correlation of the two normalized price paths."),
                             **{f"ret_{h}d": st.column_config.NumberColumn(f"{h}d (scaled)", format="%+.1f%%")
                                for h in found.horizons},
                             **{f"raw_{h}d": st.column_config.NumberColumn(f"{h}d (as it was)", format="%+.1f%%")
                                for h in found.horizons}})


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
        failed.update(catalysts.refresh_ipo_history(path)["failed"])
    except Exception as error:  # noqa: BLE001 - catalysts must never break the page
        failed["catalysts"] = str(error)
    if failed:
        st.session_state["setups_catalyst_failed"] = failed


def _catalysts(path, frame: pd.DataFrame) -> tuple[dict, str | None]:
    """(``{symbol: [Catalyst]}`` inside a full plan hold, from the cache; a note on what isn't saved yet)."""
    try:
        found = catalysts.in_hold(path, [s for s in frame["symbol"] if s])
        saved = catalysts.coverage(path)
    except Exception:  # noqa: BLE001 - catalysts must never break the page
        return {}, None
    missing = [name for name, ok in (("IPO lock-up dates", saved["lockup"]), ("S&P 500 changes", saved["index"])) if not ok]
    # Read, not popped: build() also runs for the Market brief's plan, which must not swallow Setups' message.
    failed = st.session_state.get("setups_catalyst_failed")
    note = None
    if missing and catalysts.config()["enabled"]:
        note = (f"Catalysts: {' and '.join(missing)} aren't saved yet, so a blank **catalysts in hold** cell doesn't "
                "rule them out. Click **🔄 Refresh prices** (or **🔄 Refresh all**) to fetch them."
                + (f" Last try failed: {'; '.join(f'{k}: {v}' for k, v in list(failed.items())[:3])}." if failed else ""))
    return found, note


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


def exposure_summary(path) -> dict | None:
    """The open book's exposure (risk.exposure plus the room left and a one-line description), or None when the
    journal is empty."""
    trades = edge_store.journal(path)
    if trades.empty:
        return None
    live = trades[trades["status"] != "closed"]
    benchmark = str(settings.edge().get("benchmark") or "SPY").upper()
    bars = market_data.load_bars(path, [*live["ticker"].unique(), benchmark]) if not live.empty else live
    summary = risk.exposure(trades, bars)
    room = risk.risk_room(summary["risk_dollars"])
    beta = f", beta-weighted net {summary['beta_net_pct']:+.0f}% of the account" if summary["beta_net_pct"] is not None else ""
    summary["line"] = (f"{summary['open']} open/watching trades ({summary['long']} long, {summary['short']} short) in "
                       f"{summary['bets']} separate bets{beta}; ${summary['risk_dollars']:,.0f} at risk in the "
                       f"{summary['in_position']} marked open, ${room:,.0f} of room "
                       f"left under the {float(RISK.get('max_portfolio_risk_pct', 6.0)):g}% portfolio cap.")
    return summary


def _show_exposure(summary: dict | None) -> None:
    if not summary:
        return
    if summary["warnings"]:
        st.warning("**Exposure:** " + " ".join(summary["warnings"]) + " " + summary["line"])
    elif summary["open"]:
        st.caption("Exposure: " + summary["line"])


if __name__ == "__main__":
    main()
