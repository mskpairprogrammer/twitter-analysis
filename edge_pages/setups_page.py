"""Setups: the latest Gemini-ranked ideas validated against live prices (state, R:R, ATR, regime)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

import combined_rankings
import edge_store
import market_data
import settings
import setups
from edge_pages import _common

CFG = settings.edge()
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


def main() -> None:
    path = _common.page_setup("Setups", "🎯")
    st.title("🎯 Setups")
    st.markdown(
        "**Check which of your Gemini-ranked ideas are still actionable right now:**\n"
        "1. Click **🔄 Refresh prices** to check current market prices and SPY/QQQ trend.\n"
        "2. Focus on **At entry**, **Waiting**, and **Triggered** ideas — skip **Extended** or **Invalidated** ones.\n"
        "3. Pick any setup below and click **➕ Add to journal** to paper-trade and track it."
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
        _common.refresh_prices(path, symbols, "setups")
        st.rerun()
    _common.show_refresh_result("setups")
    _regime(path)

    bars = market_data.load_bars(path, symbols)
    technicals = {s: market_data.technicals(g) for s, g in bars.groupby("symbol")} if not bars.empty else {}
    quotes = market_data.quotes(path, symbols)
    frame = setups.annotate(ideas, quotes, technicals)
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
    view = frame[frame["state"].isin(chosen)]
    if only_rr:
        view = view[view["rr"].fillna(0) >= float(CFG["min_rr"])]
    view = view.sort_values("state", key=lambda s: s.map(lambda v: setups.STATE_ORDER.get(v, 99)), kind="stable")

    shown = view[
        ["rank", "source", "ticker", "direction", "state", "price", "entry", "target", "stop", "rr",
         "dist_entry_pct", "progress_pct", "stop_atr", "flags", "score", "author", "url"]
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
            "dist_entry_pct": st.column_config.NumberColumn("vs entry %", format="%+.2f%%"),
            "progress_pct": st.column_config.NumberColumn("to target %", format="%.0f%%"),
            "stop_atr": st.column_config.NumberColumn("stop (ATRs)", format="%.2f"),
        },
    )

    st.subheader("Track a setup")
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
    if st.button("➕ Add to journal (watching)", key="setups_track"):
        try:
            edge_store.add_trade(
                path, ticker=row["symbol"], side=parsed.side, entry=parsed.entry_px,
                target=parsed.target_px, stop=parsed.stop_px, source=row["source"],
                author=row["author"], url=row["url"], thesis=row["thesis"],
            )
        except ValueError as error:
            st.error(str(error))
        else:
            st.success(f"Added {row['symbol']} {parsed.side} @ {parsed.entry_px:g} to the Journal.")


main()
