"""Journal: paper-trade log with live outcome replay, P&L and alerts."""

from __future__ import annotations

import streamlit as st

import edge_store
import market_data
import setups
from edge_pages import _common

OUTCOME_ICONS = {
    "Open": "🟢 Open", "Not triggered": "⏳ Not triggered", "Target hit": "🎯 Target hit",
    "Stopped out": "🛑 Stopped out", "Closed": "✔️ Closed", "No data": "… No price data",
}


def main() -> None:
    path = _common.page_setup("Journal", "📓")
    st.title("📓 Paper-trade journal")
    st.markdown(
        "**Track setups you like without risking money — and see automatically whether entry, target, or stop hit first:**\n"
        "1. Send setups here with one click from **🎯 Setups**, or add one manually below.\n"
        "2. Click **🔄 Refresh prices** to update live P&L %, R-multiple, and entry/stop/target alerts."
    )
    entries = edge_store.journal(path)
    symbols = market_data.normalize_symbols(entries["ticker"]) if not entries.empty else []
    if symbols:
        top_left, top_right = st.columns([4, 1], vertical_alignment="bottom")
        top_left.caption(f"{len(entries)} journal entries · {len(symbols)} tickers")
        if top_right.button("🔄 Refresh prices", key="journal_refresh", width="stretch"):
            _common.refresh_prices(path, symbols, "journal")
            st.rerun()
        _common.show_refresh_result("journal")

    bars = market_data.load_bars(path, symbols)
    quotes = market_data.quotes(path, symbols)
    evaluated = edge_store.evaluate_journal(entries, bars, quotes)

    alerts = evaluated[evaluated["alert"].notna()] if not evaluated.empty else evaluated
    if not alerts.empty:
        st.subheader("🔔 Needs attention")
        for row in alerts.itertuples(index=False):
            st.warning(f"**{row.ticker}** {row.side} (entry {row.entry:g}): {row.alert}")

    if evaluated.empty:
        st.info("Nothing journaled yet. Add a setup from the Setups page, or use the form below.")
    else:
        view = evaluated.assign(outcome=evaluated["outcome"].map(lambda o: OUTCOME_ICONS.get(o, o)))
        closed = evaluated[evaluated["pnl_pct"].notna() & evaluated["outcome"].isin(["Target hit", "Stopped out", "Closed"])]
        if not closed.empty:
            wins = int((closed["pnl_pct"] > 0).sum())
            m1, m2, m3 = st.columns(3)
            m1.metric("Finished trades", len(closed))
            m2.metric("Win rate", f"{wins / len(closed):.0%}")
            m3.metric("Avg R", f"{closed['r_multiple'].dropna().mean():+.2f}" if closed["r_multiple"].notna().any() else "n/a")
        st.dataframe(
            _common.with_author_links(
                view[["id", "status", "outcome", "ticker", "side", "entry", "target", "stop", "price", "pnl_pct",
                      "r_multiple", "source", "author", "created_at", "notes", "url"]]
            ),
            hide_index=True,
            width="stretch",
            column_config={
                "author": _common.AUTHOR_LINK,
                "url": _common.POST_LINK,
                "pnl_pct": st.column_config.NumberColumn("P&L %", format="%+.2f"),
                "r_multiple": st.column_config.NumberColumn("R", format="%+.2f"),
                "price": st.column_config.NumberColumn(format="$%.2f"),
            },
        )
        st.subheader("Update an entry")
        labels = [f"#{r.id} {r.ticker} {r.side} ({r.status})" for r in evaluated.itertuples(index=False)]
        pick = st.selectbox("Entry", labels, key="journal_pick")
        row = evaluated.iloc[labels.index(pick)]
        c1, c2, c3 = st.columns([2, 2, 3])
        status = c1.selectbox("Status", ["watching", "open", "closed"],
                              index=["watching", "open", "closed"].index(row["status"]), key="journal_status")
        exit_price = c2.number_input("Exit price (when closing)", min_value=0.0, value=0.0, key="journal_exit")
        notes = c3.text_input("Notes", value=row["notes"] or "", key="journal_notes")
        b1, b2, _ = st.columns([1, 1, 4])
        if b1.button("Save", key="journal_save"):
            edge_store.update_trade(
                path, int(row["id"]), status=status, notes=notes,
                exit_price=exit_price if status == "closed" and exit_price > 0 else None,
            )
            st.rerun()
        if b2.button("Delete", key="journal_delete"):
            edge_store.delete_trade(path, int(row["id"]))
            st.rerun()

    with st.expander("➕ Add a trade manually"):
        a, b, c = st.columns(3)
        ticker = a.text_input("Ticker", key="journal_new_ticker").strip()
        side = b.selectbox("Side", ["long", "short"], key="journal_new_side")
        entry = c.number_input("Entry", min_value=0.0, value=0.0, key="journal_new_entry")
        d, e = st.columns(2)
        target = d.number_input("Target (optional)", min_value=0.0, value=0.0, key="journal_new_target")
        stop = e.number_input("Stop (optional)", min_value=0.0, value=0.0, key="journal_new_stop")
        if st.button("Add trade", key="journal_new_add"):
            try:
                edge_store.add_trade(
                    path, ticker=ticker, side=side, entry=entry,
                    target=target or None, stop=stop or None, source="manual",
                )
            except ValueError as error:
                st.error(str(error))
            else:
                st.rerun()


main()
