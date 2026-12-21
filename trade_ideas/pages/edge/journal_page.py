"""Journal: paper-trade log with live outcome replay, P&L and alerts."""

from __future__ import annotations

import pandas as pd
import streamlit as st


from trade_ideas.edge import edge_store
from trade_ideas.edge import journal_watch
from trade_ideas.core import market_data
from trade_ideas.edge import risk
from trade_ideas.core import settings
from trade_ideas.core import tradingview
from trade_ideas.edge import setups
from trade_ideas.edge import your_edge
from trade_ideas.pages.edge import _common

RISK = settings.risk()

OUTCOME_ICONS = {
    "Open": "🟢 Open", "Not triggered": "⏳ Not triggered", "Target hit": "🎯 Target hit",
    "Stopped out": "🛑 Stopped out", "Closed": "✔️ Closed", "No data": "… No price data",
}


def main() -> None:
    path = _common.page_setup("Journal", "📓")
    st.title("📓 Paper-trade journal")
    render(path)


def render(path) -> None:
    """The paper-trade journal, shown as the Journal page's **Paper trades** view."""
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

    watch = journal_watch.check(path)  # settles first: filled takes turn open, finished auto picks close
    evaluated, summary = watch.evaluated, watch.summary
    benchmark = str(settings.edge().get("benchmark") or "SPY").upper()
    for change in watch.changes:
        st.toast(change)
    if summary.get("open"):
        e1, e2, e3, e4, e5 = st.columns(5)
        e1.metric("Open + watching", summary["open"], help=f"Limit: {RISK['max_open_positions']} ([risk] max_open_positions)")
        e2.metric("Long / short", f"{summary['long']} / {summary['short']}")
        e3.metric("$ at risk to stops", f"${summary['risk_dollars']:,.0f}",
                  help=f"Trades marked open only ({summary['in_position']}): the shares saved with each, else sized at "
                       f"{RISK['risk_per_trade_pct']:g}% of ${RISK['account_size']:,.0f}. A trade with no stop counts at "
                       f"a {RISK['atr_stop_multiple']:g} ATR stop. Watching entries aren't money at risk.")
        cap = float(RISK.get("max_portfolio_risk_pct", 6.0))
        e3.caption(f"Cap {cap:g}% of the account: ${risk.risk_room(summary['risk_dollars']):,.0f} of room left.")
        e4.metric("Separate bets", summary["bets"],
                  help=f"Tickers whose 60-day returns correlate ≥ {RISK['correlation_threshold']:g} count as one bet "
                       f"({len(summary['pairs'])} correlated pairs).")
        e5.metric("Beta-weighted net", "—" if summary["beta_net_pct"] is None else f"{summary['beta_net_pct']:+.0f}%",
                  help=f"Long minus short, each position weighted by its 60-day beta to {benchmark}, as % of the "
                       "account. +100% moves like owning the account's value in the index.")
        for warning in summary["warnings"]:
            st.warning(warning)

    attention_section(path, watch.items)
    from trade_ideas.ui import tradingview_ui

    tradingview_ui.journal_panel(path, edge_store.journal(path))  # re-read: the check above may have filled takes

    if evaluated.empty:
        st.info("Nothing journaled yet. Add a setup from the Setups page, or use the form below.")
    else:
        view = evaluated.assign(outcome=evaluated["outcome"].map(lambda o: OUTCOME_ICONS.get(o, o)),
                                chart=evaluated["ticker"].map(tradingview.chart_url))
        closed = evaluated[evaluated["pnl_pct"].notna() & evaluated["outcome"].isin(["Target hit", "Stopped out", "Closed"])]
        if not closed.empty:
            wins = int((closed["pnl_pct"] > 0).sum())
            m1, m2, m3 = st.columns(3)
            m1.metric("Finished trades", len(closed))
            m2.metric("Win rate", f"{wins / len(closed):.0%}")
            m3.metric("Avg R", f"{closed['r_multiple'].dropna().mean():+.2f}" if closed["r_multiple"].notna().any() else "n/a")
        st.dataframe(
            _common.with_author_links(
                view[["id", "status", "outcome", "ticker", "chart", "side", "shares", "entry", "target", "stop", "price",
                      "pnl_pct", "r_multiple", "earnings", "source", "author", "created_at", "notes", "url"]]
            ),
            hide_index=True,
            width="stretch",
            column_config={
                "author": _common.AUTHOR_LINK,
                "url": _common.POST_LINK,
                "chart": st.column_config.LinkColumn("chart", display_text="📈 TradingView",
                                                     help="Opens the ticker's chart in your TradingView account."),
                "shares": st.column_config.NumberColumn(
                    "shares", format="%d", help="Shares you hold, set below. Blank: risk is sized from the stop."),
                "pnl_pct": st.column_config.NumberColumn("P&L %", format="%+.2f"),
                "r_multiple": st.column_config.NumberColumn("R", format="%+.2f"),
                "price": st.column_config.NumberColumn(format="$%.2f"),
                "earnings": st.column_config.TextColumn(
                    "earnings", help="A report coming while the trade is live (from the saved Nasdaq calendar), "
                                     "or one a finished trade was held through."),
            },
        )
        st.subheader("Update an entry")
        labels = [f"#{r.id} {r.ticker} {r.side} ({r.status})" for r in evaluated.itertuples(index=False)]
        pick = st.selectbox("Entry", labels, key="journal_pick")
        row = evaluated.iloc[labels.index(pick)]
        c1, c2, c3, _ = st.columns([2, 2, 2, 1])
        status = c1.selectbox("Status", ["watching", "open", "closed"],
                              index=["watching", "open", "closed"].index(row["status"]), key="journal_status")
        exit_price = c2.number_input("Exit price (when closing)", min_value=0.0, value=0.0, key="journal_exit")
        held = row.get("shares")
        shares = c3.number_input("Shares held", min_value=0, step=1, key=f"journal_shares_{int(row['id'])}",
                                 value=0 if held is None or pd.isna(held) else int(held),
                                 help="Sets this trade's $ at risk and beta weight. 0 = size it from the stop.")
        s1, s2, _ = st.columns([2, 2, 3])
        trade_id = int(row["id"])
        new_stop = s1.number_input("Stop", min_value=0.0, key=f"journal_stop_{trade_id}",
                                   value=0.0 if pd.isna(row["stop"]) else float(row["stop"]),
                                   help="Move the stop (a trailing stop, say). The new level counts from today; "
                                        "R stays measured against the first stop. 0 = no stop.")
        new_target = s2.number_input("Target", min_value=0.0, key=f"journal_target_{trade_id}",
                                     value=0.0 if pd.isna(row["target"]) else float(row["target"]),
                                     help="Move the target. The new level counts from today. 0 = no target.")
        notes = st.text_area("Notes", value=row["notes"] or "", key=f"journal_notes_{int(row['id'])}",
                             placeholder="Your own thoughts on this trade")
        b1, b2, _ = st.columns([1, 1, 4])
        if b1.button("Save", key="journal_save"):
            old_stop = None if pd.isna(row["stop"]) else float(row["stop"])
            old_target = None if pd.isna(row["target"]) else float(row["target"])
            try:
                edge_store.update_trade(
                    path, trade_id, status=status, notes=notes,
                    exit_price=exit_price if status == "closed" and exit_price > 0 else None, shares=int(shares),
                    stop=new_stop if new_stop > 0 and new_stop != old_stop else None,
                    target=new_target if new_target > 0 and new_target != old_target else None,
                )
            except ValueError as error:
                st.error(str(error))
            else:
                st.rerun()
        if b2.button("Delete", key="journal_delete"):
            edge_store.delete_trade(path, int(row["id"]))
            st.rerun()

    _decisions_section(path)
    _edge_section(path)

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



def _decisions_section(path) -> None:
    decided = risk.decisions(path)
    st.subheader("🧭 Your take/pass decisions in hindsight")
    if decided.empty:
        st.caption("Decide on setups from **🎯 Setups** (Take or Pass). Each decision is replayed here, so you learn "
                   "whether your own filter adds value.")
        return
    bars = market_data.load_bars(path, list(decided["ticker"].unique()))
    reviewed = risk.review_decisions(decided, bars, journal_watch.calendar(path, decided, "created_at"))
    settled = reviewed[reviewed["hindsight"].str.startswith(("✅", "❌"))]
    if not settled.empty:
        right = settled["hindsight"].str.startswith("✅")
        d1, d2, d3 = st.columns(3)
        d1.metric("Decisions settled", len(settled))
        d2.metric("Right in hindsight", f"{right.mean():.0%}")
        passes = settled[settled["decision"] == "pass"]
        d3.metric("Winners you passed on", int((passes["hindsight"] == "❌ Missed a winner").sum()))
    st.dataframe(
        _common.with_author_links(reviewed[["created_at", "decision", "hindsight", "outcome", "earnings_in_hold", "ticker",
                                            "side", "entry", "stop", "target", "shares", "reason", "source", "author",
                                            "url"]]),
        hide_index=True, width="stretch",
        column_config={"author": _common.AUTHOR_LINK, "url": _common.POST_LINK,
                       "earnings_in_hold": st.column_config.TextColumn(
                           "held through earnings", help="Report day the replayed hold crossed; blank = none; "
                                                         "unknown = calendar not saved for those dates. "
                                                         "A result that came from a report says little about the call.")},
    )


@st.cache_data(ttl=120, show_spinner=False)
def _edge(db_path: str, version: tuple, journal_version: tuple) -> dict:
    del version, journal_version
    from pathlib import Path

    return your_edge.compare(Path(db_path))


def _journal_version(path) -> tuple:
    entries, decided = edge_store.journal(path), risk.decisions(path)
    return (len(entries), tuple(entries["status"]) if not entries.empty else (), len(decided))


def _edge_section(path) -> None:
    """🆚 Your edge versus the app's: the trades you took against the app's top-3 ideas, scored alike."""
    st.subheader("🆚 Your edge versus the app's")
    try:
        result = _edge(str(path), _common.bars_version(path), _journal_version(path))
    except Exception as error:  # noqa: BLE001 - a comparison must never break the page
        st.caption(f"Couldn't compare yet ({error}).")
        return
    horizon, table = result["horizon"], result["table"]
    if table.empty:
        st.caption("Mark a trade **open** (or Take one on Setups) and this compares the trades you take with the "
                   "ideas the app ranked 1 to 3 over the same period.")
        return
    word = "excess vs SPY" if result["key"] == "avg_excess_pct" else "return"
    yours, top = table.set_index("group").loc[your_edge.GROUPS[0]], table.set_index("group").loc[your_edge.GROUPS[1]]
    c1, c2, c3 = st.columns(3)
    c1.metric(f"Your trades ({horizon}d {word})", "—" if pd.isna(yours[result["key"]]) else f"{yours[result['key']]:+.2f}%",
              help=f"{int(yours['scored'])} of {int(yours['ideas'])} trades have a full {horizon}-day window.")
    c2.metric(f"App's top 3 ({horizon}d {word})", "—" if pd.isna(top[result["key"]]) else f"{top[result['key']]:+.2f}%",
              help=f"{int(top['scored'])} of {int(top['ideas'])} top-3 ideas since your first trade.")
    c3.metric("Your edge per trade", "—" if result["edge"] is None else f"{result['edge']:+.2f} pp",
              help="Your average minus the app's top 3. Positive: your own choices add money.")
    if result["edge"] is not None:
        few = min(int(yours["scored"]), int(top["scored"])) < 10
        verdict = (f"Your trades beat the app's top 3 by {result['edge']:+.2f} pp per trade"
                   if result["edge"] > 0 else f"The app's top 3 beat your trades by {-result['edge']:.2f} pp per trade")
        st.markdown(verdict + (f". Inside the top 3, the ones you took did {result['filter']:+.2f} pp against the ones "
                               "you skipped" if result["filter"] is not None else "") + "."
                    + (" Fewer than 10 on one side, so this is still mostly luck." if few else ""))
    st.dataframe(table.assign(hit_rate=table["hit_rate"].astype(float) * 100), hide_index=True, width="stretch",
                 column_config={
                     "ideas": st.column_config.NumberColumn("trades / ideas"),
                     "scored": st.column_config.NumberColumn(f"scored ({horizon}d)"),
                     "hit_rate": st.column_config.ProgressColumn("hit rate", min_value=0.0, max_value=100.0, format="%.0f%%"),
                     "avg_excess_pct": st.column_config.NumberColumn(f"avg excess {horizon}d", format="%+.2f%%"),
                     "avg_return_pct": st.column_config.NumberColumn(f"avg return {horizon}d", format="%+.2f%%"),
                     "se_pct": st.column_config.NumberColumn("std error", format="%.2f"),
                 })
    st.caption(f"Scored like the Track record: the first price you could have traded after logging a trade (or after "
               f"the app first ranked an idea), slippage both ways, the return {horizon} trading days later. Your own "
               f"picks are trades the app didn't rank in its top 3 in the {your_edge.MATCH_DAYS} days before you logged "
               "them. Watching entries don't count.")


def attention_section(path, items: list, *, key: str = "journal") -> None:
    """🔔 Needs attention: what happened to your trades, each with a one-click close where the plan ended."""
    if not items:
        return
    st.subheader("🔔 Needs attention")
    for item in items:
        line = f"**{item.ticker}** {item.side} (entry {item.entry:g}): {item.text}"
        if item.kind in ("stop", "target") and item.exit_px is not None:
            text, button = st.columns([5, 1], vertical_alignment="center")
            text.warning(line)
            label = f"Close at {item.exit_px:g}"
            if button.button(label, key=f"{key}_close_{item.trade_id}", width="stretch",
                             help=f"Marks the trade closed at {item.exit_px:g}, where the replay says the "
                                  f"{'stop' if item.kind == 'stop' else 'target'} filled. Change the exit price "
                                  "under Update an entry if your fill was different."):
                edge_store.update_trade(path, item.trade_id, status="closed", exit_price=item.exit_px)
                st.rerun()
        elif item.kind == "short":
            st.error(line)
        else:
            st.warning(line)


if __name__ == "__main__":
    main()
