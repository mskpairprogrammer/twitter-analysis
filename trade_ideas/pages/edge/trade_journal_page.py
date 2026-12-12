"""Trade journal: real order-flow trades (stocks and options) with context, screenshots and your labels."""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

from trade_ideas.core import analytics
from trade_ideas.core import market_data
from trade_ideas.core import settings
from trade_ideas.edge import flow_journal
from trade_ideas.pages.edge import _common

LABEL_HELP = (
    "Was this a clean example of your setup? **textbook** = exactly the pattern, **partial** = some of it, "
    "**not my setup** = you took it for another reason. The pattern model learns from these labels."
)
OUTCOME_ICONS = {
    flow_journal.TARGET_FIRST: "✅ target first", flow_journal.BROKE_FIRST: "❌ broke first",
    flow_journal.NEITHER: "➖ neither by close", flow_journal.UNCLEAR: "❔ both in one bar",
    flow_journal.PENDING: "⏳ pending", flow_journal.NO_LEVELS: "… needs levels", flow_journal.NO_DATA: "… no bar data",
}
TAKEN, PASSED = "Took the trade", "Passed (watched only)"
TARGET2_HELP = ("A further level the move could reach, such as the next higher-timeframe supply zone above "
                "resistance (below support for bearish trades). The outcome check records whether it was reached "
                "before support broke or the close.")


def _contract(row) -> str:
    if row["instrument"] == "stock":
        return f"{row['action']} {row['quantity']:g} {row['ticker']} shares"
    return f"{row['action']} {row['quantity']:g} {row['ticker']} {row['strike']:g} {row['instrument']} exp {row['expiry']}"


def _num(value) -> float | None:
    return None if value is None or pd.isna(value) else float(value)


def main() -> None:
    path = _common.page_setup("Trade journal", "📒")
    tz_name = settings.display_timezone()
    st.title("📒 Trade journal")
    st.markdown(
        "Log your **real** trades, and setups you **passed** on, with the order-flow context at entry: support "
        "and its resting size, resistance, CVD and its trend, book imbalance, plus a chart screenshot. Each "
        "entry is checked against 5-minute bars: **did price reach the target level before breaking the "
        "invalidation level?** The labelled rows become training data for a pattern model (**⬇️ Export CSV**)."
    )
    raw = flow_journal.trades(path)
    pending = flow_journal.unsettled_tickers(raw)
    bars = market_data.load_intraday(path, pending) if pending else pd.DataFrame(columns=market_data.INTRADAY_COLUMNS)
    if pending and flow_journal.settle(path, bars):
        raw = flow_journal.trades(path)
    evaluated = flow_journal.evaluate(raw, bars)
    stats = flow_journal.summary(evaluated)

    if not evaluated.empty:
        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("Trades", stats["trades"], help=f"{stats['open']} still open")
        m2.metric("Passed", stats["passed"], help="Setups you watched but didn't trade: the negative examples")
        m3.metric("Closed", stats["closed"])
        m4.metric("Win rate", f"{stats['win_rate']:.0%}" if stats["win_rate"] is not None else "n/a")
        m5.metric("Total P&L", f"${stats['total_pnl']:,.2f}")
        m6.metric("Textbook win rate",
                  f"{stats['textbook_win_rate']:.0%}" if stats["textbook_win_rate"] is not None else "n/a",
                  help=f"Closed trades you labelled textbook: {stats['textbook_closed']}. Compare with the overall "
                       "win rate to see whether the clean version of your setup is the one that pays.")
        _table(evaluated, tz_name)
        b1, b2, _ = st.columns([1, 1, 3])
        b1.download_button("⬇️ Export CSV", flow_journal.export_csv(evaluated), "trade_journal.csv", "text/csv",
                           key="tj_export", width="stretch")
        if b2.button("🔄 Check outcomes", key="tj_settle", width="stretch", disabled=not pending,
                     help="Download recent 5-minute bars and settle entries that don't have a final outcome yet. "
                          "Yahoo keeps about 60 days of 5-minute bars, so check within that window."):
            with st.spinner("Downloading 5-minute bars…"):
                result = market_data.refresh_intraday(path, pending)
                settled = flow_journal.settle(path, market_data.load_intraday(path, pending))
            st.session_state["tj_settle_msg"] = (settled, result["failed"])
            st.rerun()
        if "tj_settle_msg" in st.session_state:
            settled, failed = st.session_state.pop("tj_settle_msg")
            st.caption(f"Settled {settled} entr{'y' if settled == 1 else 'ies'}."
                       + (f" Couldn't download: {', '.join(f'{k} ({v})' for k, v in failed.items())}" if failed else ""))
        _outcomes_section(evaluated)
        _review_section(path, evaluated)
    else:
        st.info("No trades yet. Add your first one below.")

    _add_section(path, tz_name)


def _table(evaluated: pd.DataFrame, tz_name: str) -> None:
    view = analytics.format_timestamps(evaluated, ["opened_at", "closed_at"], tz_name)
    view = view.assign(
        contract=[_contract(r) for _, r in evaluated.iterrows()],
        pattern_outcome=evaluated["pattern_outcome"].map(lambda o: OUTCOME_ICONS.get(o, o)),
    )
    st.dataframe(
        view[["id", "opened_at", "result", "pattern_outcome", "contract", "entry_price", "exit_price", "pnl",
              "label", "setup", "bias", "underlying_entry", "support", "resistance", "risk", "room", "rr", "mfe_r",
              "mae_r", "run_r", "target2", "rr2", "target2_outcome", "support_size", "cvd", "cvd_trend", "book_pct", "strike_gap", "closed_at", "thesis", "lesson"]],
        hide_index=True, width="stretch",
        column_config={
            "pattern_outcome": st.column_config.TextColumn(
                "pattern", help="From 5-minute bars after entry, until the close: did price reach the target level "
                                "(resistance for bullish trades) before breaking the invalidation level (support)?"),
            "pnl": st.column_config.NumberColumn("P&L $", format="$%+.2f"),
            "entry_price": st.column_config.NumberColumn("entry", format="%.2f"),
            "exit_price": st.column_config.NumberColumn("exit", format="%.2f"),
            "risk": st.column_config.NumberColumn("risk $", format="%.2f",
                                                  help="Underlying at entry to where the invalidation level counts as broken "
                                                       f"(the level plus a {flow_journal.BREAK_TOLERANCE_PCT:g}% wick allowance)"),
            "room": st.column_config.NumberColumn("room $", format="%.2f",
                                                  help="Underlying at entry to the target level"),
            "rr": st.column_config.NumberColumn("reward:risk", format="%.1f"),
            "mfe_r": st.column_config.NumberColumn("best R", format="%+.2f",
                                                   help="Furthest favourable move, in units of risk"),
            "mae_r": st.column_config.NumberColumn("worst R", format="%+.2f",
                                                   help="Furthest adverse move, in units of risk"),
            "run_r": st.column_config.NumberColumn(
                "run R", format="%+.2f",
                help="How far the move really went: best move until support broke or the close, in units of risk. "
                     "Compare with reward:risk to see how much was left after your first target."),
            "target2": st.column_config.NumberColumn("target 2", format="%.2f",
                                                     help="Optional second, higher-timeframe target"),
            "rr2": st.column_config.NumberColumn("reward:risk 2", format="%.1f"),
            "target2_outcome": st.column_config.TextColumn("target 2 hit?"),
            "strike_gap": st.column_config.NumberColumn("above strike", format="%+.2f",
                                                        help="Underlying at entry minus the option strike"),
            "cvd": st.column_config.NumberColumn("CVD", format="%,.0f"),
            "book_pct": st.column_config.NumberColumn("book %", format="%+.0f"),
        },
    )


def _outcomes_section(evaluated: pd.DataFrame) -> None:
    st.subheader("🧪 Does the pattern work?")
    table = flow_journal.outcome_table(evaluated)
    if table.empty:
        st.caption("Shows once entries are settled as target first or broke first. Compare **taken** with "
                   "**passed** to see whether your judgement adds anything, and **textbook** with the other labels "
                   "to see whether the clean version is what works. Treat it as a hint until each group has 20+ entries.")
        return
    st.dataframe(
        table, hide_index=True, width="stretch",
        column_config={
            "hit_rate": st.column_config.NumberColumn("target first %", format="percent"),
            "avg_rr": st.column_config.NumberColumn("avg reward:risk", format="%.1f"),
            "avg_mfe_r": st.column_config.NumberColumn("avg best R", format="%+.2f"),
            "avg_run_r": st.column_config.NumberColumn("avg run R", format="%+.2f"),
            "target2_set": st.column_config.NumberColumn("with target 2"),
            "target2_rate": st.column_config.NumberColumn("target 2 reached %", format="percent"),
        },
    )


def _review_section(path, evaluated: pd.DataFrame) -> None:
    st.subheader("Review or close an entry")
    labels = [f"#{r['id']} {_contract(r)} ({r['status']})" for _, r in evaluated.iterrows()]
    pick = st.selectbox("Entry", labels, key="tj_pick")
    row = evaluated.iloc[labels.index(pick)]
    trade_id = int(row["id"])

    left, right = st.columns(2)
    for column, kind, title in ((left, "entry", "Entry chart"), (right, "exit", "Exit chart")):
        name = row[f"{kind}_shot"]
        file = flow_journal.screenshot_dir(path) / name if isinstance(name, str) and name else None
        column.caption(title)
        if file and file.exists():
            column.image(str(file), width="stretch")
        upload = column.file_uploader(f"Upload {kind} screenshot", type=["png", "jpg", "jpeg", "webp", "gif"],
                                      key=f"tj_{kind}_shot_{trade_id}")
        if upload is not None and column.button(f"Save {kind} screenshot", key=f"tj_save_{kind}_{trade_id}"):
            flow_journal.save_screenshot(path, trade_id, kind, upload.getvalue(), upload.name)
            st.rerun()

    if row["thesis"] or row["exit_plan"]:
        st.markdown(f"**Thesis:** {row['thesis'] or '—'}  \n**Exit plan:** {row['exit_plan'] or '—'}")

    with st.form(f"tj_close_{trade_id}"):
        c1, c2, c3 = st.columns(3)
        status = c1.selectbox("Status", flow_journal.STATUSES, index=flow_journal.STATUSES.index(row["status"]))
        entry_price = c2.number_input("Entry price / premium", min_value=0.0, value=_num(row["entry_price"]),
                                      format="%.2f", placeholder="fill in")
        exit_price = c3.number_input("Exit price (0 = expired worthless)", min_value=0.0,
                                     value=_num(row["exit_price"]), format="%.2f", placeholder="when closing")
        c4, c5, c6 = st.columns(3)
        underlying_exit = c4.number_input("Underlying at exit", min_value=0.0, value=_num(row["underlying_exit"]),
                                          format="%.2f", placeholder="optional")
        target2 = c6.number_input("Second target (higher-timeframe zone)", min_value=0.0, value=_num(row["target2"]),
                                  format="%.2f", placeholder="optional", help=TARGET2_HELP)
        current = row["label"] if row["label"] in flow_journal.LABELS else None
        label = c5.selectbox("Label", flow_journal.LABELS, index=flow_journal.LABELS.index(current) if current else None,
                             placeholder="choose", help=LABEL_HELP)
        lesson = st.text_area("What happened / lesson", value=row["lesson"] or "")
        if st.form_submit_button("Save"):
            if status == "closed" and exit_price is None:
                st.error("Enter an exit price to close the trade (0 if it expired worthless).")
            else:
                try:
                    flow_journal.update_trade(path, trade_id, status=status, entry_price=entry_price,
                                              exit_price=exit_price, underlying_exit=underlying_exit, label=label,
                                              lesson=lesson.strip() or None, target2=target2 or None)
                except ValueError as error:
                    st.error(str(error))
                else:
                    st.rerun()
    if st.button("Delete this entry", key=f"tj_delete_{trade_id}"):
        flow_journal.delete_trade(path, trade_id)
        st.rerun()


def _add_section(path, tz_name: str) -> None:
    now = datetime.now(ZoneInfo(tz_name))
    with st.expander("➕ Add a trade or a passed setup", expanded=False):
        with st.form("tj_add", clear_on_submit=True):
            taken = st.radio("Did you trade it?", [TAKEN, PASSED], horizontal=True,
                             help="Log setups you passed on too, with the trade you would have made. Without them a "
                                  "model can't learn what separates your setup from a lookalike that fails.")
            a, b, c, d = st.columns(4)
            ticker = a.text_input("Ticker")
            instrument = b.selectbox("Instrument", flow_journal.INSTRUMENTS, index=2)
            action = c.selectbox("Buy / sell", flow_journal.ACTIONS, index=1)
            quantity = d.number_input("Quantity (contracts or shares)", min_value=1.0, value=1.0, step=1.0)
            e, f, g, h = st.columns(4)
            strike = e.number_input("Strike (options)", min_value=0.0, value=None, format="%.2f")
            expiry = f.date_input("Expiry (options)", value=now.date())
            entry_price = g.number_input("Entry price / premium", min_value=0.0, value=None, format="%.2f",
                                         help="Optional for passed setups")
            underlying = h.number_input("Underlying at entry", min_value=0.0, value=None, format="%.2f")
            i, j = st.columns(2)
            opened_date = i.date_input("Entry date", value=now.date())
            opened_time = j.time_input("Entry time", value=now.time().replace(second=0, microsecond=0), step=60)

            st.markdown("**Order-flow context at entry** (support and resistance are needed for the outcome check)")
            k, l, m = st.columns(3)
            setup = k.text_input("Setup", value=flow_journal.DEFAULT_SETUP)
            support = l.number_input("Support level", min_value=0.0, value=None, format="%.2f")
            support_size = m.number_input("Resting size at support", min_value=0.0, value=None, format="%.0f",
                                          help="Bookmap COB at that level, e.g. 73239")
            n, n2, o, p, q = st.columns(5)
            resistance = n.number_input("Resistance level", min_value=0.0, value=None, format="%.2f")
            target2 = n2.number_input("Second target (optional)", min_value=0.0, value=None, format="%.2f",
                                      help=TARGET2_HELP)
            cvd = o.number_input("CVD", value=None, format="%.0f", help="e.g. -5185988")
            cvd_trend = p.selectbox("CVD trend", flow_journal.CVD_TRENDS, index=0)
            book_pct = q.number_input("Book imbalance %", value=None, format="%.0f", help="Bookmap 'Book' reading")
            thesis = st.text_area("Thesis", placeholder="Why this trade, what you saw (or why you passed)")
            exit_plan = st.text_area("Exit plan", placeholder="Where you're wrong, where you take profit")
            shot = st.file_uploader("Entry screenshot", type=["png", "jpg", "jpeg", "webp", "gif"])
            if st.form_submit_button("Add"):
                try:
                    opened = datetime.combine(opened_date, opened_time, ZoneInfo(tz_name))
                    trade_id = flow_journal.add_trade(
                        path, ticker=ticker, instrument=instrument, action=action, quantity=quantity,
                        opened_at=opened, status="passed" if taken == PASSED else "open",
                        entry_price=entry_price, strike=strike,
                        expiry=expiry.isoformat() if instrument != "stock" else None,
                        underlying_entry=underlying, setup=setup, support=support, support_size=support_size,
                        resistance=resistance, target2=target2, cvd=cvd, cvd_trend=cvd_trend, book_pct=book_pct,
                        thesis=thesis, exit_plan=exit_plan,
                    )
                    if shot is not None:
                        flow_journal.save_screenshot(path, trade_id, "entry", shot.getvalue(), shot.name)
                except ValueError as error:
                    st.error(str(error))
                else:
                    st.rerun()


main()
