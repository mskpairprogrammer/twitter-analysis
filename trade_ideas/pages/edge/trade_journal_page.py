"""Journal: paper trades (setups you track, from Setups or by hand) and real order-flow trades (stocks and options)
with context, screenshots and your labels, as two views of one page."""

from __future__ import annotations

from pathlib import Path

from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

from trade_ideas.core import analytics
from trade_ideas.core import schwab_client
from trade_ideas.core import market_data
from trade_ideas.core import settings
from trade_ideas.edge import flow_journal
from trade_ideas.edge import pullback
from trade_ideas.edge import gamma
from trade_ideas.edge import schwab_import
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


CHECKLIST_HELP = {
    "gamma_regime": "Positive gamma (price above the flip): dealers trade against moves, so expect rotation and "
                    "failed breakouts. Negative (below the flip): moves can extend. Optional, e.g. from Moomoo.",
    "location": "Where entry sat against the value area (most-traded zone) of the range or impulse. Longs belong "
                "in discount, shorts in premium.",
    "fib_pocket": "Was entry inside the 0.705-0.886 retracement pocket of the swing? A close beyond 0.886 kills "
                  "the idea.",
    "confirmation": "Double failure: the other side pushed into the zone, got absorbed, and failed a second time "
                    "(the trigger). Single failure: absorbed once. None: entered on the level alone.",
    "notes": "Anything else on your mind: how you felt, what you'd do differently, what to watch next time.",
}


def _choice(column, label: str, options: tuple[str, ...], current, key: str | None = None, help_text: str = ""):
    value = current if current in options else None
    return column.selectbox(label, options, index=options.index(value) if value else None, placeholder="—",
                            key=key, help=help_text)


def _checklist_inputs(row=None, key: str = "") -> dict:
    """The four-step checklist widgets (inside a form); returns the values to save."""
    get = (lambda name: row[name] if row is not None and name in row and not pd.isna(row[name]) else None)
    k = (lambda suffix: f"{key}_{suffix}" if key else None)
    st.markdown("**Checklist** (environment → location → confirmation; all optional)")
    a, b, c, d = st.columns(4)
    values = {
        "gamma_regime": _choice(a, "Gamma regime", flow_journal.GAMMA_REGIMES, get("gamma_regime"),
                                k("gamma"), CHECKLIST_HELP["gamma_regime"]),
        "call_wall": b.number_input("Call wall", min_value=0.0, value=get("call_wall"), format="%.2f",
                                    key=k("cw"), placeholder="optional"),
        "put_wall": c.number_input("Put wall", min_value=0.0, value=get("put_wall"), format="%.2f",
                                   key=k("pw"), placeholder="optional"),
        "gamma_flip": d.number_input("Gamma flip", min_value=0.0, value=get("gamma_flip"), format="%.2f",
                                     key=k("flip"), placeholder="optional"),
    }
    e, f, g = st.columns(3)
    values["location"] = _choice(e, "Location", flow_journal.LOCATIONS, get("location"), k("loc"),
                                 CHECKLIST_HELP["location"])
    values["fib_pocket"] = _choice(f, "In the 0.705-0.886 pocket?", flow_journal.FIB_POCKET, get("fib_pocket"),
                                   k("fib"), CHECKLIST_HELP["fib_pocket"])
    values["confirmation"] = _choice(g, "Confirmation", flow_journal.CONFIRMATIONS, get("confirmation"),
                                     k("conf"), CHECKLIST_HELP["confirmation"])
    return values


def _contract(row) -> str:
    if row["instrument"] == "stock":
        return f"{row['action']} {row['quantity']:g} {row['ticker']} shares"
    return f"{row['action']} {row['quantity']:g} {row['ticker']} {row['strike']:g} {row['instrument']} exp {row['expiry']}"


def _num(value) -> float | None:
    return None if value is None or pd.isna(value) else float(value)


def main() -> None:
    from trade_ideas.pages.edge import journal_page
    from trade_ideas.ui import views

    path = _common.page_setup("Journal", "📒")
    st.title("📒 Journal")
    views.show({PAPER: lambda: journal_page.render(path), REAL: lambda: real_trades(path)}, key=VIEW_KEY)


PAPER, REAL, VIEW_KEY = "Paper trades", "Real trades", "journal_view"


def real_trades(path) -> None:
    """Real order-flow trades, shown as the Journal page's **Real trades** view."""
    tz_name = settings.display_timezone()
    st.markdown(
        "Log your **real** trades, and setups you **passed** on, with the order-flow context at entry: support "
        "and its resting size, resistance, CVD and its trend, book imbalance, plus a chart screenshot. Each "
        "entry is checked against 5-minute bars: **did price reach the target level before breaking the "
        "invalidation level?** The labelled rows become training data for a pattern model (**⬇️ Export CSV**)."
    )
    _schwab_section(path)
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
        _winners_section(evaluated)
        _outcomes_section(evaluated)
        _review_section(path, evaluated)
    else:
        st.info("No trades yet. Add your first one below.")

    _add_section(path, tz_name)
    _screenshots_section(path)


def _screenshots_section(path) -> None:
    """📸 Your screenshots and trading style: the folder the app reads, what it learned, and buttons to update it."""
    from trade_ideas.core import local_prefs
    from trade_ideas.edge import screenshot_study
    from trade_ideas.edge import style_model
    from trade_ideas.ui import bg_ui

    folder = style_model.saved_folder(path)
    model = style_model.latest(path)
    title = ("📸 Your screenshots and trading style"
             + (f" (model from {model['trained_at'][:10]})" if model
                else " (no model yet)" if folder else " (not set up yet)"))
    with st.expander(title, expanded=False):
        st.caption("The app reads your trading screenshots with the local vision model (nothing leaves this PC), "
                   "pairs the broker order screens into trades, and learns what the stocks you look at have in "
                   "common. That style model scores ideas on Setups (the my style column) and sends style alerts. "
                   "Refresh all and the scheduled pipeline read new screenshots and retrain by themselves once a "
                   "folder is set.")
        where = st.text_input("Screenshot folder", value=str(folder or ""), key="tj_shots_folder",
                              placeholder=r"C:\Users\you\Pictures\trading",
                              help="Kept in the local database on this PC, never in config.toml (the repository "
                                   "is public).")
        f1, f2, f3, _ = st.columns([1, 1, 1, 2])
        if f1.button("Save folder", key="tj_shots_save", width="stretch"):
            chosen = where.strip().strip('"')
            if chosen and not Path(chosen).is_dir():
                st.error(f"That folder isn't there: {chosen}")
            else:
                local_prefs.put(path, local_prefs.SCREENSHOT_FOLDER, chosen)
                st.rerun()
        running = bg_ui.running(path, "style_refresh")
        if f2.button("📸 Read new screenshots", key="tj_shots_read", width="stretch", disabled=running or not folder,
                     help=f"Reads up to {int(settings.style()['read_per_refresh'])} screenshots not read yet "
                          "(about 10 seconds each), then retrains the style model."):
            bg_ui.start(path, "style_refresh")
        if f3.button("🧠 Retrain only", key="tj_shots_train", width="stretch", disabled=running or not folder,
                     help="Retrains the style model on the screenshots already read, without reading new ones."):
            bg_ui.start(path, "style_refresh", {"limit": 0})
        bg_ui.show(path, "style_refresh", "Reading screenshots and retraining your style model…")
        if not folder:
            return
        try:
            done = screenshot_study.status(path)
            waiting = len(screenshot_study.pending(path, folder)) if folder.is_dir() else 0
        except Exception as error:  # noqa: BLE001 - the section must never break the page
            st.caption(f"Screenshot status unavailable ({error}).")
            return
        st.caption(f"{done['read']} screenshots read ({done['orders']} order screens, {done['charts']} charts)"
                   + (f", {done['failed']} failed" if done["failed"] else "") + f", {waiting} not read yet.")
        if model:
            metrics = model["metrics"]
            st.markdown(f"**Your style model** ({model['positives']} ticker-days you looked at; held-back AUC "
                        f"{metrics.get('auc', 0):.2f}, top pick right {metrics.get('top_pick_hit_rate', 0):.0%} of "
                        f"days vs {metrics.get('chance', 0):.0%} by chance). Before you looked, your stocks were:")
            st.markdown("\n".join(f"- {line}" for line in style_model.describe(model["params"])))
        try:
            record = screenshot_study.record(screenshot_study.trades(screenshot_study.fills(path)))
        except Exception:  # noqa: BLE001 - the record is extra
            record = {}
        if record.get("paired"):
            st.markdown(f"**Trades paired from your order screens:** {record['paired']} closed, "
                        f"{record['win_rate']:.0f}% winners, average {record['avg_ret_pct']:+.2f}%.")
            st.caption(record["note"])
            tabs = st.tabs(["By symbol", "By side", "By time of day", "By hold"])
            for tab, key in zip(tabs, ("by_symbol", "by_direction", "by_time", "by_hold")):
                with tab:
                    st.dataframe(record[key], width="stretch")


def _schwab_section(path) -> None:
    """Sign in to Schwab (read-only), import fills, and refresh today's gamma levels."""
    state = schwab_client.status()
    label = ("🔗 Schwab: " + (f"signed in, {state['days_left']:g} days left" if state["signed_in"] else
             "sign-in needed" if state["configured"] else "not set up"))
    with st.expander(label, expanded=state["configured"] and not state["signed_in"]):
        if note := st.session_state.pop("tj_schwab_msg", None):
            getattr(st, note[0])(note[1])
        if not state["configured"]:
            st.markdown(
                "Read-only: imports your fills and reads option chains for gamma levels; it never places orders.\n"
                "1. Create an app at [developer.schwab.com](https://developer.schwab.com) with the **Accounts and "
                "Trading Production** and **Market Data Production** APIs and the callback URL `https://127.0.0.1`.\n"
                "2. Once it's approved, add `SCHWAB_APP_KEY` and `SCHWAB_APP_SECRET` to `.env` and restart the app.")
            return
        if not state["signed_in"]:
            st.markdown("1. Open Schwab, log in and approve. 2. The browser then lands on an address that doesn't "
                        "load (`https://127.0.0.1/?code=...`): copy the whole address and paste it below. "
                        "The sign-in lasts 7 days.")
            st.link_button("Open Schwab sign-in", schwab_client.sign_in_url())
            pasted = st.text_input("Address you landed on", key="tj_schwab_code", type="password")
            if st.button("Finish sign-in", key="tj_schwab_finish", disabled=not pasted):
                try:
                    schwab_client.finish_sign_in(pasted)
                    st.session_state["tj_schwab_msg"] = ("success", "Signed in to Schwab.")
                except schwab_client.SchwabError as error:
                    st.session_state["tj_schwab_msg"] = ("error", str(error))
                st.rerun()
            return
        cfg = settings.schwab()
        a, b, _ = st.columns([1, 1, 2])
        if a.button(f"⬇️ Import trades (last {cfg['import_days']} days)", key="tj_schwab_import", width="stretch"):
            try:
                counts = schwab_import.run(path)
                st.session_state["tj_schwab_msg"] = (
                    "success", f"{counts['added']} added, {counts['matched']} matched to entries you typed, "
                               f"{counts['closed']} closed, {counts['unchanged']} already imported"
                               + (f", {counts['unmatched_closes']} closes without an open entry"
                                  if counts["unmatched_closes"] else "") + ".")
            except schwab_client.SchwabError as error:
                st.session_state["tj_schwab_msg"] = ("error", str(error))
            st.rerun()
        if b.button("📐 Refresh gamma levels", key="tj_schwab_gamma", width="stretch",
                    help="Re-read today's option chains. Open interest only updates overnight, so once a day is enough."):
            try:
                results = gamma.snapshot(path, cfg["gex_symbols"], force=True)
                failed = {s: v for s, v in results.items() if isinstance(v, str)}
                st.session_state["tj_schwab_msg"] = (
                    "warning" if failed else "success",
                    f"Gamma levels saved for {len(results) - len(failed)} symbols."
                    + (f" Failed: {', '.join(f'{s} ({v})' for s, v in failed.items())}" if failed else ""))
            except schwab_client.SchwabError as error:
                st.session_state["tj_schwab_msg"] = ("error", str(error))
            st.rerun()
        levels = gamma.today(path, cfg["gex_symbols"])
        if levels:
            st.caption("Today's gamma levels (estimated from open interest; context, not signals). New entries for "
                       "these tickers get them filled in when you leave the gamma fields blank.")
            st.dataframe(pd.DataFrame(levels)[["symbol", "spot", "regime", "flip", "call_wall", "put_wall", "at"]],
                         hide_index=True, width="stretch")
        else:
            st.caption("No gamma levels for today yet: the pipeline takes them once a day, or click Refresh.")


def _table(evaluated: pd.DataFrame, tz_name: str) -> None:
    view = analytics.format_timestamps(evaluated, ["opened_at", "closed_at"], tz_name)
    view = view.assign(
        contract=[_contract(r) for _, r in evaluated.iterrows()],
        pattern_outcome=evaluated["pattern_outcome"].map(lambda o: OUTCOME_ICONS.get(o, o)),
    )
    st.dataframe(
        view[["id", "opened_at", "result", "pattern_outcome", "contract", "entry_price", "exit_price", "pnl",
              "label", "setup", "bias", "underlying_entry", "support", "resistance", "risk", "room", "rr", "mfe_r",
              "mae_r", "run_r", "target2", "rr2", "target2_outcome", "minutes_after_open", "trade_of_day",
              "losses_before", "gamma_regime", "location", "fib_pocket", "confirmation", "support_size", "cvd",
              "cvd_trend", "book_pct", "strike_gap", "closed_at", "thesis", "lesson", "notes"]],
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
            "minutes_after_open": st.column_config.NumberColumn(
                "min after open", format="%d", help="Minutes after 9:30 New York (negative = pre-market)"),
            "trade_of_day": st.column_config.NumberColumn("# today", format="%d", help="Your nth trade that day"),
            "losses_before": st.column_config.NumberColumn(
                "losses before", format="%d", help="Losing trades in a row just before this one, same day"),
            "gamma_regime": "gamma", "fib_pocket": "fib pocket",
        },
    )


def _winners_section(evaluated: pd.DataFrame) -> None:
    """Which checklist steps your winning trades had, next to your losing ones."""
    table = flow_journal.steps_by_result(evaluated)
    st.subheader("🏆 Which steps your winners had")
    if table.empty:
        st.caption("Shows once closed trades have checklist steps filled in (by you, or from the bars and gamma "
                   "levels when you leave them blank).")
        return
    st.caption("Each row is one checklist step, counted over closed trades where it was filled in. A step that shows "
               "up far more often in winners than in losers is one your trades depend on. Treat it as a hint until "
               "each row has 20+ trades.")
    st.dataframe(table, hide_index=True, width="stretch",
                 column_config={"in_winners": st.column_config.NumberColumn("in winners", format="percent"),
                                "in_losers": st.column_config.NumberColumn("in losers", format="percent"),
                                "win_rate_with": st.column_config.NumberColumn("win rate with it", format="percent"),
                                "win_rate_without": st.column_config.NumberColumn("win rate without", format="percent")})


def _outcomes_section(evaluated: pd.DataFrame) -> None:
    st.subheader("🧪 Does the pattern work?")
    table = flow_journal.outcome_table(evaluated)
    if table.empty:
        st.caption("Shows once entries are settled as target first or broke first. Compare **taken** with "
                   "**passed** to see whether your judgement adds anything, and **textbook** with the other labels "
                   "to see whether the clean version is what works. The checklist rows (gamma, location, fib pocket, "
                   "confirmation, time after the open, losses before) show which conditions matter for you. Treat "
                   "it as a hint until each group has 20+ entries.")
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
    context = [f"{_num(row['minutes_after_open']):+.0f} min after the open" if _num(row["minutes_after_open"]) is not None else None,
               f"trade #{int(row['trade_of_day'])} of the day" if _num(row["trade_of_day"]) is not None else None,
               f"{int(row['losses_before'])} loss(es) in a row before it" if _num(row["losses_before"]) else None]
    if any(context):
        st.caption(" · ".join(c for c in context if c))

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
        checklist = _checklist_inputs(row, key=f"tj_ck_{trade_id}")
        notes = st.text_area("Notes", value=row["notes"] if isinstance(row["notes"], str) else "",
                             help=CHECKLIST_HELP["notes"], placeholder="Your own thoughts")
        if st.form_submit_button("Save"):
            if status == "closed" and exit_price is None:
                st.error("Enter an exit price to close the trade (0 if it expired worthless).")
            else:
                try:
                    flow_journal.update_trade(path, trade_id, status=status, entry_price=entry_price,
                                              exit_price=exit_price, underlying_exit=underlying_exit, label=label,
                                              lesson=lesson.strip() or None, target2=target2 or None,
                                              notes=notes.strip() or None,
                                              **{k: (v or None) for k, v in checklist.items()})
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
            checklist = _checklist_inputs()
            st.caption("Left blank, location, pocket and confirmation are filled from the daily bars before the trade "
                       "day (the pullback check on Setups), and the gamma fields from that day's gamma levels.")
            notes = st.text_area("Notes", placeholder="Your own thoughts", help=CHECKLIST_HELP["notes"])
            shot = st.file_uploader("Entry screenshot", type=["png", "jpg", "jpeg", "webp", "gif"])
            if st.form_submit_button("Add"):
                try:
                    opened = datetime.combine(opened_date, opened_time, ZoneInfo(tz_name))
                    day = opened.astimezone(ZoneInfo("America/New_York")).date().isoformat()
                    if ticker and not any(checklist[k] for k in ("gamma_regime", "call_wall", "put_wall", "gamma_flip")):
                        checklist.update(gamma.journal_fields(path, ticker.strip().upper(), day))
                    if ticker and not any(checklist[k] for k in ("location", "fib_pocket", "confirmation")):
                        side = "long" if flow_journal.bias(instrument, action) == "bullish" else "short"
                        checklist.update(pullback.journal_fields(path, ticker.strip().upper(), side, day))
                    trade_id = flow_journal.add_trade(
                        path, ticker=ticker, instrument=instrument, action=action, quantity=quantity,
                        opened_at=opened, status="passed" if taken == PASSED else "open",
                        entry_price=entry_price, strike=strike,
                        expiry=expiry.isoformat() if instrument != "stock" else None,
                        underlying_entry=underlying, setup=setup, support=support, support_size=support_size,
                        resistance=resistance, target2=target2, cvd=cvd, cvd_trend=cvd_trend, book_pct=book_pct,
                        thesis=thesis, exit_plan=exit_plan, notes=notes, **checklist,
                    )
                    if shot is not None:
                        flow_journal.save_screenshot(path, trade_id, "entry", shot.getvalue(), shot.name)
                except ValueError as error:
                    st.error(str(error))
                else:
                    st.rerun()


if __name__ == "__main__":
    main()
