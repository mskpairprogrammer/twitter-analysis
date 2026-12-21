"""TradingView buttons on the existing pages: Settings > Connections (sign in, the on/off switch, today's calls),
Market brief (send Today's plan to a watchlist, set alerts), Journal (alerts for your trades) and Setups (one
ticker's rating and news). Nothing here calls TradingView until you press a button, and each button says how many
calls it can use. See trade_ideas/core/tradingview_mcp.py."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from trade_ideas.core import tradingview_mcp as tv

WHEN = {"cross": "crosses", "cross_up": "rises through", "cross_down": "falls through"}
KIND = {"entry": "🎯 entry", "stop": "🛑 stop", "target": "🏁 target"}


def enabled(path: Path) -> bool:
    try:
        return tv.is_enabled(path)
    except Exception:  # noqa: BLE001 - a page must never break on this switch
        return False


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" + ("" if n == 1 else "s")


def calls_line(path: Path) -> str:
    used = tv.calls_today(path)
    limit = tv.daily_limit()
    return (f"{_plural(used, 'TradingView call')} by this app today" + (f" of your {limit}" if limit else "")
            + " (calls from Claude or other apps count too).")


def show_error(error: Exception) -> None:
    if isinstance(error, tv.DailyLimitError):
        st.error(str(error))
    elif isinstance(error, (tv.NotConnectedError, tv.DisabledError)):
        st.warning(str(error))
    else:
        st.error(str(error))


def _budget(path: Path, needed: int) -> None:
    if note := tv.budget_note(path, needed):
        st.warning(note)


# ---------------------------------------------------------------- Settings > Connections


def connection_section(path: Path) -> None:
    cfg = tv.config()
    st.caption("Buttons that use **your own TradingView account** through TradingView's MCP server: send Today's plan "
               "to a watchlist, set price alerts at entries, stops and targets, and read one ticker's technical "
               "rating or news. Every call is a button press (never Refresh all, the schedule or alert emails), and "
               "the app never places orders, paper or real.")
    st.markdown(f"**Server:** `{cfg['url']}`")
    connected = tv.is_connected()
    if connected:
        st.success("Signed in to TradingView.")
    else:
        st.info("Not signed in yet. The buttons stay off until you sign in.")
    on = tv.is_enabled(path)
    wanted = st.toggle("Show the TradingView buttons on Market brief, Setups and Journal", value=on,
                       disabled=not connected, key="tv_enabled_toggle",
                       help="Off hides every TradingView button and blocks every call. Signing in turns it on.")
    if connected and wanted != on:
        tv.set_enabled(path, wanted)
        st.rerun()
    st.caption(calls_line(path)
               + f" Set `daily_limit` under `[tradingview_mcp]` in config.toml to your plan's number (Premium 50, "
                 "Ultimate 500).")
    left, right, _ = st.columns([1.3, 1, 2])
    if left.button("Sign in to TradingView" if not connected else "Sign in again", type="primary", key="tv_login",
                   help="A browser tab opens asking you to approve the app with your TradingView account. "
                        "Uses no TradingView calls."):
        with st.spinner("Waiting for you to approve the sign-in in your browser (up to 5 minutes)…"):
            try:
                found = tv.login(path)
            except tv.TradingViewError as error:
                show_error(error)
            else:
                st.session_state["tv_flash"] = (f"Connected to TradingView ({found} of the app's {len(tv.TOOLS)} "
                                                "tools offered). The buttons are on.")
                st.rerun()
    if connected and right.button("Disconnect", key="tv_logout", help="Delete the saved sign-in from this computer"):
        tv.disconnect(path)
        st.rerun()
    if note := st.session_state.pop("tv_flash", None):
        st.success(note)
    st.caption(f"The sign-in is saved to `{cfg['token_file']}` (git-ignored; encrypted with Windows DPAPI) and renews "
               "by itself. From a terminal: `python -m trade_ideas.core.tradingview_mcp login`. TradingView's MCP "
               "terms: personal use only, no bots or automated trading.")


# ---------------------------------------------------------------- Market brief: Today's plan


def _trade_rows(trades: pd.DataFrame | None) -> list[dict]:
    if trades is None or trades.empty:
        return []
    live = trades[trades["status"].isin(["open", "watching"])]
    return [{"ticker": r.ticker, "side": r.side, "entry": r.entry, "stop": r.stop, "target": r.target,
             "filled": r.status == "open"} for r in live.itertuples(index=False)]


def plan_panel(path: Path, plan: list[dict], trades: pd.DataFrame | None) -> None:
    """📤 Send to TradingView, under Today's plan: the watchlist and the alerts for the plan (and your trades)."""
    if not enabled(path) or (not plan and (trades is None or trades.empty)):
        return
    with st.expander("📤 Send to TradingView"):
        mine = _trade_rows(trades)
        include = st.checkbox("Include your open and watching trades", value=True, key="tv_plan_trades",
                              disabled=not mine)
        rows = plan + (mine if include else [])
        tickers = list(dict.fromkeys(str(r["ticker"]).upper() for r in rows if r.get("ticker")))
        st.markdown("**Watchlist**")
        name = st.text_input("Watchlist name", value=tv.config()["watchlist_name"], key="tv_watchlist_name")
        prune = st.checkbox("Also remove symbols on that watchlist that aren't in this list", value=False,
                            key="tv_watchlist_prune")
        needed = tv.watchlist_calls(path, tickers, prune=prune)
        st.caption(f"{', '.join(tickers) or 'Nothing to send'} · uses up to {_plural(needed, 'call')} "
                   "(finding each new ticker's exchange once, then the watchlist).")
        _budget(path, needed)
        if st.button(f"Send {_plural(len(tickers), 'ticker')} to “{name}”", key="tv_send_watchlist",
                     disabled=not tickers or not name.strip()):
            with st.spinner("Sending to TradingView…"):
                try:
                    result = tv.sync_watchlist(path, tickers, name.strip(), prune=prune)
                except tv.TradingViewError as error:
                    show_error(error)
                else:
                    st.session_state["tv_watchlist_result"] = result
                    st.rerun()
        if result := st.session_state.pop("tv_watchlist_result", None):
            _watchlist_result(result)
        st.divider()
        st.markdown("**Price alerts**")
        levels = [lv for r in rows for lv in tv.trade_levels(r["ticker"], r["side"], r["entry"], r["stop"],
                                                             r["target"], filled=bool(r.get("filled")))]
        alerts_panel(path, levels, key="brief")


def _watchlist_result(result: dict) -> None:
    parts = [("Made" if result.get("created") else "Updated") + f" “{result['name']}”"]
    if result.get("added"):
        parts.append(f"added {', '.join(result['added'])}")
    if result.get("removed"):
        parts.append(f"removed {', '.join(result['removed'])}")
    if not result.get("added") and not result.get("removed") and not result.get("created"):
        parts.append("everything was already on it")
    st.success("; ".join(parts) + f" ({_plural(int(result.get('calls') or 0), 'call')}).")
    if result.get("missing"):
        st.warning(f"TradingView couldn't find {', '.join(result['missing'])}, so they weren't added.")


# ---------------------------------------------------------------- alerts (Market brief and Journal)


def alerts_panel(path: Path, levels: list[tv.Level], *, key: str) -> None:
    """The alerts a press would set, ticked by default, then one button to create them: the table is the confirm
    step, showing each alert's ticker, level, price and what happens to any alert the app set before."""
    if not levels:
        st.caption("No entries, stops or targets to set alerts at.")
        return
    actions = tv.alert_actions(path, levels)
    table = pd.DataFrame([{
        "set": a["calls"] > 0,
        "ticker": a["level"].ticker,
        "side": a["level"].side,
        "alert": KIND[a["level"].kind],
        "price": a["level"].price,
        "fires when price": WHEN[a["level"].condition],
        "what happens": a["action"],
    } for a in actions])
    edited = st.data_editor(
        table, hide_index=True, width="stretch", key=f"tv_alerts_{key}",
        disabled=[c for c in table.columns if c != "set"],
        column_config={
            "set": st.column_config.CheckboxColumn("set", help="Untick an alert you don't want."),
            "price": st.column_config.NumberColumn(format="%.2f"),
            "what happens": st.column_config.TextColumn(
                help="create = a new alert. move = the app deletes the alert it set before at the old price and "
                     "creates one at the new price (TradingView can't change an alert's price). already set = nothing "
                     "to do."),
        },
    )
    chosen = [a for a, keep in zip(actions, edited["set"]) if keep and a["calls"] > 0]
    needed = tv.alert_calls(path, chosen)
    cfg = tv.config()
    st.caption(f"Each alert fires once, notifies you in the TradingView app"
               + (" and by email" if cfg["alert_email"] else "")
               + f", and expires after {cfg['alert_days']} days. Uses up to {_plural(needed, 'call')}.")
    _budget(path, needed)
    if st.button(f"Create {_plural(len(chosen), 'alert')} in TradingView", key=f"tv_create_{key}", type="primary",
                 disabled=not chosen):
        with st.spinner("Setting alerts in TradingView…"):
            try:
                result = tv.apply_alerts(path, [a["level"] for a in chosen])
            except tv.TradingViewError as error:
                show_error(error)
            else:
                st.session_state[f"tv_alert_result_{key}"] = result
                st.session_state.pop(f"tv_alerts_{key}", None)
                st.rerun()
    if result := st.session_state.pop(f"tv_alert_result_{key}", None):
        _alert_result(result)


def _alert_result(result: dict) -> None:
    done = result.get("done") or []
    calls = int(result.get("calls") or 0)
    if done:
        st.success(f"Set {_plural(len(done), 'alert')} in TradingView: "
                   + ", ".join(f"{lv.ticker} {lv.kind} {lv.price:,.2f}" for lv in done) + f" ({_plural(calls, 'call')}).")
    for level, reason in result.get("failed") or []:
        st.error(f"{level.ticker} {level.kind}: {reason}")
    if result.get("missing"):
        st.warning(f"TradingView couldn't find {', '.join(result['missing'])}, so no alerts were set for them.")
    if result.get("stopped"):
        st.error(result["stopped"])
    if not done and not result.get("failed") and not result.get("stopped") and not result.get("missing"):
        st.info("Nothing to set: those alerts were already set.")


def journal_panel(path: Path, trades: pd.DataFrame | None) -> None:
    """🔔 TradingView alerts for your open and watching journal trades (Journal page)."""
    if not enabled(path):
        return
    rows = _trade_rows(trades)
    if not rows:
        return
    with st.expander("🔔 TradingView alerts for your trades"):
        levels = [lv for r in rows for lv in tv.trade_levels(r["ticker"], r["side"], r["entry"], r["stop"],
                                                             r["target"], filled=r["filled"])]
        st.caption("Open trades get their stop and target; trades still waiting for their entry also get the entry. "
                   "After you move a stop here, press the button again to move its alert.")
        alerts_panel(path, levels, key="journal")


# ---------------------------------------------------------------- Setups: one ticker's rating and news


def lookup_panel(path: Path, ticker: str, *, key: str = "setups") -> None:
    """📊 TradingView rating and news for the setup you're deciding on, each on its own button."""
    if not enabled(path) or not ticker:
        return
    ticker = str(ticker).upper()
    store = st.session_state.setdefault("tv_lookups", {})
    with st.expander(f"📊 TradingView rating and news for {ticker}"):
        left, mid, right = st.columns([1, 1.2, 1.2], vertical_alignment="bottom")
        interval = left.selectbox("Timeframe", ["1D", "1W"], key=f"tv_interval_{key}",
                                  help="1D for the daily chart; 1W to check the weekly trend behind a swing.")
        rating_calls = tv.lookup_calls(path, ticker, rating=True, news=False)
        news_calls = tv.lookup_calls(path, ticker, rating=False, news=True)
        rating = mid.button(f"Technical rating ({_plural(rating_calls, 'call')})", key=f"tv_rating_{key}",
                            width="stretch")
        news = right.button(f"News ({_plural(news_calls, 'call')})", key=f"tv_news_{key}", width="stretch")
        if rating or news:
            with st.spinner("Asking TradingView…"):
                try:
                    found = tv.lookup(path, ticker, rating=rating, news=news, interval=interval)
                except tv.TradingViewError as error:
                    show_error(error)
                else:
                    store[ticker] = {**store.get(ticker, {}), **found}
        shown = store.get(ticker)
        if not shown:
            st.caption("Nothing is fetched until you press a button. " + calls_line(path))
            return
        if shown.get("rating"):
            ratings = shown["rating"]["ratings"]
            columns = st.columns(max(len(ratings), 1))
            for column, (label, value) in zip(columns, ratings.items()):
                column.metric(f"{label} ({shown['interval']})", value)
            readings = shown["rating"]["readings"]
            if readings:
                st.dataframe(pd.DataFrame([readings]), hide_index=True, width="stretch")
        for item in shown.get("news") or []:
            title = item["title"].replace("[", "(").replace("]", ")")
            line = f"[{title}]({item['link']})" if item["link"] else title
            st.markdown(f"- {line} · {item['provider']} · {item['published']}")
        st.caption(f"From TradingView for {shown['symbol']}. Ideas to check, not instructions.")
