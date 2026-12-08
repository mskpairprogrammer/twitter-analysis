"""Stocktwits feed page: your following feed over MCP, laid out like the X dashboard.

Gold = per-symbol sentiment and trends, Silver = individual messages, plus price
snapshots and a sync log. Data comes from `stocktwits_store.sync_following`.
"""

from __future__ import annotations

from contextlib import closing

import pandas as pd
import streamlit as st

import analytics
import dashboard
import medallion
import settings
import stocktwits_analysis
import stocktwits_client
import stocktwits_store
import stocktwits_ui as ui
import trade_ideas_ui

BETWEEN = ui.BETWEEN
query = dashboard.query
MESSAGE_COLUMNS = ui.MESSAGE_COLUMNS
messages_for = ui.messages_for


def sync_bar() -> None:
    flash = st.session_state.pop("st_flash", None)
    if flash:
        st.success(flash)
    sync_col, older_col, info_col = st.columns([1, 1, 4])
    direction = None
    if sync_col.button("🔄 Sync new", type="primary", help="Fetch everything newer than what is stored"):
        direction = "new"
    if older_col.button("⏪ Load older", help="Continue backwards from the oldest stored message"):
        direction = "older"

    last = query(
        "SELECT MAX(finished_at) AS finished FROM st_syncs WHERE status IN ('ok', 'partial')"
    ).finished.iloc[0]
    stamp = analytics.format_timestamp(last, settings.display_timezone()) if pd.notna(last) else "never"
    info_col.caption(f"Last successful sync: **{stamp}**")

    if direction is None:
        return
    with st.spinner("Syncing your Stocktwits following feed…"):
        try:
            with closing(medallion.connect(ui.db_path())) as database:
                result = stocktwits_store.sync_following(database, direction=direction)
        except stocktwits_client.StocktwitsError as error:
            st.error(str(error))
            return
    dashboard.load.clear()
    ui.clear_cache()
    st.session_state.st_flash = (
        f"Added {result.messages_added} messages from {result.pages} pages "
        f"and saved {result.prices_saved} price snapshots."
        + (f" ⚠️ {result.warning}" if result.warning else "")
    )
    st.rerun()


def kpis(start: str, end: str, label: str, gold_daily: pd.DataFrame | None = None) -> None:
    totals = query(
        "SELECT COUNT(*) AS messages, COUNT(DISTINCT m.username) AS authors, "
        "COALESCE(SUM(m.effective_sentiment = 'Bullish'), 0) AS bullish, "
        "COALESCE(SUM(m.effective_sentiment = 'Bearish'), 0) AS bearish "
        "FROM silver_st_messages m "
        f"WHERE m.analysis_status = 'classified' AND m.is_trading_tip = 1 AND m.{BETWEEN}",
        (start, end),
    ).iloc[0]
    if gold_daily is not None:
        symbols = int(gold_daily["ticker"].nunique()) if not gold_daily.empty else 0
    else:
        symbols = int(
            query(f"SELECT COUNT(DISTINCT ticker) AS symbols FROM gold_st_symbol_daily WHERE {BETWEEN}", (start, end))
            .symbols.iloc[0]
        )
    st.caption(f"Showing: **{label}**")
    columns = st.columns(5)
    columns[0].metric("💬 Actionable tips", int(totals.messages))
    columns[1].metric("Authors", int(totals.authors))
    columns[2].metric("Symbols", symbols)
    columns[3].metric("Bullish", int(totals.bullish))
    columns[4].metric("Bearish", int(totals.bearish))


def show_bar_details(picked: list[tuple[str, str | None]], start: str, end: str) -> None:
    chosen = sorted({ticker for ticker, _ in picked})
    details = messages_for(start, end, chosen, actionable_only=True)
    if len(picked) == 1:
        ticker, sentiment = picked[0]
        heading = f"Details · ${ticker}" + (f" ({sentiment})" if sentiment else "")
        toggle_label = f"Show all sentiments for ${ticker}"
    else:
        heading = f"Details · {', '.join('$' + s for s in chosen)}"
        toggle_label = "Show all sentiments for selected symbols"

    left, right = st.columns([3, 2])
    left.markdown(f"#### {heading}")
    show_all = right.checkbox(toggle_label, value=False, key="st_bar_details_all_sentiments")

    if not show_all:
        allowed = {(ticker.upper(), sentiment) for ticker, sentiment in picked if sentiment is not None}
        if allowed and not details.empty:
            def _matches(row: pd.Series) -> bool:
                row_symbols = {token.lstrip("$").upper() for token in str(row["symbols"]).split() if token}
                return any((sym, ui.sentiment_for_symbol(row, sym)) in allowed for sym in row_symbols)

            details = details[details.apply(_matches, axis=1)]

    dashboard.render_table(
        "st_bar_details",
        ui.with_author_links(details),
        caption=(
            f"{len(details)} matching message{'s' if len(details) != 1 else ''} · "
            "click empty chart space to clear"
        ),
        column_config=MESSAGE_COLUMNS,
    )


def gold_tab(start: str, end: str, gold_daily: pd.DataFrame | None = None) -> None:
    st.caption(
        "Gold uses actionable Silver messages. Stocktwits labels take priority; "
        "LLM-inferred direction may be wrong, and unclear direction is unknown."
    )
    daily = (
        gold_daily
        if gold_daily is not None
        else query(f"SELECT * FROM gold_st_symbol_daily WHERE {BETWEEN}", (start, end))
    )
    tickers = analytics.ticker_summary(daily)
    if tickers.empty:
        st.info("No classified actionable messages with symbols in this period.")
        return

    st.subheader("Sentiment by symbol")
    total = len(tickers)
    top_n = st.slider("Top N symbols", min_value=1, max_value=total, value=min(15, total)) if total > 1 else total
    top = tickers.head(top_n)
    event = st.altair_chart(
        dashboard.build_sentiment_chart(top, neutral_label="unknown"),
        width="stretch", on_select="rerun", key="st_sentiment_by_symbol"
    )
    picked = dashboard.parse_bar_selection(event)
    if picked:
        show_bar_details(picked, start, end)
    else:
        st.caption("Click any bar segment to see the underlying messages (Shift+click for multiple).")

    left, right = st.columns(2)
    with left:
        st.subheader("Symbol consensus")
        dashboard.render_table(
            "st_symbol_consensus",
            tickers,
            caption="net sentiment = (bullish − bearish) / messages; unclear or untagged messages count as unknown",
            column_config={
                "neutral": st.column_config.NumberColumn("unknown"),
                "net_sentiment": st.column_config.ProgressColumn(
                    "net sentiment", min_value=-1.0, max_value=1.0, format="%.2f"
                )
            },
        )
    with right:
        st.subheader("Author activity")
        authors = analytics.author_summary(
            query(f"SELECT * FROM gold_st_author_daily WHERE {BETWEEN}", (start, end))
        )
        dashboard.render_table(
            "st_author_activity",
            ui.with_author_links(authors, "author"),
            caption="tips = messages that mention a symbol",
            column_config={
                "author": st.column_config.LinkColumn("author", display_text=r"https://stocktwits\.com/(.+)"),
                "tip_rate": st.column_config.ProgressColumn("tip rate", min_value=0.0, max_value=1.0, format="%.2f"),
            },
        )


def trends_tab(start: str, end: str, gold_daily: pd.DataFrame | None = None) -> None:
    daily = (
        gold_daily
        if gold_daily is not None
        else query(f"SELECT * FROM gold_st_symbol_daily WHERE {BETWEEN}", (start, end))
    )
    if daily.empty:
        st.info("No classified actionable messages with symbols in this period.")
        return

    st.subheader("Net sentiment over time")
    ranked = analytics.ticker_summary(daily).ticker.tolist()
    chosen = st.multiselect("Symbols", ranked, default=ranked[:5], key="st_trend_symbols")
    if not chosen:
        st.info("Select at least one symbol.")
    else:
        pivot = daily[daily.ticker.isin(chosen)].pivot(index="market_date", columns="ticker", values="net_sentiment")
        if len(pivot) < 2:
            st.info("Trend lines need at least two days of data in the selected period.")
        else:
            st.line_chart(pivot)

    st.subheader("What changed")
    recent_days = query(
        "SELECT DISTINCT m.market_date FROM st_messages m "
        "JOIN st_message_analysis a ON a.message_id = m.message_id "
        "WHERE m.market_date <= ? AND a.status = 'classified' AND a.is_trading_tip = 1 "
        "AND m.symbols <> '[]' "
        "ORDER BY m.market_date DESC LIMIT 2",
        (end,),
    ).market_date.dropna().tolist()
    if not recent_days:
        return
    latest = recent_days[0]
    if len(recent_days) < 2:
        st.info("Not enough history yet: movers compare against an earlier active day.")
        return
    marks = ", ".join("?" for _ in recent_days)
    history = query(f"SELECT * FROM gold_st_symbol_daily WHERE market_date IN ({marks})", tuple(recent_days))
    moved, previous = analytics.movers(history, latest)
    if previous is None:
        st.info("Not enough history yet: movers compare against an earlier active day.")
    elif moved.empty:
        st.info(f"No notable sentiment changes on {latest} versus {previous}.")
    else:
        st.caption(f"{latest} versus {previous}: new symbols, sign flips, and shifts of 0.5 or more")
        st.dataframe(moved, hide_index=True, width="stretch")


@st.fragment(run_every=3)
def _poll_running_classification(path_str: str, seen_completed: int) -> None:
    current = stocktwits_analysis.status(medallion.Path(path_str))
    if current.state != "running" or current.completed != seen_completed:
        st.rerun()


def classification_controls() -> None:
    path = ui.db_path()
    current = stocktwits_analysis.status(path)
    previous = st.session_state.get("st_analysis_status")
    if previous is not None and previous != current:
        dashboard.load.clear()
        ui.clear_cache()
        st.session_state.st_analysis_status = current
        # Tables outside this section only refresh on a full rerun, so do one when the worker stops.
        if previous.state == "running" and current.state != "running":
            st.rerun()
    elif previous is None:
        st.session_state.st_analysis_status = current
    if current.state == "running":
        with closing(medallion.connect(path)) as database:
            pending = stocktwits_store.pending_analysis_count(database)
    else:
        pending = int(
            dashboard.load(
                str(path),
                "SELECT COUNT(*) FROM st_messages m "
                "LEFT JOIN st_message_analysis a ON a.message_id = m.message_id "
                "WHERE a.message_id IS NULL OR a.status = 'error'",
            ).iloc[0, 0]
        )
    classify_col, status_col = st.columns([1, 3])
    if classify_col.button(
        f"Classify all {pending:,} pending" if pending else "All messages classified",
        disabled=not pending or current.state == "running",
        help="Runs in a separate process using your configured Ollama endpoint, even if the app closes.",
        key="st_classify_pending",
    ):
        try:
            stocktwits_analysis.start(path)
        except RuntimeError as error:
            st.error(f"Could not start classification: {error}")
        current = stocktwits_analysis.status(path)
        st.rerun()
    if current.state == "running":
        status_col.info("Classification is running in the background; you can navigate away.")
        if current.total:
            st.progress(
                current.completed / current.total,
                text=f"Processed {current.completed:,} / {current.total:,}",
            )
        else:
            st.caption("Preparing classification...")
        _poll_running_classification(str(path), current.completed)
    elif current.state == "error":
        status_col.error(f"Classification stopped: {current.error}. Saved results are retained; retry to resume.")
    elif current.state == "completed":
        status_col.success(
            f"Processed {current.completed:,} messages: {current.actionable:,} actionable, "
            f"{current.failed:,} failed. {pending:,} pending."
        )
    elif pending:
        status_col.caption(f"{pending:,} messages need classification.")
    else:
        status_col.caption("No messages are waiting for classification.")


def messages_tab(start: str, end: str) -> None:
    actionable_only = st.toggle("Actionable tips only", value=True, key="st_actionable_only")
    st.caption("Silver excludes rejected posts; unclassified posts and errors remain available when the filter is off.")
    classification_controls()
    frame = messages_for(start, end, actionable_only=actionable_only)
    if frame.empty:
        st.info("No actionable tips in this period." if actionable_only else "No messages in this period.")
    left, middle, right = st.columns(3)
    authors = left.multiselect("Author", sorted(frame.username.unique()), key="st_filter_author")
    symbol = middle.text_input("Symbol contains", key="st_filter_symbol").strip().lstrip("$").upper()
    sentiment = right.selectbox("Sentiment", ["Any", "Bullish", "Bearish", "Unknown"], key="st_filter_sentiment")
    if authors:
        frame = frame[frame.username.isin(authors)]
    if symbol:
        frame = frame[frame.symbols.str.contains(symbol, regex=False)]
    if sentiment == "Unknown":
        frame = frame[frame.effective_sentiment.isna()]
    elif sentiment != "Any":
        frame = frame[frame.effective_sentiment == sentiment]
    dashboard.render_table(
        "st_messages", ui.with_author_links(frame), caption=f"{len(frame)} messages", column_config=MESSAGE_COLUMNS
    )


def bronze_tab(start: str, end: str) -> None:
    st.caption("Original messages are retained here, including posts rejected from Silver.")
    classification = st.selectbox("Bronze classification", ["Rejected", "All messages"], key="st_bronze_filter")
    frame = ui.bronze_messages_for(start, end, rejected_only=classification == "Rejected")
    if frame.empty:
        st.info("No messages match this filter and date range.")
    dashboard.render_table(
        "st_bronze_messages",
        ui.with_author_links(frame),
        caption=f"{len(frame)} messages",
        column_config=MESSAGE_COLUMNS,
    )


def prices_tab() -> None:
    prices = query(
        "SELECT p.symbol, p.price, p.change_pct, p.quoted_at, p.captured_at FROM st_prices p "
        "JOIN (SELECT symbol, MAX(captured_at) AS captured_at FROM st_prices GROUP BY symbol) latest "
        "ON latest.symbol = p.symbol AND latest.captured_at = p.captured_at ORDER BY p.symbol"
    )
    if prices.empty:
        st.info("No price snapshots yet. They are taken for the most-mentioned symbols on every sync.")
        return
    prices = analytics.format_timestamps(prices, ("quoted_at", "captured_at"), settings.display_timezone())
    st.caption("Latest price snapshot per symbol. Snapshots accumulate so calls can be scored later.")
    dashboard.render_table(
        "st_prices",
        prices,
        column_config={
            "price": st.column_config.NumberColumn(format="%.2f"),
            "change_pct": st.column_config.NumberColumn("change %", format="%.2f"),
        },
    )


def syncs_tab() -> None:
    syncs = query("SELECT * FROM st_syncs ORDER BY sync_id DESC LIMIT 100")
    if syncs.empty:
        st.info("No syncs recorded yet.")
        return
    failed = syncs[syncs.status == "error"]
    if not failed.empty:
        st.warning(f"{len(failed)} of the last {len(syncs)} syncs failed. Latest: {failed.iloc[0].error}")
    dashboard.render_table(
        "st_syncs", analytics.format_timestamps(syncs, ("started_at", "finished_at"), settings.display_timezone())
    )


def main() -> None:
    st.title("💬 Stocktwits feed")
    st.caption(
        "Your Stocktwits following feed, pulled over MCP (no browser automation): "
        "🥉 bronze (raw messages) → 🥈 silver (messages) → 🥇 gold (symbol sentiment). "
        "Community sentiment is not financial advice."
    )
    ui.prepare_database()
    ui.require_connection()
    start, end, label = ui.choose_period()
    sync_bar()
    gold_daily = query(f"SELECT * FROM gold_st_symbol_daily WHERE {BETWEEN}", (start, end))
    kpis(start, end, label, gold_daily)
    gold, ideas, trends, silver, bronze, prices, syncs = st.tabs(
        ["🥇 Gold · symbols", "💡 Top ideas", "📊 Trends", "🥈 Silver · messages",
         "🥉 Bronze · messages", "💲 Prices", "⚙️ Syncs"]
    )
    with gold:
        gold_tab(start, end, gold_daily)
    with ideas:
        trade_ideas_ui.trade_ideas_tab(
            start, end, source="stocktwits", path=ui.db_path(), render_table=dashboard.render_table
        )
    with trends:
        trends_tab(start, end, gold_daily)
    with silver:
        messages_tab(start, end)
    with bronze:
        bronze_tab(start, end)
    with prices:
        prices_tab()
    with syncs:
        syncs_tab()


main()
