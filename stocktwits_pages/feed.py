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
import stocktwits_client
import stocktwits_store
import stocktwits_ui as ui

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
    st.session_state.st_flash = (
        f"Added {result.messages_added} messages from {result.pages} pages "
        f"and saved {result.prices_saved} price snapshots."
        + (f" ⚠️ {result.warning}" if result.warning else "")
    )
    st.rerun()


def kpis(start: str, end: str, label: str) -> None:
    totals = query(
        "SELECT COUNT(*) AS messages, COUNT(DISTINCT username) AS authors, "
        "COALESCE(SUM(sentiment = 'Bullish'), 0) AS bullish, "
        f"COALESCE(SUM(sentiment = 'Bearish'), 0) AS bearish FROM st_messages WHERE {BETWEEN}",
        (start, end),
    ).iloc[0]
    symbols = query(
        f"SELECT COUNT(DISTINCT ticker) AS symbols FROM gold_st_symbol_daily WHERE {BETWEEN}", (start, end)
    ).symbols.iloc[0]
    st.caption(f"Showing: **{label}**")
    columns = st.columns(5)
    columns[0].metric("💬 Messages", int(totals.messages))
    columns[1].metric("Authors", int(totals.authors))
    columns[2].metric("Symbols", int(symbols))
    columns[3].metric("Bullish", int(totals.bullish))
    columns[4].metric("Bearish", int(totals.bearish))


def _sentiment_bucket(value: object) -> str:
    if value == "Bullish":
        return "bullish"
    if value == "Bearish":
        return "bearish"
    return "neutral"


def show_bar_details(picked: list[tuple[str, str | None]], start: str, end: str) -> None:
    chosen = sorted({ticker for ticker, _ in picked})
    details = messages_for(start, end, chosen)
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
                bucket = _sentiment_bucket(row["sentiment"])
                row_symbols = {token.lstrip("$").upper() for token in str(row["symbols"]).split() if token}
                return any((sym, bucket) in allowed for sym in row_symbols)

            details = details[details.apply(_matches, axis=1)]

    dashboard.render_table(
        "st_bar_details",
        details,
        caption=(
            f"{len(details)} matching message{'s' if len(details) != 1 else ''} · "
            "click empty chart space to clear"
        ),
        column_config=MESSAGE_COLUMNS,
    )


def gold_tab(start: str, end: str) -> None:
    tickers = analytics.ticker_summary(
        query(f"SELECT * FROM gold_st_symbol_daily WHERE {BETWEEN}", (start, end))
    )
    if tickers.empty:
        st.info("No messages with symbols in this period.")
        return

    st.subheader("Sentiment by symbol")
    total = len(tickers)
    top_n = st.slider("Top N symbols", min_value=1, max_value=total, value=min(15, total)) if total > 1 else total
    top = tickers.head(top_n)
    event = st.altair_chart(
        dashboard.build_sentiment_chart(top), width="stretch", on_select="rerun", key="st_sentiment_by_symbol"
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
            caption="net sentiment = (bullish − bearish) / messages, from −1 to +1; untagged messages count as neutral",
            column_config={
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
            authors,
            caption="tips = messages that mention a symbol",
            column_config={
                "tip_rate": st.column_config.ProgressColumn("tip rate", min_value=0.0, max_value=1.0, format="%.2f")
            },
        )


def trends_tab(start: str, end: str) -> None:
    daily = query(f"SELECT * FROM gold_st_symbol_daily WHERE {BETWEEN}", (start, end))
    if daily.empty:
        st.info("No messages with symbols in this period.")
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
    latest = query(
        "SELECT MAX(market_date) AS latest FROM gold_st_symbol_daily WHERE market_date <= ?", (end,)
    ).latest.iloc[0]
    if latest is None or pd.isna(latest):
        return
    history = query("SELECT * FROM gold_st_symbol_daily WHERE market_date <= ?", (latest,))
    moved, previous = analytics.movers(history, latest)
    if previous is None:
        st.info("Not enough history yet: movers compare against an earlier active day.")
    elif moved.empty:
        st.info(f"No notable sentiment changes on {latest} versus {previous}.")
    else:
        st.caption(f"{latest} versus {previous}: new symbols, sign flips, and shifts of 0.5 or more")
        st.dataframe(moved, hide_index=True, width="stretch")


def messages_tab(start: str, end: str) -> None:
    frame = messages_for(start, end)
    if frame.empty:
        st.info("No messages in this period.")
        return
    left, middle, right = st.columns(3)
    authors = left.multiselect("Author", sorted(frame.username.unique()), key="st_filter_author")
    symbol = middle.text_input("Symbol contains", key="st_filter_symbol").strip().lstrip("$").upper()
    sentiment = right.selectbox("Sentiment", ["Any", "Bullish", "Bearish", "Untagged"], key="st_filter_sentiment")
    if authors:
        frame = frame[frame.username.isin(authors)]
    if symbol:
        frame = frame[frame.symbols.str.contains(symbol, regex=False)]
    if sentiment == "Untagged":
        frame = frame[frame.sentiment.isna()]
    elif sentiment != "Any":
        frame = frame[frame.sentiment == sentiment]
    dashboard.render_table("st_messages", frame, caption=f"{len(frame)} messages", column_config=MESSAGE_COLUMNS)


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
        "🥇 gold (symbol sentiment) → 🥈 silver (messages) → 💲 price snapshots. "
        "Community sentiment is not financial advice."
    )
    ui.prepare_database()
    ui.require_connection()
    start, end, label = ui.choose_period()
    sync_bar()
    kpis(start, end, label)
    gold, trends, silver, prices, syncs = st.tabs(
        ["🥇 Gold · symbols", "📊 Trends", "🥈 Silver · messages", "💲 Prices", "⚙️ Syncs"]
    )
    with gold:
        gold_tab(start, end)
    with trends:
        trends_tab(start, end)
    with silver:
        messages_tab(start, end)
    with prices:
        prices_tab()
    with syncs:
        syncs_tab()


main()
