"""Stocktwits feed page: your following feed over MCP, in the same layout as the X dashboard.

The common parts (header, action bar, KPIs, Gold, Trends, filters, run log) come from feed_ui.py;
this page adds Stocktwits' sync buttons, background classification and price snapshots.
"""

from __future__ import annotations

from contextlib import closing

import pandas as pd
import streamlit as st

from trade_ideas.core import analytics
from trade_ideas.pages.x import dashboard
from trade_ideas.core import date_window
from trade_ideas.ui import feed_ui
from trade_ideas.core import medallion
from trade_ideas.core import settings
from trade_ideas.stocktwits import stocktwits_analysis
from trade_ideas.stocktwits import stocktwits_client
from trade_ideas.stocktwits import stocktwits_store
from trade_ideas.ui import stocktwits_ui as ui
from trade_ideas.ui import trade_ideas_ui

BETWEEN = ui.BETWEEN
query = dashboard.query
ST_SENTIMENTS = ["bullish", "bearish", "unknown"]


def sync_bar() -> None:
    last = query(
        "SELECT MAX(finished_at) AS finished FROM st_syncs WHERE status IN ('ok', 'partial')"
    ).finished.iloc[0]
    stamp = analytics.format_timestamp(last, settings.display_timezone()) if pd.notna(last) else "never"
    clicked = feed_ui.action_bar(
        [
            ("🔄 Sync new", "st_sync_new", "Fetch everything newer than what is stored", True),
            ("⏪ Load older", "st_sync_older", "Continue backwards from the oldest stored message", False),
        ],
        f"Last successful sync: **{stamp}**",
    )
    if clicked is None:
        return
    direction = "new" if clicked == "st_sync_new" else "older"
    with st.spinner("Syncing your Stocktwits following feed…"):
        try:
            with closing(medallion.connect(dashboard.db_path())) as database:
                result = stocktwits_store.sync_following(database, direction=direction)
        except stocktwits_client.StocktwitsError as error:
            st.error(str(error))
            return
    dashboard.load.clear()
    ui.clear_cache()
    feed_ui.flash(
        f"Added {result.messages_added} posts from {result.pages} pages "
        f"and saved {result.prices_saved} price snapshots."
        + (f" ⚠️ {result.warning}" if result.warning else "")
    )
    st.rerun()


def kpis(start: str, end: str, label: str) -> None:
    counts = query(
        "SELECT COUNT(*) AS raw, COALESCE(SUM(a.status = 'classified'), 0) AS analyzed "
        "FROM st_messages m LEFT JOIN st_message_analysis a ON a.message_id = m.message_id "
        f"WHERE m.{BETWEEN}",
        (start, end),
    ).iloc[0]
    tips = query(
        "SELECT COUNT(*) AS tips, "
        "COALESCE(SUM(effective_sentiment = 'Bullish'), 0) AS bullish, "
        "COALESCE(SUM(effective_sentiment = 'Bearish'), 0) AS bearish "
        f"FROM silver_st_messages WHERE analysis_status = 'classified' AND is_trading_tip = 1 AND {BETWEEN}",
        (start, end),
    ).iloc[0]
    feed_ui.kpi_row(
        label, raw=int(counts.raw), analyzed=int(counts.analyzed), tips=int(tips.tips),
        bullish=int(tips.bullish), bearish=int(tips.bearish),
    )


def show_bar_details(picked: list[tuple[str, str | None]], start: str, end: str) -> None:
    details = ui.messages_for(start, end, sorted({ticker for ticker, _ in picked}), actionable_only=True)
    if not feed_ui.details_header(picked, "st"):
        allowed = {(ticker.upper(), sentiment) for ticker, sentiment in picked if sentiment is not None}
        if allowed and not details.empty:
            def _matches(row: pd.Series) -> bool:
                row_symbols = {token.lstrip("$").upper() for token in str(row["symbols"]).split() if token}
                return any((sym, ui.sentiment_for_symbol(row, sym)) in allowed for sym in row_symbols)

            details = details[details.apply(_matches, axis=1)]
    dashboard.render_table(
        "st_bar_details", ui.with_author_links(details),
        caption=feed_ui.details_caption(len(details)), column_config=ui.MESSAGE_COLUMNS,
    )


def gold_tab(start: str, end: str, daily: pd.DataFrame) -> None:
    feed_ui.gold_tab(
        daily,
        query(f"SELECT * FROM gold_st_author_daily WHERE {BETWEEN}", (start, end)),
        key="st",
        show_details=lambda picked: show_bar_details(picked, start, end),
        author_links=lambda frame: ui.with_author_links(frame, "author"),
        author_config=feed_ui.author_column("author", feed_ui.STOCKTWITS_PROFILE),
        neutral_label="unknown",
        note=(
            "Stocktwits' own bullish/bearish labels take priority; otherwise the LLM infers the direction "
            "(it may be wrong), and unclear direction counts as unknown."
        ),
        consensus_table="st_symbol_consensus",
        author_table="st_author_activity",
    )


def trends_tab(end: str, daily: pd.DataFrame) -> None:
    recent_days = query(
        "SELECT DISTINCT m.market_date FROM st_messages m "
        "JOIN st_message_analysis a ON a.message_id = m.message_id "
        "WHERE m.market_date <= ? AND a.status = 'classified' AND a.is_trading_tip = 1 "
        "AND m.symbols <> '[]' "
        "ORDER BY m.market_date DESC LIMIT 2",
        (end,),
    ).market_date.dropna().tolist()

    def history(days: list[str]) -> pd.DataFrame:
        marks = ", ".join("?" for _ in days)
        return query(f"SELECT * FROM gold_st_symbol_daily WHERE market_date IN ({marks})", tuple(days))

    feed_ui.trends_tab(daily, key="st", recent_days=recent_days, history=history)


@st.fragment(run_every=3)
def _poll_running_classification(path_str: str, seen_completed: int) -> None:
    current = stocktwits_analysis.status(medallion.Path(path_str))
    if current.state != "running" or current.completed != seen_completed:
        st.rerun()


def classification_controls() -> None:
    path = dashboard.db_path()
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
        f"Classify all {pending:,} pending" if pending else "All posts classified",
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
            f"Processed {current.completed:,} posts: {current.actionable:,} actionable, "
            f"{current.failed:,} failed. {pending:,} pending."
        )
    elif pending:
        status_col.caption(f"{pending:,} posts need classification.")
    else:
        status_col.caption("No posts are waiting for classification.")


def silver_tab(start: str, end: str) -> None:
    classification_controls()
    st.caption("Silver holds posts that aren't rejected; unclassified ones and errors show when **Tips only** is off.")
    frame = ui.messages_for(start, end)
    if frame.empty:
        st.info("No posts in this period.")
        return
    symbols = sorted({token.lstrip("$") for value in frame.symbols for token in str(value).split() if token})
    tips_only, authors, tickers, sentiments = feed_ui.silver_filters(
        key="st", authors=sorted(frame.username.dropna().unique()), tickers=symbols, sentiments=ST_SENTIMENTS,
    )
    view = frame
    if tips_only:
        view = view[(view.analysis_status == "classified") & (view.is_trading_tip == 1)]
    if authors:
        view = view[view.username.isin(authors)]
    if tickers:
        wanted = set(tickers)
        view = view[view.symbols.apply(lambda value: bool(wanted & {t.lstrip("$") for t in str(value).split()}))]
    view = view[view.effective_sentiment.fillna("unknown").str.lower().isin(sentiments)]
    dashboard.render_table(
        "st_messages", ui.with_author_links(view),
        caption=f"{len(view)} of {len(frame)} posts", column_config=ui.MESSAGE_COLUMNS,
    )


def bronze_tab(start: str, end: str) -> None:
    frame = ui.bronze_messages_for(start, end, rejected_only=feed_ui.bronze_rejected_only("st"))
    if frame.empty:
        st.info("No posts match this filter and date range.")
        return
    frame = feed_ui.search(frame, ("body", "username"), key="st")
    dashboard.render_table(
        "st_bronze_messages", ui.with_author_links(frame),
        caption=f"{len(frame)} raw posts", column_config=ui.MESSAGE_COLUMNS,
    )


def main() -> None:
    render()


def render() -> None:
    """The Stocktwits feed, shown as the Feed page's **Stocktwits** view."""
    feed_ui.header(
        "💬 Stocktwits trading tips", "Your Stocktwits following feed, pulled over MCP and classified by your LLM:"
    )
    ui.prepare_database()
    ui.require_connection()
    start, end, label = date_window.choose_period(dashboard.db_path())
    sync_bar()
    kpis(start, end, label)
    daily = query(f"SELECT * FROM gold_st_symbol_daily WHERE {BETWEEN}", (start, end))
    gold, ideas, trends, silver, bronze, prices, runs = st.tabs(feed_ui.TAB_LABELS)
    with gold:
        gold_tab(start, end, daily)
    with ideas:
        trade_ideas_ui.trade_ideas_tab(
            start, end, source="stocktwits", path=dashboard.db_path(), render_table=dashboard.render_table
        )
    with trends:
        trends_tab(end, daily)
    with silver:
        silver_tab(start, end)
    with bronze:
        bronze_tab(start, end)
    with prices:
        feed_ui.prices_tab(daily, key="st", path=dashboard.db_path())
    with runs:
        feed_ui.run_log(query("SELECT * FROM st_syncs ORDER BY sync_id DESC LIMIT 100"), key="st_syncs", noun="sync")


if __name__ == "__main__":
    main()
