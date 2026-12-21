"""Streamlit dashboard over the bronze / silver / gold layers.

Opened from the app (streamlit run app.py) as X > Feed.
"""

from __future__ import annotations

import json
import os
from contextlib import closing
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from trade_ideas.core import analytics
from trade_ideas.core import admin_ops
from trade_ideas.core import date_window
from trade_ideas.ui import feed_ui
from trade_ideas.core import medallion
from trade_ideas.core import settings
from trade_ideas.ui import trade_ideas_ui

PREFS_PATH = settings.resolve_path(os.getenv("DASHBOARD_PREFS", "").strip() or "dashboard_prefs.json")
SENTIMENT_COLORS = {"bullish": "#2ca02c", "bearish": "#d62728", "neutral": "#7f7f7f"}
LINK_COLUMN = st.column_config.LinkColumn("post", display_text="open")
BETWEEN = "market_date BETWEEN ? AND ?"


_PREFS_CACHE: dict[Path, tuple[int, dict[str, list[str]]]] = {}


def load_column_prefs(path: Path | None = None) -> dict[str, list[str]]:
    target = path or PREFS_PATH
    try:
        mtime_ns = target.stat().st_mtime_ns
    except OSError:
        _PREFS_CACHE.pop(target, None)
        return {}
    cached = _PREFS_CACHE.get(target)
    if cached is not None and cached[0] == mtime_ns:
        return {table: list(cols) for table, cols in cached[1].items()}
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    tables = data.get("column_order") if isinstance(data, dict) else None
    if not isinstance(tables, dict):
        return {}
    parsed = {
        str(table): [str(col) for col in cols]
        for table, cols in tables.items()
        if isinstance(cols, list)
    }
    _PREFS_CACHE[target] = (mtime_ns, parsed)
    return {table: list(cols) for table, cols in parsed.items()}


def save_column_order(table_id: str, order: list[str] | None, path: Path | None = None) -> None:
    """Persist (or clear, when `order` is None) a table's column order in dashboard_prefs.json."""
    target = path or PREFS_PATH
    prefs = load_column_prefs(target)
    if order is None:
        prefs.pop(table_id, None)
    else:
        prefs[table_id] = list(order)
    payload = {"column_order": prefs}
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(target)
    # Two saves can land on the same mtime tick, so refresh the cache instead of trusting mtime alone.
    _PREFS_CACHE[target] = (target.stat().st_mtime_ns, {table: list(cols) for table, cols in prefs.items()})


def _column_label(name: str, column_config: dict | None) -> str:
    if name == "url" and column_config and "url" in column_config:
        return "post (url)"
    return name


def render_table(
    table_id: str,
    frame: pd.DataFrame,
    *,
    column_config: dict | None = None,
    caption: str | None = None,
) -> None:
    """Render a dataframe with a popover to reorder/hide columns and save the sequence."""
    available = list(frame.columns)
    state_key = f"col_order_{table_id}"
    multi_key = f"col_multi_{table_id}"
    pick_key = f"col_pick_{table_id}"

    if state_key not in st.session_state:
        saved = load_column_prefs().get(table_id)
        initial = analytics.normalize_column_order(saved, available)
        st.session_state[state_key] = initial
        st.session_state[multi_key] = list(initial)
    else:
        normalized = analytics.normalize_column_order(st.session_state[state_key], available)
        st.session_state[state_key] = normalized
        if multi_key not in st.session_state:
            st.session_state[multi_key] = list(normalized)

    def _on_multi_change() -> None:
        chosen_cols = st.session_state.get(multi_key) or []
        if chosen_cols:
            st.session_state[state_key] = analytics.normalize_column_order(chosen_cols, available)
        else:
            st.session_state[multi_key] = list(st.session_state[state_key])

    def _move(delta: int) -> None:
        target = st.session_state.get(pick_key)
        if target:
            updated = analytics.move_column(st.session_state[state_key], target, delta)
            st.session_state[state_key] = updated
            st.session_state[multi_key] = list(updated)

    def _reset() -> None:
        save_column_order(table_id, None)
        st.session_state[state_key] = list(available)
        st.session_state[multi_key] = list(available)

    order: list[str] = st.session_state[state_key]

    header_left, header_right = st.columns([4, 1])
    if caption:
        header_left.caption(caption)
    with header_right.popover("⚙️ Columns"):
        st.multiselect(
            "Visible columns (in order)",
            options=available,
            format_func=lambda col: _column_label(col, column_config),
            key=multi_key,
            on_change=_on_multi_change,
        )

        if len(order) > 1:
            st.selectbox(
                "Reorder column",
                options=order,
                format_func=lambda col: _column_label(col, column_config),
                key=pick_key,
            )
            c1, c2, c3 = st.columns(3)
            c1.button("⏮ First", key=f"col_first_{table_id}", on_click=_move, args=(-len(order),))
            c2.button("⬅️ Left", key=f"col_left_{table_id}", on_click=_move, args=(-1,))
            c3.button("➡️ Right", key=f"col_right_{table_id}", on_click=_move, args=(1,))

        save_col, reset_col = st.columns(2)
        if save_col.button("💾 Save order", type="primary", key=f"col_save_{table_id}"):
            save_column_order(table_id, st.session_state[state_key])
            st.toast("Column order saved.", icon="💾")
            st.success("Saved.")
        reset_col.button("↩️ Reset", key=f"col_reset_{table_id}", on_click=_reset)

    st.dataframe(
        frame,
        hide_index=True,
        width="stretch",
        column_order=st.session_state[state_key],
        column_config=column_config,
    )


def db_path() -> Path:
    return settings.database_path()


@st.cache_data(ttl=30)
def load(path: str, query: str, params: tuple = ()) -> pd.DataFrame:
    with closing(medallion.connect(path)) as database:
        return pd.read_sql_query(query, database, params=params)


def query(sql: str, params: tuple = ()) -> pd.DataFrame:
    return load(str(db_path()), sql, params)


@st.cache_data(ttl=30)
def _load_formatted_bronze(path: str, start: str, end: str, tz_name: str, rejected_only: bool = False) -> pd.DataFrame:
    """Raw posts with their classification, including posts rejected from Silver."""
    sql = (
        "SELECT b.posted_at, b.author, b.text, b.url, "
        "CASE WHEN s.tweet_id IS NULL THEN 'Unclassified' WHEN s.is_trading_tip = 1 THEN 'Actionable' "
        "ELSE 'Rejected' END AS classification, s.model, b.scraped_at, b.feed_url "
        "FROM bronze_tweets b LEFT JOIN silver_tips s ON s.tweet_id = b.tweet_id "
        f"WHERE b.{BETWEEN} "
    )
    if rejected_only:
        sql += "AND s.is_trading_tip = 0 "
    sql += "ORDER BY COALESCE(b.posted_at, b.scraped_at) DESC"
    with closing(medallion.connect(path)) as database:
        frame = pd.read_sql_query(sql, database, params=(start, end))
    return analytics.format_timestamps(frame, ("posted_at", "scraped_at"), tz_name)


def prepare_database() -> None:
    with closing(medallion.connect(db_path())) as database:
        medallion.init_schema(database)


def x_links(frame: pd.DataFrame, column: str = "author") -> pd.DataFrame:
    return feed_ui.profile_links(frame, column, feed_ui.X_PROFILE)


X_AUTHOR = feed_ui.author_column("author", feed_ui.X_PROFILE)
X_COLUMNS = {
    "posted_at": feed_ui.POSTED,
    "author": X_AUTHOR,
    "ticker": feed_ui.TICKERS,
    "url": LINK_COLUMN,
    "thesis": st.column_config.TextColumn(width="large"),
    "text": feed_ui.POST_TEXT,
}


def scrape_bar() -> None:
    last = query("SELECT MAX(finished_at) AS finished FROM runs WHERE status = 'ok'").finished.iloc[0]
    stamp = analytics.format_timestamp(last, settings.display_timezone()) if pd.notna(last) else "never"
    running = " · a scrape is running now" if admin_ops.active_lock() else ""
    clicked = feed_ui.action_bar(
        [
            ("🔄 Sync new", "x_sync_new", "Read the newest posts in a hidden browser; each is classified as it's read", True),
            ("⏪ Load older", "x_sync_older", "Keep scrolling past posts already stored to reach older ones", False),
        ],
        f"Last successful sync: **{stamp}**{running}",
    )
    if clicked is None:
        return
    cfg = settings.pipeline()
    older = clicked == "x_sync_older"
    scrolls = int(cfg["x_max_scrolls"]) * (3 if older else 1)
    try:
        admin_ops.launch_scrape(int(cfg["x_max_posts"]), scrolls, headless=True, older=older)
    except (RuntimeError, ValueError) as error:
        st.error(str(error))
        return
    feed_ui.flash(
        f"{'Loading older' if older else 'Syncing new'} X posts in the background; refresh in a minute to see them."
    )
    st.rerun()


def kpis(start: str, end: str, label: str) -> None:
    totals = query(
        "SELECT COALESCE(SUM(posts), 0) AS posts, COALESCE(SUM(analyzed), 0) AS analyzed, "
        "COALESCE(SUM(tips), 0) AS tips, COALESCE(SUM(bullish), 0) AS bullish, "
        f"COALESCE(SUM(bearish), 0) AS bearish FROM gold_daily_overview WHERE {BETWEEN}",
        (start, end),
    ).iloc[0]
    feed_ui.kpi_row(
        label, raw=int(totals.posts), analyzed=int(totals.analyzed), tips=int(totals.tips),
        bullish=int(totals.bullish), bearish=int(totals.bearish),
    )


def build_sentiment_chart(top: pd.DataFrame, *, neutral_label: str = "neutral") -> alt.Chart:
    """Horizontal stacked sentiment bar chart with click-to-select bars."""
    sentiment_order = ["bullish", "bearish", neutral_label]
    order_map = {name: idx for idx, name in enumerate(sentiment_order)}
    melted = top.melt(
        id_vars=["ticker", "tips"],
        value_vars=list(SENTIMENT_COLORS),
        var_name="sentiment",
        value_name="count",
    )
    melted["sentiment"] = melted["sentiment"].replace({"neutral": neutral_label})
    nonzero = melted[melted["count"] > 0]
    if not nonzero.empty:
        melted = nonzero
    melted = melted.assign(sentiment_order=melted["sentiment"].map(order_map))

    pick = alt.selection_point(name="bar", fields=["ticker", "sentiment"])
    return (
        alt.Chart(melted)
        .mark_bar(cursor="pointer")
        .encode(
            x=alt.X("count:Q", title="Tips", axis=alt.Axis(tickMinStep=1)),
            y=alt.Y("ticker:N", sort=top["ticker"].tolist(), title=None),
            color=alt.Color(
                "sentiment:N",
                scale=alt.Scale(domain=sentiment_order, range=list(SENTIMENT_COLORS.values())),
                legend=alt.Legend(orient="bottom", title=None),
            ),
            order=alt.Order("sentiment_order:Q"),
            opacity=alt.condition(pick, alt.value(1.0), alt.value(0.35)),
            tooltip=[
                alt.Tooltip("ticker:N", title="Ticker"),
                alt.Tooltip("sentiment:N", title="Sentiment"),
                alt.Tooltip("count:Q", title="Tips"),
                alt.Tooltip("tips:Q", title="Total ticker tips"),
            ],
        )
        .add_params(pick)
        .properties(height=max(300, len(top) * 26 + 60))
    )


def parse_bar_selection(event: object) -> list[tuple[str, str | None]]:
    """Extract clicked (ticker, sentiment) pairs from a Streamlit Altair selection event."""
    if not event or not hasattr(event, "selection"):
        return []
    raw = event.selection.get("bar") or []
    picked: list[tuple[str, str | None]] = []
    for item in raw:
        if isinstance(item, dict) and item.get("ticker"):
            picked.append((str(item["ticker"]), item.get("sentiment")))
    return picked


def show_bar_details(picked: list[tuple[str, str | None]], start: str, end: str) -> None:
    """Display underlying trading tips for the clicked bar segment(s)."""
    selected = sorted({ticker for ticker, _ in picked})
    placeholders = ", ".join("?" for _ in selected)
    details = query(
        "SELECT posted_at, author, ticker, sentiment, entry_or_level, thesis, text, url, model "
        "FROM silver_tips "
        f"WHERE is_trading_tip = 1 AND {BETWEEN} AND ticker IN ({placeholders}) "
        "ORDER BY COALESCE(posted_at, processed_at) DESC",
        (start, end, *selected),
    )
    if not feed_ui.details_header(picked, "x"):
        allowed = {(ticker, sentiment) for ticker, sentiment in picked if sentiment is not None}
        if allowed:
            details = details[details.apply(lambda row: (row["ticker"], row["sentiment"]) in allowed, axis=1)]
    render_table("bar_details", x_links(details), caption=feed_ui.details_caption(len(details)), column_config=X_COLUMNS)


def gold_tab(start: str, end: str) -> None:
    feed_ui.gold_tab(
        query(f"SELECT * FROM gold_ticker_daily WHERE {BETWEEN}", (start, end)),
        query(f"SELECT * FROM gold_author_daily WHERE {BETWEEN}", (start, end)),
        key="x",
        show_details=lambda picked: show_bar_details(picked, start, end),
        author_links=x_links,
        author_config=X_AUTHOR,
        note=(
            "The LLM reads each post's direction (it may be wrong); posts without a clear direction count "
            "as neutral."
        ),
    )


def trends_tab(start: str, end: str) -> None:
    recent_days = query(
        "SELECT DISTINCT market_date FROM gold_ticker_daily WHERE market_date <= ? "
        "ORDER BY market_date DESC LIMIT 2",
        (end,),
    ).market_date.dropna().tolist()

    def history(days: list[str]) -> pd.DataFrame:
        marks = ", ".join("?" for _ in days)
        return query(f"SELECT * FROM gold_ticker_daily WHERE market_date IN ({marks})", tuple(days))

    feed_ui.trends_tab(
        query(f"SELECT * FROM gold_ticker_daily WHERE {BETWEEN}", (start, end)),
        key="x", recent_days=recent_days, history=history,
    )


def classification_status(start: str, end: str) -> None:
    """X posts are classified while they're scraped; show the same status line Stocktwits has."""
    unclassified = int(query(
        "SELECT COUNT(*) AS n FROM bronze_tweets b LEFT JOIN silver_tips s ON s.tweet_id = b.tweet_id "
        f"WHERE s.tweet_id IS NULL AND b.{BETWEEN}",
        (start, end),
    ).n.iloc[0])
    if unclassified:
        st.caption(
            f"{unclassified:,} posts in this period couldn't be classified while they were scraped "
            "(LLM errors); they stay in Bronze as Unclassified."
        )
    else:
        st.caption("Every post is classified as it's scraped; none are waiting.")


def silver_tab(start: str, end: str) -> None:
    classification_status(start, end)
    st.caption("Silver holds classified posts; rejected ones show when **Tips only** is off.")
    silver = query(
        "SELECT posted_at, author, ticker, sentiment, entry_or_level, thesis, url, "
        "is_trading_tip, model FROM silver_tips "
        f"WHERE {BETWEEN} ORDER BY COALESCE(posted_at, processed_at) DESC",
        (start, end),
    )
    silver = analytics.format_timestamps(silver, ("posted_at",), settings.display_timezone())
    if silver.empty:
        st.info("No analyzed posts in this period.")
        return
    tips_only, authors, tickers, sentiments = feed_ui.silver_filters(
        key="x",
        authors=sorted(silver.author.dropna().unique()),
        tickers=sorted(silver.ticker.dropna().unique()),
        sentiments=feed_ui.SENTIMENTS,
    )
    view = silver
    if tips_only:
        view = view[view.is_trading_tip == 1]
    if authors:
        view = view[view.author.isin(authors)]
    if tickers:
        view = view[view.ticker.isin(tickers)]
    view = view[view.sentiment.fillna("neutral").isin(sentiments)]
    render_table(
        "silver_tips",
        x_links(view.drop(columns=["is_trading_tip"])),
        caption=f"{len(view)} of {len(silver)} posts",
        column_config=X_COLUMNS,
    )


def bronze_tab(start: str, end: str) -> None:
    rejected_only = feed_ui.bronze_rejected_only("x")
    bronze = _load_formatted_bronze(str(db_path()), start, end, settings.display_timezone(), rejected_only)
    if bronze.empty:
        st.info("No posts match this filter and date range.")
        return
    bronze = feed_ui.search(bronze, ("text", "author"), key="x")
    render_table("bronze_tweets", x_links(bronze), caption=f"{len(bronze)} raw posts", column_config=X_COLUMNS)


X_VIEW, ST_VIEW, TV_VIEW, VIEW_KEY = "X", "Stocktwits", "TradingView", "feed_view"


def main() -> None:
    """The Feed page: your X, Stocktwits and TradingView feeds as three views."""
    from trade_ideas.ui import views

    if not st.session_state.get("_app_shell"):
        st.set_page_config(page_title="Feed", page_icon="📈", layout="wide")
    views.show({X_VIEW: x_feed, ST_VIEW: _stocktwits_feed, TV_VIEW: _tradingview_feed}, key=VIEW_KEY)


def _stocktwits_feed() -> None:
    from trade_ideas.pages.stocktwits import feed

    feed.render()


def _tradingview_feed() -> None:
    from trade_ideas.pages.tradingview import ideas_page

    ideas_page.render()


def x_feed() -> None:
    """The X feed, shown as the Feed page's **X** view."""
    feed_ui.header("📈 X trading tips", "Your X feed, read in a browser and classified by your LLM:")
    prepare_database()
    start, end, label = date_window.choose_period(db_path())
    scrape_bar()
    kpis(start, end, label)
    gold, ideas, trends, silver, bronze, prices, runs = st.tabs(feed_ui.TAB_LABELS)
    with gold:
        gold_tab(start, end)
    with ideas:
        trade_ideas_ui.trade_ideas_tab(start, end, source="x", path=db_path(), render_table=render_table)
    with trends:
        trends_tab(start, end)
    with silver:
        silver_tab(start, end)
    with bronze:
        bronze_tab(start, end)
    with prices:
        feed_ui.prices_tab(
            query(f"SELECT * FROM gold_ticker_daily WHERE {BETWEEN}", (start, end)), key="x", path=db_path()
        )
    with runs:
        feed_ui.run_log(query("SELECT * FROM runs ORDER BY run_id DESC LIMIT 100"), key="runs", noun="scrape")


if __name__ == "__main__":
    main()
