"""Streamlit dashboard over the bronze / silver / gold layers.

Run with: streamlit run dashboard.py
"""

from __future__ import annotations

from contextlib import closing
from datetime import datetime, timedelta

import pandas as pd
import streamlit as st

import analytics
import medallion
import settings

DB_PATH = settings.database_path()
SENTIMENT_COLORS = {"bullish": "#2ca02c", "bearish": "#d62728", "neutral": "#7f7f7f"}
LINK_COLUMN = st.column_config.LinkColumn("post", display_text="open")
BETWEEN = "market_date BETWEEN ? AND ?"


@st.cache_data(ttl=10)
def load(path: str, query: str, params: tuple = ()) -> pd.DataFrame:
    with closing(medallion.connect(path)) as database:
        return pd.read_sql_query(query, database, params=params)


def query(sql: str, params: tuple = ()) -> pd.DataFrame:
    return load(str(DB_PATH), sql, params)


def prepare_database() -> None:
    with closing(medallion.connect(DB_PATH)) as database:
        medallion.init_schema(database)


def choose_period() -> tuple[str, str, str]:
    tz_name = settings.market_timezone()
    today = datetime.now(medallion.market_tz()).date()
    period = st.sidebar.radio("Period", analytics.PERIODS, index=1)
    custom = None
    if period == "Custom":
        picked = st.sidebar.date_input("Dates", value=(today - timedelta(days=6), today))
        if len(picked) == 2:
            custom = picked
        elif len(picked) == 1:
            custom = (picked[0], picked[0])
    start, end = analytics.resolve_range(period, today, custom)
    st.sidebar.caption(
        f"Days are {tz_name} market days, based on each post's own timestamp "
        f"(today is {today.isoformat()})."
    )
    label = period if period != "Custom" else f"{start} → {end}"
    return start, end, label


def kpis(start: str, end: str, label: str) -> None:
    totals = query(
        "SELECT COALESCE(SUM(posts), 0) AS posts, COALESCE(SUM(analyzed), 0) AS analyzed, "
        "COALESCE(SUM(tips), 0) AS tips, COALESCE(SUM(bullish), 0) AS bullish, "
        f"COALESCE(SUM(bearish), 0) AS bearish FROM gold_daily_overview WHERE {BETWEEN}",
        (start, end),
    ).iloc[0]
    st.caption(f"Showing: **{label}**")
    columns = st.columns(5)
    columns[0].metric("🥉 Bronze posts", int(totals.posts))
    columns[1].metric("🥈 Silver analyzed", int(totals.analyzed))
    columns[2].metric("Trading tips", int(totals.tips))
    columns[3].metric("Bullish", int(totals.bullish))
    columns[4].metric("Bearish", int(totals.bearish))


def gold_tab(start: str, end: str) -> None:
    tickers = analytics.ticker_summary(
        query(f"SELECT * FROM gold_ticker_daily WHERE {BETWEEN}", (start, end))
    )
    if tickers.empty:
        st.info("No trading tips in this period.")
        return

    st.subheader("Sentiment by ticker")
    top = tickers.head(15).set_index("ticker")[["bullish", "bearish", "neutral"]]
    st.bar_chart(top, color=list(SENTIMENT_COLORS.values()), horizontal=True)

    left, right = st.columns(2)
    with left:
        st.subheader("Ticker consensus")
        st.caption("net sentiment = (bullish − bearish) / tips, from −1 to +1")
        st.dataframe(
            tickers,
            hide_index=True,
            width="stretch",
            column_config={
                "net_sentiment": st.column_config.ProgressColumn(
                    "net sentiment", min_value=-1.0, max_value=1.0, format="%.2f"
                )
            },
        )
    with right:
        st.subheader("Author activity")
        authors = analytics.author_summary(
            query(f"SELECT * FROM gold_author_daily WHERE {BETWEEN}", (start, end))
        )
        st.dataframe(
            authors,
            hide_index=True,
            width="stretch",
            column_config={
                "tip_rate": st.column_config.ProgressColumn(
                    "tip rate", min_value=0.0, max_value=1.0, format="%.2f"
                )
            },
        )


def trends_tab(start: str, end: str) -> None:
    daily = query(f"SELECT * FROM gold_ticker_daily WHERE {BETWEEN}", (start, end))
    if daily.empty:
        st.info("No trading tips in this period.")
        return

    st.subheader("Net sentiment over time")
    ranked = analytics.ticker_summary(daily).ticker.tolist()
    chosen = st.multiselect("Tickers", ranked, default=ranked[:5])
    if not chosen:
        st.info("Select at least one ticker.")
    else:
        pivot = daily[daily.ticker.isin(chosen)].pivot(
            index="market_date", columns="ticker", values="net_sentiment"
        )
        if len(pivot) < 2:
            st.info("Trend lines need at least two days of data in the selected period.")
        else:
            st.line_chart(pivot)

    st.subheader("What changed")
    latest = query(
        "SELECT MAX(market_date) AS latest FROM gold_ticker_daily WHERE market_date <= ?", (end,)
    ).latest.iloc[0]
    if latest is None or pd.isna(latest):
        return
    history = query("SELECT * FROM gold_ticker_daily WHERE market_date <= ?", (latest,))
    moved, previous = analytics.movers(history, latest)
    if previous is None:
        st.info("Not enough history yet: movers compare against an earlier active day.")
    elif moved.empty:
        st.info(f"No notable sentiment changes on {latest} versus {previous}.")
    else:
        st.caption(f"{latest} versus {previous}: new tickers, sign flips, and shifts of 0.5 or more")
        st.dataframe(moved, hide_index=True, width="stretch")


def silver_tab(start: str, end: str) -> None:
    silver = query(
        "SELECT market_date, author, ticker, sentiment, entry_or_level, thesis, url, "
        "is_trading_tip, model FROM silver_tips "
        f"WHERE {BETWEEN} ORDER BY COALESCE(posted_at, processed_at) DESC",
        (start, end),
    )
    if silver.empty:
        st.info("No analyzed posts in this period.")
        return

    left, middle, right = st.columns([2, 2, 1])
    sentiments = left.multiselect("Sentiment", list(SENTIMENT_COLORS), default=list(SENTIMENT_COLORS))
    tickers = middle.multiselect("Ticker", sorted(silver.ticker.dropna().unique()))
    tips_only = right.checkbox("Tips only", value=True)

    view = silver
    if tips_only:
        view = view[view.is_trading_tip == 1]
    if sentiments:
        if set(sentiments) == set(SENTIMENT_COLORS):
            view = view[view.sentiment.isin(sentiments) | view.sentiment.isna()]
        else:
            view = view[view.sentiment.isin(sentiments)]
    if tickers:
        view = view[view.ticker.isin(tickers)]

    st.caption(f"{len(view)} of {len(silver)} analyzed posts")
    st.dataframe(
        view.drop(columns=["is_trading_tip"]),
        hide_index=True,
        width="stretch",
        column_config={"url": LINK_COLUMN, "thesis": st.column_config.TextColumn(width="large")},
    )


def bronze_tab(start: str, end: str) -> None:
    bronze = query(
        "SELECT market_date, posted_at, scraped_at, author, text, url, feed_url FROM bronze_tweets "
        f"WHERE {BETWEEN} ORDER BY COALESCE(posted_at, scraped_at) DESC",
        (start, end),
    )
    if bronze.empty:
        st.info("No raw posts in this period.")
        return

    search = st.text_input("Search raw post text or author")
    if search:
        mask = bronze.text.str.contains(search, case=False, regex=False) | bronze.author.str.contains(
            search, case=False, regex=False
        )
        bronze = bronze[mask]
    st.caption(f"{len(bronze)} raw posts")
    st.dataframe(
        bronze,
        hide_index=True,
        width="stretch",
        column_config={"url": LINK_COLUMN, "text": st.column_config.TextColumn(width="large")},
    )


def runs_tab() -> None:
    runs = query("SELECT * FROM runs ORDER BY run_id DESC LIMIT 100")
    if runs.empty:
        st.info("No scraper runs recorded yet.")
        return
    failed = runs[runs.status == "error"]
    if not failed.empty:
        st.warning(f"{len(failed)} of the last {len(runs)} runs failed. Latest: {failed.iloc[0].error}")
    st.dataframe(runs, hide_index=True, width="stretch")


def main() -> None:
    st.set_page_config(page_title="X Trading Tips", page_icon="📈", layout="wide")
    st.title("📈 X trading tips")
    st.caption(
        "Medallion pipeline: 🥉 bronze (raw posts) → 🥈 silver (LLM-parsed tips) → 🥇 gold (daily aggregates). "
        "LLM output is not financial advice."
    )
    prepare_database()
    start, end, label = choose_period()
    kpis(start, end, label)
    gold, trends, silver, bronze, runs = st.tabs(
        ["🥇 Gold · insights", "📊 Trends", "🥈 Silver · parsed tips", "🥉 Bronze · raw posts", "⚙️ Runs"]
    )
    with gold:
        gold_tab(start, end)
    with trends:
        trends_tab(start, end)
    with silver:
        silver_tab(start, end)
    with bronze:
        bronze_tab(start, end)
    with runs:
        runs_tab()


main()
