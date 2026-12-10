"""Shared helpers for the Stocktwits Streamlit pages."""

from __future__ import annotations

import json
from contextlib import closing

import pandas as pd
import streamlit as st

from trade_ideas.core import analytics
from trade_ideas.pages.x import dashboard
from trade_ideas.ui import feed_ui
from trade_ideas.core import medallion
from trade_ideas.core import settings
from trade_ideas.stocktwits import stocktwits_client
from trade_ideas.stocktwits import stocktwits_store

CONNECTION_PAGE = "trade_ideas/pages/stocktwits/connection.py"
BETWEEN = dashboard.BETWEEN
ST_AUTHOR_LINK = feed_ui.author_column("author", feed_ui.STOCKTWITS_PROFILE)
# Shown with the same names as the X page's columns.
MESSAGE_COLUMNS = {
    "created_at": feed_ui.POSTED,
    "username": ST_AUTHOR_LINK,
    "symbols": feed_ui.TICKERS,
    "url": dashboard.LINK_COLUMN,
    "body": feed_ui.POST_TEXT,
}
_MESSAGE_FIELDS = [
    "created_at", "username", "sentiment", "symbols", "body", "likes", "replies", "url",
    "effective_sentiment", "sentiment_source", "inferred_ticker",
    "is_trading_tip", "analysis_status", "analysis_model", "analysis_error",
]


def with_author_links(frame: pd.DataFrame, column: str = "username") -> pd.DataFrame:
    return feed_ui.profile_links(frame, column, feed_ui.STOCKTWITS_PROFILE)


def _symbols(raw: str) -> list[str]:
    if not raw or raw == "[]":
        return []
    try:
        return [str(s) for s in json.loads(raw)]
    except (TypeError, ValueError):
        return []


def most_engaged(posts: list[dict], limit: int = 15) -> list[dict]:
    """Posts with any reaction, most engaged first (ties: newest first)."""

    def engagement(post: dict) -> int:
        return sum(int(post.get(key) or 0) for key in ("likes", "replies", "reshares"))

    reacted = [post for post in posts if engagement(post) > 0]
    reacted.sort(key=lambda post: (engagement(post), post.get("created_at", "")), reverse=True)
    return reacted[:limit]


def _format_messages(frame: pd.DataFrame, tz_name: str | None = None) -> pd.DataFrame:
    timestamps = ["created_at"]
    if "analyzed_at" in frame.columns:
        timestamps.append("analyzed_at")
    frame = analytics.format_timestamps(frame, timestamps, tz_name or settings.display_timezone())
    frame["symbols"] = [" ".join(f"${s}" for s in _symbols(raw)) for raw in frame["symbols"].tolist()]
    return frame


@st.cache_data(ttl=30, show_spinner=False)
def _load_formatted_messages(path: str, sql: str, params: tuple, tz_name: str) -> pd.DataFrame:
    with closing(medallion.connect(path)) as database:
        frame = pd.read_sql_query(sql, database, params=params)
    return _format_messages(frame, tz_name)


def clear_cache() -> None:
    _load_formatted_messages.clear()


def sentiment_for_symbol(row: pd.Series, symbol: str) -> str:
    value = row["sentiment"]
    if pd.isna(value) and pd.notna(row["inferred_ticker"]) and row["inferred_ticker"] == symbol:
        value = row["effective_sentiment"]
    if isinstance(value, str) and value in ("Bullish", "Bearish"):
        return value.lower()
    return "unknown"


def bronze_messages_for(start: str, end: str, *, rejected_only: bool = False) -> pd.DataFrame:
    """Raw messages and their classification, including posts excluded from Silver."""
    sql = (
        "SELECT m.created_at, m.username, m.sentiment, m.symbols, m.body, m.likes, m.replies, m.url, "
        "CASE WHEN a.status = 'error' THEN 'Error' "
        "WHEN a.status = 'classified' AND a.is_trading_tip = 1 THEN 'Actionable' "
        "WHEN a.status = 'classified' AND a.is_trading_tip = 0 THEN 'Rejected' "
        "ELSE 'Unclassified' END AS classification, "
        "a.model AS analysis_model, a.analyzed_at, a.error AS analysis_error "
        "FROM st_messages m LEFT JOIN st_message_analysis a ON a.message_id = m.message_id "
        f"WHERE m.{BETWEEN} "
    )
    if rejected_only:
        sql += "AND a.status = 'classified' AND a.is_trading_tip = 0 "
    sql += "ORDER BY m.created_at DESC, m.message_id DESC"
    return _load_formatted_messages(str(dashboard.db_path()), sql, (start, end), settings.display_timezone())


def messages_for(
    start: str,
    end: str,
    symbols: list[str] | None = None,
    *,
    limit: int | None = None,
    actionable_only: bool = False,
) -> pd.DataFrame:
    """Stored messages in a date range, optionally filtered by symbol or actionable analysis."""
    sql = (
        "SELECT m.created_at, m.username, m.sentiment, m.symbols, m.body, m.likes, m.replies, m.url, "
        "m.effective_sentiment, m.sentiment_source, m.inferred_ticker, "
        "m.is_trading_tip, m.analysis_status, m.analysis_model, m.analysis_error FROM silver_st_messages m "
        f"WHERE {BETWEEN} "
    )
    params: tuple = (start, end)
    if symbols is not None:
        normalized = [s.strip().upper() for s in symbols if s and s.strip()]
        if not normalized:
            return pd.DataFrame(columns=_MESSAGE_FIELDS)
        marks = ", ".join("?" for _ in normalized)
        sql += f"AND EXISTS (SELECT 1 FROM json_each(m.symbols) WHERE UPPER(value) IN ({marks})) "
        params += tuple(normalized)
    if actionable_only:
        sql += "AND m.analysis_status = 'classified' AND m.is_trading_tip = 1 "
    sql += "ORDER BY m.message_id DESC"
    if limit is not None:
        sql += " LIMIT ?"
        params += (int(limit),)
    return _load_formatted_messages(str(dashboard.db_path()), sql, params, settings.display_timezone())


def prepare_database() -> None:
    with closing(medallion.connect(dashboard.db_path())) as database:
        medallion.init_schema(database)
        stocktwits_store.ensure_schema(database)
        stocktwits_store.reap_stale_syncs(database)


def require_connection() -> None:
    """Stop the page with a pointer to the Connection page until Stocktwits is signed in."""
    if stocktwits_client.is_connected():
        return
    st.warning("Stocktwits isn't connected yet. Sign in once to start syncing.")
    try:
        st.page_link(CONNECTION_PAGE, label="Open the Connection page", icon="🔌")
    except Exception:  # noqa: BLE001 (running outside the multipage app)
        st.caption("Run `python -m trade_ideas.stocktwits.stocktwits_client login`.")
    st.stop()
