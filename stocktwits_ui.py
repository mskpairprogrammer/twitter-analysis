"""Shared helpers for the Stocktwits Streamlit pages."""

from __future__ import annotations

import json
from contextlib import closing
from datetime import datetime

import pandas as pd
import streamlit as st

import analytics
import dashboard
import medallion
import settings
import stocktwits_client
import stocktwits_store

DB_PATH = settings.database_path()
PERIOD_OPTIONS = ["Today", "Last 7 days", "Last 30 days", "All time"]
CONNECTION_PAGE = "stocktwits_pages/connection.py"
BETWEEN = "market_date BETWEEN ? AND ?"
MESSAGE_COLUMNS = {
    "url": dashboard.LINK_COLUMN,
    "body": st.column_config.TextColumn(width="large"),
}


def _symbols(raw: str) -> list[str]:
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


def messages_for(start: str, end: str, symbols: list[str] | None = None) -> pd.DataFrame:
    """Stored following-feed messages in a date range, optionally only those mentioning `symbols`."""
    sql = (
        "SELECT created_at, username, sentiment, symbols, body, likes, replies, url FROM st_messages "
        f"WHERE {BETWEEN} "
    )
    params: tuple = (start, end)
    if symbols:
        marks = ", ".join("?" for _ in symbols)
        sql += f"AND EXISTS (SELECT 1 FROM json_each(st_messages.symbols) WHERE UPPER(value) IN ({marks})) "
        params += tuple(symbols)
    frame = dashboard.query(sql + "ORDER BY message_id DESC", params)
    frame = analytics.format_timestamps(frame, ("created_at",), settings.display_timezone())
    frame["symbols"] = frame.symbols.map(lambda raw: " ".join(f"${s}" for s in _symbols(raw)))
    return frame


def prepare_database() -> None:
    with closing(medallion.connect(DB_PATH)) as database:
        medallion.init_schema(database)
        stocktwits_store.ensure_schema(database)


def require_connection() -> None:
    """Stop the page with a pointer to the Connection page until Stocktwits is signed in."""
    if stocktwits_client.is_connected():
        return
    st.warning("Stocktwits isn't connected yet. Sign in once to start syncing.")
    try:
        st.page_link(CONNECTION_PAGE, label="Open the Connection page", icon="🔌")
    except Exception:  # noqa: BLE001 (running outside the multipage app)
        st.caption("Run `python stocktwits_client.py login`.")
    st.stop()


def choose_period() -> tuple[str, str, str]:
    """Sidebar period picker; returns (start, end, label) in the market timezone."""
    today = datetime.now(medallion.market_tz()).date()
    period = st.sidebar.radio("Period", PERIOD_OPTIONS, index=1, key="st_period")
    start, end = analytics.resolve_range(period, today)
    st.sidebar.caption(
        f"Filters by message date in {settings.market_timezone()} (today is {today.isoformat()})."
    )
    label = period if period == "All time" else f"{period} ({start} → {end})"
    return start, end, label
