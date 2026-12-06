"""Shared helpers for the Stocktwits Streamlit pages."""

from __future__ import annotations

import json
from contextlib import closing
from datetime import date, datetime
from pathlib import Path

import pandas as pd
import streamlit as st

import analytics
import dashboard
import medallion
import settings
import stocktwits_client
import stocktwits_store

DB_PATH = settings.database_path()
PERIOD_OPTIONS = analytics.PERIODS
CONNECTION_PAGE = "stocktwits_pages/connection.py"
BETWEEN = "market_date BETWEEN ? AND ?"
MESSAGE_COLUMNS = {
    "url": dashboard.LINK_COLUMN,
    "body": st.column_config.TextColumn(width="large"),
}
_MESSAGE_FIELDS = ["created_at", "username", "sentiment", "symbols", "body", "likes", "replies", "url"]


def db_path() -> Path:
    return settings.database_path()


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


def messages_for(
    start: str,
    end: str,
    symbols: list[str] | None = None,
    *,
    limit: int | None = None,
) -> pd.DataFrame:
    """Stored following-feed messages in a date range, optionally only those mentioning `symbols`."""
    sql = (
        "SELECT created_at, username, sentiment, symbols, body, likes, replies, url FROM st_messages "
        f"WHERE {BETWEEN} "
    )
    params: tuple = (start, end)
    if symbols is not None:
        normalized = [s.strip().upper() for s in symbols if s and s.strip()]
        if not normalized:
            return pd.DataFrame(columns=_MESSAGE_FIELDS)
        marks = ", ".join("?" for _ in normalized)
        sql += f"AND EXISTS (SELECT 1 FROM json_each(st_messages.symbols) WHERE UPPER(value) IN ({marks})) "
        params += tuple(normalized)
    sql += "ORDER BY message_id DESC"
    if limit is not None:
        sql += " LIMIT ?"
        params += (int(limit),)
    frame = dashboard.query(sql, params)
    frame = analytics.format_timestamps(frame, ("created_at",), settings.display_timezone())
    frame["symbols"] = frame.symbols.map(lambda raw: " ".join(f"${s}" for s in _symbols(raw)))
    return frame


def prepare_database() -> None:
    with closing(medallion.connect(db_path())) as database:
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
        st.caption("Run `python stocktwits_client.py login`.")
    st.stop()


def _data_date_bounds(today: date) -> tuple[date, date]:
    bounds = dashboard.query(
        "SELECT MIN(market_date) AS first_day, MAX(market_date) AS last_day FROM st_messages"
    ).iloc[0]
    first = date.fromisoformat(bounds.first_day) if pd.notna(bounds.first_day) else today
    last = date.fromisoformat(bounds.last_day) if pd.notna(bounds.last_day) else today
    return first, last


def _preset_dates(period: str, today: date, bounds: tuple[date, date]) -> tuple[date, date]:
    if period == "All time":
        return bounds
    start_s, end_s = analytics.resolve_range(period, today)
    return date.fromisoformat(start_s), date.fromisoformat(end_s)


def choose_period() -> tuple[str, str, str]:
    """Sidebar period and date-range picker; returns (start, end, label) in the market timezone."""
    tz_name = settings.market_timezone()
    today = datetime.now(medallion.market_tz()).date()
    bounds = _data_date_bounds(today)

    if "st_period_preset" not in st.session_state:
        params = {k: str(v) for k, v in st.query_params.items()}
        initial_period, initial_custom = analytics.parse_query_params(params, today, earliest=bounds[0])
        st.session_state.st_period_preset = initial_period
        if initial_custom is not None:
            st.session_state.st_created_from, st.session_state.st_created_to = initial_custom
        else:
            st.session_state.st_created_from, st.session_state.st_created_to = _preset_dates(
                initial_period, today, bounds
            )

    def _on_preset_change() -> None:
        chosen = st.session_state.st_period_preset
        if chosen != "Custom":
            st.session_state.st_created_from, st.session_state.st_created_to = _preset_dates(
                chosen, today, bounds
            )

    def _on_date_change() -> None:
        st.session_state.st_period_preset = "Custom"

    period = st.sidebar.radio(
        "Period",
        PERIOD_OPTIONS,
        key="st_period_preset",
        on_change=_on_preset_change,
    )
    created_from = st.sidebar.date_input("Created from", key="st_created_from", on_change=_on_date_change)
    created_to = st.sidebar.date_input("Created to", key="st_created_to", on_change=_on_date_change)

    custom = (created_from, created_to) if period == "Custom" else None
    start, end = analytics.resolve_range(period, today, custom)

    if period == "Custom":
        st.query_params["start"] = start
        st.query_params["end"] = end
        if "period" in st.query_params:
            del st.query_params["period"]
    else:
        for key in ("start", "end"):
            if key in st.query_params:
                del st.query_params[key]
        if period != "Last 7 days" or "period" in st.query_params:
            st.query_params["period"] = period

    st.sidebar.caption(
        f"Filters by message date in {tz_name} (today is {today.isoformat()}). "
        "Bookmarkable via `?start=YYYY-MM-DD&end=YYYY-MM-DD`."
    )
    if period == "All time":
        label = "All time"
    elif period == "Custom":
        label = f"{start} → {end}"
    else:
        label = f"{period} ({start} → {end})"
    return start, end, label
