"""Stocktwits symbol pulse page: live price, sentiment and volume for any ticker, plus the posts
about it from people you follow (your synced feed) and from the public stream."""

from __future__ import annotations

import html

import altair as alt
import pandas as pd
import streamlit as st

from trade_ideas.core import analytics
from trade_ideas.pages.x import dashboard
from trade_ideas.core import settings
from trade_ideas.stocktwits import stocktwits_client
from trade_ideas.ui import stocktwits_ui as ui

VOLUME_ORDER = ["now", "15m", "1D", "1W", "1M", "3M", "6M", "1Y", "ALL"]


@st.cache_data(ttl=60, show_spinner=False)
def fetch_pulse(symbol: str) -> dict:
    return stocktwits_client.call("get_symbol_pulse", symbol=symbol)


@st.cache_data(ttl=60, show_spinner=False)
def fetch_top_posts(symbol: str) -> list[dict]:
    result = stocktwits_client.call("get_symbol_messages", symbol=symbol, filter="top", limit=50)
    return result.get("messages") or []


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _post_url(post: dict) -> str | None:
    username = (post.get("user") or {}).get("username")
    post_id = post.get("id")
    if not username or not post_id:
        return None
    return f"https://stocktwits.com/{username}/message/{post_id}"


def show_pulse(pulse: dict) -> None:
    sentiment = pulse.get("sentiment") or {}
    volume = pulse.get("message_volume") or {}
    watchers = (pulse.get("watchers") or {}).get("count")
    price = pulse.get("price")
    change = pulse.get("change")
    delta = sentiment.get("delta")
    bull_pct = sentiment.get("bull_pct")

    st.subheader(f"${pulse.get('symbol')} · {pulse.get('title', '')}")
    quoted = analytics.format_timestamp(pulse.get("price_time"), settings.display_timezone())
    st.caption(f"{pulse.get('exchange', '')} · quote as of {quoted or 'unknown'}")
    columns = st.columns(5)
    columns[0].metric(
        "Price",
        f"{price:,.2f}" if _is_number(price) else "n/a",
        f"{change:+.2f}%" if _is_number(change) else None,
    )
    columns[1].metric(
        "Watchers",
        f"{watchers:,}" if isinstance(watchers, int) and not isinstance(watchers, bool) else "n/a",
    )
    columns[2].metric(
        "Sentiment",
        str(sentiment.get("label") or "n/a").title(),
        delta=round(delta, 1) if _is_number(delta) else None,
    )
    columns[3].metric("Bullish", f"{bull_pct:.0f}%" if _is_number(bull_pct) else "n/a")
    columns[4].metric(
        "Message volume",
        str(volume.get("label") or "n/a").title(),
        help=f"score {volume.get('score')}",
    )

    series = pd.DataFrame(pulse.get("volume") or [])
    if not series.empty and "timeframe" in series.columns:
        series["order"] = series.timeframe.map({name: idx for idx, name in enumerate(VOLUME_ORDER)})
        series = series.sort_values("order")
        left, right = st.columns(2)
        with left:
            if {"timeframe", "normalized_value", "normalized_label", "value"}.issubset(series.columns):
                st.markdown("#### Message volume by timeframe")
                chart = (
                    alt.Chart(series)
                    .mark_bar()
                    .encode(
                        x=alt.X("timeframe:N", sort=VOLUME_ORDER, title=None, axis=alt.Axis(labelAngle=0)),
                        y=alt.Y("normalized_value:Q", title="score (0-100)"),
                        tooltip=["timeframe", "normalized_label", "normalized_value", "value"],
                    )
                    .properties(height=240)
                )
                st.altair_chart(chart, width="stretch")
        with right:
            detail_cols = [c for c in ("timeframe", "value", "change", "normalized_label") if c in series.columns]
            if detail_cols:
                st.markdown("#### Volume detail")
                st.dataframe(series[detail_cols], hide_index=True, width="stretch")

    st.markdown("#### From people you follow")
    ui.prepare_database()
    symbol_name = str(pulse.get("symbol") or "").strip().upper()
    followed = ui.messages_for("0001-01-01", "9999-12-31", [symbol_name] if symbol_name else [], limit=50)
    if followed.empty:
        st.info(
            f"None of the posts synced from your following feed mention ${pulse.get('symbol')}. "
            "Sync on the Feed page to refresh."
        )
    else:
        dashboard.render_table(
            "st_pulse_followed",
            ui.with_author_links(followed),
            caption=f"{len(followed)} most recent from accounts you follow (your synced feed)",
            column_config=ui.MESSAGE_COLUMNS,
        )

    st.markdown("#### Most-engaged public posts (anyone on Stocktwits)")
    st.caption("Not limited to people you follow. Ranked by likes + replies + reshares; posts nobody reacted to are left out.")
    try:
        posts = ui.most_engaged(fetch_top_posts(pulse.get("symbol") or ""))
    except stocktwits_client.StocktwitsError as error:
        st.warning(f"Couldn't load public posts: {error}")
        return
    if not posts:
        st.info("No public posts with engagement yet for this symbol.")
        return
    table = pd.DataFrame(
        {
            "created_at": [analytics.format_timestamp(p.get("created_at"), settings.display_timezone()) for p in posts],
            "username": [(p.get("user") or {}).get("username") for p in posts],
            "sentiment": [p.get("sentiment") for p in posts],
            "body": [html.unescape(p.get("body") or "") for p in posts],
            "likes": [p.get("likes") for p in posts],
            "replies": [p.get("replies") for p in posts],
            "reshares": [p.get("reshares") for p in posts],
            "url": [_post_url(p) for p in posts],
        }
    )
    st.dataframe(ui.with_author_links(table), hide_index=True, width="stretch", column_config=ui.MESSAGE_COLUMNS)


def snapshots_section() -> None:
    """Stocktwits' own price snapshots, taken at every sync (the feed's Prices tab uses Yahoo closes)."""
    with st.expander("💲 Stocktwits price snapshots from your syncs"):
        prices = dashboard.query(
            "SELECT p.symbol, p.price, p.change_pct, p.quoted_at, p.captured_at FROM st_prices p "
            "JOIN (SELECT symbol, MAX(captured_at) AS captured_at FROM st_prices GROUP BY symbol) latest "
            "ON latest.symbol = p.symbol AND latest.captured_at = p.captured_at ORDER BY p.symbol"
        )
        if prices.empty:
            st.info("No price snapshots yet. They are taken for the most-mentioned symbols on every sync.")
            return
        prices = analytics.format_timestamps(prices, ("quoted_at", "captured_at"), settings.display_timezone())
        st.caption("Latest Stocktwits snapshot per symbol. Snapshots accumulate so calls can be scored later.")
        dashboard.render_table(
            "st_prices", prices,
            column_config={
                "price": st.column_config.NumberColumn(format="%.2f"),
                "change_pct": st.column_config.NumberColumn("change %", format="%.2f"),
            },
        )


def main() -> None:
    st.title("💓 Symbol pulse")
    st.caption("Live Stocktwits snapshot for any ticker, straight from MCP. Community sentiment is not financial advice.")
    ui.require_connection()
    with st.form("pulse_form"):
        left, right = st.columns([4, 1], vertical_alignment="bottom")
        symbol = left.text_input("Ticker", value=st.session_state.get("pulse_symbol", "SPY"), key="pulse_input")
        submitted = right.form_submit_button("Look up", type="primary")
    symbol = symbol.strip().lstrip("$").upper()
    if submitted or "pulse_symbol" not in st.session_state:
        st.session_state.pulse_symbol = symbol
    active = st.session_state.pulse_symbol
    if not active:
        st.info("Enter a ticker to look up.")
        return
    try:
        with st.spinner(f"Loading ${active}…"):
            pulse = fetch_pulse(active)
    except stocktwits_client.StocktwitsError as error:
        st.error(str(error))
        snapshots_section()
        return
    show_pulse(pulse)
    snapshots_section()


main()
