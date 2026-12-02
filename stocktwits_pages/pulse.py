"""Stocktwits symbol pulse page: live price, sentiment and volume for any ticker, plus the posts
about it from people you follow (your synced feed) and from the public stream."""

from __future__ import annotations

import html

import altair as alt
import pandas as pd
import streamlit as st

import analytics
import dashboard
import settings
import stocktwits_client
import stocktwits_ui as ui

VOLUME_ORDER = ["now", "15m", "1D", "1W", "1M", "3M", "6M", "1Y", "ALL"]


@st.cache_data(ttl=60, show_spinner=False)
def fetch_pulse(symbol: str) -> dict:
    return stocktwits_client.call("get_symbol_pulse", symbol=symbol)


@st.cache_data(ttl=60, show_spinner=False)
def fetch_top_posts(symbol: str) -> list[dict]:
    result = stocktwits_client.call("get_symbol_messages", symbol=symbol, filter="top", limit=50)
    return result.get("messages") or []


def show_pulse(pulse: dict) -> None:
    sentiment = pulse.get("sentiment") or {}
    volume = pulse.get("message_volume") or {}
    watchers = (pulse.get("watchers") or {}).get("count")
    change = pulse.get("change")

    st.subheader(f"${pulse.get('symbol')} · {pulse.get('title', '')}")
    quoted = analytics.format_timestamp(pulse.get("price_time"), settings.display_timezone())
    st.caption(f"{pulse.get('exchange', '')} · quote as of {quoted or 'unknown'}")
    columns = st.columns(5)
    columns[0].metric("Price", f"{pulse['price']:,.2f}" if pulse.get("price") is not None else "n/a",
                      f"{change:+.2f}%" if isinstance(change, (int, float)) else None)
    columns[1].metric("Watchers", f"{watchers:,}" if isinstance(watchers, int) else "n/a")
    delta = sentiment.get("delta")
    columns[2].metric(
        "Sentiment",
        str(sentiment.get("label", "n/a")).title(),
        delta=round(delta, 1) if isinstance(delta, (int, float)) else None,
    )
    columns[3].metric("Bullish", f"{sentiment['bull_pct']:.0f}%" if "bull_pct" in sentiment else "n/a")
    columns[4].metric("Message volume", str(volume.get("label", "n/a")).title(), help=f"score {volume.get('score')}")

    series = pd.DataFrame(pulse.get("volume") or [])
    if not series.empty:
        series["order"] = series.timeframe.map({name: idx for idx, name in enumerate(VOLUME_ORDER)})
        series = series.sort_values("order")
        left, right = st.columns(2)
        with left:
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
            st.markdown("#### Volume detail")
            st.dataframe(
                series[["timeframe", "value", "change", "normalized_label"]],
                hide_index=True,
                width="stretch",
            )

    st.markdown("#### From people you follow")
    ui.prepare_database()
    followed = ui.messages_for("0001-01-01", "9999-12-31", [pulse.get("symbol") or ""]).head(50)
    if followed.empty:
        st.info(
            f"None of the posts synced from your following feed mention ${pulse.get('symbol')}. "
            "Sync on the Feed page to refresh."
        )
    else:
        dashboard.render_table(
            "st_pulse_followed",
            followed,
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
            "url": [
                f"https://stocktwits.com/{(p.get('user') or {}).get('username')}/message/{p.get('id')}" for p in posts
            ],
        }
    )
    st.dataframe(table, hide_index=True, width="stretch", column_config=ui.MESSAGE_COLUMNS)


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
        return
    show_pulse(pulse)


main()
