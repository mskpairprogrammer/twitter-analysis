"""Streamlit dashboard over the bronze / silver / gold layers.

Run with: streamlit run dashboard.py
"""

from __future__ import annotations

import json
import os
from contextlib import closing
from datetime import date, datetime
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

import analytics
import medallion
import settings
import trade_ideas_ui

DB_PATH = settings.database_path()
PREFS_PATH = settings.resolve_path(os.getenv("DASHBOARD_PREFS", "").strip() or "dashboard_prefs.json")
SENTIMENT_COLORS = {"bullish": "#2ca02c", "bearish": "#d62728", "neutral": "#7f7f7f"}
LINK_COLUMN = st.column_config.LinkColumn("post", display_text="open")
X_AUTHOR_LINK = st.column_config.LinkColumn("author", display_text=r"https://x\.com/(.+)")
BETWEEN = "market_date BETWEEN ? AND ?"


def with_x_author_links(frame: pd.DataFrame, column: str = "author") -> pd.DataFrame:
    if frame.empty or column not in frame.columns:
        return frame
    out = frame.copy()
    out[column] = [
        f"https://x.com/{h}" if (h := str(a or "").strip().lstrip("@")) else None
        for a in out[column].tolist()
    ]
    return out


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
def _load_formatted_bronze(path: str, start: str, end: str, tz_name: str) -> pd.DataFrame:
    with closing(medallion.connect(path)) as database:
        frame = pd.read_sql_query(
            "SELECT market_date, posted_at, scraped_at, author, text, url, feed_url FROM bronze_tweets "
            f"WHERE {BETWEEN} ORDER BY COALESCE(posted_at, scraped_at) DESC",
            database,
            params=(start, end),
        )
    return analytics.format_timestamps(frame, ("posted_at", "scraped_at"), tz_name)


def prepare_database() -> None:
    with closing(medallion.connect(db_path())) as database:
        medallion.init_schema(database)


def _data_date_bounds(today: date) -> tuple[date, date]:
    bounds = query(
        "SELECT MIN(market_date) AS first_day, MAX(market_date) AS last_day FROM bronze_tweets"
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
    tz_name = settings.market_timezone()
    today = datetime.now(medallion.market_tz()).date()
    bounds = _data_date_bounds(today)

    if "period_preset" not in st.session_state:
        saved_period = st.session_state.get("x_period_state")
        if saved_period is not None:
            st.session_state.period_preset, st.session_state.created_from, st.session_state.created_to = saved_period
        else:
            params = {k: str(v) for k, v in st.query_params.items()}
            initial_period, initial_custom = analytics.parse_query_params(params, today, earliest=bounds[0])
            st.session_state.period_preset = initial_period
            if initial_custom is not None:
                st.session_state.created_from, st.session_state.created_to = initial_custom
            else:
                st.session_state.created_from, st.session_state.created_to = _preset_dates(
                    initial_period, today, bounds
                )

    def _on_preset_change() -> None:
        chosen = st.session_state.period_preset
        if chosen != "Custom":
            st.session_state.created_from, st.session_state.created_to = _preset_dates(
                chosen, today, bounds
            )

    def _on_date_change() -> None:
        st.session_state.period_preset = "Custom"

    period = st.sidebar.radio(
        "Period",
        analytics.PERIODS,
        key="period_preset",
        on_change=_on_preset_change,
    )
    created_from = st.sidebar.date_input("Created from", key="created_from", on_change=_on_date_change)
    created_to = st.sidebar.date_input("Created to", key="created_to", on_change=_on_date_change)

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
        f"Filters by post creation date in {tz_name} (today is {today.isoformat()}). "
        "Bookmarkable via `?start=YYYY-MM-DD&end=YYYY-MM-DD`."
    )
    if period == "All time":
        label = "All time"
    elif period == "Custom":
        label = f"{start} → {end}"
    else:
        label = f"{period} ({start} → {end})"
    st.session_state["x_period_state"] = (period, created_from, created_to)
    st.session_state["x_date_window"] = {"start": start, "end": end, "label": label, "period": period}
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
    selected_tickers = sorted({ticker for ticker, _ in picked})
    placeholders = ", ".join("?" for _ in selected_tickers)
    details = query(
        "SELECT market_date, author, ticker, sentiment, entry_or_level, thesis, text, url, model "
        "FROM silver_tips "
        f"WHERE is_trading_tip = 1 AND {BETWEEN} AND ticker IN ({placeholders}) "
        "ORDER BY COALESCE(posted_at, processed_at) DESC",
        (start, end, *selected_tickers),
    )

    if len(picked) == 1:
        ticker, sentiment = picked[0]
        heading = f"Details · {ticker}" + (f" ({sentiment})" if sentiment else "")
        toggle_label = f"Show all sentiments for {ticker}"
    else:
        heading = f"Details · {', '.join(selected_tickers)}"
        toggle_label = "Show all sentiments for selected tickers"

    left, right = st.columns([3, 2])
    left.markdown(f"#### {heading}")
    show_all = right.checkbox(toggle_label, value=False, key="bar_details_all_sentiments")

    if not show_all:
        allowed = {(ticker, sentiment) for ticker, sentiment in picked if sentiment is not None}
        if allowed:
            mask = details.apply(lambda row: (row["ticker"], row["sentiment"]) in allowed, axis=1)
            details = details[mask]

    render_table(
        "bar_details",
        with_x_author_links(details),
        caption=(
            f"{len(details)} matching trading tip{'s' if len(details) != 1 else ''} · "
            "click empty chart space to clear"
        ),
        column_config={
            "author": X_AUTHOR_LINK,
            "url": LINK_COLUMN,
            "thesis": st.column_config.TextColumn(width="large"),
            "text": st.column_config.TextColumn("post text", width="large"),
        },
    )


def gold_tab(start: str, end: str) -> None:
    tickers = analytics.ticker_summary(
        query(f"SELECT * FROM gold_ticker_daily WHERE {BETWEEN}", (start, end))
    )
    if tickers.empty:
        st.info("No trading tips in this period.")
        return

    st.subheader("Sentiment by ticker")
    total = len(tickers)
    if total > 1:
        top_n = st.slider("Top N tickers", min_value=1, max_value=total, value=min(15, total))
    else:
        top_n = total
    top = tickers.head(top_n)
    event = st.altair_chart(
        build_sentiment_chart(top),
        width="stretch",
        on_select="rerun",
        key="sentiment_by_ticker",
    )
    picked = parse_bar_selection(event)
    if picked:
        show_bar_details(picked, start, end)
    else:
        st.caption("Click any bar segment to see the underlying trading tips (Shift+click for multiple).")

    left, right = st.columns(2)
    with left:
        st.subheader("Ticker consensus")
        render_table(
            "ticker_consensus",
            tickers,
            caption="net sentiment = (bullish − bearish) / tips, from −1 to +1",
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
        render_table(
            "author_activity",
            with_x_author_links(authors),
            column_config={
                "author": X_AUTHOR_LINK,
                "tip_rate": st.column_config.ProgressColumn(
                    "tip rate", min_value=0.0, max_value=1.0, format="%.2f"
                ),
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
    recent_days = query(
        "SELECT DISTINCT market_date FROM gold_ticker_daily WHERE market_date <= ? "
        "ORDER BY market_date DESC LIMIT 2",
        (end,),
    ).market_date.dropna().tolist()
    if not recent_days:
        return
    latest = recent_days[0]
    if len(recent_days) < 2:
        st.info("Not enough history yet: movers compare against an earlier active day.")
        return
    marks = ", ".join("?" for _ in recent_days)
    history = query(f"SELECT * FROM gold_ticker_daily WHERE market_date IN ({marks})", tuple(recent_days))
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

    render_table(
        "silver_tips",
        with_x_author_links(view.drop(columns=["is_trading_tip"])),
        caption=f"{len(view)} of {len(silver)} analyzed posts",
        column_config={
            "author": X_AUTHOR_LINK,
            "url": LINK_COLUMN,
            "thesis": st.column_config.TextColumn(width="large"),
        },
    )


def bronze_tab(start: str, end: str) -> None:
    bronze = _load_formatted_bronze(str(db_path()), start, end, settings.display_timezone())
    if bronze.empty:
        st.info("No raw posts in this period.")
        return

    search = st.text_input("Search raw post text or author")
    if search:
        mask = bronze.text.str.contains(search, case=False, regex=False) | bronze.author.str.contains(
            search, case=False, regex=False
        )
        bronze = bronze[mask]
    render_table(
        "bronze_tweets",
        with_x_author_links(bronze),
        caption=f"{len(bronze)} raw posts",
        column_config={
            "author": X_AUTHOR_LINK,
            "url": LINK_COLUMN,
            "text": st.column_config.TextColumn(width="large"),
        },
    )


def runs_tab() -> None:
    runs = query("SELECT * FROM runs ORDER BY run_id DESC LIMIT 100")
    if runs.empty:
        st.info("No scraper runs recorded yet.")
        return
    failed = runs[runs.status == "error"]
    if not failed.empty:
        st.warning(f"{len(failed)} of the last {len(runs)} runs failed. Latest: {failed.iloc[0].error}")
    display = analytics.format_timestamps(
        runs, ("started_at", "finished_at"), settings.display_timezone()
    )
    render_table("runs", display)


def main() -> None:
    if not st.session_state.get("_app_shell"):
        st.set_page_config(page_title="X Trading Tips", page_icon="📈", layout="wide")
    st.title("📈 X trading tips")
    st.caption(
        "Medallion pipeline: 🥉 bronze (raw posts) → 🥈 silver (LLM-parsed tips) → 🥇 gold (daily aggregates). "
        "LLM output is not financial advice."
    )
    prepare_database()
    start, end, label = choose_period()
    kpis(start, end, label)
    gold, ideas, trends, silver, bronze, runs = st.tabs(
        ["🥇 Gold · insights", "💡 Top ideas", "📊 Trends", "🥈 Silver · parsed tips", "🥉 Bronze · raw posts", "⚙️ Runs"]
    )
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
    with runs:
        runs_tab()


if __name__ == "__main__":
    main()
