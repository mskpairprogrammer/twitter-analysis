"""Shared layout for the X dashboard and the Stocktwits feed, so both pages look and work alike.

Each page supplies its own queries; this module draws the common parts: header, action bar, KPI row,
tab set, the Gold sentiment chart with drill-down and consensus tables, Trends, the Silver filter
bar, the Bronze search box and the run log.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import closing
from pathlib import Path

import pandas as pd
import streamlit as st

from trade_ideas.core import analytics
from trade_ideas.core import market_data
from trade_ideas.core import medallion
from trade_ideas.core import settings


def _dashboard():
    """dashboard.py imports this module, so import it lazily to avoid a half-initialised cycle."""
    from trade_ideas.pages.x import dashboard

    return dashboard

X_PROFILE = "https://x.com"
STOCKTWITS_PROFILE = "https://stocktwits.com"
SENTIMENTS = ["bullish", "bearish", "neutral"]
NET_SENTIMENT = st.column_config.ProgressColumn("net sentiment", min_value=-1.0, max_value=1.0, format="%.2f")
TIP_RATE = st.column_config.ProgressColumn("tip rate", min_value=0.0, max_value=1.0, format="%.2f")
# The same display names on both pages, whatever each source calls the column.
POST_TEXT = st.column_config.TextColumn("post text", width="large")
TICKERS = st.column_config.TextColumn("tickers")
POSTED = st.column_config.TextColumn("posted")
BRONZE_CLASSES = ["Rejected", "All posts"]


def profile_links(frame: pd.DataFrame, column: str, base_url: str) -> pd.DataFrame:
    """Turn handles in `column` into profile URLs (rendered by `author_column`)."""
    if frame.empty or column not in frame.columns:
        return frame
    out = frame.copy()
    out[column] = [
        f"{base_url}/{handle}" if (handle := str(value or "").strip().lstrip("@")) else None
        for value in out[column].tolist()
    ]
    return out


def author_column(label: str, base_url: str) -> st.column_config.LinkColumn:
    host = base_url.split("://", 1)[-1].replace(".", r"\.")
    return st.column_config.LinkColumn(label, display_text=rf"https://{host}/(.+)")


TAB_LABELS = [
    "🥇 Gold · insights", "💡 Top ideas", "📊 Trends", "🥈 Silver · tips", "🥉 Bronze · raw posts",
    "💲 Prices", "⚙️ Runs",
]


def header(title: str, source_note: str) -> None:
    st.title(title)
    st.caption(
        f"{source_note} 🥉 bronze (raw posts) → 🥈 silver (classified tips) → 🥇 gold (daily ticker "
        "sentiment). Not financial advice."
    )


def action_bar(buttons: Sequence[tuple[str, str, str, bool]], status: str) -> str | None:
    """A row of action buttons `(label, key, help, primary)` and a status caption; returns the clicked key."""
    flash = st.session_state.pop("feed_flash", None)
    if flash:
        st.success(flash)
    columns = st.columns([1] * len(buttons) + [4])
    clicked = None
    for column, (label, key, help_text, primary) in zip(columns, buttons):
        if column.button(label, key=key, help=help_text, type="primary" if primary else "secondary"):
            clicked = key
    columns[-1].caption(status)
    return clicked


def flash(message: str) -> None:
    """Show `message` above the action bar after the next rerun."""
    st.session_state["feed_flash"] = message


def kpi_row(label: str, *, raw: int, analyzed: int, tips: int, bullish: int, bearish: int) -> None:
    st.caption(f"Showing: **{label}**")
    columns = st.columns(5)
    columns[0].metric("🥉 Raw posts", raw)
    columns[1].metric("🥈 Analyzed", analyzed)
    columns[2].metric("💡 Trading tips", tips)
    columns[3].metric("Bullish", bullish)
    columns[4].metric("Bearish", bearish)


def gold_tab(
    daily: pd.DataFrame,
    authors_daily: pd.DataFrame,
    *,
    key: str,
    show_details: Callable[[list[tuple[str, str | None]]], None],
    author_links: Callable[[pd.DataFrame], pd.DataFrame],
    author_config: st.column_config.LinkColumn,
    neutral_label: str = "neutral",
    note: str | None = None,
    consensus_table: str = "ticker_consensus",
    author_table: str = "author_activity",
) -> None:
    """Sentiment chart with click-through details, then ticker consensus and author activity.

    `consensus_table` / `author_table` are the render_table ids that keep each page's saved column order.
    """
    if note:
        st.caption(note)
    tickers = analytics.ticker_summary(daily)
    if tickers.empty:
        st.info("No trading tips in this period.")
        return

    st.subheader("Sentiment by ticker")
    total = len(tickers)
    top_n = st.slider("Top N tickers", 1, total, min(15, total), key=f"{key}_top_n") if total > 1 else total
    event = st.altair_chart(
        _dashboard().build_sentiment_chart(tickers.head(top_n), neutral_label=neutral_label),
        width="stretch", on_select="rerun", key=f"{key}_sentiment_chart",
    )
    picked = _dashboard().parse_bar_selection(event)
    if picked:
        show_details(picked)
    else:
        st.caption("Click any bar segment to see the underlying trading tips (Shift+click for multiple).")

    left, right = st.columns(2)
    with left:
        st.subheader("Ticker consensus")
        consensus_config: dict = {"net_sentiment": NET_SENTIMENT}
        if neutral_label != "neutral":
            consensus_config["neutral"] = st.column_config.NumberColumn(neutral_label)
        _dashboard().render_table(
            consensus_table, tickers,
            caption=f"net sentiment = (bullish − bearish) / tips, from −1 to +1; {neutral_label} counts in tips",
            column_config=consensus_config,
        )
    with right:
        st.subheader("Author activity")
        _dashboard().render_table(
            author_table, author_links(analytics.author_summary(authors_daily)),
            caption="tip rate = trading tips / posts",
            column_config={"author": author_config, "tip_rate": TIP_RATE},
        )


def details_header(picked: list[tuple[str, str | None]], key: str) -> bool:
    """Heading for the clicked bar segment(s); returns True when every sentiment should be shown."""
    chosen = sorted({ticker for ticker, _ in picked})
    if len(picked) == 1:
        ticker, sentiment = picked[0]
        heading = f"Details · {ticker}" + (f" ({sentiment})" if sentiment else "")
        toggle = f"Show all sentiments for {ticker}"
    else:
        heading = f"Details · {', '.join(chosen)}"
        toggle = "Show all sentiments for selected tickers"
    left, right = st.columns([3, 2])
    left.markdown(f"#### {heading}")
    return right.checkbox(toggle, value=False, key=f"{key}_details_all_sentiments")


def details_caption(count: int) -> str:
    return f"{count} matching trading tip{'s' if count != 1 else ''} · click empty chart space to clear"


def trends_tab(
    daily: pd.DataFrame, *, key: str, recent_days: list[str], history: Callable[[list[str]], pd.DataFrame],
) -> None:
    if daily.empty:
        st.info("No trading tips in this period.")
        return

    st.subheader("Net sentiment over time")
    ranked = analytics.ticker_summary(daily).ticker.tolist()
    chosen = st.multiselect("Tickers", ranked, default=ranked[:5], key=f"{key}_trend_tickers")
    if not chosen:
        st.info("Select at least one ticker.")
    else:
        pivot = daily[daily.ticker.isin(chosen)].pivot(index="market_date", columns="ticker", values="net_sentiment")
        if len(pivot) < 2:
            st.info("Trend lines need at least two days of data in the selected period.")
        else:
            st.line_chart(pivot)

    st.subheader("What changed")
    if not recent_days:
        return
    if len(recent_days) < 2:
        st.info("Not enough history yet: movers compare against an earlier active day.")
        return
    latest = recent_days[0]
    moved, previous = analytics.movers(history(recent_days), latest)
    if previous is None:
        st.info("Not enough history yet: movers compare against an earlier active day.")
    elif moved.empty:
        st.info(f"No notable sentiment changes on {latest} versus {previous}.")
    else:
        st.caption(f"{latest} versus {previous}: new tickers, sign flips, and shifts of 0.5 or more")
        st.dataframe(moved, hide_index=True, width="stretch")


def silver_filters(
    *, key: str, authors: list[str], tickers: list[str], sentiments: list[str],
) -> tuple[bool, list[str], list[str], list[str]]:
    """Tips-only toggle plus Author / Ticker / Sentiment filters; returns the selections."""
    tips_col, author_col, ticker_col, sentiment_col = st.columns([1, 2, 2, 2])
    tips_only = tips_col.toggle("Tips only", value=True, key=f"{key}_tips_only")
    chosen_authors = author_col.multiselect("Author", authors, key=f"{key}_filter_author")
    chosen_tickers = ticker_col.multiselect("Ticker", tickers, key=f"{key}_filter_ticker")
    chosen_sentiments = sentiment_col.multiselect(
        "Sentiment", sentiments, default=sentiments, key=f"{key}_filter_sentiment"
    )
    return tips_only, chosen_authors, chosen_tickers, chosen_sentiments


def bronze_rejected_only(key: str) -> bool:
    """The Bronze classification filter; True = show only posts the LLM rejected from Silver."""
    st.caption("Every stored post is kept here, including posts rejected from Silver.")
    return st.selectbox("Bronze classification", BRONZE_CLASSES, key=f"{key}_bronze_filter") == "Rejected"


def search(frame: pd.DataFrame, columns: Sequence[str], *, key: str) -> pd.DataFrame:
    """Free-text search over the given columns (Bronze tabs)."""
    text = st.text_input("Search post text or author", key=f"{key}_search").strip()
    if not text or frame.empty:
        return frame
    mask = pd.Series(False, index=frame.index)
    for column in columns:
        mask |= frame[column].astype(str).str.contains(text, case=False, regex=False)
    return frame[mask]


def run_log(runs: pd.DataFrame, *, key: str, noun: str) -> None:
    if runs.empty:
        st.info(f"No {noun}s recorded yet.")
        return
    failed = runs[runs.status == "error"]
    if not failed.empty:
        st.warning(f"{len(failed)} of the last {len(runs)} {noun}s failed. Latest: {failed.iloc[0].error}")
    _dashboard().render_table(
        key, analytics.format_timestamps(runs, ("started_at", "finished_at"), settings.display_timezone())
    )


def _last_two_closes(path: Path, symbols: list[str]) -> dict[str, tuple[float, float | None, str]]:
    """symbol -> (latest close, previous close, latest bar date) from the shared price cache."""
    if not symbols:
        return {}
    marks = ",".join("?" for _ in symbols)
    with closing(medallion.connect(path)) as db:
        market_data.ensure_schema(db)
        rows = db.execute(
            f"SELECT symbol, close, bar_date FROM price_bars WHERE symbol IN ({marks}) "
            "ORDER BY symbol, bar_date DESC",
            symbols,
        ).fetchall()
    out: dict[str, tuple[float, float | None, str]] = {}
    for symbol, close, day in rows:
        if symbol not in out:
            out[symbol] = (float(close), None, day)
        elif out[symbol][1] is None:
            latest, _, latest_day = out[symbol]
            out[symbol] = (latest, float(close), latest_day)
    return out


def prices_tab(daily: pd.DataFrame, *, key: str, path: Path) -> None:
    """Latest daily close and day change for every ticker mentioned in the period (Yahoo daily-bar cache)."""
    tickers = analytics.ticker_summary(daily)
    if tickers.empty:
        st.info("No trading tips in this period, so there are no tickers to price.")
        return
    symbols = market_data.normalize_symbols(tickers.ticker)
    button_col, note_col = st.columns([1, 4])
    if button_col.button("🔄 Refresh prices", key=f"{key}_refresh_prices", help="Download stale daily prices"):
        from trade_ideas.pages.edge import _common

        _common.refresh_prices(path, symbols, f"{key}_prices")
        st.rerun()
    note_col.caption(
        "Latest daily close per ticker mentioned in this period, from the price cache shared with the Edge "
        "pages (Yahoo Finance). Tickers Yahoo doesn't know stay blank."
    )
    from trade_ideas.pages.edge import _common

    _common.show_refresh_result(f"{key}_prices")
    closes = _last_two_closes(path, symbols)
    rows = []
    for row in tickers.itertuples(index=False):
        normalized = market_data.normalize_symbols([row.ticker])
        latest, previous, day = closes.get(normalized[0] if normalized else "", (None, None, None))
        rows.append({
            "ticker": row.ticker, "tips": int(row.tips), "net_sentiment": row.net_sentiment,
            "close": latest,
            "change_pct": (latest / previous - 1) * 100 if latest is not None and previous else None,
            "as_of": day,
        })
    frame = pd.DataFrame(rows)
    priced = int(frame.close.notna().sum())
    _dashboard().render_table(
        f"{key}_prices", frame,
        caption=f"{priced} of {len(frame)} tickers priced" + ("" if priced else " · click Refresh prices"),
        column_config={
            "net_sentiment": NET_SENTIMENT,
            "close": st.column_config.NumberColumn(format="%.2f"),
            "change_pct": st.column_config.NumberColumn("change % (day)", format="%.2f"),
        },
    )
