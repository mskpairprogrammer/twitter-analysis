"""Feeds > Feed > TradingView: new ideas from the TradingView authors you follow (tradingview/tv_scraper.py), laid
out like the X and Stocktwits views: title and note, the connection check, the shared period picker, a Read new
button with the last read, the KPI row and tabs.
"""

from __future__ import annotations

from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import streamlit as st

from trade_ideas.core import date_window, medallion, settings
from trade_ideas.tradingview import tv_connection, tv_scraper
from trade_ideas.ui import feed_ui

BADGES = {"long": "🟢 Long", "short": "🔴 Short"}
TV_PROFILE = "https://www.tradingview.com/u"
CONNECTIONS = "trade_ideas/pages/stocktwits/connection.py"
TAB_LABELS = ["💡 Ideas", "📊 By ticker", "🥉 All ideas", "⚙️ Runs"]
IDEA_COLUMNS = {
    "posted": feed_ui.POSTED,
    "author": feed_ui.author_column("author", TV_PROFILE),
    "ticker": feed_ui.TICKERS,
    "title": st.column_config.TextColumn("title", width="medium"),
    "text": feed_ui.POST_TEXT,
    "url": st.column_config.LinkColumn("idea", display_text="open"),
}


def _plain(text: str) -> str:
    return (text or "").replace("\\", "\\\\").replace("$", "\\$").replace("\n", "  \n")


def load(path: Path, days: int) -> pd.DataFrame:
    since = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat(timespec="seconds")
    with closing(medallion.connect(path)) as db:
        tv_scraper.ensure_schema(db)
        return pd.read_sql_query(
            "SELECT * FROM tv_ideas WHERE COALESCE(published_at, scraped_at) >= ? "
            "ORDER BY COALESCE(published_at, scraped_at) DESC", db, params=(since,))


def load_between(path: Path, start: str, end: str) -> pd.DataFrame:
    """Ideas published (or, without a publish time, read) on market days `start` to `end`, newest first."""
    with closing(medallion.connect(path)) as db:
        tv_scraper.ensure_schema(db)
        frame = pd.read_sql_query("SELECT * FROM tv_ideas ORDER BY COALESCE(published_at, scraped_at) DESC", db)
    if frame.empty:
        return frame
    stamps = pd.to_datetime(frame["published_at"].fillna(frame["scraped_at"]), utc=True, errors="coerce",
                            format="ISO8601")
    days = stamps.dt.tz_convert(medallion.market_tz()).dt.date.astype(str)
    return frame[(days >= str(start)[:10]) & (days <= str(end)[:10])].reset_index(drop=True)


def _go_to_connections() -> None:
    try:
        st.page_link(CONNECTIONS, label="Settings › Connections › TradingView ideas", icon="🔌")
    except Exception:  # noqa: BLE001 - outside the app shell there is no page to link
        st.caption("Settings › Connections › TradingView ideas.")


def status_line(path: Path) -> bool:
    """Like the Stocktwits view's connection check: say what's missing and where to fix it. True when signed in."""
    info = tv_scraper.session(path)
    if not info["signed_in"]:
        st.info("Not signed in to TradingView yet. Sign in once on Settings › Connections › TradingView ideas; after "
                "that the pipeline reads new ideas on its own.")
        _go_to_connections()
        return False
    if info["expired"]:
        st.warning("The TradingView session has expired: sign in again.")
        _go_to_connections()
    return True


def read_bar(path: Path) -> None:
    """The action bar: 🔄 Read new (the same read the pipeline does) and when the last read was."""
    last = tv_scraper.last_run(path)
    if last is None:
        stamp = "never"
    elif last["status"] == "error":
        stamp = f"{tv_connection.when(last['started_at'])} (failed: {last['error']})"
    else:
        stamp = f"{tv_connection.when(last['started_at'])} ({last['ideas_new']} new over {last['pages']} pages)"
    clicked = feed_ui.action_bar(
        [("🔄 Read new", "tv_read_new", "Read new ideas from the authors you follow in a hidden Chrome window "
                                         "(the same read the pipeline does)", True)],
        f"Last read: **{stamp}**",
    )
    if clicked is None:
        return
    with st.spinner("Reading new ideas from the authors you follow…"):
        result = tv_connection.read_now(path=path)
    if result.ok:
        feed_ui.flash(f"TradingView: {result.message}")
    else:
        st.session_state["tv_read_error"] = result.message
    st.rerun()


def kpis(frame: pd.DataFrame, label: str) -> None:
    """The shared KPI row: ideas read, ideas with their full text, ideas naming a ticker, long and short."""
    empty = frame.empty
    feed_ui.kpi_row(
        label, raw=len(frame), analyzed=0 if empty else int(frame["full_text"].fillna(0).astype(int).sum()),
        tips=0 if empty else int(frame["ticker"].notna().sum()),
        bullish=0 if empty else int((frame["direction"] == "long").sum()),
        bearish=0 if empty else int((frame["direction"] == "short").sum()),
    )
    st.caption("For TradingView, **Analyzed** counts ideas whose full description was read, **Trading tips** the ones "
               "naming a ticker, and **Bullish** / **Bearish** the authors' own Long / Short labels.")


def idea_card(row: dict) -> None:
    with st.container(border=True):
        picture, body = st.columns([2, 5])
        if row.get("image_url"):
            picture.image(row["image_url"], width="stretch")
        badge = BADGES.get(row.get("direction") or "", "⚪ Idea")
        ticker = row.get("ticker") or ""
        body.markdown(f"**{badge} · {_plain('$' + ticker) if ticker else ''}** · "
                      f"[{_plain(row.get('title') or 'idea')}]({row['url']})")
        counts = " · ".join(x for x in (
            f"💬 {int(row['comments'])}" if pd.notna(row.get("comments")) else "",
            f"🚀 {int(row['boosts'])}" if pd.notna(row.get("boosts")) else "") if x)
        body.caption(f"by {row['author']} · {tv_connection.when(row.get('published_at'))}"
                     + (f" · {row['symbol']}" if row.get("symbol") else "") + (f" · {counts}" if counts else ""))
        text = row.get("text") or ""
        body.markdown(_plain(text[:400] + ("…" if len(text) > 400 else "")))
        if len(text) > 400:
            with body.expander("Full text"):
                st.markdown(_plain(text))


def ideas_tab(frame: pd.DataFrame) -> None:
    """Cards, with the Side / Authors / word filters."""
    left, middle, right = st.columns([1, 2, 2])
    side = left.selectbox("Side", ("all", "long", "short", "no label"), key="tv_side")
    authors = sorted(frame["author"].dropna().unique()) if len(frame) else []
    chosen = middle.multiselect("Authors", authors, key="tv_authors")
    search = right.text_input("Symbol or word", placeholder="NVDA, gold, breakout…", key="tv_word").strip().lower()
    if frame.empty:
        st.info("No ideas in this period yet.")
        return
    if side == "no label":
        frame = frame[frame["direction"].isna()]
    elif side != "all":
        frame = frame[frame["direction"] == side]
    if chosen:
        frame = frame[frame["author"].isin(chosen)]
    if search:
        hay = (frame["ticker"].fillna("") + " " + frame["title"].fillna("") + " " + frame["text"].fillna("")).str.lower()
        frame = frame[hay.str.contains(search, regex=False)]
    if frame.empty:
        st.info("No ideas match.")
        return
    st.caption(f"{len(frame)} ideas" + (", the newest 100 shown" if len(frame) > 100 else ""))
    for row in frame.head(100).to_dict("records"):
        idea_card(row)


def by_ticker(frame: pd.DataFrame) -> pd.DataFrame:
    """Per ticker: ideas, long, short, net lean ((long - short) over the labelled ones) and the authors."""
    columns = ["ticker", "ideas", "long", "short", "net", "authors"]
    named = frame[frame["ticker"].notna()] if len(frame) else frame
    if named.empty:
        return pd.DataFrame(columns=columns)
    rows = []
    for ticker, group in named.groupby("ticker"):
        longs, shorts = int((group["direction"] == "long").sum()), int((group["direction"] == "short").sum())
        rows.append({"ticker": ticker, "ideas": len(group), "long": longs, "short": shorts,
                     "net": (longs - shorts) / (longs + shorts) if longs + shorts else 0.0,
                     "authors": ", ".join(sorted(group["author"].dropna().unique()))})
    return pd.DataFrame(rows, columns=columns).sort_values(["ideas", "ticker"], ascending=[False, True],
                                                            ignore_index=True)


def ticker_tab(frame: pd.DataFrame) -> None:
    table = by_ticker(frame)
    if table.empty:
        st.info("No ideas naming a ticker in this period.")
        return
    st.caption("Tickers your TradingView authors wrote about, with their own Long / Short labels.")
    st.dataframe(table, hide_index=True, width="stretch",
                 column_config={"net": feed_ui.NET_SENTIMENT, "ticker": feed_ui.TICKERS})


def all_ideas_tab(frame: pd.DataFrame) -> None:
    found = feed_ui.search(frame, ("text", "title", "author"), key="tv") if len(frame) else frame
    if found.empty:
        st.info("No ideas.")
        return
    view = found.assign(posted=[tv_connection.when(s) for s in found["published_at"]])
    view = feed_ui.profile_links(view, "author", TV_PROFILE)
    st.caption(f"{len(view)} ideas")
    st.dataframe(view[["posted", "author", "ticker", "direction", "title", "text", "url"]], hide_index=True,
                 width="stretch", column_config=IDEA_COLUMNS)


def runs_tab(path: Path) -> None:
    with closing(medallion.connect(path)) as db:
        tv_scraper.ensure_schema(db)
        runs = pd.read_sql_query("SELECT * FROM tv_runs ORDER BY id DESC LIMIT 100", db)
    feed_ui.run_log(runs, key="tv_runs", noun="read")


def render() -> None:
    """The TradingView feed, shown as the Feed page's **TradingView** view."""
    st.title("📐 TradingView ideas")
    st.caption("New ideas from the TradingView authors you follow, read in your own Chrome by the pipeline (or 🔄 Read "
               "new). The authors label each idea Long or Short themselves. Not financial advice.")
    path = settings.database_path()
    if error := st.session_state.pop("tv_read_error", None):
        st.error(error)
    if not status_line(path):
        return
    start, end, label = date_window.choose_period(path)
    read_bar(path)
    frame = load_between(path, start, end)
    kpis(frame, label)
    ideas, tickers, every, runs = st.tabs(TAB_LABELS)
    with ideas:
        ideas_tab(frame)
    with tickers:
        ticker_tab(frame)
    with every:
        all_ideas_tab(frame)
    with runs:
        runs_tab(path)


def main() -> None:
    if not st.session_state.get("_app_shell"):
        st.set_page_config(page_title="TradingView ideas", page_icon="📐", layout="wide")
    render()


if __name__ == "__main__":
    main()
