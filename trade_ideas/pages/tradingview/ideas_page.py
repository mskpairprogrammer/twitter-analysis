"""Feeds > TradingView ideas: new ideas from the TradingView authors you follow (tradingview/tv_scraper.py)."""

from __future__ import annotations

from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import streamlit as st

from trade_ideas.core import analytics, medallion, settings
from trade_ideas.tradingview import tv_scraper

LOGIN_COMMAND = "python -m trade_ideas.tradingview.tv_scraper --login"
BADGES = {"long": "🟢 Long", "short": "🔴 Short"}


def _plain(text: str) -> str:
    return (text or "").replace("\\", "\\\\").replace("$", "\\$").replace("\n", "  \n")


def _when(stamp: str | None) -> str:
    if not stamp:
        return ""
    zone = analytics._zone(settings.display_timezone())
    return datetime.fromisoformat(stamp.replace("Z", "+00:00")).astimezone(zone).strftime("%b %d %I:%M %p")


def load(path: Path, days: int) -> pd.DataFrame:
    since = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat(timespec="seconds")
    with closing(medallion.connect(path)) as db:
        tv_scraper.ensure_schema(db)
        return pd.read_sql_query(
            "SELECT * FROM tv_ideas WHERE COALESCE(published_at, scraped_at) >= ? "
            "ORDER BY COALESCE(published_at, scraped_at) DESC", db, params=(since,))


def status_line(path: Path) -> None:
    last = tv_scraper.last_run(path)
    info = tv_scraper.session(path)
    if not info["signed_in"]:
        st.info("Not signed in to TradingView yet. Sign in once on the connection page; after that the pipeline "
                "reads new ideas on its own.")
        st.page_link("trade_ideas/pages/tradingview/connection.py", label="TradingView connection", icon="📐")
        return
    if info["expired"]:
        st.warning("The TradingView session has expired: sign in again.")
        st.page_link("trade_ideas/pages/tradingview/connection.py", label="TradingView connection", icon="📐")
    if last is None:
        st.caption("Signed in; no read yet. The pipeline's TradingView step will run it.")
    elif last["status"] == "error":
        st.warning(f"The last read failed ({_when(last['started_at'])}): {last['error']}")
    else:
        st.caption(f"Last read {_when(last['started_at'])}: {last['ideas_new']} new ideas over {last['pages']} pages.")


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
        body.caption(f"by {row['author']} · {_when(row.get('published_at'))}"
                     + (f" · {row['symbol']}" if row.get("symbol") else "") + (f" · {counts}" if counts else ""))
        text = row.get("text") or ""
        body.markdown(_plain(text[:400] + ("…" if len(text) > 400 else "")))
        if len(text) > 400:
            with body.expander("Full text"):
                st.markdown(_plain(text))


def main() -> None:
    if not st.session_state.get("_app_shell"):
        st.set_page_config(page_title="TradingView ideas", page_icon="📐", layout="wide")
    st.title("📐 TradingView ideas")
    st.caption("New ideas from the TradingView authors you follow, read by the pipeline like the X feed. "
               "TradingView labels each idea Long or Short itself.")
    path = settings.database_path()
    status_line(path)
    left, middle, right, far = st.columns([1, 1, 2, 2])
    days = left.selectbox("Last", (1, 3, 7, 30, 90), index=2, format_func=lambda d: f"{d} day{'s' if d > 1 else ''}")
    side = middle.selectbox("Side", ("all", "long", "short", "no label"))
    frame = load(path, int(days))
    authors = sorted(frame["author"].dropna().unique()) if len(frame) else []
    chosen = right.multiselect("Authors", authors)
    search = far.text_input("Symbol or word", placeholder="NVDA, gold, breakout…").strip().lower()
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
        st.write("No ideas in this window yet.")
        return
    longs, shorts = int((frame["direction"] == "long").sum()), int((frame["direction"] == "short").sum())
    st.caption(f"{len(frame)} ideas · {longs} long · {shorts} short")
    top = frame["ticker"].dropna().value_counts().head(8)
    if len(top):
        st.caption("Most ideas: " + _plain(" · ".join(f"${t} ({n})" for t, n in top.items())))
    for row in frame.head(100).to_dict("records"):
        idea_card(row)


main()
