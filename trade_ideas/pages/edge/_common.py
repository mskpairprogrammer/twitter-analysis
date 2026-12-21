"""Shared helpers for the Edge pages."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from trade_ideas.pages.x import dashboard
from trade_ideas.edge import edge_store
from trade_ideas.core import market_data
from trade_ideas.core import medallion
from trade_ideas.edge import setups

AUTHOR_LINK = st.column_config.LinkColumn(
    "author", display_text=r"https://(?:x\.com|stocktwits\.com|www\.tradingview\.com/u)/([^/]+)")
POST_LINK = st.column_config.LinkColumn("post", display_text="open")


def page_setup(title: str, icon: str) -> Path:
    if not st.session_state.get("_app_shell"):
        st.set_page_config(page_title=title, page_icon=icon, layout="wide")
    path = dashboard.db_path()
    from contextlib import closing

    with closing(medallion.connect(path)) as db:
        medallion.init_schema(db)
        market_data.ensure_schema(db)
        edge_store.ensure_schema(db)
    return path


def bars_version(path: Path) -> tuple:
    """Cheap fingerprint of the cached bars, used to invalidate cached backtests."""
    from contextlib import closing

    with closing(medallion.connect(path)) as db:
        market_data.ensure_schema(db)
        return db.execute("SELECT COUNT(*), COALESCE(MAX(bar_date), '') FROM price_bars").fetchone()


def author_url(source: object, author: object) -> str | None:
    handle = str(author or "").strip().lstrip("@")
    if not handle:
        return None
    if source == "youtube":  # a person or a channel: YouTube's search for the exact name
        from urllib.parse import quote_plus

        return f"https://www.youtube.com/results?search_query={quote_plus(chr(34) + handle + chr(34))}"
    if source == "tradingview":
        return f"https://www.tradingview.com/u/{handle}/"
    return f"https://{'x' if source == 'x' else 'stocktwits'}.com/{handle}"


def with_author_links(frame: pd.DataFrame, source_col: str = "source") -> pd.DataFrame:
    if frame.empty or "author" not in frame.columns or source_col not in frame.columns:
        return frame
    out = frame.copy()
    out["author"] = [author_url(s, a) for s, a in zip(out[source_col], out["author"])]
    return out


def symbols_of(frame: pd.DataFrame, column: str = "ticker") -> list[str]:
    if frame.empty or column not in frame.columns:
        return []
    return market_data.normalize_symbols(s for s in map(setups.normalize_symbol, frame[column]) if s)


def refresh_prices(path: Path, symbols: list[str], key: str) -> None:
    """Download stale daily bars in parallel with a live progress bar and report what happened."""
    bar = st.progress(0.0, text="Checking cached price history…")

    def _progress(done: int, total: int, symbol: str) -> None:
        bar.progress(done / max(total, 1), text=f"Downloading prices: {done} / {total} ({symbol})…")

    summary = market_data.refresh(path, symbols, on_progress=_progress)
    bar.empty()
    if summary["fetched"] == 0 and not summary["failed"] and summary["skipped"] > 0:
        parts = [f"all {summary['skipped']} symbols already up to date"]
    else:
        parts = [f"{summary['fetched']} downloaded", f"{summary['skipped']} already cached"]
    if summary["deferred"]:
        parts.append(f"{summary['deferred']} remaining (click Refresh again)")
    st.session_state[f"{key}_refresh_msg"] = (", ".join(parts), summary["failed"])


def show_refresh_result(key: str) -> None:
    result = st.session_state.get(f"{key}_refresh_msg")
    if not result:
        return
    message, failed = result
    st.caption(f"Last price refresh: {message}.")
    if failed:
        with st.expander(f"{len(failed)} symbols could not be downloaded"):
            st.write(pd.DataFrame({"symbol": list(failed), "reason": list(failed.values())}))
