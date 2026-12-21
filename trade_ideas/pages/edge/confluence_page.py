"""Confluence: group recent X, Stocktwits and YouTube calls by market — who agrees, who's early, who's the crowd."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import streamlit as st

from trade_ideas.core import market_data
from trade_ideas.core import medallion
from trade_ideas.edge import scorecard
from trade_ideas.pages.edge import _common


@st.cache_data(ttl=60, show_spinner=False)
def _verdicts(db_path: str, version: tuple) -> dict:
    del version
    path = Path(db_path)
    outcomes = scorecard.compute_outcomes(scorecard.backtest_calls(path), market_data.load_bars(path))
    return scorecard.verdict_map(scorecard.author_scorecard(outcomes))


@st.cache_data(ttl=60, show_spinner=False)
def _dossier(db_path: str, version: tuple, days: int, today: str):
    from datetime import date

    return scorecard.load_dossier(
        Path(db_path), days=days, as_of=date.fromisoformat(today), verdicts=_verdicts(db_path, version)
    )


def main() -> None:
    path = _common.page_setup("Confluence", "🧩")
    st.title("🧩 Ticker confluence")
    st.markdown(
        "**Spot tickers where multiple independent authors agree — or where proven winners disagree with the crowd:**\n"
        "- **unique authors**: each account gets 1 vote per ticker so spam can't fake consensus.\n"
        "- **Follow net**: net bullish minus bearish votes from **✅ Follow** authors on your Author Scorecard.\n"
        "- **sources agree**: how many of X, Stocktwits, YouTube and TradingView lean the consensus way. YouTube "
        "votes are each channel's view in its summarized videos, TradingView votes the authors' own Long / Short "
        "labels; SPY, SPX, ES and the S&P 500 count as one market.\n"
        "- **flags**: highlights **All 3 (or 4) sources agree** (3 or more agree and none leans the other way; "
        "also sent as an alert), **Sources split** (one source "
        "clearly up while another is clearly down), **Smart vs crowd divergence**, **Unanimous** setups, "
        "and **Mention spikes**."
    )
    days = st.radio("Window", [1, 3, 7], index=1, horizontal=True, format_func=lambda d: f"Last {d} day{'s' if d > 1 else ''}",
                    key="confluence_days")
    today = datetime.now(medallion.market_tz()).date().isoformat()
    frame = _dossier(str(path), _common.bars_version(path), int(days), today)
    if frame.empty:
        st.info("No directional calls in this window.")
        return
    flagged_only = st.checkbox("Only tickers with flags", value=False, key="confluence_flagged")
    view = frame[frame["flags"] != ""] if flagged_only else frame
    st.caption(f"{len(view)} of {len(frame)} tickers · velocity = calls/day vs the prior 14-day daily average.")
    st.dataframe(
        view,
        hide_index=True,
        width="stretch",
        column_config={
            "ticker": st.column_config.TextColumn("market"),
            "authors": st.column_config.NumberColumn("unique authors"),
            "sources_agree": st.column_config.NumberColumn("sources agree", help="Of X, Stocktwits, YouTube and "
                                                           "TradingView, how many have a net vote on the consensus "
                                                           "side."),
            "sources_against": st.column_config.NumberColumn("sources against",
                                                             help="Sources whose net vote leans the other way."),
            "bull_authors": st.column_config.NumberColumn("bullish"),
            "bear_authors": st.column_config.NumberColumn("bearish"),
            "x_net": st.column_config.NumberColumn("X net"),
            "st_net": st.column_config.NumberColumn("Stocktwits net"),
            "yt_net": st.column_config.NumberColumn("YouTube net"),
            "tv_net": st.column_config.NumberColumn("TradingView net"),
            "follow_net": st.column_config.NumberColumn("Follow net"),
            "velocity": st.column_config.NumberColumn("velocity ×", format="%.1f"),
        },
    )


main()
