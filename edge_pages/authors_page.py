"""Author scorecard: do the people you follow actually make money? Backtest + Follow/Fade/Mute tiers."""

from __future__ import annotations

import pandas as pd
import streamlit as st

import edge_store
import market_data
import scorecard
import settings
from edge_pages import _common

CFG = settings.edge()
VERDICT_ICONS = {"Follow": "✅ Follow", "Fade": "⛔ Fade", "Neutral": "➖ Neutral", "Insufficient data": "… Not enough data"}


@st.cache_data(ttl=60, show_spinner=False)
def _calls(db_path: str, version: tuple) -> pd.DataFrame:
    del version
    from pathlib import Path

    return scorecard.collect_calls(Path(db_path))


@st.cache_data(ttl=60, show_spinner=False)
def _outcomes(db_path: str, version: tuple, horizons: tuple[int, ...]) -> pd.DataFrame:
    from pathlib import Path

    path = Path(db_path)
    return scorecard.compute_outcomes(_calls(db_path, version), market_data.load_bars(path), list(horizons))


def main() -> None:
    path = _common.page_setup("Author scorecard", "🏆")
    st.title("🏆 Author scorecard")
    st.caption(
        "Every directional call (an X trading tip, or a Bullish/Bearish Stocktwits message about one symbol) "
        "is scored by the stock's forward return from the call-day close. Hit rate and average return are "
        "signed by the call's direction, so a bearish call on a stock that falls counts as a win. "
        "Past results do not guarantee future performance."
    )
    version = _common.bars_version(path)
    str_path = str(path)
    calls = _calls(str_path, version)
    if calls.empty:
        st.info("No directional X tips or Stocktwits messages with a single ticker yet.")
        return

    counts = calls.groupby("ticker").size().sort_values(ascending=False)
    top_left, top_right = st.columns([4, 1], vertical_alignment="bottom")
    top_left.caption(
        f"{len(calls):,} calls from {calls['author_key'].nunique():,} authors across {len(counts):,} tickers."
    )
    if top_right.button("🔄 Refresh price history", key="authors_refresh", width="stretch"):
        _common.refresh_prices(path, list(counts.index), "authors")
        st.rerun()
    _common.show_refresh_result("authors")

    horizons = tuple(int(h) for h in CFG["horizons"])
    c1, c2, c3 = st.columns(3)
    horizon = c1.selectbox(
        "Forward horizon (trading days)", horizons,
        index=horizons.index(int(CFG["scorecard_horizon"])) if int(CFG["scorecard_horizon"]) in horizons else 0,
        key="authors_horizon",
    )
    min_calls = c2.slider("Min scored calls", 1, 50, int(CFG["min_calls"]), key="authors_min_calls")
    source = c3.selectbox("Source", ["All", "x", "stocktwits"], key="authors_source")

    outcomes = _outcomes(str_path, version, horizons)
    covered = int(outcomes["has_bars"].sum())
    st.caption(
        f"Price history covers {covered:,} of {len(outcomes):,} calls "
        f"({covered / max(len(outcomes), 1):.0%}). Calls too recent for the {horizon}-day horizon are left out of the stats."
    )
    if covered == 0:
        st.warning("No price history cached yet — click **Refresh price history** to backtest these authors.")
        return

    card = scorecard.author_scorecard(outcomes, horizon, min_calls)
    if source != "All":
        card = card[card["source"] == source]
    prefs = edge_store.tiers(path)
    card = card.assign(tier=[edge_store.TIER_LABELS[prefs.get((s, k), "normal")] for s, k in zip(card.source, card.author_key)])
    card["verdict"] = card["verdict"].map(VERDICT_ICONS)
    verdict_filter = st.multiselect(
        "Verdict", list(VERDICT_ICONS.values()), default=[VERDICT_ICONS["Follow"], VERDICT_ICONS["Fade"], VERDICT_ICONS["Neutral"]],
        key="authors_verdicts",
    )
    view = card[card["verdict"].isin(verdict_filter)].assign(hit_rate=lambda f: f["hit_rate"].astype(float) * 100)
    st.dataframe(
        _common.with_author_links(
            view[["verdict", "tier", "source", "author", "scored", "calls", "hit_rate", "avg_return_pct",
                  "median_return_pct", "hit_low", "tickers"]]
        ),
        hide_index=True,
        width="stretch",
        column_config={
            "author": _common.AUTHOR_LINK,
            "hit_rate": st.column_config.ProgressColumn("hit rate", min_value=0.0, max_value=100.0, format="%.0f%%"),
            "avg_return_pct": st.column_config.NumberColumn(f"avg {horizon}d %", format="%+.2f"),
            "median_return_pct": st.column_config.NumberColumn(f"median {horizon}d %", format="%+.2f"),
            "hit_low": st.column_config.NumberColumn("hit rate lower bound", help="95% Wilson lower bound; > 0.5 means the edge is unlikely to be luck.", format="%.2f"),
            "scored": st.column_config.NumberColumn("calls scored"),
        },
    )

    st.subheader("Tier an author")
    st.caption("⭐ Tier 1 authors are highlighted for Gemini; 🔇 muted authors are excluded from consolidations and confluence.")
    if card.empty:
        return
    labels = [f"{r.author} ({r.source})" for r in card.itertuples(index=False)]
    pick = st.selectbox("Author", labels, key="authors_tier_pick")
    row = card.iloc[labels.index(pick)]
    current_tier = prefs.get((row["source"], row["author_key"]), "normal")
    tier = st.radio(
        "Tier", list(edge_store.TIERS), index=edge_store.TIERS.index(current_tier),
        format_func=edge_store.TIER_LABELS.get, horizontal=True, key="authors_tier_choice",
    )
    if st.button("Save tier", key="authors_tier_save"):
        edge_store.set_tier(path, row["source"], row["author_key"], tier)
        st.success(f"{row['author']} set to {edge_store.TIER_LABELS[tier]}.")
        st.rerun()


main()
