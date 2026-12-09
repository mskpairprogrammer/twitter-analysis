"""Signal lab: test which features actually predict forward returns instead of guessing."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

import market_data
import scorecard
import settings
from edge_pages import _common

CFG = settings.edge()
BENCHMARK = str(CFG.get("benchmark") or "SPY").upper()


@st.cache_data(ttl=60, show_spinner=False)
def _featured_outcomes(db_path: str, version: tuple, horizons: tuple[int, ...]) -> pd.DataFrame:
    del version
    path = Path(db_path)
    calls = scorecard.backtest_calls(path)
    if calls.empty:
        return calls
    universe = scorecard.collect_calls(path)
    scores = scorecard.collect_scores(path)
    outcomes = scorecard.compute_outcomes(calls, market_data.load_bars(path), list(horizons))
    return scorecard.add_features(outcomes, universe, scores)


def main() -> None:
    path = _common.page_setup("Signal lab", "🧪")
    st.title("🧪 Signal lab")
    st.markdown(
        "**See which signals actually predict winning trades in your own feed:**\n"
        "1. Click **🔄 Refresh price history** if needed.\n"
        "2. Look at **lift vs baseline** — positive (`+pp`) means that signal beats your feed's average win rate; negative (`-pp`) means it underperforms."
    )
    version = _common.bars_version(path)
    horizons = tuple(int(h) for h in CFG["horizons"])
    featured = _featured_outcomes(str(path), version, horizons)
    if featured.empty:
        st.info("No directional calls yet.")
        return

    counts = featured.groupby("ticker").size().sort_values(ascending=False)
    top_left, top_right = st.columns([4, 1], vertical_alignment="bottom")
    top_left.caption(f"{len(featured):,} clustered calls across {len(counts):,} tickers.")
    if top_right.button("🔄 Refresh price history", key="siglab_refresh", width="stretch"):
        _common.refresh_prices(path, [BENCHMARK, *counts.index.tolist()], "siglab")
        st.rerun()
    _common.show_refresh_result("siglab")

    c1, c2, c3 = st.columns(3)
    horizon = c1.selectbox(
        "Forward horizon (trading days)",
        horizons,
        index=horizons.index(int(CFG["scorecard_horizon"])) if int(CFG["scorecard_horizon"]) in horizons else 0,
        key="siglab_horizon",
    )
    basis_choice = c2.selectbox(
        "Return basis",
        ["excess", "raw"],
        format_func=lambda b: f"Excess vs {BENCHMARK}" if b == "excess" else "Raw return",
        key="siglab_basis",
    )
    feature_titles = list(scorecard.FEATURES.values())
    feature_filter = c3.multiselect(
        "Features",
        feature_titles,
        default=feature_titles,
        key="siglab_features",
    )

    table = scorecard.signal_table(featured, int(horizon), basis=basis_choice)
    if table.empty:
        st.warning("No scored outcomes yet — click **Refresh price history** to download daily bars.")
        return

    basis_label = table.attrs.get("basis", basis_choice)
    m1, m2, m3 = st.columns(3)
    m1.metric("Calls scored", f"{int(table.attrs.get('scored', 0)):,}")
    m2.metric("Baseline hit rate", f"{float(table.attrs.get('overall_hit_rate', 0.0)):.1%}")
    m3.metric("Return basis", basis_label)
    if basis_choice == "excess" and "raw" in basis_label:
        st.info(f"No cached {BENCHMARK} bars yet — showing raw returns. Click **Refresh price history** to load {BENCHMARK}.")

    view = table[table["feature"].isin(feature_filter)].assign(
        hit_rate=lambda f: f["hit_rate"].astype(float) * 100
    )
    st.dataframe(
        view,
        hide_index=True,
        width="stretch",
        column_config={
            "n": st.column_config.NumberColumn("calls"),
            "hit_rate": st.column_config.ProgressColumn("hit rate", min_value=0.0, max_value=100.0, format="%.1f%%"),
            "avg_return_pct": st.column_config.NumberColumn(f"avg {horizon}d %", format="%+.2f"),
            "hit_low": st.column_config.NumberColumn(
                "hit rate lower bound",
                help="95% Wilson lower bound for the bucket's hit rate.",
                format="%.2f",
            ),
            "lift_pp": st.column_config.NumberColumn(
                "lift vs baseline",
                help="Percentage points above (+) or below (-) the overall baseline hit rate.",
                format="%+.1f pp",
            ),
        },
    )


main()
