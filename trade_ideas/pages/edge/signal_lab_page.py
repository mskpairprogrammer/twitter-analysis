"""Signal lab: test which features actually predict forward returns instead of guessing."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from trade_ideas.edge import evidence
from trade_ideas.core import market_data
from trade_ideas.edge import regime
from trade_ideas.edge import scorecard
from trade_ideas.core import settings
from trade_ideas.pages.edge import _common

CFG = settings.edge()
BENCHMARK = str(CFG.get("benchmark") or "SPY").upper()


@st.cache_data(ttl=60, show_spinner=False)
def _featured_outcomes(db_path: str, version: tuple, horizons: tuple[int, ...]) -> pd.DataFrame:
    del version
    path = Path(db_path)
    calls = scorecard.backtest_calls(path)
    if calls.empty:
        return calls
    universe = scorecard.collect_calls(path, youtube=True)
    scores = scorecard.collect_scores(path)
    bars = market_data.load_bars(path)
    outcomes = scorecard.compute_outcomes(calls, bars, list(horizons))
    return scorecard.add_features(outcomes, universe, scores, regime.table(bars))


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

    st.subheader("Does it hold up on newer calls?")
    st.caption(
        f"Each bucket's effect measured on older calls, then re-measured on the newest "
        f"{float(CFG['oos_fraction']):.0%}. Only effects with the same sign in both halves, beyond noise, and "
        f"with at least {int(CFG['oos_min_calls'])} calls in each **hold** — and only those feed the "
        "**evidence** score that ranks ideas. Single-call returns are capped at "
        f"±{float(CFG['return_cap_pct']):g}%."
    )
    column, _ = scorecard.pick_basis(featured, int(horizon), basis_choice)
    capped = featured.assign(**{column: featured[column].clip(-float(CFG["return_cap_pct"]), float(CFG["return_cap_pct"]))})
    oos = evidence.walk_forward(
        capped, column, oos_fraction=float(CFG["oos_fraction"]), min_calls=int(CFG["oos_min_calls"]),
        k=float(CFG["shrinkage_calls"]),
    )
    if oos.empty:
        st.info(f"Need at least {2 * int(CFG['oos_min_calls'])} scored calls for an out-of-sample check.")
        return
    oos = oos[oos["feature"].isin(feature_filter)].drop(columns=["key"])
    held = int(oos["holds"].sum())
    st.markdown(f"**{held}** of {len(oos)} buckets hold up out of sample." if held else
                "**No signal holds up out of sample yet** — so ideas are ranked by author records alone.")
    st.dataframe(
        oos, hide_index=True, width="stretch",
        column_config={
            "train_n": st.column_config.NumberColumn("older calls"),
            "train_lift_pct": st.column_config.NumberColumn("older lift", format="%+.2f%%"),
            "test_n": st.column_config.NumberColumn("newer calls"),
            "test_lift_pct": st.column_config.NumberColumn("newer lift", format="%+.2f%%"),
            "holds": st.column_config.CheckboxColumn("holds up"),
            "effect_pct": st.column_config.NumberColumn("effect used", format="%+.2f%%",
                                                        help="Added to an idea's evidence score."),
        },
    )


main()
