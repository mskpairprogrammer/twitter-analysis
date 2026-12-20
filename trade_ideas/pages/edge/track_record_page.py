"""Track record: do the top-ranked ideas actually beat a random idea from the same feed?"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from trade_ideas.edge import hold_risk
from trade_ideas.edge import idea_tracker
from trade_ideas.core import market_data
from trade_ideas.core import settings
from trade_ideas.pages.edge import _common

CFG = settings.edge()


@st.cache_data(ttl=120, show_spinner=False)
def _evaluated(db_path: str, version: tuple, tracked: int) -> pd.DataFrame:
    del version, tracked
    return idea_tracker.evaluate(Path(db_path))


def _intraday_version(path: Path) -> tuple:
    from contextlib import closing

    from trade_ideas.core import medallion

    with closing(medallion.connect(path)) as db:
        market_data.ensure_schema(db)
        idea_tracker.ensure_schema(db)
        return (
            db.execute("SELECT COUNT(*), COALESCE(MAX(ts), '') FROM price_bars_intraday").fetchone(),
            db.execute("SELECT COUNT(*) FROM idea_candidates").fetchone()[0],
        )


def _untracked_rankings(path: Path) -> int:
    from contextlib import closing

    from trade_ideas.combined import combined_rankings
    from trade_ideas.core import medallion

    with closing(medallion.connect(path)) as db:
        combined_rankings.ensure_schema(db)
        idea_tracker.ensure_schema(db)
        return db.execute(
            "SELECT COUNT(*) FROM combined_ranking_jobs WHERE status='completed' "
            "AND job_id NOT IN (SELECT DISTINCT job_id FROM idea_candidates)"
        ).fetchone()[0]


def main() -> None:
    path = _common.page_setup("Track record", "📈")
    st.title("📈 Track record")
    render(path)


def render(path: Path) -> None:
    """Does a high rank pay? Shown as the Author scorecard page's **Track record** view."""
    st.markdown(
        "**Does a high rank predict a better outcome?** Every Gemini ranking records its whole candidate pool. "
        "Each idea is then scored the way you could have traded it: entered at the first 5-minute bar after "
        "the post or the first ranking that showed it, whichever came later (or the next daily price), "
        f"with {float(CFG['slippage_bps']):g} bps slippage each way, "
        "measured against SPY. If the top ranks don't beat a random reviewed idea, the ranking is noise."
    )
    intraday_version, tracked = _intraday_version(path)
    past = _untracked_rankings(path)
    if past:
        note, button = st.columns([4, 1], vertical_alignment="center")
        note.info(f"{past} ranking(s) were made before tracking started. Import them to score their picks now "
                  "(with the reviewed ideas from the same dates as the random-pick baseline).")
        if button.button("Import past rankings", key="track_import", width="stretch"):
            with st.spinner("Importing…"):
                idea_tracker.import_past_rankings(path)
            st.rerun()
    if not tracked:
        st.info("No rankings tracked yet. Every **Consolidate with Gemini**, **🔄 Refresh all** or pipeline run adds one.")
        return
    symbols = idea_tracker.tracked_symbols(path)
    left, right = st.columns([4, 1], vertical_alignment="bottom")
    left.caption(f"{tracked:,} candidate rows across {len(symbols)} tickers.")
    if right.button("🔄 Refresh prices", key="track_refresh", width="stretch"):
        _common.refresh_prices(path, [str(CFG["benchmark"]), *symbols], "track")
        with st.spinner("Downloading 5-minute bars for honest entries…"):
            market_data.refresh_intraday(path, [str(CFG["benchmark"]), *symbols])
        st.rerun()
    _common.show_refresh_result("track")

    evaluated = _evaluated(str(path), (_common.bars_version(path), intraday_version), tracked)
    horizons = [int(h) for h in CFG["horizons"] if int(h) <= 20]
    default = int(CFG["scorecard_horizon"])
    horizon = st.selectbox("Horizon (trading days)", horizons, index=horizons.index(default) if default in horizons else 0,
                           key="track_horizon")
    table = idea_tracker.rank_table(evaluated, int(horizon))
    st.subheader(idea_tracker.verdict(table))

    view = table.assign(hit_rate=table["hit_rate"].astype(float) * 100,
                        target_hit_rate=table["target_hit_rate"].astype(float) * 100,
                        earnings_share=table["earnings_share"].astype(float) * 100)
    st.dataframe(
        view, hide_index=True, width="stretch",
        column_config={
            "ideas": st.column_config.NumberColumn("ideas"),
            "scored": st.column_config.NumberColumn("with outcome"),
            "hit_rate": st.column_config.ProgressColumn("beat SPY", min_value=0.0, max_value=100.0, format="%.0f%%"),
            "hit_low": st.column_config.NumberColumn("hit rate lower bound", format="%.2f",
                                                     help="95% Wilson lower bound: small groups are uncertain."),
            "avg_excess_pct": st.column_config.NumberColumn(f"avg {horizon}d vs SPY", format="%+.2f%%"),
            "avg_return_pct": st.column_config.NumberColumn(f"avg {horizon}d return", format="%+.2f%%"),
            "plans_closed": st.column_config.NumberColumn("plans resolved"),
            "target_hit_rate": st.column_config.NumberColumn("target hit", format="%.0f%%"),
            "avg_r": st.column_config.NumberColumn("avg R", format="%+.2f",
                                                   help="Average result in units of the post's own risk (entry to stop)."),
            "earnings_share": st.column_config.NumberColumn(
                "crossed earnings", format="%.0f%%",
                help=f"Share of the scored {horizon}-day windows that held through an earnings report. "
                     "Those results lean on the report's gap, not only on the idea."),
            "avg_excess_no_earnings": st.column_config.NumberColumn(
                f"avg {horizon}d vs SPY, no earnings", format="%+.2f%%",
                help="The same average without the windows that crossed a known report "
                     "(windows whose earnings dates aren't saved yet stay in)."),
        },
    )
    marks = evaluated.get(f"earn_{horizon}d")
    note = hold_risk.coverage(marks[evaluated["asset_type"] != "option"]) if marks is not None else ""
    if note:
        st.caption(f"Earnings in the {horizon}-day windows: " + note)
    chart = table[table["avg_excess_pct"].notna()].set_index("group")["avg_excess_pct"]
    if not chart.empty:
        st.bar_chart(chart, horizontal=True, x_label=f"avg {horizon}-day return vs SPY (%)")

    stocks = evaluated[evaluated["asset_type"] != "option"]
    options = int((evaluated["asset_type"] == "option").sum())
    intraday = int((stocks["entry_how"] == "5m open after post").sum()) if "entry_how" in stocks else 0
    c1, c2, c3 = st.columns(3)
    c1.metric("Entries priced from 5-minute bars", f"{intraday:,}",
              help="The rest use the next daily open/close. Yahoo keeps 5-minute bars for about 60 days.")
    c2.metric("Options ideas (not priced)", f"{options:,}",
              help="Calls/puts need option prices; stock bars would misstate their result, so they're left out.")
    c3.metric("Ideas without a direction", f"{int((stocks['side'].isna()).sum()):,}")

    with st.expander("Every tracked idea"):
        columns = ["group", "best_rank", "source", "ticker", "side", "scored_from", "entry_how", "entry_px",
                   f"ret_{horizon}d", f"exc_{horizon}d", f"post_exc_{horizon}d", f"earn_{horizon}d", "plan_outcome", "plan_r",
                   "plan_earnings", "evidence", "detail_score", "safety_flags",
                   "author", "posted_at", "url"]
        shown = evaluated[[c for c in columns if c in evaluated.columns]]
        st.dataframe(
            _common.with_author_links(shown.sort_values("posted_at", ascending=False)),
            hide_index=True, width="stretch",
            column_config={"author": _common.AUTHOR_LINK, "url": _common.POST_LINK,
                           f"earn_{horizon}d": st.column_config.TextColumn(
                               "earnings in window", help="Report day the window held through; blank = none; "
                                                          "unknown = calendar not saved for those dates."),
                           "plan_earnings": st.column_config.TextColumn("plan held through earnings"),
                           f"post_exc_{horizon}d": st.column_config.NumberColumn(
                               f"{horizon}d vs SPY from the post", format="%+.2f",
                               help="The same idea scored from the post time. Ideas found later than they were "
                                    "posted look better this way than you could really have traded them.")},
        )


if __name__ == "__main__":
    main()
