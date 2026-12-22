"""Author scorecard: fast, plain-English author backtests, trade-plan replay, and Star/Mute tiers, with the
Track record (does a high rank beat a random idea?) as a second view."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from trade_ideas.edge import edge_store
from trade_ideas.edge import hold_risk
from trade_ideas.core import market_data
from trade_ideas.edge import scorecard
from trade_ideas.core import settings
from trade_ideas.pages.edge import _common

CFG = settings.edge()
BENCHMARK = str(CFG.get("benchmark") or "SPY").upper()
VERDICT_ICONS = {
    "Follow": "✅ Follow",
    "Fade": "⛔ Fade",
    "Neutral": "➖ Neutral",
    "Insufficient data": "… Not enough data",
}


FRESH_HOURS = float(CFG.get("fresh_capture_hours") or 0)


@st.cache_data(ttl=120, show_spinner=False)
def _calls(db_path: str, version: tuple, fresh_hours: float | None = None) -> pd.DataFrame:
    del version
    return scorecard.backtest_calls(Path(db_path), fresh_hours=fresh_hours, youtube=True)


@st.cache_data(ttl=120, show_spinner=False)
def _outcomes(db_path: str, version: tuple, horizons: tuple[int, ...], fresh_hours: float | None = None) -> pd.DataFrame:
    path = Path(db_path)
    return scorecard.compute_outcomes(_calls(db_path, version, fresh_hours), market_data.load_bars(path), list(horizons))


@st.cache_data(ttl=120, show_spinner=False)
def _plan_outcomes(db_path: str, version: tuple) -> pd.DataFrame:
    del version
    path = Path(db_path)
    plans = scorecard.collect_plans(path)
    if plans.empty:
        return plans
    try:  # cached report days only: marks holds that crossed earnings (unknown where not saved)
        calendar = hold_risk.load_calendar(path, plans["ticker"].unique(), plans["call_date"].min(),
                                           pd.Timestamp.today().date().isoformat())
    except Exception:  # noqa: BLE001 - a warning must never break the page
        calendar = None
    return scorecard.plan_outcomes(plans, market_data.load_bars(path, plans["ticker"].unique().tolist()), calendar)


def main() -> None:
    from trade_ideas.pages.edge import track_record_page
    from trade_ideas.ui import views

    path = _common.page_setup("Author scorecard", "🏆")
    st.title("🏆 Author scorecard")
    views.show({AUTHORS: lambda: authors(path), TRACK: lambda: track_record_page.render(path)}, key=VIEW_KEY)


AUTHORS, TRACK, VIEW_KEY = "Authors", "Track record", "scorecard_view"


def authors(path: Path) -> None:
    """Which accounts make money, shown as the Author scorecard page's **Authors** view."""
    st.markdown(
        "**Find out which X & Stocktwits accounts and YouTube voices actually make money — and mute the noisy ones:**\n"
        "1. Click **🔄 Refresh price history** (downloads all tickers in parallel in a few seconds).\n"
        "2. Check the table below — authors are ranked best-to-worst against **" + BENCHMARK + "** "
        "(**✅ Follow** = proven winners · **➖ Neutral** = mixed, sorted best → worst · **⛔ Fade** = consistent losers).\n"
        "3. Use **Star or Mute an author** at the bottom to promote winners to **⭐ Tier 1** or hide losers with **🔇 Muted**."
    )

    version = _common.bars_version(path)
    str_path = str(path)
    calls = _calls(str_path, version)
    if calls.empty:
        st.info("No directional X tips, Stocktwits messages or YouTube views with a single ticker yet.")
        return

    counts = calls.groupby("ticker").size().sort_values(ascending=False)
    refresh_symbols = [BENCHMARK, *counts.index.tolist()]
    top_left, top_right = st.columns([4, 1], vertical_alignment="bottom")
    top_left.caption(
        f"{len(calls):,} unique trade calls from {calls['author_key'].nunique():,} authors across {len(counts):,} tickers "
        f"(repeat posts on the same ticker within {int(CFG['cluster_days'])} days count once)."
    )
    if top_right.button("🔄 Refresh price history", key="authors_refresh", width="stretch"):
        _common.refresh_prices(path, refresh_symbols, "authors")
        st.rerun()
    _common.show_refresh_result("authors")

    horizons = tuple(int(h) for h in CFG["horizons"])
    outcomes = _outcomes(str_path, version, horizons)
    covered = int(outcomes["has_bars"].sum())
    if covered == 0:
        st.warning("No price history cached yet — click **🔄 Refresh price history** above to score these authors.")
        return

    c1, c2, c3, c4 = st.columns(4)
    horizon = c1.selectbox(
        "Holding period (trading days)",
        horizons,
        index=horizons.index(int(CFG["scorecard_horizon"])) if int(CFG["scorecard_horizon"]) in horizons else 0,
        key="authors_horizon",
        help="How many trading days after the post we measure whether the call made money.",
    )
    probe = scorecard.author_scorecard(outcomes, int(horizon), min_calls=1)
    max_scored = int(probe["scored"].max()) if not probe.empty else 0
    slider_max = max(min(max_scored, 50), 2)
    default_min = min(int(CFG["min_calls"]), slider_max)
    if st.session_state.get("authors_min_calls", default_min) > slider_max:
        st.session_state["authors_min_calls"] = default_min
    min_calls = c2.slider(
        "Min scored calls",
        1,
        slider_max,
        default_min,
        key="authors_min_calls",
        help=f"Minimum calls with {horizon}-day price outcomes required to rate an author (highest at {horizon}d is {max_scored}).",
    )
    source = c3.selectbox(
        "Source", ["All", "x", "stocktwits", "youtube", "tradingview"], key="authors_source",
        format_func={"All": "All", "x": "X", "stocktwits": "Stocktwits", "youtube": "YouTube",
                     "tradingview": "TradingView"}.get,
        help="YouTube calls count under the person who gave the view when the video's summary names them "
             "(a guest on any channel), otherwise under the channel. TradingView calls are ideas the author "
             "labelled Long or Short.",
    )
    basis_choice = c4.selectbox(
        "Return basis",
        ["excess", "raw"],
        format_func=lambda b: f"Beat {BENCHMARK} (excess)" if b == "excess" else "Raw stock return",
        key="authors_basis",
        help=f"Excess measures how much the call beat {BENCHMARK} over the same days so a bull market doesn't make everyone look smart.",
    )

    raw_card = scorecard.author_scorecard(outcomes, int(horizon), min_calls, basis=basis_choice)
    active_basis = raw_card.attrs.get("basis", basis_choice)
    if FRESH_HOURS > 0:
        # Scored only on calls seen within FRESH_HOURS of the post; show the all-calls record beside it.
        everything = scorecard.author_scorecard(_outcomes(str_path, version, horizons, 0.0), int(horizon), min_calls,
                                                basis=basis_choice)
        beside = everything.set_index(["source", "author_key"])
        keys = list(zip(raw_card["source"], raw_card["author_key"]))
        raw_card = raw_card.assign(
            all_avg_pct=[beside["avg_return_pct"].get(k) for k in keys],
            all_scored=[beside["scored"].get(k) for k in keys],
        )
        st.caption(f"Scored only on calls the app saw within {FRESH_HOURS:g} hours of the post "
                   "(**fresh_capture_hours**). The last two columns show each author's record on all calls.")
    if source != "All":
        raw_card = raw_card[raw_card["source"] == source]
    if source == "youtube":
        _youtube_speakers(path)

    n_follow = int((raw_card["verdict"] == "Follow").sum())
    n_fade = int((raw_card["verdict"] == "Fade").sum())
    n_qualified = int((raw_card["verdict"] != "Insufficient data").sum())
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("✅ Proven winners (Follow)", n_follow)
    k2.metric("⛔ Consistent losers (Fade)", n_fade)
    k3.metric(f"📊 Authors with ≥ {min_calls} calls", f"{n_qualified} / {len(raw_card)}")
    k4.metric("📈 Price coverage", f"{covered / max(len(outcomes), 1):.0%}", delta=active_basis, delta_color="off")

    if basis_choice == "excess" and "raw" in active_basis:
        st.info(f"No cached {BENCHMARK} bars yet — showing raw returns. Click **🔄 Refresh price history** to load {BENCHMARK}.")

    prefs = edge_store.tiers(path)
    card = raw_card.assign(
        tier=[edge_store.TIER_LABELS[prefs.get((s, k), "normal")] for s, k in zip(raw_card.source, raw_card.author_key)],
        verdict=raw_card["verdict"].map(VERDICT_ICONS),
    )

    tab_calls, tab_plans = st.tabs(["📊 Directional calls (all authors)", "🎯 Stated trade plans (entry + target/stop)"])
    with tab_calls:
        if max_scored < min_calls:
            st.warning(
                f"At the **{horizon}-day** holding period, the most active author only has **{max_scored}** scored call(s) "
                f"so far (calls from the last {horizon} trading days haven't finished yet). "
                f"Switch **Holding period** to **1**, **3**, or **5** days, or lower **Min scored calls**."
            )
        verdict_filter = st.multiselect(
            "Show verdicts",
            list(VERDICT_ICONS.values()),
            default=[VERDICT_ICONS["Follow"], VERDICT_ICONS["Fade"], VERDICT_ICONS["Neutral"]],
            key="authors_verdicts",
        )
        view = card[card["verdict"].isin(verdict_filter)].copy()
        if view.empty and not card.empty:
            st.info(
                f"No authors match the selected verdicts at **Min scored calls = {min_calls}** "
                f"(highest scored calls per author at {horizon}d is **{max_scored}**). "
                f"Lower **Min scored calls** or add **… Not enough data** to **Show verdicts**."
            )
        view["hit_rate"] = view["hit_rate"].astype(float) * 100
        st.dataframe(
            _common.with_author_links(
                view[
                    [
                        "verdict", "tier", "source", "author", "scored", "calls", "hit_rate",
                        "avg_return_pct", "median_return_pct", "recent_avg_pct", "hit_low", "tickers",
                        *(["all_avg_pct", "all_scored"] if FRESH_HOURS > 0 else []),
                    ]
                ]
            ),
            hide_index=True,
            width="stretch",
            column_config={
                "author": _common.AUTHOR_LINK,
                "hit_rate": st.column_config.ProgressColumn("win rate", min_value=0.0, max_value=100.0, format="%.0f%%"),
                "avg_return_pct": st.column_config.NumberColumn(f"avg {horizon}d %", format="%+.2f"),
                "median_return_pct": st.column_config.NumberColumn(f"median {horizon}d %", format="%+.2f"),
                "recent_avg_pct": st.column_config.NumberColumn(
                    "recent avg %",
                    help="Average return on the author's latest calls (must stay positive to earn Follow).",
                    format="%+.2f",
                ),
                "hit_low": st.column_config.NumberColumn(
                    "confidence floor",
                    help="95% Wilson lower bound on win rate; > 0.50 means the win rate is statistically above 50%.",
                    format="%.2f",
                ),
                "scored": st.column_config.NumberColumn("calls scored"),
                "all_avg_pct": st.column_config.NumberColumn(f"avg {horizon}d % (all calls)", format="%+.2f"),
                "all_scored": st.column_config.NumberColumn("all calls scored"),
            },
        )

        author_calls(outcomes, view if not view.empty else card, int(horizon), basis_choice)

    with tab_plans:
        st.caption(
            f"Scores authors who post full trade setups (entry + target or stop). A plan must trigger within "
            f"{int(CFG['plan_fill_bars'])} trading days, then we check whether **target** or **stop** hit first."
        )
        if st.checkbox("Compute trade-plan backtest", value=False, key="authors_compute_plans"):
            replayed = _plan_outcomes(str_path, version)
            if source != "All" and not replayed.empty:
                replayed = replayed[replayed["source"] == source]
            if replayed.empty:
                st.info("No reviewed posts with parseable entry + target/stop levels yet. Run reviews on the X / Stocktwits Top ideas tabs first.")
            else:
                p_card = scorecard.plan_scorecard(replayed, min_plans=min(min_calls, 3))
                if p_card.empty:
                    st.info(
                        f"Found {len(replayed):,} stated plans ({int(replayed['resolved'].astype(bool).sum()):,} resolved), "
                        f"but no author has {min(min_calls, 3)}+ resolved plans yet."
                    )
                else:
                    p_view = p_card.assign(
                        fill_rate=lambda f: f["fill_rate"].astype(float) * 100,
                        win_rate=lambda f: f["win_rate"].astype(float) * 100,
                    )
                    st.dataframe(
                        _common.with_author_links(
                            p_view[
                                ["source", "author", "plans", "filled", "fill_rate", "resolved", "win_rate",
                                 "avg_r", "total_r", "win_low", "earnings_plans", "avg_r_no_earnings"]
                            ]
                        ),
                        hide_index=True,
                        width="stretch",
                        column_config={
                            "author": _common.AUTHOR_LINK,
                            "fill_rate": st.column_config.ProgressColumn("fill rate", min_value=0.0, max_value=100.0, format="%.0f%%"),
                            "win_rate": st.column_config.ProgressColumn("win rate", min_value=0.0, max_value=100.0, format="%.0f%%"),
                            "avg_r": st.column_config.NumberColumn("avg R", format="%+.2f"),
                            "total_r": st.column_config.NumberColumn("total R", format="%+.2f"),
                            "win_low": st.column_config.NumberColumn("confidence floor", format="%.2f"),
                            "earnings_plans": st.column_config.NumberColumn(
                                "held through earnings",
                                help="Resolved plans whose hold crossed an earnings report. A report can gap "
                                     "past the stop or the target, so those results are partly luck."),
                            "avg_r_no_earnings": st.column_config.NumberColumn(
                                "avg R without earnings", format="%+.2f",
                                help="Average R of the resolved plans that didn't cross a known report."),
                        },
                    )
                    resolved = replayed[replayed["resolved"].astype(bool)]
                    note = hold_risk.coverage(resolved["earnings_in_hold"]) if "earnings_in_hold" in resolved else ""
                    if note:
                        st.caption("Earnings: " + note)
        else:
            st.info("Tick **Compute trade-plan backtest** above to replay every author's stated entry / target / stop setups.")

    st.divider()
    st.subheader("⭐ Star or 🔇 Mute an author")
    st.caption(
        "**⭐ Tier 1** authors are highlighted for Gemini when ranking combined ideas. "
        "**🔇 Muted** authors are automatically excluded from Gemini consolidations and Ticker Confluence."
    )
    selectable = view if not view.empty else card
    if selectable.empty:
        return
    labels = [
        f"{r.author} ({r.source}) — {r.scored} scored"
        + (f", {r.avg_return_pct:+.1f}% avg" if pd.notna(r.avg_return_pct) else "")
        for r in selectable.itertuples(index=False)
    ]
    pick = st.selectbox("Pick author (ordered same as table above)", labels, key="authors_tier_pick")
    row = selectable.iloc[labels.index(pick)]
    current_tier = prefs.get((row["source"], row["author_key"]), "normal")
    tier = st.radio(
        "Tier",
        list(edge_store.TIERS),
        index=edge_store.TIERS.index(current_tier),
        format_func=edge_store.TIER_LABELS.get,
        horizontal=True,
        key="authors_tier_choice",
    )
    if st.button("Save tier", key="authors_tier_save"):
        edge_store.set_tier(path, row["source"], row["author_key"], tier)
        st.success(f"{row['author']} set to {edge_store.TIER_LABELS[tier]}.")
        st.rerun()


def calls_of(outcomes: pd.DataFrame, source: str, author_key: str, horizon: int, basis: str) -> pd.DataFrame:
    """One author's calls behind their scorecard row, newest first: the return the row averages (same holding
    period and basis, already signed by the call's side), the raw stock move, and won / lost / not yet scored."""
    column, _label = scorecard.pick_basis(outcomes, horizon, basis)
    mine = outcomes[(outcomes["source"] == source) & (outcomes["author_key"] == author_key)]
    returns = mine[column]
    return pd.DataFrame({
        "call_date": mine["call_date"],
        "ticker": mine["ticker"],
        "side": mine["direction"].map({1: "long", -1: "short", 1.0: "long", -1.0: "short"}),
        "entry": mine["entry_date"].astype(str) + " " + mine["entry_mode"].astype(str),
        "result": ["⏳ not yet" if pd.isna(r) else ("✅ won" if r > 0 else "❌ lost") for r in returns],
        "return_pct": returns,
        "stock_move_pct": mine[f"ret_{horizon}d"],  # already signed by the side
        "url": mine["url"],
    }).sort_values("call_date", ascending=False, kind="stable").reset_index(drop=True)


def author_calls(outcomes: pd.DataFrame, authors: pd.DataFrame, horizon: int, basis: str) -> None:
    """Pick an author from the table and list the calls behind their numbers."""
    if authors.empty:
        return
    with st.expander("🔎 See an author's calls", expanded=False):
        labels = [f"{r.author} ({r.source}) — {r.scored} scored"
                  + (f", {r.avg_return_pct:+.1f}% avg" if pd.notna(r.avg_return_pct) else "")
                  for r in authors.itertuples(index=False)]
        pick = st.selectbox("Author", labels, key="authors_calls_pick")
        row = authors.iloc[labels.index(pick)]
        table = calls_of(outcomes, row["source"], row["author_key"], horizon, basis)
        scored = table["return_pct"].notna()
        st.caption(f"Every call the scorecard found for **{row['author']}**. The **{int(scored.sum())} scored** ones "
                   f"are those whose {horizon}-day holding period has finished; their average is the "
                   f"**{row['avg_return_pct']:+.2f}%** in the table. Entry is the close before the post, or the next "
                   "open when it came in after the close. A short that fell counts as a gain.")
        stock_help = "The stock's own move over the same days, signed by the call's side (positive = went the call's way)."
        st.dataframe(table, hide_index=True, width="stretch", column_config={
            "call_date": "posted",
            "entry": st.column_config.TextColumn("entry", help="Day and price used: the close, or the next open."),
            "return_pct": st.column_config.NumberColumn(
                f"{horizon}d %" + (" vs SPY" if basis == "excess" else ""), format="%+.2f",
                help="What the table averages: the call's return over the holding period"
                     + (", minus SPY's over the same days." if basis == "excess" else ".")),
            "stock_move_pct": st.column_config.NumberColumn(f"stock {horizon}d %", format="%+.2f", help=stock_help),
            "url": st.column_config.LinkColumn("post", display_text="open"),
        })


def _youtube_speakers(path: Path) -> None:
    """How YouTube calls are credited, and the cheap pass that names the speakers of older summaries."""
    from trade_ideas.ui import bg_ui
    from trade_ideas.youtube import yt_speakers

    cfg = settings.youtube()
    st.caption(
        "YouTube calls count under the person who gave the view when the summary names them, so a guest's "
        "TV interviews and their own channel add up to one record. Otherwise they count under the channel. "
        "A video needs " + str(int(CFG["scorecard_horizon"])) + " trading days before it's scored. Add other "
        "spellings of a name under **speaker_aliases** in config.toml."
    )
    try:
        waiting = len(yt_speakers.pending(path))
    except Exception:  # noqa: BLE001 - the note must never break the page
        waiting = 0
    if waiting or bg_ui.running(path, "youtube_speakers"):
        local = cfg.get("summary_engine", "gemini") == "local"
        engine = "your local model (free)" if local else f"Gemini ({cfg['summary_model']}, about 2,000 tokens a video)"
        left, right = st.columns([4, 1], vertical_alignment="bottom")
        left.caption(f"{waiting:,} older summaries with calls don't say who's speaking, so their calls count under "
                     f"the channel. The button asks {engine} to name the speakers from the saved summary, title "
                     "and description, without re-watching or re-summarizing (up to 200 a run).")
        if right.button("🗣️ Find speakers", key="authors_find_speakers", width="stretch",
                        disabled=bg_ui.running(path, "youtube_speakers")):
            bg_ui.start(path, "youtube_speakers", {"limit": 200})
        bg_ui.show(path, "youtube_speakers", "Finding speakers in older YouTube videos…", on_done=lambda: (_calls.clear(), _outcomes.clear()))


if __name__ == "__main__":
    main()
