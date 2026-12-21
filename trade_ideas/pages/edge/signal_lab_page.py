"""Signal lab: test which features actually predict forward returns, and backtest a strategy built from them."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from trade_ideas.edge import attention
from trade_ideas.edge import evidence
from trade_ideas.edge import fractal
from trade_ideas.core import market_data
from trade_ideas.edge import price_signals
from trade_ideas.edge import pullback
from trade_ideas.edge import regime
from trade_ideas.edge import scorecard
from trade_ideas.edge import strategy
from trade_ideas.edge import vol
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
    try:
        vols = vol.table(path)
    except Exception:  # noqa: BLE001 - option data is optional; calls are then tagged n/a
        vols = pd.DataFrame()
    try:  # past look-alikes, base breakouts and the Hurst tendency, from closes before each call
        shapes = fractal.context(bars)
    except Exception:  # noqa: BLE001 - the fractal calls are optional; calls are then tagged unknown
        shapes = None
    featured = scorecard.add_features(outcomes, universe, scores, regime.table(bars), vols, price_signals.table(bars),
                                      attention.price_table(bars), fractal_context=shapes, pullback_bars=bars)
    # The author's record as it stood at each call (only calls already closed), for the scorecard.
    return strategy.add_author_record(featured, strategy.trading_calendar(bars, BENCHMARK))


@st.cache_data(ttl=60, show_spinner=False)
def _strategy_bars(db_path: str, version: tuple) -> pd.DataFrame:
    """Every cached daily bar: the benchmark for the calendar and hedge, the stocks to mark open trades."""
    del version
    return market_data.load_bars(Path(db_path))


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

    signals, backtest, crowd = st.tabs(["📊 Signals", "📈 Strategy backtest", "👀 Unusual attention"])
    with crowd:
        now = _attention_now(str(path), version, pd.Timestamp.now().date().isoformat())
        attention_tab(now, featured)
        stocktwits_trends_section(path, now)
    with signals:
        signals_tab(featured, horizons)
        hurst_section(_hurst_now(str(path), version), featured)
        pullback_section(str(path), version, featured)
    with backtest:
        strategy_tab(featured, _strategy_bars(str(path), version), horizons)


def signals_tab(featured: pd.DataFrame, horizons: tuple[int, ...]) -> None:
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
    scorecard_section(featured, horizons, basis_choice, feature_filter, int(horizon))
    oos_section(featured, basis_choice, feature_filter, int(horizon))
    st.subheader("Each bucket at this hold")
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
        f"{float(CFG['oos_fraction']):.0%}. Only effects with the same sign in both halves, at least "
        f"{float(CFG['oos_min_se']):g} standard errors from zero, and "
        f"with at least {int(CFG['oos_min_calls'])} calls in each **hold** — and only those feed the "
        "**evidence** score that ranks ideas (all of them together add at most "
        f"±{float(CFG['max_feature_boost_pct']):g}%; Source never adds, since the author record already "
        f"reflects it). Single-call returns are capped at ±{float(CFG['return_cap_pct']):g}%."
    )
    column, _ = scorecard.pick_basis(featured, int(horizon), basis_choice)
    capped = featured.assign(**{column: featured[column].clip(-float(CFG["return_cap_pct"]), float(CFG["return_cap_pct"]))})
    oos = evidence.walk_forward(
        capped, column, oos_fraction=float(CFG["oos_fraction"]), min_calls=int(CFG["oos_min_calls"]),
        k=float(CFG["shrinkage_calls"]), min_se=float(CFG["oos_min_se"]),
    )
    if oos.empty:
        st.info(f"Need at least {2 * int(CFG['oos_min_calls'])} scored calls for an out-of-sample check.")
        return
    # Source never adds to an idea's score (the author record already reflects it).
    oos.loc[oos["key"].isin(evidence.NOT_STACKED), "effect_pct"] = 0.0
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



def oos_section(featured: pd.DataFrame, basis_choice: str, feature_filter: list[str], horizon: int) -> None:
    """Each signal in sample next to out of sample: the overfit check from out-of-sample testing."""
    fraction, min_calls = float(CFG["oos_fraction"]), int(CFG["oos_min_calls"])
    table = scorecard.oos_table(featured, horizon, basis_choice, fraction, min_calls)
    st.subheader("In sample vs out of sample")
    if table.empty:
        st.info("Not enough scored calls to split into older and newer yet.")
        return
    a = table.attrs
    st.caption(
        f"**In sample**: calls from {a['first_day']} to the day before {a['cutoff']} ({a['is_calls']:,} calls). "
        f"**Out of sample**: calls from {a['cutoff']} to {a['last_day']} ({a['oos_calls']:,} calls), the newest "
        f"{fraction:.0%} of call days ([edge] oos_fraction). Each call is one trade on the scorecard's honest timing, "
        f"held {horizon} trading days ({a['basis']}). Compare the three numbers in each half: a signal that only "
        "worked on older calls was probably fitted to them. **Gone out of sample**: the newer calls lost money. "
        f"**Dropped a lot**: the average trade fell by more than half, or the profit factor by more than 0.5. Buckets "
        f"need {min_calls} calls in each half ([edge] oos_min_calls)."
    )
    view = table[table["feature"].isin(feature_filter)]
    warned = view[view["reads"].str.startswith("⚠️")]
    if len(warned):
        st.warning("Possible overfit: " + "; ".join(f"{r.feature} = {r.bucket} ({r.reads[3:]})"
                                                    for r in warned.itertuples(index=False)) + ".")
    pct = (lambda title: st.column_config.NumberColumn(title, format="%+.2f%%"))
    st.dataframe(view, hide_index=True, width="stretch", column_config={
        "is_n": st.column_config.NumberColumn("in-sample calls"), "is_avg_pct": pct("in-sample avg trade"),
        "is_pf": st.column_config.NumberColumn("in-sample profit factor", format="%.2f"),
        "is_win": st.column_config.NumberColumn("in-sample win rate", format="percent"),
        "oos_n": st.column_config.NumberColumn("out-of-sample calls"), "oos_avg_pct": pct("out-of-sample avg trade"),
        "oos_pf": st.column_config.NumberColumn("out-of-sample profit factor", format="%.2f"),
        "oos_win": st.column_config.NumberColumn("out-of-sample win rate", format="percent"),
        "reads": "reads"})


def scorecard_section(featured: pd.DataFrame, horizons: tuple[int, ...], basis_choice: str,
                      feature_filter: list[str], horizon: int) -> None:
    """One line per signal: does it predict returns over 5, 10 and 20 trading days, and how strongly?"""
    holds = tuple(h for h in scorecard.SCORECARD_HORIZONS if h in horizons) or horizons
    horizon = horizon if horizon in holds else holds[len(holds) // 2]  # IC t and best bucket at this hold
    card = scorecard.signal_scorecard(featured, holds, basis_choice, main_horizon=horizon)
    st.subheader("Signal scorecard across holds")
    st.caption(
        "**Spread**: average return of a signal's best bucket minus its worst (buckets with at least 10 calls). "
        "**IC**: rank correlation between the signal and the return, measured week by week and averaged; "
        "positive means more of it, better calls. **Steady** means one sign at every hold and at least 2 standard "
        "errors from zero at each, counting weeks rather than calls (calls on the same days ride the same market "
        "moves) and only non-overlapping holds. Weeks need at least 5 calls, and an IC shows after 4 such weeks; "
        "**No IC yet** means that hasn't happened, or every call falls in one bucket. "
        f"Returns capped at ±{float(CFG['return_cap_pct']):g}%."
    )
    card = card[card["feature"].isin(feature_filter)].drop(columns=["key"])
    if card.empty:
        st.info("Not enough scored calls for the scorecard yet.")
        return
    steady = card[card["reads"] == "Steady"]
    st.markdown(f"**Steady:** {', '.join(steady['feature'])}." if len(steady) else
                "**No signal is steady across every hold yet.**")
    config = {"calls": st.column_config.NumberColumn("calls"),
              "ic_t": st.column_config.NumberColumn(f"IC t ({horizon}d)", format="%+.1f",
                                                    help="Standard errors from zero at the selected hold, from the weekly readings."),
              "best_bucket": f"best bucket ({horizon}d)", "reads": "reads"}
    for h in holds:
        config[f"spread_{h}d"] = st.column_config.NumberColumn(f"spread {h}d", format="%+.2f pp")
        config[f"ic_{h}d"] = st.column_config.NumberColumn(f"IC {h}d", format="%+.3f")
    st.dataframe(card, hide_index=True, width="stretch", column_config=config)


@st.cache_data(ttl=60, show_spinner=False)
def _attention_now(db_path: str, version: tuple, today: str) -> pd.DataFrame:
    del version
    path = Path(db_path)
    universe = scorecard.collect_calls(path, youtube=True)
    if universe.empty:
        return attention.live(universe, None)
    symbols = sorted({*universe["ticker"].dropna().astype(str)})
    return attention.live(universe, attention.price_table(market_data.load_bars(path, symbols)),
                          pd.Timestamp(today).date())


TIMING_HELP = {
    "early": "talked about far more than usual, and the price hasn't moved much the crowd's way yet",
    "late": "talked about far more than usual, after the price already moved the crowd's way",
    "against the move": "talked about far more than usual while the price moved the other way",
    "split crowd": "talked about far more than usual, with no clear lean",
}


def attention_tab(now: pd.DataFrame, featured: pd.DataFrame) -> None:
    """Which tickers are talked about far more than usual right now, and is the crowd early or late?"""
    c = attention.config()
    st.markdown(
        f"Mentions of each ticker over the last **{c['days']} days** (calls from X, Stocktwits and YouTube, either way) "
        f"against its own usual rate over the {c['baseline']} days before. **Unusual** is {c['ratio']:g}× the usual "
        f"rate with at least {c['min']} mentions. **Moved** is the price change over the same {c['days']} sessions in "
        f"multiples of the stock's 14-day ATR: {c['late']:g} ATRs or more the crowd's way means the crowd is **late**."
    )
    horizon = int(CFG["scorecard_horizon"])
    title = scorecard.FEATURES["attention"]
    history = scorecard.signal_table(featured, horizon)
    history = history[history["feature"] == title] if not history.empty else history
    if history.empty or history["bucket"].isin(["early", "late", "against the move"]).sum() == 0:
        st.caption("How each kind did: not enough past calls with unusual attention yet.")
    else:
        parts = [f"**{r.bucket}** {r.avg_return_pct:+.2f}% avg, {r.hit_rate:.0%} hit ({r.n} calls)"
                 for r in history.itertuples(index=False) if r.bucket != "unknown"]
        st.caption(f"How past calls did, {horizon} days after, by the same test at the time of each call "
                   f"({history.attrs.get('basis', 'excess')}): " + " · ".join(parts) + ".")
    if now.empty:
        st.info(f"No mentions in the last {c['days']} days.")
        return
    unusual = now[~now["timing"].isin(["usual attention"])]
    if unusual.empty:
        st.success(f"Nothing is unusually busy: no ticker has {c['ratio']:g}× its usual mentions right now.")
    else:
        lines = [f"- **{r.ticker}** ({r.lean}, {r.mentions} mentions, {r.ratio:g}× usual): "
                 f"{r.timing}, {TIMING_HELP.get(r.timing, 'prices missing, so early or late is unknown')}"
                 + (f" ({r.move_atr:+.1f} ATRs)" if r.move_atr is not None and not pd.isna(r.move_atr) else "")
                 for r in unusual.head(8).itertuples(index=False)]
        st.markdown("\n".join(lines))
    st.dataframe(now, hide_index=True, width="stretch", column_config={
        "market": None,
        "mentions": st.column_config.NumberColumn(f"mentions ({c['days']}d)"),
        "usual": st.column_config.NumberColumn("usual", format="%.1f",
                                               help=f"Mentions expected in {c['days']} days at the rate of the {c['baseline']} days before."),
        "ratio": st.column_config.NumberColumn("× usual", format="%.1f"),
        "move_pct": st.column_config.NumberColumn(f"moved ({c['days']}d)", format="%+.1f%%"),
        "move_atr": st.column_config.NumberColumn("moved (ATRs)", format="%+.1f"),
        "timing": st.column_config.TextColumn("crowd", help="early / late / against the move: see above."),
    })


TREND_ICONS = {"building": "📈 building", "fading": "📉 fading", "steady": "➖ steady", "mixed": "↕️ mixed",
               "new": "🆕 first count", "unknown": "…"}


def stocktwits_trends_section(path: Path, now: pd.DataFrame) -> None:
    """Is attention on these tickers building or fading across all of Stocktwits (watchers and chatter)?"""
    from trade_ideas.stocktwits import attention_trends
    from trade_ideas.ui import bg_ui

    c = attention_trends.config()
    st.markdown("#### 📡 Building or fading on Stocktwits")
    targets = attention_trends.targets(now, int(c["trend_symbols"]))
    head, slot = st.columns([4, 1], vertical_alignment="bottom")
    head.caption(
        f"Across all of Stocktwits, not just your feeds. **Chatter** is Stocktwits' daily message-volume score (0-100) "
        f"over the last {c['trend_recent_days']} closed days against the {c['trend_base_days']} before; "
        f"{c['trend_min_points']:g} points either way is building or fading. **Watchers** is how many people watch the "
        f"ticker against the oldest saved count at least {c['trend_watch_days']} days back (from earlier checks and "
        f"the trending lists saved with each Market brief); {c['trend_watch_pct']:g}% either way counts.")
    if slot.button("📡 Check Stocktwits", key="siglab_trends", width="stretch", disabled=not targets
                   or bg_ui.running(path, "attention_trends"),
                   help=f"Reads watchers and message volume for {', '.join(targets) or 'the busiest tickers'} "
                        f"(2 calls each, about {len(targets) * 10} seconds)."):
        bg_ui.start(path, "attention_trends", {"symbols": targets})
    bg_ui.show(path, "attention_trends", "Checking attention on Stocktwits…")
    table = attention_trends.trends(path, targets or None)
    if table.empty:
        st.info("Not checked yet. Click **📡 Check Stocktwits** to read watchers and message volume for "
                + (", ".join(targets) if targets else "the busiest tickers") + ".")
        return
    timing = dict(zip(now["ticker"].astype(str).str.upper(), now["timing"])) if not now.empty else {}
    lines = []
    for r in table.itertuples(index=False):
        bits = [f"chatter {TREND_ICONS[r.chatter]}" + (f" ({r.chatter_before:g} → {r.chatter_now:g})"
                                                      if r.chatter_now is not None and not pd.isna(r.chatter_now) else "")]
        if r.watchers is not None and not pd.isna(r.watchers):
            bits.append(f"watchers {TREND_ICONS[r.watching]}" + (f" ({r.watchers_pct:+.1f}% since {r.watchers_since})"
                                                               if r.watchers_pct is not None and not pd.isna(r.watchers_pct)
                                                               else f" ({int(r.watchers):,})"))
        crowd = timing.get(r.symbol)
        tail = f" · your feeds: {crowd}" if crowd and crowd != "usual attention" else ""
        lines.append(f"- **{r.symbol}** {TREND_ICONS[r.attention]}: " + ", ".join(bits) + tail)
    st.markdown("\n".join(lines))
    from trade_ideas.core import analytics

    checked = pd.to_datetime(table["checked_at"], utc=True).max().tz_convert(analytics._zone(settings.display_timezone()))
    st.caption(f"Last checked {checked.strftime('%b %d %I:%M %p')}. Building attention while your "
               "feeds are early can mean the crowd is still arriving; fading attention after a late move often marks "
               "the end of it. This is context, not a tested signal: there's no saved history to test it on yet.")


MIN_TRUSTED_TRADES = 30
MIN_TRUSTED_WEEKS = 12
STRATEGY_FEATURES = ["source", "with_market", "vol_regime", "confluence", "sources", "velocity",
                     "detail_score", "plan", "rr_bucket", "vix_spike", "basis", "iv_rv", "momentum", "stock_vol"]


def strategy_tab(featured: pd.DataFrame, bars: pd.DataFrame, horizons: tuple[int, ...]) -> None:
    st.caption(
        "Trade a rule like a small account: which calls to take, how many positions at once, and how long to "
        "hold. Entries use the first price someone could have traded, slippage is charged both ways, and an "
        "author's record only counts calls that had already closed, so nothing here uses hindsight."
    )
    c1, c2, c3, c4 = st.columns(4)
    default_h = int(CFG["scorecard_horizon"])
    horizon = c1.selectbox("Hold (trading days)", horizons,
                           index=horizons.index(default_h) if default_h in horizons else 0, key="strat_horizon")
    direction = c2.selectbox("Direction", ["both", "long", "short"],
                             format_func={"both": "Longs and shorts", "long": "Longs only",
                                          "short": "Shorts only"}.get, key="strat_direction")
    basis = c3.selectbox("P&L", ["raw", "excess"],
                         format_func=lambda b: "Stock's own move" if b == "raw" else f"Hedged with {BENCHMARK}",
                         key="strat_basis",
                         help=f"Hedged: each trade earns its move minus {BENCHMARK}'s over the same days.")
    slippage = c4.number_input("Slippage per side (bps)", 0.0, 100.0, float(CFG["slippage_bps"]), step=5.0,
                               key="strat_slippage")
    d1, d2, d3, d4, d5 = st.columns(5)
    max_positions = d1.number_input("Max open positions", 1, 50, 10, key="strat_positions",
                                    help="Each new trade gets 1/this of the account at entry.")
    max_new = d2.number_input("Max new trades a day", 1, 20, 5, key="strat_new",
                              help="On busy days the calls whose authors have the best record so far go first.")
    min_calls = d3.number_input("Author's closed calls at least", 0, 200, 0, key="strat_min_calls",
                                help="Only calls from authors with this many calls already closed before entry.")
    min_score = d4.number_input("Author's record so far at least (%)", -20.0, 20.0, 0.0, step=0.25,
                                key="strat_min_score",
                                help="Average return of the author's earlier closed calls, shrunk toward 0 when "
                                     f"there are few (as if {int(CFG['shrinkage_calls'])} extra flat calls). "
                                     "Only applies when the author's closed calls minimum is above 0.")
    stop_atr = d5.number_input("Stop (ATRs from entry, 0 = none)", 0.0, 10.0, 0.0, step=0.5, key="strat_stop_atr",
                               help="Exit when price moves this many ATRs against the trade (ATR from the 14 sessions "
                                    "before entry). A day that opens past the stop exits at that open, so gaps cost "
                                    "their full size.")
    allowed: dict[str, list[str]] = {}
    with st.expander("Only take calls where..."):
        cols = st.columns(3)
        for index, feature in enumerate(f for f in STRATEGY_FEATURES if f in featured):
            buckets = sorted(featured[feature].dropna().astype(str).unique())
            chosen = cols[index % 3].multiselect(scorecard.FEATURES[feature], buckets, default=buckets,
                                                 key=f"strat_f_{feature}")
            if set(chosen) != set(buckets):
                allowed[feature] = chosen

    rule = strategy.Rule(
        horizon=int(horizon), basis=basis, direction=direction, allowed=allowed,
        min_prior_calls=int(min_calls), min_prior_score=float(min_score) if min_calls > 0 else None,
        max_positions=int(max_positions), max_new_per_day=int(max_new), slippage_bps=float(slippage),
        stop_atr=float(stop_atr),
    )
    if bars.empty or not (bars["symbol"] == BENCHMARK).any():
        st.warning(f"No {BENCHMARK} prices yet: click **🔄 Refresh price history** above.")
        return
    result = strategy.backtest(featured, bars, rule)
    picks, curve, s = result["trades"], result["curve"], result["stats"]
    if not s["trades"]:
        st.info("No calls match this rule (or none have prices yet). Loosen the filters.")
        return
    if basis == "excess" and "raw" in result["basis"]:
        st.info(f"No {BENCHMARK} prices for the hedge yet, so P&L uses the stock's own move.")
    bench = strategy.curve_stats(result["bench"])
    taken_days = pd.to_datetime(picks.loc[picks["taken"], "fill_date"])
    weeks = taken_days.dt.strftime("%G-%V").nunique()
    if s["trades"] < MIN_TRUSTED_TRADES or weeks < MIN_TRUSTED_WEEKS:
        st.warning(f"Small sample: {s['trades']} trades, entered in {weeks} different weeks. Treat these numbers as "
                   f"a rough sketch until there are at least {MIN_TRUSTED_TRADES} trades spread over "
                   f"{MIN_TRUSTED_WEEKS} weeks (about 3 months); one lucky week can make a rule look great.")
    m = st.columns(6)
    m[0].metric("Total return", f"{s['total_pct']:+.1f}%",
                delta=f"{s['total_pct'] - bench['total_pct']:+.1f} pp vs {BENCHMARK}" if bench["total_pct"] is not None else None)
    m[1].metric("Annualized", f"{s['annual_pct']:+.1f}%")
    m[2].metric("Sharpe", f"{s['sharpe']:.2f}" if s["sharpe"] is not None else "—",
                help=f"Annualized, from daily account changes. {BENCHMARK} over the same days: "
                     + (f"{bench['sharpe']:.2f}" if bench["sharpe"] is not None else "—"))
    m[3].metric("Worst drawdown", f"{s['max_dd_pct']:.1f}%",
                help="Open trades are marked at every close, so dips while a trade is open count."
                     if result.get("marked") else
                     "Measured on closed trades (some stocks have no cached daily bars): swings while trades are "
                     "open aren't all seen, so the real figure may be worse.")
    stopped = int(picks.loc[picks["taken"], "stopped"].sum()) if "stopped" in picks else 0
    unstoppable = int(picks["no_stop"].astype(bool).sum()) if stop_atr and "no_stop" in picks else 0
    m[4].metric("Trades", f"{s['trades']:,}", help=f"{len(picks):,} calls matched the rule; the rest didn't fit."
                + (f" {stopped:,} taken trades hit the stop." if stop_atr else "")
                + (f" {unstoppable:,} calls were skipped: too little price history before entry to set the stop."
                   if unstoppable else ""))
    m[5].metric("Win rate", f"{s['win_rate']:.0%}",
                help=f"Average trade {s['avg_trade_pct']:+.2f}% (wins {s['avg_win_pct'] or 0:+.2f}%, "
                     f"losses {s['avg_loss_pct'] or 0:+.2f}%), profit factor {s['profit_factor'] or '—'}, "
                     f"{s['avg_open'] or 0:g} positions open on average.")

    chart = pd.DataFrame({"Strategy": curve, BENCHMARK: result["bench"]})
    chart.index = pd.to_datetime(chart.index)
    st.line_chart(chart, color=["#338ced", "#e76624"], y_label="Account (start = 100)", x_label=None)

    st.markdown("**Does it hold up on newer calls?**")
    st.caption(f"The same rule run on its own over the older calls and the newest {float(CFG['oos_fraction']):.0%}. "
               "If you keep adjusting the rule until the newer period looks good, the newer period stops being a "
               "fair test.")
    periods = result["periods"].assign(win_rate=lambda f: f["win_rate"].astype(float) * 100)
    st.dataframe(periods, hide_index=True, width="stretch", column_config={
        "win_rate": st.column_config.NumberColumn("win rate", format="%.0f%%"),
        "avg_trade_pct": st.column_config.NumberColumn("avg trade", format="%+.2f%%"),
        "total_pct": st.column_config.NumberColumn("total", format="%+.1f%%"),
        "annual_pct": st.column_config.NumberColumn("annualized", format="%+.1f%%"),
        "max_dd_pct": st.column_config.NumberColumn("worst drawdown", format="%.1f%%"),
        "bench_total_pct": st.column_config.NumberColumn(f"{BENCHMARK} total", format="%+.1f%%"),
        "bench_sharpe": st.column_config.NumberColumn(f"{BENCHMARK} Sharpe", format="%.2f"),
    })

    folds = result.get("folds")
    if folds is not None and not folds.empty:
        beat = folds["beat_benchmark"].dropna()
        st.markdown(f"**Period by period:** the rule beat {BENCHMARK} in {int(beat.sum())} of {len(beat)} stretches "
                    "of equal size." if len(beat) else "**Period by period**")
        st.caption("The calls cut into equal stretches by entry date, each traded on its own. A rule worth trading "
                   "should hold up in most of them, not win big in one.")
        st.dataframe(folds.assign(win_rate=lambda f: f["win_rate"].astype(float) * 100), hide_index=True,
                     width="stretch", column_config={
                         "win_rate": st.column_config.NumberColumn("win rate", format="%.0f%%"),
                         "avg_trade_pct": st.column_config.NumberColumn("avg trade", format="%+.2f%%"),
                         "total_pct": st.column_config.NumberColumn("total", format="%+.1f%%"),
                         "annual_pct": st.column_config.NumberColumn("annualized", format="%+.1f%%"),
                         "max_dd_pct": st.column_config.NumberColumn("worst drawdown", format="%.1f%%"),
                         "bench_total_pct": st.column_config.NumberColumn(f"{BENCHMARK} total", format="%+.1f%%"),
                         "bench_sharpe": st.column_config.NumberColumn(f"{BENCHMARK} Sharpe", format="%.2f"),
                         "beat_benchmark": st.column_config.CheckboxColumn(f"beat {BENCHMARK}"),
                     })

    with st.expander(f"Trades ({s['trades']:,} taken, {len(picks) - s['trades']:,} skipped)"):
        show_skipped = st.toggle("Show skipped calls too", key="strat_show_skipped")
        log = picks if show_skipped else picks[picks["taken"]]
        log = log.assign(side=log["direction"].map({1: "long", -1: "short"}))
        columns = ["fill_date", "exit_date", "ticker", "side", "source", "author", "prior_calls", "prior_score",
                   "pnl_pct", "stopped", "skip", "url"]
        st.dataframe(log[[c for c in columns if c in log]].sort_values("fill_date", ascending=False),
                     hide_index=True, width="stretch", column_config={
                         "fill_date": "entry", "exit_date": "exit",
                         "prior_calls": st.column_config.NumberColumn("author's closed calls"),
                         "prior_score": st.column_config.NumberColumn("author's record so far", format="%+.2f%%"),
                         "pnl_pct": st.column_config.NumberColumn("P&L after costs", format="%+.2f%%"),
                         "stopped": st.column_config.CheckboxColumn("hit stop"),
                         "skip": "skipped because", "url": _common.POST_LINK,
                     })


@st.cache_data(ttl=300, show_spinner=False)
def _hurst_now(db_path: str, version: tuple) -> pd.DataFrame:
    """Each cached ticker's newest Hurst reading and what it says (trends, snaps back, or neither)."""
    del version
    bars = market_data.load_bars(Path(db_path))
    rows = []
    if not bars.empty:
        for symbol, group in bars.groupby("symbol"):
            value = fractal.hurst(group)
            if value is not None:
                rows.append({"ticker": symbol, "hurst": value, "tendency": fractal.hurst_label(value)})
    return pd.DataFrame(rows, columns=["ticker", "hurst", "tendency"])


def hurst_section(now: pd.DataFrame, featured: pd.DataFrame) -> None:
    """🌀 Trend or snap back: the Hurst exponent of the most-called tickers, and whether fitting it paid."""
    c = fractal.config()
    st.subheader("🌀 Trend or snap back (Hurst exponent)")
    st.caption(
        f"How a ticker's moves have grown with time over its last {int(c['hurst_window'])} sessions. About 0.5 is a "
        f"random walk; **{float(c['hurst_trending']):g} or more** means moves have tended to keep going (breakouts "
        f"over fades); **{float(c['hurst_reverting']):g} or less** means they have tended to snap back (fades over "
        "breakouts). A 100-session reading is rough (about ±0.08 for a random walk), so it is tested below rather "
        "than trusted: a call **fits the tendency** when it goes with the recent move in a trending stock or "
        "against it in a mean-reverting one. Shorts against a strong uptrend in a trending stock say so in their "
        "warning on Setups."
    )
    horizon = int(CFG["scorecard_horizon"])
    table = scorecard.signal_table(featured, horizon)
    title = scorecard.FEATURES["hurst_fit"]
    history = table[(table["feature"] == title) & (table["bucket"] != "unknown")] if not table.empty else table
    if history.empty:
        st.caption("How calls did by fit: not enough past calls with 100 sessions of history before them yet.")
    else:
        st.caption(f"How past calls did, {horizon} days after ({table.attrs.get('basis', 'excess')}): "
                   + " · ".join(f"**{r.bucket}** {r.avg_return_pct:+.2f}% avg, {r.hit_rate:.0%} hit ({r.n} calls)"
                                for r in history.itertuples(index=False)) + ".")
    if now.empty:
        st.info("No ticker has enough cached history for a reading yet. Click **🔄 Refresh price history**.")
        return
    counts = featured.groupby("ticker").size().rename("calls")
    view = now.merge(counts, left_on="ticker", right_index=True, how="inner").sort_values("calls", ascending=False)
    view = view.head(30).assign(meaning=lambda f: f["tendency"].map(fractal.HURST_MEANING))
    st.dataframe(view[["ticker", "calls", "hurst", "tendency", "meaning"]], hide_index=True, width="stretch",
                 column_config={"hurst": st.column_config.NumberColumn("Hurst", format="%.2f"),
                                "calls": st.column_config.NumberColumn("calls in your feed")})



@st.cache_data(ttl=600, show_spinner=False)
def _pullback_trades(db_path: str, version: tuple) -> pd.DataFrame:
    """The pullback check traded on every cached stock (edge/pullback.py), rebuilt when the price cache changes."""
    del version
    bars = market_data.load_bars(Path(db_path))
    skip = {BENCHMARK, *regime.symbols()}  # the index, the VIX and the 10-year yield aren't stocks to trade
    return pullback.backtest(bars, exclude=skip)


def pullback_section(db_path: str, version: tuple, featured: pd.DataFrame) -> None:
    """🎯 Pullback check: how past calls that passed did, and the rule traded on every cached stock."""
    c = pullback.config()
    st.subheader("🎯 Pullback check (Robbins Cup pullback on daily bars)")
    st.caption(
        "The video's four steps with daily bars standing in for order flow: the stock trends your way, the price is "
        f"inside the 0.705-0.886 retracement and below the value the move built, sellers fail twice at the low (a "
        f"long lower wick on {float(c['vol_mult']):g}x volume, then a bar that holds it and closes up), and the swing "
        f"high is at least {float(c['min_rr']):g}R away. The gamma regime isn't tested: there's no gamma history."
    )
    horizon = int(CFG["scorecard_horizon"])
    table = scorecard.signal_table(featured, horizon)
    title = scorecard.FEATURES["pullback"]
    history = table[(table["feature"] == title) & (table["bucket"] != "unknown")] if not table.empty else table
    if history.empty:
        st.caption("How calls did by verdict: no past calls with enough daily history before them yet.")
    else:
        st.caption(f"How past calls did, {horizon} days after ({table.attrs.get('basis', 'excess')}): "
                   + " · ".join(f"**{r.bucket}** {r.avg_return_pct:+.2f}% avg, {r.hit_rate:.0%} hit ({r.n} calls)"
                                for r in history.itertuples(index=False)) + ".")
    if not st.checkbox("Also trade it on every stock with cached prices (not just posted calls)",
                       key="siglab_pullback_wide",
                       help="Every close where the check passes becomes a trade at the next open: stop below the "
                            "failure (at the open if a bar gaps past it), target the swing high from the bar after "
                            f"the fill, or out at the close after {int(c['hold_days'])} sessions. A bar that touches "
                            "both counts as a stop. No costs."):
        return
    with st.spinner("Replaying the pullback check on every cached stock…"):
        trades = _pullback_trades(db_path, version)
    if trades.empty:
        st.info("No passes in the cached prices. Passes are rare by design; more tickers or a longer "
                "[edge] bars_range gives the test more to work with.")
        return
    stats = pullback.summary(trades)
    whole = stats["all"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Trades", f"{whole['trades']:,}", help=f"Across {trades['symbol'].nunique():,} stocks.")
    m2.metric("Win rate", f"{whole['win_rate']:.0f}%", help="The video claims 60-65% (on intraday futures).")
    m3.metric("Average R", f"{whole['avg_r']:+.2f}R", help=f"{whole['avg_return_pct']:+.2f}% a trade, held "
                                                            f"{whole['avg_bars']:g} sessions on average.")
    m4.metric("Profit factor", "n/a" if whole["profit_factor"] is None else f"{whole['profit_factor']:.2f}",
              help="Winning R over losing R. The video claims about 1.8.")
    rows = [{"trades": name, **stats[key]} for name, key in (("older half", "older"), ("newer half", "newer"))]
    rows += [{"trades": side + "s", **stats["by_side"][side]} for side in ("long", "short")]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                 column_config={"trades": "", "win_rate": st.column_config.NumberColumn("win %", format="%.0f%%"),
                                "avg_r": st.column_config.NumberColumn("avg R", format="%+.2f"),
                                "profit_factor": st.column_config.NumberColumn("profit factor", format="%.2f"),
                                "avg_return_pct": st.column_config.NumberColumn("avg return", format="%+.2f%%"),
                                "avg_bars": st.column_config.NumberColumn("sessions held", format="%.1f")})
    if whole["trades"] < 30:
        st.caption(f"Only {whole['trades']} trades: too few to trust either way.")
    with st.expander("Every trade"):
        st.dataframe(trades.sort_values("entry_date", ascending=False), hide_index=True, width="stretch")


main()
