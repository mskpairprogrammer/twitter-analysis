"""Combined top ideas: blend the current X and Stocktwits reviews with Gemini.

Unlike the per-source review tabs, this is a single on-demand call, not a background
worker: it takes whatever is already scored on each source's "Top ideas" tab (optionally
filtered by the dates set in the X and Stocktwits windows) and asks Gemini to pick and
rank a blended list.
"""

from __future__ import annotations

from contextlib import closing
from pathlib import Path

import pandas as pd
import streamlit as st

from trade_ideas.ui import bg_ui
from trade_ideas.core import analytics
from trade_ideas.core import chat_store
from trade_ideas.combined import combined_rankings
from trade_ideas.pages.x import dashboard
from trade_ideas.core import date_window
from trade_ideas.core import extractors
from trade_ideas.core import market_data
from trade_ideas.core import medallion
from trade_ideas.core import settings
from trade_ideas.edge import hold_risk
from trade_ideas.edge import regime
from trade_ideas.edge import setups
from trade_ideas.stocktwits import stocktwits_rankings
from trade_ideas.stocktwits import stocktwits_store
from trade_ideas.taste import taste
from trade_ideas.taste import taste_edge


@st.cache_data(ttl=30, show_spinner=False)
def _cached_ticker_options(
    db_path: str,
    x_sig: tuple,
    st_sig: tuple,
    combined_job_id: str | None,
    x_start: str | None,
    x_end: str | None,
    st_start: str | None,
    st_end: str | None,
) -> list[str]:
    del x_sig, st_sig
    from trade_ideas.tradingview import tv_rankings

    path = Path(db_path)
    tv_tickers = {i["ticker"] for i in tv_rankings.top_ideas(path, limit=100_000, start_date=st_start,
                                                             end_date=st_end) if i["ticker"]}
    return sorted(
        tv_tickers
        | set(stocktwits_rankings.available_tickers(path, source="x", start_date=x_start, end_date=x_end))
        | set(stocktwits_rankings.available_tickers(path, source="stocktwits", start_date=st_start, end_date=st_end))
        | (set(combined_rankings.job_tickers(path, combined_job_id)) if combined_job_id else set())
    )


@st.cache_data(ttl=30, show_spinner=False)
def _cached_tv_count(
    db_path: str,
    sig: tuple,
    start_date: str | None,
    end_date: str | None,
    tickers: tuple[str, ...] | None,
) -> int:
    """Reviewed TradingView ideas in the window (they go to Gemini with the X and Stocktwits ideas)."""
    del sig
    from trade_ideas.tradingview import tv_rankings

    return len(tv_rankings.top_ideas(Path(db_path), limit=100_000, start_date=start_date, end_date=end_date,
                                     tickers=tickers))


_SOURCE_NAMES = {"x": "X", "stocktwits": "Stocktwits", "tradingview": "TradingView"}


@st.cache_data(ttl=30, show_spinner=False)
def _cached_scored_count(
    db_path: str,
    source: stocktwits_rankings.Source,
    sig: tuple,
    start_date: str | None,
    end_date: str | None,
    tickers: tuple[str, ...] | None,
) -> int:
    del sig
    return stocktwits_rankings.scored_count(
        Path(db_path), source=source, start_date=start_date, end_date=end_date, tickers=tickers
    )


@st.cache_data(ttl=30, show_spinner=False)
def _cached_items_frame(
    db_path: str,
    job_id: str,
    x_start: str | None,
    x_end: str | None,
    st_start: str | None,
    st_end: str | None,
    tickers: tuple[str, ...] | None,
) -> tuple[pd.DataFrame, int]:
    return combined_rankings.items_frame(
        Path(db_path),
        job_id,
        x_start=x_start,
        x_end=x_end,
        st_start=st_start,
        st_end=st_end,
        tickers=tickers,
    )


@st.cache_data(ttl=600, show_spinner=False)
def _cached_taste(db_path: str, job_id: str, ranks: tuple[tuple[str, int], ...], trained_at: str) -> pd.DataFrame:
    del trained_at  # cache key: a retrained model rescores
    frame = pd.DataFrame(list(ranks), columns=["source", "rank"])
    return taste_edge.annotate(Path(db_path), job_id, frame)[["rank", "taste", "both"]]


@st.cache_data(ttl=600, show_spinner=False)
def _cached_missed(db_path: str, job_id: str, trained_at: str, feedback: int) -> list[dict]:
    del trained_at, feedback
    return taste_edge.missed(Path(db_path), job_id)


def _with_taste(path: Path, job_id: str, frame: pd.DataFrame) -> tuple[pd.DataFrame, dict | None]:
    """Add the For you taste score and ⭐🎯 badge; once taste is proven, it also breaks evidence ties."""
    metrics = taste.load_metrics(path)
    if not metrics or frame.empty:
        return frame, None
    scored = _cached_taste(str(path), job_id, tuple(zip(frame["source"], frame["rank"].astype(int))),
                           metrics.get("trained_at", ""))
    out = frame.merge(scored, on="rank", how="left")
    edge = taste_edge.result(path)
    if edge and edge.get("passes"):
        out = taste_edge.tie_break(out)
    return out, edge or {}


def _taste_section(path: Path, job_id: str, edge: dict | None) -> None:
    """Below the ranking: does your taste make money, and what you'd like that wasn't ranked."""
    if edge is None:
        return
    metrics = taste.load_metrics(path) or {}
    with closing(medallion.connect(path)) as db:
        taste.ensure_schema(db)
        verdicts = db.execute("SELECT COUNT(*) FROM taste_feedback").fetchone()[0]
    picks = _cached_missed(str(path), job_id, metrics.get("trained_at", ""), verdicts)
    with st.expander(f"⭐ Your taste vs this ranking · {len(picks)} posts you'd like that weren't ranked"):
        if edge.get("verdict"):
            (st.success if edge.get("passes") else st.info)("**Does your taste make money?** " + edge["verdict"])
            liked, feed = edge["liked"], edge["feed"]
            if liked["calls"] and feed["calls"]:
                st.caption(f"Calls in posts you liked: {liked['avg_pct']:+.2f}% avg over {edge['horizon']} days vs SPY "
                           f"({liked['calls']} priced, {liked['hit_rate']:.0%} won) · every other feed call: "
                           f"{feed['avg_pct']:+.2f}% ({feed['calls']}, {feed['hit_rate']:.0%} won). "
                           f"Checked {edge['computed_at'][:16].replace('T', ' ')} UTC; re-test on **For you**.")
        else:
            st.caption("The money test hasn't run yet: **For you › Test my taste**, or wait for the pipeline.")
        if not picks:
            st.caption("Nothing in this period matches your taste closely enough that wasn't ranked.")
        for pick in picks:
            who = f"@{pick['author']}" if pick["source"] == "x" else pick["author"]
            text = " ".join(pick["text"].split())
            text = (text[:220] + ("…" if len(text) > 220 else "")).replace("$", "\\$")
            source = _SOURCE_NAMES.get(pick["source"], pick["source"])
            liked = " · you liked it" if pick["liked"] else ""
            st.markdown(f"**{pick['taste']:.0f}%** · [{who}]({pick['url']}) · {source}{liked}  \n{text}")
            st.caption(f"Not ranked: {pick['why_not']}".replace("$", "\\$"))


_COMBINED_AUTHOR_LINK = st.column_config.LinkColumn(
    "author", display_text=r"https://(?:x\.com|stocktwits\.com|www\.tradingview\.com/u)/([^/]+)"
)


def _with_mixed_author_links(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty or "author" not in frame.columns or "source" not in frame.columns:
        return frame
    out = frame.copy()
    links: list[str | None] = []
    for source, author in zip(out["source"].tolist(), out["author"].tolist()):
        handle = str(author or "").strip().lstrip("@")
        if not handle:
            links.append(None)
        elif source == "x":
            links.append(f"https://x.com/{handle}")
        elif source == "tradingview":
            links.append(f"https://www.tradingview.com/u/{handle}/")
        else:
            links.append(f"https://stocktwits.com/{handle}")
    out["author"] = links
    return out


@st.cache_data(ttl=30, show_spinner=False)
def _cached_bar_details(
    db_path: str,
    picked: tuple[tuple[str, str | None], ...],
    x_start: str | None,
    x_end: str | None,
    st_start: str | None,
    st_end: str | None,
    show_all: bool,
) -> pd.DataFrame:
    return combined_rankings.bar_details_frame(
        Path(db_path),
        list(picked),
        x_start=x_start,
        x_end=x_end,
        st_start=st_start,
        st_end=st_end,
        show_all=show_all,
    )


def _format_window_label(start: str, end: str) -> str:
    if start == "0001-01-01" and end == "9999-12-31":
        return "All time"
    return f"{start} → {end}"


def _job_window(job: combined_rankings.CombinedStatus) -> str:
    """The date window a ranking was made for, as one label (X and Stocktwits share a window)."""
    x_label = _format_window_label(job.x_start_date, job.x_end_date) if job.x_start_date and job.x_end_date else "All time"
    st_label = (
        _format_window_label(job.st_start_date, job.st_end_date) if job.st_start_date and job.st_end_date else "All time"
    )
    return x_label if x_label == st_label else f"X: {x_label} | Stocktwits: {st_label}"


@st.fragment
def _moves_with(path: Path, frame: pd.DataFrame) -> list[str]:
    """'moves with' notes from cached daily prices only (nothing is downloaded here)."""
    try:
        from trade_ideas.edge import edge_store

        held = edge_store.journal(path)
        symbols = [s for s in map(setups.normalize_symbol, frame["ticker"]) if s]
        symbols += list(held["ticker"].dropna().unique()) if not held.empty else []
        return hold_risk.moves_with(frame, market_data.load_bars(path, sorted(set(symbols))), held=held)
    except Exception:  # noqa: BLE001 - a warning must never break the page
        return [""] * len(frame)


def _sentiment_chart_section(
    path: Path,
    *,
    x_start: str | None,
    x_end: str | None,
    st_start: str | None,
    st_end: str | None,
    tickers: tuple[str, ...] | None,
    summary: pd.DataFrame,
) -> None:
    st.divider()
    st.subheader("Sentiment by ticker (X + Stocktwits)")
    if summary.empty:
        st.info("No tips with tickers match the active filters.")
        return

    total = len(summary)
    top_n = (
        st.slider(
            "Top N tickers",
            min_value=1,
            max_value=total,
            value=min(15, total),
            key="combined_top_n_tickers",
        )
        if total > 1
        else total
    )
    top = summary.head(top_n)
    event = st.altair_chart(
        dashboard.build_sentiment_chart(top),
        width="stretch",
        on_select="rerun",
        key="combined_sentiment_by_ticker",
    )
    picked = dashboard.parse_bar_selection(event)
    if not picked:
        st.caption("Click any bar segment to see matching X and Stocktwits posts (Shift+click for multiple).")
        return

    chosen = sorted({ticker for ticker, _ in picked})
    if len(picked) == 1:
        ticker, sentiment = picked[0]
        heading = f"Details · {ticker}" + (f" ({sentiment})" if sentiment else "")
        toggle_label = f"Show all sentiments for {ticker}"
    else:
        heading = f"Details · {', '.join(chosen)}"
        toggle_label = "Show all sentiments for selected tickers"
    left, right = st.columns([3, 2])
    left.markdown(f"#### {heading}")
    show_all = right.checkbox(toggle_label, value=False, key="combined_bar_details_all_sentiments")
    details = _cached_bar_details(
        str(path),
        tuple(picked),
        x_start,
        x_end,
        st_start,
        st_end,
        show_all,
    )
    details = analytics.format_timestamps(details, ("created_at",), settings.display_timezone())
    dashboard.render_table(
        "combined_bar_details",
        _with_mixed_author_links(details),
        caption=(
            f"{len(details)} matching post{'s' if len(details) != 1 else ''} across X & Stocktwits · "
            "click empty chart space to clear"
        ),
        column_config={
            "author": _COMBINED_AUTHOR_LINK,
            "url": dashboard.LINK_COLUMN,
            "summary": st.column_config.TextColumn(width="large"),
        },
    )


def _render_consolidated_results(
    path: Path,
    current: combined_rankings.CombinedStatus,
    *,
    latest: combined_rankings.CombinedStatus | None = None,
    x_start: str | None,
    x_end: str | None,
    st_start: str | None,
    st_end: str | None,
    active_tickers: tuple[str, ...] | None,
    is_filtered: bool,
) -> pd.DataFrame:
    empty = pd.DataFrame()
    if current.job_id is None:
        st.info("Run a consolidation to see a combined ranking.")
        return empty
    stamp = analytics.format_timestamp(current.created_at, settings.display_timezone())
    job_window = _job_window(current)
    window_suffix = f" · Dates: {job_window}"
    ticker_suffix = (
        f" · Tickers: {', '.join('$' + t for t in current.tickers.split(',') if t)}"
        if current.tickers
        else ""
    )
    st.caption(
        f"Consolidated: {stamp} · Gemini model: {current.model} · "
        f"from {current.x_count} X, {current.st_count} Stocktwits and {current.tv_count} TradingView ideas"
        f"{window_suffix}{ticker_suffix}."
    )
    if latest is not None and latest.job_id and latest.job_id != current.job_id:
        if latest.status == "error":
            st.warning(f"The newest consolidation failed ({latest.error}); showing the last good ranking for this period.")
        else:
            st.caption(f"A newer ranking exists for {_job_window(latest)}; this one matches the period you're viewing.")
    if current.status == "error":
        st.error(f"Last consolidation failed: {current.error}")
        return empty
    viewing = _format_window_label(x_start, x_end) if x_start and x_end else "All time"
    # An all-time ranking covers every period, so it is filtered to the one being viewed; a ranking
    # for another specific period is shown whole (filtering it would usually leave nothing).
    mismatch = _job_window(current) not in (viewing, "All time")
    if mismatch:
        # A ranking for another period: show it whole rather than filtering it down to nothing.
        st.info(
            f"This ranking was made for **{_job_window(current)}**, not the period you're viewing "
            f"(**{viewing}**). Click **Consolidate with Gemini** above to rank this period's ideas."
        )
    frame, total_items = _cached_items_frame(
        str(path),
        current.job_id,
        None if mismatch else x_start,
        None if mismatch else x_end,
        None if mismatch else st_start,
        None if mismatch else st_end,
        active_tickers,
    )
    if total_items == 0:
        st.info("No reviewed posts yet.")
        return empty
    if frame.empty:
        st.info(
            f"None of the {total_items} ideas in this ranking match the active date/ticker filters. "
            "Click **Consolidate with Gemini** above to rank this period's ideas, or adjust the sidebar filters."
        )
        return empty
    if is_filtered and len(frame) < total_items:
        st.caption(
            f"Showing {len(frame)} of {total_items} consolidated ideas matching the active filters."
        )
    frame = analytics.format_timestamps(frame, ("created_at",), settings.display_timezone())
    symbols = [s for s in map(setups.normalize_symbol, frame["ticker"]) if s]
    cached_quotes = market_data.quotes(path, symbols)
    if cached_quotes:
        annotated = setups.annotate(frame, cached_quotes)
        frame = annotated.drop(columns=["symbol", "progress_pct", "stop_atr", "dist_entry_pct"])
        frame = frame.rename(columns={"state": "setup", "price": "last_price"})
    frame["moves_with"] = _moves_with(path, frame)
    for column in ("ticker", "direction", "entry", "target", "stop", "thesis"):
        frame[column] = frame[column].fillna("Not extracted")
    frame, edge = _with_taste(path, current.job_id, frame)
    taste_note = ""
    if edge is not None:
        taste_note = (" **taste** is how well each post matches what you like (For you); "
                      f"{taste_edge.BADGE} marks a top-10 pick that matches it too. "
                      + ("Your taste has beaten random calls, so it breaks ties between ideas with similar evidence."
                         if edge.get("passes") else "It doesn't change the order: your taste isn't proven to make money."))
    dashboard.render_table(
        "combined_top_ideas",
        _with_mixed_author_links(frame),
        caption=(
            "Combined ranking chosen by Gemini across X, Stocktwits and TradingView, ordered by **evidence**: the expected "
            "return vs SPY measured from the author's past calls and signals that held up out of sample. "
            "Setup detail is only a minimum bar. Fields are model-selected quotes; verify the original post "
            "before acting. See **Edge › Track record** for whether the ranking has beaten a random pick."
            + taste_note
        ),
        column_config={
            "author": _COMBINED_AUTHOR_LINK,
            "url": st.column_config.LinkColumn("post", display_text="open"),
            "evidence": st.column_config.NumberColumn(
                "evidence", format="%+.2f%%",
                help=f"Expected {settings.edge()['scorecard_horizon']}-day return vs SPY from measured history "
                     "(author record + validated signals).",
            ),
            "safety_flags": st.column_config.TextColumn("flags", help="Penny stock, thin volume, earnings, stale, hype, against the market trend."),
            "taste": st.column_config.ProgressColumn(
                "taste", min_value=0, max_value=100, format="%.0f%%",
                help="How much this post looks like the ones you like (Combined › For you). 50% is neutral.",
            ),
            "both": st.column_config.TextColumn(
                taste_edge.BADGE, help="Gemini ranked it in the top 10 and it matches your taste.", width="small",
            ),
            "moves_with": st.column_config.TextColumn(
                "moves with",
                help="A higher-ranked idea, or a trade in your journal, in the same direction whose last 60 daily "
                     "returns correlate with this one (Setups › [risk] correlation_threshold). Taking both is one bigger bet.",
            ),
        },
    )
    together = hold_risk.moves_with_summary(list(frame["moves_with"]))
    if together:
        st.warning(together)
    _taste_section(path, current.job_id, edge)
    return frame


@st.fragment
def _chat_section(
    path: Path,
    *,
    ideas_frame: pd.DataFrame,
    sentiment_summary: pd.DataFrame,
    missing_key: str | None,
) -> None:
    st.divider()
    header_left, header_right = st.columns([4, 1], vertical_alignment="bottom")
    header_left.subheader("💬 Gemini scenario & impact chat")
    history: list[dict] = st.session_state.setdefault("combined_chat_messages", [])
    if header_right.button("New chat", disabled=not history, key="combined_chat_clear",
                           help="Start a fresh conversation. This one stays saved in Chat history."):
        st.session_state["combined_chat_messages"] = []
        st.session_state.pop("combined_chat_id", None)
        st.rerun()
    saved_id = st.session_state.get("combined_chat_id")
    this_chat, all_chats, keep_note = st.columns([1.3, 1.3, 3], vertical_alignment="center")
    if saved_id and history:
        chat_store.show_link(this_chat, "💾 Saved: open this chat", saved_id)
    chat_store.show_link(all_chats, "🗂️ All saved chats")
    keep_note.caption(f"Chats are saved for {chat_store.retention_days()} days after their last message.")

    model_options = st.session_state.get("combined_live_models") or combined_rankings.list_gemini_chat_models(
        fetch_remote=False
    )
    ctrl_model, ctrl_refresh, ctrl_custom, ctrl_web = st.columns([2, 0.7, 1.3, 1.4], vertical_alignment="bottom")
    selected_option = ctrl_model.selectbox(
        "Gemini chat model",
        options=[*model_options, "Custom…"],
        key="combined_chat_model",
        help="Pick a stronger Gemini model (e.g. Pro) for deeper chart/scenario analysis, or choose Custom…",
    )
    if ctrl_refresh.button(
        "🔄",
        disabled=bool(missing_key),
        key="combined_chat_refresh_models",
        help="Fetch all live Gemini models available on your API key",
    ):
        with st.spinner("Loading live Gemini models…"):
            st.session_state["combined_live_models"] = combined_rankings.list_gemini_chat_models(fetch_remote=True)
        st.rerun()
    if selected_option == "Custom…":
        selected_model: str | None = (
            ctrl_custom.text_input(
                "Custom model ID",
                key="combined_chat_custom_model",
                placeholder="e.g. gemini-2.5-pro",
            ).strip()
            or None
        )
    else:
        selected_model = selected_option
    missing_custom_model = selected_option == "Custom…" and not selected_model
    use_web_tools = ctrl_web.checkbox(
        "Web search & URL lookup",
        value=True,
        key="combined_chat_web_tools",
        help="Let Gemini use Google Search / URL context and resolve pasted X/Stocktwits links.",
    )
    if missing_custom_model:
        st.caption("Enter a custom Gemini model ID above to send a chat message.")

    st.caption(
        f"Post a scenario, X/Stocktwits link, or chart screenshot (PNG/JPG/WEBP) to see how it impacts your "
        f"current trading suggestions · In context: **{len(ideas_frame)}** consolidated ideas and "
        f"**{len(sentiment_summary)}** sentiment tickers."
    )

    if (save_error := st.session_state.pop("combined_chat_save_error", None)):
        st.warning(f"The reply is shown but couldn't be saved to Chat history: {save_error}")
    if history:
        with st.container(height=420, border=True):
            for turn in history:
                with st.chat_message(turn["role"]):
                    for name, _mime, raw_bytes in turn.get("images") or []:
                        st.image(raw_bytes, caption=name, width=280)
                    if turn.get("text"):
                        st.markdown(turn["text"])
                    if turn.get("model"):
                        st.caption(f"Gemini model: {turn['model']}")
    else:
        st.info(
            "Ask a question or attach a chart screenshot below — e.g. "
            '"Project SPY, QQQ, and NVDA targets from this chart and show which of my current ideas are at risk."'
        )

    prompt = st.chat_input(
        "Ask how a chart, fractal, or scenario impacts these trading suggestions…",
        accept_file="multiple",
        file_type=["png", "jpg", "jpeg", "webp"],
        max_upload_size=10,
        disabled=bool(missing_key) or missing_custom_model,
        key="combined_chat_input",
    )
    if not prompt:
        return

    if isinstance(prompt, str):
        user_text, uploaded_files = prompt.strip(), []
    else:
        user_text = (getattr(prompt, "text", None) or "").strip()
        uploaded_files = list(getattr(prompt, "files", None) or [])

    attached_images: list[tuple[str, str, bytes]] = []
    for file_obj in uploaded_files:
        raw_bytes = file_obj.getvalue()
        if raw_bytes:
            attached_images.append((file_obj.name, file_obj.type or "image/png", raw_bytes))
    if not user_text and not attached_images:
        return

    prior_turns = list(history)
    history.append({"role": "user", "text": user_text, "images": attached_images})
    with st.spinner("Analyzing impact with Gemini…"):
        try:
            reply_text, model_used = combined_rankings.chat_reply(
                path,
                message=user_text,
                images=[(mime, raw) for _, mime, raw in attached_images],
                history=prior_turns,
                ideas_frame=ideas_frame,
                sentiment_summary=sentiment_summary,
                use_web_tools=use_web_tools,
                model=selected_model,
            )
        except (ValueError, RuntimeError) as error:
            history.pop()
            st.error(f"Gemini chat failed: {error}")
            return
    history.append({"role": "assistant", "text": reply_text, "images": [], "model": model_used})
    try:
        chat_id = chat_store.save_turn(path, st.session_state.get("combined_chat_id"), role="user",
                                       text=user_text, images=attached_images, model=model_used)
        st.session_state["combined_chat_id"] = chat_store.save_turn(
            path, chat_id, role="assistant", text=reply_text, model=model_used
        )
        chat_store.purge(path)
    except Exception as error:  # noqa: BLE001 - saving must never lose the reply on screen
        st.session_state["combined_chat_save_error"] = str(error)
    st.rerun()


def _market_badge(path: Path) -> None:
    """One line on the market regime ideas are judged against (from cached SPY and VIX closes)."""
    try:
        state = regime.current(path)
    except Exception:  # noqa: BLE001 - a badge must never break the page
        return
    note = ""
    if state.trend in ("up", "down"):
        against = "shorts" if state.trend == "up" else "longs"
        skipped = " and kept out of alerts" if settings.regime()["hard_filter"] else ""
        note = f" {against.capitalize()} are flagged *Against market*{skipped}."
    st.info(f"**Market regime:** {state.summary()}.{note}", icon="🌡️")


def _clear_caches() -> None:
    _cached_ticker_options.clear()
    _cached_tv_count.clear()
    _cached_scored_count.clear()
    _cached_items_frame.clear()


def main() -> None:
    if not st.session_state.get("_app_shell"):
        st.set_page_config(page_title="Combined trade ideas", page_icon="🧭", layout="wide")
    st.title("🧭 Combined top ideas")
    st.caption(
        "Sends the current top X, Stocktwits and TradingView ideas — their ticker, direction, entry, target, "
        "stop and thesis quotes plus local setup-detail scores — to Google Gemini, which picks and "
        "ranks a single blended list. Review posts on the X and Stocktwits **Top ideas** tabs first; "
        "TradingView ideas from the authors you follow are reviewed by the pipeline. "
        "Scores measure stated setup detail, not expected profit; this is not personalized financial "
        "advice."
    )
    path = dashboard.db_path()
    with closing(medallion.connect(path)) as db:
        medallion.init_schema(db)
        stocktwits_store.ensure_schema(db)
        combined_rankings.ensure_schema(db)
    _market_badge(path)

    x_status = stocktwits_rankings.status(path, source="x")
    st_status = stocktwits_rankings.status(path, source="stocktwits")
    current = combined_rankings.latest(path)

    win_start, win_end, _label = date_window.choose_period(path)
    # "All time" means no date filter, so ideas without a stored date still count.
    filter_by_dates = (win_start, win_end) != date_window.ALL_TIME
    x_start, x_end = (win_start, win_end) if filter_by_dates else (None, None)
    st_start, st_end = x_start, x_end
    # Prefer a ranking made for exactly this period; otherwise fall back to the latest one.
    for_window = combined_rankings.latest_for_window(path, x_start, x_end)
    shown = for_window if for_window.job_id else current

    with st.sidebar:
        x_sig = (x_status.job_id, x_status.completed, x_status.failed)
        st_sig = (st_status.job_id, st_status.completed, st_status.failed)
        ticker_options = _cached_ticker_options(
            str(path), x_sig, st_sig, shown.job_id, x_start, x_end, st_start, st_end
        )
        selected_tickers = st.multiselect(
            "Tickers",
            options=ticker_options,
            key="combined_tickers",
            placeholder="All tickers",
            help="Filter both Gemini consolidation inputs and the consolidated ranking table by ticker.",
        )

    active_tickers = tuple(selected_tickers) if selected_tickers else None
    # All reviewed ideas ever (each post's latest review), for "N of M reviewed".
    x_total = _cached_scored_count(str(path), "x", x_sig, None, None, None)
    st_total = _cached_scored_count(str(path), "stocktwits", st_sig, None, None, None)
    x_eligible = _cached_scored_count(str(path), "x", x_sig, x_start, x_end, active_tickers)
    st_eligible = _cached_scored_count(str(path), "stocktwits", st_sig, st_start, st_end, active_tickers)
    from trade_ideas.tradingview import tv_rankings

    tv_counts = tv_rankings.counts(path)
    tv_sig = (tv_counts["reviewed"], tv_counts["failed"])
    tv_total = tv_counts["reviewed"]
    tv_eligible = _cached_tv_count(str(path), tv_sig, st_start, st_end, active_tickers)
    is_filtered = filter_by_dates or bool(active_tickers)

    left, right, third = st.columns(3)
    left.metric(
        "X ideas matching filters" if is_filtered else "X ideas reviewed",
        x_eligible,
        delta=f"of {x_total} reviewed" if is_filtered and x_eligible != x_total else None,
        delta_color="off",
    )
    right.metric(
        "Stocktwits ideas matching filters" if is_filtered else "Stocktwits ideas reviewed",
        st_eligible,
        delta=f"of {st_total} reviewed" if is_filtered and st_eligible != st_total else None,
        delta_color="off",
    )
    third.metric(
        "TradingView ideas matching filters" if is_filtered else "TradingView ideas reviewed",
        tv_eligible,
        delta=f"of {tv_total} reviewed" if is_filtered and tv_eligible != tv_total else None,
        delta_color="off",
        help="Ideas from the TradingView authors you follow, read by the same local reviewer each pipeline run.",
    )

    col1, col2, col4, col3 = st.columns(4)
    x_limit = col1.slider("X ideas to send", min_value=1, max_value=50, value=30, key="combined_x_limit")
    st_limit = col2.slider("Stocktwits ideas to send", min_value=1, max_value=50, value=30, key="combined_st_limit")
    tv_limit = col4.slider("TradingView ideas to send", min_value=0, max_value=50, value=30, key="combined_tv_limit",
                           help="0 leaves TradingView out of this ranking.")
    combined_limit = col3.slider("Combined ranking size", min_value=1, max_value=50, value=30, key="combined_limit")

    missing = extractors.missing_key("gemini")
    no_reviews = x_status.job_id is None and st_status.job_id is None and not tv_total
    no_matching_ideas = x_eligible == 0 and st_eligible == 0 and (tv_eligible == 0 or tv_limit == 0)
    if missing:
        st.warning(f"Set {missing} in `.env` to enable Gemini consolidation.")
    elif no_reviews:
        st.info("Review posts on the X or Stocktwits tab first, or let the pipeline review TradingView ideas.")
    elif no_matching_ideas:
        st.info(
            "No reviewed ideas match the active date/ticker filters. "
            "Adjust the filters in the sidebar or review posts on the X/Stocktwits tabs."
        )
    if st.button(
        "Consolidate with Gemini",
        disabled=bool(missing) or no_reviews or no_matching_ideas or bg_ui.running(path, "consolidate"),
        key="combined_consolidate",
        # Highlight it when nothing has been ranked for the period being viewed.
        type="secondary" if for_window.job_id else "primary",
    ):
        bg_ui.start(path, "consolidate", {
            "x_limit": x_limit, "st_limit": st_limit, "combined_limit": combined_limit, "tv_limit": tv_limit,
            "x_start": x_start, "x_end": x_end, "st_start": st_start, "st_end": st_end,
            "tickers": list(active_tickers) if active_tickers else None,
        })
    bg_ui.show(path, "consolidate", "Asking Gemini to consolidate the top ideas…", on_done=_clear_caches)

    x_bounds = (x_start, x_end) if x_start and x_end else ("0001-01-01", "9999-12-31")
    st_bounds = (st_start, st_end) if st_start and st_end else ("0001-01-01", "9999-12-31")
    x_daily = dashboard.load(
        str(path), f"SELECT * FROM gold_ticker_daily WHERE {dashboard.BETWEEN}", x_bounds
    )
    st_daily = dashboard.load(
        str(path), f"SELECT * FROM gold_st_symbol_daily WHERE {dashboard.BETWEEN}", st_bounds
    )
    sentiment_summary = combined_rankings.combine_sentiment_daily(x_daily, st_daily, tickers=active_tickers)

    ideas_frame = _render_consolidated_results(
        path,
        shown,
        latest=current,
        x_start=x_start,
        x_end=x_end,
        st_start=st_start,
        st_end=st_end,
        active_tickers=active_tickers,
        is_filtered=is_filtered,
    )
    _sentiment_chart_section(
        path,
        x_start=x_start,
        x_end=x_end,
        st_start=st_start,
        st_end=st_end,
        tickers=active_tickers,
        summary=sentiment_summary,
    )
    _chat_section(
        path,
        ideas_frame=ideas_frame,
        sentiment_summary=sentiment_summary,
        missing_key=missing,
    )


main()
