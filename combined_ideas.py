"""Combined top ideas: blend the current X and Stocktwits reviews with Gemini.

Unlike the per-source review tabs, this is a single on-demand call, not a background
worker: it takes whatever is already scored on each source's "Top ideas" tab (optionally
filtered by the dates set in the X and Stocktwits windows) and asks Gemini to pick and
rank a blended list.
"""

from __future__ import annotations

from contextlib import closing
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

import analytics
import combined_rankings
import dashboard
import extractors
import market_data
import medallion
import settings
import setups
import stocktwits_rankings
import stocktwits_store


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
    path = Path(db_path)
    return sorted(
        set(stocktwits_rankings.available_tickers(path, source="x", start_date=x_start, end_date=x_end))
        | set(stocktwits_rankings.available_tickers(path, source="stocktwits", start_date=st_start, end_date=st_end))
        | (set(combined_rankings.job_tickers(path, combined_job_id)) if combined_job_id else set())
    )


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


_COMBINED_AUTHOR_LINK = st.column_config.LinkColumn(
    "author", display_text=r"https://(?:x|stocktwits)\.com/(.+)"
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


@st.fragment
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
    window_parts = []
    if current.x_start_date and current.x_end_date:
        window_parts.append(f"X: {_format_window_label(current.x_start_date, current.x_end_date)}")
    if current.st_start_date and current.st_end_date:
        window_parts.append(f"Stocktwits: {_format_window_label(current.st_start_date, current.st_end_date)}")
    window_suffix = f" · Dates: {' | '.join(window_parts)}" if window_parts else ""
    ticker_suffix = (
        f" · Tickers: {', '.join('$' + t for t in current.tickers.split(',') if t)}"
        if current.tickers
        else ""
    )
    st.caption(
        f"Last consolidated: {stamp} · Gemini model: {current.model} · "
        f"from {current.x_count} X and {current.st_count} Stocktwits ideas{window_suffix}{ticker_suffix}."
    )
    if current.status == "error":
        st.error(f"Last consolidation failed: {current.error}")
        return empty
    frame, total_items = _cached_items_frame(
        str(path),
        current.job_id,
        x_start,
        x_end,
        st_start,
        st_end,
        active_tickers,
    )
    if total_items == 0:
        st.info("No reviewed posts yet.")
        return empty
    if frame.empty:
        st.info(
            f"None of the {total_items} consolidated ideas match the active date/ticker filters. "
            "Re-consolidate for these filters or adjust the sidebar filters."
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
    for column in ("ticker", "direction", "entry", "target", "stop", "thesis"):
        frame[column] = frame[column].fillna("Not extracted")
    dashboard.render_table(
        "combined_top_ideas",
        _with_mixed_author_links(frame),
        caption=(
            "Combined ranking chosen by Gemini across both sources. Fields are model-selected "
            "quotes; verify the original post before acting."
        ),
        column_config={
            "author": _COMBINED_AUTHOR_LINK,
            "url": st.column_config.LinkColumn("post", display_text="open"),
        },
    )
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
    if header_right.button("Clear chat", disabled=not history, key="combined_chat_clear"):
        st.session_state["combined_chat_messages"] = []
        st.rerun()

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
    st.rerun()


def _resolve_source_window(
    state_key: str,
    review: stocktwits_rankings.RankingStatus,
    source_name: str,
) -> tuple[str, str, str, str]:
    """Return `(start, end, label, origin)` from the source page's window, review job, or default."""
    saved = st.session_state.get(state_key)
    if isinstance(saved, dict) and saved.get("start") and saved.get("end"):
        start, end = str(saved["start"]), str(saved["end"])
        label = str(saved.get("label") or _format_window_label(start, end))
        return start, end, label, f"from {source_name} window"
    if review.start_date and review.end_date:
        return (
            review.start_date,
            review.end_date,
            _format_window_label(review.start_date, review.end_date),
            f"from latest {source_name} review",
        )
    today = datetime.now(medallion.market_tz()).date()
    start, end = analytics.resolve_range("Last 7 days", today)
    return start, end, f"Last 7 days ({start} → {end})", f"default (visit {source_name} to change)"


def main() -> None:
    if not st.session_state.get("_app_shell"):
        st.set_page_config(page_title="Combined trade ideas", page_icon="🧭", layout="wide")
    st.title("🧭 Combined top ideas")
    st.caption(
        "Sends the current top X and Stocktwits ideas — their ticker, direction, entry, target, "
        "stop and thesis quotes plus local setup-detail scores — to Google Gemini, which picks and "
        "ranks a single blended list. Review posts on the X and Stocktwits **Top ideas** tabs first. "
        "Scores measure stated setup detail, not expected profit; this is not personalized financial "
        "advice."
    )
    path = dashboard.db_path()
    with closing(medallion.connect(path)) as db:
        medallion.init_schema(db)
        stocktwits_store.ensure_schema(db)
        combined_rankings.ensure_schema(db)

    x_status = stocktwits_rankings.status(path, source="x")
    st_status = stocktwits_rankings.status(path, source="stocktwits")
    current = combined_rankings.latest(path)
    x_win_start, x_win_end, x_win_label, x_origin = _resolve_source_window("x_date_window", x_status, "X")
    st_win_start, st_win_end, st_win_label, st_origin = _resolve_source_window(
        "st_date_window", st_status, "Stocktwits"
    )

    with st.sidebar:
        st.subheader("Filters")
        filter_by_dates = st.checkbox(
            "Filter by X & Stocktwits dates",
            value=True,
            key="combined_filter_by_source_dates",
            help=(
                "Filter both Gemini consolidation inputs and the consolidated table using the "
                "date ranges set on the X Dashboard and Stocktwits Feed windows."
            ),
        )
        st.caption(f"**X:** {x_win_label} ({x_origin})")
        st.caption(f"**Stocktwits:** {st_win_label} ({st_origin})")
        if not filter_by_dates:
            st.caption("Date filter is off — using all reviewed posts from the latest review per source.")

        x_start, x_end = (x_win_start, x_win_end) if filter_by_dates else (None, None)
        st_start, st_end = (st_win_start, st_win_end) if filter_by_dates else (None, None)

        x_sig = (x_status.job_id, x_status.completed, x_status.failed)
        st_sig = (st_status.job_id, st_status.completed, st_status.failed)
        ticker_options = _cached_ticker_options(
            str(path), x_sig, st_sig, current.job_id, x_start, x_end, st_start, st_end
        )
        selected_tickers = st.multiselect(
            "Tickers",
            options=ticker_options,
            key="combined_tickers",
            placeholder="All tickers",
            help="Filter both Gemini consolidation inputs and the consolidated ranking table by ticker.",
        )

    active_tickers = tuple(selected_tickers) if selected_tickers else None
    x_total = max(x_status.completed - x_status.failed, 0)
    st_total = max(st_status.completed - st_status.failed, 0)
    x_eligible = _cached_scored_count(str(path), "x", x_sig, x_start, x_end, active_tickers)
    st_eligible = _cached_scored_count(str(path), "stocktwits", st_sig, st_start, st_end, active_tickers)
    is_filtered = filter_by_dates or bool(active_tickers)

    left, right = st.columns(2)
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

    col1, col2, col3 = st.columns(3)
    x_limit = col1.slider("X ideas to send", min_value=1, max_value=50, value=10, key="combined_x_limit")
    st_limit = col2.slider("Stocktwits ideas to send", min_value=1, max_value=50, value=10, key="combined_st_limit")
    combined_limit = col3.slider("Combined ranking size", min_value=1, max_value=50, value=10, key="combined_limit")

    missing = extractors.missing_key("gemini")
    no_reviews = x_status.job_id is None and st_status.job_id is None
    no_matching_ideas = x_eligible == 0 and st_eligible == 0
    if missing:
        st.warning(f"Set {missing} in `.env` to enable Gemini consolidation.")
    elif no_reviews:
        st.info("Review posts on the X or Stocktwits tab first.")
    elif no_matching_ideas:
        st.info(
            "No reviewed ideas match the active date/ticker filters. "
            "Adjust the filters in the sidebar or review posts on the X/Stocktwits tabs."
        )
    if st.button(
        "Consolidate with Gemini",
        disabled=bool(missing) or no_reviews or no_matching_ideas,
        key="combined_consolidate",
    ):
        with st.spinner("Asking Gemini to consolidate the top ideas…"):
            try:
                combined_rankings.consolidate(
                    path,
                    x_limit=x_limit,
                    st_limit=st_limit,
                    combined_limit=combined_limit,
                    x_start=x_start,
                    x_end=x_end,
                    st_start=st_start,
                    st_end=st_end,
                    tickers=active_tickers,
                )
            except (ValueError, RuntimeError) as error:
                st.error(f"Consolidation failed: {error}")
            else:
                _cached_ticker_options.clear()
                _cached_scored_count.clear()
                _cached_items_frame.clear()
                st.rerun()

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
        current,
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
