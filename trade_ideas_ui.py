"""Shared trade-idea review tab for X and Stocktwits."""

from collections.abc import Callable
from contextlib import closing
from pathlib import Path

import pandas as pd
import streamlit as st

import analytics
import dashboard
import medallion
import settings
import stocktwits_rankings


def _with_profile_links(frame: pd.DataFrame, column: str, base_url: str) -> pd.DataFrame:
    if frame.empty or column not in frame.columns:
        return frame
    out = frame.copy()
    out[column] = [
        f"{base_url}/{h}" if (h := str(a or "").strip().lstrip("@")) else None
        for a in out[column].tolist()
    ]
    return out


@st.fragment(run_every=3)
def _poll_running_review(path_str: str, source: stocktwits_rankings.Source, seen_completed: int) -> None:
    current = stocktwits_rankings.status(Path(path_str), source=source)
    if current.state != "running" or current.completed != seen_completed:
        st.rerun()


def trade_ideas_tab(
    start: str, end: str, *, source: stocktwits_rankings.Source,
    path: Path, render_table: Callable[..., None],
) -> None:
    st.caption(
        "Local Ollama reviews new or changed actionable Silver posts in the selected date range "
        "and reuses compatible saved reviews. "
        "Scores measure stated setup detail, not expected profit. No current prices are checked; "
        "these are unverified ideas, not personalized advice. Other Ollama work may run more slowly."
    )
    current = stocktwits_rankings.status(path, source=source)
    if source == "x":
        eligible_sql = "SELECT COUNT(*) FROM silver_tips WHERE is_trading_tip=1 AND market_date BETWEEN ? AND ?"
        result_sql = (
            "SELECT q.score, COALESCE(m.posted_at,m.processed_at) AS created_at, m.author, m.url, m.text, "
            "q.ticker_quote AS ticker, q.direction_quote AS direction, q.entry_quote AS entry, "
            "q.target_quote AS target, q.stop_quote AS stop, q.thesis_quote AS thesis "
            "FROM x_ranking_queue q JOIN silver_tips m ON m.tweet_id=q.message_id "
            "WHERE q.job_id=? AND q.status='scored' "
            "ORDER BY q.score DESC, COALESCE(m.posted_at,m.processed_at) DESC, m.tweet_id DESC LIMIT ?"
        )
        columns = {
            "author": st.column_config.LinkColumn("author", display_text=r"https://x\.com/(.+)"),
            "url": st.column_config.LinkColumn("post", display_text="open"),
            "text": st.column_config.TextColumn(width="large"),
        }
        key = "x"
    else:
        eligible_sql = (
            "SELECT COUNT(*) FROM silver_st_messages "
            "WHERE analysis_status='classified' AND is_trading_tip=1 AND market_date BETWEEN ? AND ?"
        )
        result_sql = (
            "SELECT q.score, m.created_at, m.username, m.url, m.body, q.ticker_quote AS ticker, "
            "q.direction_quote AS direction, q.entry_quote AS entry, q.target_quote AS target, "
            "q.stop_quote AS stop, q.thesis_quote AS thesis "
            "FROM st_ranking_queue q JOIN st_messages m ON m.message_id=q.message_id "
            "WHERE q.job_id=? AND q.status='scored' "
            "ORDER BY q.score DESC, m.created_at DESC, m.message_id DESC LIMIT ?"
        )
        columns = {
            "username": st.column_config.LinkColumn("username", display_text=r"https://stocktwits\.com/(.+)"),
            "url": st.column_config.LinkColumn("post", display_text="open"),
            "body": st.column_config.TextColumn(width="large"),
        }
        key = "st"
    if current.state == "running":
        with closing(medallion.connect(path)) as db:
            eligible = db.execute(eligible_sql, (start, end)).fetchone()[0]
    else:
        eligible = int(dashboard.load(str(path), eligible_sql, (start, end)).iloc[0, 0])
    same_period = (current.start_date, current.end_date) == (start, end)
    can_resume = same_period and current.review_version == stocktwits_rankings.REVIEW_VERSION and (
        current.state == "error" or (current.state == "completed" and current.failed > 0)
    )
    left, refresh, right = st.columns(3)
    if left.button(
        f"Review new or changed posts ({eligible:,} eligible)",
        disabled=eligible == 0 or current.state == "running",
        key=f"{key}_rank_start",
    ):
        try:
            started = stocktwits_rankings.start(path, start, end, source=source)
        except (ValueError, RuntimeError) as error:
            st.error(f"Could not start review: {error}")
        else:
            if not started:
                st.warning("A review is already running.")
            dashboard.load.clear()
            st.rerun()
    if refresh.button(
        "Review all again", disabled=eligible == 0 or current.state == "running",
        key=f"{key}_rank_refresh",
        help="Ignore saved reviews and reprocess every actionable post in the selected date range.",
    ):
        try:
            started = stocktwits_rankings.start(path, start, end, source=source, force=True)
        except (ValueError, RuntimeError) as error:
            st.error(f"Could not start review: {error}")
        else:
            if not started:
                st.warning("A review is already running.")
            dashboard.load.clear()
            st.rerun()
    if can_resume and right.button("Resume unfinished or failed posts", key=f"{key}_rank_resume"):
        try:
            started = stocktwits_rankings.start(path, start, end, resume=True, source=source)
        except (ValueError, RuntimeError) as error:
            st.error(f"Could not resume review: {error}")
        else:
            if not started:
                st.warning("A review is already running.")
            dashboard.load.clear()
            st.rerun()
    if current.job_id is None:
        st.info("Start a review to see ranked ideas.")
        return
    top_n = st.slider("Number of ideas", min_value=1, max_value=50, value=10, key=f"{key}_rank_limit")
    st.caption(f"Review snapshot: {current.start_date} to {current.end_date} · Ollama model: {current.model}")
    st.caption(f"{current.reused:,} saved reviews reused.")
    if not same_period:
        st.warning("The displayed review uses a different date range from the current sidebar selection.")
    if current.state == "running":
        st.info("Review runs in the background. Partial rankings can change until all posts are reviewed.")
        if current.total:
            st.progress(current.completed / current.total, text=f"Reviewed {current.completed:,} / {current.total:,}")
        _poll_running_review(str(path), source, current.completed)
    elif current.state == "error":
        recovery = "Resume to retry unfinished posts." if can_resume else "Start a new review to retry."
        st.error(f"Review stopped: {current.error}. {recovery}")
    elif current.failed:
        recovery = "Resume to retry." if can_resume else "Start a new review to retry."
        st.warning(f"Review finished with {current.failed:,} failed posts; results are incomplete. {recovery}")
    else:
        st.success(f"Reviewed all {current.total:,} posts.")
    if current.state == "running":
        with closing(medallion.connect(path)) as db:
            frame = pd.read_sql_query(result_sql, db, params=(current.job_id, top_n))
    else:
        frame = dashboard.load(str(path), result_sql, (current.job_id, top_n))
    if frame.empty:
        st.info("No reviewed posts yet.")
        return
    frame = analytics.format_timestamps(frame, ("created_at",), settings.display_timezone())
    for column in ("ticker", "direction", "entry", "target", "stop", "thesis"):
        frame[column] = frame[column].fillna("Not extracted")
    display = (
        _with_profile_links(frame, "author", "https://x.com")
        if source == "x"
        else _with_profile_links(frame, "username", "https://stocktwits.com")
    )
    render_table(
        f"{key}_top_trade_ideas", display,
        caption=(
            f"Top {top_n} by detail: entry 30, stop 25, target 20, direction 15, thesis 10. "
            "Fields are model-selected quotes; missing fields may have been overlooked. Verify the original post."
        ),
        column_config=columns,
    )
