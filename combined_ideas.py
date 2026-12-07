"""Combined top ideas: blend the current X and Stocktwits reviews with Gemini.

Unlike the per-source review tabs, this is a single on-demand call, not a background
worker: it takes whatever is already scored on each source's "Top ideas" tab and asks
Gemini to pick and rank a blended list.
"""

from __future__ import annotations

from contextlib import closing

import pandas as pd
import streamlit as st

import analytics
import combined_rankings
import dashboard
import extractors
import medallion
import settings
import stocktwits_rankings
import stocktwits_store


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
    left, right = st.columns(2)
    left.metric("X ideas reviewed", max(x_status.completed - x_status.failed, 0))
    right.metric("Stocktwits ideas reviewed", max(st_status.completed - st_status.failed, 0))

    col1, col2, col3 = st.columns(3)
    x_limit = col1.slider("X ideas to send", min_value=1, max_value=50, value=10, key="combined_x_limit")
    st_limit = col2.slider("Stocktwits ideas to send", min_value=1, max_value=50, value=10, key="combined_st_limit")
    combined_limit = col3.slider("Combined ranking size", min_value=1, max_value=50, value=10, key="combined_limit")

    missing = extractors.missing_key("gemini")
    no_ideas = x_status.job_id is None and st_status.job_id is None
    if missing:
        st.warning(f"Set {missing} in `.env` to enable Gemini consolidation.")
    elif no_ideas:
        st.info("Review posts on the X or Stocktwits tab first.")
    if st.button("Consolidate with Gemini", disabled=bool(missing) or no_ideas, key="combined_consolidate"):
        with st.spinner("Asking Gemini to consolidate the top ideas…"):
            try:
                combined_rankings.consolidate(
                    path, x_limit=x_limit, st_limit=st_limit, combined_limit=combined_limit,
                )
            except (ValueError, RuntimeError) as error:
                st.error(f"Consolidation failed: {error}")
            else:
                st.rerun()

    current = combined_rankings.latest(path)
    if current.job_id is None:
        st.info("Run a consolidation to see a combined ranking.")
        return
    stamp = analytics.format_timestamp(current.created_at, settings.display_timezone())
    st.caption(
        f"Last consolidated: {stamp} · Gemini model: {current.model} · "
        f"from {current.x_count} X and {current.st_count} Stocktwits ideas."
    )
    if current.status == "error":
        st.error(f"Last consolidation failed: {current.error}")
        return
    with closing(medallion.connect(path)) as db:
        frame = pd.read_sql_query(
            "SELECT rank, source, score, ticker, direction, entry, target, stop, thesis, url, author, "
            "created_at, rationale FROM combined_ranking_items WHERE job_id=? ORDER BY rank",
            db, params=(current.job_id,),
        )
    if frame.empty:
        st.info("No reviewed posts yet.")
        return
    frame = analytics.format_timestamps(frame, ("created_at",), settings.display_timezone())
    for column in ("ticker", "direction", "entry", "target", "stop", "thesis"):
        frame[column] = frame[column].fillna("Not extracted")
    dashboard.render_table(
        "combined_top_ideas", frame,
        caption=(
            "Combined ranking chosen by Gemini across both sources. Fields are model-selected "
            "quotes; verify the original post before acting."
        ),
        column_config={"url": st.column_config.LinkColumn("post", display_text="open")},
    )


main()
