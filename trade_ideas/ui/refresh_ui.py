"""The sidebar's 🔄 Refresh all button (every page) and the open app's background schedule for the Market brief."""

from __future__ import annotations

import time
from pathlib import Path

import streamlit as st

from trade_ideas.ui import bg_ui

JOB = "refresh_all"
SETTLE_S = 45  # a session's first check waits this long, so opening the app never starts a brief straight away
HELP = ("Runs every refresh in the order each needs: Gemini consolidation, prices with earnings and catalyst dates, "
        "price history for the scorecards, the Stocktwits attention check, then a new Market brief and feed summary. "
        "It runs in the background, so you can keep using the app; each page's own refresh button still works for "
        "a quick single refresh.")


def button(path: Path) -> None:
    """🔄 Refresh all, its progress while it runs and its outcome when it ends (in the sidebar)."""
    if st.button("🔄 Refresh all", key="refresh_all", width="stretch", help=HELP,
                 disabled=bg_ui.running(path, JOB)):
        bg_ui.start(path, JOB)
    bg_ui.show(path, JOB, "Refreshing everything…", on_done=st.cache_data.clear)


@st.fragment(run_every=60)
def brief_schedule(path: Path) -> None:
    """Start a due Market brief in the background while the app is open (checked once a minute; draws nothing).

    The brief takes a few minutes (Stocktwits limits how fast it can be read), so it's written before you open
    the page rather than while you wait. Off with ``[brief] app_schedule = false``."""
    if not settled(st.session_state):
        return
    try:
        start_due_brief(path)
    except Exception:  # noqa: BLE001 - the schedule must never break a page
        pass


def settled(state, now: float | None = None) -> bool:
    """True once this browser session has been open SETTLE_S seconds (the first call starts the clock)."""
    now = time.time() if now is None else now
    since = state.setdefault("_brief_schedule_since", now)
    return now - since >= SETTLE_S


def start_due_brief(path: Path) -> bool:
    from trade_ideas.combined import market_brief
    from trade_ideas.core import bg_jobs
    from trade_ideas.core import medallion
    from trade_ideas.core import settings

    due = market_brief.auto_due(
        path, market_open=medallion.market_open(), running=bg_ui.running(path, "market_brief") or bg_ui.running(path, JOB),
        pipeline_running=bg_ui.pipeline_row(settings.ROOT / "logs" / "pipeline.log") is not None)
    if due:
        bg_jobs.start(path, "market_brief", {"trigger": "auto"})
    return due
