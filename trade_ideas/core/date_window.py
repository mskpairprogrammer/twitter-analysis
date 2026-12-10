"""One sidebar date window shared by the X dashboard, Stocktwits feed and Combined (Gemini) pages.

All three pages keep one remembered choice in `STATE_KEY`, so a period picked on one page is the
period on the others. Widgets on different pages are different widgets even with the same key, so
each run copies that choice into the widgets before creating them, and the widget callbacks update it.

The choice is also saved in the database (`app_settings`), so the app reopens with it and the
unattended pipeline (auto_pipeline.py) reviews and ranks the same window. Presets are saved by name,
so "Last 7 days" keeps meaning the last 7 days; only Custom keeps fixed dates.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import date, datetime
from pathlib import Path

import streamlit as st

from trade_ideas.core import analytics
from trade_ideas.core import medallion
from trade_ideas.core import settings

PRESET_KEY = "period_preset"
FROM_KEY = "created_from"
TO_KEY = "created_to"
STATE_KEY = "date_window_state"  # (period, created_from, created_to), survives page switches
WINDOW_KEY = "date_window"  # {"start", "end", "label", "period"} for pages that only read the window
ALL_TIME = ("0001-01-01", "9999-12-31")
DEFAULT_PERIOD = analytics.DEFAULT_PERIOD
_SETTING = "date_window"
# Tables whose market_date spans the data that "All time" should show in the date inputs.
_SOURCE_TABLES = ("bronze_tweets", "st_messages")


def data_bounds(path: Path, today: date) -> tuple[date, date]:
    """Earliest and latest market_date across X and Stocktwits posts (today when there are none)."""
    firsts: list[date] = []
    lasts: list[date] = []
    try:
        with closing(medallion.connect(path)) as db:
            existing = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            for table in _SOURCE_TABLES:
                if table not in existing:
                    continue
                first, last = db.execute(f"SELECT MIN(market_date), MAX(market_date) FROM {table}").fetchone()
                if first:
                    firsts.append(date.fromisoformat(first))
                if last:
                    lasts.append(date.fromisoformat(last))
    except (sqlite3.Error, ValueError):
        pass
    return (min(firsts) if firsts else today), (max(lasts) if lasts else today)


def _preset_dates(period: str, today: date, bounds: tuple[date, date]) -> tuple[date, date]:
    if period == "All time":
        return bounds
    start_s, end_s = analytics.resolve_range(period, today)
    return date.fromisoformat(start_s), date.fromisoformat(end_s)


def save_choice(path: Path, period: str, created_from: date, created_to: date) -> None:
    """Remember the picker's choice for the next app session and for scheduled pipeline runs."""
    value = json.dumps({"period": period, "start": created_from.isoformat(), "end": created_to.isoformat()})
    try:
        with closing(medallion.connect(path)) as db:
            db.execute("CREATE TABLE IF NOT EXISTS app_settings (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            db.execute(
                "INSERT INTO app_settings (key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (_SETTING, value),
            )
            db.commit()
    except sqlite3.Error:
        pass  # the picker still works for this session


def load_choice(path: Path) -> tuple[str, date, date] | None:
    """The saved (period, created_from, created_to), or None when nothing valid was saved."""
    try:
        with closing(medallion.connect(path)) as db:
            row = db.execute("SELECT value FROM app_settings WHERE key=?", (_SETTING,)).fetchone()
        data = json.loads(row[0]) if row else None
        if not data or data.get("period") not in analytics.PERIODS:
            return None
        return data["period"], date.fromisoformat(data["start"]), date.fromisoformat(data["end"])
    except (sqlite3.Error, ValueError, KeyError, TypeError):
        return None


def _fresh(choice: tuple[str, date, date], today: date, bounds: tuple[date, date]) -> tuple[str, date, date]:
    """Recompute a preset's dates for today; Custom keeps its saved dates."""
    period, created_from, created_to = choice
    if period == "Custom":
        return period, *sorted((created_from, created_to))
    return period, *_preset_dates(period, today, bounds)


def saved_window(path: Path, today: date | None = None) -> tuple[str, str, str]:
    """(start, end, label) of the saved choice as concrete dates, for runs outside the app.

    "All time" becomes the span of stored posts, since reviews need real dates.
    """
    today = today or datetime.now(medallion.market_tz()).date()
    bounds = data_bounds(path, today)
    choice = load_choice(path) or (DEFAULT_PERIOD, *_preset_dates(DEFAULT_PERIOD, today, bounds))
    period, start, end = _fresh(choice, today, bounds)
    if period == "All time":
        end = max(end, today)  # include posts that arrive today
    start_s, end_s = start.isoformat(), end.isoformat()
    return start_s, end_s, label_for(period, start_s, end_s) if period != "All time" else f"All time ({start_s} → {end_s})"


def label_for(period: str, start: str, end: str) -> str:
    if period == "All time":
        return "All time"
    if period == "Custom":
        return f"{start} → {end}"
    return f"{period} ({start} → {end})"


def choose_period(path: Path) -> tuple[str, str, str]:
    """Render the shared Period / Created from / Created to picker; return (start, end, label)."""
    tz_name = settings.market_timezone()
    today = datetime.now(medallion.market_tz()).date()
    bounds = data_bounds(path, today)
    state = st.session_state

    saved = state.get(STATE_KEY)
    if saved is None:
        params = {k: str(v) for k, v in st.query_params.items()}
        stored = load_choice(path)
        if stored is not None and not ({"start", "end", "period"} & params.keys()):
            saved = _fresh(stored, today, bounds)  # a bookmark link wins over the saved choice
        else:
            initial_period, initial_custom = analytics.parse_query_params(params, today, earliest=bounds[0])
            saved = (initial_period, *(initial_custom or _preset_dates(initial_period, today, bounds)))
        state[STATE_KEY] = saved
    # The same key on another page is a different widget, so its old value doesn't carry over by
    # itself: copy the shared choice into the widgets before they are created, every run.
    state[PRESET_KEY], state[FROM_KEY], state[TO_KEY] = saved

    def _remember() -> None:
        state[STATE_KEY] = (state[PRESET_KEY], state[FROM_KEY], state[TO_KEY])
        save_choice(path, *state[STATE_KEY])

    def _on_preset_change() -> None:
        chosen = state[PRESET_KEY]
        if chosen != "Custom":
            state[FROM_KEY], state[TO_KEY] = _preset_dates(chosen, today, bounds)
        _remember()

    def _on_date_change() -> None:
        state[PRESET_KEY] = "Custom"
        _remember()

    period = st.sidebar.radio("Period", analytics.PERIODS, key=PRESET_KEY, on_change=_on_preset_change)
    created_from = st.sidebar.date_input("Created from", key=FROM_KEY, on_change=_on_date_change)
    created_to = st.sidebar.date_input("Created to", key=TO_KEY, on_change=_on_date_change)

    custom = (created_from, created_to) if period == "Custom" else None
    start, end = analytics.resolve_range(period, today, custom)

    if period == "Custom":
        st.query_params["start"] = start
        st.query_params["end"] = end
        if "period" in st.query_params:
            del st.query_params["period"]
    else:
        for key in ("start", "end"):
            if key in st.query_params:
                del st.query_params[key]
        if period != DEFAULT_PERIOD or "period" in st.query_params:
            st.query_params["period"] = period

    st.sidebar.caption(
        f"Filters by post date in {tz_name} (today is {today.isoformat()}); shared by the X, "
        "Stocktwits and Combined pages and used by the scheduled pipeline's reviews and Gemini "
        "ranking. Bookmarkable via `?start=YYYY-MM-DD&end=YYYY-MM-DD`."
    )
    label = label_for(period, start, end)
    state[STATE_KEY] = (period, created_from, created_to)
    state[WINDOW_KEY] = {"start": start, "end": end, "label": label, "period": period}
    return start, end, label
