"""Admin page: trigger scrapes on demand and manage the Task Scheduler job."""

from __future__ import annotations

import hmac
import os
import sqlite3
from contextlib import closing
from datetime import datetime, timezone

import pandas as pd
import streamlit as st

from trade_ideas.core import admin_ops
from trade_ideas.core import analytics
from trade_ideas.core import medallion
from trade_ideas.core import settings


def require_login() -> None:
    expected = os.getenv("ADMIN_PASSWORD", "")
    if not expected:
        st.caption(
            "No ADMIN_PASSWORD is set; this page is open to anyone who can reach the server "
            "(it listens on localhost only)."
        )
        return
    if st.session_state.get("admin_ok"):
        return
    with st.form("login"):
        password = st.text_input("Admin password", type="password")
        submitted = st.form_submit_button("Unlock")
    if submitted:
        if hmac.compare_digest(password.encode(), expected.encode()):
            st.session_state.admin_ok = True
            st.rerun()
        st.error("Wrong password.")
    st.stop()


def recent_runs(limit: int = 10) -> pd.DataFrame:
    with closing(medallion.connect(admin_ops.db_path())) as database:
        medallion.init_schema(database)
        return pd.read_sql_query("SELECT * FROM runs ORDER BY run_id DESC LIMIT ?", database, params=(limit,))


def _elapsed(started_at: str) -> str:
    try:
        seconds = int((datetime.now(timezone.utc) - datetime.fromisoformat(started_at)).total_seconds())
    except ValueError:
        return "—"
    return f"{seconds // 60}:{seconds % 60:02d}"


@st.fragment(run_every=3)
def live_run_panel() -> None:
    """Single polling fragment for the run banner, counters, log tail, and recent runs."""
    admin_ops.reap_stale_runs()
    pid = admin_ops.active_pid()
    lock = admin_ops.active_lock() if pid is not None else None
    runs = recent_runs()
    totals = admin_ops.run_counters()
    last = runs.iloc[0] if not runs.empty else None

    if pid is not None or (last is not None and last.status == "running"):
        live = last is not None and last.status == "running"
        counts = (totals["last"] if live else None) or {"posts": 0, "tips": 0}
        origin = f"PID {pid}" if pid is not None else "started outside this page"
        limits = admin_ops.active_limits(lock) if lock is not None else None
        origin += f" · {limits}" if limits else ""
        title = f"Run #{last.run_id} in progress" if live else "Run starting (opening the browser)"
        elapsed = f" · running for {_elapsed(last.started_at)}" if live else ""
        st.info(
            f"⏳ **{title}** · {origin}{elapsed} · {counts['posts']} posts, {counts['tips']} tips so far"
        )
        if pid is not None and st.button("⏹ Stop run"):
            admin_ops.stop_run()
            st.rerun()
        elif pid is None and live and st.button("🧹 Clear stale run"):
            try:
                admin_ops.clear_stale_run()
                st.rerun()
            except RuntimeError as error:
                st.error(str(error))
    elif last is None:
        st.caption("No runs yet. Use Start run below.")
    elif last.status == "ok":
        st.success(f"✅ Last run #{last.run_id} finished: {last.posts_captured} posts, {last.tips_found} tips.")
    else:
        st.warning(f"Last run #{last.run_id} {last.status}: {last.error}")

    last_counter = totals["last"]
    running = bool(last_counter and last_counter["running"])
    suffix = "so far" if running else "last run"
    columns = st.columns(4)
    columns[0].metric(
        "Trips made", totals["runs"], delta="1 in progress" if running else None, delta_color="off"
    )
    columns[1].metric(
        "Posts retrieved", f"{totals['posts']:,}", delta=f"+{last_counter['posts']} {suffix}" if last_counter else None
    )
    columns[2].metric(
        "Trading tips found",
        f"{totals['tips']:,}",
        delta=f"+{last_counter['tips']} {suffix}" if last_counter else None,
    )
    columns[3].metric(
        "Tip rate", f"{totals['tips'] / totals['posts']:.0%}" if totals["posts"] else "—", delta_color="off"
    )
    st.caption(
        "A trip is one run of the scraper to X, scheduled or manual. Totals cover every run in the run log "
        "and count up live while a run is in progress."
    )

    log = admin_ops.latest_log()
    if log is not None:
        with st.expander(f"Latest ad hoc log · {log.name}", expanded=pid is not None):
            st.code(admin_ops.tail(log) or "(empty)", language=None)
    st.caption("Recent runs")
    display_runs = analytics.format_timestamps(
        runs, ("started_at", "finished_at"), settings.display_timezone()
    )
    st.dataframe(display_runs, hide_index=True, width="stretch")


def show_flash(key: str = "run_flash", success_icon: str = "▶️") -> None:
    """Show a flash message kept across a rerun."""
    flash = st.session_state.pop(key, None)
    if flash:
        kind, message = flash
        st.toast(message, icon=success_icon if kind == "success" else "⚠️")
        (st.success if kind == "success" else st.error)(message)


def run_now_tab() -> None:
    # The form comes first and its feedback sits right under the Start button, so the
    # result is on screen wherever the page is scrolled to.
    st.caption(
        "Starts the scraper on this computer and loads new posts into bronze, silver and gold. "
        "Already-seen posts are skipped. Uncheck background mode to watch the browser."
    )
    adhoc = settings.section("adhoc")
    with st.form("run_now"):
        left, middle, right = st.columns(3)
        max_posts = left.number_input(
            "Max new posts", min_value=1, max_value=admin_ops.MAX_POSTS, value=adhoc["max_posts"]
        )
        max_scrolls = middle.number_input(
            "Max scrolls", min_value=0, max_value=admin_ops.MAX_SCROLLS, value=adhoc["max_scrolls"]
        )
        headless = right.checkbox(
            "Run in background (no window)",
            value=adhoc["headless"],
            help="Headless: nothing appears on screen, so you can keep using the computer.",
        )
        target_url = st.text_input(
            "Feed URL (blank = the configured default)",
            value="",
            placeholder=settings.target_url(),
        )
        started = st.form_submit_button("▶️ Start run", type="primary")
    if started:
        try:
            pid, log = admin_ops.launch_scrape(int(max_posts), int(max_scrolls), target_url.strip(), headless)
            st.session_state.run_flash = (
                "success",
                f"Run started (PID {pid}) with max {int(max_posts)} posts / {int(max_scrolls)} scrolls. "
                f"Log: {log.name}",
            )
        except (ValueError, RuntimeError) as error:
            st.session_state.run_flash = ("error", str(error))
        st.rerun()  # redraw so the message and live banner appear immediately
    show_flash()
    live_run_panel()


@st.cache_data(ttl=60, show_spinner=False)
def cached_schedule() -> dict:
    # Reading the task shells out to PowerShell (seconds), so don't repeat it on every rerun.
    return admin_ops.get_schedule()


def _format_local_stamp(value: str | None, empty: str) -> str:
    if not value:
        return empty
    try:
        return datetime.fromisoformat(value).strftime("%Y-%m-%d %I:%M:%S %p")
    except ValueError:
        return value.replace("T", " ")


def schedule_tab() -> None:
    if os.name != "nt":
        st.info("Schedule management uses Windows Task Scheduler and is only available on Windows.")
        return
    try:
        schedule = cached_schedule()
    except (RuntimeError, ValueError, OSError) as error:
        st.error(f"Could not read the schedule: {error}")
        return

    show_flash("schedule_flash", success_icon="💾")
    name = admin_ops.task_name()
    if not schedule["exists"]:
        st.info(f"No scheduled task named **{name}** yet. Configure times below and save to create it.")
    else:
        last_result = (
            "—"
            if schedule["last_run"] is None
            else ("OK" if schedule["last_result"] == 0 else str(schedule["last_result"]))
        )
        columns = st.columns(4)
        columns[0].metric("Status", "Enabled" if schedule["enabled"] else "Disabled")
        columns[1].metric("Next run", _format_local_stamp(schedule["next_run"], "—"))
        columns[2].metric("Last run", _format_local_stamp(schedule["last_run"], "never"))
        columns[3].metric("Last result", last_result)

    defaults = settings.section("schedule")
    saved_posts = defaults["max_posts"] if schedule.get("max_posts") is None else schedule["max_posts"]
    saved_scrolls = defaults["max_scrolls"] if schedule.get("max_scrolls") is None else schedule["max_scrolls"]
    with st.form("schedule"):
        st.caption("Times are 24-hour local time, comma separated. The task runs only while you are logged on.")
        weekday_text = st.text_input(
            "Weekday times (Mon–Fri)",
            value=", ".join(schedule["weekday_times"] if schedule["exists"] else defaults["weekday_times"]),
        )
        weekend_text = st.text_input(
            "Weekend times (Sat–Sun, may be empty)",
            value=", ".join(schedule["weekend_times"] if schedule["exists"] else defaults["weekend_times"]),
        )
        left, right = st.columns(2)
        max_posts = left.number_input("Max new posts per run", 1, admin_ops.MAX_POSTS, saved_posts)
        max_scrolls = right.number_input("Max scrolls per run", 0, admin_ops.MAX_SCROLLS, saved_scrolls)
        background = st.checkbox(
            "Run in background (no window)",
            value=schedule["headless"] if schedule["exists"] else defaults["headless"],
            help="Headless runs never show a window or steal focus.",
        )
        saved = st.form_submit_button("💾 Save schedule", type="primary")
    if saved:
        try:
            admin_ops.save_schedule(
                admin_ops.parse_times(weekday_text),
                admin_ops.parse_times(weekend_text),
                int(max_posts),
                int(max_scrolls),
                background,
            )
            st.session_state.schedule_flash = ("success", "Schedule saved.")
            cached_schedule.clear()
            st.rerun()
        except (ValueError, RuntimeError) as error:
            st.error(str(error))

    if schedule["exists"]:
        left, right = st.columns(2)
        label = "⏸ Disable schedule" if schedule["enabled"] else "▶️ Enable schedule"
        if left.button(label):
            try:
                admin_ops.set_schedule_enabled(not schedule["enabled"])
                cached_schedule.clear()
                st.rerun()
            except RuntimeError as error:
                st.error(str(error))
        with right.popover("🗑 Delete schedule"):
            st.write("This removes the scheduled task. Ad hoc runs still work.")
            if st.button("Confirm delete", type="primary"):
                try:
                    admin_ops.delete_schedule()
                    cached_schedule.clear()
                    st.rerun()
                except RuntimeError as error:
                    st.error(str(error))


def reset_tab() -> None:
    st.caption(
        "Empties the bronze, silver and seen-post tables (gold is built from them, so it empties too) "
        "so the next run reloads the feed from scratch. A backup copy of the database is saved first."
    )
    adhoc = settings.section("adhoc")
    with st.form("reset"):
        clear_runs = st.checkbox(
            "Also clear run history and reset the counters",
            value=True,
            help="Untick to keep the run log and the Trips made / Posts retrieved / Tips counters.",
        )
        reload_after = st.checkbox("Start a fresh load right after purging", value=True)
        left, middle, right = st.columns(3)
        max_posts = left.number_input(
            "Max posts for the fresh load", min_value=1, max_value=admin_ops.MAX_POSTS, value=adhoc["max_posts"]
        )
        max_scrolls = middle.number_input(
            "Max scrolls for the fresh load", min_value=0, max_value=admin_ops.MAX_SCROLLS, value=adhoc["max_scrolls"]
        )
        headless = right.checkbox("Run in background (no window)", value=adhoc["headless"])
        confirmation = st.text_input("Type PURGE to confirm")
        submitted = st.form_submit_button("🗑 Purge tables", type="primary")
    if not submitted:
        return
    if confirmation.strip() != "PURGE":
        st.toast("Type PURGE exactly to confirm.", icon="⚠️")
        st.error("Type PURGE exactly to confirm.")
        return
    try:
        result = admin_ops.purge_data(clear_runs)
    except (RuntimeError, sqlite3.Error, OSError) as error:
        st.toast(str(error), icon="⚠️")
        st.error(str(error))
        return
    st.cache_data.clear()
    removed = ", ".join(f"{name}: {count:,}" for name, count in result["removed"].items())
    st.toast("Tables purged.", icon="🗑")
    st.success(f"Purged ({removed}). Backup: {result['backup'].name}")
    if reload_after:
        try:
            pid, log = admin_ops.launch_scrape(int(max_posts), int(max_scrolls), headless=headless)
            st.toast(f"Fresh load started (PID {pid}). Watch it on the Run now tab.", icon="▶️")
            st.success(f"Started fresh load (PID {pid}). Watch it on the Run now tab. Log: {log.name}")
        except (ValueError, RuntimeError) as error:
            st.toast(str(error), icon="⚠️")
            st.error(str(error))


def main() -> None:
    if not st.session_state.get("_app_shell"):
        st.set_page_config(page_title="Admin · X Trading Tips", page_icon="⚙️", layout="wide")
    st.title("⚙️ Admin")
    require_login()
    run_tab, schedule, reset = st.tabs(["▶️ Run now", "🗓️ Schedule", "🧹 Reset data"])
    with run_tab:
        run_now_tab()
    with schedule:
        schedule_tab()
    with reset:
        reset_tab()


main()
