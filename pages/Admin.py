"""Admin page: trigger scrapes on demand and manage the Task Scheduler job."""

from __future__ import annotations

import hmac
import os
import sqlite3
from contextlib import closing

import pandas as pd
import streamlit as st

import admin_ops
import medallion
import settings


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
    with closing(sqlite3.connect(admin_ops.db_path())) as database:
        medallion.init_schema(database)
        return pd.read_sql_query("SELECT * FROM runs ORDER BY run_id DESC LIMIT ?", database, params=(limit,))


@st.fragment(run_every=3)
def run_status() -> None:
    pid = admin_ops.active_pid()
    runs = recent_runs()
    if pid is not None:
        st.info(f"⏳ A run is in progress (PID {pid}).")
        if st.button("⏹ Stop run"):
            admin_ops.stop_run()
            st.rerun(scope="fragment")
    elif not runs.empty:
        last = runs.iloc[0]
        if last.status == "ok":
            st.success(f"Last run #{last.run_id}: {last.posts_captured} posts, {last.tips_found} tips.")
        elif last.status == "running":
            st.info(f"Run #{last.run_id} is in progress (started outside this page).")
        else:
            st.warning(f"Last run #{last.run_id} {last.status}: {last.error}")

    log = admin_ops.latest_log()
    if log is not None:
        with st.expander(f"Latest ad hoc log · {log.name}", expanded=pid is not None):
            st.code(admin_ops.tail(log) or "(empty)", language=None)
    st.caption("Recent runs")
    st.dataframe(runs, hide_index=True, width="stretch")


@st.fragment(run_every=3)
def run_counters_panel() -> None:
    totals = admin_ops.run_counters()
    last = totals["last"]
    running = bool(last and last["running"])
    suffix = "so far" if running else "last run"
    columns = st.columns(4)
    columns[0].metric(
        "Trips made", totals["runs"], delta="1 in progress" if running else None, delta_color="off"
    )
    columns[1].metric(
        "Posts retrieved", f"{totals['posts']:,}", delta=f"+{last['posts']} {suffix}" if last else None
    )
    columns[2].metric(
        "Trading tips found", f"{totals['tips']:,}", delta=f"+{last['tips']} {suffix}" if last else None
    )
    columns[3].metric(
        "Tip rate", f"{totals['tips'] / totals['posts']:.0%}" if totals["posts"] else "—", delta_color="off"
    )
    st.caption(
        "A trip is one run of the scraper to X, scheduled or manual. Totals cover every run in the run log "
        "and count up live while a run is in progress."
    )


def run_now_tab() -> None:
    run_counters_panel()
    st.caption(
        "Starts the scraper on this computer and loads new posts into bronze, silver and gold. "
        "Already-seen posts are skipped. Uncheck background mode to watch the browser."
    )
    adhoc = settings.section("adhoc")
    with st.form("run_now"):
        left, middle, right = st.columns(3)
        max_posts = left.number_input("Max new posts", min_value=1, max_value=500, value=adhoc["max_posts"])
        max_scrolls = middle.number_input("Max scrolls", min_value=0, max_value=200, value=adhoc["max_scrolls"])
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
            st.success(f"Started run (PID {pid}). Log: {log.name}")
        except (ValueError, RuntimeError) as error:
            st.error(str(error))
    run_status()


def schedule_tab() -> None:
    if os.name != "nt":
        st.info("Schedule management uses Windows Task Scheduler and is only available on Windows.")
        return
    try:
        schedule = admin_ops.get_schedule()
    except (RuntimeError, ValueError, OSError) as error:
        st.error(f"Could not read the schedule: {error}")
        return

    name = admin_ops.task_name()
    if not schedule["exists"]:
        st.info(f"No scheduled task named **{name}** yet. Configure times below and save to create it.")
    else:
        columns = st.columns(4)
        columns[0].metric("Status", "Enabled" if schedule["enabled"] else "Disabled")
        columns[1].metric("Next run", (schedule["next_run"] or "—").replace("T", " "))
        columns[2].metric("Last run", (schedule["last_run"] or "never").replace("T", " "))
        columns[3].metric("Last result", "OK" if schedule["last_result"] == 0 else str(schedule["last_result"]))

    defaults = settings.section("schedule")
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
        max_posts = left.number_input(
            "Max new posts per run", 1, 500, schedule.get("max_posts") or defaults["max_posts"]
        )
        max_scrolls = right.number_input(
            "Max scrolls per run", 0, 200, schedule.get("max_scrolls") or defaults["max_scrolls"]
        )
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
            st.success("Schedule saved.")
            st.rerun()
        except (ValueError, RuntimeError) as error:
            st.error(str(error))

    if schedule["exists"]:
        left, right = st.columns(2)
        label = "⏸ Disable schedule" if schedule["enabled"] else "▶️ Enable schedule"
        if left.button(label):
            try:
                admin_ops.set_schedule_enabled(not schedule["enabled"])
                st.rerun()
            except RuntimeError as error:
                st.error(str(error))
        with right.popover("🗑 Delete schedule"):
            st.write("This removes the scheduled task. Ad hoc runs still work.")
            if st.button("Confirm delete", type="primary"):
                try:
                    admin_ops.delete_schedule()
                    st.rerun()
                except RuntimeError as error:
                    st.error(str(error))


def main() -> None:
    st.set_page_config(page_title="Admin · X Trading Tips", page_icon="⚙️", layout="wide")
    st.title("⚙️ Admin")
    require_login()
    run_tab, schedule = st.tabs(["▶️ Run now", "🗓️ Schedule"])
    with run_tab:
        run_now_tab()
    with schedule:
        schedule_tab()


main()
