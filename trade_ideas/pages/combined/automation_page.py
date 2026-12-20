"""Settings > Automation: schedule and watch the end-to-end pipeline (auto_pipeline.py)."""

from __future__ import annotations

import os

import streamlit as st

from trade_ideas.core import admin_ops
from trade_ideas.core import analytics
from trade_ideas.combined import alerts
from trade_ideas.combined import health
from trade_ideas.combined import auto_pipeline
from trade_ideas.core import date_window
from trade_ideas.core import extractors
from trade_ideas.core import settings
from trade_ideas.stocktwits import stocktwits_browser

STEP_ICONS = {"ok": "✅", "skipped": "⏭️", "error": "❌"}


@st.cache_data(ttl=20, show_spinner=False)
def fetch_schedule() -> dict:
    return admin_ops.get_pipeline_schedule()


def _x_session_saved() -> bool:
    base = settings.profile_dir() / "Default"
    return (base / "Network" / "Cookies").exists() or (base / "Cookies").exists()


def setup_checklist() -> None:
    st.markdown("#### One-time setup")
    checks = [
        (
            _x_session_saved(),
            "X login saved",
            "Run `python -m trade_ideas.x.x_trade_scraper --login` and sign in **with Google**, so expired X logins renew "
            "themselves.",
        ),
        (
            stocktwits_browser.has_session(),
            "Stocktwits saved browser session",
            "Settings > Stocktwits connection > **Sign in with saved browser**, so expired Stocktwits sign-ins renew "
            "themselves.",
        ),
        (
            extractors.missing_key("gemini") is None,
            "Gemini API key",
            "Set `GEMINI_API_KEY` in `.env`; without it the run skips the Gemini ranking.",
        ),
        (
            auto_pipeline._ollama_executable() is not None or auto_pipeline._ollama_root() is None,
            "Ollama installed",
            "Install Ollama; the run starts it when it isn't already running.",
        ),
    ]
    for done, label, how in checks:
        st.markdown(f"{'✅' if done else '⚠️'} **{label}**" + ("" if done else f" — {how}"))


def last_run_section() -> None:
    last = auto_pipeline.read_status()
    if not last:
        st.caption("No pipeline run recorded yet.")
        return
    stamp = analytics.format_timestamp(last.get("finished_at"), settings.display_timezone())
    window = last.get("window_label") or " → ".join(last.get("window") or [])
    st.markdown(
        f"**Last run:** {stamp or 'unknown'} — {'all steps ok' if last.get('ok') else 'needs attention'}"
        + (f" · window {window}" if window else "")
    )
    for name in auto_pipeline.STEPS:
        step = (last.get("steps") or {}).get(name)
        icon = STEP_ICONS.get(step["status"], "•") if step else "➖"
        detail = (step.get("detail") or step["status"]) if step else "not run"
        st.markdown(f"{icon} **{auto_pipeline.STEP_LABELS[name]}** — {detail}")


def schedule_section(cfg: dict) -> None:
    st.markdown("#### Schedule")
    try:
        schedule = fetch_schedule()
    except (RuntimeError, ValueError, OSError) as error:
        st.warning(f"Couldn't read the Windows schedule: {error}")
        schedule = {"exists": False}
    if schedule.get("exists"):
        state = "enabled" if schedule["enabled"] else "disabled"
        st.info(
            f"Scheduled task **{state}**, runs every **{schedule.get('interval_minutes') or '?'} min** · "
            f"next run: {schedule.get('next_run') or 'n/a'}"
        )
    else:
        st.info("No scheduled task yet. Pick an interval and click **Save schedule**.")

    interval = st.number_input(
        "Run every, during market hours (minutes)",
        min_value=admin_ops.MIN_INTERVAL_MINUTES,
        max_value=admin_ops.MAX_INTERVAL_MINUTES,
        value=int(schedule.get("interval_minutes") or cfg["market_hours_interval_minutes"]),
        step=5,
        key="pipeline_interval",
        help=(
            f"Mon-Fri 9:30-16:00 New York time. Outside those hours it runs every "
            f"{int(cfg['interval_minutes'])} min ([pipeline] interval_minutes). X is scraped at most every "
            f"{int(cfg['x_min_interval_market_minutes'])} min in market hours and "
            f"{int(cfg['x_min_interval_minutes'])} min otherwise."
        ),
    )
    save_col, toggle_col, delete_col, run_col, _ = st.columns([1.2, 1.2, 1.2, 1.5, 2])
    try:
        if save_col.button("Save schedule", type="primary", key="pipeline_save"):
            retired = admin_ops.save_pipeline_schedule(int(interval))
            fetch_schedule.clear()
            if retired:
                st.session_state["pipeline_retired"] = retired
            st.rerun()
        if schedule.get("exists"):
            if toggle_col.button("Disable" if schedule["enabled"] else "Enable", key="pipeline_toggle"):
                admin_ops.set_pipeline_schedule_enabled(not schedule["enabled"])
                fetch_schedule.clear()
                st.rerun()
            if delete_col.button("Remove", key="pipeline_delete"):
                admin_ops.delete_pipeline_schedule()
                fetch_schedule.clear()
                st.rerun()
    except (RuntimeError, ValueError) as error:
        st.error(str(error))
    if run_col.button("Run now", key="pipeline_run", help="Start one full run in the background"):
        auto_pipeline.run_in_background()
        st.success("Started in the background. Refresh this page in a few minutes to see the result.")
    retired = st.session_state.pop("pipeline_retired", None)
    if retired:
        st.success(
            f"Disabled the separate task(s) this replaces: {', '.join(retired)}. "
            "They are kept, so you can re-enable them in Task Scheduler."
        )
    st.caption("Log: `logs/pipeline.log` (X scrape: `logs/scrape.log`) · CLI: `python -m trade_ideas.combined.auto_pipeline`")


def alerts_section(path) -> None:
    st.markdown("#### Alerts")
    cfg = settings.alerts()
    channels = []
    if cfg["windows_toast"]:
        channels.append("Windows pop-up")
    if os.environ.get("SMTP_HOST") and os.environ.get("ALERT_EMAIL_TO"):
        channels.append("email")
    if os.environ.get("ALERT_NTFY_TOPIC"):
        channels.append("phone (ntfy.sh)")
    if not cfg["enabled"]:
        st.info("Alerts are off (`[alerts] enabled = false` in config.toml).")
    else:
        st.caption(
            f"After each ranking, ideas ranked ≤ {int(cfg['min_rank'])} with a full plan, "
            f"{'a proven author, ' if cfg['require_follow_author'] else ''}no safety flags and price still at or "
            f"before the entry are sent once via: **{', '.join(channels) or 'nothing configured'}**. "
            "Email needs SMTP_HOST, SMTP_PORT, SMTP_USER, SMTP_PASSWORD and ALERT_EMAIL_TO in `.env`; a phone push "
            "needs ALERT_NTFY_TOPIC (that sends the alert text to ntfy.sh)."
        )
    if settings.health()["enabled"]:
        problems = health.read_state().get("open") or {}
        st.caption(
            f"**Problem alerts** are on: when a step below starts failing, or X likes / YouTube uploads / X posts stop "
            f"arriving, you're told once via **{', '.join(channels) or 'nothing configured'}**, reminded every "
            f"{int(settings.health()['remind_hours'])} h while it stays broken, and told when it's fixed "
            f"(`[health]` in config.toml). Open now: **{len(problems)}**"
            + (" (" + ", ".join(sorted(problems)) + ")" if problems else "") + "."
        )
    if st.button("Send a test alert", key="alerts_test"):
        ok = [name for name, send in (("Windows pop-up", alerts.windows_toast), ("email", alerts.email),
                                      ("phone", alerts.ntfy)) if send("Trading ideas: test alert", "Alerts are working.")]
        (st.success if ok else st.warning)(f"Delivered via: {', '.join(ok)}" if ok else "No channel delivered it.")
    recent = alerts.recent(path, 20)
    if not recent.empty:
        st.dataframe(recent, hide_index=True, width="stretch")


def main() -> None:
    if not st.session_state.get("_app_shell"):
        st.set_page_config(page_title="Automation", page_icon="⏱️", layout="wide")
    st.title("⏱️ Automation")
    cfg = settings.pipeline()
    path = settings.database_path()
    date_window.choose_period(path)  # the shared sidebar panel; the pipeline uses its saved choice
    _start, _end, window_label = date_window.saved_window(path)
    st.caption(
        "One scheduled run does everything, with no clicks: starts Ollama if needed → scrapes and classifies "
        "X → syncs and classifies Stocktwits → reviews both for the period in the sidebar date panel "
        f"(now **{window_label}**) → ranks the best ideas with Gemini (only when something new was "
        "reviewed) → sends alerts for strong setups. During US market hours it runs at the faster rate below. "
        "Expired X and Stocktwits sign-ins are renewed from the saved Google sessions; only a "
        "password, 2-step or CAPTCHA prompt needs you, and the step below then says so. Runs while you are "
        "signed in to Windows."
    )
    setup_checklist()
    st.divider()
    last_run_section()
    st.divider()
    schedule_section(cfg)
    st.divider()
    alerts_section(path)


main()
