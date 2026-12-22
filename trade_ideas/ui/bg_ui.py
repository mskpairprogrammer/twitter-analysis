"""Page side of ``trade_ideas.core.bg_jobs``: start a job from a button, show its progress, then its outcome.

    if st.button("Do it"):
        bg_ui.start(path, "market_brief")
    bg_ui.show(path, "market_brief", "Writing the brief…", on_done=cache.clear)

The progress box refreshes itself every few seconds while the job runs; when it ends the whole page reruns
once (so it shows the new data) with the outcome as a message. Leaving the page doesn't stop the job: coming
back while it runs shows its progress again.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import streamlit as st

from trade_ideas.core import bg_jobs


def _watch_key(name: str) -> str:
    return f"bg_watch_{name}"


def _note_key(name: str) -> str:
    return f"bg_note_{name}"


def running(path: Path, name: str) -> bool:
    return bg_jobs.status(path, name)["state"] == "running"


def start(path: Path, name: str, args: dict[str, Any] | None = None) -> None:
    """Start the job (or follow the one already running) and rerun so its progress shows."""
    job = bg_jobs.start(path, name, args)
    current = bg_jobs.status(path, name)
    if job is None and current["state"] != "running":
        st.session_state[_note_key(name)] = ("error", f"Couldn't start: {current.get('error')}")
        return
    st.session_state[_watch_key(name)] = current.get("job")


def note(name: str) -> tuple[str, str] | None:
    """The outcome of the job this session watched finish, once."""
    return st.session_state.pop(_note_key(name), None)


def show(path: Path, name: str, title: str, *, on_done: Callable[[], None] | None = None,
         where: Any = None) -> None:
    """The running job's progress (refreshing), else the last outcome this session started or watched."""
    current = bg_jobs.status(path, name)
    if current["state"] == "running":
        st.session_state[_watch_key(name)] = current.get("job")  # followed it back to this page
    watched = st.session_state.get(_watch_key(name))
    box = where if where is not None else st
    if current["state"] == "running" or (watched is not None and watched == current.get("job")):
        with box.container():
            _progress(path, name, title, on_done)
    if outcome := note(name):
        getattr(box, outcome[0])(outcome[1])


@st.fragment(run_every=3)
def _progress(path: Path, name: str, title: str, on_done: Callable[[], None] | None) -> None:
    current = bg_jobs.status(path, name)
    watched = st.session_state.get(_watch_key(name))
    if current["state"] == "running":
        # Not used as a `with` block: leaving one marks the box complete (a ✓) though the job still runs.
        box = st.status(f"{title} (running in the background: you can leave this page)", expanded=True,
                        state="running")
        for line in current.get("lines") or []:
            box.write(line)
        return
    if watched is None or watched != current.get("job"):
        return
    st.session_state.pop(_watch_key(name), None)
    if current["state"] == "done":
        st.session_state[_note_key(name)] = (current.get("kind") or "info", current.get("message") or "Done.")
    else:
        st.session_state[_note_key(name)] = ("error", f"Failed: {current.get('error')}")
    if on_done is not None:
        on_done()
    st.rerun()


LABELS = {
    "youtube_sync": "📺 YouTube sync",
    "taste_likes": "❤️ Collecting your likes",
    "taste_edge": "💰 Testing your taste",
    "market_brief": "🗞️ Writing the market brief",
    "feed_digest": "🗣️ Summarizing your feeds",
    "attention_trends": "📡 Checking attention on Stocktwits",
    "consolidate": "🧭 Consolidating with Gemini",
    "youtube_rerank": "✨ Reranking YouTube with Gemini",
    "taste_rerank": "✨ Reranking For you with Gemini",
    "youtube_judge": "⚖️ AI Judge audit",
    "youtube_people": "🎯 Favorite people videos",
    "youtube_speakers": "🗣️ Speakers in older YouTube videos",
    "youtube_summary": "📝 Summarizing a video",
    "refresh_all": "🔄 Refreshing everything",
    "style_refresh": "📸 Reading screenshots and retraining your style",
    "book_flow": "📡 Streaming the Schwab book and flow",
}
QUIET_WARN_S = 15 * 60  # no new step for this long: still alive (heartbeat), but say it's a long step


def _ago(seconds: float) -> str:
    seconds = max(int(seconds), 0)
    if seconds < 60:
        return f"{seconds} s"
    if seconds < 3600:
        return f"{seconds // 60} min"
    return f"{seconds // 3600} h {seconds % 3600 // 60} min"


def job_rows(path: Path, *, now: float | None = None) -> list[dict[str, Any]]:
    """Running app jobs: label, elapsed, current step, how long since the last step and the last heartbeat."""
    now = now or time.time()
    rows = []
    for name, label in LABELS.items():
        current = bg_jobs.status(path, name)
        if current["state"] != "running":
            continue
        lines = current.get("lines") or []
        rows.append({"label": label, "elapsed": now - float(current.get("started") or now),
                     "step": lines[-1] if lines else "Starting…",
                     "step_age": now - float(current.get("line_at") or current.get("started") or now),
                     "alive_age": now - float(current.get("heartbeat") or now)})
    return rows


def pipeline_row(log_path: Path, *, now: datetime | None = None) -> dict[str, Any] | None:
    """The scheduled pipeline, when its log shows a run that started and hasn't finished: elapsed, the last step it
    finished and how long since it last logged. (Read from the log, so the app needn't import the pipeline.)"""
    try:
        with open(log_path, "rb") as handle:
            handle.seek(0, 2)
            handle.seek(max(handle.tell() - 20000, 0))
            tail = handle.read().decode("utf-8", errors="replace").splitlines()
    except OSError:
        return None
    started = None
    for index in range(len(tail) - 1, -1, -1):
        if "Pipeline run finished" in tail[index]:
            return None
        if "Pipeline run started" in tail[index]:
            started = index
            break
    if started is None:
        return None
    stamp = lambda line: datetime.fromisoformat(line[:19]).astimezone()  # noqa: E731 - local time, as logged
    now = now or datetime.now().astimezone()
    try:
        begun, last = stamp(tail[started]), stamp(tail[-1])
    except ValueError:
        return None
    done = [line[20:].split("]")[0].lstrip("[") for line in tail[started + 1:] if line[20:21] == "["]
    return {"label": "⚙️ Pipeline run", "elapsed": (now - begun).total_seconds(),
            "step": f"finished {len(done)} steps, last: {done[-1]}" if done else "starting…",
            "step_age": (now - last).total_seconds(), "alive_age": None}


@st.fragment(run_every=5)
def activity(path: Path) -> None:
    """The sidebar's 'Background jobs' panel, the same on every page: what's running, for how long, the step it's
    on and when it last moved, so a long job is visibly alive."""
    from trade_ideas.core import settings

    rows = job_rows(path)
    if (pipeline := pipeline_row(settings.ROOT / "logs" / "pipeline.log")):
        rows.append(pipeline)
    st.caption("**Background jobs**")
    if not rows:
        st.caption("Nothing running.")
        return
    for row in rows:
        alive = row["alive_age"]
        if alive is not None and alive > bg_jobs.STALE_S:
            health = "⚠️ not responding"
        elif row["step_age"] > QUIET_WARN_S:
            health = f"🟡 long step ({_ago(row['step_age'])} on it)"
        else:
            health = f"🟢 last update {_ago(row['step_age'])} ago"
        st.caption(f"{row['label']} · {_ago(row['elapsed'])}  \n{row['step']}  \n{health}")
