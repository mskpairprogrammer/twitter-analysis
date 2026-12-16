"""Page side of ``trade_ideas.core.bg_jobs``: start a job from a button, show its progress, then its outcome.

    if st.button("Do it"):
        bg_ui.start(path, "market_brief")
    bg_ui.show(path, "market_brief", "Writing the brief…", on_done=cache.clear)

The progress box refreshes itself every few seconds while the job runs; when it ends the whole page reruns
once (so it shows the new data) with the outcome as a message. Leaving the page doesn't stop the job: coming
back while it runs shows its progress again.
"""

from __future__ import annotations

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
        with st.status(f"{title} (running in the background: you can leave this page)", expanded=True):
            for line in current.get("lines") or []:
                st.write(line)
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
