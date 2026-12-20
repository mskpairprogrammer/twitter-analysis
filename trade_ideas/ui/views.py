"""Views inside one page: two former pages shown as tabs, only the open one running.

    views.show({"Paper trades": render_paper, "Real trades": render_real}, key="journal_view")

On Streamlit versions whose ``st.tabs`` can track state (``bind="query-params"``) the choice is real tabs kept in
the address (``?journal_view=Real+trades``), so a link or an old page's address can open a given view. On older
versions it falls back to a horizontal radio that reads the same query parameter once. Either way only the open
view's function runs, so two views never build the same widgets twice and a slow one doesn't slow the other.
"""

from __future__ import annotations

from typing import Callable

import streamlit as st


def show(views: dict[str, Callable[[], None]], *, key: str) -> str:
    """Draw the view switch and run the open view; returns its label."""
    labels = list(views)
    try:
        boxes = st.tabs(labels, key=key, bind="query-params")
    except TypeError:  # Streamlit without tab state: a radio does the same job
        boxes = None
    if boxes is not None and all(getattr(box, "open", None) is not None for box in boxes):
        chosen = next((label for label, box in zip(labels, boxes) if box.open), labels[0])
        with boxes[labels.index(chosen)]:
            views[chosen]()
        return chosen
    chosen = pick(labels, key=key)
    views[chosen]()
    return chosen


def pick(labels: list[str], *, key: str) -> str:
    """The radio fallback: the query parameter `key` picks the first view once, then the radio keeps it."""
    radio = f"{key}_radio"
    wanted = st.query_params.get(key)
    if radio not in st.session_state:
        st.session_state[radio] = wanted if wanted in labels else labels[0]
    chosen = st.radio("View", labels, key=radio, horizontal=True, label_visibility="collapsed")
    return chosen if chosen in labels else labels[0]
