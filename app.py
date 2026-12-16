"""Single entrypoint: switch between the X scraper and Stocktwits (MCP) views.

Run with: streamlit run app.py
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st
from streamlit.runtime.scriptrunner_utils.exceptions import StopException

from trade_ideas.core import settings
from trade_ideas.ui import bg_ui
from trade_ideas.ui import page_assistant

SOURCES: dict[str, list[st.Page]] = {
    "X": [
        st.Page("trade_ideas/pages/x/dashboard.py", title="Feed", icon="📈", url_path="x"),
        st.Page("trade_ideas/pages/x/Admin.py", title="Admin", icon="⚙️", url_path="x-admin"),
    ],
    "Stocktwits": [
        st.Page("trade_ideas/pages/stocktwits/feed.py", title="Feed", icon="💬", url_path="stocktwits"),
        st.Page("trade_ideas/pages/stocktwits/pulse.py", title="Symbol pulse", icon="💓", url_path="stocktwits-pulse"),
        st.Page("trade_ideas/pages/stocktwits/connection.py", title="Connection", icon="🔌", url_path="stocktwits-connection"),
    ],
    "Combined": [
        st.Page(
            "trade_ideas/pages/combined/brief_page.py", title="Market brief", icon="🗞️", url_path="brief", default=True
        ),
        st.Page("trade_ideas/pages/combined/combined_ideas.py", title="Combined ideas", icon="🧭", url_path="combined"),
        st.Page("trade_ideas/pages/combined/taste_page.py", title="For you", icon="⭐", url_path="for-you"),
        st.Page("trade_ideas/pages/combined/youtube_page.py", title="YouTube for you", icon="📺", url_path="youtube"),
        st.Page("trade_ideas/pages/combined/automation_page.py", title="Automation", icon="⏱️", url_path="automation"),
        st.Page("trade_ideas/pages/combined/chat_history_page.py", title="Chat history", icon="🗂️", url_path="chat-history"),
    ],
    "Edge": [
        st.Page("trade_ideas/pages/edge/setups_page.py", title="Setups", icon="🎯", url_path="edge-setups"),
        st.Page("trade_ideas/pages/edge/authors_page.py", title="Author scorecard", icon="🏆", url_path="edge-authors"),
        st.Page("trade_ideas/pages/edge/signal_lab_page.py", title="Signal lab", icon="🧪", url_path="edge-signal-lab"),
        st.Page("trade_ideas/pages/edge/confluence_page.py", title="Confluence", icon="🧩", url_path="edge-confluence"),
        st.Page("trade_ideas/pages/edge/journal_page.py", title="Journal", icon="📓", url_path="edge-journal"),
        st.Page("trade_ideas/pages/edge/trade_journal_page.py", title="Trade journal", icon="📒", url_path="edge-trade-journal"),
        st.Page("trade_ideas/pages/edge/track_record_page.py", title="Track record", icon="📈", url_path="edge-track-record"),
    ],
}
SOURCE_LABELS = {
    "X": "𝕏  X scraper",
    "Stocktwits": "💬  Stocktwits",
    "Combined": "🧭  Combined",
    "Edge": "🎯  Edge",
}


def source_of(page: st.Page) -> str:
    return next(name for name, pages in SOURCES.items() if any(p.url_path == page.url_path for p in pages))


def render_switcher(current: st.Page):
    source = source_of(current)
    remembered = st.session_state.setdefault("last_page", {})
    remembered[source] = current

    if st.session_state.get("_source_shown") != source:
        st.session_state["source_toggle"] = source
        st.session_state["_source_shown"] = source

    with st.sidebar:
        choice = st.segmented_control(
            "Source",
            list(SOURCES),
            format_func=SOURCE_LABELS.get,
            key="source_toggle",
            label_visibility="collapsed",
            width="stretch",
        )
        if choice is None:
            st.session_state.pop("_source_shown", None)
            st.rerun()
        if choice != source:
            st.switch_page(remembered.get(choice) or SOURCES[choice][0])
        for page in SOURCES[source]:
            st.page_link(page)
        slot = st.container()
        st.divider()
    return slot


def main() -> None:
    st.set_page_config(page_title="Trading Tips", page_icon="📈", layout="wide")
    st.session_state["_app_shell"] = True
    current = st.navigation([page for pages in SOURCES.values() for page in pages], position="hidden")
    slot = render_switcher(current)
    with st.sidebar:
        bg_ui.activity(settings.database_path())
    page_assistant.install()
    page_assistant.start()
    script = getattr(current, "_page", None)
    script = str(script) if isinstance(script, (str, Path)) else None
    try:
        current.run()
    except StopException:  # st.stop() part-way: what the page showed so far still counts
        page_assistant.finish(slot, current.url_path, current.title, script)
        raise
    except BaseException:
        page_assistant.stop()
        raise
    page_assistant.finish(slot, current.url_path, current.title, script)


if __name__ == "__main__":
    main()
