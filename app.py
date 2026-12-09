"""Single entrypoint: switch between the X scraper and Stocktwits (MCP) views.

Run with: streamlit run app.py
"""

from __future__ import annotations

import streamlit as st

SOURCES: dict[str, list[st.Page]] = {
    "X": [
        st.Page("dashboard.py", title="Feed", icon="📈", url_path="x"),
        st.Page("pages/Admin.py", title="Admin", icon="⚙️", url_path="x-admin"),
    ],
    "Stocktwits": [
        st.Page("stocktwits_pages/feed.py", title="Feed", icon="💬", url_path="stocktwits"),
        st.Page("stocktwits_pages/pulse.py", title="Symbol pulse", icon="💓", url_path="stocktwits-pulse"),
        st.Page("stocktwits_pages/connection.py", title="Connection", icon="🔌", url_path="stocktwits-connection"),
    ],
    "Combined": [
        st.Page(
            "combined_ideas.py", title="Combined ideas", icon="🧭", url_path="combined", default=True
        ),
        st.Page("taste_page.py", title="For you", icon="⭐", url_path="for-you"),
        st.Page("automation_page.py", title="Automation", icon="⏱️", url_path="automation"),
        st.Page("chat_history_page.py", title="Chat history", icon="🗂️", url_path="chat-history"),
    ],
    "Edge": [
        st.Page("edge_pages/setups_page.py", title="Setups", icon="🎯", url_path="edge-setups"),
        st.Page("edge_pages/authors_page.py", title="Author scorecard", icon="🏆", url_path="edge-authors"),
        st.Page("edge_pages/signal_lab_page.py", title="Signal lab", icon="🧪", url_path="edge-signal-lab"),
        st.Page("edge_pages/confluence_page.py", title="Confluence", icon="🧩", url_path="edge-confluence"),
        st.Page("edge_pages/journal_page.py", title="Journal", icon="📓", url_path="edge-journal"),
        st.Page("edge_pages/track_record_page.py", title="Track record", icon="📈", url_path="edge-track-record"),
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


def render_switcher(current: st.Page) -> None:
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
        st.divider()


def main() -> None:
    st.set_page_config(page_title="Trading Tips", page_icon="📈", layout="wide")
    st.session_state["_app_shell"] = True
    current = st.navigation([page for pages in SOURCES.values() for page in pages], position="hidden")
    render_switcher(current)
    current.run()


if __name__ == "__main__":
    main()
