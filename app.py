"""Single entrypoint: the sidebar switches between the Feeds, Combined, Edge and Settings groups of pages.

Run with: streamlit run app.py
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st
from streamlit.runtime.scriptrunner_utils.exceptions import StopException

from trade_ideas.core import settings
from trade_ideas.core import usage
from trade_ideas.ui import bg_ui
from trade_ideas.ui import page_assistant
from trade_ideas.ui import refresh_ui
from trade_ideas.ui import ticker_links

SOURCES: dict[str, list[st.Page]] = {
    "Feeds": [
        st.Page("trade_ideas/pages/x/dashboard.py", title="Feed", icon="📈", url_path="x"),
        st.Page("trade_ideas/pages/stocktwits/pulse.py", title="Symbol pulse", icon="💓", url_path="stocktwits-pulse"),
    ],
    "Combined": [
        st.Page(
            "trade_ideas/pages/combined/brief_page.py", title="Market brief", icon="🗞️", url_path="brief", default=True
        ),
        st.Page("trade_ideas/pages/combined/combined_ideas.py", title="Combined ideas", icon="🧭", url_path="combined"),
        st.Page("trade_ideas/pages/combined/taste_page.py", title="For you", icon="⭐", url_path="for-you"),
        st.Page("trade_ideas/pages/combined/youtube_page.py", title="YouTube for you", icon="📺", url_path="youtube"),
    ],
    "Edge": [
        st.Page("trade_ideas/pages/edge/setups_page.py", title="Setups", icon="🎯", url_path="edge-setups"),
        st.Page("trade_ideas/pages/edge/authors_page.py", title="Author scorecard", icon="🏆", url_path="edge-authors"),
        st.Page("trade_ideas/pages/edge/signal_lab_page.py", title="Signal lab", icon="🧪", url_path="edge-signal-lab"),
        st.Page("trade_ideas/pages/edge/confluence_page.py", title="Confluence", icon="🧩", url_path="edge-confluence"),
        st.Page("trade_ideas/pages/edge/trade_journal_page.py", title="Journal", icon="📒", url_path="edge-trade-journal"),
    ],
    "Settings": [
        st.Page("trade_ideas/pages/x/Admin.py", title="X admin", icon="⚙️", url_path="x-admin"),
        st.Page("trade_ideas/pages/stocktwits/connection.py", title="Connections", icon="🔌",
                url_path="stocktwits-connection"),
        st.Page("trade_ideas/pages/combined/automation_page.py", title="Automation", icon="⏱️", url_path="automation"),
        st.Page("trade_ideas/pages/combined/usage_page.py", title="App usage", icon="📊", url_path="usage"),
        st.Page("trade_ideas/pages/combined/chat_history_page.py", title="Chat history", icon="🗂️", url_path="chat-history"),
    ],
}
SOURCE_LABELS = {
    "Feeds": "📰  Feeds",
    "Combined": "🧭  Combined",
    "Edge": "🎯  Edge",
    "Settings": "⚙️  Settings",
}
# Pages that became a view of another page: old address -> (page's address, view key, view). Their old addresses
# (bookmarks, links in alert emails) open the new page on the same view.
MOVED: dict[str, tuple[str, str, str]] = {
    "stocktwits": ("x", "feed_view", "Stocktwits"),
    "edge-journal": ("edge-trade-journal", "journal_view", "Paper trades"),
    "edge-track-record": ("edge-authors", "scorecard_view", "Track record"),
    "tradingview": ("x", "feed_view", "TradingView"),
    "tradingview-connection": ("stocktwits-connection", "connections_view", "TradingView ideas (Chrome)"),
}


def _moved_page() -> None:  # never shown: main() sends these addresses on before any page runs
    st.stop()


MOVED_PAGES = [st.Page(_moved_page, title=f"Moved: {old}", url_path=old) for old in MOVED]


def page_by_path(url_path: str) -> st.Page:
    return next(p for pages in SOURCES.values() for p in pages if p.url_path == url_path)


def redirect_moved(current: st.Page) -> None:
    """An old page's address opens the page it moved into, on the same view."""
    if current.url_path in MOVED:
        target, key, view = MOVED[current.url_path]
        st.switch_page(page_by_path(target), query_params={key: view})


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
            # query_params={} (not the default None): Streamlit refuses to clear the address when a tab bar on the
            # page you leave is bound to it (Feed's ?feed_view=), but replacing it with nothing is allowed.
            st.switch_page(remembered.get(choice) or SOURCES[choice][0], query_params={})
        hidden = usage.hidden_pages(settings.database_path())  # pages you dropped on the App usage page
        for page in SOURCES[source]:
            if page.url_path not in hidden or page.url_path == current.url_path:
                st.page_link(page)
        refresh_ui.button(settings.database_path())
        refresh_ui.brief_schedule(settings.database_path())
        slot = st.container()
        st.divider()
    return slot


def main() -> None:
    st.set_page_config(page_title="Trading Tips", page_icon="📈", layout="wide")
    st.session_state["_app_shell"] = True
    ticker_links.install()  # a ticker in any table opens its TradingView chart
    current = st.navigation([page for pages in SOURCES.values() for page in pages] + MOVED_PAGES, position="hidden")
    redirect_moved(current)
    slot = render_switcher(current)
    with st.sidebar:
        bg_ui.activity(settings.database_path())
    page_assistant.install()
    page_assistant.start()
    script = getattr(current, "_page", None)
    script = str(script) if isinstance(script, (str, Path)) else None
    st.session_state["_page_catalog"] = [{"section": name, "title": page.title, "page": page.url_path,
                                          "script": _relative(getattr(page, "_page", None))}
                                         for name, pages in SOURCES.items() for page in pages]
    _usage(usage.before_page, st.session_state, current.url_path)
    try:
        current.run()
    except StopException:  # st.stop() part-way: what the page showed so far still counts
        page_assistant.finish(slot, current.url_path, current.title, script)
        raise
    except BaseException:
        page_assistant.stop()
        raise
    finally:
        _usage(usage.after_page, st.session_state)
    page_assistant.finish(slot, current.url_path, current.title, script)


def _relative(script) -> str:
    """A page's file as st.page_link wants it: relative to the app folder."""
    if not isinstance(script, (str, Path)):
        return ""
    try:
        return Path(script).resolve().relative_to(Path(__file__).resolve().parent).as_posix()
    except ValueError:
        return str(script)


def _usage(step, *args) -> None:
    """Feature usage tracking (App usage page) must never break a page."""
    try:
        step(*args)
    except Exception:  # noqa: BLE001
        pass


if __name__ == "__main__":
    main()
