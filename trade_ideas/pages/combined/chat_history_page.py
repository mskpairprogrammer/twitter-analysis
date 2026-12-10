"""Combined > Chat history: read saved Gemini conversations from a link (``/chat-history?id=<id>``)."""

from __future__ import annotations

from datetime import datetime

import streamlit as st

from trade_ideas.core import analytics
from trade_ideas.core import chat_store
from trade_ideas.pages.x import dashboard
from trade_ideas.core import settings

def link_for(conversation_id: str) -> str:
    return f"/{chat_store.PAGE_URL}?id={conversation_id}"


def _when(stamp: str | None) -> str:
    if not stamp:
        return ""
    zone = analytics._zone(settings.display_timezone())
    return datetime.fromisoformat(stamp).astimezone(zone).strftime("%Y-%m-%d %I:%M %p %Z")


def show_conversation(path, conversation_id: str) -> None:
    head, messages = chat_store.load(path, conversation_id)
    chat_store.show_link(st, "← All saved chats")
    if head is None:
        st.warning(f"No saved chat **{conversation_id}**. It may be older than {chat_store.retention_days()} days "
                   "and was deleted, or the link is wrong.")
        return
    # An in-app link passes the id for one run only; writing it back puts it in the address bar,
    # so reruns (e.g. the buttons below) keep this chat open and the URL can be bookmarked.
    st.query_params["id"] = head["id"]
    st.subheader(head["title"])
    st.caption(f"Started {_when(head['created_at'])} · last message {_when(head['updated_at'])} · "
               f"{len(messages)} messages · link: `{link_for(head['id'])}`")
    for turn in messages:
        with st.chat_message(turn["role"]):
            for name, _mime, raw in turn["images"]:
                st.image(raw, caption=name, width=320)
            if turn["text"]:
                st.markdown(turn["text"])
            st.caption(" · ".join(p for p in (_when(turn["created_at"]),
                                                f"Gemini model: {turn['model']}" if turn["model"] else "") if p))
    keep, remove, _ = st.columns([1.4, 1, 4])
    if keep.button("Continue this chat", key="chat_history_continue", type="primary",
                   help="Open it in the Combined ideas chat and keep asking."):
        st.session_state["combined_chat_messages"] = [
            {k: v for k, v in turn.items() if k != "created_at"} for turn in messages
        ]
        st.session_state["combined_chat_id"] = head["id"]
        st.switch_page("trade_ideas/pages/combined/combined_ideas.py")
    if remove.button("Delete", key="chat_history_delete"):
        chat_store.delete(path, head["id"])
        if st.session_state.get("combined_chat_id") == head["id"]:
            st.session_state.pop("combined_chat_id", None)
        st.query_params.clear()
        st.rerun()


def main() -> None:
    if not st.session_state.get("_app_shell"):
        st.set_page_config(page_title="Chat history", page_icon="🗂️", layout="wide")
    st.title("🗂️ Gemini chat history")
    path = dashboard.db_path()
    days = chat_store.retention_days()
    conversation_id = st.query_params.get("id")
    if conversation_id:
        show_conversation(path, conversation_id)
        return
    st.caption(f"Every chat on **Combined ideas** is saved here for **{days} days** after its last message "
               "(`[chat] retention_days` in config.toml). Click a chat to read it; each link can be bookmarked.")
    search = st.text_input("Search chats", key="chat_history_search", placeholder="ticker, word, model…")
    saved = chat_store.conversations(path, search)
    if not saved:
        st.info("No saved chats yet." if not search else "No chat matches that search.")
        return
    for chat in saved:
        chat_store.show_link(st, f"💬 {chat['title']}", chat["id"])
        st.caption(f"{_when(chat['updated_at'])} · {chat['messages']} messages"
                   f"{' · ' + chat['model'] if chat['model'] else ''}")


main()
