"""Saved Gemini chats: storage, retention and the Chat history page."""

import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from trade_ideas.core import chat_store

ROOT = Path(__file__).resolve().parents[1]
NOW = datetime(2026, 12, 9, 12, 0, tzinfo=timezone.utc)


class ChatStoreTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "chat.db"

    def test_turns_build_one_conversation_with_images(self):
        cid = chat_store.save_turn(self.path, None, role="user", text="  Does   NVDA hold 120? ",
                                   images=[("chart.png", "image/png", b"\x89PNG")], now=NOW)
        same = chat_store.save_turn(self.path, cid, role="assistant", text="Probably.", model="gemini-x", now=NOW)
        self.assertEqual(cid, same)
        head, messages = chat_store.load(self.path, cid)
        self.assertEqual(head["title"], "Does NVDA hold 120?")
        self.assertEqual(head["model"], "gemini-x")
        self.assertEqual(messages[0]["images"], [("chart.png", "image/png", b"\x89PNG")])
        self.assertEqual([m["text"] for m in messages], ["  Does   NVDA hold 120? ", "Probably."])
        self.assertEqual(chat_store.load(self.path, "missing"), (None, []))

    def test_chats_expire_after_the_retention_period_since_last_message(self):
        old = chat_store.save_turn(self.path, None, role="user", text="old", now=NOW - timedelta(days=31))
        kept = chat_store.save_turn(self.path, None, role="user", text="kept", now=NOW - timedelta(days=40))
        chat_store.save_turn(self.path, kept, role="assistant", text="recent reply", now=NOW - timedelta(days=2))
        self.assertEqual(chat_store.purge(self.path, days=30, now=NOW), 1)
        self.assertIsNone(chat_store.load(self.path, old)[0])
        self.assertIsNotNone(chat_store.load(self.path, kept)[0])

    def test_retention_is_configurable(self):
        with patch.object(chat_store.settings, "section", return_value={"retention_days": 7}):
            self.assertEqual(chat_store.retention_days(), 7)
        with patch.object(chat_store.settings, "section", side_effect=KeyError("chat")):
            self.assertEqual(chat_store.retention_days(), 30)

    def test_search_matches_titles_and_message_text(self):
        first = chat_store.save_turn(self.path, None, role="user", text="SPY outlook")
        chat_store.save_turn(self.path, first, role="assistant", text="Watch TSLA earnings")
        chat_store.save_turn(self.path, None, role="user", text="Gold miners")
        self.assertEqual(len(chat_store.conversations(self.path)), 2)
        self.assertEqual([c["id"] for c in chat_store.conversations(self.path, "tsla")], [first])
        self.assertEqual(chat_store.conversations(self.path, "nothing"), [])


class ChatHistoryPageTests(unittest.TestCase):
    def test_list_links_to_each_chat_and_a_link_opens_it(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "chat.db"
            cid = chat_store.save_turn(path, None, role="user", text="What about AMD?")
            chat_store.save_turn(path, cid, role="assistant", text="AMD looks **extended**.", model="gemini-x")
            # Open the page through app.py, as the app does, so page links resolve.
            with patch.dict(os.environ, {"DB_PATH": str(path)}):
                at = AppTest.from_file(str(ROOT / "app.py")).run(timeout=30)
                at.switch_page(chat_store.PAGE_FILE).run(timeout=30)
                self.assertEqual(len(at.exception), 0, at.exception)
                links = [(link.proto.label, link.proto.query_string) for link in at.get("page_link")]
                self.assertIn(("💬 What about AMD?", f"id={cid}"), links)

                at.query_params["id"] = cid
                at.run(timeout=30)
                self.assertEqual(len(at.exception), 0, at.exception)
                self.assertEqual(at.subheader[0].value, "What about AMD?")
                self.assertEqual(len(at.chat_message), 2)
                self.assertTrue(any("extended" in m.value for m in at.chat_message[1].markdown))

                at.query_params["id"] = "gone"
                at.run(timeout=30)
                self.assertTrue(any("No saved chat" in w.value for w in at.warning))


if __name__ == "__main__":
    unittest.main()
