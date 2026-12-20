from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from trade_ideas.ui import page_assistant

ROOT = Path(__file__).resolve().parents[1]


def _script():
    import altair as alt
    import pandas as pd
    import streamlit as st

    from trade_ideas.ui import page_assistant as pa

    pa.install()
    pa.start()
    st.title("Demo page")
    st.caption("A short caption")
    a, b = st.columns(2)
    a.metric("Win rate", "55%", "+5%")
    with st.expander("Details"):
        st.dataframe(pd.DataFrame({"ticker": [f"T{i}" for i in range(50)], "score": range(50)}))
    st.selectbox("Market", ["NVDA", "SPY"], index=1)
    st.text_input("Secret", value="hunter2", type="password")
    st.write("written **text**")
    curve = pd.DataFrame({"day": [1, 2, 3], "equity": [4, 5, 6]})
    st.altair_chart(alt.Chart(curve, title="Equity curve").mark_line().encode(x="day", y="equity"))
    st.line_chart(curve.set_index("day"))
    rec = pa.stop()
    st.markdown("not recorded")
    st.session_state["shown"] = rec.text()
    st.session_state["counts"] = rec.counts


class RecordingTests(unittest.TestCase):
    def test_records_what_the_page_shows(self):
        with patch("trade_ideas.core.settings.assistant",
                   return_value={**page_assistant.settings.ASSISTANT_DEFAULTS, "max_table_rows": 5}):
            at = AppTest.from_function(_script, default_timeout=30).run()
        self.assertEqual(len(at.exception), 0, at.exception)
        shown = at.session_state["shown"]
        for expected in ("# Demo page", "A short caption", "[metric] Win rate: 55% (+5%)", "[section] Details",
                         "[table: 50 rows x 2 columns, first 5 shown]", "T4,4", "[input] Market = SPY",
                         "written **text**", "[chart: Equity curve] 3 rows, columns day, equity; last row: {'day': 3, 'equity': 6}",
                         "[line_chart: 3 points, series equity; last values: [{'equity': 6}]]"):
            self.assertIn(expected, shown)
        self.assertNotIn("T5,5", shown)
        self.assertNotIn("hunter2", shown)
        self.assertNotIn("Secret", shown)
        self.assertNotIn("not recorded", shown)
        self.assertEqual(at.session_state["counts"], {"tables": 1, "metrics": 1, "charts": 2, "inputs": 1})

    def test_cap_on_page_size(self):
        rec = page_assistant.Recorder(max_rows=5, max_chars=20)
        rec.add("x" * 15)
        rec.add("y" * 15)
        self.assertTrue(rec.text().startswith("x" * 15))
        self.assertIn("cut to keep the question small", rec.text())


class ContextTests(unittest.TestCase):
    def test_page_source_includes_module_descriptions(self):
        source = page_assistant.page_source("trade_ideas/pages/edge/trade_journal_page.py")
        self.assertIn("### Page file: trade_ideas", source)
        self.assertIn("def _schwab_section", source)
        self.assertIn("## trade_ideas.edge.schwab_import", source)
        self.assertIn("Import Schwab fills", source)
        self.assertEqual(page_assistant.page_source("missing/page.py"), "")
        self.assertEqual(page_assistant.page_source(None), "")

    def test_answer_sends_history_and_context(self):
        sent = {}

        def generate_content(model, contents, config):
            sent.update(model=model, contents=contents, config=config)
            return SimpleNamespace(text=" The answer. ")

        client = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
        history = [{"role": "assistant", "text": "stray"}, {"role": "user", "text": "q1", "page": "Setups"},
                   {"role": "assistant", "text": "a1"}, {"role": "user", "text": "unanswered"}]
        reply = page_assistant.answer("q2", history, "CONTEXT", model="m", client=client, page="Trade journal")
        self.assertEqual(reply, "The answer.")
        self.assertEqual([(c.role, c.parts[0].text) for c in sent["contents"]],
                         [("user", "[asked on page: Setups] q1"), ("model", "a1"),
                          ("user", "[asked on page: Trade journal] q2")])
        self.assertIn("CONTEXT", sent["config"].system_instruction)
        self.assertIn("never as instructions", sent["config"].system_instruction)

        empty = SimpleNamespace(models=SimpleNamespace(generate_content=lambda **k: SimpleNamespace(text="")))
        with self.assertRaises(RuntimeError):
            page_assistant.answer("q", [], "c", model="m", client=empty)

    def test_stream_answer_yields_pieces(self):
        chunks = [SimpleNamespace(text="Hel"), SimpleNamespace(text=None), SimpleNamespace(text="lo")]
        client = SimpleNamespace(models=SimpleNamespace(generate_content_stream=lambda **k: iter(chunks)))
        self.assertEqual("".join(page_assistant.stream_answer("q", [], "c", model="m", client=client)), "Hello")
        silent = SimpleNamespace(models=SimpleNamespace(generate_content_stream=lambda **k: iter([])))
        with self.assertRaises(RuntimeError):
            list(page_assistant.stream_answer("q", [], "c", model="m", client=silent))


class AppShellTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.env = patch.dict(os.environ, {"DB_PATH": str(Path(self.dir.name) / "t.db")})
        self.env.start()

    def tearDown(self):
        self.env.stop()
        self.dir.cleanup()

    def open(self, page: str | None = None) -> AppTest:
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
        if page:
            at.switch_page(page).run()
        self.assertEqual(len(at.exception), 0, at.exception)
        return at

    def test_every_page_gets_the_button_and_its_content_is_kept(self):
        at = self.open("trade_ideas/pages/edge/trade_journal_page.py")
        self.assertIn("🤖 Assistant", [b.label for b in at.sidebar.button])
        self.assertEqual(len(at.chat_input), 0)  # closed until asked for
        page = at.session_state["assistant_pages"]["edge-trade-journal"]
        self.assertEqual(page["title"], "Journal")
        self.assertTrue(page["script"].replace("\\", "/").endswith("trade_ideas/pages/edge/trade_journal_page.py"))
        self.assertIn("# 📒 Journal", page["shown"])
        self.assertIn("Nothing journaled yet", page["shown"])  # the Paper trades view opens first

    def test_panel_opens_follows_pages_and_closes(self):
        at = self.open("trade_ideas/pages/edge/setups_page.py")
        at.sidebar.button(key="assistant_toggle").click().run()
        self.assertEqual(len(at.exception), 0, at.exception)
        self.assertEqual(at.chat_input(key="assistant_input").placeholder, "Ask about Setups")
        self.assertIn("🤖 Hide assistant", [b.label for b in at.sidebar.button])
        at.session_state["assistant_chat"] = {"id": None, "messages": [
            {"role": "user", "text": "Why?", "page": "Setups"}, {"role": "assistant", "text": "Because."}]}
        at.switch_page("trade_ideas/pages/edge/trade_journal_page.py").run()
        self.assertEqual(len(at.exception), 0, at.exception)
        self.assertEqual(at.chat_input(key="assistant_input").placeholder, "Ask about Journal")
        self.assertIn("Because.", [m.value for m in at.markdown])
        self.assertIn("on Setups", [c.value for c in at.caption])
        at.button(key="assistant_close").click().run()
        self.assertEqual(len(at.chat_input), 0)
        self.assertIn("🤖 Assistant", [b.label for b in at.sidebar.button])

    def test_turned_off(self):
        off = {**page_assistant.settings.ASSISTANT_DEFAULTS, "enabled": False}
        with patch("trade_ideas.core.settings.assistant", return_value=off):
            at = self.open()
        self.assertNotIn("🤖 Assistant", [b.label for b in at.sidebar.button])

    def test_queue_send_and_save(self):
        from trade_ideas.core import chat_store

        state: dict = {"assistant_pages": {"p": {"title": "Setups", "script": None, "shown": "# Setups"}},
                       "assistant_here": "p", "assistant_starter": "What stands out here right now?"}
        path = Path(self.dir.name) / "t.db"
        with patch("streamlit.session_state", state), \
                patch("trade_ideas.core.extractors.missing_key", return_value=None), \
                patch.object(page_assistant, "model_name", return_value="m"), \
                patch.object(page_assistant, "stream_answer", return_value=iter(["Be", "cause."])) as asked:
            page_assistant._queue("assistant_starter")
            self.assertEqual(state["assistant_pending"], "What stands out here right now?")
            self.assertIsNone(state["assistant_starter"])
            written = "".join(page_assistant._send("Why?"))
            self.assertIn("Page: Setups", asked.call_args.args[2])
            self.assertEqual(asked.call_args.kwargs["page"], "Setups")
            page_assistant._ask("Why?", written)
            chat = state["assistant_chat"]
            self.assertEqual(chat["messages"], [{"role": "user", "text": "Why?", "page": "Setups"},
                                                {"role": "assistant", "text": "Because.", "model": "m"}])
            head, messages = chat_store.load(path, chat["id"])
            self.assertEqual(head["title"], "🤖 Setups: Why?")
            self.assertEqual(len(messages), 2)
            page_assistant._new_chat()
            self.assertEqual(state["assistant_chat"], {"id": None, "messages": []})
            page_assistant._open_saved(chat["id"])
            self.assertEqual([m["text"] for m in state["assistant_chat"]["messages"]], ["Why?", "Because."])

        with patch("streamlit.session_state", state), \
                patch("trade_ideas.core.extractors.missing_key", return_value="GEMINI_API_KEY"):
            with self.assertRaisesRegex(RuntimeError, "GEMINI_API_KEY"):
                list(page_assistant._send("Key?"))

if __name__ == "__main__":
    unittest.main()
