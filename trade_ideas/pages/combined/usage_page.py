"""Combined > App usage: which pages and controls you use, and your keep / learn / drop decision for each."""

from __future__ import annotations

from datetime import datetime

import pandas as pd
import streamlit as st

from trade_ideas.core import analytics
from trade_ideas.core import settings
from trade_ideas.core import usage

CHOICES = ["", *usage.DECISIONS]
LABELS = {"": "—", "keep": "✅ keep", "learn": "🎓 learn", "drop": "🗑️ drop (hide from sidebar)"}


def _when(stamp: str | None) -> str:
    if not stamp:
        return "never"
    zone = analytics._zone(settings.display_timezone())
    return datetime.fromisoformat(stamp).astimezone(zone).strftime("%b %d %I:%M %p")


def _link(row: dict) -> None:
    script = row.get("script")
    if script:
        st.page_link(script, label=f"{row['section']} › {row['title']}")
    else:
        st.markdown(f"**{row['section']} › {row['title']}**")


def main() -> None:
    if not st.session_state.get("_app_shell"):
        st.set_page_config(page_title="App usage", page_icon="📊", layout="wide")
    st.title("📊 App usage")
    st.caption(
        "Which pages and controls you actually use, counted on this PC only (page names, control names and times; "
        "never what a page shows or what you type). Use it to decide each page: **keep** it, **learn** it (open it "
        "and ask the 🤖 Assistant *\"How do I use this page?\"*), or **drop** it (hidden from the sidebar; bring it "
        "back here any time). Turn tracking off with `[usage] enabled = false` in config.toml."
    )
    if not usage.enabled():
        st.info("Usage tracking is off (`[usage] enabled = false`).")
    path = settings.database_path()
    catalog = st.session_state.get("_page_catalog") or []
    days = st.slider("Window (days)", 7, 90, int(settings.usage()["window_days"]), key="usage_days")
    rows = usage.summary(path, catalog, days=days)
    for row in rows:
        row["script"] = next((c.get("script") for c in catalog if c["page"] == row["page"]), None)
    if not rows:
        st.info("No pages yet: open the app through its main window so the page list is known.")
        return

    used = sum(1 for r in rows if r["visits"])
    a, b, c, d = st.columns(4)
    a.metric("Pages", len(rows))
    b.metric(f"Used in {days} days", used)
    c.metric("Never opened", len(rows) - used)
    d.metric("Decided", sum(1 for r in rows if r["decision"]))
    if all(r["suggestion"].startswith("⏳") for r in rows):
        st.info("Tracking just started: suggestions appear after about a week of normal use. "
                "Until then the counts below show what you've opened so far.")

    st.markdown("#### Your pages")
    frame = pd.DataFrame([{
        "Section": r["section"], "Page": r["title"], "Visits": r["visits"], "Days used": r["days_used"],
        "Actions": r["actions"], "Questions": r["questions"], "Last used": _when(r["last_used"]),
        "Most used controls": r["top_controls"], "Suggestion": r["suggestion"], "Your decision": r["decision"],
    } for r in rows])
    edited = st.data_editor(
        frame, hide_index=True, width="stretch", key="usage_table",
        disabled=[col for col in frame.columns if col != "Your decision"],
        column_config={
            "Your decision": st.column_config.SelectboxColumn("Your decision", options=CHOICES, width="small",
                                                              help="keep, learn, or drop (hides it from the sidebar)"),
            "Visits": st.column_config.NumberColumn(help="times you opened the page"),
            "Days used": st.column_config.NumberColumn(help="different days you opened it"),
            "Actions": st.column_config.NumberColumn(help="buttons, filters and boxes you used on it"),
            "Questions": st.column_config.NumberColumn(help="questions you asked its 🤖 Assistant"),
        },
    )
    changed = False
    for row, choice in zip(rows, edited["Your decision"].fillna("")):
        if (choice or "") != (row["decision"] or ""):
            usage.decide(path, row["page"], choice or None)
            changed = True
    if changed:
        st.rerun()

    learn = [r for r in rows if r["decision"] == "learn" or (not r["decision"] and r["suggestion"].startswith("🎓"))]
    if learn:
        st.markdown("#### 🎓 To learn")
        st.caption("Open each one, click **🤖 Assistant** in the sidebar and ask *\"How do I use this page, and what "
                   "is it good for?\"*. The assistant sees what the page shows and how it's built.")
        for row in learn:
            _link(row)
    dropped = [r for r in rows if r["decision"] == "drop"]
    if dropped:
        st.markdown("#### 🗑️ Hidden from the sidebar")
        st.caption("Still here if you need them; set the decision back to keep or — to show them again.")
        for row in dropped:
            _link(row)


main()
