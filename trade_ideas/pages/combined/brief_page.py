"""Market brief: the app's main page. Ideas from your Stocktwits watchlist and trending list, checked
against your own calls, prices and earnings dates (see trade_ideas/combined/market_brief.py)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from trade_ideas.combined import market_brief
from trade_ideas.core import analytics
from trade_ideas.core import medallion
from trade_ideas.core import settings

STANCES = {"long": ("🟢", "Long"), "short": ("🔴", "Short"), "event": ("📅", "Event"),
           "avoid": ("⛔", "Avoid"), "watch": ("👀", "Watch")}
CONFIDENCE = {"high": "●●●", "medium": "●●○", "low": "●○○"}
FLASH = "brief_flash"


def _when(stamp: str | None) -> str:
    if not stamp:
        return ""
    zone = analytics._zone(settings.display_timezone())
    return datetime.fromisoformat(stamp.replace("Z", "+00:00")).astimezone(zone).strftime("%a %b %d %I:%M %p")


def _pct(value: float | None) -> str:
    return "—" if value is None else f"{value:+.1f}%"


def _calls(side: dict | None) -> str:
    return f"{side['bullish']}↑ {side['bearish']}↓" if side else "—"


def data_strip(row: dict | None) -> str:
    """One line of the numbers behind an idea, from the brief's snapshot."""
    if not row:
        return ""
    parts = []
    if price := row.get("price"):
        parts.append(f"${price['close']:,.2f} · 1d {_pct(price['chg_1d_pct'])} · 5d {_pct(price['chg_5d_pct'])} · "
                     f"vs 50d {_pct(price['vs_50d_pct'])} · from high {_pct(price['from_52w_high_pct'])}")
    if sentiment := row.get("stocktwits_sentiment"):
        label = str(sentiment.get("label") or "").replace("_", " ").lower()
        parts.append(f"Stocktwits {sentiment.get('score')} ({label})")
    calls = row.get("your_calls") or {}
    named = {"x": "X", "stocktwits": "feed", "youtube": "YouTube"}
    if calls:
        parts.append(" · ".join(f"{named.get(source, source)} {_calls(side)}" for source, side in calls.items()))
    if row.get("earnings"):
        parts.append(f"earnings {row['earnings']}")
    if level := row.get("gamma"):
        parts.append(f"gamma {level['regime']} (flip {level['flip'] or '—'}, call wall {level['call_wall'] or '—'}, "
                     f"put wall {level['put_wall'] or '—'})")
    return " · ".join(parts)


def idea_card(idea: dict, row: dict | None) -> None:
    icon, label = STANCES.get(idea["stance"], ("•", idea["stance"].title()))
    with st.container(border=True):
        top, right = st.columns([5, 1])
        top.markdown(f"#### {icon} {label} · [{idea['symbol']}](https://stocktwits.com/symbol/{idea['symbol']})")
        right.markdown(f"<div style='text-align:right' title='confidence: {idea['confidence']}'>"
                       f"{CONFIDENCE.get(idea['confidence'], '')}<br><small>{idea['confidence']}</small></div>",
                       unsafe_allow_html=True)
        st.markdown(f"**{idea['headline']}**")
        st.markdown(f"**Signal.** {idea['signal']}")
        st.markdown(f"**Caution.** {idea['caution']}")
        st.markdown(f"**Plan.** {idea['plan']}")
        if strip := data_strip(row):
            st.caption(strip)


def refresh_button(path: Path, slot) -> None:
    if slot.button("🔄 Refresh now", type="primary", key="brief_refresh", width="stretch",
                   help="Fetch Stocktwits trending, your watchlist and sentiment, then have Gemini write a new "
                        "brief (about a minute)."):
        with st.spinner("Reading Stocktwits and your data, then writing the brief…"):
            try:
                market_brief.make(path, trigger="manual")
                st.session_state[FLASH] = ("success", "New brief written.")
            except Exception as error:  # noqa: BLE001 - shown on the page
                st.session_state[FLASH] = ("error", f"Couldn't write a brief: {error}")
        st.rerun()


def tables(snapshot: dict) -> None:
    rows = {r["symbol"]: r for r in snapshot.get("candidates", [])}
    with st.expander(f"🔥 Trending on Stocktwits ({len(snapshot.get('trending', []))})"):
        trending = pd.DataFrame(snapshot.get("trending", []))
        if trending.empty:
            st.caption("Not available for this brief.")
        else:
            trending["sentiment"] = trending["symbol"].map(
                lambda s: (rows.get(s, {}).get("stocktwits_sentiment") or {}).get("score"))
            st.dataframe(trending, hide_index=True, width="stretch", column_config={
                "change_pct": st.column_config.NumberColumn("change", format="%+.2f%%"),
                "price": st.column_config.NumberColumn(format="$%.2f"),
                "sentiment": st.column_config.NumberColumn("Stocktwits score"),
            })
    watchlist = snapshot.get("watchlist") or "watchlist"
    with st.expander(f"👀 What your {watchlist} is talking about ({snapshot.get('watchlist_messages', 0)} messages)"):
        mentions = pd.DataFrame(snapshot.get("mentions", []))
        if mentions.empty:
            st.caption("Not available for this brief.")
        else:
            st.dataframe(mentions, hide_index=True, width="stretch")
    with st.expander(f"🧾 Every candidate and its numbers ({len(rows)})"):
        flat = [{"symbol": s, "summary": data_strip(r)} for s, r in rows.items()]
        st.dataframe(pd.DataFrame(flat), hide_index=True, width="stretch")


def main() -> None:
    st.title("🗞️ Market brief")
    path = settings.database_path()
    cfg = settings.brief()
    head, slot = st.columns([4, 1], vertical_alignment="bottom")
    refresh_button(path, slot)
    if note := st.session_state.pop(FLASH, None):
        getattr(st, note[0])(note[1])

    past = market_brief.history(path)
    choices = [b for b in past if b["status"] == "ok"]
    if not choices:
        head.caption("Trade ideas from your Stocktwits watchlist and trending list, checked against your own "
                     "X, Stocktwits and YouTube calls, prices and earnings dates.")
        failed = next((b for b in past if b["status"] == "error"), None)
        st.info("No brief yet. Click **🔄 Refresh now**, or wait for the pipeline to write one."
                + (f"\n\nLast attempt failed: {failed['error']}" if failed else ""))
        return
    labels = {b["id"]: f"{_when(b['at'])} ({b['trigger']})" for b in choices}
    chosen = head.selectbox("Brief", list(labels), format_func=labels.get, key="brief_pick",
                            label_visibility="collapsed")
    brief = market_brief.load(path, chosen)
    if brief is None or not brief["brief"]:
        st.warning("That brief couldn't be read.")
        return
    snapshot = brief["snapshot"] or {}
    wait = market_brief.minutes_until_due(path, market_open=medallion.market_open())
    newest_failed = past[0] if past and past[0]["status"] == "error" else None
    st.caption(f"Written {_when(brief['at'])} by {brief['model']} · "
               + (f"next automatic brief in about {wait:.0f} min" if cfg["enabled"] else "automatic briefs are off")
               + " (when the pipeline runs) · ideas to research, not trade instructions.")
    if newest_failed:
        st.warning(f"The latest attempt ({_when(newest_failed['at'])}) failed: {newest_failed['error']}")
    for note in snapshot.get("notes", []):
        st.warning(note)

    st.markdown(f"> {brief['brief']['backdrop']}")
    rows = {r["symbol"]: r for r in snapshot.get("candidates", [])}
    ideas = brief["brief"].get("ideas", [])
    columns = st.columns(2)
    for index, idea in enumerate(ideas):
        with columns[index % 2]:
            idea_card(idea, rows.get(idea["symbol"]))
    tables(snapshot)


main()
