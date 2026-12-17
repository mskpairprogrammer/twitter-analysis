"""Market brief: the app's main page. Ideas from your Stocktwits watchlist and trending list, checked
against your own calls, prices and earnings dates (see trade_ideas/combined/market_brief.py), and a summary
of what the accounts you follow on X and Stocktwits are saying (trade_ideas/combined/feed_digest.py)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from trade_ideas.ui import bg_ui
from trade_ideas.combined import feed_digest
from trade_ideas.combined import market_brief
from trade_ideas.core import analytics
from trade_ideas.core import medallion
from trade_ideas.core import settings

STANCES = {"long": ("🟢", "Long"), "short": ("🔴", "Short"), "event": ("📅", "Event"),
           "avoid": ("⛔", "Avoid"), "watch": ("👀", "Watch")}
CONFIDENCE = {"high": "●●●", "medium": "●●○", "low": "●○○"}
FLASH = "brief_flash"
LEANS = {"bullish": "🟢", "bearish": "🔴", "mixed": "🟡", "neutral": "⚪"}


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
                        "brief (about a minute).", disabled=bg_ui.running(path, "market_brief")):
        bg_ui.start(path, "market_brief")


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


def window_text(row: dict) -> str:
    """"Wed Dec 16 08:00 AM to Thu Dec 17 08:00 AM (24 h)" for a saved feed summary."""
    if not row.get("window_start") or not row.get("window_end"):
        return ""
    start, end = _when(row["window_start"]), _when(row["window_end"])
    hours = (datetime.fromisoformat(row["window_end"]) - datetime.fromisoformat(row["window_start"])).total_seconds() / 3600
    return f"{start} to {end} ({hours:.0f} h)"


def _md(text: str) -> str:
    """Model text shown as markdown: a $ would start LaTeX ("$600 to $650") and _ / * would turn on italics."""
    return str(text or "").replace("\\", "\\\\").replace("$", "\\$").replace("_", "\\_").replace("*", "\\*")


def point_line(point: dict) -> str:
    """"**@a, @b** (X): what they said" with each handle linked to its profile."""
    def link(handle: str) -> str:
        name = handle.lstrip("@")
        site = "https://stocktwits.com/" if point.get("source") == "Stocktwits" else "https://x.com/"
        return f"[{_md(handle)}]({site}{name})" if point.get("source") in ("X", "Stocktwits") else _md(handle)
    return f"{', '.join(link(a) for a in point['authors'])} ({point['source']}): {_md(point['text'])}"


def digest_section(path: Path) -> None:
    """🗣️ What your feeds are saying: the saved feed summary (no Gemini call on page load)."""
    if not settings.digest()["enabled"]:
        return
    st.divider()
    head, slot = st.columns([4, 1], vertical_alignment="bottom")
    head.subheader("🗣️ What your feeds are saying")
    if slot.button("🔄 Refresh summary", key="digest_refresh", width="stretch",
                   help="Summarize the X and Stocktwits posts already saved from the accounts you follow (one Gemini "
                        "call; none when no new posts came in).", disabled=bg_ui.running(path, "feed_digest")):
        bg_ui.start(path, "feed_digest")
    bg_ui.show(path, "feed_digest", "Summarizing your X and Stocktwits feeds…")
    row = feed_digest.latest(path)
    failed = feed_digest.latest(path, ok_only=False)
    if failed and failed["status"] == "error" and (row is None or failed["id"] > row["id"]):
        st.warning(f"The latest summary attempt ({_when(failed['at'])}) failed: {failed['error']}")
    if row is None:
        st.info("No feed summary yet. Click **🔄 Refresh summary**, or wait for the pipeline to write one.")
        return
    body = row["digest"] or {}
    posts = int(row["x_posts"] or 0) + int(row["st_posts"] or 0)
    st.caption(f"Posts from {window_text(row)}: {row['x_posts'] or 0} on X, {row['st_posts'] or 0} on Stocktwits · "
               f"written {_when(row['at'])}" + (f" by {row['model']}" if row["model"] else "")
               + (f" · checked for new posts {_when(row['checked_at'])}" if row["checked_at"] != row["at"] else ""))
    if not posts or not body.get("groups"):
        st.info("No posts naming a market from the accounts you follow in that window.")
        return
    if body.get("mood"):
        st.markdown(f"**Mood.** {_md(body['mood'])}")
    for group in body["groups"]:
        lean = LEANS.get(group["lean"], "•")
        tickers = " / ".join(f"[{t}](https://stocktwits.com/symbol/{t})" for t in group["tickers"]) or "Market"
        count = int(group.get("posts") or 0)
        st.markdown(f"**{lean} {tickers}** · {group['lean']} · {count} post{'' if count == 1 else 's'}\n"
                    + "\n".join(f"- {point_line(p)}" for p in group["points"]))
    st.caption("These are the posters' own views, not advice. Read the posts on the X and Stocktwits Feed pages "
               "before acting on any of them.")


def brief_section(path: Path, head) -> dict | None:
    """The newest (or chosen) Market brief: backdrop and idea cards. Returns its snapshot, or None."""
    cfg = settings.brief()
    past = market_brief.history(path)
    choices = [b for b in past if b["status"] == "ok"]
    if not choices:
        head.caption("Trade ideas from your Stocktwits watchlist and trending list, checked against your own "
                     "X, Stocktwits and YouTube calls, prices and earnings dates.")
        failed = next((b for b in past if b["status"] == "error"), None)
        st.info("No brief yet. Click **🔄 Refresh now**, or wait for the pipeline to write one."
                + (f"\n\nLast attempt failed: {failed['error']}" if failed else ""))
        return None
    labels = {b["id"]: f"{_when(b['at'])} ({b['trigger']})" for b in choices}
    chosen = head.selectbox("Brief", list(labels), format_func=labels.get, key="brief_pick",
                            label_visibility="collapsed")
    brief = market_brief.load(path, chosen)
    if brief is None or not brief["brief"]:
        st.warning("That brief couldn't be read.")
        return None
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
    return snapshot


def main() -> None:
    st.title("🗞️ Market brief")
    path = settings.database_path()
    head, slot = st.columns([4, 1], vertical_alignment="bottom")
    refresh_button(path, slot)
    if note := st.session_state.pop(FLASH, None):
        getattr(st, note[0])(note[1])
    bg_ui.show(path, "market_brief", "Reading Stocktwits and your data, then writing the brief…")

    snapshot = brief_section(path, head)
    digest_section(path)
    if snapshot is not None:
        tables(snapshot)


main()
