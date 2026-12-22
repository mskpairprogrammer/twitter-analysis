"""Market brief: the app's main page. Ideas from your Stocktwits watchlist and trending list, checked
against your own calls, prices and earnings dates (see trade_ideas/combined/market_brief.py), the market
regime and how your calls did in it (trade_ideas/edge/regime.py), and a summary of what the accounts you
follow on X and Stocktwits are saying (trade_ideas/combined/feed_digest.py)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from trade_ideas.ui import bg_ui
from trade_ideas.combined import feed_digest
from trade_ideas.combined import market_brief
from trade_ideas.core import analytics
from trade_ideas.core import market_data
from trade_ideas.core import medallion
from trade_ideas.core import settings
from trade_ideas.core import tradingview
from trade_ideas.edge import fractal
from trade_ideas.edge import regime

STANCES = {"long": ("🟢", "Long"), "short": ("🔴", "Short"), "event": ("📅", "Event"),
           "avoid": ("⛔", "Avoid"), "watch": ("👀", "Watch")}
CONFIDENCE = {"high": "●●●", "medium": "●●○", "low": "●○○"}
FLASH = "brief_flash"
FOLLOW = "brief_follow_new"  # set by 🔄 Refresh now: show the brief it writes, whatever brief is picked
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


def mood_text(mood: dict | None) -> str:
    """"mood 72 ↑15 in 5d · 74% bull / 26% bear" from a candidate's `mood` (empty when unknown)."""
    if not mood or mood.get("score") is None:
        return ""
    text = f"mood {mood['score']}"
    if (change := mood.get("change")) is not None:
        arrow = "↑" if change > 0 else "↓" if change < 0 else "→"
        text += f" {arrow}{abs(change)} in {mood.get('days', 5)}d"
    if (bull := mood.get("bullish_pct")) is not None:
        text += f" · {bull}% bull / {100 - bull}% bear"
    return text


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
        moved = mood_text(row.get("mood"))
        parts.append(f"Stocktwits {moved}" if moved else f"Stocktwits {sentiment.get('score')} ({label})")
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


@st.cache_data(ttl=300, show_spinner=False)
def _regime_view(db_path: str, version: tuple, today: str) -> dict:
    del version
    return market_brief.regime_view(Path(db_path), today)


def market_section(path: Path, backdrop: str | None = None) -> dict[str, str]:
    """🌡️ Market: today's state, any muted side and the brief's backdrop in one box; how your calls did in each
    state and the index's look-alikes folded into one expander below it.

    Returns ``{side: reason}`` for the muted sides, so the idea cards can say so."""
    from trade_ideas.pages.edge import _common

    st.subheader("🌡️ Market")
    try:
        view = _regime_view(str(path), _common.bars_version(path), datetime.now(medallion.market_tz()).date().isoformat())
    except Exception as error:  # noqa: BLE001 - the regime is context and must never break the page
        st.caption(f"Market regime unavailable ({error}).")
        if backdrop:
            st.markdown(f"> {backdrop}")
        return {}
    current, stats, muted = view["regime"], view["stats"], view["muted"]
    with st.container(border=True):
        left, right = st.columns([1, 4], vertical_alignment="center")
        left.metric("Market", regime.STATE_LABELS.get(current.state, current.state),
                    help="Calm: index in an up trend, VIX not stressed, 10-year yield steady. Stressed: VIX stressed "
                         "or spiking, or a down trend while the yield jumps. Choppy: anything in between.")
        right.caption(current.summary())
        for side, reason in muted.items():
            right.warning(f"🔇 **{side.title()}s muted** in this {current.state} market: {reason}.")
        if backdrop:
            st.markdown(f"> {backdrop}")
    scored = stats[stats["n"] > 0] if not stats.empty else stats
    with st.expander("More on the market: how your calls did in each state, and look-alikes of the index"):
        by_state, alike = st.tabs([f"How your calls did ({view['horizon']}-day {view['basis'] or 'returns'})",
                                   "📜 Look-alikes"])
        with alike:
            market_lookalike_section(path)
        with by_state:
            if not muted and current.state in regime.STATES:
                st.caption(f"No side is muted: neither longs nor shorts have lost money clearly enough in "
                           f"{current.state} markets so far.")
            if scored.empty:
                st.caption("No scored calls tagged with a market state yet: the index, VIX and 10-year yield need price "
                           "history from before your calls (🔄 Refresh all in the sidebar loads it).")
            else:
                st.caption("Each call is tagged with the state at the close before it was posted. Today's state is "
                           f"**{current.state}**. A side is muted when it has at least "
                           f"{int(settings.regime()['mute_min_calls'])} calls in that state averaging at least "
                           f"{float(settings.regime()['mute_min_se']):g} standard error below zero.")
                st.dataframe(scored.assign(hit_rate=scored["hit_rate"].astype(float) * 100), hide_index=True,
                             width="stretch", column_config={
                                 "n": st.column_config.NumberColumn("calls"),
                                 "hit_rate": st.column_config.ProgressColumn("hit rate", min_value=0.0, max_value=100.0,
                                                                             format="%.0f%%"),
                                 "avg_return_pct": st.column_config.NumberColumn("avg %", format="%+.2f"),
                                 "se_pct": st.column_config.NumberColumn("std error", format="%.2f"),
                             })
                signals = view["signals"]
                if not signals.empty:
                    st.markdown("**Each Signal lab signal, by market state** (average return per call)")
                    keep = ["feature", "bucket"] + [c for s in regime.STATES for c in (f"{s}_n", f"{s}_avg_return_pct")]
                    st.dataframe(signals[keep], hide_index=True, width="stretch", column_config={
                        **{f"{s}_n": st.column_config.NumberColumn(f"{s} calls") for s in regime.STATES},
                        **{f"{s}_avg_return_pct": st.column_config.NumberColumn(f"{s} avg %", format="%+.2f")
                           for s in regime.STATES},
                    })
    return muted


@st.cache_data(ttl=300, show_spinner=False)
def _market_lookalikes(db_path: str, symbol: str, version: tuple) -> tuple[pd.DataFrame, int, str]:
    """(matches, sessions of history, first day) for the index's recent shape against its own past."""
    del version
    closes = market_data.load_long(Path(db_path), symbol)
    first = str(closes["bar_date"].iloc[0]) if not closes.empty else ""
    return fractal.market_lookalikes(closes), len(closes), first


def market_lookalike_section(path: Path) -> None:
    """📜 Market look-alikes: earlier stretches when the index's last sessions had the same shape, and what followed."""
    from trade_ideas.pages.edge import _common

    c = fractal.config()
    symbol, window = str(c["market_symbol"]).upper(), int(c["market_window"])
    try:
        matches, sessions, first = _market_lookalikes(str(path), symbol, _common.bars_version(path) + (
            st.session_state.get("brief_long_history", 0),))
    except Exception as error:  # noqa: BLE001 - context must never break the page
        st.caption(f"Market look-alikes unavailable ({error}).")
        return
    st.markdown(f"**When {symbol}'s last {window} sessions looked like this**")
    st.caption(
        f"{symbol}'s last {window} closes as a shape (the pattern of ups and downs, at any size) against every "
        f"earlier {window}-session stretch of its own history, best {int(c['market_matches'])} shown, none "
        "overlapping. What followed each one is what happened then, not a forecast: a handful of matches is a "
        "spread of stories, and each comes from a different market."
    )
    left, right = st.columns([3, 1], vertical_alignment="center")
    years = sessions / 252
    left.caption(f"History searched: {sessions:,} sessions (about {years:.0f} years, since {first})."
                 if sessions else f"No {symbol} history saved yet.")
    if right.button(f"📚 Load all {symbol} history", key="brief_long_history_btn", width="stretch",
                    help=f"Downloads {symbol}'s whole daily history once (refreshed at most weekly) so the "
                         "search can reach back decades. The usual one-year cache isn't changed."):
        result = market_data.refresh_long(path, symbol, max_age_days=float(c["long_history_days"]))
        if result["error"]:
            st.session_state[FLASH] = ("warning", f"Couldn't load {symbol}'s history: {result['error']}")
        st.session_state["brief_long_history"] = st.session_state.get("brief_long_history", 0) + 1
        st.rerun()
    if matches.empty:
        st.caption(f"Not enough history for a match yet: it needs at least {2 * window + max(c['market_horizons'])} "
                   "sessions. Load the full history above.")
        return
    horizons = [int(h) for h in c["market_horizons"]]
    parts = []
    for h in horizons:
        values = matches[f"ret_{h}d"].dropna().astype(float)
        if len(values):
            parts.append(f"{h} sessions later: median {values.median():+.1f}%, {int((values > 0).sum())}/{len(values)} up")
    st.markdown("**After the closest matches:** " + "; ".join(parts) + ".")
    st.dataframe(matches, hide_index=True, width="stretch", column_config={
        "start_date": "stretch began", "end_date": "stretch ended",
        "similarity": st.column_config.NumberColumn("similarity", format="%.2f",
                                                    help="Correlation of the two normalized price paths."),
        **{f"ret_{h}d": st.column_config.NumberColumn(f"{symbol} {h} sessions later", format="%+.1f%%")
           for h in horizons},
    })


def _side_of(stance: str) -> str | None:
    return {"long": "long", "short": "short"}.get(stance)


def idea_card(idea: dict, row: dict | None, muted: dict[str, str] | None = None, why: str | None = None) -> None:
    icon, label = STANCES.get(idea["stance"], ("•", idea["stance"].title()))
    with st.container(border=True):
        top, right = st.columns([5, 1])
        chart = tradingview.chart_url(idea["symbol"])
        top.markdown(f"#### {icon} {label} · [{idea['symbol']}](https://stocktwits.com/symbol/{idea['symbol']})"
                     + (f" [📈]({chart} \"Chart in TradingView\")" if chart else ""))
        right.markdown(f"<div style='text-align:right' title='confidence: {idea['confidence']}'>"
                       f"{CONFIDENCE.get(idea['confidence'], '')}<br><small>{idea['confidence']}</small></div>",
                       unsafe_allow_html=True)
        st.markdown(f"**{idea['headline']}**")
        st.markdown(f"**Signal.** {idea['signal']}")
        st.markdown(f"**Caution.** {idea['caution']}")
        st.markdown(f"**Plan.** {idea['plan']}")
        side = _side_of(idea["stance"])
        if muted and side in muted:
            st.caption(f"🔇 {side.title()}s are muted in today's market (see Market above).")
        if why:
            st.caption(f"🔥 Trending on Stocktwits: {_md(why)}")
        mood_flag((row or {}).get("mood"))
        if strip := data_strip(row):
            st.caption(strip)


VS_PRICE = {"momentum": ("📈", "Mood and price agree"), "contrarian": ("⚖️", "Mood and price disagree")}


def mood_flag(mood: dict | None) -> None:
    """One line when the crowd's mood moved clearly with (momentum) or against (contrarian) the price."""
    if not mood or not mood.get("vs_price"):
        return
    icon, label = VS_PRICE[mood["vs_price"]]
    tail = ("a momentum setup if you trade with the trend" if mood["vs_price"] == "momentum"
            else "a contrarian setup: the crowd and the chart can't both be right")
    st.caption(f"{icon} **{label}**: {mood['read']} (mood {mood['change']:+d} in {mood['days']}d). That is {tail}.")


def refresh_button(path: Path, slot) -> None:
    if slot.button("🔄 Refresh now", type="primary", key="brief_refresh", width="stretch",
                   help="Fetch Stocktwits trending, your watchlist and sentiment, then have Gemini write a new "
                        "brief (about a minute).", disabled=bg_ui.running(path, "market_brief")):
        st.session_state[FOLLOW] = True
        bg_ui.start(path, "market_brief")


def why_lines(brief: dict | None) -> dict[str, str]:
    """{symbol: why it's trending} from a saved brief (older briefs have none)."""
    return {w["symbol"]: w["why"] for w in ((brief or {}).get("trending_why") or []) if w.get("symbol")}


def trending_line(item: dict, why: str | None, row: dict | None) -> str:
    """"**ORCL** +0.4% · 7 watchers · Stocktwits 60: earnings beat" for the trending section."""
    symbol = str(item.get("symbol") or "")
    parts = [f"**[{symbol}](https://stocktwits.com/symbol/{symbol})**"]
    if item.get("change_pct") is not None:
        parts.append(f"{float(item['change_pct']):+.1f}% today")
    if moved := mood_text((row or {}).get("mood")):
        parts.append(f"Stocktwits {moved.split(' · ')[0]}")
    elif (score := ((row or {}).get("stocktwits_sentiment") or {}).get("score")) is not None:
        parts.append(f"Stocktwits {score}")
    if ((row or {}).get("mood") or {}).get("vs_price") == "contrarian":
        parts.append("⚖️ mood vs price")
    head = " · ".join(parts)
    return f"{head}: {_md(why)}" if why else head


def theme_line(note: dict, group: dict | None, rows: dict, trending: dict) -> str:
    """"**AI infrastructure** · NVDA +2.0% / AVGO / MU · move together (0.78) · 5d +4.2%: summary"."""
    def ticker(symbol: str) -> str:
        change = (trending.get(symbol) or {}).get("change_pct")
        link = f"[{symbol}](https://stocktwits.com/symbol/{symbol})"
        return f"{link} {float(change):+.1f}%" if change is not None else link

    parts = [f"**{_md(note['name'])}**", " / ".join(ticker(t) for t in note["tickers"])]
    if group and group.get("corr") is not None:
        parts.append(f"move together ({group['corr']:.2f})")
    if group and group.get("chg_5d_pct") is not None:
        parts.append(f"5d {group['chg_5d_pct']:+.1f}%")
    head = " · ".join(parts)
    return f"{head}: {_md(note['summary'])}" if note.get("summary") else head


def trending_section(brief: dict | None, snapshot: dict) -> None:
    """🔥 What's trending and why: theme groups with one shared summary, then a line per other trending name not
    already on an idea card (the card says why), and the full trending list folded below."""
    why = why_lines(brief)
    carded = {i.get("symbol") for i in (brief or {}).get("ideas", [])}
    trending = snapshot.get("trending") or []
    notes = (brief or {}).get("theme_notes") or []
    if not trending and not notes:
        return
    rows = {r["symbol"]: r for r in snapshot.get("candidates", [])}
    by_symbol = {t.get("symbol"): t for t in trending}
    groups = {frozenset(g["tickers"]): g for g in snapshot.get("themes") or []}
    st.divider()
    st.subheader("🔥 What's trending and why")
    grouped: set[str] = set()
    if notes:
        lines = []
        for note in notes:
            lines.append(f"- {theme_line(note, groups.get(frozenset(note['tickers'])), rows, by_symbol)}")
            grouped.update(note["tickers"])
            if member := [f"{t}: {_md(why[t])}" for t in note["tickers"] if t in why]:
                lines.append(f"  - <small>Posts say: {' · '.join(member)}</small>")
        st.markdown("**Moving together**\n" + "\n".join(lines), unsafe_allow_html=True)
        st.caption(f"Names on this brief whose daily moves tracked each other over the last "
                   f"{int(settings.brief()['theme_days'])} sessions, grouped with one summary (the number is the "
                   "average correlation of their daily returns).")
    read = snapshot.get("trending_posts_read") or {}
    explained = [t for t in trending if t.get("symbol") in why and t.get("symbol") not in grouped | carded]
    if explained:
        st.markdown("\n".join(f"- {trending_line(t, why[t['symbol']], rows.get(t['symbol']))}" for t in explained))
    if why:
        st.caption(f"Why-lines come from each name's most-engaged Stocktwits posts when the brief was written "
                   f"({sum(read.values())} posts read). These are what posters say, not checked facts.")
    elif trending:
        st.caption("No reasons for this brief: it was written before this was added, or Stocktwits posts couldn't "
                   "be read. The full trending list is below.")
    trending_table(snapshot, why)


def trending_table(snapshot: dict, why: dict[str, str] | None = None) -> None:
    rows = {r["symbol"]: r for r in snapshot.get("candidates", [])}
    with st.expander(f"All {len(snapshot.get('trending', []))} trending names"):
        trending = pd.DataFrame(snapshot.get("trending", []))
        if trending.empty:
            st.caption("Not available for this brief.")
        else:
            trending["sentiment"] = trending["symbol"].map(
                lambda s: (rows.get(s, {}).get("stocktwits_sentiment") or {}).get("score"))
            if why:
                trending["why"] = trending["symbol"].map(lambda s: why.get(s))
            st.dataframe(trending, hide_index=True, width="stretch", column_config={
                "change_pct": st.column_config.NumberColumn("change", format="%+.2f%%"),
                "price": st.column_config.NumberColumn(format="$%.2f"),
                "sentiment": st.column_config.NumberColumn("Stocktwits score"),
                "why": st.column_config.TextColumn("why it's trending"),
            })


def tables(snapshot: dict) -> None:
    """🧾 The data behind the brief, in one expander: your watchlist's talk and every candidate's numbers."""
    rows = {r["symbol"]: r for r in snapshot.get("candidates", [])}
    watchlist = snapshot.get("watchlist") or "watchlist"
    with st.expander("🧾 Data behind this brief"):
        talk, numbers = st.tabs([f"👀 What your {watchlist} is talking about "
                                 f"({snapshot.get('watchlist_messages', 0)} messages)",
                                 f"Every candidate and its numbers ({len(rows)})"])
        with talk:
            mentions = pd.DataFrame(snapshot.get("mentions", []))
            if mentions.empty:
                st.caption("Not available for this brief.")
            else:
                st.dataframe(mentions, hide_index=True, width="stretch")
        with numbers:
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
    sites = {"X": "https://x.com/{}", "Stocktwits": "https://stocktwits.com/{}",
             "TradingView": "https://www.tradingview.com/u/{}/"}

    def link(handle: str) -> str:
        site = sites.get(point.get("source") or "")
        return f"[{_md(handle)}]({site.format(handle.lstrip('@'))})" if site else _md(handle)
    return f"{', '.join(link(a) for a in point['authors'])} ({point['source']}): {_md(point['text'])}"


def digest_section(path: Path) -> None:
    """🗣️ What your feeds are saying: the saved feed summary (no Gemini call on page load)."""
    if not settings.digest()["enabled"]:
        return
    row = feed_digest.latest(path)
    count = int(row["x_posts"] or 0) + int(row["st_posts"] or 0) + int(row.get("tv_posts") or 0) if row else 0
    with st.expander(f"🗣️ What your feeds are saying ({count} posts from the accounts you follow)", expanded=False):
        _digest_body(path)


def _digest_body(path: Path) -> None:
    head, slot = st.columns([4, 1], vertical_alignment="bottom")
    head.caption("A summary of what the accounts you follow on X, Stocktwits and TradingView posted.")
    if slot.button("🔄 Refresh summary", key="digest_refresh", width="stretch",
                   help="Summarize the X, Stocktwits and TradingView posts already saved from the accounts you follow "
                        "(one Gemini call; none when no new posts came in).", disabled=bg_ui.running(path, "feed_digest")):
        bg_ui.start(path, "feed_digest")
    bg_ui.show(path, "feed_digest", "Summarizing your X, Stocktwits and TradingView feeds…")
    row = feed_digest.latest(path)
    failed = feed_digest.latest(path, ok_only=False)
    if failed and failed["status"] == "error" and (row is None or failed["id"] > row["id"]):
        st.warning(f"The latest summary attempt ({_when(failed['at'])}) failed: {failed['error']}")
    if row is None:
        st.info("No feed summary yet. Click **🔄 Refresh summary**, or wait for the pipeline to write one.")
        return
    body = row["digest"] or {}
    posts = int(row["x_posts"] or 0) + int(row["st_posts"] or 0) + int(row.get("tv_posts") or 0)
    st.caption(f"Posts from {window_text(row)}: {row['x_posts'] or 0} on X, {row['st_posts'] or 0} on Stocktwits, "
               f"{row.get('tv_posts') or 0} on TradingView · "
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
    st.caption("These are the posters' own views, not advice. Read the posts on the Feed page (X and Stocktwits tabs) "
               "before acting on any of them.")


def _ago(stamp: str, now: datetime | None = None) -> str:
    from datetime import timezone

    minutes = max(0, int(((now or datetime.now(timezone.utc)) - datetime.fromisoformat(stamp.replace("Z", "+00:00")))
                         .total_seconds() // 60))
    return f"{minutes} min" if minutes < 60 else f"{minutes // 60} h {minutes % 60} min"


def updated_line(at: str, model: str | None, wait: float, *, enabled: bool, in_app: bool,
                 now: datetime | None = None) -> str:
    """"🕒 Updated Sun Dec 20 03:05 PM (12 min ago) by gemini · next update in about 48 min, ..." for the brief."""
    head = f"🕒 Updated {_when(at)} ({_ago(at, now)} ago)" + (f" by {model}" if model else "")
    if not enabled:
        nxt = "automatic briefs are off"
    elif in_app:
        nxt = (f"next update in about {wait:.0f} min, written in the background while the app is open"
               if wait > 0 else "a new one is being written in the background")
    else:
        nxt = f"next automatic brief in about {wait:.0f} min (when the pipeline runs)"
    return f"{head} · {nxt} · ideas to research, not trade instructions."


PICK, NEWEST = "brief_pick", "brief_newest_seen"


def follow_newest(newest: int, state=None) -> None:
    """Show a brief that just arrived. The dropdown keeps its choice between reruns, so without this a brief
    written by 🔄 Refresh now (or the app's schedule) only showed after leaving the page and coming back. The
    choice moves to the new brief when it was on the previous newest (or not made yet); a past brief picked on
    purpose stays picked, unless 🔄 Refresh now was pressed since."""
    state = st.session_state if state is None else state
    seen = state.get(NEWEST)
    if seen != newest:
        asked = state.pop(FOLLOW, False)
        if asked or state.get(PICK) in (None, seen):
            state[PICK] = newest
        state[NEWEST] = newest


def load_brief(path: Path, head) -> dict | None:
    """The newest (or chosen) Market brief with its picker, updated line and warnings. Returns the brief (with its
    snapshot), or None."""
    cfg = settings.brief()
    past = market_brief.history(path)
    choices = [b for b in past if b["status"] == "ok"]
    if not choices:
        head.caption("Trade ideas from your Stocktwits watchlist and trending list, checked against your own "
                     "X, Stocktwits and YouTube calls, prices and earnings dates.")
        failed = next((b for b in past if b["status"] == "error"), None)
        st.info("No brief yet. The app writes one in the background when it's due (it takes a few minutes), or click "
                "**🔄 Refresh now**."
                + (f"\n\nLast attempt failed: {failed['error']}" if failed else ""))
        return None
    labels = {b["id"]: f"{_when(b['at'])} ({b['trigger']})" for b in choices}
    follow_newest(choices[0]["id"])
    chosen = head.selectbox("Brief", list(labels), format_func=labels.get, key=PICK,
                            label_visibility="collapsed")
    brief = market_brief.load(path, chosen)
    if brief is None or not brief["brief"]:
        st.warning("That brief couldn't be read.")
        return None
    snapshot = brief["snapshot"] or {}
    wait = market_brief.minutes_until_due(path, market_open=medallion.market_open())
    newest_failed = past[0] if past and past[0]["status"] == "error" else None
    st.caption(updated_line(brief["at"], brief["model"], wait, enabled=bool(cfg["enabled"]),
                            in_app=bool(cfg.get("app_schedule", True))))
    if newest_failed:
        st.warning(f"The latest attempt ({_when(newest_failed['at'])}) failed: {newest_failed['error']}")
    for note in snapshot.get("notes", []):
        st.warning(note)
    return {**brief, "snapshot": snapshot}


def ideas_section(brief: dict, muted: dict[str, str] | None = None) -> None:
    """💡 Ideas from Stocktwits: the brief's idea cards, two to a row."""
    ideas = brief["brief"].get("ideas", [])
    if not ideas:
        return
    st.subheader("💡 Ideas from Stocktwits")
    rows = {r["symbol"]: r for r in brief["snapshot"].get("candidates", [])}
    why = why_lines(brief["brief"])
    columns = st.columns(2)
    for index, idea in enumerate(ideas):
        with columns[index % 2]:
            idea_card(idea, rows.get(idea["symbol"]), muted, why.get(idea["symbol"]))


@st.cache_data(ttl=120, show_spinner=False)
def _top_setups(db_path: str, version: tuple, ranking: str | None, journal: int) -> tuple[pd.DataFrame, str | None]:
    del version, ranking, journal
    from trade_ideas.pages.edge import setups_page

    best, empty = setups_page.top_setups(Path(db_path), 3)
    return best.drop(columns=["_verdict"], errors="ignore"), empty


def _plan_key(path: Path) -> tuple[str | None, int]:
    """What today's plan depends on besides prices: the latest ranking and the journal (open risk sizes it)."""
    from trade_ideas.combined import combined_rankings
    from trade_ideas.edge import edge_store

    current = combined_rankings.latest(path)
    trades = edge_store.journal(path)
    return (f"{current.job_id}:{current.status}" if current.job_id else None,
            hash(tuple(trades["status"])) + len(trades) if not trades.empty else 0)


def _level(value) -> str:
    """A price level as "712.46", or "—" when there is none (missing, blank or unreadable text from a post)."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    return "—" if pd.isna(number) else f"{number:,.2f}"


def _missing(value) -> bool:
    return value is None or (isinstance(value, float) and pd.isna(value))


def size_text(shares, stop, source) -> str:
    """"Size **6 shares** (to an ATR stop at 680.10)" for a plan card: says which stop the size risks to when it
    isn't the post's own, so a card showing "Stop —" doesn't look sized against nothing."""
    if _missing(shares):
        return "Size: needs an entry and a stop (or an ATR: 🔄 Refresh all loads prices)"
    text = f"Size **{int(shares):,} shares**"
    if source in ("ATR", "suggested") and not _missing(stop):
        kind = (f"a {settings.risk()['atr_stop_multiple']:g}× ATR stop" if source == "ATR" else "the suggested stop")
        text += f" (risked to {kind} at {float(stop):,.2f}; the post gives none)"
    return text


def plan_section(path: Path) -> list[dict]:
    """🎯 Today's plan: the top 3 setups (take before careful, then state and rank) with entry, stop and size.
    Returns the plan's levels (ticker, side, entry, stop, target) for the TradingView buttons under it."""
    from trade_ideas.edge import setups
    from trade_ideas.pages.edge import _common

    st.markdown("**🎯 Today's plan**")
    try:
        ranking, journal = _plan_key(path)
        best, empty = _top_setups(str(path), _common.bars_version(path), ranking, journal)
    except Exception as error:  # noqa: BLE001 - the plan must never break the start page
        st.caption(f"Today's plan unavailable ({error}).")
        return []
    if empty:
        st.info(f"{empty} Click **🔄 Refresh all** in the sidebar to rank the latest ideas and load their prices.")
        return []
    levels: list[dict] = []
    columns = st.columns(len(best))
    for column, row in zip(columns, best.to_dict("records")):
        plan = setups.evaluate(row["direction"], row["entry"], row["target"], row["stop"], row["price"])
        side = plan.side or str(row["direction"] or "")
        with column.container(border=True):
            name = row["symbol"] if isinstance(row.get("symbol"), str) and row["symbol"] else row["ticker"]
            st.markdown(f"**#{int(row['rank'])} {name}** · {side} · {row['state']}")
            entry = plan.entry_px if plan.entry_px is not None else row["entry"]
            stop = plan.stop_px if plan.stop_px is not None else row["stop"]
            levels.append({"ticker": name, "side": side, "entry": entry, "stop": stop,
                           "target": plan.target_px if plan.target_px is not None else row["target"], "filled": False})
            st.markdown(f"Entry **{_level(entry)}** · Stop **{_level(stop)}**  \n"
                        + size_text(row.get("shares"), row.get("size_stop"), row.get("size_stop_source")))
            st.markdown(f"**{_md(row['verdict'])}**")
            if row.get("reasons"):
                st.caption(_md(row["reasons"]))
            if chart := tradingview.md_link(name, "📈 Chart in TradingView"):
                st.caption(chart)
    st.caption("From the latest consolidation and cached prices, sized like Setups (your risk per trade, under the "
               "portfolio cap). Ideas to check, not instructions.")
    try:
        st.page_link("trade_ideas/pages/edge/setups_page.py", label="Open Setups to decide: take or pass", icon="🎯")
    except Exception:  # noqa: BLE001 - outside the app shell (a page run on its own) there is no page to link
        pass
    return levels


def tradingview_section(path: Path, plan: list[dict]) -> None:
    """📤 Send to TradingView (only when the buttons are on in Settings): watchlist and alerts, each on a press."""
    from trade_ideas.edge import edge_store
    from trade_ideas.ui import tradingview_ui

    try:
        trades = edge_store.journal(path)
        tradingview_ui.plan_panel(path, plan, trades)
    except Exception as error:  # noqa: BLE001 - the start page must never break on these buttons
        st.caption(f"TradingView buttons unavailable ({error}).")


@st.cache_data(ttl=60, show_spinner=False)
def _watch(db_path: str, version: tuple, journal: tuple):
    del version, journal
    from trade_ideas.edge import journal_watch

    return journal_watch.check(Path(db_path))


def pause_section(path: Path) -> None:
    """One line when your newest closed trades (paper and real journals) all lost: pause new entries."""
    from trade_ideas.edge import edge_store
    from trade_ideas.edge import flow_journal
    from trade_ideas.edge import pullback
    from trade_ideas.pages.edge import _common

    try:
        trades = edge_store.journal(path)
        paper = None
        if not trades.empty:
            paper = _watch(str(path), _common.bars_version(path),
                           tuple(zip(trades["id"], trades["status"], trades["stop"].fillna(0),
                                     trades["target"].fillna(0)))).evaluated
        real = flow_journal.evaluate(flow_journal.trades(path))
        streak = pullback.losing_streak(pullback.closed_results(paper, real))
    except Exception:  # noqa: BLE001 - the start page must never break on the journal
        return
    if streak:
        cfg = pullback.config()
        st.error(f"**Pause new entries.** Your last {streak['losses']} closed trades lost (since {streak['since']}). "
                 "Losses in a row are when rules get bent: review them on the Journal and trade smaller until one "
                 f"works. ([pullback] loss_streak = {int(cfg['loss_streak'])}, counting trades closed in the last "
                 f"{int(cfg['streak_days'])} days.)", icon="⏸️")


def trades_section(path: Path) -> None:
    """💼 Your trades: what needs you on your journal trades (entry reached, stop or target hit, earnings while
    held, shorts into strength) and the money at risk against the cap, from cached prices."""
    from trade_ideas.edge import edge_store
    from trade_ideas.edge import journal_watch
    from trade_ideas.edge import risk
    from trade_ideas.pages.edge import _common

    try:
        trades = edge_store.journal(path)
        if trades.empty:
            return
        watch = _watch(str(path), _common.bars_version(path),
                       tuple(zip(trades["id"], trades["status"], trades["stop"].fillna(0), trades["target"].fillna(0))))
    except Exception as error:  # noqa: BLE001 - the start page must never break on the journal
        st.caption(f"Your trades unavailable ({error}).")
        return
    summary = watch.summary or {}
    in_position = int(summary.get("in_position") or 0)
    head = f"**💼 Your trades** · {in_position} open"
    if summary.get("open"):
        head += (f" · ${float(summary.get('risk_dollars') or 0):,.0f} at risk to stops, "
                 f"${risk.risk_room(float(summary.get('risk_dollars') or 0)):,.0f} of room under the cap")
    st.markdown(head)
    if not watch.items:
        st.caption("Nothing needs you on your trades.")
    for item in watch.items:
        chart = tradingview.md_link(item.ticker, "📈 chart")
        (st.error if item.kind in ("stop", "short") else st.warning)(
            _md(journal_watch.message(item)) + (f" · {chart}" if chart else ""))
    for warning in summary.get("warnings", []):
        st.warning(warning)
    try:
        st.page_link("trade_ideas/pages/edge/trade_journal_page.py", label="Open the Journal to close or update trades",
                     icon="📒")
    except Exception:  # noqa: BLE001 - outside the app shell there is no page to link
        pass


def gemini_credits_line(path: Path) -> None:
    """A link to the Gemini balance (Google shows it only on AI Studio), and a warning once calls are refused."""
    from trade_ideas.core import gemini_credits
    from trade_ideas.tradingview import tv_connection

    out = gemini_credits.out_of_credits(path)
    if out:
        st.error(f"💳 **Gemini credits ran out.** Google has refused Gemini calls since {tv_connection.when(out['at'])} "
                 f"(the {out['step']} step), so the ranking, the brief and summaries can't be written. "
                 f"[Add credits on AI Studio]({gemini_credits.BILLING_URL}); this clears after the next Gemini "
                 "step that works.")
    else:
        st.caption(f"💳 [Gemini credit balance]({gemini_credits.BILLING_URL}) (shown on AI Studio; Google doesn't "
                   "let apps read it)")


def main() -> None:
    st.title("🗞️ Market brief")
    path = settings.database_path()
    gemini_credits_line(path)
    head, slot = st.columns([4, 1], vertical_alignment="bottom")
    refresh_button(path, slot)
    if note := st.session_state.pop(FLASH, None):
        getattr(st, note[0])(note[1])
    bg_ui.show(path, "market_brief", "Reading Stocktwits and your data, then writing the brief…")
    brief = load_brief(path, head)

    # 1. Today: your trades, then today's plan. 2. The market. 3. Ideas and what's trending. 4. The rest, folded.
    st.subheader("📋 Today")
    with st.container(border=True):
        pause_section(path)
        trades_section(path)
        plan = plan_section(path)
        tradingview_section(path, plan)
    muted = market_section(path, (brief or {}).get("brief", {}).get("backdrop") if brief else None)
    if brief is not None:
        ideas_section(brief, muted)
        trending_section(brief["brief"], brief["snapshot"])
    st.divider()
    digest_section(path)
    if brief is not None:
        tables(brief["snapshot"])


if __name__ == "__main__":
    main()
