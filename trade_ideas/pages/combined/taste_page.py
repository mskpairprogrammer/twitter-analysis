"""Combined > For you: posts the taste model thinks you'd like, learned from your X and Stocktwits likes.

It only suggests. Open a post and like it yourself: automated liking breaks X's rules and would
also teach the model from its own guesses instead of from you.
"""

from __future__ import annotations

from contextlib import closing
from datetime import datetime
from pathlib import Path

import streamlit as st

from trade_ideas.core import analytics
from trade_ideas.core import extractors
from trade_ideas.taste import likes
from trade_ideas.core import medallion
from trade_ideas.core import settings
from trade_ideas.taste import taste
from trade_ideas.taste import taste_edge
from trade_ideas.taste import taste_rerank
from trade_ideas.ui import bg_ui

SOURCE_NAMES = {"x": "X", "stocktwits": "Stocktwits"}


def _plain(text: str) -> str:
    """Post text shown as written: `$MU ... $787` must not turn into LaTeX, and line breaks stay."""
    return text.replace("\\", "\\\\").replace("$", "\\$").replace("\n", "  \n")


def _when(stamp: str | None) -> str:
    if not stamp:
        return ""
    zone = analytics._zone(settings.display_timezone())
    return datetime.fromisoformat(stamp).astimezone(zone).strftime("%b %d %I:%M %p")


@st.cache_data(ttl=600, show_spinner=False)
def _suggestions(db_path: str, source: str | None, days: int, top: int, only: tuple, version: tuple) -> list[dict]:
    del version  # part of the cache key: a new model, like or verdict refreshes the list
    return taste.suggestions(Path(db_path), source=source, days=days, top=top, only=only)


@st.cache_data(ttl=600, show_spinner=False)
def _window_tickers(db_path: str, source: str | None, days: int, version: tuple) -> list[str]:
    del version
    return taste.window_tickers(Path(db_path), source=source, days=days)


@st.cache_data(ttl=300, show_spinner=False)
def _moods(db_path: str) -> tuple[str | None, dict]:
    """The crowd's mood per ticker from the newest Market brief (no Stocktwits call on page load)."""
    from trade_ideas.combined import market_brief

    try:
        return market_brief.latest_moods(Path(db_path))
    except Exception:  # noqa: BLE001 - the mood line is context and must never break the page
        return None, {}


def mood_line(tickers: list[str], moods: dict, at: str | None) -> str:
    """Like "Crowd mood on Stocktwits (Market brief, Dec 19 03:00 PM): MU 72 ↑15 in 5d ⚖️ against the price move"."""
    parts = []
    for ticker in tickers:
        mood = moods.get(str(ticker).upper())
        if not mood or mood.get("score") is None:
            continue
        text = f"{ticker} {mood['score']}"
        if (change := mood.get("change")) is not None:
            text += f" {'↑' if change > 0 else '↓' if change < 0 else '→'}{abs(change)} in {mood.get('days', 5)}d"
        if mood.get("vs_price") == "contrarian":
            text += " ⚖️ against the price move"
        elif mood.get("vs_price") == "momentum":
            text += " 📈 with the price move"
        parts.append(text)
    if not parts:
        return ""
    return f"Crowd mood on Stocktwits (Market brief, {_when(at)}): " + " · ".join(parts)


def _version(path: Path) -> tuple:
    with closing(medallion.connect(path)) as db:
        taste_rerank.ensure_schema(db)
        return (
            db.execute("SELECT COALESCE(MAX(trained_at), '') FROM taste_models").fetchone()[0],
            db.execute("SELECT COUNT(*) FROM liked_posts").fetchone()[0],
            db.execute("SELECT COUNT(*) FROM taste_feedback").fetchone()[0],
            db.execute("SELECT COALESCE(MAX(created_at), '') FROM st_messages").fetchone()[0]
            if db.execute("SELECT name FROM sqlite_master WHERE name = 'st_messages'").fetchone() else "",
            db.execute("SELECT COALESCE(MAX(scraped_at), '') FROM bronze_tweets").fetchone()[0],
            db.execute("SELECT COALESCE(MAX(at), '') FROM taste_rerank_cache").fetchone()[0],
        )


def _save_hidden(path: Path) -> None:
    taste.set_hidden_tickers(path, st.session_state.get("taste_hidden", []))
    _suggestions.clear()


def status_section(path: Path) -> dict | None:
    info = taste.status(path)
    counts, metrics = info["likes"], info["metrics"]
    cols = st.columns(4)
    for col, source in zip(cols, likes.SOURCES):
        last = info["collections"][source]
        col.metric(f"{SOURCE_NAMES[source]} likes", counts[source],
                   help="Liked posts collected from your account.")
        if last:
            col.caption(("✅" if last["status"] == "ok" else "⚠️") + f" collected {_when(last['at'])}"
                        + (f" — {last['detail']}" if last["status"] != "ok" else f", +{last['new_posts']}"))
    top_k, hit_rate, lift = taste.top_summary(metrics)
    if metrics and hit_rate is not None:
        cols[2].metric(f"Top-{top_k} hit rate", f"{hit_rate:.0%}",
                       f"{lift:.1f}x chance" if lift else None,
                       help=f"On posts the model never saw (the newest 25% of your likes and feed): of its {top_k} "
                            "top picks, how many you had actually liked. Chance is the share of posts you like: "
                            f"{metrics['base_rate']:.0%}.")
        cols[3].metric("Ranking quality (AUC)", f"{metrics['auc']:.2f}",
                       help="Chance a post you liked scores above one you didn't, on held-back posts. "
                            "0.5 is a coin flip; 0.7+ is useful; 0.85+ is strong.")
    return metrics


def actions(path: Path, metrics: dict | None) -> None:
    collect, retrain, rerank, _ = st.columns([1.3, 1.2, 1.6, 2.4])
    if collect.button("Collect my likes", key="taste_collect", type="primary", disabled=bg_ui.running(path, "taste_likes"),
                      help="Stocktwits from your public liked stream; X from x.com/<you>/likes in the saved "
                           "X browser (hidden). Only new likes are read."):
        bg_ui.start(path, "taste_likes")
    bg_ui.show(path, "taste_likes", "Collecting your likes…", on_done=_suggestions.clear)
    if retrain.button("Retrain now", key="taste_train", disabled=False):
        _train(path)
        st.rerun()
    missing_gemini = extractors.missing_key("gemini")
    if rerank.button(
        "✨ Rerank with Gemini",
        key="taste_rerank",
        disabled=bool(missing_gemini) or not metrics or bg_ui.running(path, "taste_rerank"),
        help="Stage-2 Gemini reranker, as on YouTube for you: scores the top posts in one call to demote "
             "hype and promo." + (f" Needs {missing_gemini} in .env." if missing_gemini else ""),
    ):
        bg_ui.start(path, "taste_rerank", {"force": True})
    bg_ui.show(path, "taste_rerank", "Reranking the top For you posts with Gemini…", on_done=_suggestions.clear)
    if note := st.session_state.pop("taste_note", None):
        st.info(note)
    if metrics:
        model = f"words + {metrics['embed_model']} embeddings" if metrics.get("embed_model") else "words, authors and tickers"
        if metrics.get("uses_extras"):
            model += " + images, quotes and link previews"
        st.caption(f"Model trained {_when(metrics.get('trained_at'))} on {metrics['positives']} likes and "
                   f"{metrics['negatives']} feed posts you didn't like · features: {model}")
        waiting = metrics.get("extras_waiting") or {}
        if any(waiting.values()):
            st.caption(f"Images, quotes and link previews join once they're ready for every post, so liked posts "
                       f"don't get them first: {waiting.get('images', 0)} images to describe, "
                       f"{waiting.get('x_posts', 0)} older X posts to fill in.")
    embed_section(path, metrics)


def embed_section(path: Path, metrics: dict | None) -> None:
    """Offer the embedding model when it's switched on but not installed (or not used yet)."""
    cfg = settings.taste()
    model = str(cfg["embed_model"] or "")
    if not (cfg["use_embeddings"] and model) or (metrics and metrics.get("embed_model")):
        return
    if taste.embed_model_available(model):
        st.caption(f"`{model}` is installed; the next retrain uses it (the first one embeds every post once, "
                   "which can take several minutes).")
        return
    st.info(f"Download the **{model}** embedding model (about 270 MB, local) so suggestions match posts by "
            "meaning, not just exact words. The pipeline also downloads it on its next run.")
    if st.button(f"Download {model}", key="taste_pull"):
        with st.spinner(f"Downloading {model} into Ollama..."):
            try:
                taste.pull_embed_model(model)
                st.session_state["taste_note"] = f"{model} downloaded. Click Retrain now to use it."
            except (OSError, RuntimeError, ValueError) as error:
                st.session_state["taste_note"] = f"Couldn't download {model}: {error}. Is Ollama running?"
        st.rerun()


def _train(path: Path) -> None:
    with st.spinner("Learning your taste (the first run with embeddings embeds every post once: several minutes)..."):
        try:
            taste.train(path)
            st.session_state["taste_note"] = "Model retrained."
        except ValueError as reason:
            st.session_state["taste_note"] = f"Not trained yet: {reason}."
    _suggestions.clear()


def suggestion_card(path: Path, item: dict, index: int, moods: tuple[str | None, dict] = (None, {})) -> None:
    with st.container(border=True):
        head, score = st.columns([5, 1])
        who = f"@{item['author']}" if item["source"] == "x" else item["author"]
        head.markdown(f"**{who}** · {SOURCE_NAMES[item['source']]} · {_when(item['posted_at'])}")
        score.markdown(f"### {item['score']:.0%}",
                       help="How much this looks like what you like (50% is neutral)."
                            + (" Blended with Gemini's score (75% Gemini)." if item.get("reranked") else ""))
        st.markdown(_plain(item["text"]))
        if item.get("rerank_reason"):
            st.caption(_plain(f"✨ Gemini: {item['rerank_reason']}"))
        if item.get("style_match"):
            ticker, style_score = item["style_match"]
            st.caption(_plain(f"🎯 Your style: ${ticker} scores {style_score} on the style model "
                              "(looks like the stocks you screenshot); moved up a little."))
        if item["reasons"]:
            st.caption(_plain("Why: " + " · ".join(item["reasons"])))
        if line := mood_line(item.get("tickers") or [], moods[1], moods[0]):
            st.caption(line)
        if item["because"]:
            liked = item["because"]
            with st.expander(f"Because you liked a post by {liked['author']}"):
                st.markdown(_plain(liked["text"]))
                st.link_button("Open that post", liked["url"])
        link, yes, no, _ = st.columns([1.2, 1.1, 1.1, 3])
        link.link_button("Open to like ↗", item["url"], type="primary",
                         help="Opens the post; like it there yourself. The next collection learns from it.")
        if yes.button("👍 I liked it", key=f"taste_yes_{index}",
                      help="Count it as a like now, without waiting for the next collection."):
            taste.mark(path, item, "liked")
            _suggestions.clear()
            st.rerun()
        if no.button("👎 Not for me", key=f"taste_no_{index}", help="Hide it and learn from it (counts 3x)."):
            taste.mark(path, item, "dismiss")
            _suggestions.clear()
            st.rerun()


def marked_card(path: Path, item: dict) -> None:
    with st.container(border=True):
        who = f"@{item['author']}" if item["source"] == "x" else item["author"]
        how = {"collected": f"liked on {SOURCE_NAMES[item['source']]}", "marked": "👍 here",
               "dismiss": "👎 here"}.get(item["origin"], item["origin"])
        st.markdown(f"**{who}** · {SOURCE_NAMES[item['source']]} · {_when(item['posted_at'])} · {how}")
        st.markdown(_plain(item["text"]))
        link, undo, _ = st.columns([1.2, 1.6, 3])
        if item["url"]:
            link.link_button("Open ↗", item["url"])
        if item["origin"] == "collected":
            undo.caption(f"Unlike it on {SOURCE_NAMES[item['source']]} to change this.")
        elif undo.button("Remove from good picks" if item["origin"] == "marked" else "Undo: show it again",
                         key=f"taste_undo_{item['origin']}_{item['source']}_{item['post_id']}"):
            taste.unmark(path, item["source"], item["post_id"])
            _suggestions.clear()
            st.rerun()


def money_section(path: Path) -> None:
    """Does your taste pick calls that make money? (It decides whether taste may break ranking ties.)"""
    st.markdown("#### Does your taste make money?")
    st.caption(
        "Prices the bullish/bearish calls in your feeds with the same honest rules as Edge › Track record "
        "(first 5-minute bar after the post, slippage, vs SPY). The deciding test uses only calls you did "
        "**not** like: if the ones this model rates highest beat the rest, your taste starts breaking ties "
        "in the Combined ranking (and can trigger alerts if `[alerts] taste_min` is set)."
    )
    edge = taste_edge.result(path)
    if st.button("Test my taste", key="taste_money", help="Takes a minute or two; downloads missing prices.",
                 disabled=bg_ui.running(path, "taste_edge")):
        bg_ui.start(path, "taste_edge")
    bg_ui.show(path, "taste_edge", "Testing your taste…")
    if not edge:
        st.info("Not tested yet. The pipeline tests it after each retrain, or click **Test my taste**.")
        return
    (st.success if edge["passes"] else st.info)(edge["verdict"])
    rows = [("Calls in posts you liked", edge["liked"]), ("Every other feed call", edge["feed"])]
    if edge.get("taste_test"):
        rows += [(f"Unliked calls the model rates highest (taste ≥ {edge['taste_test']['cutoff']:.0f}%)",
                  edge["taste_test"]["high"]),
                 ("The other unliked calls", edge["taste_test"]["rest"])]
    st.dataframe(
        [{"group": name, "priced calls": r["calls"],
          f"avg {edge['horizon']}-day return vs SPY": None if r["avg_pct"] is None else f"{r['avg_pct']:+.2f}%",
          "won": None if r["hit_rate"] is None else f"{r['hit_rate']:.0%}"} for name, r in rows],
        hide_index=True, width="stretch",
    )
    st.caption(f"Tested {_when(edge['computed_at'])}.")


def learned_section(path: Path) -> None:
    learned = taste.profile(path)
    if not learned:
        return
    with st.expander("What it learned about your taste"):
        cols = st.columns(4)
        for col, (name, items) in zip(cols, learned.items()):
            col.markdown(f"**{name.title()}**")
            for label, weight in items:
                if weight > 0:
                    col.markdown(f"- {_plain(label)} `+{weight:.2f}`")


@st.cache_data(ttl=600, show_spinner=False)
def _leaders(db_path: str, version: tuple, today: str, days: int):
    """Last month's best authors (see trade_ideas/edge/leaders.py), from cached prices only."""
    del version
    from trade_ideas.core import market_data
    from trade_ideas.edge import leaders
    from trade_ideas.edge import scorecard

    path = Path(db_path)
    horizon = int(settings.edge()["scorecard_horizon"])
    outcomes = scorecard.compute_outcomes(scorecard.backtest_calls(path), market_data.load_bars(path), [horizon])
    return leaders.board(outcomes, today=datetime.fromisoformat(today).date(), days=days)


LEADER_DAYS = 30
VERDICTS = {"Follow": "✅ Follow", "Fade": "⛔ Fade", "Neutral": "➖ Neutral", "Insufficient data": "… not enough yet"}


def leaders_section(path: Path) -> None:
    """🏅 Last month's best authors, by the same scoring as the Author scorecard."""
    from trade_ideas.pages.edge import _common

    with st.expander(f"🏅 Best authors over the last {LEADER_DAYS} days"):
        try:
            board = _leaders(str(path), _common.bars_version(path), datetime.now().date().isoformat(), LEADER_DAYS)
        except Exception as error:  # noqa: BLE001 - a side panel must never break the page
            st.caption(f"Couldn't build the leaderboard ({error}).")
            return
        horizon = int(settings.edge()["scorecard_horizon"])
        if board.empty:
            st.caption(f"No author has 3 or more calls from the last {LEADER_DAYS} days whose {horizon}-day hold has "
                       "closed yet (or prices are missing: 🔄 Refresh all in the sidebar).")
            return
        st.caption(f"Calls posted in the last {LEADER_DAYS} days, each held {horizon} trading days "
                   f"({board.attrs.get('basis', 'excess vs benchmark')}, each call capped like the Author scorecard). "
                   f"Only calls whose hold has closed count, so the newest {horizon} trading days aren't in yet. "
                   "**All-time** is the author's verdict over every scored call: a good month from a Fade author is "
                   "more likely luck.")
        shown = board.assign(author=[_common.author_url(s, a) for s, a in zip(board["source"], board["author"])],
                             source=board["source"].map(lambda s: SOURCE_NAMES.get(s, s)),
                             hit_rate=board["hit_rate"] * 100, verdict=board["verdict"].map(lambda v: VERDICTS.get(v, v)))
        st.dataframe(shown, hide_index=True, width="stretch", column_order=[
            "author", "source", "calls", "avg_return_pct", "hit_rate", "best_ticker", "best_pct", "verdict"],
            column_config={
                "author": st.column_config.LinkColumn("author", display_text=r"https://(?:x|stocktwits)\.com/(.*)"),
                "avg_return_pct": st.column_config.NumberColumn("avg per call", format="%+.2f%%"),
                "hit_rate": st.column_config.ProgressColumn("hit rate", min_value=0.0, max_value=100.0, format="%.0f%%"),
                "best_ticker": st.column_config.TextColumn("best call"),
                "best_pct": st.column_config.NumberColumn("its return", format="%+.1f%%"),
                "verdict": st.column_config.TextColumn("all-time"),
            })


def main() -> None:
    if not st.session_state.get("_app_shell"):
        st.set_page_config(page_title="For you", page_icon="⭐", layout="wide")
    st.title("⭐ For you")
    st.caption(
        "Learns what you like from the posts you liked on X and Stocktwits, then picks recent feed posts you "
        "would probably like. It never likes anything for you (that breaks X's rules and would teach it its "
        "own guesses): open a post and like it yourself, or mark 👍 / 👎 here. The pipeline collects new "
        "likes and retrains on its own."
    )
    path = settings.database_path()
    metrics = status_section(path)
    actions(path, metrics)
    leaders_section(path)
    st.divider()
    if not metrics:
        st.info(f"No model yet. Click **Collect my likes**: it needs at least {settings.taste()['min_likes']} "
                "liked posts and some synced or scraped feed posts to compare them with.")
        return
    if (lift := taste.top_summary(metrics)[2]) is not None and lift < 1.5:
        st.warning("On held-back posts the model barely beats chance, so treat these picks as a weak hint. "
                   "More likes (and 👍 / 👎 here) improve it.")
    trained = metrics.get("sources") or list(likes.SOURCES)
    cfg = settings.taste()
    left, mid, right = st.columns([2, 2, 1])
    options = ["All"] + [SOURCE_NAMES[s] for s in trained]
    choice = left.segmented_control("Source", options, default="All", key="taste_source")
    days = mid.slider("Posted in the last (days)", 1, 14, int(cfg["lookback_days"]), key="taste_days")
    top = right.number_input("Show", 5, 100, int(cfg["top_n"]), step=5, key="taste_top")
    source = next((s for s, n in SOURCE_NAMES.items() if n == choice), None)
    filter_slot = st.container()
    missing = [SOURCE_NAMES[s] for s in likes.SOURCES if s not in trained]
    if missing:
        st.caption(f"No likes collected from {', '.join(missing)} yet, so its posts aren't scored.")
    hidden = taste.hidden_tickers(path)
    version = (*_version(path), tuple(hidden))
    in_window = _window_tickers(str(path), source, int(days), version)  # most mentioned first
    only = filter_slot.multiselect(
        "Show only tickers", list(dict.fromkeys([*st.session_state.get("taste_only", []), *in_window])),
        key="taste_only", accept_new_options=True, placeholder="All tickers",
        help="Only suggest posts that mention at least one of these. Lasts for this session.",
    )
    filter_slot.multiselect(
        "Hide tickers", list(dict.fromkeys([*hidden, *in_window])), default=hidden, key="taste_hidden",
        accept_new_options=True, placeholder="Pick or type a ticker, e.g. MU",
        on_change=_save_hidden, args=(path,),
        help="Posts that mention any of these are never suggested. Saved, so they stay hidden next time. "
             "This only filters the list; it doesn't teach the model anything.",
    )
    only = tuple(sorted({t.strip().lstrip("$").upper() for t in only if t.strip()}))
    picks = _suggestions(str(path), source, int(days), int(top), only, version)
    good, dismissed = taste.marked(path, "liked"), taste.marked(path, "dismiss")
    recommended, saved, hidden_tab = st.tabs(["Recommended", "👍 Good picks", f"👎 Hidden ({len(dismissed)})"])
    with recommended:
        if not picks:
            st.info("No new feed posts in that window that you haven't liked or dismissed"
                    + (f" mentioning {', '.join(only)}." if only else ", outside your hidden tickers."))
        moods = _moods(str(path))
        for index, item in enumerate(picks):
            suggestion_card(path, item, index, moods)
    with saved:
        st.caption(f"Your {len(good)} newest likes: posts you 👍 here and likes collected from X and Stocktwits. "
                   "A 👍 here can be removed; a like on X or Stocktwits changes only there.")
        if not good:
            st.info("No likes yet.")
        for item in good:
            marked_card(path, item)
    with hidden_tab:
        st.caption("Posts you marked 👎 Not for me. They teach the model 3x as dislikes; Undo shows one again.")
        if not dismissed:
            st.info("Nothing hidden.")
        for item in dismissed:
            marked_card(path, item)
    learned_section(path)
    st.divider()
    money_section(path)


main()
