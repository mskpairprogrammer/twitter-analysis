"""Combined > For you: posts the taste model thinks you'd like, learned from your X and Stocktwits likes.

It only suggests. Open a post and like it yourself: automated liking breaks X's rules and would
also teach the model from its own guesses instead of from you.
"""

from __future__ import annotations

import os
import subprocess
import sys
from contextlib import closing
from datetime import datetime
from pathlib import Path

import streamlit as st

from trade_ideas.core import analytics
from trade_ideas.taste import likes
from trade_ideas.core import medallion
from trade_ideas.core import settings
from trade_ideas.taste import taste
from trade_ideas.taste import taste_edge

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


def _version(path: Path) -> tuple:
    with closing(medallion.connect(path)) as db:
        taste.ensure_schema(db)
        return (
            db.execute("SELECT COALESCE(MAX(trained_at), '') FROM taste_models").fetchone()[0],
            db.execute("SELECT COUNT(*) FROM liked_posts").fetchone()[0],
            db.execute("SELECT COUNT(*) FROM taste_feedback").fetchone()[0],
            db.execute("SELECT COALESCE(MAX(created_at), '') FROM st_messages").fetchone()[0]
            if db.execute("SELECT name FROM sqlite_master WHERE name = 'st_messages'").fetchone() else "",
            db.execute("SELECT COALESCE(MAX(scraped_at), '') FROM bronze_tweets").fetchone()[0],
        )


def _save_hidden(path: Path) -> None:
    taste.set_hidden_tickers(path, st.session_state.get("taste_hidden", []))
    _suggestions.clear()


def collect_x(path: Path) -> str:
    """Run the X likes collector in its own process (it drives the saved browser profile)."""
    result = subprocess.run(
        [sys.executable, "-u", "-m", "trade_ideas.taste.likes", "--source", "x", "--headless"],
        cwd=str(settings.ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=20 * 60, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        env={**os.environ, "PYTHONUTF8": "1", "DB_PATH": str(path)},
    )
    lines = [line for line in (result.stdout + result.stderr).splitlines() if line.strip()]
    return lines[-1] if lines else f"exit {result.returncode}"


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
    if metrics and metrics.get("precision_at_10") is not None:
        cols[2].metric("Top-10 hit rate", f"{metrics['precision_at_10']:.0%}",
                       f"{metrics['lift_at_10']:.1f}x chance" if metrics.get("lift_at_10") else None,
                       help="On posts the model never saw (the newest 25% of your likes and feed): of its 10 "
                            "top picks, how many you had actually liked. Chance is the share of posts you like: "
                            f"{metrics['base_rate']:.0%}.")
        cols[3].metric("Ranking quality (AUC)", f"{metrics['auc']:.2f}",
                       help="Chance a post you liked scores above one you didn't, on held-back posts. "
                            "0.5 is a coin flip; 0.7+ is useful; 0.85+ is strong.")
    return metrics


def actions(path: Path, metrics: dict | None) -> None:
    collect, retrain, _ = st.columns([1.3, 1.2, 4])
    if collect.button("Collect my likes", key="taste_collect", type="primary",
                      help="Stocktwits from your public liked stream; X from x.com/<you>/likes in the saved "
                           "X browser (hidden). Only new likes are read."):
        with st.spinner("Reading your Stocktwits likes..."):
            st_result = likes.collect(path, ["stocktwits"], log=lambda _m: None)["stocktwits"]
        with st.spinner("Reading your X likes (about a minute)..."):
            try:
                x_note = collect_x(path)
            except subprocess.TimeoutExpired:
                x_note = "X: timed out"
        st.session_state["taste_note"] = (
            (f"Stocktwits: {st_result['new']} new" if st_result["status"] == "ok"
             else f"Stocktwits: {st_result['detail']}") + f" · {x_note}"
        )
        if taste.needs_training(path):
            _train(path)
        st.rerun()
    if retrain.button("Retrain now", key="taste_train", disabled=False):
        _train(path)
        st.rerun()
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


def suggestion_card(path: Path, item: dict, index: int) -> None:
    with st.container(border=True):
        head, score = st.columns([5, 1])
        who = f"@{item['author']}" if item["source"] == "x" else item["author"]
        head.markdown(f"**{who}** · {SOURCE_NAMES[item['source']]} · {_when(item['posted_at'])}")
        score.markdown(f"### {item['score']:.0%}", help="How much this looks like what you like (50% is neutral).")
        st.markdown(_plain(item["text"]))
        if item["reasons"]:
            st.caption(_plain("Why: " + " · ".join(item["reasons"])))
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
    if st.button("Test my taste", key="taste_money", help="Takes a minute or two; downloads missing prices."):
        with st.spinner("Pricing every call..."):
            edge = taste_edge.evaluate(path, fetch_prices=True)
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
    st.divider()
    if not metrics:
        st.info(f"No model yet. Click **Collect my likes**: it needs at least {settings.taste()['min_likes']} "
                "liked posts and some synced or scraped feed posts to compare them with.")
        return
    if metrics.get("lift_at_10") is not None and metrics["lift_at_10"] < 1.5:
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
        for index, item in enumerate(picks):
            suggestion_card(path, item, index)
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
