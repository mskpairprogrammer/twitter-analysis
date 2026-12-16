"""Combined > YouTube for you: new uploads from your subscriptions, ranked by what you like on YouTube.

Read-only: it reads your liked videos and subscriptions with the YouTube Data API and never likes
or changes anything. 👍 / 👎 here only teach this model.
"""

from __future__ import annotations

from contextlib import closing
from datetime import datetime, time, timedelta, timezone
from pathlib import Path

import pandas as pd
import streamlit as st

from trade_ideas.core import analytics
from trade_ideas.core import extractors
from trade_ideas.core import medallion
from trade_ideas.core import settings
from trade_ideas.youtube import yt_client
from trade_ideas.youtube import yt_judge
from trade_ideas.youtube import yt_people
from trade_ideas.youtube import yt_rerank
from trade_ideas.youtube import yt_store
from trade_ideas.youtube import yt_summary
from trade_ideas.youtube import yt_taste
from trade_ideas.taste import taste
from trade_ideas.ui import bg_ui

SETUP = """
**One-time setup** (free, about 5 minutes; only you can do it, because it is your Google account):

1. Open [Google Cloud Console](https://console.cloud.google.com/), create a project and enable **YouTube Data API v3**.
2. **APIs & Services › OAuth consent screen**: choose *External*, fill in the app name, and add your
   Google address under **Test users**.
3. **Credentials › Create credentials › OAuth client ID › Desktop app**, then **Download JSON**.
4. Add its ID and secret to the `.env` file in the project folder, then restart the app:

   ```
   YOUTUBE_CLIENT_ID=1234-abc.apps.googleusercontent.com
   YOUTUBE_CLIENT_SECRET=GOCSPX-...
   ```

   (Saving the downloaded JSON as `{secret}` works too.)

The app asks only for read-only access (`youtube.readonly`). `.env` and the sign-in token stay on
this PC and are git-ignored.
"""


def _when(stamp: str | None) -> str:
    if not stamp:
        return ""
    zone = analytics._zone(settings.display_timezone())
    return datetime.fromisoformat(stamp.replace("Z", "+00:00")).astimezone(zone).strftime("%b %d %I:%M %p")


def _duration(seconds: int | None) -> str:
    if not seconds:
        return ""
    hours, rest = divmod(int(seconds), 3600)
    return f"{hours}:{rest // 60:02d}:{rest % 60:02d}" if hours else f"{rest // 60}:{rest % 60:02d}"


def _version(path: Path) -> tuple:
    with closing(medallion.connect(path)) as db:
        yt_taste.ensure_schema(db)
        yt_rerank.ensure_schema(db)
        return tuple(db.execute(sql).fetchone()[0] for sql in (
            "SELECT COALESCE(MAX(trained_at), '') FROM yt_models",
            "SELECT COUNT(*) FROM yt_feedback",
            "SELECT COUNT(*) FROM yt_feed",
            "SELECT COUNT(*) FROM yt_markets",
            "SELECT COALESCE(MAX(at), '') FROM yt_rerank_cache",
        ))


@st.cache_data(ttl=600, show_spinner=False)
def _suggestions(db_path: str, days: int, top: int, version: tuple) -> list[dict]:
    del version  # cache key only: a new model, sync or verdict refreshes the list
    return yt_taste.suggestions(Path(db_path), days=days, top=top)


def _sign_in_button(label: str, key: str, primary: bool) -> None:
    numbers = yt_client.clients() or [1]
    client = numbers[0]
    if len(numbers) > 1:
        client = st.selectbox("OAuth client", numbers, key=f"{key}_client",
                              format_func=lambda n: "YOUTUBE_CLIENT_ID" if n == 1 else f"YOUTUBE_CLIENT_ID_{n}",
                              help="The .env client this account signs in with (each Google Cloud project's "
                                   "test users can use only its own client).")
    if st.button(label, type="primary" if primary else "secondary", key=key,
                 help="A Google window opens in your browser: pick the account to add."):
        try:
            with st.spinner("Waiting for you to finish signing in in the browser..."):
                name = yt_client.sign_in(client)
        except Exception as error:  # noqa: BLE001 - show any sign-in problem on the page
            st.error(f"Sign-in didn't finish: {error}")
            return
        st.toast(f"Added {name}. Click Sync now to read its likes.")
        st.rerun()


def connection_section(path: Path) -> bool:
    """Setup help, sign-in and the list of accounts; True once at least one account is signed in."""
    if not yt_client.has_client():
        st.markdown(SETUP.format(secret=yt_client.client_secret_file().name))
        return False
    names = yt_client.accounts()
    if not names:
        st.success("Found your OAuth client. Sign in with each YouTube account whose likes should count.")
        _sign_in_button("Sign in with Google", "yt_sign_in", primary=True)
        return False
    likes = yt_taste.likes_by_account(path)
    with st.expander(f"YouTube accounts: {len(names)}", expanded=False):
        st.caption("Likes and subscriptions from every account are pooled into one model and one list. "
                   "Another Google account must also be a test user on the OAuth consent screen.")
        for name in names:
            left, right = st.columns([4, 1])
            left.write(f"**{name}**: {likes.get(name, 0)} liked videos")
            if right.button("Sign out", key=f"yt_out_{name}"):
                yt_client.sign_out(name)
                st.rerun()
        _sign_in_button("Add another account", "yt_add", primary=False)
    return True


RECENT_SYNC_MINUTES = 3


def _recently_synced(path: Path) -> bool:
    """A sync finished moments ago: Streamlit queues repeated clicks, and they shouldn't each sync again."""
    with closing(medallion.connect(path)) as db:
        last = yt_store.last_sync(db)
    if not last or last["status"] != "ok":
        return False
    age = datetime.now(timezone.utc) - datetime.fromisoformat(last["at"])
    return age < timedelta(minutes=RECENT_SYNC_MINUTES)


PENDING_SYNC = "yt_pending_sync"   # session key: a sync the buttons asked for, started once the page is drawn
SYNC_JOB = "youtube_sync"          # the background job (trade_ideas.core.bg_jobs)


def run_pending_sync(path: Path, slot) -> None:
    """Start the sync a button asked for, in the background, then show its progress (after the page is drawn,
    so the old data stays in view; leaving the page doesn't stop it)."""
    full = st.session_state.pop(PENDING_SYNC, None)
    if full is not None:
        if not full and _recently_synced(path):
            slot.info(f"Synced less than {RECENT_SYNC_MINUTES} minutes ago, so this click was skipped.")
        else:
            bg_ui.start(path, SYNC_JOB, {"full": full})
    bg_ui.show(path, SYNC_JOB, "Syncing YouTube…", on_done=_suggestions.clear, where=slot)
    if not bg_ui.running(path, SYNC_JOB):
        with slot:
            _other_sync(path, _last_sync_id(path))



def _last_sync_id(path: Path) -> int:
    with closing(medallion.connect(path)) as db:
        return yt_store.last_sync_id(db)


@st.fragment(run_every=10)
def _other_sync(path: Path, shown: int) -> None:
    """A sync this page didn't start (the pipeline's, another window's): say so while it runs, and refresh the page
    when it finishes. `shown` is the last finished sync when the page was drawn."""
    if _last_sync_id(path) != shown:
        _suggestions.clear()
        st.rerun()
    if yt_store.sync_running(path):
        st.info("🔄 A YouTube sync is running in the background (the pipeline's or another window's); "
                "this page refreshes when it finishes.")


def status_section(path: Path) -> tuple[dict | None, object]:
    """Counts, last sync and the sync buttons; returns the metrics and the slot the sync progress goes in."""
    counts = yt_taste.counts(path)
    metrics = yt_taste.load_metrics(path)
    cols = st.columns(5)
    cols[0].metric("Liked videos", counts["likes"])
    cols[1].metric("Subscriptions", counts["channels"])
    cols[2].metric("Uploads seen", counts["uploads"])
    cols[3].metric("About markets", counts["markets"])
    top_k, _, lift = taste.top_summary(metrics)
    cols[4].metric(f"Top-{top_k} vs chance", f"{lift:.1f}x" if lift else "—",
                   help=f"On the newest liked videos it never saw, how much more often its top {top_k} were likes "
                        "than a random pick. Near 1x: it hasn't learned your taste yet.")
    with closing(medallion.connect(path)) as db:
        last = yt_store.last_sync(db)
    if last:
        st.caption(f"Last sync {_when(last['at'])}: {last['status']}"
                   + (f" ({last['detail']})" if last.get("detail") else ""))
    a, b, c, _ = st.columns([1, 1, 1.3, 2])
    if a.button("Sync now", type="primary", key="yt_sync"):
        st.session_state[PENDING_SYNC] = False
    if b.button("Backfill likes", key="yt_full", help="Page through all your older likes (once is enough)."):
        st.session_state[PENDING_SYNC] = True
    missing_gemini = extractors.missing_key("gemini")
    if c.button(
        "✨ Rerank with Gemini",
        key="yt_rerank",
        disabled=bool(missing_gemini) or metrics is None or bg_ui.running(path, "youtube_rerank"),
        help="Stage-2 Gemini reranker: scores top candidates in one call to demote clickbait/promo.",
    ):
        bg_ui.start(path, "youtube_rerank", {"force": True})
    bg_ui.show(path, "youtube_rerank", "Reranking top YouTube candidates with Gemini…", on_done=_suggestions.clear)
    return metrics, st.container()


ARROWS = {"bullish": "🔺", "bearish": "🔻", "neutral": "➖"}


def _clock(seconds: int) -> str:
    hours, rest = divmod(max(int(seconds or 0), 0), 3600)
    return f"{hours}:{rest // 60:02d}:{rest % 60:02d}" if hours else f"{rest // 60}:{rest % 60:02d}"


def _tags(summary: dict) -> str:
    """S&P 500 🔺 · NVDA 🔻 ...: the instruments the video takes a side on."""
    seen, parts = set(), []
    for item in summary.get("takeaways") or []:
        arrow = ARROWS.get(item.get("direction", ""))
        label = yt_summary.NAMES.get(item.get("symbol", ""), item.get("symbol") or "")
        if arrow and label and label not in seen:
            seen.add(label)
            parts.append(f"{label} {arrow}")
    return " · ".join(parts)


def summary_block(container, path: Path, item: dict, summary: dict | None, key: str) -> None:
    """Direction tags and an expandable Overview + Key takeaways (with timestamp links), or a Summarize button."""
    if summary and summary["status"] == "ok":
        line = _tags(summary)
        if summary.get("promo"):
            line += (" · " if line else "") + f"*promo: {summary['promo']}*"
        if line:
            container.markdown(line)
        with container.expander("Summary", expanded=False):
            st.markdown(f"**Overview:** {summary['overview']}")
            if summary["takeaways"]:
                st.markdown("**Key takeaways:**")
            for point in summary["takeaways"]:
                direction = point.get("direction")
                view = f" ({direction})" if direction in ("bullish", "bearish", "neutral") else ""
                start, end = int(point.get("start_s") or 0), int(point.get("end_s") or 0)
                stamp = (f" [{_clock(start)}–{_clock(end)}]({item['url']}&t={start}s)" if end > start
                         else f" [{_clock(start)}]({item['url']}&t={start}s)")
                st.markdown(f"- **{point['instrument']}{view}:** {point['text']}{stamp}")
        return
    if summary and summary["status"] == "no_transcript":
        container.caption("No captions found yet.")
        button_label = "🔄 Retry captions"
    elif summary and summary["status"] == "error":
        container.caption(f"Summary failed: {yt_summary.friendly_error(summary.get('error'))}")
        button_label = "📝 Retry summary"
    else:
        button_label = "📝 Summarize"
    if summary and summary["status"] in ("error", "no_transcript") and container.button(
            "🖥️ Summarize on this PC", key=f"yt_sum_local_{key}",
            help="In the background: captions or the audio transcribed here, then the local model writes the "
                 "summary (a few minutes, free; less exact than Gemini). Progress is in Background jobs."):
        bg_ui.start(path, "youtube_summary", {"video_ids": [item["video_id"]], "engine": "local"})
        st.rerun()  # the progress box sits at the top of the page
    if container.button(button_label, key=f"yt_sum_{key}",
                        help="Read the captions and summarize them with Gemini (the transcript is sent to Google). "
                             "Without captions, Gemini watches the video instead (about 20-60 seconds)."):
        with st.spinner("Summarizing (if YouTube blocks the captions, Gemini watches the video; up to a minute)..."):
            try:
                yt_summary.summarize_video(path, item["video_id"],
                                           engine=settings.youtube().get("summary_button_engine", "gemini"))
            except yt_summary.TranscriptBlocked as blocked:
                st.warning(str(blocked).capitalize() + " and the video is too long for Gemini to watch "
                           "(summary_video_max_minutes). Try again later."
                           if settings.youtube().get("summary_from_video", True) else
                           str(blocked).capitalize() + ". Try again later.")
                return
            except Exception as error:  # noqa: BLE001 - show any API/network problem cleanly on the page
                st.error(f"Could not summarize video: {error}")
                return
        st.rerun()


def alignment_section(path: Path) -> None:
    """Instruments where at least two channels take the same side in the alignment window."""
    cfg = settings.youtube()
    found = yt_summary.alignment(path)
    hours = int(cfg["align_hours"])
    if not found:
        st.caption(f"Channels in agreement: none in the last {hours} hours. It needs summarized videos from "
                   f"at least {cfg['align_min_channels']} channels taking the same side on one instrument.")
        return
    with st.expander(f"🤝 Channels in agreement (last {hours} hours): "
                     + ", ".join(f"{a['name']} {ARROWS[a['direction']]}" for a in found), expanded=True):
        _agreement_list(found)


def _agreement_list(found: list[dict]) -> None:
    for item in found:
        against = f", {len(item['against'])} disagree ({', '.join(item['against'])})" if item["against"] else ""
        st.markdown(f"**{item['name']} {item['direction']} {ARROWS[item['direction']]}**: "
                    f"{len(item['channels'])} channels{against}")
        for video in item["videos"]:
            st.markdown(f"- [{video['title']}]({video['url']}) · {video['channel']} · {_when(video['published_at'])}")


def history_section(path: Path) -> None:
    """Replay the agreement panel at a past moment, and list the alignment alerts sent so far."""
    hours = int(settings.youtube()["align_hours"])
    zone = analytics._zone(settings.display_timezone())
    with st.expander("📜 Past agreements"):
        left, right = st.columns(2)
        day = left.date_input("As of date", value=datetime.now(zone).date() - timedelta(days=1), key="yt_hist_day")
        clock = right.time_input("As of time", value=time(16, 0), key="yt_hist_time")
        moment = datetime.combine(day, clock, tzinfo=zone)
        found = yt_summary.alignment(path, now=moment)
        st.caption(f"What the panel showed at {moment.strftime('%b %d %I:%M %p')}: "
                   f"videos from the {hours} hours before then.")
        if found:
            _agreement_list(found)
        else:
            st.caption("No channels in agreement then.")
        sent = yt_summary.alert_history(path)
        st.markdown("**Alerts sent**")
        if not sent:
            st.caption("None yet.")
        for alert in sent:
            st.markdown(f"- {_when(alert['at'])} · **{alert['name']} {alert['direction']} "
                        f"{ARROWS.get(alert['direction'], '')}** · {len(alert['channels'])} channels: "
                        + ", ".join(alert["channels"]))


def marked_card(path: Path, item: dict, verdict: str, summary: dict | None = None) -> None:
    with st.container(border=True):
        pic, body = st.columns([1, 5])
        if item.get("thumbnail"):
            pic.image(item["thumbnail"], width="stretch")
        body.markdown(f"**[{item['title']}]({item['url']})**")
        liked_only = item.get("youtube_like") and verdict == "liked" and not item.get("marked_here", True)
        when = f"liked on YouTube, found {_when(item.get('marked_at'))}" if liked_only else f"marked {_when(item.get('marked_at'))}"
        body.caption(" · ".join(part for part in (
            item["channel"], _when(item.get("published_at")) if liked_only else "", _duration(item.get("duration_s")),
            when, "❤️ liked on YouTube" if item.get("youtube_like") and not liked_only else "") if part))
        if verdict == "liked" and settings.youtube()["summaries"]:
            summary_block(body, path, item, summary, f"good_{item['video_id']}")
        if liked_only:
            return  # read-only: unlike it on YouTube to drop it from here
        label = "Remove from good picks" if verdict == "liked" else "Undo: show it again"
        if body.button(label, key=f"yt_undo_{verdict}_{item['video_id']}"):
            yt_taste.unmark(path, item["video_id"])
            _suggestions.clear()
            st.rerun()


def video_card(path: Path, item: dict, summary: dict | None = None) -> None:
    vid = item["video_id"]
    with st.container(border=True):
        pic, body = st.columns([1, 3])
        if item.get("thumbnail"):
            pic.image(item["thumbnail"], width="stretch")
        head, score = body.columns([5, 1.3], vertical_alignment="center")
        head.markdown(f"**[{item['title']}]({item['url']})**")
        score.markdown(f"### {item['score']:.0%}",
                       help="How much this looks like the videos you like (50% is neutral).")
        body.caption(" · ".join(part for part in (
            item["channel"], _when(item.get("published_at")), _duration(item.get("duration_s")),
            "⭐ favorite channel" if item.get("favorite") else "",
            f"🎯 {item['person']}" if item.get("person") else "") if part))
        if item.get("rerank_reason"):
            body.caption(f"✨ Gemini: {item['rerank_reason']}")
        if item.get("reasons"):
            body.caption("Because: " + ", ".join(item["reasons"]))
        if settings.youtube()["summaries"]:
            summary_block(body, path, item, summary, vid)
        yes, no, _ = body.columns([1, 1, 2])
        if yes.button("👍 Good pick", key=f"yt_yes_{vid}", help="Learn from it as a like."):
            yt_taste.mark(path, vid, "liked")
            _suggestions.clear()
            st.rerun()
        if no.button("👎 Not for me", key=f"yt_no_{vid}", help="Hide it and learn from it (counts 3x)."):
            yt_taste.mark(path, vid, "dismiss")
            _suggestions.clear()
            st.rerun()


def main() -> None:
    st.title("📺 YouTube for you")
    st.caption("New uploads from your subscriptions, ranked by the videos you like. "
               + ("Only videos about trading, investing, markets or the economy are suggested. "
                  if settings.youtube()["markets_only"] else "")
               + "Read-only: nothing is liked or changed on YouTube.")
    path = settings.database_path()
    if not connection_section(path):
        return
    metrics, slot = status_section(path)
    bg_ui.show(path, "youtube_summary", "📝 Summarizing")
    feed_section(path, metrics)
    run_pending_sync(path, slot)


def _fmt_pct(value: float | None) -> str:
    return f"{value:.0%}" if value is not None else "—"


def judge_tab(path: Path, cfg: dict) -> None:
    st.caption(
        "Blind LLM-as-a-Judge audit of the YouTube selection model: shuffles top model-selected uploads with "
        "skipped uploads from the same window, hides the model's scores, and grades each video (1–5) against "
        "your likes, favorites, and dismissals to measure precision, lift, false positives, and missed gems."
    )
    missing = extractors.missing_key("gemini")
    default_model = yt_judge.resolve_judge_model()
    model_options = list(dict.fromkeys([default_model, *settings.gemini_chat_models()]))

    c1, c2, c3, c4, c5 = st.columns([1.2, 1, 1, 1.8, 1.3], vertical_alignment="bottom")
    days = c1.number_input("Lookback (days)", 1, 30, int(cfg["lookback_days"]), key="yt_judge_days")
    n_selected = c2.number_input("Top picks", 3, 30, int(cfg["judge_selected"]), key="yt_judge_selected")
    n_skipped = c3.number_input("Skipped sample", 0, 20, int(cfg["judge_skipped"]), key="yt_judge_skipped")
    chosen_model = c4.selectbox("Judge model", model_options, index=0, key="yt_judge_model")
    if c5.button("⚖️ Run AI Judge", type="primary", key="yt_judge_run", width="stretch",
                 disabled=bool(missing) or bg_ui.running(path, "youtube_judge")):
        bg_ui.start(path, "youtube_judge", {"days": int(days), "n_selected": int(n_selected),
                                            "n_skipped": int(n_skipped), "model": chosen_model})
    bg_ui.show(path, "youtube_judge", f"Judging {int(n_selected)} selected + {int(n_skipped)} skipped videos…")
    if missing:
        st.warning(f"Set `{missing}` in `.env` to run the AI Judge.")

    latest = yt_judge.load_run(path)
    if latest is None:
        st.info("No AI Judge evaluation run yet. Click **⚖️ Run AI Judge** above to audit the current model.")
        return

    corr_text = f" · Rank correlation: **{latest['rank_corr']:+.2f}**" if latest["rank_corr"] is not None else ""
    st.caption(
        f"Latest audit: **{_when(latest['created_at'])}** · Judge: `{latest['model']}` · "
        f"Window: {latest['lookback_days']}d · {latest['selected_count']} selected vs. {latest['skipped_count']} skipped"
        f"{corr_text}"
    )

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Selected avg", f"{latest['selected_avg']:.2f} / 5" if latest["selected_avg"] is not None else "—")
    k2.metric("Skipped avg", f"{latest['skipped_avg']:.2f} / 5" if latest["skipped_avg"] is not None else "—")
    k3.metric(
        "Selection lift",
        f"{latest['lift']:+.2f}" if latest["lift"] is not None else "—",
        help="Selected avg minus Skipped avg (> 0 means the model beats random selection).",
    )
    k4.metric("Precision (≥4/5)", _fmt_pct(latest["precision_good"]))
    k5.metric("False positives (≤2/5)", _fmt_pct(latest["false_positive_rate"]))
    k6.metric("Missed gems (≥4/5)", _fmt_pct(latest["missed_gem_rate"]))

    if latest["diagnosis"] or latest["recommendations"]:
        with st.container(border=True):
            if latest["diagnosis"]:
                st.markdown(f"**Model diagnosis:** {latest['diagnosis']}")
            if latest["recommendations"]:
                st.markdown("**Suggested improvements:**")
                for rec in latest["recommendations"]:
                    st.markdown(f"- {rec}")

    items = latest["items"]
    false_positives = [i for i in items if i["bucket"] == "selected" and i["judge_score"] <= 2]
    missed_gems = [i for i in items if i["bucket"] == "skipped" and i["judge_score"] >= 4]

    left_col, right_col = st.columns(2)
    with left_col:
        st.markdown(f"#### ⚠️ False positives ({len(false_positives)})")
        if not false_positives:
            st.caption("None — no model-selected videos were rated ≤ 2/5.")
        for item in false_positives:
            with st.container(border=True):
                st.markdown(
                    f"**[{item['title']}]({item['url']})** · {item['channel']} "
                    f"(model #{item['model_rank']} `{item['model_score']:.0%}`, judge **{item['judge_score']}/5**)"
                )
                st.caption(item["reason"])
                if st.button("👎 Mark Not for me", key=f"yt_j_fp_{item['video_id']}"):
                    yt_taste.mark(path, item["video_id"], "dismiss")
                    _suggestions.clear()
                    st.rerun()

    with right_col:
        st.markdown(f"#### 💎 Missed gems ({len(missed_gems)})")
        if not missed_gems:
            st.caption("None — no skipped videos were rated ≥ 4/5.")
        for item in missed_gems:
            with st.container(border=True):
                st.markdown(
                    f"**[{item['title']}]({item['url']})** · {item['channel']} "
                    f"(model #{item['model_rank']} `{item['model_score']:.0%}`, judge **{item['judge_score']}/5**)"
                )
                st.caption(item["reason"])
                if st.button("👍 Mark Good pick", key=f"yt_j_mg_{item['video_id']}"):
                    yt_taste.mark(path, item["video_id"], "liked")
                    _suggestions.clear()
                    st.rerun()

    if items:
        with st.expander(f"All judged videos ({len(items)})", expanded=False):
            frame = pd.DataFrame(items)[
                [
                    "bucket", "model_rank", "model_score", "judge_score", "taste_fit",
                    "signal_quality", "non_promo", "verdict", "channel", "title", "reason", "url",
                ]
            ].assign(model_score=lambda f: f["model_score"].astype(float) * 100)
            st.dataframe(
                frame,
                hide_index=True,
                width="stretch",
                column_config={
                    "model_score": st.column_config.NumberColumn("model %", format="%.0f%%"),
                    "judge_score": st.column_config.NumberColumn("judge /5", format="%d"),
                    "url": st.column_config.LinkColumn("watch", display_text="open"),
                },
            )

    history = yt_judge.recent_runs(path)
    if len(history) > 1:
        with st.expander(f"Past AI Judge runs ({len(history)})", expanded=False):
            hframe = pd.DataFrame(history).assign(
                created_at=lambda f: f["created_at"].map(_when),
                precision_good=lambda f: f["precision_good"].map(lambda v: v * 100 if pd.notna(v) else None),
                false_positive_rate=lambda f: f["false_positive_rate"].map(lambda v: v * 100 if pd.notna(v) else None),
                missed_gem_rate=lambda f: f["missed_gem_rate"].map(lambda v: v * 100 if pd.notna(v) else None),
            )[
                [
                    "created_at", "model", "lookback_days", "selected_count", "skipped_count",
                    "selected_avg", "skipped_avg", "lift", "precision_good",
                    "false_positive_rate", "missed_gem_rate", "rank_corr",
                ]
            ]
            st.dataframe(
                hframe,
                hide_index=True,
                width="stretch",
                column_config={
                    "precision_good": st.column_config.NumberColumn("precision %", format="%.0f%%"),
                    "false_positive_rate": st.column_config.NumberColumn("false pos %", format="%.0f%%"),
                    "missed_gem_rate": st.column_config.NumberColumn("missed gems %", format="%.0f%%"),
                },
            )


def feed_section(path: Path, metrics: dict | None) -> None:
    """The warning, tabs and video cards, drawn from the data as it stands (also while a sync runs)."""
    if metrics is None:
        st.info(f"No model yet. Click **Sync now**: it needs at least {settings.youtube()['min_likes']} liked "
                "videos and some subscription uploads you haven't liked to compare them with.")
        return
    if (lift := taste.top_summary(metrics)[2]) is not None and lift < 1.5:
        st.warning("On held-back videos the model barely beats chance, so treat these picks as a weak hint.")
    cfg = settings.youtube()
    good, hidden = yt_taste.good_picks(path), yt_taste.marked(path, "dismiss")
    names = yt_people.people()
    recommended, saved, dismissed, judge, *who = st.tabs(
        ["Recommended", f"👍 Good picks ({len(good)})", f"👎 Hidden ({len(hidden)})", "⚖️ AI Judge"]
        + (["🎯 People"] if names else [])
    )
    with recommended:
        left, right = st.columns([3, 1])
        days = left.slider("Uploaded in the last (days)", 1, 30, int(cfg["lookback_days"]), key="yt_days")
        top = right.number_input("Show", 5, 100, int(cfg["top_n"]), step=5, key="yt_top")
        picks = _suggestions(str(path), int(days), int(top), _version(path))
        if cfg["summaries"]:
            alignment_section(path)
            history_section(path)
        if not picks:
            st.info("No new uploads in that window that you haven't liked or dismissed.")
        summaries = yt_summary.load(path, [p["video_id"] for p in picks]) if cfg["summaries"] else {}
        for item in picks:
            video_card(path, item, summaries.get(item["video_id"]) if cfg["summaries"] else None)
    with saved:
        days = int(cfg["liked_in_good_picks_days"])
        st.caption("Videos you marked 👍 Good pick" + (f", plus ❤️ videos you liked on YouTube from the last {days} days"
                                                    if days > 0 else "") + ", newest first. They teach the model as likes.")
        if not good:
            st.info("Nothing here yet: 👍 a recommendation to keep it.")
        kept = yt_summary.load(path, [g["video_id"] for g in good]) if good and cfg["summaries"] else {}
        for item in good:
            marked_card(path, item, "liked", kept.get(item["video_id"]))
    with dismissed:
        st.caption("Videos you marked 👎 Not for me. They teach the model 3x as dislikes; Undo shows one again.")
        if not hidden:
            st.info("Nothing hidden.")
        for item in hidden:
            marked_card(path, item, "dismiss")
    with judge:
        judge_tab(path, cfg)
    if who:
        with who[0]:
            people_tab(path, names)


@st.cache_data(show_spinner=False)
def _match_scores(db_path: str, video_ids: tuple[str, ...], version: tuple) -> dict:
    return yt_taste.match_scores(Path(db_path), list(video_ids))


PEOPLE_RANGES = {"30 days": 30, "90 days": 90, "1 year": 365, "2 years": 730, "All": None}


@st.cache_data(ttl=6 * 3600, show_spinner="Loading prices for the calls...")
def _call_prices(symbols: tuple[str, ...]) -> dict:
    return yt_people.price_history(list(symbols))


def people_tab(path: Path, names: list[str]) -> None:
    """A favorite person's videos over any date range, their summaries, and their calls against prices."""
    cfg = settings.youtube()
    top = st.columns([2, 2, 2, 1, 2], vertical_alignment="bottom")
    name = top[0].selectbox("Person", names, key="yt_person") if len(names) > 1 else names[0]
    span = top[1].selectbox("Uploaded in the last", list(PEOPLE_RANGES), index=2, key="yt_person_range")
    order = top[2].selectbox("Sort by", ["Best match", "Newest"], key="yt_person_sort",
                             help="Best match: highest % first, as on Recommended.")
    shorts = top[3].toggle("Shorts", key="yt_person_shorts", help="Also show clips under 3 minutes.")
    top[4].link_button(f"🔎 {name} on YouTube", yt_people.search_url(name), width="stretch",
                       help="YouTube's own search for the name, newest first.")
    items = yt_people.videos(path, name, days=PEOPLE_RANGES[span], shorts=shorts)
    match = _match_scores(str(path), tuple(i["video_id"] for i in items), _version(path))
    if order == "Best match":
        items = sorted(items, key=lambda i: match.get(i["video_id"], 0.0), reverse=True)
    st.caption(f"Videos naming {name} in the title or description, from any channel (liked ones "
               "included). Each sync looks for new ones; older ones come from **Find older videos**.")

    done = yt_people.backfilled(path, name)
    summaries = yt_summary.load(path, [i["video_id"] for i in items]) if items else {}
    missing = [i for i in items if (summaries.get(i["video_id"]) or {}).get("status") != "ok"]
    left, right = st.columns(2)
    if left.button("🕰️ Find older videos (2 years)" if done is None else "🕰️ Search again (2 years)",
                   key="yt_person_backfill", width="stretch",
                   help="Searches YouTube month by month: about 2,400 of your 10,000 daily quota units. "
                        + (f"Last done {_when(done['at'])}: {done['found']} found." if done else "")):
        bg_ui.start(path, "youtube_people", {"name": name, "backfill": True, "months": 24})
    if right.button(f"📝 Summarize {len(missing)} not summarized yet", key="yt_person_summarize",
                    width="stretch", disabled=not missing,
                    help=("On this PC: captions when YouTube allows, otherwise the audio is transcribed here, and "
                          f"{cfg.get('summary_local_model')} writes the summary (a few minutes per video, free)."
                          if cfg.get("summary_engine") == "local" else
                          "Captions when YouTube allows, otherwise Gemini watches the video "
                          "(about 5,500 tokens per minute of video).")):
        bg_ui.start(path, "youtube_people", {"name": name, "summarize": True, "days": PEOPLE_RANGES[span]})
    bg_ui.show(path, "youtube_people", "🎯 Favorite people", on_done=lambda: _call_prices.clear())

    found = yt_people.calls(path, items)
    st.subheader(f"{name}'s calls")
    if not found:
        st.caption("No bullish or bearish calls yet: they come from the summaries of videos with the name in the "
                   "title (a description mention is often someone else quoting them).")
    else:
        record = yt_people.track_record(found, _call_prices(tuple(sorted({c["symbol"] for c in found}))))
        scored = [r for r in record if r["right"] is not None]
        if scored:
            hits = sum(r["right"] for r in scored)
            st.markdown(f"**{hits} of {len(scored)}** calls have gone the called way so far "
                        f"(from the close on the video's day to the latest close).")
        table = pd.DataFrame([{
            "Date": (r["published_at"] or "")[:10], "Instrument": r["name"],
            "Call": ARROWS.get(r["direction"], "") + " " + r["direction"],
            "1 month": r["month_pct"], "Since": r["now_pct"],
            "So far": "—" if r["right"] is None else ("✅" if r["right"] else "❌"),
            "What was said": r["text"], "Video": f"{r['url']}&t={r['start_s']}s",
        } for r in record])
        st.dataframe(table, hide_index=True, width="stretch", column_config={
            "1 month": st.column_config.NumberColumn(format="%+.1f%%"),
            "Since": st.column_config.NumberColumn(format="%+.1f%%"),
            "Video": st.column_config.LinkColumn(display_text="▶ watch"),
        })
        st.caption("A call is right so far when the price moved its way from the close on the video's day; long "
                   "calls (\"a crash next spring\") can look wrong for months before they play out.")

    st.subheader(f"Videos ({len(items)})")
    if not items:
        st.info(f"No stored videos naming {name} in that range. Try a longer range or **Find older videos**.")
    for item in items:
        with st.container(border=True):
            pic, body = st.columns([1, 4])
            if item.get("thumbnail"):
                pic.image(item["thumbnail"], width="stretch")
            head, score = body.columns([5, 1.3], vertical_alignment="center")
            head.markdown(f"**[{item['title']}]({item['url']})**")
            if item["video_id"] in match:
                score.markdown(f"### {match[item['video_id']]:.0%}",
                               help="How much this looks like the videos you like (50% is neutral), as on Recommended.")
            body.caption(" · ".join(part for part in (
                item["channel"], _when(item.get("published_at")), _duration(item.get("duration_s")),
                "❤️ liked on YouTube" if item["youtube_like"] else "",
                "" if item["in_title"] else "mentioned in the description") if part))
            if cfg["summaries"]:
                summary_block(body, path, item, summaries.get(item["video_id"]), f"person_{item['video_id']}")


main()
