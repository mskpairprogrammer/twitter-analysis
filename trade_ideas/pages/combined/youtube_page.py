"""Combined > YouTube for you: new uploads from your subscriptions, ranked by what you like on YouTube.

Read-only: it reads your liked videos and subscriptions with the YouTube Data API and never likes
or changes anything. 👍 / 👎 here only teach this model.
"""

from __future__ import annotations

from contextlib import closing
from datetime import datetime, time, timedelta, timezone
from pathlib import Path

import streamlit as st

from trade_ideas.core import analytics
from trade_ideas.core import medallion
from trade_ideas.core import settings
from trade_ideas.youtube import yt_client
from trade_ideas.youtube import yt_store
from trade_ideas.youtube import yt_summary
from trade_ideas.youtube import yt_taste
from trade_ideas.taste import taste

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
        return tuple(db.execute(sql).fetchone()[0] for sql in (
            "SELECT COALESCE(MAX(trained_at), '') FROM yt_models",
            "SELECT COUNT(*) FROM yt_feedback",
            "SELECT COUNT(*) FROM yt_feed",
            "SELECT COUNT(*) FROM yt_markets",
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


PENDING_SYNC = "yt_pending_sync"   # session key: a sync the buttons asked for, run once the page is drawn
SYNC_NOTE = "yt_sync_note"         # session key: (kind, text) shown after the refresh that follows a sync


def _sync(path: Path, *, full: bool) -> None:
    """Sync and retrain; the outcome is kept for the refreshed page, since the rerun clears this one."""
    if not full and _recently_synced(path):
        st.session_state[SYNC_NOTE] = ("info", f"Synced less than {RECENT_SYNC_MINUTES} minutes ago, "
                                               "so this click was skipped.")
        return
    with st.status("Syncing YouTube... (the page below shows the data from before this sync)",
                   expanded=True) as box:
        try:
            result = yt_store.sync(path, full=full, log=box.write)
        except yt_store.SyncBusy as error:
            box.update(label="Already syncing", state="complete")
            st.session_state[SYNC_NOTE] = ("info", str(error).capitalize() + ".")
            return
        except yt_client.NotSignedIn as error:
            box.update(label="Sign in again", state="error")
            st.session_state[SYNC_NOTE] = ("error", str(error))
            return
        except Exception as error:  # noqa: BLE001
            box.update(label="Sync failed", state="error")
            st.session_state[SYNC_NOTE] = ("error", f"Sync failed: {type(error).__name__}: {error}")
            return
        try:
            metrics = yt_taste.train(path, log=box.write)
            trained = f"model trained on {metrics['positives']} liked videos"
        except ValueError as reason:
            trained = f"not trained yet: {reason}"
        label = f"Synced: {result['new_likes']} new likes, {result['new_uploads']} new uploads"
        box.update(label=label, state="complete")
    st.session_state[SYNC_NOTE] = ("success", f"{label}; {trained}.")
    _suggestions.clear()


def run_pending_sync(path: Path, slot) -> None:
    """Run the sync a button asked for, after the rest of the page is drawn, so the old data stays in view."""
    full = st.session_state.pop(PENDING_SYNC, None)
    if full is None:
        return
    with slot:
        _sync(path, full=full)
    st.rerun()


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
    a, b, _ = st.columns([1, 1, 3])
    if a.button("Sync now", type="primary", key="yt_sync"):
        st.session_state[PENDING_SYNC] = False
    if b.button("Backfill likes", key="yt_full", help="Page through all your older likes (once is enough)."):
        st.session_state[PENDING_SYNC] = True
    slot = st.container()
    if note := st.session_state.pop(SYNC_NOTE, None):
        getattr(slot, note[0])(note[1])
    return metrics, slot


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
        container.caption(f"Summary failed: {summary.get('error') or 'unknown error'}")
        button_label = "📝 Retry summary"
    else:
        button_label = "📝 Summarize"
    if container.button(button_label, key=f"yt_sum_{key}",
                        help="Read the captions and summarize them with Gemini (the transcript is sent to Google)."):
        with st.spinner("Reading the transcript and summarizing..."):
            try:
                yt_summary.summarize_video(path, item["video_id"])
            except yt_summary.TranscriptBlocked as blocked:
                st.warning(str(blocked).capitalize() + ". Try again later.")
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
        body.caption(" · ".join(part for part in (
            item["channel"], _duration(item.get("duration_s")), f"marked {_when(item.get('marked_at'))}") if part))
        if verdict == "liked" and settings.youtube()["summaries"]:
            summary_block(body, path, item, summary, f"good_{item['video_id']}")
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
            "⭐ favorite channel" if item.get("favorite") else "") if part))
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
    feed_section(path, metrics)
    run_pending_sync(path, slot)


def feed_section(path: Path, metrics: dict | None) -> None:
    """The warning, tabs and video cards, drawn from the data as it stands (also while a sync runs)."""
    if metrics is None:
        st.info(f"No model yet. Click **Sync now**: it needs at least {settings.youtube()['min_likes']} liked "
                "videos and some subscription uploads you haven't liked to compare them with.")
        return
    if (lift := taste.top_summary(metrics)[2]) is not None and lift < 1.5:
        st.warning("On held-back videos the model barely beats chance, so treat these picks as a weak hint.")
    cfg = settings.youtube()
    good, hidden = yt_taste.marked(path, "liked"), yt_taste.marked(path, "dismiss")
    recommended, saved, dismissed = st.tabs(["Recommended", f"👍 Good picks ({len(good)})", f"👎 Hidden ({len(hidden)})"])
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
        st.caption("Videos you marked 👍 Good pick, newest first. They teach the model as likes.")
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


main()
