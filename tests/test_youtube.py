import json
import os
import tempfile
import threading
import time
import unittest

import numpy as np
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from trade_ideas.combined import auto_pipeline
from trade_ideas.core import medallion
from trade_ideas.core import settings
from trade_ideas.taste import taste
from trade_ideas.youtube import yt_client
from trade_ideas.youtube import yt_judge
from trade_ideas.youtube import yt_people
from trade_ideas.youtube import yt_rerank
from trade_ideas.youtube import yt_store
from trade_ideas.youtube import yt_summary
from trade_ideas.youtube import yt_taste
from trade_ideas.core import bg_jobs

ROOT = Path(__file__).resolve().parents[1]
NOW = datetime.now(timezone.utc)


def ago(days: float) -> str:
    return (NOW - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")


def item(video_id, title, channel="Trader Joe", days=10, duration="PT20M", tags=()):
    return {"id": video_id, "snippet": {"channelId": f"c-{channel}", "channelTitle": channel, "title": title,
                                         "description": f"{title} explained", "publishedAt": ago(days),
                                         "tags": list(tags), "thumbnails": {"high": {"url": f"https://i/{video_id}"}}},
            "contentDetails": {"duration": duration}}


FEED_XML = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns:yt="http://www.youtube.com/xml/schemas/2015" xmlns="http://www.w3.org/2005/Atom">
  <entry><yt:videoId>{a}</yt:videoId><yt:channelId>{c}</yt:channelId><title>First</title>
    <published>2026-12-10T14:00:00+00:00</published></entry>
  <entry><yt:videoId>{b}</yt:videoId><yt:channelId>{c}</yt:channelId><title>Second</title>
    <published>2026-12-09T14:00:00+00:00</published></entry>
</feed>"""


class ClientTests(unittest.TestCase):
    def test_durations_and_feeds_parse(self):
        self.assertEqual(yt_client.parse_duration("PT1H2M3S"), 3723)
        self.assertEqual(yt_client.parse_duration("PT45S"), 45)
        self.assertEqual(yt_client.parse_duration("P1DT1M"), 86460)
        self.assertIsNone(yt_client.parse_duration(None))
        entries = yt_client.channel_feed("UC1", fetch=lambda url: FEED_XML.format(a="v1", b="v2", c="UC1"))
        self.assertEqual([e["video_id"] for e in entries], ["v1", "v2"])
        self.assertEqual(entries[0]["published_at"], "2026-12-10T14:00:00+00:00")

    def test_oauth_client_comes_from_env(self):
        with patch.dict(os.environ, {"YOUTUBE_CLIENT_ID": "id.apps.googleusercontent.com",
                                     "YOUTUBE_CLIENT_SECRET": "GOCSPX-x"}):
            config = yt_client.client_config()
            self.assertEqual(config["installed"]["client_id"], "id.apps.googleusercontent.com")
            self.assertTrue(yt_client.has_client())
        with patch.dict(os.environ, {"YOUTUBE_CLIENT_ID": "id", "YOUTUBE_CLIENT_SECRET": ""}):
            self.assertIsNone(yt_client.client_config())
        with patch.dict(os.environ, {"YOUTUBE_CLIENT_ID": "a", "YOUTUBE_CLIENT_SECRET": "x",
                                     "YOUTUBE_CLIENT_ID_2": "b", "YOUTUBE_CLIENT_SECRET_2": "y"}):
            self.assertEqual(yt_client.clients(), [1, 2])
            self.assertEqual(yt_client.client_config(2)["installed"]["client_id"], "b")

    def test_dropped_feeds_are_retried_and_summarized(self):
        calls = []

        class Flaky:
            text = "<feed/>"

            def raise_for_status(self):
                pass

        def get(url, timeout):
            calls.append(url)
            if len(calls) < 3:
                raise yt_client.requests.ConnectionError("EOF occurred in violation of protocol")
            return Flaky()

        with patch.object(yt_client._feeds_session(), "get", side_effect=get):
            self.assertEqual(yt_client._feed_text("https://f", pause=lambda _s: None), "<feed/>")
        self.assertEqual(len(calls), 3)
        self.assertEqual(yt_store.summarize(["feed a: SSLError", "feed b: SSLError", "markets tags waiting"]),
                         "markets tags waiting; 2 channel feeds couldn't be read (connection dropped); "
                         "they're tried again next sync")

    def test_signing_in_again_replaces_a_lapsed_token_under_the_same_name(self):
        tokens = Path(tempfile.mkdtemp())
        (tokens / "Msk.json").write_text('{"old": 1}', encoding="utf-8")
        (tokens / "Other.json").write_text('{"ok": 1}', encoding="utf-8")

        class Creds:
            token = "new-token"

            def to_json(self):
                return '{"new": 1}'

        class Flow:
            def run_local_server(self, **_kwargs):
                return Creds()

        def credentials(account):
            if account == "Msk":
                raise yt_client.NotSignedIn("deleted_client: The OAuth client was deleted.")
            return type("C", (), {"token": "other-token"})()

        channels = {"new-token": ("UC-msk", "Msk"), "other-token": ("UC-other", "Other")}
        with patch.object(yt_client, "token_dir", return_value=tokens), \
                patch.object(yt_client, "client_config", return_value={"installed": {}}), \
                patch("google_auth_oauthlib.flow.InstalledAppFlow.from_client_config", return_value=Flow()), \
                patch.object(yt_client, "_credentials", side_effect=credentials), \
                patch.object(yt_client, "_my_channel", side_effect=lambda t: channels[t]):
            self.assertEqual(yt_client.sign_in(1), "Msk")  # not Msk_2: the likes stored as Msk stay its own
            self.assertEqual(yt_client.accounts(), ["Msk", "Other"])
            self.assertEqual((tokens / "Msk.json").read_text(encoding="utf-8"), '{"new": 1}')
            # A working account with the same name still gets a new name.
            channels["new-token"] = ("UC-another", "Other")
            self.assertEqual(yt_client.sign_in(1), "Other_2")

    def test_pages_follow_the_next_token(self):
        calls = []

        def get(endpoint, params):
            calls.append(params.get("pageToken"))
            return {"items": [item(f"v{len(calls)}", "x")], **({"nextPageToken": "p2"} if len(calls) == 1 else {})}

        pages = list(yt_client.liked_videos(5, get=get))
        self.assertEqual(calls, [None, "p2"])
        self.assertEqual(pages[1][0]["duration_s"], 1200)


class YouTubeDb(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "y.db"
        self.overrides = {}
        for target, defaults in ((settings, "youtube"), (settings, "taste")):
            base = dict(settings.YOUTUBE_DEFAULTS if defaults == "youtube" else settings.TASTE_DEFAULTS)
            # summary_from_video off: no test may reach the real Gemini by watching a video unless it turns it on.
            extra = {"min_likes": 3, "lookback_days": 7, "summaries": False, "summary_from_video": False,
                     "summary_engine": "gemini"} if defaults == "youtube" else {"use_embeddings": False, "vision_model": ""}
            patcher = patch.object(target, defaults, side_effect=lambda b=base, e=extra, d=defaults: {
                **b, **e, **(self.overrides if d == "youtube" else {})})
            patcher.start()
            self.addCleanup(patcher.stop)

    def world(self):
        """You like options-trading videos; your subscriptions also upload cooking and gaming."""
        liked = [item(f"like{i}", f"SPX options trading order flow lesson {i}", "Trader Joe", days=60 - i)
                 for i in range(8)]
        uploads = {
            "c-Trader Joe": [item("t-new", "SPX options order flow today", "Trader Joe", days=1),
                             item("t-short", "SPX options in 30 seconds", "Trader Joe", days=1, duration="PT30S")],
            "c-Chef": [item(f"cook{i}", f"Easy pasta dinner recipe {i}", "Chef", days=5 + i) for i in range(10)]
                      + [item("cook-new", "Pasta dinner recipe tonight", "Chef", days=1)],
            "c-Macro": [item("macro-new", "Fed rate cut and the stock market outlook", "Macro Mike", days=2)],
        }
        by_id = {v["id"]: v for vids in uploads.values() for v in vids}

        def get(endpoint, params):
            if params.get("myRating") == "like":
                return {"items": liked}
            if endpoint == "subscriptions":
                return {"items": [{"snippet": {"title": c, "resourceId": {"channelId": c}}} for c in uploads]}
            return {"items": [by_id[v] for v in params["id"].split(",")]}

        def feed(channel):
            return [{"video_id": v["id"], "channel_id": channel, "title": v["snippet"]["title"],
                     "published_at": v["snippet"]["publishedAt"]} for v in uploads[channel]]

        def ask(_model, text):
            return "pasta" not in text.lower()

        return get, feed, ask


class SyncAndModelTests(YouTubeDb):
    def test_sync_stores_likes_uploads_and_markets_tags(self):
        get, feed, ask = self.world()
        result = yt_store.sync(self.path, getters={"main": get}, feed=feed, ask=ask)
        self.assertEqual((result["new_likes"], result["channels"], result["new_uploads"]), (8, 3, 14))
        again = yt_store.sync(self.path, getters={"main": get}, feed=feed, ask=ask)
        self.assertEqual((again["new_likes"], again["new_uploads"]), (0, 0))
        counts = yt_taste.counts(self.path)
        self.assertEqual((counts["likes"], counts["uploads"], counts["markets"]), (8, 14, 2))  # the Short is never tagged
        with closing(medallion.connect(self.path)) as db:
            self.assertEqual(yt_store.last_sync(db)["status"], "ok")

    def test_only_recent_uploads_are_classified(self):
        get, feed, ask = self.world()
        self.overrides = {"classify_days": 7, "lookback_days": 2}
        yt_store.sync(self.path, getters={"main": get}, feed=feed, ask=ask)
        with closing(medallion.connect(self.path)) as db:
            tagged = {v for (v,) in db.execute("SELECT video_id FROM yt_markets")}
        # cook0..cook9 are 5..14 days old: only those inside the 7-day window are tagged; never the Short.
        self.assertEqual(tagged, {"t-new", "macro-new", "cook-new", "cook0", "cook1"})
        self.overrides = {"classify_days": 1, "lookback_days": 20}  # never narrower than the page's window
        yt_store.sync(self.path, getters={"main": get}, feed=feed, ask=ask)
        with closing(medallion.connect(self.path)) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM yt_markets").fetchone()[0], 13)  # all but the Short

    def test_feeds_are_read_in_parallel_and_failures_reported(self):
        get, feed, _ask = self.world()
        threads = set()

        def flaky(channel):
            threads.add(threading.get_ident())
            time.sleep(0.05)
            if channel == "c-Chef":
                raise ConnectionError("dropped")
            return feed(channel)

        with closing(medallion.connect(self.path)) as db:
            yt_store.ensure_schema(db)
            yt_store.sync_subscriptions(db, "main", get)
            new, problems = yt_store.sync_uploads(db, get, feed=flaky, workers=3, pause=lambda _s: None)
        self.assertEqual((new, problems), (3, ["feed c-Chef: ConnectionError"]))
        self.assertGreater(len(threads), 1)

    def test_dropped_feeds_get_a_second_quiet_pass(self):
        get, feed, _ask = self.world()
        tries: dict[str, int] = {}
        pauses = []

        def flaky_once(channel):
            tries[channel] = tries.get(channel, 0) + 1
            if tries[channel] == 1:
                raise ConnectionError("forcibly closed by the remote host")
            return feed(channel)

        with closing(medallion.connect(self.path)) as db:
            yt_store.ensure_schema(db)
            yt_store.sync_subscriptions(db, "main", get)
            new, problems = yt_store.sync_uploads(db, get, feed=flaky_once, workers=3, pause=pauses.append)
        self.assertEqual((new, problems), (14, []))  # every channel, none left behind
        self.assertEqual(pauses, [yt_store.FEED_RETRY_PAUSE_S])

    def test_api_calls_retry_a_dropped_connection(self):
        class Answer:
            status_code = 200

            def json(self):
                return {"items": []}

        calls = []

        def get(*_a, **_k):
            calls.append(1)
            if len(calls) == 1:
                raise yt_client.requests.ConnectionError("10054 forcibly closed")
            if len(calls) == 2:
                busy = Answer()
                busy.status_code = 503
                return busy
            return Answer()

        creds = type("C", (), {"token": "t"})()
        with patch.object(yt_client, "_credentials", return_value=creds), \
                patch.object(yt_client.requests, "get", side_effect=get), \
                patch("time.sleep"):
            self.assertEqual(yt_client.api_get("videos", {}, account="main"), {"items": []})
        self.assertEqual(len(calls), 3)

        with patch.object(yt_client, "_credentials", return_value=creds), \
                patch.object(yt_client.requests, "get", side_effect=yt_client.requests.ConnectionError("down")), \
                patch("time.sleep"):
            with self.assertRaises(yt_client.requests.ConnectionError):
                yt_client.api_get("videos", {}, account="main")

    def test_channels_not_about_markets_are_skipped_but_rechecked(self):
        get, feed, ask = self.world()
        read = []

        def counting(channel):
            read.append(channel)
            return feed(channel)

        yt_store.sync(self.path, getters={"main": get}, feed=counting, ask=ask)
        self.assertEqual(sorted(read), ["c-Chef", "c-Macro", "c-Trader Joe"])
        with closing(medallion.connect(self.path)) as db:
            topics = dict(db.execute("SELECT channel_id, is_markets FROM yt_channel_topic"))
            self.assertEqual((topics["c-Chef"], topics["c-Trader Joe"]), (0, 1))  # 11 pasta tags: off-topic
            self.assertEqual(yt_store.channels_to_check(db), (["c-Macro", "c-Trader Joe"], 1))
            later = datetime.now(timezone.utc) + timedelta(days=15)
            self.assertEqual(len(yt_store.channels_to_check(db, now=later)[0]), 3)  # rechecked after 14 days
            self.overrides = {"favorite_channels": ["C-Chef"]}  # the channel's name, any case
            self.assertEqual(yt_store.channels_to_check(db)[1], 0)  # favorites are always read
            self.overrides = {"markets_channels_only": False}
            self.assertEqual(yt_store.channels_to_check(db)[1], 0)
            self.overrides = {}
        read.clear()
        yt_store.sync(self.path, getters={"main": get}, feed=counting, ask=ask)
        self.assertEqual(sorted(read), ["c-Macro", "c-Trader Joe"])

    def test_untagged_channels_are_judged_from_their_titles(self):
        with closing(medallion.connect(self.path)) as db:
            yt_store.ensure_schema(db)
            db.executemany("INSERT INTO yt_channels(channel_id, account, title, subscribed) VALUES (?, 'main', ?, 1)",
                           [("c-Old", "Old Trader"), ("c-Game", "Gamer"), ("c-Empty", "Empty")])
            yt_store.save_videos(db, [
                {"video_id": "o1", "channel_id": "c-Old", "channel_title": "Old Trader", "title": "Iron condor on SPX",
                 "published_at": "2026-01-01T00:00:00Z"},
                {"video_id": "g1", "channel_id": "c-Game", "channel_title": "Gamer", "title": "Speedrun pasta world",
                 "published_at": "2026-01-01T00:00:00Z"}])
            seen = []

            def ask(_model, text):
                seen.append(text)
                return "pasta" not in text.lower()

            self.assertEqual(yt_store.judge_channels(db, ask=ask, model="m"), (2, 0))
            self.assertEqual(dict(db.execute("SELECT channel_id, is_markets FROM yt_channel_topic")),
                             {"c-Old": 1, "c-Game": 0})  # c-Empty has no titles yet: read until it has some
            self.assertIn("- Iron condor on SPX", "\n".join(seen))
            self.assertEqual(yt_store.judge_channels(db, ask=ask, model="m"), (0, 0))  # judged once

    def test_likes_and_subscriptions_from_several_accounts_are_pooled(self):
        get, feed, ask = self.world()

        def trading(endpoint, params):
            if params.get("myRating") == "like":
                return {"items": [item("like0", "SPX options trading order flow lesson 0"),
                                  item("tlike", "Reading the tape on NVDA", "Tape Reader", days=20)]}
            if endpoint == "subscriptions":
                return {"items": [{"snippet": {"title": "c-Macro", "resourceId": {"channelId": "c-Macro"}}}]}
            return get(endpoint, params)

        result = yt_store.sync(self.path, getters={"main": get, "trading": trading}, feed=feed, ask=ask)
        self.assertEqual((result["new_likes"], result["new_uploads"]), (10, 14))
        counts = yt_taste.counts(self.path)
        self.assertEqual((counts["likes"], counts["channels"]), (9, 3))  # like0 and c-Macro are shared
        self.assertEqual(yt_taste.likes_by_account(self.path), {"main": 8, "trading": 2})

    def test_one_lapsed_account_does_not_stop_the_others(self):
        get, feed, ask = self.world()

        def lapsed(_endpoint, _params):
            raise yt_client.NotSignedIn("YouTube sign-in for old expired; sign in again")

        result = yt_store.sync(self.path, getters={"main": get, "old": lapsed}, feed=feed, ask=ask)
        self.assertEqual(result["new_likes"], 8)
        self.assertIn("old expired", result["problems"][0])
        with self.assertRaises(yt_client.NotSignedIn):
            yt_store.sync(self.path, getters={"old": lapsed}, feed=feed, ask=ask)

    def test_only_one_sync_runs_at_a_time(self):
        get, feed, ask = self.world()
        with yt_store.sync_lock(self.path):
            with self.assertRaises(yt_store.SyncBusy):
                yt_store.sync(self.path, getters={"main": get}, feed=feed, ask=ask)
            with patch.object(yt_client, "signed_in", return_value=True), \
                    self.assertRaisesRegex(auto_pipeline.Skipped, "already running"):
                auto_pipeline.run_youtube(self.path, sync=lambda p: yt_store.sync(p, getters={"main": get}))
        self.assertEqual(yt_store.sync(self.path, getters={"main": get}, feed=feed, ask=ask)["new_likes"], 8)

    def test_model_ranks_markets_uploads_and_learns_from_feedback(self):
        get, feed, ask = self.world()
        yt_store.sync(self.path, getters={"main": get}, feed=feed, ask=ask)
        metrics = yt_taste.train(self.path)
        self.assertEqual(metrics["positives"], 8)
        picks = yt_taste.suggestions(self.path)
        # Pasta is not about markets; the 30-second clip is too short.
        self.assertEqual([p["video_id"] for p in picks], ["t-new", "macro-new"])
        self.assertTrue(picks[0]["score"] > picks[1]["score"])
        self.overrides = {"markets_only": False}
        self.assertIn("cook-new", [p["video_id"] for p in yt_taste.suggestions(self.path)])
        yt_taste.mark(self.path, "macro-new", "dismiss")
        self.assertTrue(yt_taste.needs_training(self.path))
        self.overrides = {}
        self.assertEqual([p["video_id"] for p in yt_taste.suggestions(self.path)], ["t-new"])

    def test_good_picks_include_recent_youtube_likes(self):
        base_get, feed, ask = self.world()  # the 8 likes were published 53-60 days ago

        def get(endpoint, params):  # plus a liked cat Short and a liked pasta video
            if params.get("myRating") == "like":
                return {"items": base_get(endpoint, params)["items"] + [
                    item("cat", "how to find peace #cat #shorts", "Cats", days=1, duration="PT16S"),
                    item("pasta", "Pasta dinner recipe for the family", "Chef", days=2)]}
            return base_get(endpoint, params)

        yt_store.sync(self.path, getters={"main": get}, feed=feed, ask=ask)
        yt_taste.mark(self.path, "t-new", "liked")
        self.assertEqual([p["video_id"] for p in yt_taste.good_picks(self.path)], ["t-new"])  # likes too old
        with closing(medallion.connect(self.path)) as db:  # the recent liked video was tagged, the Short skipped
            self.assertEqual(dict(db.execute("SELECT video_id, is_markets FROM yt_markets "
                                             "WHERE video_id IN ('cat', 'pasta')")), {"pasta": 0})
        self.overrides = {"liked_in_good_picks_days": 90}
        yt_store.sync(self.path, getters={"main": get}, feed=feed, ask=ask)  # tags the older likes too
        self.overrides = {}
        yt_taste.mark(self.path, "like7", "liked")
        yt_taste.mark(self.path, "like6", "dismiss")
        picks = {p["video_id"]: p for p in yt_taste.good_picks(self.path, days=90)}
        self.assertEqual(set(picks), {"t-new", "like7", *(f"like{i}" for i in range(6))})  # 👎 beats the like
        self.overrides = {"markets_only": False}
        self.assertIn("pasta", {p["video_id"] for p in yt_taste.good_picks(self.path, days=90)})
        self.assertNotIn("cat", {p["video_id"] for p in yt_taste.good_picks(self.path, days=90)})  # Shorts never
        self.overrides = {}
        self.assertTrue(picks["like7"]["youtube_like"])  # marked here and liked on YouTube
        self.assertNotIn("marked_here", picks["like7"])
        self.assertIs(picks["like0"]["marked_here"], False)
        self.assertNotIn("youtube_like", picks["t-new"])
        self.assertEqual(len(yt_taste.good_picks(self.path, days=0)), 2)

    def test_favorite_channels_skip_the_topic_filter_and_come_first(self):
        get, feed, ask = self.world()
        yt_store.sync(self.path, getters={"main": get}, feed=feed, ask=ask)
        yt_taste.train(self.path)
        self.overrides = {"favorite_channels": ["chef"]}
        picks = yt_taste.suggestions(self.path)
        # Every recent Chef upload is pinned first (pasta isn't markets, but favorites skip that filter).
        self.assertEqual(sorted(p["video_id"] for p in picks[:3]), ["cook-new", "cook0", "cook1"])
        self.assertTrue(all(p["favorite"] for p in picks[:3]))
        self.assertEqual([p["video_id"] for p in picks[3:]], ["t-new", "macro-new"])
        self.assertFalse(picks[3]["favorite"])

    def test_favorites_are_capped_per_channel_and_at_half_the_list(self):
        rows, scores = [], []
        # (video_id, channel, ..., favorite at index 8): 5 Schwab uploads (favorite), 3 from Chart Guy, 1 from Macro.
        def row(vid, channel, favorite, score):
            rows.append((vid, channel, "", "", "", "", 0, "", favorite))
            scores.append(score)

        for n, score in enumerate((0.3, 0.25, 0.2, 0.15, 0.9)):
            row(f"s{n}", "Schwab Network", True, score)
        for n, score in enumerate((0.8, 0.7, 0.6)):
            row(f"c{n}", "Chart Guy", False, score)
        row("m0", "Macro", False, 0.46)
        pick = lambda top, per, share: [rows[i][0] for i in yt_taste._pick(rows, np.array(scores), top, per, share)]  # noqa: E731
        # 3 Schwab pinned (best first), then the best of the rest; Schwab's other 2 hit the channel cap.
        self.assertEqual(pick(8, 3, 0.5), ["s4", "s0", "s1", "c0", "c1", "c2", "m0", "s2"])
        # At most half the list pinned: 2 of 4, then the best others (a 46% video beats the 20% favorites).
        self.assertEqual(pick(4, 3, 0.5), ["s4", "s0", "c0", "c1"])
        self.assertEqual(pick(6, 1, 0.5), ["s4", "c0", "m0", "c1", "c2", "s0"])  # short list: topped up past the cap, best first

    def test_only_the_newest_episode_of_a_dated_series_is_suggested(self):
        def row(vid, channel, title, day):
            return (vid, channel, title, "", "", f"2026-12-{day:02d}T20:00:00", 1600, "", 1)
        rows = [
            row("hj14", "HJTrades", "STOCK MARKET UPDATE FOR 12/14/26", 14),
            row("hj15", "HJTrades", "STOCK MARKET UPDATE FOR 12/15/26", 15),
            row("hjother", "HJTrades", "How I size my positions", 13),
            row("other15", "Someone Else", "STOCK MARKET UPDATE FOR 12/14/26", 14),  # other channel: its own series
            row("wk1", "Macro", "Weekly Outlook - Dec 7, 2026", 7),
            row("wk2", "Macro", "Weekly Outlook – December 14th, 2026", 14),
            row("p1", "Course", "Options basics part 1", 10),  # no date: a numbered series stays whole
            row("p2", "Course", "Options basics part 2", 11),
        ]
        self.assertEqual([r[0] for r in yt_taste.latest_of_series(rows)], ["hj15", "hjother", "other15", "wk2", "p1", "p2"])
        self.assertIsNone(yt_taste.series_key("HJTrades", "How I size my positions"))

    def test_favorite_people_are_found_anywhere_and_pinned_first(self):
        get, feed, ask = self.world()
        guest = item("felix1", "Felix Zulauf: One More Rally Before the Bear", "Some Interview Show", days=1)
        mention = item("felix2", "Weekly macro roundup", "Other Show", days=2)
        mention["snippet"]["description"] = "Guest: FELIX ZULAUF on gold and bonds"
        unrelated = item("nofelix", "Search noise about something else", "Noise", days=1)
        short = item("felixshort", "Felix Zulauf in 30 seconds", "Clips", days=1, duration="PT30S")
        extra = {v["id"]: v for v in (guest, mention, unrelated, short)}
        searches = []

        def with_search(endpoint, params):
            if endpoint == "search":
                searches.append(params)
                return {"items": [{"id": {"videoId": v}} for v in extra]}
            if endpoint == "videos" and "id" in params and set(params["id"].split(",")) <= set(extra):
                return {"items": [extra[v] for v in params["id"].split(",")]}
            return get(endpoint, params)

        self.overrides = {"favorite_people": ["Felix Zulauf"]}
        result = yt_store.sync(self.path, getters={"main": with_search}, feed=feed, ask=lambda m, t: "pasta" not in t.lower())
        self.assertEqual(searches[0]["q"], '"Felix Zulauf"')
        with closing(medallion.connect(self.path)) as db:
            kept = {v for (v,) in db.execute("SELECT video_id FROM yt_feed WHERE video_id IN ('felix1','felix2','nofelix','felixshort')")}
        self.assertEqual(kept, {"felix1", "felix2", "felixshort"})  # only videos that name him
        self.assertEqual(result["new_uploads"], 14 + 3)
        yt_taste.train(self.path)
        picks = yt_taste.suggestions(self.path, top=3)
        # Pinned first, newest first, over every cap; the Short still never shows.
        self.assertEqual([p["video_id"] for p in picks[:2]], ["felix1", "felix2"])
        self.assertEqual(picks[0]["person"], "Felix Zulauf")
        self.assertEqual(picks[0]["reasons"][0], "🎯 Felix Zulauf")
        self.assertNotIn("felixshort", [p["video_id"] for p in yt_taste.suggestions(self.path, top=50)])
        self.assertEqual(len(picks), 3)
        # His videos stay pinned for the people window (7 days), beyond the page's 1-day window.
        self.assertEqual([p["video_id"] for p in yt_taste.suggestions(self.path, days=1, top=3)][:2], ["felix1", "felix2"])
        self.overrides = {"favorite_people": ["Felix Zulauf"], "people_search_days": 1}
        self.assertNotIn("felix2", [p["video_id"] for p in yt_taste.suggestions(self.path, days=1, top=50)])
        self.overrides = {"favorite_people": ["Felix Zulauf"], "people_search": False}
        searches.clear()
        yt_store.sync(self.path, getters={"main": with_search}, feed=feed, ask=ask)
        self.assertEqual(searches, [])

    def test_training_needs_enough_likes(self):
        self.overrides = {"min_likes": 50}
        get, feed, ask = self.world()
        yt_store.sync(self.path, getters={"main": get}, feed=feed, ask=ask)
        with self.assertRaisesRegex(ValueError, "only 8 liked videos"):
            yt_taste.train(self.path)

    def test_pipeline_step_skips_until_signed_in_then_respects_the_interval(self):
        with patch.object(yt_client, "signed_in", return_value=False):
            with self.assertRaisesRegex(auto_pipeline.Skipped, "not signed in"):
                auto_pipeline.run_youtube(self.path)
        get, feed, ask = self.world()
        with patch.object(yt_client, "signed_in", return_value=True):
            detail = auto_pipeline.run_youtube(
                self.path,
                sync=lambda p: yt_store.sync(p, getters={"main": get}, feed=feed, ask=ask),
                summarize=lambda _p: "",
            )
            self.assertTrue(detail.startswith("8 new likes, 14 new uploads, model retrained on 8 liked videos"), detail)
            with self.assertRaisesRegex(auto_pipeline.Skipped, "synced under"):
                auto_pipeline.run_youtube(self.path)

    def test_pipeline_step_waits_for_the_night_window(self):
        self.overrides = {"sync_window": ["01:00", "06:00"]}
        noon = datetime(2026, 12, 12, 18, 0, tzinfo=timezone.utc)  # 12:00 Chicago
        night = datetime(2026, 12, 12, 8, 30, tzinfo=timezone.utc)  # 02:30 Chicago
        calls = []

        def sync(p):
            calls.append(p)
            return {"new_likes": 0, "new_uploads": 3, "problems": []}

        with patch.object(yt_client, "signed_in", return_value=True), \
                patch.object(settings, "display_timezone", return_value="America/Chicago"), \
                patch.object(yt_taste, "needs_training", return_value=False):
            with self.assertRaisesRegex(auto_pipeline.Skipped, "only between 01:00 and 06:00"):
                auto_pipeline.run_youtube(self.path, now=lambda: noon, sync=sync)
            self.assertEqual(calls, [])
            self.assertEqual(auto_pipeline.run_youtube(self.path, now=lambda: night, sync=sync),
                             "0 new likes, 3 new uploads")
            self.assertEqual(calls, [self.path])

    def test_interval_allows_slack_for_the_hourly_schedule(self):
        self.overrides = {"sync_window": [], "sync_interval_minutes": 240}
        finished = datetime(2026, 12, 12, 9, 40, tzinfo=timezone.utc)
        with closing(medallion.connect(self.path)) as db:
            yt_store.ensure_schema(db)
            db.execute("INSERT INTO yt_syncs(at, status, new_likes, new_uploads, detail) VALUES (?, 'ok', 0, 0, '')",
                       (finished.isoformat(timespec="seconds"),))
            db.commit()
        sync = lambda p: {"new_likes": 0, "new_uploads": 1, "problems": []}  # noqa: E731
        with patch.object(yt_client, "signed_in", return_value=True), \
                patch.object(yt_taste, "needs_training", return_value=False):
            with self.assertRaisesRegex(auto_pipeline.Skipped, "synced under 240 min ago"):
                auto_pipeline.run_youtube(self.path, now=lambda: finished + timedelta(hours=3, minutes=20), sync=sync)
            # The next hourly run, 3h52m after the last sync finished (4 hours after it started), syncs.
            self.assertEqual(auto_pipeline.run_youtube(self.path, now=lambda: finished + timedelta(hours=3, minutes=52),
                                                       sync=sync), "0 new likes, 1 new uploads")

    def test_window_can_cross_midnight(self):
        def at(hour):
            return datetime(2026, 12, 12, hour, 0, tzinfo=timezone.utc)
        self.assertTrue(auto_pipeline.in_window(at(23), ["22:00", "05:00"], "UTC"))
        self.assertTrue(auto_pipeline.in_window(at(4), ["22:00", "05:00"], "UTC"))
        self.assertFalse(auto_pipeline.in_window(at(12), ["22:00", "05:00"], "UTC"))
        self.assertTrue(auto_pipeline.in_window(at(12), [], "UTC"))


def outlook(*views, kind="outlook"):
    """A Summary with one takeaway per (symbol, direction)."""
    return yt_summary.Summary(overview="Updates.", kind=kind, takeaways=[
        yt_summary.Takeaway(instrument=symbol, symbol=symbol, direction=direction, text="Because.", start_s=60, end_s=120)
        for symbol, direction in views])


class SummaryTests(YouTubeDb):
    def setUp(self):
        super().setUp()
        self.overrides = {"summaries": True, "align_hours": 72}  # macro-new is 2 days old
        get, feed, ask = self.world()
        yt_store.sync(self.path, getters={"main": get}, feed=feed, ask=ask)
        self.sent = []
        self.channels = {"test": lambda title, body: self.sent.append((title, body)) or True}

    def test_symbols_and_transcript_lines(self):
        self.assertEqual([yt_summary.normalize_symbol(s) for s in ("SPY", "$ES", "qqq", "NVDA", "")],
                         ["SPX", "SPX", "NDX", "NVDA", ""])
        self.assertEqual(yt_summary.normalize_symbol("", "S&P 500"), "SPX")
        self.assertEqual(yt_summary.normalize_symbol("not a ticker"), "")
        text = yt_summary.transcript_text([(0.2, "Hello  my friends"), (12, "the S&P"), (25, "is weak"), (40, "gold")])
        self.assertEqual(text, "[0] Hello my friends the S&P is weak\n[40] gold")

    def test_picks_are_summarized_once_within_the_daily_cap(self):
        asked = []

        def ask(model, text):
            asked.append(text)
            return outlook(("SPY", "bearish"), ("GOLD", "bullish"), ("", "none"))

        captions = {"t-new": [(0, "the market")], "macro-new": [(0, "the Fed")], "cook-new": None}
        picks = [{"video_id": v} for v in ("t-new", "cook-new", "macro-new")]
        self.overrides = {"summaries": True, "summaries_per_day": 1}
        counts = yt_summary.summarize_picks(self.path, picks, transcript=captions.get, ask=ask)
        self.assertEqual(counts, {"ok": 1, "no_transcript": 0, "error": 0, "left": 2})  # the cap of 1 is used up
        self.assertIn("Title: SPX options order flow today\nChannel: Trader Joe", asked[0])
        self.assertEqual([t["symbol"] for t in yt_summary.load(self.path, ["t-new"])["t-new"]["takeaways"]],
                         ["SPX", "GOLD", ""])
        self.overrides = {"summaries": True, "summaries_per_day": 2}
        counts = yt_summary.summarize_picks(self.path, picks, transcript=captions.get, ask=ask)
        # t-new is already done; no captions cost nothing, so the 1 left in the cap still covers macro-new.
        self.assertEqual(counts, {"ok": 1, "no_transcript": 1, "error": 0, "left": 0})
        self.assertEqual(yt_summary.load(self.path, ["cook-new"])["cook-new"]["status"], "no_transcript")
        self.assertEqual(len(asked), 2)

    def test_lessons_are_summarized_but_do_not_vote(self):
        # Even if the model puts a direction on a lesson takeaway, non-outlook kinds must not vote.
        yt_summary.save(self.path, "t-new", "ok", outlook(("ES", "bullish"), kind="lesson"), model="m")
        yt_summary.save(self.path, "macro-new", "ok", outlook(("ES", "bullish"), kind="lesson"), model="m")
        self.assertEqual(yt_summary.load(self.path, ["t-new"])["t-new"]["kind"], "lesson")
        self.assertEqual(yt_summary.alignment(self.path), [])

    def test_transient_transcript_error_does_not_abort_and_retries_later(self):
        calls = []

        def flaky(video_id):
            calls.append(video_id)
            if video_id == "t-new" and calls.count("t-new") == 1:
                raise ConnectionError("reset by peer")
            return [(0.0, "market update")]

        t0 = datetime(2026, 12, 12, 12, 0, tzinfo=timezone.utc)
        picks = [
            {"video_id": "t-new", "published_at": "2026-12-12T11:30:00Z"},
            {"video_id": "macro-new", "published_at": "2026-12-10T11:30:00Z"},
        ]
        counts = yt_summary.summarize_picks(self.path, picks, transcript=flaky, ask=lambda m, t: outlook(), now=t0)
        self.assertEqual(counts, {"ok": 1, "no_transcript": 0, "error": 1, "left": 0})
        # Immediately after: error is inside the 1h cooldown, so nothing retries yet.
        self.assertEqual(
            yt_summary.summarize_picks(self.path, picks, transcript=flaky, ask=lambda m, t: outlook(),
                                       now=t0 + timedelta(minutes=10)),
            {"ok": 0, "no_transcript": 0, "error": 0, "left": 0},
        )
        # After 2 hours: the failed video is retried and succeeds.
        retry = yt_summary.summarize_picks(
            self.path, picks, transcript=flaky, ask=lambda m, t: outlook(), now=t0 + timedelta(hours=2)
        )
        self.assertEqual(retry["ok"], 1)
        self.assertEqual(yt_summary.load(self.path, ["t-new"])["t-new"]["status"], "ok")

    def test_recent_no_transcript_retries_once_captions_arrive(self):
        t0 = datetime(2026, 12, 12, 12, 0, tzinfo=timezone.utc)
        pick = [{"video_id": "t-new", "published_at": "2026-12-12T11:30:00Z"}]
        yt_summary.summarize_picks(self.path, pick, transcript=lambda _v: None, ask=lambda m, t: outlook(), now=t0)
        self.assertEqual(yt_summary.load(self.path, ["t-new"])["t-new"]["status"], "no_transcript")
        # 45 minutes later (within 6h of publish and >= 30m after first attempt): captions are ready.
        retried = yt_summary.summarize_picks(
            self.path, pick, transcript=lambda _v: [(0.0, "captions ready")], ask=lambda m, t: outlook(),
            now=t0 + timedelta(minutes=45),
        )
        self.assertEqual(retried["ok"], 1)
        self.assertEqual(yt_summary.load(self.path, ["t-new"])["t-new"]["status"], "ok")

    def test_a_blocked_ip_stops_the_run(self):
        def blocked(_video_id):
            raise yt_summary.TranscriptBlocked("limited")

        counts = yt_summary.summarize_picks(self.path, [{"video_id": "t-new"}, {"video_id": "macro-new"}],
                                            transcript=blocked, ask=lambda m, t: outlook())
        self.assertEqual(counts["left"], 2)
        self.assertEqual(yt_summary.load(self.path, ["t-new"]), {})

    def test_without_captions_gemini_watches_the_video_within_the_daily_cap(self):
        def blocked(_video_id):
            raise yt_summary.TranscriptBlocked("limited")

        watched = []

        def ask_video(model, video_id, header):
            watched.append(video_id)
            summary = outlook(("SPY", "bearish"))
            summary.takeaways[0].start_s = 2401  # 24:01 run together; past the end of a 30-minute video
            return summary

        self.overrides = {"summary_from_video": True}
        with closing(medallion.connect(self.path)) as db:
            db.execute("UPDATE yt_videos SET duration_s = 1800 WHERE video_id = 't-new'")
            db.commit()
        result = yt_summary.summarize_video(self.path, "t-new", transcript=blocked, ask_video=ask_video)
        self.assertEqual((result["status"], result["model"]), ("ok", yt_summary.settings.youtube()["summary_model"] + " (video)"))
        self.assertEqual(result["takeaways"][0]["start_s"], 24 * 60 + 1)
        # No English captions at all: same.
        yt_summary.summarize_video(self.path, "macro-new", transcript=lambda _v: None, ask_video=ask_video)
        self.assertEqual(watched, ["t-new", "macro-new"])
        # Captions work: the transcript is used, the video isn't watched.
        yt_summary.summarize_video(self.path, "cook-new", transcript=lambda _v: [(0.0, "captions")],
                                   ask=lambda m, t: outlook(), ask_video=ask_video)
        self.assertEqual(len(watched), 2)
        # The automatic run stops at the daily video cap and leaves the rest for later.
        self.overrides = {"summary_from_video": True, "video_summaries_per_day": 2}
        counts = yt_summary.summarize_picks(self.path, [{"video_id": "t-new2"}, {"video_id": "macro-new2"}],
                                            transcript=blocked, ask=lambda m, t: outlook(), ask_video=ask_video)
        self.assertEqual(counts["left"], 2)
        # Off, or too long: blocked still stops, as before.
        self.overrides = {"summary_from_video": False}
        with self.assertRaises(yt_summary.TranscriptBlocked):
            yt_summary.summarize_video(self.path, "t-new", transcript=blocked, ask_video=ask_video)
        self.overrides = {"summary_from_video": True, "summary_video_max_minutes": 10}
        with self.assertRaises(yt_summary.TranscriptBlocked):
            yt_summary.summarize_video(self.path, "t-new", transcript=blocked, ask_video=ask_video)
        self.assertEqual(len(watched), 2)

    def test_local_engine_transcribes_the_audio_and_falls_back_to_gemini(self):
        def blocked(_video_id):
            raise yt_summary.TranscriptBlocked("limited")

        heard, local_asked, gemini_asked = [], [], []

        def audio(video_id):
            heard.append(video_id)
            return [(0.0, "the market will fall"), (30.0, "sell the rally")]

        def ask_local(model, text):
            local_asked.append((model, text))
            return outlook(("SPY", "bearish"))

        self.overrides = {"summary_engine": "local", "summary_local_model": "qwen-test"}
        result = yt_summary.summarize_video(self.path, "t-new", transcript=blocked, audio=audio, ask_local=ask_local)
        self.assertEqual((result["status"], result["model"]), ("ok", "qwen-test (local)"))
        self.assertEqual(heard, ["t-new"])
        self.assertIn("Description: SPX options order flow today explained", local_asked[0][1])  # names the guests
        self.assertIn("[0] the market will fall", local_asked[0][1])
        # Captions available: no audio download.
        yt_summary.summarize_video(self.path, "macro-new", transcript=lambda _v: [(0.0, "captions")],
                                   audio=audio, ask_local=ask_local)
        self.assertEqual(heard, ["t-new"])
        # Local summaries don't use up the Gemini daily cap.
        self.assertEqual(yt_summary.made_today(self.path), 0)
        # Ollama down: Gemini writes it from the captions instead, unless the fallback is off.
        def broken(model, text):
            raise ConnectionError("ollama is not running")

        def ask(model, text):
            gemini_asked.append(text)
            return outlook(("SPY", "bearish"))

        result = yt_summary.summarize_video(self.path, "cook-new", transcript=lambda _v: [(0.0, "captions")],
                                            ask=ask, ask_local=broken)
        self.assertEqual((result["status"], len(gemini_asked)), ("ok", 1))
        self.assertFalse(result["model"].endswith("(local)"))
        self.overrides = {"summary_engine": "local", "summary_local_fallback": False}
        result = yt_summary.summarize_video(self.path, "cook-new", transcript=lambda _v: [(0.0, "captions")],
                                            ask=ask, ask_local=broken)
        self.assertEqual((result["status"], len(gemini_asked)), ("error", 1))
        self.assertIn("ollama is not running", result["error"])
        # The automatic run does at most local_summaries_per_run.
        self.overrides = {"summary_engine": "local", "local_summaries_per_run": 1}
        counts = yt_summary.summarize_picks(self.path, [{"video_id": "x1"}, {"video_id": "x2"}],
                                            transcript=blocked, audio=audio, ask_local=ask_local)
        self.assertEqual((counts["ok"], counts["left"]), (1, 1))

    def test_a_busy_gemini_is_retried_and_explained(self):
        from google.genai import errors

        calls = []

        class Models:
            def generate_content(self, **request):
                calls.append(request)
                if len(calls) < 3:
                    raise errors.ServerError(503, {"error": {"code": 503, "message": "high demand", "status": "UNAVAILABLE"}})
                return "answer"

        class Client:
            models = Models()

        with patch.object(yt_summary, "_gemini", return_value=Client()), patch.object(yt_summary, "GEMINI_RETRY_PAUSE_S", 0):
            self.assertEqual(yt_summary._generate(model="m", contents="x"), "answer")
            self.assertEqual(len(calls), 3)
            calls.clear()
            Models.generate_content = lambda self, **r: (_ for _ in ()).throw(
                errors.ClientError(400, {"error": {"code": 400, "message": "bad request", "status": "INVALID_ARGUMENT"}}))
            with self.assertRaises(errors.ClientError):
                yt_summary._generate(model="m", contents="x")  # not retried: it won't get better
        self.assertIn("overloaded", yt_summary.friendly_error("ServerError: 503 UNAVAILABLE. high demand"))

    def test_people_backfill_videos_and_track_record(self):
        import pandas as pd

        guest = item("fz-old", "Felix Zulauf: crash next spring", "Interview Show", days=200)
        quoted = item("fz-quote", "Weekly market update", "Some Trader", days=100)
        quoted["snippet"]["description"] = "Based on Felix Zulauf's view"
        clip = item("fz-clip", "Felix Zulauf in 30 seconds", "Clips", days=50, duration="PT30S")
        noise = item("noise", "Unrelated", "Noise", days=20)
        extra = {v["id"]: v for v in (guest, quoted, clip, noise)}
        searches = []

        def get(endpoint, params):
            if endpoint == "search":
                searches.append(params)
                return {"items": [{"id": {"videoId": v}} for v in extra]} if len(searches) == 1 else {"items": []}
            return {"items": [extra[v] for v in params["id"].split(",")]}

        self.assertEqual(yt_people.backfill(self.path, "Felix Zulauf", months=3, get=get), 3)
        self.assertEqual(len(searches), 3)  # one search per month, 100 quota units each
        self.assertTrue(all(p["q"] == '"Felix Zulauf"' and "publishedBefore" in p for p in searches))
        self.assertEqual(yt_people.backfilled(self.path, "Felix Zulauf")["found"], 3)
        listed = yt_people.videos(self.path, "felix zulauf")
        self.assertEqual([v["video_id"] for v in listed], ["fz-quote", "fz-old"])  # newest first, no Shorts
        self.assertEqual([v["in_title"] for v in listed], [False, True])
        self.assertEqual([v["video_id"] for v in yt_people.videos(self.path, "Felix Zulauf", days=150)], ["fz-quote"])
        self.assertIn("fz-clip", [v["video_id"] for v in yt_people.videos(self.path, "Felix Zulauf", shorts=True)])
        # Only the video with the name in the title counts toward the record.
        yt_summary.save(self.path, "fz-old", "ok", outlook(("SPY", "bearish"), ("GOLD", "bullish"), ("NVDA", "neutral")), model="m")
        yt_summary.save(self.path, "fz-quote", "ok", outlook(("SPY", "bullish")), model="m")
        found = yt_people.calls(self.path, listed)
        self.assertEqual([(c["symbol"], c["direction"]) for c in found], [("SPX", "bearish"), ("GOLD", "bullish")])
        day = medallion.market_date(found[0]["published_at"], found[0]["published_at"])
        dates = sorted({day, "2099-01-01", "2099-02-01"} | {f"2099-01-{d:02d}" for d in range(2, 30)})
        bars = {"SPX": pd.DataFrame({"bar_date": dates, "close": [100.0] + [99.0] * (len(dates) - 2) + [90.0]}),
                "GOLD": pd.DataFrame({"bar_date": dates, "close": [100.0] * (len(dates) - 1) + [95.0]})}
        record = yt_people.track_record(found, bars)
        self.assertAlmostEqual(record[0]["now_pct"], -10.0)
        self.assertTrue(record[0]["right"])  # bearish, down 10%
        self.assertFalse(record[1]["right"])  # bullish, down 5%
        self.assertAlmostEqual(record[0]["month_pct"], -1.0)
        self.assertIn("sp=CAI%253D", yt_people.search_url("Felix Zulauf"))
        yt_taste.train(self.path)
        scores = yt_taste.match_scores(self.path, ["fz-old", "fz-quote", "missing"])
        self.assertEqual(set(scores), {"fz-old", "fz-quote"})
        self.assertTrue(all(0 < v < 1 for v in scores.values()))
        # Several guests: only his own views count once the summary says who spoke.
        two = outlook(("SPY", "bearish"), ("GOLD", "bullish"))
        two.takeaways[0].speaker, two.takeaways[1].speaker = "Jeffrey Gundlach", "Felix Zulauf"
        yt_summary.save(self.path, "fz-old", "ok", two, model="m")
        self.assertEqual([(c["symbol"], c["direction"]) for c in yt_people.calls(self.path, listed)], [("GOLD", "bullish")])
        self.assertTrue(yt_people._in_title("felix zulauf", "Gundlach vs. Zulauf: Will the Fed Crash Stocks?"))
        self.assertFalse(yt_people._in_title("felix zulauf", "Weekly market update"))

    def test_two_channels_on_one_side_alert_once_until_the_direction_changes(self):
        yt_summary.save(self.path, "t-new", "ok", outlook(("SPY", "bearish"), ("NVDA", "bullish")), model="m")
        self.assertEqual(yt_summary.send_alerts(self.path, channels=self.channels), [])  # one channel isn't enough
        yt_summary.save(self.path, "macro-new", "ok", outlook(("ES", "bearish")), model="m")
        found = yt_summary.alignment(self.path)
        self.assertEqual([(a["symbol"], a["direction"], sorted(a["channels"])) for a in found],
                         [("SPX", "bearish", ["Macro Mike", "Trader Joe"])])
        messages = yt_summary.send_alerts(self.path, channels=self.channels)
        self.assertEqual(messages, ["S&P 500 bearish (down): 2 channels agree: " + ", ".join(found[0]["channels"])])
        self.assertEqual(self.sent[0][0], "YouTube channels agree: S&P 500 bearish")
        self.assertEqual(yt_summary.send_alerts(self.path, channels=self.channels), [])  # already sent
        # A third channel disagreeing leaves 2 of 3 (0.67): still aligned, and still no repeat alert.
        yt_summary.save(self.path, "cook-new", "ok", outlook(("SPX", "bullish")), model="m")
        self.assertEqual(len(yt_summary.alignment(self.path)), 1)
        self.assertEqual(yt_summary.send_alerts(self.path, channels=self.channels), [])
        # Two channels now bullish against one bearish: the direction flipped, so it alerts again.
        yt_summary.save(self.path, "macro-new", "ok", outlook(("SPX", "bullish")), model="m")
        self.assertEqual([a["direction"] for a in yt_summary.alignment(self.path)], ["bullish"])
        self.assertEqual(len(yt_summary.send_alerts(self.path, channels=self.channels)), 1)

    def test_old_videos_fall_out_of_the_window(self):
        yt_summary.save(self.path, "t-new", "ok", outlook(("SPY", "bearish")), model="m")
        yt_summary.save(self.path, "macro-new", "ok", outlook(("SPY", "bearish")), model="m")
        self.assertEqual(len(yt_summary.alignment(self.path)), 1)
        self.assertEqual(yt_summary.alignment(self.path, hours=30), [])  # macro-new is 2 days old
        self.assertEqual(yt_summary.alignment(self.path, hours=0), [])  # explicit 0 hours does not fall back to default

    def test_past_moment_replays_the_panel_and_alerts_are_logged(self):
        yt_summary.save(self.path, "t-new", "ok", outlook(("SPY", "bearish")), model="m")      # 1 day old
        yt_summary.save(self.path, "macro-new", "ok", outlook(("SPY", "bearish")), model="m")  # 2 days old
        now = datetime.now(timezone.utc)
        # 36 hours ago only macro-new was out, so one channel: no agreement yet.
        self.assertEqual(yt_summary.alignment(self.path, now=now - timedelta(hours=36)), [])
        # 12 hours ago both were out and within 48 hours.
        self.assertEqual(len(yt_summary.alignment(self.path, now=now - timedelta(hours=12))), 1)
        self.assertEqual(yt_summary.alert_history(self.path), [])
        yt_summary.send_alerts(self.path, channels=self.channels)
        history = yt_summary.alert_history(self.path)
        self.assertEqual([(h["name"], h["direction"], sorted(h["channels"])) for h in history],
                         [("S&P 500", "bearish", ["Macro Mike", "Trader Joe"])])


class JudgeTests(YouTubeDb):
    def setUp(self):
        super().setUp()
        self.overrides = {"top_n": 1, "lookback_days": 5, "markets_only": False, "judge_selected": 1, "judge_skipped": 2}
        get, feed, ask = self.world()
        yt_store.sync(self.path, getters={"main": get}, feed=feed, ask=ask)
        yt_taste.train(self.path)

    def test_blind_prompt_hides_selection_bucket_and_scores(self):
        profile, candidates, trained_at = yt_judge.gather_candidates(self.path, days=5, n_selected=1, n_skipped=2)
        self.assertIsNotNone(trained_at)
        buckets = {c["bucket"] for c in candidates}
        self.assertEqual(buckets, {"selected", "skipped"})
        self.assertTrue(profile["recent_likes"])
        prompt = yt_judge.build_prompt(profile, candidates)
        self.assertIn("USER TASTE PROFILE", prompt)
        self.assertNotIn("bucket", prompt.lower())
        self.assertNotIn("model_score", prompt.lower())
        self.assertNotIn("selected", prompt.lower())

    def test_evaluate_computes_metrics_persists_history_and_loads_latest(self):
        captured_prompts: list[str] = []

        def fake_ask(model, prompt):
            captured_prompts.append(prompt)
            # Score the SPX options video 5/5 (selected) and other videos 2/5 (skipped) blindly by content.
            items = []
            for line in prompt.splitlines():
                if not line or not line[0].isdigit() or ". [" not in line:
                    continue
                idx = int(line.split(".", 1)[0])
                is_good = "SPX options" in line
                items.append(
                    yt_judge.JudgeItem(
                        index=idx,
                        overall=5 if is_good else 2,
                        taste_fit=5 if is_good else 2,
                        signal_quality=5 if is_good else 2,
                        non_promo=5 if is_good else 3,
                        verdict="great" if is_good else "miss",
                        reason="Strong options flow match." if is_good else "Weak fit for trading taste.",
                    )
                )
            return yt_judge.JudgeReport(
                items=items,
                diagnosis="Selection model cleanly separates SPX options content from off-topic uploads.",
                recommendations=["Keep markets_only = true", "Consider adding Trader Joe to favorite_channels"],
            )

        t1 = datetime(2026, 12, 15, 10, 0, tzinfo=timezone.utc)
        res1 = yt_judge.evaluate(self.path, days=5, n_selected=1, n_skipped=2, model="gemini-test",
                                 ask=fake_ask, seed=42, now=t1)
        self.assertEqual(res1["selected_count"], 1)
        self.assertGreaterEqual(res1["skipped_count"], 1)
        self.assertEqual(res1["selected_avg"], 5.0)
        self.assertEqual(res1["skipped_avg"], 2.0)
        self.assertEqual(res1["lift"], 3.0)
        self.assertEqual(res1["precision_good"], 1.0)
        self.assertEqual(res1["false_positive_rate"], 0.0)
        self.assertEqual(res1["missed_gem_rate"], 0.0)

        loaded = yt_judge.load_run(self.path)
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded["run_id"], res1["run_id"])
        self.assertEqual(len(loaded["items"]), res1["selected_count"] + res1["skipped_count"])
        self.assertEqual(len(loaded["recommendations"]), 2)

        # Second run appears newest first in history.
        res2 = yt_judge.evaluate(self.path, days=5, n_selected=1, n_skipped=2, model="gemini-test",
                                 ask=fake_ask, seed=7, now=t1 + timedelta(hours=1))
        history = yt_judge.recent_runs(self.path)
        self.assertEqual([h["run_id"] for h in history], [res2["run_id"], res1["run_id"]])

    def test_compute_metrics_spearman_and_missed_gem_detection(self):
        items = [
            {"bucket": "selected", "model_score": 0.9, "judge_score": 2},  # false positive
            {"bucket": "selected", "model_score": 0.8, "judge_score": 5},
            {"bucket": "skipped", "model_score": 0.3, "judge_score": 4},   # missed gem
            {"bucket": "skipped", "model_score": 0.1, "judge_score": 1},
        ]
        m = yt_judge.compute_metrics(items)
        self.assertEqual(m["selected_avg"], 3.5)
        self.assertEqual(m["skipped_avg"], 2.5)
        self.assertEqual(m["lift"], 1.0)
        self.assertEqual(m["precision_good"], 0.5)
        self.assertEqual(m["false_positive_rate"], 0.5)
        self.assertEqual(m["missed_gem_rate"], 0.5)
        self.assertIsNotNone(m["rank_corr"])

    def test_reranker_blends_scores_caches_and_prefix_matches_favorites(self):
        # Prefix favorite match: "Trader" should NOT match "Trader Joe" without separator,
        # while "Macro Mike" matches "Macro Mike - Macro Desk".
        clause, params = yt_taste._favorite_clause(["access a trader"])
        self.assertIn("LIKE ?", clause)
        self.assertIn("access a trader -%", params)

        # Summary promo demotes vs. outlook boost.
        yt_summary.save(self.path, "t-new", "ok",
                        yt_summary.Summary(overview="promo pitch", kind="other", promo="buy my course"), model="m")
        yt_summary.save(self.path, "macro-new", "ok", outlook(("SPX", "bullish")), model="m")
        before = {p["video_id"]: p for p in yt_taste.suggestions(self.path, days=5, top=5, apply_rerank=False)}
        self.assertIn("promo penalty", before["t-new"]["reasons"])
        self.assertIn("market outlook", before["macro-new"]["reasons"])

        calls = []

        def fake_rerank_ask(model, prompt):
            calls.append(prompt)
            items = []
            for line in prompt.splitlines():
                if not line or not line[0].isdigit() or ". [" not in line:
                    continue
                idx = int(line.split(".", 1)[0])
                is_macro = "Macro Mike" in line
                items.append(
                    yt_rerank.RerankItem(
                        index=idx,
                        score=92 if is_macro else 25,
                        keep=is_macro,
                        reason="Actionable Fed outlook" if is_macro else "Promo fluff",
                        flags=["actionable"] if is_macro else ["promo"],
                    )
                )
            return yt_rerank.RerankResponse(items=items)

        res1 = yt_rerank.rerank(self.path, days=5, pool=5, model="gemini-test", ask=fake_rerank_ask)
        self.assertGreaterEqual(res1["scored"], 2)
        self.assertGreaterEqual(res1["filtered"], 1)
        self.assertEqual(len(calls), 1)

        # Second call without force uses yt_rerank_cache (0 LLM calls).
        res2 = yt_rerank.rerank(self.path, days=5, pool=5, model="gemini-test", ask=fake_rerank_ask)
        self.assertEqual(res2["scored"], 0)
        self.assertEqual(len(calls), 1)

        # Suggestions now reflect blended rerank scores, with Macro Mike ahead of the demoted promo video.
        after = yt_taste.suggestions(self.path, days=5, top=5)
        self.assertEqual(after[0]["video_id"], "macro-new")
        self.assertTrue(after[0].get("reranked"))
        self.assertEqual(after[0].get("rerank_reason"), "Actionable Fed outlook")


class PageTests(YouTubeDb):
    def test_page_shows_setup_then_suggestions(self):
        secret = Path(self.tmp.name) / "secret.json"
        tokens = Path(self.tmp.name) / "tokens"
        self.overrides = {"client_secret_file": str(secret), "token_dir": str(tokens)}
        page = str(ROOT / "trade_ideas" / "pages" / "combined" / "youtube_page.py")
        with patch.dict(os.environ, {"DB_PATH": str(self.path), "YOUTUBE_CLIENT_ID": "", "YOUTUBE_CLIENT_SECRET": "",
                                     "YOUTUBE_CLIENT_ID_2": "", "YOUTUBE_CLIENT_SECRET_2": ""}):
            at = AppTest.from_file(page, default_timeout=30).run(timeout=30)
            self.assertEqual(len(at.exception), 0, at.exception)
            self.assertTrue(any("One-time setup" in m.value for m in at.markdown))
            secret.write_text("{}", encoding="utf-8")
            at = AppTest.from_file(page, default_timeout=30).run(timeout=30)
            self.assertEqual(at.button(key="yt_sign_in").label, "Sign in with Google")
            tokens.mkdir()
            (tokens / "Trading_Channel.json").write_text("{}", encoding="utf-8")
            get, feed, ask = self.world()
            yt_store.sync(self.path, getters={"main": get}, feed=feed, ask=ask)
            yt_taste.train(self.path)
            at = AppTest.from_file(page, default_timeout=30).run(timeout=30)
            self.assertEqual(len(at.exception), 0, at.exception)
            self.assertTrue(any("SPX options order flow today" in m.value for m in at.markdown))
            self.assertEqual(at.button(key="yt_add").label, "Add another account")
            at.button(key="yt_yes_t-new").click().run(timeout=30)
            # A good pick leaves the recommendations but stays under 👍 Good picks, where it can be removed.
            self.assertIn("Good picks (1)", at.tabs[1].label)
            self.assertTrue(any("SPX options order flow today" in m.value for m in at.tabs[1].markdown))
            self.assertFalse(any("SPX options order flow today" in m.value for m in at.tabs[0].markdown))
            at.button(key="yt_undo_liked_t-new").click().run(timeout=30)
            self.assertIn("Good picks (0)", at.tabs[1].label)
            self.assertTrue(any("SPX options order flow today" in m.value for m in at.tabs[0].markdown))
            # A click right after a sync is skipped, and says so after the refresh.
            at.button(key="yt_sync").click().run(timeout=30)
            self.assertTrue(any("click was skipped" in m.value for m in at.info))
            # A real sync runs after the page is drawn: the old cards are already on screen when it starts.
            with closing(medallion.connect(self.path)) as db:
                db.execute("UPDATE yt_syncs SET at = '2026-01-01T00:00:00+00:00'")
                db.commit()
            order, real_marked = [], yt_taste.marked

            def fake_sync(path, *, full=False, log=lambda _m: None):
                order.append("sync")
                return {"new_likes": 0, "new_uploads": 0}

            def marked(*args, **kwargs):
                order.append("feed")
                return real_marked(*args, **kwargs)

            def spawn(path, name, job):  # the background worker, run in place
                bg_jobs.run(path, name, job)

            with patch.object(yt_store, "sync", side_effect=fake_sync), \
                    patch.object(yt_taste, "marked", side_effect=marked), \
                    patch.object(bg_jobs, "_spawn", side_effect=spawn), \
                    patch("trade_ideas.youtube.yt_rerank.run", return_value=""):
                at.button(key="yt_sync").click().run(timeout=30)
            self.assertEqual(len(at.exception), 0, at.exception)
            self.assertEqual(order.count("sync"), 1)
            self.assertLess(order.index("feed"), order.index("sync"))
            self.assertTrue(any("Synced: 0 new likes, 0 new uploads" in m.value for m in at.success))
            self.assertTrue(any("SPX options order flow today" in m.value for m in at.tabs[0].markdown))
            # A sync the page didn't start (the pipeline's): a note while it runs, a refresh when it ends.
            with yt_store.sync_lock(self.path):
                at.run(timeout=30)
                self.assertTrue(any("A YouTube sync is running in the background" in m.value for m in at.info))
                with closing(medallion.connect(self.path)) as db:
                    db.execute("INSERT INTO yt_syncs(at, status, new_likes, new_uploads, detail) "
                               "VALUES ('2026-12-15T00:00:00+00:00', 'ok', 0, 0, 'pipeline')")
                    db.commit()
            at.run(timeout=30)
            self.assertTrue(any("pipeline" in c.value for c in at.caption))  # the new "Last sync" line
            self.assertFalse(any("A YouTube sync is running" in m.value for m in at.info))

    def test_ai_judge_tab_runs_and_marks_feedback(self):
        secret = Path(self.tmp.name) / "secret.json"
        tokens = Path(self.tmp.name) / "tokens"
        secret.write_text("{}", encoding="utf-8")
        tokens.mkdir()
        (tokens / "Trading_Channel.json").write_text("{}", encoding="utf-8")
        self.overrides = {"client_secret_file": str(secret), "token_dir": str(tokens),
                          "top_n": 5, "lookback_days": 5, "markets_only": False}
        get, feed, ask = self.world()
        yt_store.sync(self.path, getters={"main": get}, feed=feed, ask=ask)
        yt_taste.train(self.path)
        page = str(ROOT / "trade_ideas" / "pages" / "combined" / "youtube_page.py")

        def fake_judge_ask(model, prompt):
            items = []
            for line in prompt.splitlines():
                if not line or not line[0].isdigit() or ". [" not in line:
                    continue
                idx = int(line.split(".", 1)[0])
                # Force a false positive on SPX options and a missed gem on Macro Mike so both action buttons render.
                is_spx = "SPX options" in line
                items.append(
                    yt_judge.JudgeItem(
                        index=idx,
                        overall=2 if is_spx else 5,
                        taste_fit=2 if is_spx else 5,
                        signal_quality=2 if is_spx else 5,
                        non_promo=3 if is_spx else 5,
                        verdict="miss" if is_spx else "great",
                        reason="Over-ranked promo" if is_spx else "Strong macro analysis",
                    )
                )
            return yt_judge.JudgeReport(
                items=items,
                diagnosis="Model missed a strong macro upload.",
                recommendations=["Lower favorites_share slightly."],
            )

        with patch.dict(os.environ, {"DB_PATH": str(self.path), "GEMINI_API_KEY": "test-key"}), \
                patch.object(yt_judge, "ask_gemini", side_effect=fake_judge_ask), \
                patch.object(bg_jobs, "_spawn", side_effect=lambda path, name, job: bg_jobs.run(path, name, job)):
            at = AppTest.from_file(page, default_timeout=30).run(timeout=30)
            self.assertEqual(len(at.exception), 0, at.exception)
            self.assertIn("AI Judge", at.tabs[3].label)
            at.button(key="yt_judge_run").click().run(timeout=30)  # runs as a background job (here: in place)
            self.assertEqual(len(at.exception), 0, at.exception)
            if not any("AI Judge audit finished" in m.value for m in at.success):
                at.run(timeout=30)  # the progress box sees the job end and reloads the page
            self.assertTrue(any("AI Judge audit finished" in m.value for m in at.success))
            judge_md = " ".join(m.value for m in at.tabs[3].markdown)
            self.assertIn("Model missed a strong macro upload.", judge_md)
            self.assertIn("False positives", judge_md)
            self.assertIn("Missed gems", judge_md)
            # One-click feedback straight from the AI Judge tab marks the false positive as dismissed.
            at.button(key="yt_j_fp_t-new").click().run(timeout=30)
            self.assertEqual(len(at.exception), 0, at.exception)
            self.assertEqual([m["video_id"] for m in yt_taste.marked(self.path, "dismiss")], ["t-new"])


if __name__ == "__main__":
    unittest.main()
