import json
import sqlite3
import subprocess
import tempfile
import unittest
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from trade_ideas.combined import auto_pipeline
from trade_ideas.taste import images
from trade_ideas.taste import x_backfill
from trade_ideas.taste import likes
from trade_ideas.core import medallion
from trade_ideas.core import settings
from trade_ideas.stocktwits import stocktwits_store
from trade_ideas.taste import taste

NOW = datetime(2026, 12, 9, 12, tzinfo=timezone.utc)


def stamp(days_ago: float) -> str:
    return (NOW - timedelta(days=days_ago)).isoformat(timespec="seconds")


def cfg(**overrides):
    return {**settings.TASTE_DEFAULTS, "min_likes": 3, "use_embeddings": False, "max_negatives": 200,
            "vision_model": "", **overrides}


class TempDb(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "t.db"
        with closing(medallion.connect(self.path)) as db:
            medallion.init_schema(db)
            stocktwits_store.ensure_schema(db)
            taste.ensure_schema(db)
        patcher = patch.object(settings, "taste", side_effect=lambda: cfg(**getattr(self, "overrides", {})))
        patcher.start()
        self.addCleanup(patcher.stop)

    def db(self):
        return closing(medallion.connect(self.path))

    def add_x(self, tweet_id, author, text, days_ago):
        with self.db() as db:
            db.execute("INSERT INTO bronze_tweets(tweet_id, author, url, text, feed_url, scraped_at, posted_at, market_date) "
                       "VALUES (?, ?, ?, ?, 'home', ?, ?, '2026-12-01')",
                       (tweet_id, f"@{author}", f"https://x.com/{author}/status/{tweet_id}", text,
                        stamp(days_ago), stamp(days_ago).replace("+00:00", ".000Z")))
            db.commit()

    def add_st(self, message_id, user, body, days_ago, symbols=(), sentiment=None):
        with self.db() as db:
            db.execute("INSERT INTO st_messages(message_id, username, body, sentiment, symbols, url, created_at, market_date, "
                       "fetched_at, raw) VALUES (?, ?, ?, ?, ?, ?, ?, '2026-12-01', ?, '{}')",
                       (message_id, user, body, sentiment, json.dumps(list(symbols)),
                        f"https://stocktwits.com/{user}/message/{message_id}",
                        stamp(days_ago).replace("+00:00", "Z"), stamp(0)))
            db.commit()

    def like(self, source, post_id, author, text, days_ago, symbols=()):
        with self.db() as db:
            likes.save(db, [likes.LikedPost(source, str(post_id), author, text, f"https://e/{post_id}",
                                            stamp(days_ago), tuple(symbols))])

    def taste_world(self):
        """You like chart breakdowns of $AAA by 'chartguy'; the feed is mostly other chatter."""
        for i in range(12):
            self.like("stocktwits", 1000 + i, "chartguy", f"$AAA weekly chart breakout above 50 resistance #{i}",
                      days_ago=40 - i, symbols=["AAA"])
        for i in range(60):
            self.add_st(2000 + i, f"noise{i % 7}", f"lol moon soon rocket {i} $ZZZ", days_ago=30 - i * 0.4, symbols=["ZZZ"])
        self.add_x("x1", "someone", "unrelated X post", days_ago=1)


class StocktwitsCollectionTests(TempDb):
    def payload(self, ids, more=True, user="pat"):
        return {
            "cursor": {"more": more, "max": ids[-1] - 1 if ids else None},
            "messages": [{"id": i, "body": "It&#39;s $AAA &amp; $BBB", "created_at": "2026-12-08T10:00:00Z",
                          "user": {"username": user}, "symbols": [{"symbol": "AAA"}, {"symbol": "BBB"}],
                          "entities": {"sentiment": {"basic": "Bullish"}}} for i in ids],
        }

    def test_parse_unescapes_html_and_builds_links(self):
        [post] = likes.parse_stocktwits(self.payload([7]))
        self.assertEqual(post.text, "It's $AAA & $BBB")
        self.assertEqual(post.url, "https://stocktwits.com/pat/message/7")
        self.assertEqual(post.symbols, ("AAA", "BBB"))
        self.assertEqual(post.sentiment, "Bullish")

    def test_collection_stops_at_the_first_page_with_nothing_new_unless_full(self):
        self.overrides = {"stocktwits_username": "me"}
        pages = {"": [5, 4], "?max=3": [3, 2], "?max=1": [1]}
        calls = []

        def fetch(url):
            calls.append(url)
            key = url.split(".json", 1)[1]
            return self.payload(pages[key], more=key != "?max=1")

        with self.db() as db:
            likes.ensure_schema(db)
            self.assertEqual(likes.collect_stocktwits(db, fetch=fetch, pause=lambda _s: None), (5, 5))
            self.assertTrue(calls[0].endswith("/liked/me.json"))
            calls.clear()
            self.assertEqual(likes.collect_stocktwits(db, fetch=fetch, pause=lambda _s: None), (0, 2))
            self.assertEqual(len(calls), 1)  # nothing new on page one: stop
            calls.clear()
            likes.collect_stocktwits(db, fetch=fetch, pause=lambda _s: None, full=True)
            self.assertEqual(len(calls), 3)

    def test_collected_copy_replaces_a_marked_one_and_clears_a_dismissal(self):
        with self.db() as db:
            db.execute("INSERT INTO taste_feedback VALUES ('x', '9', 'dismiss', 'now')")
            post = likes.LikedPost("x", "9", "a", "hi", "u", "2026-12-08T10:00:00.000Z")
            self.assertEqual(likes.save(db, [post], origin="marked"), 1)
            self.assertEqual(likes.save(db, [post]), 0)
            self.assertEqual(db.execute("SELECT origin, posted_at FROM liked_posts").fetchone(),
                             ("collected", "2026-12-08T10:00:00+00:00"))
            self.assertEqual(db.execute("SELECT COUNT(*) FROM taste_feedback").fetchone()[0], 0)
            self.assertEqual(likes.counts(db), {"x": 1, "stocktwits": 0})


def x_like(tweet_id, handle, text, **extra):
    """One entry of X's likes data (the `likesQuery` shape), trimmed to the fields that are read."""
    tweet = {"__typename": "Tweet", "rest_id": tweet_id,
             "core": {"user_results": {"result": {"core": {"screen_name": handle, "name": handle.title()}}}},
             "details": {"full_text": text, "display_text_range": [0, len(text)], "created_at_ms": "1797109412000"},
             **extra}
    return {"content": {"__typename": "TimelineTimelineItem",
                        "itemContent": {"__typename": "TimelineTweet", "tweet_results": {"rest_id": tweet_id, "result": tweet}}}}


def x_likes_payload(*entries):
    return {"data": {"user_result_by_rest_id": {"result": {"favorites_by_time_timeline_v2": {"timeline": {
        "instructions": [{"__typename": "TimelineAddEntries", "entries": [
            *entries, {"content": {"__typename": "TimelineTimelineCursor", "cursor_type": "Bottom", "value": "c"}}]}]}}}}}}


class XLikesDataTests(unittest.TestCase):
    """X moved likes to x.com/i/history/likes (Dec 2026) with markup that has no data-testid hooks: read its data."""

    def test_likes_data_becomes_the_same_posts_the_page_reader_made(self):
        text = "S&amp;P setup https://t.co/abc https://t.co/media"
        payload = x_likes_payload(
            x_like("101", "BobAtDT", text,
                   details={"full_text": text, "display_text_range": [0, 30], "created_at_ms": "1797109412000"},
                   url_entities=[{"url": "https://t.co/abc", "expanded_url": "https://youtu.be/x"}],
                   media_entities2=[{"type": "photo", "media_url_https": "https://pbs.twimg.com/media/HZ0k.jpg",
                                     "ext_alt_text": "chart"}],
                   card={"legacy": {"binding_values": [{"key": "title", "value": {"string_value": "Gold update"}},
                                                       {"key": "vanity_url", "value": {"string_value": "youtube.com"}}]}}),
            x_like("102", "firstnameyates", "short", note_tweet={"note_tweet_results": {"result": {"text": "long text"}}},
                   quoted_tweet_results={"result": {"__typename": "Tweet", "rest_id": "9",
                                                    "details": {"full_text": "the quoted post"}}}),
            {"content": {"itemContent": {"tweet_results": {"result": {"__typename": "TweetWithVisibilityResults",
                                                                       "tweet": x_like("103", "SPXVIX", "wrapped")["content"]["itemContent"]["tweet_results"]["result"]}}}}},
        )
        first, second, third = likes.x_likes_from_json(payload)
        self.assertEqual((first.id, first.author, first.url),
                         ("101", "@BobAtDT", "https://x.com/BobAtDT/status/101"))
        self.assertEqual(first.text, "S&P setup https://youtu.be/x")  # media link cut, link expanded, &amp; decoded
        self.assertEqual(first.posted_at, "2026-12-12T21:03:32.000Z")
        self.assertEqual(first.images, (("https://pbs.twimg.com/media/HZ0k?format=jpg&name=medium", "chart"),))
        self.assertEqual(first.card, "youtube.com Gold update")
        self.assertEqual((second.text, second.quoted), ("long text", "the quoted post"))  # long posts in full
        self.assertEqual((third.id, third.author), ("103", "@SPXVIX"))

    def test_newest_likes_are_read_from_the_page_html(self):
        data = json.dumps(x_likes_payload(x_like("201", "JC_GetRichSlow", "2018 repeat? " + "x" * 200)))
        page = f'<script nonce="n">($R=>$R[30].next({{key:"q",response:{json.dumps(data)}}}))</script>'
        [post] = likes.x_likes_from_html(page)
        self.assertEqual((post.id, post.author), ("201", "@JC_GetRichSlow"))
        self.assertEqual(likes.x_likes_from_html("<html>no likes here</html>"), [])


class MathTests(unittest.TestCase):
    def test_sparse_products_match_dense(self):
        rows = [{0: 1.0, 3: 2.0}, {}, {1: 0.5, 3: -1.0}]
        X = taste.Sparse(rows, dim=4)
        dense = np.array([[1, 0, 0, 2], [0, 0, 0, 0], [0, 0.5, 0, -1]])
        w = np.array([0.1, 0.2, 0.3, 0.4])
        g = np.array([1.0, 2.0, 3.0])
        np.testing.assert_allclose(X.dot(w), dense @ w)
        np.testing.assert_allclose(X.tdot(g), dense.T @ g)
        np.testing.assert_allclose(X.take(np.array([2])).dot(w), dense[[2]] @ w)

    def test_fit_separates_and_metrics_are_exact(self):
        X = taste.Sparse([{0: 1.0}] * 10 + [{1: 1.0}] * 30, dim=4)
        y = np.array([1] * 10 + [0] * 30)
        params = taste.fit(X, y)
        scores = taste.predict(params, X)
        self.assertGreater(scores[0], 0.8)
        self.assertLess(scores[-1], 0.2)
        self.assertEqual(taste.auc(y, scores), 1.0)
        self.assertEqual(taste.auc(np.array([1, 0]), np.array([0.5, 0.5])), 0.5)  # ties count half
        self.assertEqual(taste.precision_at(y, scores, 10), 1.0)

    def test_tokens_cover_author_tickers_and_shape(self):
        post = taste.Post("x", "1", "@Pat", "Watching $AAA &amp; $bbb at 12.50 support, up 5%", "u", None)
        found = taste.tokens(post)
        for token in ("a:x:pat", "$:AAA", "$:BBB", "shape:levels", "shape:percent", "w:watching", "src:x"):
            self.assertIn(token, found)
        self.assertNotIn("w:amp", found)


class TrainingTests(TempDb):
    def test_time_split_holds_back_the_newest_of_each_class(self):
        posts = [taste.Post("x", str(i), "a", "t", "u", stamp(10 - i)) for i in range(8)]
        y = np.array([1, 1, 1, 1, 0, 0, 0, 0])
        train, test = taste.time_split(posts, y, 0.25)
        self.assertEqual(test.tolist(), [3, 7])
        self.assertEqual(train.tolist(), [0, 1, 2, 4, 5, 6])

    def test_needs_enough_likes(self):
        self.like("x", 1, "a", "one", 1)
        with self.assertRaisesRegex(ValueError, "only 1 liked"):
            taste.train(self.path)

    def test_train_learns_taste_and_suggests_unseen_posts(self):
        self.taste_world()
        metrics = taste.train(self.path)
        self.assertEqual(metrics["sources"], ["stocktwits"])
        self.assertEqual(metrics["negatives"], 60)  # X feed posts are left out: you have no X likes
        self.assertEqual(metrics["holdout_likes"], 3)
        self.assertGreater(metrics["auc"], 0.9)
        self.assertTrue(taste.needs_training(self.path, now=datetime.now(timezone.utc) + timedelta(days=2)))

        self.add_st(3001, "chartguy", "$AAA weekly chart breakout retest of resistance", 0.5, symbols=["AAA"])
        self.add_st(3002, "noise1", "rocket moon lol $ZZZ", 0.4, symbols=["ZZZ"])
        self.add_st(3003, "chartguy", "$AAA weekly chart again", 0.3, symbols=["AAA"])
        self.add_st(3004, "chartguy", "$AAA chart breakout, third one", 0.2, symbols=["AAA"])
        self.add_x("x2", "someone", "$AAA weekly chart breakout", 0.1)
        self.overrides = {"per_author": 2}
        picks = taste.suggestions(self.path, days=1, now=NOW)
        self.assertEqual({p["source"] for p in picks}, {"stocktwits"})  # no X likes yet: X isn't scored
        self.assertEqual(picks[0]["author"], "chartguy")
        self.assertEqual([p["author"] for p in picks[:3]].count("chartguy"), 2)  # at most two per author first
        self.assertIn("$AAA", picks[0]["reasons"])
        self.assertEqual(picks[0]["because"]["author"], "chartguy")

        taste.mark(self.path, picks[0], "liked")
        taste.mark(self.path, next(p for p in picks if p["author"] == "noise1"), "dismiss")
        again = taste.suggestions(self.path, days=1, now=NOW)
        self.assertNotIn(picks[0]["post_id"], [p["post_id"] for p in again])
        self.assertNotIn("3002", [p["post_id"] for p in again])
        self.assertTrue(taste.needs_training(self.path))
        learned = taste.profile(self.path)
        self.assertEqual(learned["authors"][0][0], "chartguy (Stocktwits)")

    def test_source_offsets_use_likes_on_feed_posts_and_shift_the_rarer_source_down(self):
        # Feed in the window: 100 X posts (you liked 10 of them) and 100 Stocktwits posts (1 liked).
        for i in range(100):
            self.add_x(f"f{i}", "a", f"x post {i}", days_ago=5)
            self.add_st(5000 + i, "b", f"st post {i}", days_ago=5)
        for i in range(10):
            self.like("x", f"f{i}", "a", f"x post {i}", 5)
        self.like("stocktwits", 5000, "b", "st post 0", 5)
        for i in range(30):  # X likes on posts that never reached the feed must not count
            self.like("x", f"elsewhere{i}", "c", "found by search", 5)
        posts = [taste.Post(s, str(i), "a", "t", "u", None) for s in ("x", "stocktwits") for i in range(10)]
        y = np.array(([1] + [0] * 9) * 2)  # training gives both sources the same 10% like rate
        with self.db() as db:
            offsets = taste.source_offsets(db, posts, y, until=NOW.isoformat())
        self.assertEqual(offsets["x"], 0.0)
        real_x, real_st = 11 / 102, 2 / 102  # smoothed (liked + 1) / (feed + 2)
        expected = np.log(real_st / (1 - real_st)) - np.log(real_x / (1 - real_x))
        self.assertAlmostEqual(offsets["stocktwits"], expected, places=3)

        shifted = taste._shift(np.array([0.8, 0.8]), [posts[0], posts[10]], offsets)
        self.assertAlmostEqual(shifted[0], 0.8)
        self.assertLess(shifted[1], 0.5)
        with self.db() as db:  # one source alone: nothing to compare, no shift
            self.assertEqual(taste.source_offsets(db, posts[:10], y[:10], until=NOW.isoformat()), {})

    def test_hidden_tickers_are_never_suggested_and_the_list_stays_full(self):
        self.taste_world()
        taste.train(self.path)
        self.add_st(3001, "chartguy", "$AAA weekly chart breakout", 0.5, symbols=["AAA"])
        self.add_st(3002, "chartguy", "$MU weekly chart breakout", 0.4)                 # cashtag only
        self.add_st(3003, "other", "memory names breaking out", 0.3, symbols=["MU"])  # source tag only
        self.add_st(3004, "other2", "$AAA and $MU weekly chart", 0.2, symbols=["AAA", "MU"])
        self.add_st(3005, "other3", "$AAA chart", 0.1, symbols=["AAA"])
        self.add_st(3006, "other4", "$BBB breakout above resistance", 0.05, symbols=["BBB"])
        before = taste.suggestions(self.path, days=1, top=3, now=NOW)
        self.assertIn("MU", {t for p in before for t in p["tickers"]})

        self.assertEqual(taste.set_hidden_tickers(self.path, ["$mu", " MU ", ""]), ["MU"])
        self.assertEqual(taste.hidden_tickers(self.path), ["MU"])
        after = taste.suggestions(self.path, days=1, top=3, now=NOW)
        self.assertEqual(len(after), 3)  # hidden posts are dropped before the top 3 are picked
        self.assertFalse({"3002", "3003", "3004"} & {p["post_id"] for p in after})

        only_aaa = taste.suggestions(self.path, days=1, top=3, only=["$aaa"], now=NOW)
        self.assertTrue(only_aaa)
        self.assertTrue(all("AAA" in p["tickers"] for p in only_aaa))
        self.assertNotIn("MU", taste.window_tickers(self.path, days=1, now=NOW))  # hidden stays out
        self.assertEqual(taste.window_tickers(self.path, days=1, now=NOW)[0], "AAA")  # most mentioned first

        taste.set_hidden_tickers(self.path, [])
        self.assertEqual(taste.hidden_tickers(self.path), [])

    def test_style_matches_get_a_small_lift_and_a_badge(self):
        import pandas as pd
        from unittest.mock import patch
        from trade_ideas.edge import style_model

        self.taste_world()
        taste.train(self.path)
        self.add_st(3001, "chartguy", "$AAA weekly chart breakout", 0.5, symbols=["AAA"])
        self.add_st(3006, "other4", "$BBB breakout above resistance", 0.05, symbols=["BBB"])
        self.add_st(3007, "other5", "market breadth is thinning", 0.05)
        plain = {p["post_id"]: p for p in taste.suggestions(self.path, days=1, now=NOW)}
        scored = pd.DataFrame([
            {"symbol": "BBB", "date": "2026-12-18", "style_score": 0.9, "liquid": True, "like": ""},
            {"symbol": "AAA", "date": "2026-12-18", "style_score": 0.2, "liquid": True, "like": ""},
        ])
        with patch.object(style_model, "score", return_value=scored):
            lifted = {p["post_id"]: p for p in taste.suggestions(self.path, days=1, now=NOW)}
        self.assertEqual(lifted["3006"]["style_match"], ("BBB", 90))
        self.assertAlmostEqual(lifted["3006"]["score"], min(1.0, plain["3006"]["score"] + 0.05), places=6)
        self.assertNotIn("style_match", lifted["3001"])  # below [style] min_score
        if "3007" in plain:  # a no-ticker post keeps its score
            self.assertAlmostEqual(lifted["3007"]["score"], plain["3007"]["score"], places=6)
        self.overrides = {"style_boost": 0}
        with patch.object(style_model, "score", return_value=scored) as called:
            off = {p["post_id"]: p for p in taste.suggestions(self.path, days=1, now=NOW)}
        called.assert_not_called()
        self.assertNotIn("style_match", off["3006"])

    def test_for_you_page_hides_a_ticker_and_remembers_it(self):
        import os
        from streamlit.testing.v1 import AppTest

        self.taste_world()
        taste.train(self.path)
        # The page uses the real clock and a 1-day default window: date these posts an hour ago, for real.
        an_hour_ago = (NOW - datetime.now(timezone.utc)).total_seconds() / 86400 + 1 / 24
        self.add_st(3001, "chartguy", "$AAA weekly chart breakout", an_hour_ago, symbols=["AAA"])
        self.add_st(3002, "chartguy", "$MU weekly chart breakout", an_hour_ago, symbols=["MU"])
        self.add_st(3003, "chartguy", "$BBB weekly chart breakout", an_hour_ago, symbols=["BBB"])
        root = Path(__file__).resolve().parents[1]

        def open_page():
            app = AppTest.from_file(str(root / "app.py"), default_timeout=60).run()
            app.switch_page("trade_ideas/pages/combined/taste_page.py").run()
            self.assertFalse(app.exception, app.exception)
            return app

        def shown(app):  # the exact post texts on the page (cards, not "because you liked" excerpts)
            return {m.value for m in app.markdown}

        with patch.dict(os.environ, {"DB_PATH": str(self.path)}):
            app = open_page()
            self.assertIn("\\$MU weekly chart breakout", shown(app))
            box = next(m for m in app.multiselect if m.label == "Hide tickers")
            self.assertIn("MU", box.options)
            box.set_value(["MU"]).run()
            self.assertFalse(app.exception, app.exception)
            self.assertEqual(taste.hidden_tickers(self.path), ["MU"])
            self.assertNotIn("\\$MU weekly chart breakout", shown(app))
            self.assertIn("\\$AAA weekly chart breakout", shown(app))

            only = next(m for m in app.multiselect if m.label == "Show only tickers")
            self.assertNotIn("MU", only.options)  # hidden tickers aren't offered
            only.set_value(["BBB"]).run()
            self.assertFalse(app.exception, app.exception)
            self.assertIn("\\$BBB weekly chart breakout", shown(app))
            self.assertNotIn("\\$AAA weekly chart breakout", shown(app))

            reopened = open_page()  # a fresh session still hides MU, and Show only starts empty
            self.assertEqual(next(m for m in reopened.multiselect if m.label == "Hide tickers").value, ["MU"])
            self.assertEqual(next(m for m in reopened.multiselect if m.label == "Show only tickers").value, [])
            self.assertEqual(next(s for s in reopened.slider if s.label == "Posted in the last (days)").value, 1)
            self.assertNotIn("\\$MU weekly chart breakout", shown(reopened))
            self.assertIn("\\$AAA weekly chart breakout", shown(reopened))

    def test_for_you_cards_show_the_crowd_mood_from_the_latest_brief(self):
        import os
        from streamlit.testing.v1 import AppTest
        from trade_ideas.combined import market_brief

        self.taste_world()
        taste.train(self.path)
        an_hour_ago = (NOW - datetime.now(timezone.utc)).total_seconds() / 86400 + 1 / 24
        self.add_st(3002, "chartguy", "$MU weekly chart breakout", an_hour_ago, symbols=["MU"])
        mood = {"score": 60, "days": 5, "change": 20, "vs_price": "contrarian", "read": "x", "bullish_pct": 70}
        market_brief.make(self.path, gather_fn=lambda _p: {"notes": [], "candidates": [{"symbol": "MU", "mood": mood}]},
                          ask=lambda m, s: market_brief.Brief(backdrop="b", ideas=[]))
        root = Path(__file__).resolve().parents[1]
        with patch.dict(os.environ, {"DB_PATH": str(self.path)}):
            app = AppTest.from_file(str(root / "app.py"), default_timeout=60).run()
            app.switch_page("trade_ideas/pages/combined/taste_page.py").run()
            self.assertFalse(app.exception, app.exception)
            captions = [c.value for c in app.caption]
            self.assertTrue(any("Crowd mood on Stocktwits (Market brief" in c and "MU 60 ↑20 in 5d ⚖️ against the price move" in c
                                for c in captions), captions)

    def test_for_you_good_picks_and_hidden_tabs_can_undo(self):
        import os
        from streamlit.testing.v1 import AppTest

        self.taste_world()
        taste.train(self.path)
        an_hour_ago = (NOW - datetime.now(timezone.utc)).total_seconds() / 86400 + 1 / 24
        self.add_st(3001, "chartguy", "$AAA weekly chart breakout", an_hour_ago, symbols=["AAA"])
        self.add_st(3002, "chartguy", "$MU weekly chart breakout", an_hour_ago, symbols=["MU"])
        root = Path(__file__).resolve().parents[1]

        def texts(tab):
            return {m.value for m in tab.markdown}

        def cards(tab):  # each suggestion card shows its score as a "### 88%" heading
            return sum(m.value.startswith("### ") for m in tab.markdown)

        with patch.dict(os.environ, {"DB_PATH": str(self.path)}):
            app = AppTest.from_file(str(root / "app.py"), default_timeout=60).run()
            app.switch_page("trade_ideas/pages/combined/taste_page.py").run()
            self.assertFalse(app.exception, app.exception)
            first = next(m.value for m in app.tabs[0].markdown if "weekly chart breakout" in m.value)
            shown = cards(app.tabs[0])
            app.button(key="taste_yes_0").click().run()
            self.assertFalse(app.exception, app.exception)
            self.assertEqual(cards(app.tabs[0]), shown - 1)  # (it may still appear as a "because you liked")
            self.assertIn(first, texts(app.tabs[1]))  # the 👍 sits in Good picks
            liked_id = "3001" if "AAA" in first else "3002"
            app.button(key=f"taste_undo_marked_stocktwits_{liked_id}").click().run()
            self.assertEqual(cards(app.tabs[0]), shown)
            self.assertNotIn(first, texts(app.tabs[1]))

            app.button(key="taste_no_0").click().run()
            self.assertIn("Hidden (1)", app.tabs[2].label)
            hidden = taste.marked(self.path, "dismiss")[0]
            self.assertIn("weekly chart breakout", hidden["text"])
            app.button(key=f"taste_undo_dismiss_stocktwits_{hidden['post_id']}").click().run()
            self.assertIn("Hidden (0)", app.tabs[2].label)

    def test_for_you_shows_last_months_best_authors(self):
        import os
        from streamlit.testing.v1 import AppTest
        from trade_ideas.edge import leaders

        board = pd.DataFrame([{"source": "x", "author": "ace", "author_key": "ace", "calls": 4, "hit_rate": 0.75,
                               "avg_return_pct": 3.1, "best_ticker": "MU", "best_pct": 9.0, "verdict": "Follow",
                               "basis": "excess vs benchmark"}], columns=leaders.COLUMNS)
        root = Path(__file__).resolve().parents[1]
        with patch.dict(os.environ, {"DB_PATH": str(self.path)}), patch.object(leaders, "board", return_value=board):
            app = AppTest.from_file(str(root / "app.py"), default_timeout=60).run()
            app.switch_page("trade_ideas/pages/combined/taste_page.py").run()
            self.assertFalse(app.exception, app.exception)
            self.assertIn("🏅 Best authors over the last 30 days", [e.label for e in app.expander])
            table = next(d.value for d in app.dataframe if "best_ticker" in d.value.columns)
            self.assertEqual(table.iloc[0]["author"], "https://x.com/ace")
            self.assertEqual(table.iloc[0]["verdict"], "✅ Follow")

    def test_embeddings_are_cached_and_used(self):
        self.taste_world()
        self.overrides = {"use_embeddings": True}
        calls = []

        def embed(model, texts):
            calls.append(len(texts))
            return [[1.0, 0.0] if "chart" in t else [0.0, 1.0] for t in texts]

        metrics = taste.train(self.path, embed=embed)
        self.assertEqual(metrics["embed_model"], "nomic-embed-text")
        self.assertEqual(sum(calls), 72)
        calls.clear()
        taste.train(self.path, embed=embed)
        self.assertEqual(calls, [])  # every post came from the cache
        self.add_st(3001, "newbie", "a chart", 0.5)
        picks = taste.suggestions(self.path, days=1, now=NOW, embed=embed)
        self.assertEqual(calls, [1])
        self.assertEqual(picks[0]["post_id"], "3001")

    def test_missing_embedding_model_falls_back_to_words(self):
        self.taste_world()
        self.overrides = {"use_embeddings": True}
        metrics = taste.train(self.path, embed_available=lambda _m: False)
        self.assertIsNone(metrics["embed_model"])


class EmbedModelTests(TempDb):
    def test_downloads_only_when_switched_on_and_missing(self):
        pulled = []
        self.overrides = {"use_embeddings": True}
        self.assertEqual(taste.ensure_embed_model(available=lambda _m: False, pull=pulled.append),
                         "downloaded nomic-embed-text")
        self.assertIsNone(taste.ensure_embed_model(available=lambda _m: True, pull=pulled.append))
        self.overrides = {"use_embeddings": True, "auto_pull_embed_model": False}
        self.assertIsNone(taste.ensure_embed_model(available=lambda _m: False, pull=pulled.append))
        self.overrides = {"use_embeddings": False}
        self.assertIsNone(taste.ensure_embed_model(available=lambda _m: False, pull=pulled.append))
        self.assertEqual(pulled, ["nomic-embed-text"])

    def test_pull_reports_an_ollama_error(self):
        class Reply:
            def __init__(self, body): self.body = body
            def __enter__(self): return self
            def __exit__(self, *_a): return False
            def read(self): return self.body

        sent = []
        taste.pull_embed_model("m", opener=lambda req, timeout: sent.append(json.loads(req.data)) or Reply(b'{"status":"success"}'))
        self.assertEqual(sent, [{"model": "m", "stream": False}])
        with self.assertRaisesRegex(RuntimeError, "file does not exist"):
            taste.pull_embed_model("m", opener=lambda req, timeout: Reply(b'{"error":"file does not exist"}'))

    def test_pipeline_step_mentions_the_download(self):
        with patch.object(taste, "ensure_embed_model", return_value="downloaded nomic-embed-text"), patch.object(
                likes, "collect_stocktwits", return_value=(0, 30)), patch.object(taste, "needs_training", return_value=False):
            with self.db() as db:
                likes.record_collection(db, "x", new_posts=0, seen=0, status="ok")
            detail = auto_pipeline.run_likes(self.path, settings.pipeline())
        self.assertEqual(detail, "Stocktwits +0, downloaded nomic-embed-text")


class PipelineStepTests(TempDb):
    def runner(self, code=0, record=True):
        def run(command, **_kw):
            self.assertIn("--headless", command)
            if record:
                with self.db() as db:
                    likes.record_collection(db, "x", new_posts=2, seen=9, status="ok" if code == 0 else "error",
                                            detail="" if code == 0 else "no session")
            return subprocess.CompletedProcess(command, code)
        return run

    def test_collects_both_and_retrains(self):
        trained = []
        with patch.object(likes, "collect_stocktwits", return_value=(4, 30)):
            detail = auto_pipeline.run_likes(self.path, settings.pipeline(), runner=self.runner(),
                                             train=lambda p: trained.append(p) or {"positives": 9, "lift_at_10": 3.0})
        self.assertEqual(detail, "Stocktwits +4, X +2, model retrained on 9 likes, top-10 3.0x better than chance")
        self.assertEqual(trained, [self.path])

    def test_skips_when_recent_and_model_current(self):
        with self.db() as db:
            for source in likes.SOURCES:
                likes.record_collection(db, source, new_posts=0, seen=0, status="ok")
        with patch.object(taste, "needs_training", return_value=False):
            with self.assertRaises(auto_pipeline.Skipped):
                auto_pipeline.run_likes(self.path, settings.pipeline(), runner=self.runner())

    def test_x_failure_is_reported_but_stocktwits_still_counts(self):
        with patch.object(likes, "collect_stocktwits", return_value=(1, 30)), patch.object(
                taste, "needs_training", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "X likes: no session; Stocktwits \\+1"):
                auto_pipeline.run_likes(self.path, settings.pipeline(), runner=self.runner(code=1))


class ImageTests(TempDb):
    def test_x_photo_links_are_asked_at_medium_size(self):
        self.assertEqual(images.x_image_url("https://pbs.twimg.com/media/AbC?format=jpg&name=small"),
                         "https://pbs.twimg.com/media/AbC?format=jpg&name=medium")
        self.assertEqual(images.x_image_url("https://example.com/a.png"), "https://example.com/a.png")

    def test_descriptions_and_alt_text_reach_the_post_text(self):
        self.add_st(5, "chartguy", "Look at this", days_ago=1)
        with self.db() as db:
            db.execute("UPDATE st_messages SET image_url = 'https://st/5.webp' WHERE message_id = 5")
            db.commit()
            images.save(db, "stocktwits", "5", [("https://st/5b.png", "Image"), ("https://st/5c.png", "SPX vs 2018")])
            done, failed = images.describe(
                db, images.pending(db, [("stocktwits", "5")]), "vision",
                fetcher=lambda url: b"png" if "5c" not in url else (_ for _ in ()).throw(
                    __import__("urllib.error").error.HTTPError(url, 404, "Not Found", None, None)),
                asker=lambda _m, _png: "Line chart: Nasdaq 100 2026 vs 2018 historical analog.")
            self.assertEqual((done, failed), (2, 1))
            self.assertEqual(images.pending(db, [("stocktwits", "5")]), [])  # failures are not retried
            post = taste._feed_posts(db, sources=("stocktwits",))[0]
            taste.attach_images(db, [post])
        # "Image" is X's filler alt text; the failed image still gives its alt text.
        self.assertEqual(post.image_text.count("historical analog"), 2)
        self.assertIn("SPX vs 2018", post.image_text)
        self.assertNotIn("Image ", post.image_text)
        words = taste.tokens(post)
        self.assertIn("w:analog", words)
        self.assertIn("shape:image", words)
        self.assertNotEqual(post.embed_key, post.key)

    def test_a_looping_model_is_reloaded_before_giving_up(self):
        import io
        import urllib.error

        calls = []

        class Reply:
            def __init__(self, payload):
                self.payload = payload

            def __enter__(self):
                return self

            def __exit__(self, *_):
                return False

            def read(self):
                return json.dumps(self.payload).encode()

        def opener(request, timeout):
            path = request.full_url.rsplit("/", 1)[-1]
            calls.append(path)
            if path == "generate":
                return Reply({})
            if calls.count("chat") == 1:
                raise urllib.error.HTTPError(request.full_url, 500, "err", None,
                                             io.BytesIO(b'{"error":"token repeat limit reached"}'))
            return Reply({"message": {"content": "A  chart\nof SPX"}})

        self.assertEqual(images.ask("vision", b"png", opener=opener), "A chart of SPX")
        self.assertEqual(calls, ["chat", "generate", "chat"])

    def test_temporary_model_errors_are_retried_and_stop_the_run(self):
        import urllib.error

        with self.db() as db:
            def busy(_m, _p):
                raise urllib.error.HTTPError("http://ollama", 500, "Internal Server Error", None, None)

            with self.assertRaisesRegex(RuntimeError, "temporary errors in a row"):
                images.describe(db, [f"https://i/{n}" for n in range(9)], "vision",
                                fetcher=lambda _u: b"png", asker=busy, max_hiccups=3)
            self.assertEqual(db.execute("SELECT COUNT(*) FROM image_captions").fetchone()[0], 0)
            gone = urllib.error.HTTPError("https://i/x", 404, "Not Found", None, None)
            done, failed = images.describe(db, ["https://i/x"], "vision",
                                           fetcher=lambda _u: (_ for _ in ()).throw(gone), asker=busy)
            self.assertEqual((done, failed), (0, 1))
            self.assertEqual(images.pending(db, []), [])
            self.assertEqual(db.execute("SELECT COUNT(*) FROM image_captions WHERE error LIKE 'download%'").fetchone()[0], 1)

    def test_old_x_posts_get_no_image_text_so_likes_and_feed_match(self):
        self.add_x("old", "a", "old post", days_ago=10)
        self.add_x("new", "a", "new post", days_ago=1)
        with self.db() as db:
            images.save(db, "x", "old", [("https://pbs/old", "old chart")], origin="likes")
            posts = {p.post_id: p for p in taste._feed_posts(db, sources=("x",))}
            taste.attach_images(db, list(posts.values()))
            self.assertEqual(posts["old"].image_text, "")  # no scraper capture yet: X images don't count
            images.save(db, "x", "new", [("https://pbs/new", "new chart")], now=stamp(2))
            taste.attach_images(db, list(posts.values()))
        self.assertEqual(posts["old"].image_text, "")  # posted before the scraper kept images
        self.assertEqual(posts["new"].image_text, "new chart")

    def test_describe_images_covers_likes_and_feed_and_respects_the_cap(self):
        self.overrides = {"vision_model": "vision", "max_images_per_run": 2}
        self.taste_world()
        with self.db() as db:
            db.execute("UPDATE st_messages SET image_url = 'https://st/' || message_id WHERE message_id < 2003")
            db.commit()
            images.save(db, "stocktwits", "1000", [("https://st/liked", None)], origin="likes")
        asked = []
        summary = taste.describe_images(self.path, available=lambda _m: True, fetcher=lambda _u: b"png",
                                        asker=lambda _m, _p: asked.append(1) or "a chart")
        self.assertEqual(summary, "described 2 images, 2 left")
        with self.db() as db:
            first = db.execute("SELECT image_url FROM image_captions ORDER BY rowid LIMIT 1").fetchone()[0]
        self.assertEqual(first, "https://st/liked")  # liked posts first
        self.overrides = {"vision_model": "vision"}
        self.assertIn("not installed", taste.describe_images(self.path, available=lambda _m: False))
        self.overrides = {"vision_model": ""}
        self.assertEqual(taste.describe_images(self.path), "image descriptions are off")

    def test_new_descriptions_trigger_a_retrain(self):
        self.taste_world()
        taste.train(self.path)
        self.assertFalse(taste.needs_training(self.path))
        with self.db() as db:
            db.execute("INSERT INTO image_captions VALUES ('u', 'vision', 'a chart', NULL, ?)",
                       ((datetime.now(timezone.utc) + timedelta(seconds=5)).isoformat(timespec="seconds"),))
            db.commit()
        self.assertTrue(taste.needs_training(self.path))

    def test_quotes_and_link_previews_join_the_text(self):
        self.add_x("q1", "a", "This 👇", days_ago=1)
        with self.db() as db:
            images.save_context(db, "x", "q1", [("quote", "SPX 2026 vs 2018 analog"), ("card", "")], now=stamp(2))
            post = taste._feed_posts(db, sources=("x",))[0]
            taste.attach_images(db, [post])
        self.assertEqual(post.image_text, "Quoting: SPX 2026 vs 2018 analog")
        self.assertIn("w:analog", taste.tokens(post))

    def test_backfill_fills_old_x_posts_and_makes_them_count(self):
        self.taste_world()
        for i in range(3):
            self.like("x", f"9{i}", "macro", f"old liked post {i}", days_ago=30 + i)
            self.add_x(f"8{i}", "noise", f"old feed post {i}", days_ago=20 + i)
        with self.db() as db:
            images.save_context(db, "x", "x1", [("quote", "new capture")], now=stamp(1.5))  # scraper began
            todo = x_backfill.targets(db)
        self.assertEqual(todo[:3], ["90", "91", "92"])  # liked posts first
        self.assertEqual(set(todo[3:]), {"80", "81", "82"})
        payloads = {
            "90": {"id_str": "90", "mediaDetails": [{"type": "photo", "media_url_https": "https://pbs.twimg.com/media/AB.jpg",
                                                     "ext_alt_text": "NDX analog"}],
                   "quoted_tweet": {"text": "2018 rhymes"}},
            "91": None,
            "80": {"id_str": "80", "card": {"binding_values": {"title": {"string_value": "Fed holds"},
                                                               "vanity_url": {"string_value": "reuters.com"}}}},
        }

        def fetcher(post_id):
            if post_id == "92":
                raise x_backfill.requests.ConnectionError("reset")
            return payloads.get(post_id, {"id_str": post_id})

        counts = x_backfill.run(self.path, fetcher=fetcher, pause=lambda _s: None)
        self.assertEqual({k: counts[k] for k in ("ok", "gone", "error", "images", "quotes", "cards")},
                         {"ok": 4, "gone": 1, "error": 1, "images": 1, "quotes": 1, "cards": 1})
        with self.db() as db:
            posts = {p.post_id: p for p in taste._feed_posts(db, sources=("x",)) + taste.liked(db) if p.source == "x"}
            taste.attach_images(db, list(posts.values()))
            self.assertEqual(x_backfill.targets(db), ["92"])  # errors are tried again
        self.assertEqual(posts["90"].image_text, "Quoting: 2018 rhymes NDX analog")
        self.assertEqual(posts["80"].image_text, "Link: reuters.com Fed holds")
        self.assertEqual(x_backfill.token("2131511829834748109"), "56cb3y74evw4")

    def test_image_text_waits_until_likes_and_the_rest_are_equally_processed(self):
        self.taste_world()
        with self.db() as db:
            db.execute("UPDATE st_messages SET image_url = 'https://st/' || message_id WHERE message_id < 2005")
            db.commit()
            images.save(db, "stocktwits", "1000", [("https://st/liked", None)], origin="likes")
            images.describe(db, ["https://st/liked"], "vision", fetcher=lambda _u: b"png",
                            asker=lambda _m, _p: "weekly chart breakout")  # only the liked image so far
        metrics = taste.train(self.path)
        self.assertFalse(metrics["uses_extras"])
        self.assertEqual(metrics["extras_waiting"]["images"], 5)
        with self.db() as db:
            images.describe(db, [f"https://st/{n}" for n in range(2000, 2005)], "vision",
                            fetcher=lambda _u: b"png", asker=lambda _m, _p: "a meme")
        metrics = taste.train(self.path)
        self.assertTrue(metrics["uses_extras"])
        with self.db() as db:
            self.assertTrue(taste.load(db)[1]["uses_extras"])

    def test_stocktwits_likes_keep_their_chart(self):
        self.assertEqual(likes.stocktwits_image({"entities": {"chart": {"large": "https://c/l.png"}}}), "https://c/l.png")
        self.assertIsNone(likes.stocktwits_image({"entities": {}}))


if __name__ == "__main__":
    unittest.main()
