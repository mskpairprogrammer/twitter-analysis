"""YouTube calls credited to the person speaking (trade_ideas.youtube.yt_speakers and scorecard._youtube_calls)."""

from __future__ import annotations

import contextlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from trade_ideas.core import medallion
from trade_ideas.edge import scorecard
from trade_ideas.stocktwits import stocktwits_store
from trade_ideas.youtube import yt_speakers


def takeaway(symbol: str, direction: str, speaker: str = "", text: str = "view") -> dict:
    return {"instrument": symbol, "symbol": symbol, "direction": direction, "speaker": speaker, "text": text}


class NamesTest(unittest.TestCase):
    def test_clean_keeps_one_person_and_drops_roles_and_pairs(self):
        self.assertEqual(yt_speakers.clean("Dr. Nick Colas (DataTrek Research)"), "Nick Colas")
        self.assertEqual(yt_speakers.clean("Nick Colas, co-founder of DataTrek"), "Nick Colas")
        self.assertEqual(yt_speakers.clean("Jessica Rabe of DataTrek"), "Jessica Rabe")
        self.assertEqual(yt_speakers.clean("Tom Lee - Fundstrat"), "Tom Lee")
        self.assertEqual(yt_speakers.clean("Jane Doe, CFA"), "Jane Doe")
        self.assertEqual(yt_speakers.clean("Felix Zulauf"), "Felix Zulauf")
        for junk in ("", "Unknown", "the host", "CNBC anchor", "Nick Colas and Jessica Rabe", "Colas & Rabe",
                     "Guest 2", "Host / guest", "Speaker", "a strategist at Goldman"):
            self.assertEqual(yt_speakers.clean(junk), "", junk)

    def test_key_matches_nicknames_and_middle_initials(self):
        self.assertEqual(yt_speakers.key("Nick Colas"), yt_speakers.key("Nicholas J. Colas"))
        self.assertEqual(yt_speakers.key("Tom Lee"), "thomas lee")
        self.assertNotEqual(yt_speakers.key("Nick Colas"), yt_speakers.key("Jessica Rabe"))

    def test_names_pick_the_common_spelling_surnames_and_aliases(self):
        names = yt_speakers.Names(["Nick Colas", "Nick Colas", "Nicholas Colas", "Jessica Rabe", "Felix Zulauf"])
        self.assertEqual(names.resolve("Nicholas J. Colas"), "Nick Colas")  # the spelling used most
        self.assertEqual(names.resolve("Colas"), "Nick Colas")             # one known Colas
        self.assertEqual(names.resolve("Rabe"), "Jessica Rabe")
        self.assertEqual(names.resolve("Tom"), "")                          # a first name alone is no one
        self.assertEqual(names.resolve("Lyn Alden"), "Lyn Alden")           # new people pass through
        aliased = yt_speakers.Names(["Nick Colas"], {"Nicholas Colas": "Nicholas Colas", "Zulauf": "Felix Zulauf"})
        self.assertEqual(aliased.resolve("Nick Colas"), "Nicholas Colas")
        self.assertEqual(aliased.resolve("Zulauf"), "Felix Zulauf")

    def test_in_title_needs_exactly_one_known_full_name(self):
        names = yt_speakers.Names(["Nick Colas", "Jessica Rabe"])
        self.assertEqual(names.in_title("Nick Colas: why the S&P keeps rising"), "Nick Colas")
        self.assertEqual(names.in_title("Nicholas Colas on CNBC"), "Nick Colas")
        self.assertEqual(names.in_title("Nick Colas and Jessica Rabe: 2027 outlook"), "")  # two people
        self.assertEqual(names.in_title("Colas sees a pullback"), "")                     # surname only
        self.assertEqual(names.in_title("Felix Zulauf warns", ["Felix Zulauf"]), "Felix Zulauf")

    def test_view_speakers_follow_the_view_save_keeps(self):
        items = [takeaway("SPX", "neutral", "A Person"), takeaway("SPY", "bullish", "Nick Colas"),
                 takeaway("SPX", "bearish", "Jessica Rabe"), takeaway("NVDA", "bearish")]
        self.assertEqual(yt_speakers.view_speakers(items), {"SPX": "Nick Colas", "NVDA": ""})


class _Seeded(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "calls.db"
        from trade_ideas.youtube import yt_store, yt_summary

        with contextlib.closing(medallion.connect(self.path)) as db:
            medallion.init_schema(db)
            stocktwits_store.ensure_schema(db)
            yt_store.ensure_schema(db)
            yt_summary.ensure_schema(db)
            db.commit()

    def tearDown(self):
        self.tmp.cleanup()

    def video(self, vid: str, channel: str, published: str, items: list[dict], *, title: str = "t",
              seen_at: str | None = None) -> None:
        from trade_ideas.youtube import yt_summary

        views = yt_speakers.view_speakers(items)
        with contextlib.closing(medallion.connect(self.path)) as db:
            db.execute("INSERT INTO yt_videos (video_id, title, channel_title, published_at, fetched_at) "
                       "VALUES (?, ?, ?, ?, 'f')", (vid, title, channel, published))
            db.execute("INSERT INTO yt_summaries (video_id, status, kind, overview, takeaways, model, at) "
                       "VALUES (?, 'ok', 'outlook', 'o', ?, 'm', 'now')", (vid, json.dumps(items)))
            db.executemany("INSERT INTO yt_views (video_id, symbol, direction) VALUES (?, ?, ?)",
                           [(vid, yt_summary.normalize_symbol(s), d)
                            for s, d in ((s, next(i["direction"] for i in items
                                                  if yt_summary.normalize_symbol(i["symbol"]) == s
                                                  and i["direction"] in ("bullish", "bearish")))
                                         for s in views)])
            if seen_at:
                db.execute("INSERT INTO yt_feed (video_id, channel_id, seen_at) VALUES (?, 'c', ?)", (vid, seen_at))
            db.commit()

    def youtube_calls(self, **settings_youtube):
        from trade_ideas.core import settings

        cfg = {**settings.youtube(), "favorite_people": [], "speaker_aliases": {}, **settings_youtube}
        with patch.object(settings, "youtube", return_value=cfg):
            calls = scorecard.collect_calls(self.path, youtube=True)
        return calls[calls.source == "youtube"]



class YouTubeCallsTest(_Seeded):
    def test_a_guest_is_scored_across_channels_and_each_view_counts_once(self):
        self.video("cnbc1", "CNBC Television", "2026-12-01T15:00:00Z",
                   [takeaway("SPX", "bullish", "Nicholas J. Colas"), takeaway("GOLD", "bearish", "Jessica Rabe")],
                   seen_at="2026-12-01T16:00:00")
        self.video("dt1", "Nick Colas and Jessica Rabe of DataTrek Research", "2026-12-03T15:00:00Z",
                   [takeaway("NVDA", "bullish", "Nick Colas"), takeaway("SPX", "bearish", "Nick Colas")])
        self.video("yahoo1", "Yahoo Finance", "2026-12-04T15:00:00Z",
                   [takeaway("AAPL", "bullish", ""), takeaway("TSLA", "bearish", "Nick Colas and Jessica Rabe"),
                    takeaway("MSFT", "bullish", "Colas")])
        calls = self.youtube_calls()
        self.assertEqual(len(calls), 7)  # one call per stored view: nobody's view is counted twice
        by = {(r.ticker, r.call_date): r.author for r in calls.itertuples()}
        self.assertEqual(by[("SPX", "2026-12-01")], "Nick Colas")
        self.assertEqual(by[("SPX", "2026-12-03")], "Nick Colas")
        self.assertEqual(by[("NVDA", "2026-12-03")], "Nick Colas")
        self.assertEqual(by[("GLD", "2026-12-01")], "Jessica Rabe")
        self.assertEqual(by[("MSFT", "2026-12-04")], "Nick Colas")          # surname of a known speaker
        self.assertEqual(by[("AAPL", "2026-12-04")], "Yahoo Finance")       # nobody named: the channel
        self.assertEqual(by[("TSLA", "2026-12-04")], "Yahoo Finance")       # two people: the channel
        self.assertEqual(set(calls[calls.author == "Nick Colas"].author_key), {"nick colas"})
        seen = dict(zip(calls.message_id + calls.ticker, calls.captured_at))
        self.assertEqual(seen["cnbc1SPX"], "2026-12-01T16:00:00")
        self.assertTrue(pd.isna(seen["dt1NVDA"]))

    def test_older_summaries_use_a_known_name_in_the_title(self):
        self.video("new1", "CNBC Television", "2026-12-17T15:00:00Z", [takeaway("SPX", "bullish", "Nick Colas")])
        self.video("old1", "Yahoo Finance", "2026-12-01T15:00:00Z", [takeaway("NVDA", "bullish")],
                   title="Nick Colas: chips still lead")
        self.video("old2", "Real Vision", "2026-12-01T15:00:00Z", [takeaway("GOLD", "bullish")],
                   title="Felix Zulauf's warning")
        self.video("old3", "Yahoo Finance", "2026-12-02T15:00:00Z",
                   [takeaway("AMD", "bullish"), takeaway("AAPL", "bearish", "Lyn Alden")],
                   title="Nick Colas and others")  # this summary names speakers, just not for AMD
        calls = self.youtube_calls(favorite_people=["Felix Zulauf"])
        by = dict(zip(calls.ticker, calls.author))
        self.assertEqual(by["NVDA"], "Nick Colas")
        self.assertEqual(by["GLD"], "Felix Zulauf")
        self.assertEqual(by["AMD"], "Yahoo Finance")
        self.assertEqual(by["AAPL"], "Lyn Alden")

    def test_aliases_merge_other_spellings(self):
        self.video("a", "Chan A", "2026-12-01T15:00:00Z", [takeaway("SPX", "bullish", "Thomas Lee")])
        self.video("b", "Chan B", "2026-12-02T15:00:00Z", [takeaway("NVDA", "bullish", "Tommy Lee")])
        self.video("c", "Chan C", "2026-12-03T15:00:00Z", [takeaway("AMD", "bullish", "Tom Lee of Fundstrat")])
        self.assertEqual(set(self.youtube_calls().author), {"Thomas Lee"})  # nicknames match by themselves
        self.assertEqual(set(self.youtube_calls(speaker_aliases={"Thomas Lee": "Tom Lee"}).author), {"Tom Lee"})

    def test_one_vote_per_person_in_the_ticker_dossier(self):
        self.video("cnbc1", "CNBC Television", "2026-12-07T15:00:00Z", [takeaway("SPX", "bullish", "Nick Colas")])
        self.video("dt1", "DataTrek Research", "2026-12-07T18:00:00Z", [takeaway("SPX", "bullish", "Nick Colas")])
        calls = self.youtube_calls()
        self.assertEqual(len(calls), 1)  # the same call on two channels the same day is one call
        frame = scorecard.ticker_dossier(calls, calls.iloc[0:0], days=3, spike=99)
        self.assertEqual((frame.loc[0, "authors"], frame.loc[0, "yt_net"]), (1, 1))

    def test_backtest_calls_add_youtube_only_when_asked(self):
        self.video("a", "Chan A", "2026-12-01T15:00:00Z", [takeaway("SPX", "bullish", "Nick Colas")])
        self.assertTrue(scorecard.backtest_calls(self.path, fresh_hours=0).empty)
        with_youtube = scorecard.backtest_calls(self.path, fresh_hours=0, youtube=True)
        self.assertEqual(list(with_youtube.author), ["Nick Colas"])

    def test_backfill_names_speakers_from_the_saved_summary_once(self):
        self.video("old1", "Yahoo Finance", "2026-12-01T15:00:00Z",
                   [takeaway("NVDA", "bullish"), takeaway("AMD", "bearish")])
        self.video("new1", "CNBC Television", "2026-12-17T15:00:00Z", [takeaway("SPX", "bullish", "Nick Colas")])
        self.assertEqual(yt_speakers.pending(self.path), ["old1"])
        asked = []

        def ask(model, text):
            asked.append(text)
            return ["Nick Colas, DataTrek", "the host"]

        counts = yt_speakers.backfill(self.path, engine="gemini", ask=ask)
        self.assertEqual(counts, {"asked": 1, "named": 1, "failed": 0})
        self.assertIn("1. NVDA: view", asked[0])
        self.assertNotIn("transcript", asked[0].lower())
        self.assertEqual(yt_speakers.pending(self.path), [])  # asked once, even where nobody was named
        self.assertEqual(yt_speakers.backfill(self.path, engine="gemini", ask=ask)["asked"], 0)
        by = dict(zip(*[getattr(self.youtube_calls(), c) for c in ("ticker", "author")]))
        self.assertEqual(by["NVDA"], "Nick Colas")
        self.assertEqual(by["AMD"], "Yahoo Finance")

    def test_backfill_survives_a_failed_answer(self):
        self.video("old1", "Yahoo Finance", "2026-12-01T15:00:00Z", [takeaway("NVDA", "bullish")])

        def broken(model, text):
            raise RuntimeError("503 UNAVAILABLE")

        counts = yt_speakers.backfill(self.path, engine="gemini", ask=broken)
        self.assertEqual(counts["failed"], 1)
        self.assertEqual(yt_speakers.pending(self.path), ["old1"])  # tried again next time


class AuthorsPageTest(_Seeded):
    def test_authors_page_lists_youtube_speakers_and_offers_find_speakers(self):
        import os

        from streamlit.testing.v1 import AppTest

        from trade_ideas.core import market_data

        channels = ["CNBC Television", "DataTrek Research", "Yahoo Finance"]
        for i in range(6):
            self.video(f"v{i}", channels[i % 3], "2026-12-01T15:00:00Z",
                       [takeaway(f"T{i}", "bullish", "Nicholas Colas" if i == 0 else "Nick Colas")])
        self.video("old", "Real Vision", "2026-12-01T15:00:00Z", [takeaway("T6", "bullish")])
        rows = []
        for symbol in [f"T{i}" for i in range(7)] + ["SPY"]:
            step = 1 if symbol == "SPY" else 5
            for day in range(15):
                close = 100.0 + step * day
                rows.append((symbol, f"2026-12-{day + 1:02d}", close, close * 1.01, close * 0.99, close, 1000.0))
        with contextlib.closing(medallion.connect(self.path)) as db:
            market_data.ensure_schema(db)
            db.executemany("INSERT OR REPLACE INTO price_bars (symbol,bar_date,open,high,low,close,volume) "
                           "VALUES (?,?,?,?,?,?,?)", rows)
            db.commit()
        page = Path(__file__).resolve().parents[1] / "trade_ideas" / "pages" / "edge" / "authors_page.py"
        with patch.dict(os.environ, {"DB_PATH": str(self.path)}):
            at = AppTest.from_file(str(page), default_timeout=60).run(timeout=60)
            self.assertEqual(len(at.exception), 0, at.exception)
            at.selectbox(key="authors_source").set_value("youtube").run(timeout=60)
            self.assertEqual(len(at.exception), 0, at.exception)
            card = at.dataframe[0].value
            self.assertEqual(set(card["source"]), {"youtube"})
            colas = card[card["author"].str.contains("Nick%2BColas|Nick\\+Colas", regex=True)]
            self.assertEqual(len(colas), 1, card[["author", "calls"]])
            self.assertEqual(int(colas.iloc[0]["calls"]), 6)  # one record across three channels
            self.assertTrue(colas.iloc[0]["author"].startswith("https://www.youtube.com/results?"))
            self.assertIn("authors_find_speakers", [b.key for b in at.button])
            self.assertIn("1 older summaries", " ".join(c.value for c in at.caption))


if __name__ == "__main__":
    unittest.main()
