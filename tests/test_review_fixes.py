"""Tests for the code-review fixes: plan replay, honest timing, agreement, alerts, evidence, prices, jobs."""

from __future__ import annotations

import contextlib
import os
import tempfile
import threading
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from trade_ideas.combined import alerts
from trade_ideas.combined import combined_rankings
from trade_ideas.core import bg_jobs
from trade_ideas.core import market_data
from trade_ideas.core import medallion
from trade_ideas.edge import edge_store
from trade_ideas.edge import evidence
from trade_ideas.edge import idea_tracker
from trade_ideas.edge import safety
from trade_ideas.edge import scorecard
from trade_ideas.edge import setups
from trade_ideas.stocktwits import stocktwits_store


def bars(rows, start="2026-12-07"):
    """Daily bars from (open, high, low, close) rows, one per business day."""
    days = pd.bdate_range(start, periods=len(rows)).strftime("%Y-%m-%d")
    return pd.DataFrame({
        "symbol": "AAA", "bar_date": days,
        "open": [r[0] for r in rows], "high": [r[1] for r in rows], "low": [r[2] for r in rows],
        "close": [r[3] for r in rows], "volume": 1_000_000,
    })


class GapThroughStopTests(unittest.TestCase):
    """Fix 1: a stop the price gaps through fills at the open, not at the stop."""

    def test_replay_plan_exits_at_the_open_below_the_stop(self):
        frame = bars([(100, 101, 99, 100), (80, 82, 79, 81)])
        result = setups.replay_plan(frame, "long", 100.0, 110.0, 95.0, "2026-12-07")
        self.assertEqual((result.outcome, result.exit_px), ("Stopped out", 80.0))

    def test_replay_plan_short_gap_up_and_a_plain_stop(self):
        frame = bars([(100, 101, 99, 100), (120, 121, 118, 119)])
        self.assertEqual(setups.replay_plan(frame, "short", 100.0, 90.0, 105.0, "2026-12-07").exit_px, 120.0)
        touched = bars([(100, 101, 99, 100), (98, 99, 94, 96)])  # opens above the stop, trades through it
        self.assertEqual(setups.replay_plan(touched, "long", 100.0, 110.0, 95.0, "2026-12-07").exit_px, 95.0)

    def test_idea_tracker_replay_charges_the_gap(self):
        frame = bars([(100, 101, 99, 100), (80, 82, 79, 81)])
        out = idea_tracker.replay(frame, None, "long", 100.0, 110.0, 95.0, "2026-12-07T13:00:00Z", "2026-12-07",
                                  fill_days=3, hold_days=10, slip=0.0)
        self.assertEqual((out["plan_outcome"], out["plan_pnl_pct"], out["plan_r"]), ("Stopped out", -20.0, -4.0))


class TargetBeforeFillTests(unittest.TestCase):
    """Fix 2: on the bar that fills the entry only the stop counts."""

    def test_target_on_the_fill_bar_waits_for_the_next_bar(self):
        frame = bars([(103, 106, 99, 104), (104, 104.5, 102, 103)])  # fill at 100 and a 106 high, order unknown
        result = setups.replay_plan(frame, "long", 100.0, 105.0, 95.0, "2026-12-07")
        self.assertEqual(result.outcome, "Open")
        later = bars([(103, 106, 99, 104), (104, 107, 103, 106)])
        result = setups.replay_plan(later, "long", 100.0, 105.0, 95.0, "2026-12-07")
        self.assertEqual((result.outcome, result.exit_px, result.bars_held), ("Target hit", 105.0, 1))

    def test_stop_on_the_fill_bar_still_counts_at_the_stop(self):
        frame = bars([(90, 101, 89, 92)])  # opens below the stop, fills later at 100, closes near the low
        result = setups.replay_plan(frame, "long", 100.0, 110.0, 95.0, "2026-12-07")
        self.assertEqual((result.outcome, result.exit_px), ("Stopped out", 95.0))

    def test_idea_tracker_replay_skips_the_target_on_the_fill_bar(self):
        frame = bars([(103, 112, 99, 104)])
        out = idea_tracker.replay(frame, None, "long", 100.0, 110.0, 95.0, "2026-12-07T13:00:00Z", "2026-12-07",
                                  fill_days=3, hold_days=10, slip=0.0)
        self.assertEqual(out["plan_outcome"], "Open")


class TempDb(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "fixes.db"
        with contextlib.closing(medallion.connect(self.path)) as db:
            medallion.init_schema(db)
            stocktwits_store.ensure_schema(db)
            combined_rankings.ensure_schema(db)
            market_data.ensure_schema(db)
            edge_store.ensure_schema(db)

    def add_bars(self, frame):
        with contextlib.closing(medallion.connect(self.path)) as db:
            db.executemany("INSERT OR REPLACE INTO price_bars VALUES (?,?,?,?,?,?,?)",
                           frame[market_data.BAR_COLUMNS].itertuples(index=False, name=None))
            db.commit()


class RankingTimeTests(TempDb):
    """Fix 3: the track record scores from the later of the post and the first ranking."""

    def test_ranked_start_picks_the_later_time(self):
        self.assertEqual(idea_tracker.ranked_start("2026-12-01T13:00:00Z", "2026-12-03T15:00:00+00:00"),
                         "2026-12-03T15:00:00+00:00")
        self.assertEqual(idea_tracker.ranked_start("2026-12-03T13:00:00Z", "2026-12-01T15:00:00+00:00"),
                         "2026-12-03T13:00:00Z")
        self.assertEqual(idea_tracker.ranked_start("2026-12-03T13:00:00Z", None), "2026-12-03T13:00:00Z")

    def test_a_late_ranking_is_scored_from_the_ranking_with_the_post_number_beside_it(self):
        closes = [100, 102, 104, 106, 106, 106, 106, 106, 106, 106]
        frame = pd.DataFrame({"symbol": "RUN", "bar_date": pd.bdate_range("2026-12-01", periods=10).strftime("%Y-%m-%d"),
                              "open": closes, "high": [c * 1.005 for c in closes], "low": [c * 0.995 for c in closes],
                              "close": closes, "volume": 1e6})
        spy = frame.assign(symbol="SPY", open=100.0, high=100.5, low=99.5, close=100.0)
        self.add_bars(pd.concat([frame, spy]))
        with contextlib.closing(medallion.connect(self.path)) as db:
            db.execute("INSERT INTO combined_ranking_jobs (job_id,created_at,model,x_count,st_count,status) "
                       "VALUES ('late','2026-12-04T15:00:00+00:00','m',1,0,'completed')")
            db.commit()
        pool = [{"source": "x", "message_id": "1", "ticker": "RUN", "direction": "long", "score": 80,
                 "created_at": "2026-12-01T13:00:00Z", "market_date": "2026-12-01"}]
        # recorded now (as a live ranking would be), but the job row says when the ranking was made
        idea_tracker.record_job(self.path, "late", pool, sent={("x", "1")}, ranks={("x", "1"): 1})
        row = idea_tracker.evaluate(self.path, horizons=[3]).iloc[0]
        self.assertEqual(row["scored_from"], "ranking")
        self.assertAlmostEqual(row["post_ret_3d"], 3.8, places=1)  # the run-up before the ranking (less slippage)
        self.assertAlmostEqual(row["ret_3d"], -0.2, places=1)      # what you could actually have caught


class SameDayAgreementTests(unittest.TestCase):
    """Fix 4: a call made later the same day never counts as agreement for an earlier call."""

    def test_only_earlier_same_day_calls_agree(self):
        calls = pd.DataFrame([
            {"source": "x", "author": "@a", "author_key": "a", "ticker": "NVDA", "direction": 1,
             "call_date": "2026-12-08", "url": "u1", "message_id": "1", "posted_at": "2026-12-08T15:00:00Z"},
            {"source": "x", "author": "@b", "author_key": "b", "ticker": "NVDA", "direction": 1,
             "call_date": "2026-12-08", "url": "u2", "message_id": "2", "posted_at": "2026-12-08T20:30:00Z"},
            {"source": "x", "author": "@c", "author_key": "c", "ticker": "NVDA", "direction": 1,
             "call_date": "2026-12-08", "url": "u3", "message_id": "3", "posted_at": None},
            {"source": "x", "author": "@d", "author_key": "d", "ticker": "NVDA", "direction": 1,
             "call_date": "2026-12-05", "url": "u4", "message_id": "4", "posted_at": None},
        ])
        featured = scorecard.add_features(calls, calls, pd.DataFrame()).set_index("message_id")
        self.assertEqual(featured.loc["1", "confluence"], "+1 author")   # d, days before; not b (later)
        self.assertEqual(featured.loc["2", "confluence"], "+2 or more")  # a earlier today, plus d
        self.assertEqual(featured.loc["3", "confluence"], "+1 author")   # no time: only earlier days count


class AlertGateTests(TempDb):
    """Fix 5: an author passes the alert gate only by beating the average call."""

    def test_a_one_call_loser_no_longer_passes_on_shrinkage(self):
        with contextlib.closing(medallion.connect(self.path)) as db:
            db.execute("INSERT INTO combined_ranking_jobs (job_id,created_at,model,x_count,st_count,status) "
                       "VALUES ('j','2026-12-08T15:00:00+00:00','m',2,0,'completed')")
            db.executemany(
                "INSERT INTO combined_ranking_items (job_id,rank,source,message_id,ticker,direction,entry,target,stop,"
                "author,rationale) VALUES ('j',?,'x',?,?,'long','100','110','95',?, 'r')",
                [(1, "1", "ONE", "@once"), (2, "2", "TWO", "@good")],
            )
            db.commit()
        for symbol in ("ONE", "TWO"):
            self.add_bars(bars([(99, 100, 98, 99)] * 25, start="2026-11-03").assign(symbol=symbol))
        k, global_mean = 20, 0.5
        once = ((1 * -5.0 + k * global_mean) / (1 + k), 1, -5.0)  # +0.24: above zero, below the average
        good = ((30 * 1.5 + k * global_mean) / (30 + k), 30, 1.5)
        self.assertGreater(once[0], 0)
        ev = evidence.Evidence(global_mean=global_mean, authors={("x", "once"): once, ("x", "good"): good})
        sent = []
        with patch.object(safety, "hype_tickers", return_value={}):
            alerts.send(self.path, ev=ev, channels={"t": lambda title, body: sent.append(body) or True})
        self.assertEqual(len(sent), 1)
        self.assertIn("TWO", sent[0])


class AlertGateThinRecordTests(TempDb):
    """Second review: one lucky call, or a losing record in a losing feed, doesn't pass the gate."""

    def seed(self, authors):
        with contextlib.closing(medallion.connect(self.path)) as db:
            db.execute("INSERT INTO combined_ranking_jobs (job_id,created_at,model,x_count,st_count,status) "
                       "VALUES ('j','2026-12-08T15:00:00+00:00','m',3,0,'completed')")
            db.executemany(
                "INSERT INTO combined_ranking_items (job_id,rank,source,message_id,ticker,direction,entry,target,stop,"
                "author,rationale) VALUES ('j',?,'x',?,?,'long','100','110','95',?, 'r')",
                [(i + 1, str(i + 1), symbol, f"@{author}") for i, (symbol, author) in enumerate(authors)],
            )
            db.commit()
        for symbol, _ in authors:
            self.add_bars(bars([(99, 100, 98, 99)] * 25, start="2026-11-03").assign(symbol=symbol))

    def alerted(self, ev) -> list[str]:
        sent = []
        with patch.object(safety, "hype_tickers", return_value={}):
            alerts.send(self.path, ev=ev, channels={"t": lambda title, body: sent.append(body) or True})
        return sent

    def test_one_lucky_call_no_longer_beats_the_average(self):
        self.seed([("LUCK", "lucky"), ("PRO", "pro")])
        k, mean = 20, 0.5
        lucky = ((1 * 6.0 + k * mean) / (1 + k), 1, 6.0)   # +0.76: above the average on one call
        pro = ((30 * 1.5 + k * mean) / (30 + k), 30, 1.5)
        sent = self.alerted(evidence.Evidence(global_mean=mean, authors={("x", "lucky"): lucky, ("x", "pro"): pro}))
        self.assertEqual(len(sent), 1)
        self.assertIn("PRO", sent[0])
        self.assertNotIn("LUCK", sent[0])

    def test_beating_a_negative_average_is_not_a_positive_record(self):
        self.seed([("LOSS", "loser")])
        k, mean = 20, -1.0
        loser = ((30 * -0.4 + k * mean) / (30 + k), 30, -0.4)  # -0.64: better than the feed, still losing
        self.assertGreater(loser[0], mean)
        self.assertEqual(self.alerted(evidence.Evidence(global_mean=mean, authors={("x", "loser"): loser})), [])


class AlertRetryTests(TempDb):
    """Second review: an alert nobody received is not recorded as sent."""

    def test_a_failed_delivery_is_tried_again_next_run(self):
        with contextlib.closing(medallion.connect(self.path)) as db:
            db.execute("INSERT INTO combined_ranking_jobs (job_id,created_at,model,x_count,st_count,status) "
                       "VALUES ('j','2026-12-08T15:00:00+00:00','m',1,0,'completed')")
            db.execute("INSERT INTO combined_ranking_items (job_id,rank,source,message_id,ticker,direction,entry,"
                       "target,stop,author,rationale) VALUES ('j',1,'x','1','GOOD','long','100','110','95','@pro','r')")
            db.commit()
        self.add_bars(bars([(99, 100, 98, 99)] * 25, start="2026-11-03").assign(symbol="GOOD"))
        ev = evidence.Evidence(authors={("x", "pro"): (1.0, 30, 1.2)}, verdicts={("x", "pro"): "Follow"})

        def broken(title, body):
            raise OSError("no toast here")

        with patch.object(safety, "hype_tickers", return_value={}):
            failed = alerts.send(self.path, ev=ev, channels={"toast": broken, "email": lambda t, b: False})
            delivered = alerts.send(self.path, ev=ev, channels={"toast": lambda t, b: True})
        self.assertEqual(failed, [])
        self.assertEqual(len(delivered), 1)
        self.assertEqual(alerts.recent(self.path)["channels"].tolist(), ["toast"])

    def test_a_failed_confluence_alert_is_tried_again(self):
        def dossier(path, *, days, as_of):
            return pd.DataFrame([{"ticker": "MU", "consensus": "Bullish", "sources_agree": 3, "x_net": 4,
                                  "st_net": 2, "yt_net": 2, "authors": 8}])

        now = datetime(2026, 12, 12, 15, tzinfo=timezone.utc)
        failed = alerts.send_confluence(self.path, channels={"t": lambda t, b: False}, now=now, dossier=dossier)
        sent = alerts.send_confluence(self.path, channels={"t": lambda t, b: True}, now=now, dossier=dossier)
        self.assertEqual((failed, len(sent)), ([], 1))


class ReplayStartTests(unittest.TestCase):
    """Second review: a journaled plan or a decision is replayed from the first bar after it was logged."""

    def test_the_start_day_follows_the_new_york_session(self):
        self.assertEqual(setups.replay_start("2026-12-08T13:00:00+00:00"), "2026-12-08")  # 8:00 NY, before the open
        self.assertEqual(setups.replay_start("2026-12-08T18:00:00+00:00"), "2026-12-09")  # 13:00 NY, mid-session
        self.assertEqual(setups.replay_start("2026-12-09T02:00:00+00:00"), "2026-12-09")  # 21:00 NY on the 8th
        self.assertEqual(setups.replay_start("2026-12-12T15:00:00+00:00"), "2026-12-13")  # Saturday
        self.assertEqual(setups.replay_start("2026-12-08"), "2026-12-08")  # a bare date: from that day

    def test_a_stop_hit_before_the_trade_was_logged_does_not_count(self):
        # Day 1 dips to 94 in the morning; the trade (entry 100, stop 95) is journaled that afternoon.
        # Day 1's bar touches both, but its dip came first: the replay starts on day 2, which fills at 100.
        day_bars = bars([(100, 101, 94, 100), (100, 103, 99, 102), (102, 104, 101, 103)])
        entries = pd.DataFrame([{"id": 1, "created_at": "2026-12-07T19:00:00+00:00", "source": "manual",
                                 "author": None, "ticker": "AAA", "side": "long", "entry": 100.0, "target": 120.0,
                                 "stop": 95.0, "url": None, "thesis": None, "status": "open", "notes": None,
                                 "closed_at": None, "exit_price": None}])
        out = edge_store.evaluate_journal(entries, day_bars, {"AAA": {"price": 103.0}})
        self.assertEqual(out["outcome"].iloc[0], "Open")
        from trade_ideas.edge import risk

        decided = pd.DataFrame([{"decision": "take", "ticker": "AAA", "side": "long", "entry": 100.0,
                                 "target": 120.0, "stop": 95.0, "created_at": "2026-12-07T19:00:00+00:00"}])
        self.assertEqual(risk.review_decisions(decided, day_bars)["outcome"].iloc[0], "Open")


class FreshCallTests(unittest.TestCase):
    """Fix 6: an optional filter scores authors only on calls seen soon after posting."""

    def test_fresh_calls_keeps_calls_seen_within_the_window(self):
        calls = pd.DataFrame({
            "message_id": ["fast", "slow", "unknown"],
            "posted_at": ["2026-12-08T14:00:00Z", "2026-12-08T14:00:00Z", None],
            "captured_at": ["2026-12-08T15:30:00+00:00", "2026-12-10T09:00:00+00:00", "2026-12-08T15:00:00+00:00"],
        })
        self.assertEqual(scorecard.fresh_calls(calls, 6)["message_id"].tolist(), ["fast"])
        self.assertTrue(scorecard.fresh_calls(calls.drop(columns="captured_at"), 6).empty)

    def test_collect_calls_records_when_each_call_was_first_seen_and_the_default_is_off(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "c.db"
            with contextlib.closing(medallion.connect(path)) as db:
                medallion.init_schema(db)
                stocktwits_store.ensure_schema(db)
                for tid, posted, scraped in (("1", "2026-12-08T14:00:00Z", "2026-12-08T15:00:00+00:00"),
                                             ("2", "2026-12-01T14:00:00Z", "2026-12-08T15:00:00+00:00")):
                    db.execute("INSERT INTO bronze_tweets VALUES (?,?,?,?,?,?,?,?)",
                               (tid, "@a", f"u{tid}", "t", "feed", scraped, posted, posted[:10]))
                    db.execute("INSERT INTO silver_tips (tweet_id,author,url,text,is_trading_tip,ticker,sentiment,"
                               "model,processed_at,posted_at,market_date) VALUES (?,?,?,?,1,?,?,?,?,?,?)",
                               (tid, "@a", f"u{tid}", "t", "NVDA" if tid == "1" else "AMD", "bullish", "m",
                                scraped, posted, posted[:10]))
                db.commit()
            calls = scorecard.collect_calls(path)
            self.assertEqual(set(calls["captured_at"]), {"2026-12-08T15:00:00+00:00"})
            self.assertEqual(len(scorecard.backtest_calls(path)), 2)  # fresh_capture_hours = 0: all calls
            self.assertEqual(scorecard.backtest_calls(path, fresh_hours=6)["ticker"].tolist(), ["NVDA"])


class EvidenceStackingTests(unittest.TestCase):
    """Fix 7: a 2-standard-error bar, no source effect on top of the author, and a capped total."""

    def outcomes(self, lift):
        rng = np.random.default_rng(3)
        rows = []
        for i in range(400):
            bucket = "a" if i % 2 else "b"
            rows.append({"call_date": f"2026-{1 + i // 40:02d}-{1 + i % 28:02d}", "plan": bucket,
                         "exc_5d": (lift if bucket == "a" else -lift) + rng.normal(0, 3)})
        return pd.DataFrame(rows)

    def test_a_weak_effect_passes_one_standard_error_but_not_two(self):
        weak = self.outcomes(0.45)
        one = evidence.walk_forward(weak, "exc_5d", oos_fraction=0.3, min_calls=20, k=20, min_se=1.0)
        two = evidence.walk_forward(weak, "exc_5d", oos_fraction=0.3, min_calls=20, k=20, min_se=2.0)
        self.assertTrue(one["holds"].any())
        self.assertFalse(two["holds"].any())

    def test_source_never_stacks_and_the_boost_is_capped(self):
        ev = evidence.Evidence(global_mean=0.0, authors={("x", "pro"): (0.5, 40, 0.6)},
                               effects={("source", "x"): 2.0, ("plan", "not reviewed"): 0.9,
                                        ("detail_score", "not reviewed"): 0.8})
        idea = pd.DataFrame([{"source": "x", "author": "@pro", "ticker": "AAA", "direction": "long",
                              "message_id": "1", "market_date": "2026-12-08"}])
        out = evidence.score(ev, idea)
        self.assertAlmostEqual(out["evidence"][0], 1.5)  # 0.5 author + (0.9 + 0.8 capped at 1.0); source ignored
        self.assertIn("capped", out["evidence_note"][0])
        self.assertNotIn("source", out["evidence_note"][0].lower().replace("sources", ""))


class PriceCacheTests(unittest.TestCase):
    """Fix 8: today's unfinished bar stays out, and a re-scaled history is reloaded whole."""

    def test_drop_unfinished_keeps_today_only_after_the_close(self):
        frame = pd.DataFrame({"bar_date": ["2026-12-14", "2026-12-15"], "close": [1.0, 2.0]})
        midday = datetime(2026, 12, 15, 17, 0, tzinfo=timezone.utc).timestamp()   # 12:00 New York
        evening = datetime(2026, 12, 15, 22, 0, tzinfo=timezone.utc).timestamp()  # 17:00 New York
        self.assertEqual(market_data.drop_unfinished(frame, midday)["bar_date"].tolist(), ["2026-12-14"])
        self.assertEqual(len(market_data.drop_unfinished(frame, evening)), 2)

    def test_rescaled_spots_a_split_but_not_the_newest_stored_bar(self):
        new = pd.DataFrame({"bar_date": ["2026-12-10", "2026-12-11", "2026-12-14"], "close": [50.0, 51.0, 52.0]})
        self.assertTrue(market_data.rescaled({"2026-12-10": 100.0, "2026-12-11": 102.0}, new))
        self.assertFalse(market_data.rescaled({"2026-12-10": 50.0, "2026-12-11": 49.0}, new))  # only the last differs
        self.assertFalse(market_data.rescaled({}, new))

    def test_refresh_reloads_the_whole_history_after_a_split(self):
        def frame(days, closes):
            return pd.DataFrame({"bar_date": days, "open": closes, "high": closes, "low": closes,
                                 "close": closes, "volume": [1.0] * len(days)})

        ranges = []

        def fake_fetch(symbol, range_, timeout):
            ranges.append(range_)
            if range_ == "max":
                return frame(["2025-01-02", "2026-12-10", "2026-12-11"], [10.0, 50.0, 51.0]), 51.0
            return frame(["2026-12-10", "2026-12-11"], [50.0, 51.0]), 51.0

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "p.db"
            with contextlib.closing(medallion.connect(path)) as db:
                market_data.ensure_schema(db)
                db.executemany("INSERT INTO price_bars VALUES ('AAA',?,?,?,?,?,1)",
                               [("2024-06-03", 20, 20, 20, 20), ("2026-12-10", 100, 100, 100, 100),
                                ("2026-12-11", 102, 102, 102, 102)])
                db.commit()
            summary = market_data.refresh(path, ["AAA"], fetch=fake_fetch, now=1000.0, workers=1)
            stored = market_data.load_bars(path, ["AAA"])
        self.assertEqual(ranges, ["1y", "max"])
        self.assertEqual(summary["reloaded"], ["AAA"])
        self.assertEqual(stored["bar_date"].tolist(), ["2025-01-02", "2026-12-10", "2026-12-11"])  # old scale gone
        self.assertEqual(stored["close"].tolist(), [10.0, 50.0, 51.0])


class JobOverlapTests(unittest.TestCase):
    """Fix 9: two starts at once spawn one worker, and rankings take one lock."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "jobs.db"

    def test_simultaneous_starts_spawn_one_worker(self):
        spawned = []
        barrier = threading.Barrier(8)

        def spawn(path, name, job):
            spawned.append(job)
            time.sleep(0.2)  # a slow launch widens the window two checks used to share

        def click():
            barrier.wait()
            bg_jobs.start(self.path, "consolidate", {}, spawn=spawn)

        threads = [threading.Thread(target=click) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(len(spawned), 1)
        self.assertEqual(bg_jobs.status(self.path, "consolidate")["state"], "running")
        self.assertFalse(bg_jobs.status_file(self.path, "consolidate").with_suffix(".starting").exists())

    def test_a_stale_claim_from_a_crashed_start_is_ignored(self):
        claim = bg_jobs.status_file(self.path, "consolidate").with_suffix(".starting")
        claim.write_text("")
        old = time.time() - bg_jobs.CLAIM_STALE_S - 5
        os.utime(claim, (old, old))
        self.assertIsNotNone(bg_jobs.start(self.path, "consolidate", {}, spawn=lambda *a: None))

    def test_ranking_lock_waits_for_the_other_ranking_then_gives_up(self):
        waited = []
        with combined_rankings.ranking_lock(self.path):
            with self.assertRaises(RuntimeError):
                with bg_jobs.exclusive(self.path.with_name(f"{self.path.name}.ranking.lock"), wait_s=0.3,
                                       poll_s=0.1, on_wait=lambda: waited.append(1)):
                    pass
        self.assertEqual(waited, [1])
        with combined_rankings.ranking_lock(self.path, wait_s=0):  # free again once released
            pass


if __name__ == "__main__":
    unittest.main()
