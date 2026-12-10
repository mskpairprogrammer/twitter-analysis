from __future__ import annotations

import contextlib
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

from trade_ideas.combined import combined_rankings
from trade_ideas.edge import edge_store
from trade_ideas.edge import evidence
from trade_ideas.core import market_data
from trade_ideas.core import medallion
from trade_ideas.edge import scorecard
from trade_ideas.edge import setups
from trade_ideas.stocktwits import stocktwits_store

ROOT = Path(__file__).resolve().parent.parent


def chart_payload(closes, start=1_767_225_600, offset=-18000, price=None):
    day = 86400
    return {
        "chart": {
            "error": None,
            "result": [
                {
                    "meta": {"gmtoffset": offset, "regularMarketPrice": price},
                    "timestamp": [start + i * day for i in range(len(closes))],
                    "indicators": {
                        "quote": [
                            {
                                "open": closes,
                                "high": [c * 1.01 if c else None for c in closes],
                                "low": [c * 0.99 if c else None for c in closes],
                                "close": closes,
                                "volume": [1000] * len(closes),
                            }
                        ]
                    },
                }
            ],
        }
    }


def make_bars(symbol, closes, start="2026-12-01", spread=0.01):
    days = pd.date_range(start, periods=len(closes), freq="D").strftime("%Y-%m-%d")
    return pd.DataFrame(
        {
            "symbol": symbol, "bar_date": days, "open": closes,
            "high": [c * (1 + spread) for c in closes], "low": [c * (1 - spread) for c in closes],
            "close": closes, "volume": 1000.0,
        }
    )


class SetupParsingTests(unittest.TestCase):
    def test_parse_level_handles_ranges_suffixes_and_noise(self):
        self.assertEqual(setups.parse_level("above 600"), 600)
        self.assertEqual(setups.parse_level("$1,250.50 breakout"), 1250.5)
        self.assertEqual(setups.parse_level("605-610"), 607.5)
        self.assertEqual(setups.parse_level("605-610", midpoint=False), 605)
        self.assertEqual(setups.parse_level("100k"), 100000)
        self.assertEqual(setups.parse_level("600 key level"), 600)  # 'k' of 'key' is not a suffix
        self.assertIsNone(setups.parse_level("up 10%"))
        self.assertIsNone(setups.parse_level("125P"))
        self.assertIsNone(setups.parse_level(None))
        self.assertIsNone(setups.parse_level(float("nan")))
        self.assertEqual(setups.normalize_symbol("$nvda"), "NVDA")
        self.assertIsNone(setups.normalize_symbol("NVDA 125P"))

    def test_evaluate_long_states_and_rr(self):
        def ev(price, **kw):
            return setups.evaluate("bullish", "100", "110", "95", price, **kw)

        self.assertEqual(ev(100.2).state, "At entry")
        self.assertEqual(ev(97).state, "Waiting")
        self.assertEqual(ev(102).state, "Triggered")
        self.assertEqual(ev(106).state, "Extended")
        self.assertEqual(ev(94).state, "Invalidated")
        self.assertEqual(ev(111).state, "Target hit")
        self.assertEqual(ev(None).state, "No price")
        self.assertAlmostEqual(ev(100).rr, 2.0)
        self.assertIn("R:R below 3", setups.evaluate("long", "100", "110", "95", 100, min_rr=3).flags[0])
        tight = setups.evaluate("long", "100", "110", "99.5", 100, atr_pct=2.0)
        self.assertIn("Stop tighter than daily noise", tight.flags)

    def test_evaluate_short_infers_side_and_flags_bad_levels(self):
        short = setups.evaluate("bearish", "100", "90", "105", 103)
        self.assertEqual((short.side, short.state), ("short", "Waiting"))
        self.assertEqual(setups.evaluate("bearish", "100", "90", "105", 106).state, "Invalidated")
        inferred = setups.evaluate(None, "100", "90", None, 100)
        self.assertEqual(inferred.side, "short")
        self.assertIn("No stop", inferred.flags)
        self.assertEqual(setups.evaluate("bullish", "100", "90", "95", 100).state, "Bad levels")
        self.assertEqual(setups.evaluate("bullish", None, "110", "95", 100).state, "No entry")

    def test_annotate_adds_columns_and_handles_empty(self):
        frame = pd.DataFrame(
            [{"ticker": "$NVDA", "direction": "long", "entry": "100", "target": "110", "stop": "95"},
             {"ticker": "NVDA 125P", "direction": "long", "entry": "100", "target": "110", "stop": "95"}]
        )
        out = setups.annotate(frame, {"NVDA": {"price": 100.0, "as_of": "2026-12-07"}})
        self.assertEqual(out["state"].tolist(), ["At entry", "No price"])
        self.assertEqual(out.loc[0, "rr"], 2.0)
        self.assertIn("state", setups.annotate(frame.iloc[0:0], {}).columns)


class MarketDataTests(unittest.TestCase):
    def test_yahoo_symbol_mapping(self):
        self.assertEqual(market_data.yahoo_symbol("BTC.X"), "BTC-USD")
        self.assertEqual(market_data.yahoo_symbol("NQ_F"), "NQ=F")
        self.assertEqual(market_data.yahoo_symbol("$spx"), "^GSPC")
        self.assertEqual(market_data.yahoo_symbol("BRK.B"), "BRK-B")

    def test_parse_chart_skips_null_closes_and_uses_exchange_offset(self):
        bars, price = market_data.parse_chart(chart_payload([100.0, None, 102.0], price=103.5))
        self.assertEqual(len(bars), 2)
        self.assertEqual(price, 103.5)
        self.assertEqual(bars["bar_date"].tolist()[0], "2025-12-31")  # 05:00 UTC minus 5h offset
        with self.assertRaises(market_data.MarketDataError):
            market_data.parse_chart({"chart": {"error": {"description": "Not found"}, "result": None}})
        with self.assertRaises(market_data.MarketDataError):
            market_data.parse_chart({"chart": {"result": []}})

    def test_refresh_caches_retries_failures_and_respects_cap(self):
        calls = []

        def fake_fetch(symbol, range_, timeout):
            calls.append(symbol)
            if symbol == "BAD":
                raise market_data.MarketDataError("symbol not found")
            return market_data.parse_chart(chart_payload([100.0, 101.0, 102.0], price=102.5))

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "t.db"
            first = market_data.refresh(path, ["nvda", "BAD", "AAPL"], fetch=fake_fetch, now=1000.0, max_symbols=2)
            self.assertEqual((first["fetched"], first["deferred"]), (1, 1))
            self.assertEqual(list(first["failed"]), ["BAD"])
            second = market_data.refresh(path, ["NVDA", "BAD", "AAPL"], fetch=fake_fetch, now=1100.0)
            # NVDA is fresh, BAD is inside its retry back-off, AAPL downloads now.
            self.assertEqual((second["fetched"], second["skipped"]), (1, 2))
            later = market_data.refresh(path, ["BAD"], fetch=fake_fetch, now=1000.0 + 4000)
            self.assertEqual(list(later["failed"]), ["BAD"])
            self.assertEqual(calls.count("BAD"), 2)
            bars = market_data.load_bars(path, ["NVDA"])
            self.assertEqual(len(bars), 3)
            quote = market_data.quotes(path, ["NVDA", "ZZZ"])
            self.assertEqual(quote["NVDA"]["price"], 102.5)
            self.assertNotIn("ZZZ", quote)
            self.assertTrue(market_data.load_bars(path, []).empty)

    def test_technicals_atr_and_moving_averages(self):
        flat = make_bars("X", [100.0] * 60, spread=0.01)
        tech = market_data.technicals(flat)
        self.assertAlmostEqual(tech["atr_pct"], 2.0, places=1)
        self.assertEqual(tech["sma50"], 100.0)
        self.assertIsNone(tech["sma200"])
        self.assertEqual(market_data.technicals(pd.DataFrame())["close"], None)


class ScorecardTests(unittest.TestCase):
    def calls(self, rows):
        frame = pd.DataFrame(rows, columns=["source", "author", "ticker", "direction", "call_date", "url"])
        frame["author_key"] = frame["author"].map(edge_store.author_key)
        return frame

    def test_outcomes_are_direction_signed_and_skip_uncovered_calls(self):
        bars = make_bars("UP", [100, 102, 104, 106, 108, 110, 112], start="2026-12-01")
        calls = self.calls(
            [
                ("x", "@a", "UP", 1, "2026-12-01", "u1"),     # long a rising stock
                ("x", "@a", "UP", -1, "2026-12-01", "u2"),    # short a rising stock
                ("x", "@a", "UP", 1, "2026-12-06", "u3"),     # too recent for 3 days
                ("x", "@a", "UP", 1, "2026-11-20", "u4"),     # before history
                ("x", "@a", "NOPE", 1, "2026-12-01", "u5"),   # no bars
            ]
        )
        out = scorecard.compute_outcomes(calls, bars, [1, 3])
        self.assertAlmostEqual(out.loc[0, "ret_1d"], 2.0)
        self.assertAlmostEqual(out.loc[0, "ret_3d"], 6.0)
        self.assertAlmostEqual(out.loc[1, "ret_3d"], -6.0)
        self.assertTrue(pd.isna(out.loc[2, "ret_3d"]))
        self.assertEqual(out["has_bars"].tolist(), [True, True, True, False, False])

    def test_wilson_and_verdicts(self):
        low, high = scorecard.wilson(8, 10)
        self.assertTrue(0.4 < low < 0.5 < high < 1.0)
        self.assertEqual(scorecard.wilson(0, 0), (0.0, 1.0))
        self.assertEqual(scorecard.verdict_for(3, 0.9, 1.0, 5.0, min_calls=5), "Insufficient data")
        self.assertEqual(scorecard.verdict_for(40, 0.6, 0.8, 1.0, min_calls=5), "Follow")
        self.assertEqual(scorecard.verdict_for(40, 0.1, 0.4, -1.0, min_calls=5), "Fade")
        self.assertEqual(scorecard.verdict_for(40, 0.4, 0.7, 0.2, min_calls=5), "Neutral")

    def test_author_scorecard_follow_and_fade(self):
        rows = []
        for i in range(12):
            rows.append(("x", "@guru", f"T{i}", 1, "2026-12-01", f"g{i}"))
            rows.append(("stocktwits", "bagholder", f"T{i}", 1, "2026-12-01", f"b{i}"))
        calls = self.calls(rows)
        bars = pd.concat(
            [make_bars(f"T{i}", [100, 105, 110, 115, 120, 125, 130]) for i in range(12)]
        )
        outcomes = scorecard.compute_outcomes(calls, bars, [3])
        # The guru always wins; flip the bagholder's calls into losses by shorting winners.
        outcomes.loc[outcomes["author"] == "bagholder", "ret_3d"] = -4.0
        card = scorecard.author_scorecard(outcomes, horizon=3, min_calls=5).set_index("author")
        self.assertEqual(card.loc["@guru", "verdict"], "Follow")
        self.assertEqual(card.loc["bagholder", "verdict"], "Fade")
        self.assertEqual(card.loc["@guru", "hit_rate"], 1.0)
        verdicts = scorecard.verdict_map(card.reset_index())
        self.assertEqual(verdicts[("x", "guru")], "Follow")
        row = next(card.reset_index().itertuples(index=False))
        self.assertIn("hit rate", scorecard.author_note(row) or "")
        self.assertIsNone(scorecard.author_note(None))
        self.assertTrue(scorecard.author_scorecard(outcomes.iloc[0:0], 3, 5).empty)

    def test_collect_calls_reads_x_tips_and_single_symbol_stocktwits(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "calls.db"
            with contextlib.closing(medallion.connect(path)) as db:
                medallion.init_schema(db)
                stocktwits_store.ensure_schema(db)
                db.executemany(
                    "INSERT INTO silver_tips (tweet_id,author,url,text,is_trading_tip,ticker,sentiment,model,"
                    "processed_at,market_date) VALUES (?,?,?,?,?,?,?,?,?,?)",
                    [
                        ("1", "@Alice", "u1", "t", 1, "$NVDA", "bullish", "m", "x", "2026-12-01"),
                        ("2", "@alice", "u2", "t", 1, "NVDA", "bullish", "m", "x", "2026-12-01"),  # same-day dup
                        ("3", "@bob", "u3", "t", 1, "NVDA 125P", "bearish", "m", "x", "2026-12-01"),  # noisy ticker
                        ("4", "@bob", "u4", "t", 0, "TSLA", "bullish", "m", "x", "2026-12-01"),  # not a tip
                    ],
                )
                raw = "{}"
                db.executemany(
                    "INSERT INTO st_messages (message_id,username,body,sentiment,symbols,url,created_at,"
                    "market_date,fetched_at,raw) VALUES (?,?,?,?,?,?,?,?,?,?)",
                    [
                        (1, "carol", "b", "Bearish", '["SPY"]', "s1", "c", "2026-12-02", "f", raw),
                        (2, "carol", "b", "Bullish", '["SPY","QQQ"]', "s2", "c", "2026-12-02", "f", raw),
                        (3, "carol", "b", None, '["SPY"]', "s3", "c", "2026-12-02", "f", raw),
                    ],
                )
                db.commit()
            calls = scorecard.collect_calls(path)
            self.assertEqual(sorted(zip(calls.source, calls.author_key, calls.ticker, calls.direction)),
                             [("stocktwits", "carol", "SPY", -1), ("x", "alice", "NVDA", 1)])
            self.assertEqual(len(scorecard.collect_calls(path, since="2026-12-02")), 1)

    def test_ticker_dossier_votes_velocity_and_divergence(self):
        rows = [
            ("x", "@a", "NVDA", 1, "2026-12-06", "u"),
            ("x", "@a", "NVDA", 1, "2026-12-07", "u"),      # same author twice -> one vote
            ("x", "@b", "NVDA", 1, "2026-12-07", "u"),
            ("stocktwits", "c", "NVDA", -1, "2026-12-07", "u"),
            ("stocktwits", "d", "NVDA", -1, "2026-12-07", "u"),
            ("x", "@mute", "NVDA", 1, "2026-12-07", "u"),
            ("x", "@a", "TSLA", 1, "2026-12-07", "u"),
        ]
        window = self.calls(rows)
        baseline = self.calls([("x", "@a", "NVDA", 1, "2026-12-01", "u")])
        verdicts = {("x", "a"): "Follow", ("x", "b"): "Follow"}
        frame = scorecard.ticker_dossier(
            window, baseline, days=3, verdicts=verdicts, muted={"x": {"mute"}}, spike=2.0
        ).set_index("ticker")
        nvda = frame.loc["NVDA"]
        self.assertEqual((nvda.authors, nvda.bull_authors, nvda.bear_authors), (4, 2, 2))
        self.assertEqual((nvda.x_net, nvda.st_net, nvda.follow_net), (2, -2, 2))
        self.assertIn("Smart vs crowd divergence", nvda["flags"])
        self.assertEqual(nvda.consensus, "Mixed")
        self.assertEqual(frame.loc["TSLA", "authors"], 1)
        self.assertTrue(scorecard.ticker_dossier(window.iloc[0:0], baseline, days=3).empty)

    def test_entry_timing_excess_returns_clustering_and_persistence(self):
        # 2026-12-01 is Tuesday in America/New_York (EST = UTC-5)
        self.assertEqual(scorecard.entry_timing("2026-12-01T13:00:00Z", "2026-12-01"), ("2026-12-01", "open"))   # 08:00 ET
        self.assertEqual(scorecard.entry_timing("2026-12-01T16:00:00Z", "2026-12-01"), ("2026-12-01", "close"))  # 11:00 ET
        self.assertEqual(scorecard.entry_timing("2026-12-01T22:30:00Z", "2026-12-01"), ("2026-12-02", "open"))   # 17:30 ET
        self.assertEqual(scorecard.entry_timing("2026-12-05T18:00:00Z", "2026-12-05"), ("2026-12-05", "open"))   # Saturday

        # Benchmark SPY rises +4% over 2 days while stock rises +10% -> excess = +6%
        bars = pd.concat([
            make_bars("NVDA", [100.0, 105.0, 110.0, 115.0], start="2026-12-01"),
            make_bars("SPY", [500.0, 510.0, 520.0, 530.0], start="2026-12-01"),
        ])
        calls = self.calls([("x", "@a", "NVDA", 1, "2026-12-01", "u1")])
        out = scorecard.compute_outcomes(calls, bars, [2], benchmark="SPY")
        self.assertAlmostEqual(out.loc[0, "ret_2d"], 10.0)
        self.assertAlmostEqual(out.loc[0, "exc_2d"], 6.0)

        # Persistence check: early wins followed by recent losses downgrades Follow -> Neutral
        early_wins = [("x", "@fading", f"T{i}", 1, f"2026-12-0{1 + (i % 3)}", f"u{i}") for i in range(10)]
        p_calls = self.calls(early_wins)
        p_calls["exc_3d"] = [5.0] * 7 + [-4.0] * 3
        p_calls["ret_3d"] = p_calls["exc_3d"]
        p_card = scorecard.author_scorecard(p_calls, horizon=3, min_calls=5).set_index("author")
        self.assertEqual(p_card.loc["@fading", "verdict"], "Neutral")

        # Repeat calls within cluster_days collapse to one call
        clustered = scorecard._cluster(
            self.calls([
                ("x", "@a", "NVDA", 1, "2026-12-01", "u1"),
                ("x", "@a", "NVDA", 1, "2026-12-03", "u2"),
                ("x", "@a", "NVDA", 1, "2026-12-08", "u3"),
            ]),
            days=5,
        )
        self.assertEqual(clustered["call_date"].tolist(), ["2026-12-01", "2026-12-08"])

    def test_plan_outcomes_and_signal_table(self):
        bars = make_bars("NVDA", [100.0, 104.0, 112.0, 115.0], start="2026-12-01", spread=0.01)
        plans = pd.DataFrame([
            {
                "source": "x", "author": "@alice", "author_key": "alice", "ticker": "NVDA",
                "side": "long", "entry": 100.0, "target": 110.0, "stop": 95.0, "score": 90,
                "call_date": "2026-12-01", "posted_at": "2026-12-01T13:00:00Z", "url": "u1", "message_id": "1",
            }
        ])
        replayed = scorecard.plan_outcomes(plans, bars)
        self.assertEqual(replayed.loc[0, "outcome"], "Target hit")
        self.assertAlmostEqual(replayed.loc[0, "r_multiple"], 2.0)
        p_card = scorecard.plan_scorecard(replayed, min_plans=1)
        self.assertEqual(p_card.loc[0, "win_rate"], 1.0)

        calls = pd.DataFrame([
            {"source": "x", "author": "@a", "author_key": "a", "ticker": "NVDA", "direction": 1,
             "call_date": "2026-12-01", "url": "u1", "message_id": "1", "posted_at": None},
            {"source": "stocktwits", "author": "b", "author_key": "b", "ticker": "NVDA", "direction": 1,
             "call_date": "2026-12-01", "url": "u2", "message_id": "2", "posted_at": None},
        ])
        scores = pd.DataFrame([
            {"source": "x", "message_id": "1", "score": 85, "entry": "100", "target": "110", "stop": "95", "direction_quote": "long"},
        ])
        out = scorecard.compute_outcomes(calls, bars, [2])
        featured = scorecard.add_features(out, calls, scores)
        self.assertEqual(featured.loc[0, "detail_score"], "80-100")
        self.assertEqual(featured.loc[0, "plan"], "entry + target/stop")
        self.assertEqual(featured.loc[0, "rr_bucket"], "2-3")
        self.assertEqual(featured.loc[0, "confluence"], "+1 author")
        sig = scorecard.signal_table(featured, 2, basis="raw")
        self.assertFalse(sig.empty)
        self.assertEqual(sig.attrs["overall_hit_rate"], 1.0)


class EdgeStoreTests(unittest.TestCase):
    def test_author_tiers_mute_list_and_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "e.db"
            edge_store.set_tier(path, "x", "@Spammer", "muted")
            edge_store.set_tier(path, "stocktwits", "Guru", "tier1")
            self.assertEqual(edge_store.muted_authors(path)["x"], {"spammer"})
            self.assertEqual(edge_store.tiers(path)[("stocktwits", "guru")], "tier1")
            edge_store.set_tier(path, "x", "spammer", "normal")
            self.assertEqual(edge_store.muted_authors(path)["x"], set())
            with self.assertRaises(ValueError):
                edge_store.set_tier(path, "x", "a", "vip")
            with self.assertRaises(ValueError):
                edge_store.set_tier(path, "x", "  ", "muted")

    def test_journal_validation_dedupe_and_outcome_replay(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "j.db"
            with self.assertRaises(ValueError):
                edge_store.add_trade(path, ticker="NVDA", side="long", entry=100, target=90)
            with self.assertRaises(ValueError):
                edge_store.add_trade(path, ticker="NVDA", side="long", entry=100, stop=105)
            with self.assertRaises(ValueError):
                edge_store.add_trade(path, ticker="bad ticker", side="long", entry=100)
            win = edge_store.add_trade(path, ticker="WIN", side="long", entry=100, target=110, stop=95, url="u1")
            self.assertEqual(win, edge_store.add_trade(path, ticker="WIN", side="long", entry=100, url="u1"))
            edge_store.add_trade(path, ticker="LOSE", side="long", entry=100, target=110, stop=95)
            edge_store.add_trade(path, ticker="SHORT", side="short", entry=100, target=90, stop=105)
            edge_store.add_trade(path, ticker="WAIT", side="long", entry=200, target=220, stop=190)
            edge_store.add_trade(path, ticker="OPEN", side="long", entry=100, target=130, stop=90)
            entries = edge_store.journal(path)
            entries["created_at"] = "2026-12-01T00:00:00+00:00"
            bars = pd.concat(
                [
                    make_bars("WIN", [100, 104, 111, 112], spread=0.002),
                    make_bars("LOSE", [100, 97, 94, 93], spread=0.002),
                    make_bars("SHORT", [100, 96, 91, 89], spread=0.002),
                    make_bars("WAIT", [150, 151, 152, 153], spread=0.002),
                    make_bars("OPEN", [100, 102, 104, 106], spread=0.002),
                ]
            )
            quotes = {"OPEN": {"price": 106.0}, "WAIT": {"price": 200.0}}
            out = edge_store.evaluate_journal(entries, bars, quotes).set_index("ticker")
            self.assertEqual(out.loc["WIN", "outcome"], "Target hit")
            self.assertEqual(out.loc["WIN", "pnl_pct"], 10.0)
            self.assertEqual(out.loc["WIN", "r_multiple"], 2.0)
            self.assertEqual(out.loc["LOSE", "outcome"], "Stopped out")
            self.assertEqual(out.loc["LOSE", "r_multiple"], -1.0)
            self.assertEqual(out.loc["SHORT", "outcome"], "Target hit")
            self.assertEqual(out.loc["OPEN", "outcome"], "Open")
            self.assertEqual(out.loc["OPEN", "pnl_pct"], 6.0)
            self.assertEqual(out.loc["WAIT", "outcome"], "Not triggered")
            self.assertEqual(out.loc["WAIT", "alert"], "Price is at your entry")
            self.assertIn("close the journal entry", out.loc["LOSE", "alert"])
            edge_store.update_trade(path, int(entries.loc[entries.ticker == "WIN", "id"].iloc[0]),
                                    status="closed", exit_price=108.0)
            closed = edge_store.journal(path)
            closed["created_at"] = "2026-12-01T00:00:00+00:00"
            done = edge_store.evaluate_journal(closed, bars, quotes).set_index("ticker").loc["WIN"]
            self.assertEqual((done.outcome, done.pnl_pct), ("Closed", 8.0))
            self.assertTrue(pd.isna(done.alert))
            edge_store.delete_trade(path, int(closed["id"].iloc[0]))
            self.assertEqual(len(edge_store.journal(path)), 4)
            self.assertTrue(edge_store.evaluate_journal(edge_store.journal(path).iloc[0:0], bars, {}).empty)


class ConsolidationIntegrationTests(unittest.TestCase):
    def test_render_includes_author_record_and_prompt_mentions_it(self):
        text = combined_rankings._render(
            [{"score": 80, "ticker": "NVDA", "direction": "long", "entry": "100", "target": "110",
              "stop": "95", "thesis": "x", "author_note": "follow: 70% hit rate, +2.00% avg over 30 calls"}],
            "X",
        )
        self.assertIn("author_record=follow: 70% hit rate", text)
        self.assertIn("evidence=none", text)
        self.assertIn("author_record", combined_rankings._SYSTEM_PROMPT)
        self.assertIn("Rank primarily by evidence", combined_rankings._SYSTEM_PROMPT)

    def test_candidate_pool_mutes_gates_dedupes_and_orders_by_evidence(self):
        ideas = [
            {"message_id": "1", "author": "@Spam", "score": 95, "ticker": "AAA", "direction": "long"},
            {"message_id": "2", "author": "@good", "score": 60, "ticker": "BBB", "direction": "long"},
            {"message_id": "3", "author": "@good", "score": 90, "ticker": "BBB", "direction": "long"},  # repeat call
            {"message_id": "4", "author": "@ok", "score": 90, "ticker": "CCC", "direction": "long"},
            {"message_id": "5", "author": "@ok", "score": 20, "ticker": "DDD", "direction": "long"},  # below the bar
            {"message_id": "6", "author": "@ok", "score": 70, "ticker": None, "direction": "long"},  # no ticker
        ]
        ev = evidence.Evidence(global_mean=0.0, authors={("x", "good"): (1.5, 30, 2.0), ("x", "ok"): (-0.5, 30, -1.0)},
                               notes={("x", "good"): "follow: ..."})
        with patch.object(combined_rankings.stocktwits_rankings, "top_ideas", return_value=ideas) as top, patch.object(
            combined_rankings.safety, "flag_frame", side_effect=lambda _p, f, **_k: f.assign(safety_flags="", flag_count=0)
        ):
            pool, sent = combined_rankings._candidate_pool(
                Path("x.db"), source="x", limit=3, muted={"spam"}, ev=ev, hype={},
            )
        self.assertEqual(top.call_args.kwargs["limit"], 200)  # the whole candidate pool, not just the limit
        self.assertNotIn("1", [i["message_id"] for i in pool])  # muted
        self.assertNotIn("5", [i["message_id"] for i in pool])  # below min_detail_score
        # Evidence first (good author beats a higher detail score), one slot per author+ticker, tickers only.
        self.assertEqual([i["message_id"] for i in sent], ["3", "4"])
        self.assertEqual(sent[0]["author_note"], "follow: ...")
        self.assertAlmostEqual(sent[0]["evidence"], 1.5)

    def test_chat_context_includes_setup_state(self):
        frame = pd.DataFrame([{"rank": 1, "source": "x", "ticker": "NVDA", "direction": "long", "entry": "100",
                               "target": "110", "stop": "95", "score": 80, "author": "a", "created_at": "d",
                               "thesis": "t", "rationale": "r", "setup": "At entry", "last_price": 100.5, "rr": 2.0}])
        context = combined_rankings.build_chat_context(frame, None)
        self.assertIn("setup_state=At entry", context)
        self.assertIn("reward_risk=2.00", context)


class EdgePageTests(unittest.TestCase):
    def seed(self, directory):
        path = Path(directory) / "pages.db"
        with contextlib.closing(medallion.connect(path)) as db:
            medallion.init_schema(db)
            stocktwits_store.ensure_schema(db)
            combined_rankings.ensure_schema(db)
            market_data.ensure_schema(db)
            edge_store.ensure_schema(db)
            db.execute(
                "INSERT INTO combined_ranking_jobs (job_id,created_at,model,x_count,st_count,status) "
                "VALUES ('j1','2026-12-07T12:00:00+00:00','gemini:test',1,0,'completed')"
            )
            db.execute(
                "INSERT INTO combined_ranking_items (job_id,rank,source,message_id,score,ticker,direction,entry,"
                "target,stop,thesis,url,author,created_at,rationale) VALUES "
                "('j1',1,'x','1',90,'NVDA','long','100','110','95','breakout','https://x.com/a/status/1','@alice',"
                "'2026-12-07T12:00:00+00:00','clean setup')"
            )
            for i in range(8):
                db.execute(
                    "INSERT INTO silver_tips (tweet_id,author,url,text,is_trading_tip,ticker,sentiment,model,"
                    "processed_at,market_date) VALUES (?,?,?,?,1,?,'bullish','m','x',?)",
                    (str(100 + i), "@alice", f"u{i}", "t", f"T{i}", "2026-12-01"),
                )
            db.commit()
        for i in range(8):
            with contextlib.closing(medallion.connect(path)) as db:
                db.executemany(
                    "INSERT OR REPLACE INTO price_bars (symbol,bar_date,open,high,low,close,volume) VALUES (?,?,?,?,?,?,?)",
                    [(r.symbol, r.bar_date, r.open, r.high, r.low, r.close, r.volume)
                     for r in make_bars(f"T{i}", [100, 105, 110, 115, 120, 125, 130]).itertuples(index=False)],
                )
                db.commit()
        with contextlib.closing(medallion.connect(path)) as db:
            db.executemany(
                "INSERT OR REPLACE INTO price_bars (symbol,bar_date,open,high,low,close,volume) VALUES (?,?,?,?,?,?,?)",
                [(r.symbol, r.bar_date, r.open, r.high, r.low, r.close, r.volume)
                 for r in make_bars("NVDA", [98, 99, 100.2]).itertuples(index=False)],
            )
            db.commit()
        return path

    def run_page(self, name, path):
        with patch.dict(os.environ, {"DB_PATH": str(path)}):
            return AppTest.from_file(str(ROOT / "trade_ideas" / "pages" / "edge" / name), default_timeout=30).run(timeout=30)

    def test_setups_page_validates_ideas_and_tracks_to_journal(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.seed(directory)
            with patch.dict(os.environ, {"DB_PATH": str(path)}):
                at = AppTest.from_file(str(ROOT / "trade_ideas" / "pages" / "edge" / "setups_page.py"), default_timeout=30).run(timeout=30)
                self.assertEqual(len(at.exception), 0, at.exception)
                table = at.dataframe[0].value
                self.assertEqual(table.loc[0, "ticker"], "NVDA")
                self.assertEqual(table.loc[0, "state"], "At entry")
                self.assertEqual(table.loc[0, "rr"], 2.0)
                next(b for b in at.button if b.key == "setups_take").click().run(timeout=30)
                self.assertEqual(len(at.exception), 0, at.exception)
            journal = edge_store.journal(path)
            self.assertEqual(journal.ticker.tolist(), ["NVDA"])
            self.assertEqual(journal.side.tolist(), ["long"])

    def test_setups_page_without_consolidation_is_friendly(self):
        with tempfile.TemporaryDirectory() as directory:
            at = self.run_page("setups_page.py", Path(directory) / "empty.db")
            self.assertEqual(len(at.exception), 0, at.exception)
            self.assertTrue(any("Consolidate with Gemini" in i.value for i in at.info))

    def test_authors_page_scores_and_saves_tier(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.seed(directory)
            with patch.dict(os.environ, {"DB_PATH": str(path)}):
                at = AppTest.from_file(str(ROOT / "trade_ideas" / "pages" / "edge" / "authors_page.py"), default_timeout=30).run(timeout=30)
                self.assertEqual(len(at.exception), 0, at.exception)
                card = at.dataframe[0].value
                self.assertEqual(card.loc[0, "verdict"], "✅ Follow")
                at.radio(key="authors_tier_choice").set_value("muted").run(timeout=30)
                next(b for b in at.button if b.key == "authors_tier_save").click().run(timeout=30)
                self.assertEqual(len(at.exception), 0, at.exception)
            self.assertEqual(edge_store.muted_authors(path)["x"], {"alice"})

    def test_confluence_and_journal_pages_render(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.seed(directory)
            edge_store.add_trade(path, ticker="NVDA", side="long", entry=100, target=110, stop=95)
            with contextlib.closing(medallion.connect(path)) as db:
                db.execute("UPDATE trade_journal SET created_at='2026-12-01T00:00:00+00:00'")
                db.commit()
            for name in ("confluence_page.py", "journal_page.py", "signal_lab_page.py"):
                at = self.run_page(name, path)
                self.assertEqual(len(at.exception), 0, (name, at.exception))
            journal = self.run_page("journal_page.py", path)
            self.assertEqual(journal.dataframe[0].value.loc[0, "outcome"], "🟢 Open")


if __name__ == "__main__":
    unittest.main()
