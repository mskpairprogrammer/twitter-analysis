"""Options-based checks: expected move on Setups, earnings implied move, IV vs realized, call basis,
VIX spike. Schwab is never called: every chain here is a hand-made dict."""

import contextlib
import math
import tempfile
import unittest
from datetime import date, datetime, timezone
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from trade_ideas.combined import auto_pipeline
from trade_ideas.core import earnings
from trade_ideas.core import market_data
from trade_ideas.core import medallion
from trade_ideas.core import schwab_client
from trade_ideas.core import settings
from trade_ideas.edge import basis
from trade_ideas.edge import gamma
from trade_ideas.edge import regime
from trade_ideas.edge import safety
from trade_ideas.edge import schwab_import
from trade_ideas.edge import scorecard
from trade_ideas.edge import setups
from trade_ideas.edge import vol
from trade_ideas.stocktwits import stocktwits_store

FRIDAY = datetime(2026, 12, 11, 15, 0, tzinfo=timezone.utc)  # market day 2026-12-11


def contract(strike, *, iv=40.0, days=10.0, mark=None, oi=100.0):
    item = {"strikePrice": strike, "openInterest": oi, "volatility": iv, "daysToExpiration": days, "gamma": -999.0}
    if mark is not None:
        item["mark"] = mark
    return [item]


def chain(spot=100.0):
    """Two expirations: 2026-12-18 (7 days, IV 40%) and 2027-01-15 (35 days, IV 50%), strikes 95-105."""
    def side(near_mark, far_mark):
        return {
            "2026-12-18:7": {f"{k}.0": contract(k, iv=40.0, days=7, mark=near_mark, oi=1000) for k in (95, 100, 105)},
            "2027-01-15:35": {f"{k}.0": contract(k, iv=50.0, days=35, mark=far_mark, oi=1000) for k in (95, 100, 105)},
        }
    return {"underlyingPrice": spot, "callExpDateMap": side(3.0, 6.0), "putExpDateMap": side(2.0, 5.0)}


class TempDb(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "t.db"
        with contextlib.closing(medallion.connect(self.path)) as db:
            medallion.init_schema(db)
            stocktwits_store.ensure_schema(db)
            market_data.ensure_schema(db)
            earnings.ensure_schema(db)


class MathTests(unittest.TestCase):
    def test_atm_iv_picks_the_expiration_nearest_the_target(self):
        self.assertEqual(vol.atm_iv(chain(), target_days=30), (0.5, 35.0))
        self.assertEqual(vol.atm_iv(chain(), target_days=5), (0.4, 7.0))
        self.assertEqual(vol.atm_iv({}), (None, None))

    def test_bad_iv_and_same_week_expirations_are_skipped(self):
        broken = chain()
        for side in ("callExpDateMap", "putExpDateMap"):
            for item in broken[side]["2027-01-15:35"]["100.0"]:
                item["volatility"] = -999.0
            broken[side]["2026-12-12:1"] = {"100.0": contract(100, iv=300.0, days=1)}
        self.assertEqual(vol.atm_iv(broken, target_days=30), (0.4, 7.0))
        self.assertEqual(vol.atm_iv(broken, target_days=0), (0.4, 7.0))  # never the 1-day expiry

    def test_straddle_uses_the_first_expiration_after_earnings(self):
        self.assertEqual(vol.straddle_move(chain(), "2026-12-15"), (5.0, "2026-12-18"))  # (3 + 2) / 100
        self.assertEqual(vol.straddle_move(chain(), "2026-12-18"), (11.0, "2027-01-15"))  # not *on* the day
        self.assertEqual(vol.straddle_move(chain(), "2027-02-01"), (None, None))

    def test_price_falls_back_from_mark_to_mid_to_last(self):
        self.assertEqual(vol._price({"mark": 2.0, "bid": 1.0, "ask": 1.2}), 2.0)
        self.assertAlmostEqual(vol._price({"bid": 1.0, "ask": 1.2}), 1.1)
        self.assertEqual(vol._price({"last": 0.9}), 0.9)
        self.assertIsNone(vol._price({}))

    def test_expected_move_realized_vol_and_rank(self):
        self.assertAlmostEqual(vol.expected_move_pct(0.5, 10), 0.5 * math.sqrt(10 / 252) * 100)
        self.assertIsNone(vol.expected_move_pct(None))
        with patch.object(vol.settings, "edge", return_value={**settings.edge(), "expected_move_days": 252}):
            self.assertAlmostEqual(vol.expected_move_pct(0.3), 30.0)
        self.assertIsNone(vol.realized_vol([100.0] * 5, days=20))
        self.assertAlmostEqual(vol.realized_vol([100.0] * 25, days=20), 0.0)
        swing = [100.0, 101.0] * 15
        self.assertGreater(vol.realized_vol(swing, days=20), 0.1)
        self.assertIsNone(vol.iv_rank([0.2, 0.4], 0.3, min_days=60))  # too little history
        self.assertEqual(vol.iv_rank([0.2, 0.4, 0.3], 0.3, min_days=3), 50.0)

    def test_iv_rv_bucket(self):
        cfg = {"iv_rv_low": 0.9, "iv_rv_high": 1.3}
        self.assertEqual(vol.iv_rv_bucket(0.2, 0.3, cfg), "IV below realized")
        self.assertEqual(vol.iv_rv_bucket(0.3, 0.3, cfg), "IV near realized")
        self.assertEqual(vol.iv_rv_bucket(0.5, 0.3, cfg), "IV above realized")
        self.assertEqual(vol.iv_rv_bucket(None, 0.3, cfg), "n/a")


class SnapshotTests(TempDb):
    def test_gamma_snapshot_also_saves_volatility_and_earnings_move(self):
        with contextlib.closing(medallion.connect(self.path)) as db:
            db.execute("INSERT INTO earnings_calendar VALUES (?,?,?)", ("2026-12-15", "NVDA", "amc"))
            db.commit()
        found = gamma.snapshot(self.path, ["nvda"], chain=lambda s: chain(), now=FRIDAY)
        self.assertIsInstance(found["NVDA"], dict)
        row = vol.table(self.path).iloc[0]
        self.assertEqual((row["day"], row["symbol"], row["atm_iv"]), ("2026-12-11", "NVDA", 0.5))
        self.assertEqual((row["earnings_day"], row["earnings_expiry"], row["earnings_move_pct"]),
                         ("2026-12-15", "2026-12-18", 5.0))

    def test_a_missing_volatility_row_refetches_once_and_a_volatility_failure_keeps_gamma(self):
        calls = []
        fetch = lambda s: calls.append(s) or chain()  # noqa: E731
        with patch.object(vol, "record", side_effect=RuntimeError("bad chain")):
            found = gamma.snapshot(self.path, ["NVDA"], chain=fetch, now=FRIDAY)
        self.assertIsInstance(found["NVDA"], dict)  # gamma still saved
        self.assertTrue(vol.table(self.path).empty)
        gamma.snapshot(self.path, ["NVDA"], chain=fetch, now=FRIDAY)  # vol missing: fetch again
        gamma.snapshot(self.path, ["NVDA"], chain=fetch, now=FRIDAY)  # both saved: no fetch
        self.assertEqual(calls, ["NVDA", "NVDA"])
        self.assertEqual(len(vol.table(self.path)), 1)

    def test_realized_vol_uses_only_closes_before_the_snapshot_day(self):
        days = pd.bdate_range(end="2026-12-11", periods=30).strftime("%Y-%m-%d")
        closes = [100.0] * 29 + [500.0]  # a huge close *on* the snapshot day must not count
        frame = pd.DataFrame({"symbol": "NVDA", "bar_date": days, "open": closes, "high": closes,
                              "low": closes, "close": closes, "volume": 1})
        with contextlib.closing(medallion.connect(self.path)) as db:
            db.executemany("INSERT OR REPLACE INTO price_bars VALUES (?,?,?,?,?,?,?)",
                           frame[market_data.BAR_COLUMNS].itertuples(index=False, name=None))
            db.commit()
        found = vol.record(self.path, "NVDA", chain(), now=FRIDAY)
        self.assertAlmostEqual(found["rv"], 0.0)

    def test_latest_adds_expected_move_ratio_and_skips_stale_rows(self):
        vol.save(self.path, "NVDA", {"spot": 100, "atm_iv": 0.5, "rv": 0.25}, now=FRIDAY)
        got = vol.latest(self.path, ["nvda", "AMD"], today="2026-12-14")
        self.assertEqual(list(got), ["NVDA"])
        self.assertEqual(got["NVDA"]["iv_rv"], 2.0)
        self.assertIsNone(got["NVDA"]["iv_rank"])  # needs [edge] iv_rank_min_days snapshots
        self.assertAlmostEqual(got["NVDA"]["expected_move_pct"], vol.expected_move_pct(0.5))
        self.assertEqual(vol.latest(self.path, ["NVDA"], today="2026-12-31"), {})

    def test_tag_never_uses_a_same_day_snapshot(self):
        vol.save(self.path, "NVDA", {"atm_iv": 0.5, "rv": 0.25}, now=FRIDAY)
        vols = vol.table(self.path)
        self.assertEqual(vol.tag(vols, ["NVDA", "NVDA", "NVDA", "AMD"],
                                 ["2026-12-11", "2026-12-14", "2026-12-31", "2026-12-14"]),
                         ["n/a", "IV above realized", "n/a", "n/a"])
        self.assertEqual(vol.tag(None, ["NVDA"], ["2026-12-14"]), ["n/a"])


class PipelineTests(TempDb):
    def test_run_schwab_adds_idea_tickers_but_only_reports_core_gamma(self):
        cfg = {"enabled": True, "gex_symbols": ["SPY"], "import_days": 7, "vol_idea_symbols": 5}
        with patch("trade_ideas.core.settings.schwab", return_value=cfg), \
                patch.object(schwab_client, "status", return_value={"configured": True, "signed_in": True}), \
                patch.object(vol, "idea_symbols", return_value=["SPY", "NVDA", "AMD"]) as ideas, \
                patch.object(gamma, "snapshot", return_value={"SPY": {"regime": "positive", "flip": 600.0},
                                                              "NVDA": {"regime": "negative", "flip": 1.0},
                                                              "AMD": "no option chain"}) as snap, \
                patch.object(schwab_import, "run", return_value={"added": 0, "matched": 0, "closed": 0}), \
                patch("trade_ideas.edge.book_flow.ensure_running", return_value=None):
            note = auto_pipeline.run_schwab(self.path)
        self.assertEqual(ideas.call_args.args[1], 5)
        self.assertEqual(snap.call_args.args[1], ["SPY", "NVDA", "AMD"])
        self.assertIn("gamma SPY positive", note)
        self.assertNotIn("NVDA negative", note)
        self.assertNotIn("gamma failed", note)
        self.assertIn("options data for 1 idea tickers (1 without a chain)", note)

    def test_idea_symbols_survives_no_rankings(self):
        self.assertEqual(vol.idea_symbols(self.path, 10), [])
        self.assertEqual(vol.idea_symbols(self.path, 0), [])

    def test_idea_symbols_skip_indexes_and_crypto(self):
        from types import SimpleNamespace

        from trade_ideas.combined import combined_rankings

        ideas = pd.DataFrame({"rank": [1, 2, 3, 4, 5, 6], "ticker": ["BTC", "$MRNA", "SPX", "ES_F", "ORCL", "MRNA"]})
        with patch.object(combined_rankings, "latest", return_value=SimpleNamespace(job_id=7, status="completed")), \
                patch.object(combined_rankings, "items_frame", return_value=(ideas, None)):
            self.assertEqual(vol.idea_symbols(self.path, 10), ["MRNA", "ORCL"])


class SetupTests(unittest.TestCase):
    def test_target_beyond_the_expected_move_is_flagged(self):
        far = setups.evaluate("long", 100, 120, 95, 100.0, expected_move_pct=8.0)
        self.assertTrue(any(f.startswith("Target beyond expected move (±8.0% in") for f in far.flags))
        near = setups.evaluate("long", 100, 105, 95, 100.0, expected_move_pct=8.0)
        self.assertFalse(any("expected move" in f for f in near.flags))
        short = setups.evaluate("short", 100, 85, 105, 100.0, expected_move_pct=8.0)
        self.assertTrue(any("expected move" in f for f in short.flags))
        self.assertFalse(any("expected move" in f for f in setups.evaluate("long", 100, 120, 95, 100.0).flags))

    def test_annotate_adds_option_columns_only_when_asked(self):
        frame = pd.DataFrame([{"ticker": "$NVDA", "direction": "long", "entry": 100, "target": 120, "stop": 95}])
        quotes = {"NVDA": {"price": 100.0}}
        plain = setups.annotate(frame, quotes)
        self.assertNotIn("exp_move_pct", plain)
        options = {"NVDA": {"atm_iv": 0.5, "expected_move_pct": 9.96, "iv_rv": 1.4, "iv_rank": None}}
        out = setups.annotate(frame, quotes, vols=options)
        self.assertEqual(out[["exp_move_pct", "iv_pct", "iv_rv"]].iloc[0].tolist(), [10.0, 50.0, 1.4])
        self.assertIn("Target beyond expected move", out["flags"].iloc[0])
        self.assertIn("iv_rank", setups.annotate(frame.iloc[0:0], quotes, vols={}))


class EarningsFlagTests(TempDb):
    def test_flag_names_the_options_move_and_stays_serious(self):
        self.assertEqual(safety.earnings_flag("2026-12-15"), "Earnings 2026-12-15")
        options = {"earnings_day": "2026-12-15", "earnings_move_pct": 7.25}
        self.assertEqual(safety.earnings_flag("2026-12-15", options), "Earnings 2026-12-15, options price ±7.2%")
        self.assertEqual(safety.earnings_flag("2026-12-16", options), "Earnings 2026-12-16")  # another report

        with contextlib.closing(medallion.connect(self.path)) as db:
            db.execute("INSERT INTO earnings_calendar VALUES (?,?,?)", ("2026-12-15", "NVDA", "amc"))
            db.commit()
        vol.save(self.path, "NVDA", {"atm_iv": 0.5, "earnings_day": "2026-12-15", "earnings_move_pct": 7.0},
                 now=FRIDAY)
        frame = pd.DataFrame([{"ticker": "NVDA", "direction": "long", "entry": "10", "target": "12", "stop": "9"}])
        out = safety.flag_frame(self.path, frame, today=date(2026, 12, 11), hype={}, market=regime.Regime())
        self.assertIn("Earnings 2026-12-15, options price ±7.0%", out["safety_flags"].iloc[0])
        self.assertEqual(out["flag_count"].iloc[0], 1)


class BasisTests(unittest.TestCase):
    def test_classify(self):
        self.assertEqual(basis.classify("Breakout above resistance, 50 day MA holding"), "chart")
        self.assertEqual(basis.classify("Earnings next week and an FDA decision"), "catalyst")
        self.assertEqual(basis.classify("Big call sweeps and unusual options activity"), "options flow")
        self.assertEqual(basis.classify("Bull flag into earnings"), "mixed")
        self.assertEqual(basis.classify("I like this one"), "unclear")
        self.assertEqual(basis.classify(None), "unclear")
        self.assertEqual(basis.classify("buying before ER"), "catalyst")
        self.assertEqual(basis.classify("her plan"), "unclear")  # "er" inside a word, lower case

    def test_add_features_tags_basis_iv_and_vix_spike(self):
        calls = pd.DataFrame([
            {"source": "x", "author_key": "a", "ticker": "NVDA", "direction": 1, "call_date": "2026-12-14",
             "message_id": "1"},
            {"source": "x", "author_key": "b", "ticker": "AMD", "direction": 1, "call_date": "2026-12-14",
             "message_id": "2", "basis": "catalyst"},
        ])
        universe = calls.drop(columns="basis").assign(basis=["chart", None])
        vols = pd.DataFrame([{"day": "2026-12-11", "symbol": "NVDA", "atm_iv": 0.2, "rv": 0.4}])
        out = scorecard.add_features(calls, universe, pd.DataFrame(), None, vols)
        self.assertEqual(out["basis"].tolist(), ["chart", "catalyst"])
        self.assertEqual(out["iv_rv"].tolist(), ["IV below realized", "n/a"])
        self.assertEqual(out["vix_spike"].tolist(), ["unknown", "unknown"])
        for key in ("basis", "iv_rv", "vix_spike"):
            self.assertIn(key, scorecard.FEATURES)


class VixSpikeTests(unittest.TestCase):
    @staticmethod
    def bars(symbol, closes):
        days = pd.bdate_range("2026-01-01", periods=len(closes)).strftime("%Y-%m-%d")
        return pd.DataFrame({"symbol": symbol, "bar_date": days, "open": closes, "high": closes,
                             "low": closes, "close": closes, "volume": 1})

    def test_spike_is_measured_against_the_sessions_before(self):
        vix = [15.0] * 20 + [18.0, 14.0]  # 18 is +20% over the prior 20-day average of 15
        table = regime.table(pd.concat([self.bars("SPY", [100.0] * 22), self.bars("VIX", vix)]))
        self.assertEqual(table["spike"].tolist(), ["unknown"] * 20 + ["spike", "normal"])
        self.assertAlmostEqual(table["vix_avg"].iloc[20], 15.0)
        day_after = pd.Timestamp(table["bar_date"].iloc[20]) + pd.offsets.BDay(1)
        state = regime.as_of(table, day_after.strftime("%Y-%m-%d"))
        self.assertEqual(state.spike, "spike")
        self.assertIn("spike: 20% above its 20-day average", state.summary())
        self.assertEqual(regime.spike_tag(table, [table["bar_date"].iloc[20]]), ["unknown"])  # same day: not yet

    def test_settings_defaults(self):
        edge, regime_cfg, schwab_cfg = settings.edge(), settings.regime(), settings.schwab()
        self.assertEqual((edge["expected_move_days"], edge["iv_target_days"], edge["rv_days"],
                          edge["iv_rank_min_days"], edge["iv_rv_low"], edge["iv_rv_high"]),
                         (10, 30, 20, 60, 0.9, 1.3))
        self.assertEqual((regime_cfg["vix_avg_days"], regime_cfg["vix_spike_pct"]), (20, 20.0))
        self.assertEqual(schwab_cfg["vol_idea_symbols"], 30)


if __name__ == "__main__":
    unittest.main()
