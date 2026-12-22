from __future__ import annotations

import json
import os
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from trade_ideas.ui import ticker_links
from trade_ideas.combined import auto_pipeline
from trade_ideas.core import schwab_client
from trade_ideas.edge import flow_journal
from trade_ideas.edge import gamma
from trade_ideas.edge import schwab_import

KEYS = {"SCHWAB_APP_KEY": "key", "SCHWAB_APP_SECRET": "secret"}


def option(strike: float, oi: float, vol: float = 40.0, days: float = 10.0, g: float | None = None) -> list[dict]:
    return [{"strikePrice": strike, "openInterest": oi, "volatility": vol, "daysToExpiration": days,
             "gamma": -999.0 if g is None else g}]


def chain(spot: float = 100.0) -> dict:
    """Calls pile up above spot at 110, puts below at 90; gamma is left for the module to price."""
    return {"underlyingPrice": spot,
            "callExpDateMap": {"2026-12-18:5": {"105.0": option(105, 1000), "110.0": option(110, 5000)}},
            "putExpDateMap": {"2026-12-18:5": {"95.0": option(95, 1000), "90.0": option(90, 4000),
                                               "80.0": option(80, 0)}}}


class Response:
    def __init__(self, status: int, body: dict):
        self.status_code, self._body, self.text = status, body, json.dumps(body)

    def json(self) -> dict:
        return self._body


class GammaTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = Path(self.dir.name) / "t.db"

    def tearDown(self):
        self.dir.cleanup()

    def test_bs_gamma_peaks_at_the_money_and_guards_bad_inputs(self):
        self.assertGreater(gamma.bs_gamma(100, 100, 0.1, 0.3), gamma.bs_gamma(100, 120, 0.1, 0.3))
        self.assertEqual(gamma.bs_gamma(100, 100, 0, 0.3), 0.0)
        self.assertEqual(gamma.bs_gamma(100, 100, 0.1, 0), 0.0)

    def test_levels_finds_walls_flip_and_regime(self):
        found = gamma.levels(chain())
        self.assertEqual(found["contracts"], 4)  # the zero-OI contract is dropped
        self.assertEqual(found["call_wall"], 110)
        self.assertEqual(found["put_wall"], 90)
        self.assertIn(found["regime"], ("positive", "negative"))
        self.assertIsNotNone(found["flip"])
        self.assertTrue(85 < found["flip"] < 115)
        # Far above the call wall dealers are long gamma, far below the put wall short gamma
        self.assertEqual(gamma.levels(chain(spot=112))["regime"], "positive")
        self.assertEqual(gamma.levels(chain(spot=88))["regime"], "negative")

    def test_levels_with_no_chain(self):
        self.assertIsNone(gamma.levels({"underlyingPrice": 100})["call_wall"])
        self.assertEqual(gamma.levels({})["contracts"], 0)

    def test_snapshot_once_a_day_and_journal_fields(self):
        calls = []
        fetch = lambda s: calls.append(s) or (chain() if s != "BAD" else {})  # noqa: E731
        friday = datetime(2026, 12, 11, 15, 0, tzinfo=timezone.utc)
        found = gamma.snapshot(self.path, ["nvda", "SPY", "BAD"], chain=fetch, now=friday)
        self.assertEqual(found["BAD"], "no option chain")
        self.assertEqual(found["NVDA"]["call_wall"], 110)
        self.assertEqual(gamma.snapshot(self.path, ["NVDA", "SPY"], chain=fetch, now=friday), {})
        self.assertEqual(calls, ["NVDA", "SPY", "BAD"])
        self.assertEqual(set(gamma.snapshot(self.path, ["NVDA"], chain=fetch, now=friday, force=True)), {"NVDA"})

        fields = gamma.journal_fields(self.path, "NVDA", "2026-12-11")
        self.assertEqual((fields["call_wall"], fields["put_wall"]), (110, 90))
        self.assertEqual(gamma.journal_fields(self.path, "NVDA", "2026-12-14"), {})  # not that day's levels
        self.assertEqual(gamma.latest(self.path, "nvda", on_or_before="2026-12-14")["day"], "2026-12-11")
        self.assertEqual([r["symbol"] for r in gamma.today(self.path, ["NVDA", "QQQ"], now=friday)], ["NVDA"])

    def test_one_failure_does_not_stop_the_others_but_sign_out_does(self):
        def fetch(symbol):
            if symbol == "NVDA":
                raise ValueError("boom")
            return chain()
        found = gamma.snapshot(self.path, ["NVDA", "SPY"], chain=fetch)
        self.assertIn("boom", found["NVDA"])
        self.assertIsInstance(found["SPY"], dict)

        def signed_out(symbol):
            raise schwab_client.NotSignedIn("expired")
        with self.assertRaises(schwab_client.NotSignedIn):
            gamma.snapshot(self.path, ["QQQ"], chain=signed_out)


class ClientTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.tokens = Path(self.dir.name) / "tokens.json"
        for p in (patch.dict(os.environ, KEYS), patch.object(schwab_client, "token_path", return_value=self.tokens)):
            p.start()
            self.addCleanup(p.stop)

    def tearDown(self):
        self.dir.cleanup()

    def test_not_configured(self):
        with patch.dict(os.environ, {"SCHWAB_APP_KEY": "", "SCHWAB_APP_SECRET": ""}):
            self.assertFalse(schwab_client.status()["configured"])
            with self.assertRaises(schwab_client.NotSignedIn):
                schwab_client.sign_in_url()

    def test_sign_in_refresh_and_expiry(self):
        self.assertIn("client_id=key", schwab_client.sign_in_url())
        self.assertFalse(schwab_client.status()["signed_in"])
        with self.assertRaises(schwab_client.NotSignedIn):
            schwab_client.finish_sign_in("https://127.0.0.1/?state=x")

        posted = []

        def post(url, data, **kwargs):
            posted.append(data)
            n = len(posted)
            return Response(200, {"access_token": f"a{n}", "refresh_token": "r", "expires_in": 1800})

        schwab_client.finish_sign_in("https://127.0.0.1/?code=C0DE%40&session=s", post=post, now=1000)
        self.assertEqual(posted[0]["code"], "C0DE@")
        state = schwab_client.status(now=1000 + 86400)
        self.assertTrue(state["signed_in"])
        self.assertEqual(state["days_left"], 6.0)

        self.assertEqual(schwab_client.access_token(post=post, now=1100), "a1")  # still fresh
        self.assertEqual(schwab_client.access_token(post=post, now=1000 + 1790), "a2")  # refreshed
        self.assertEqual(posted[1]["grant_type"], "refresh_token")
        self.assertEqual(schwab_client.status(now=1000 + 1790)["days_left"], 7.0)  # 7-day clock kept

        with self.assertRaises(schwab_client.NotSignedIn):
            schwab_client.access_token(post=post, now=1000 + 8 * 86400)
        self.assertFalse(schwab_client.status(now=1000 + 8 * 86400)["signed_in"])

    def test_failed_token_exchange_and_rejected_request(self):
        with self.assertRaises(schwab_client.NotSignedIn):
            schwab_client.finish_sign_in("https://127.0.0.1/?code=x", post=lambda *a, **k: Response(400, {"e": 1}))

        class Session:
            def __init__(self, status):
                self.status = status

            def get(self, url, **kwargs):
                return Response(self.status, {"url": url, "auth": kwargs["headers"]["Authorization"]})

        with patch.object(schwab_client, "access_token", return_value="tok"):
            self.assertEqual(schwab_client.get("/x", session=Session(200))["auth"], "Bearer tok")
            with self.assertRaises(schwab_client.NotSignedIn):
                schwab_client.get("/x", session=Session(401))
            with self.assertRaises(schwab_client.SchwabError):
                schwab_client.get("/x", session=Session(500))


def txn(order: int, at: str, amount: float, price: float, effect: str, *, symbol="NVDA  261211P00125000",
        put_call="PUT", strike=125.0, activity=None) -> dict:
    return {"type": "TRADE", "status": "VALID", "orderId": order, "activityId": activity or order, "time": at,
            "transferItems": [
                {"instrument": {"assetType": "CURRENCY", "symbol": "CURRENCY_USD"}, "amount": -0.66, "cost": -0.66},
                {"instrument": {"assetType": "OPTION", "symbol": symbol, "underlyingSymbol": "NVDA",
                                "putCall": put_call, "strikePrice": strike, "expirationDate": "2026-12-11T21:00:00+0000"},
                 "amount": amount, "price": price, "positionEffect": effect}]}


class ImportTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = Path(self.dir.name) / "t.db"

    def tearDown(self):
        self.dir.cleanup()

    def test_fills_and_orders(self):
        rows = schwab_import.fills([
            txn(1, "2026-12-11T16:06:00+0000", -12, 1.00, "OPENING", activity=11),
            txn(1, "2026-12-11T16:06:30+0000", -8, 1.10, "OPENING", activity=12),
            {"type": "DIVIDEND_OR_INTEREST", "transferItems": []},
        ])
        self.assertEqual(len(rows), 2)  # the cash legs and the dividend are skipped
        self.assertEqual((rows[0]["ticker"], rows[0]["instrument"], rows[0]["action"]), ("NVDA", "put", "sell"))
        self.assertEqual((rows[0]["strike"], rows[0]["expiry"]), (125.0, "2026-12-11"))
        combined = schwab_import.orders(rows)
        self.assertEqual(len(combined), 1)
        self.assertEqual(combined[0]["quantity"], 20)
        self.assertAlmostEqual(combined[0]["price"], 1.04)
        self.assertEqual(combined[0]["ref"], "schwab:1:NVDA261211P00125000:sell")

    def test_import_matches_manual_entry_closes_and_is_idempotent(self):
        manual = flow_journal.add_trade(self.path, ticker="NVDA", instrument="put", action="sell", quantity=20,
                                        opened_at="2026-12-11T16:10:00+00:00", entry_price=1.0, strike=125.0,
                                        expiry="2026-12-11", setup=None, notes="my read")
        found = schwab_import.orders(schwab_import.fills([
            txn(1, "2026-12-11T16:06:00+0000", -20, 1.04, "OPENING"),
            txn(2, "2026-12-11T17:00:00+0000", 20, 0.60, "CLOSING"),
            txn(3, "2026-12-11T18:00:00+0000", -5, 2.00, "OPENING", symbol="NVDA  261211C00140000",
                put_call="CALL", strike=140.0),
            txn(4, "2026-12-11T18:30:00+0000", 3, 1.00, "CLOSING", symbol="NVDA  261211P00999000", strike=999.0),
        ]))
        fields = lambda ticker, day: {"gamma_regime": "positive", "call_wall": 140.0}  # noqa: E731
        counts = schwab_import.import_orders(self.path, found, gamma_fields=fields)
        self.assertEqual(counts, {"added": 1, "matched": 1, "closed": 1, "unchanged": 0, "unmatched_closes": 1})

        journal = flow_journal.trades(self.path).set_index("id")
        mine = journal.loc[manual]
        self.assertEqual((mine["entry_price"], mine["exit_price"], mine["status"]), (1.04, 0.60, "closed"))
        self.assertEqual(mine["notes"], "my read")
        self.assertTrue(str(mine["closed_at"]).startswith("2026-12-11T17:00"))
        new = journal[journal.index != manual].iloc[0]
        self.assertEqual((new["instrument"], new["strike"], new["status"]), ("call", 140.0, "open"))
        self.assertEqual((new["gamma_regime"], new["call_wall"]), ("positive", 140.0))

        again = schwab_import.import_orders(self.path, found, gamma_fields=fields)
        self.assertEqual(again["unchanged"], 3)
        self.assertEqual(len(flow_journal.trades(self.path)), 2)

    def test_run_reads_every_account(self):
        seen = []
        with patch.object(schwab_client, "account_hashes", return_value=["h1", "h2"]), \
                patch.object(schwab_client, "transactions",
                             side_effect=lambda h, s, e: seen.append((h, s, e)) or
                             ([txn(9, "2026-12-11T16:00:00+0000", -1, 1.0, "OPENING")] if h == "h1" else [])):
            counts = schwab_import.run(self.path, days=3, now=datetime(2026, 12, 12, tzinfo=timezone.utc))
        self.assertEqual(counts["added"], 1)
        self.assertEqual(seen[0][1:], ("2026-12-09T00:00:00.000Z", "2026-12-12T00:00:00.000Z"))


class PageTests(unittest.TestCase):
    PAGE = str(Path(__file__).resolve().parents[1] / "trade_ideas" / "pages" / "edge" / "trade_journal_page.py")

    def open(self) -> AppTest:
        """The Journal page on its Real trades view (where the Schwab section is)."""
        at = AppTest.from_file(self.PAGE, default_timeout=30)
        at.query_params["journal_view"] = "Real trades"
        return at.run(timeout=30)

    def run_page(self, path: Path, state: dict):

        with patch.dict(os.environ, {"DB_PATH": str(path), **KEYS}), \
                patch.object(schwab_client, "status", return_value=state):
            at = self.open()
        self.assertEqual(len(at.exception), 0, at.exception)
        return at

    def test_sign_in_needed_then_signed_in_with_levels_and_import(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "t.db"
            at = self.run_page(path, {"configured": True, "signed_in": False, "days_left": None})
            self.assertTrue(any("sign-in needed" in e.label for e in at.expander))
            self.assertTrue(any(b.label == "Finish sign-in" for b in at.button))

            gamma.snapshot(path, ["NVDA"], chain=lambda s: chain())
            signed_in = {"configured": True, "signed_in": True, "days_left": 5.5}
            at = self.run_page(path, signed_in)
            self.assertTrue(any("5.5 days left" in e.label for e in at.expander))
            self.assertEqual(ticker_links.shown([at.dataframe[0].value.loc[0, "symbol"]]), ["NVDA"])

            counts = {"added": 2, "matched": 1, "closed": 1, "unchanged": 0, "unmatched_closes": 0}
            with patch.dict(os.environ, {"DB_PATH": str(path), **KEYS}), \
                    patch.object(schwab_client, "status", return_value=signed_in), \
                    patch.object(schwab_import, "run", return_value=counts):
                at = self.open()
                at.button(key="tj_schwab_import").click().run(timeout=30)
            self.assertEqual(len(at.exception), 0, at.exception)
            self.assertTrue(any("2 added, 1 matched" in s.value for s in at.success))


class PipelineTests(unittest.TestCase):
    def test_skips_when_off_unset_or_signed_out(self):
        on = {"enabled": True, "gex_symbols": ["NVDA"], "import_days": 7}
        cases = [({**on, "enabled": False}, {}, "turned off"),
                 (on, {"configured": False, "signed_in": False}, "isn't set up"),
                 (on, {"configured": True, "signed_in": False}, "expired")]
        for cfg, state, words in cases:
            with patch("trade_ideas.core.settings.schwab", return_value=cfg), \
                    patch.object(schwab_client, "status", return_value=state):
                with self.assertRaises(auto_pipeline.Skipped) as caught:
                    auto_pipeline.run_schwab(Path("unused.db"))
                self.assertIn(words, str(caught.exception))

    def test_runs_gamma_then_import(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "t.db"
            flow_journal.add_trade(path, ticker="AMD", instrument="stock", action="buy", quantity=1,
                                   opened_at="2026-12-11T16:00:00+00:00", setup=None)
            cfg = {"enabled": True, "gex_symbols": ["NVDA"], "import_days": 7}
            with patch("trade_ideas.core.settings.schwab", return_value=cfg), \
                    patch.object(schwab_client, "status", return_value={"configured": True, "signed_in": True}), \
                    patch.object(gamma, "snapshot", return_value={"NVDA": {"regime": "positive", "flip": 180.0},
                                                                  "AMD": "no option chain"}) as snap, \
                    patch.object(schwab_import, "run", return_value={"added": 2, "matched": 1, "closed": 0}), \
                    patch("trade_ideas.edge.book_flow.ensure_running", return_value=None):
                note = auto_pipeline.run_schwab(path)
        self.assertEqual(snap.call_args.args[1], ["NVDA", "AMD"])
        self.assertIn("NVDA positive (flip 180.0)", note)
        self.assertIn("AMD: no option chain", note)
        self.assertIn("2 added, 1 matched", note)


if __name__ == "__main__":
    unittest.main()
