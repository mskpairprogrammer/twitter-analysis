import unittest
from datetime import date
from unittest import mock

from trade_ideas.core import ibkr_client
from trade_ideas.edge import gamma, vol

TODAY = date(2026, 12, 21)


def rows():
    out = []
    for expiry, iv in (("20261231", 0.50), ("20270115", 0.45)):
        for strike in (90.0, 95.0, 100.0, 105.0, 110.0):
            for right in ("C", "P"):
                out.append({"expiry": expiry, "strike": strike, "right": right, "bid": 2.0, "ask": 2.2,
                            "last": -1, "iv": iv, "delta": 0.5 if right == "C" else -0.5, "gamma": 0.05,
                            "theta": -0.1, "vega": 0.1, "oi": 1000 if strike != 110.0 else 5000})
    return out


class FakeBackend:
    def __init__(self, cfg=None):
        self.closed = False
        self.asked = []

    def option_rows(self, symbol, *, days, min_days=2):
        self.asked.append((symbol, days))
        return 100.0, rows()

    def close(self):
        self.closed = True


class ShapeTests(unittest.TestCase):
    def test_rows_become_a_schwab_shaped_chain_that_vol_and_gamma_read(self):
        chain = ibkr_client.to_chain(100.0, rows(), today=TODAY)
        self.assertIn("2026-12-31:10", chain["callExpDateMap"])
        item = chain["putExpDateMap"]["2027-01-15:25"]["100.0"][0]
        self.assertEqual((item["mark"], item["volatility"], item["last"]), (2.1, 45.0, None))  # -1 means no value
        iv, days = vol.atm_iv(chain, target_days=30)
        self.assertEqual((iv, days), (0.45, 25.0))
        levels = gamma.levels(chain)
        self.assertEqual(levels["call_wall"], 110.0)
        self.assertEqual(levels["contracts"], 20)  # 2 expiries x 5 strikes x call and put

    def test_contracts_are_the_nearest_expirations_and_strikes_near_the_price(self):
        expiries, strikes = ibkr_client.pick_contracts(
            100.0, ["20261222", "20261231", "20270115", "20270219", "20271217"],
            [50.0, 88.0, 95.0, 100.0, 112.0, 150.0], days=45, max_expiries=2, strike_pct=12, today=TODAY)
        self.assertEqual(expiries, ["20261231", "20270115"])  # 1 day out is skipped, past 45 days too
        self.assertEqual(strikes, [88.0, 95.0, 100.0, 112.0])


class BackendTests(unittest.TestCase):
    def test_the_library_is_chosen_by_config_and_ibapi_is_a_slot_for_later(self):
        with mock.patch.dict(ibkr_client.BACKENDS, {"ib_async": FakeBackend}):
            self.assertIsInstance(ibkr_client.connect({"backend": "ib_async"}), FakeBackend)
        with self.assertRaises(NotImplementedError):
            ibkr_client.connect({"backend": "ibapi"})
        with self.assertRaises(ValueError):
            ibkr_client.connect({"backend": "nope"})

    def test_one_connection_serves_every_symbol_of_a_run_and_is_closed_after(self):
        made = []

        def connect(cfg=None):
            made.append(FakeBackend())
            return made[-1]

        with mock.patch.object(ibkr_client, "connect", connect):
            fetch = ibkr_client.chain_fetcher(days=30)
            fetch("MU")
            fetch("NVDA")
            fetch.close()
        self.assertEqual(len(made), 1)
        self.assertEqual(made[0].asked, [("MU", 30), ("NVDA", 30)])
        self.assertTrue(made[0].closed)

    def test_status_says_why_tws_cant_be_reached(self):
        def refuse(cfg=None):
            raise ibkr_client.NotReachable("can't reach TWS / IB Gateway at 127.0.0.1:7496 (refused)")

        with mock.patch.object(ibkr_client, "connect", refuse):
            state = ibkr_client.status({**ibkr_client.DEFAULTS})
        self.assertFalse(state["reachable"])
        self.assertIn("7496", state["error"])
        self.assertEqual(ibkr_client.status({**ibkr_client.DEFAULTS, "enabled": False})["reachable"], False)

    def test_the_real_connection_is_read_only_and_downloads_no_account_data(self):
        import ib_async

        with mock.patch.object(ib_async.IB, "connect") as connect, \
                mock.patch.object(ib_async.IB, "reqMarketDataType") as data_type:
            ibkr_client.IbAsyncBackend({**ibkr_client.DEFAULTS})
        kwargs = connect.call_args.kwargs
        self.assertTrue(kwargs["readonly"])
        self.assertEqual(kwargs["fetchFields"], ib_async.StartupFetch(0))
        data_type.assert_called_once_with(4)


class PipelineTests(unittest.TestCase):
    def test_without_schwab_the_options_step_uses_ibkr_or_says_why_it_skipped(self):
        from trade_ideas.combined import auto_pipeline
        from trade_ideas.core import schwab_client

        cfg = {"enabled": True, "gex_symbols": ["NVDA"], "gex_days": 45, "vol_idea_symbols": 0}
        not_set_up = {"configured": False, "signed_in": False}
        with mock.patch.object(auto_pipeline.settings, "schwab", return_value=cfg), \
                mock.patch.object(schwab_client, "status", return_value=not_set_up), \
                mock.patch.object(ibkr_client, "status", return_value={"reachable": False, "error": "TWS closed"}):
            with self.assertRaises(auto_pipeline.Skipped) as skipped:
                auto_pipeline.run_schwab(mock.sentinel.path)
        self.assertIn("IBKR not available either (TWS closed)", str(skipped.exception))

        import pandas as pd
        from trade_ideas.edge import flow_journal

        with mock.patch.object(auto_pipeline.settings, "schwab", return_value=cfg), \
                mock.patch.object(schwab_client, "status", return_value=not_set_up), \
                mock.patch.object(ibkr_client, "status", return_value={"reachable": True, "error": None}), \
                mock.patch.object(ibkr_client, "connect", lambda cfg=None: FakeBackend()), \
                mock.patch.object(flow_journal, "trades", return_value=pd.DataFrame()), \
                mock.patch.object(gamma, "snapshot", side_effect=lambda path, symbols, chain, now=None:
                                  {s: gamma.levels(chain(s)) for s in symbols}) as snap:
            note = auto_pipeline.run_schwab(mock.sentinel.path)
        self.assertEqual(snap.call_args.args[1], ["NVDA"])
        self.assertIn("options data from IBKR for 1 tickers", note)


if __name__ == "__main__":
    unittest.main()
