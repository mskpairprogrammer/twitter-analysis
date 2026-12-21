import tempfile
import unittest
from datetime import date, datetime, timezone
from pathlib import Path
from unittest import mock

from trade_ideas.core import ibkr_client
from trade_ideas.edge import option_ideas as oi

TODAY = date(2026, 12, 21)
CFG = {**oi.DEFAULTS}


def chain(spot=100.0):
    rows = []
    for expiry in ("20261228", "20270122", "20270319"):  # 7, 32 and 88 days out
        for strike in range(80, 125, 5):
            for right in ("C", "P"):
                distance = (strike - spot) / spot
                delta = max(0.02, min(0.98, 0.5 - distance * 3)) if right == "C" else -max(0.02, min(0.98, 0.5 + distance * 3))
                mid = max(0.05, abs(delta) * 6)
                rows.append({"expiry": expiry, "strike": float(strike), "right": right, "bid": mid - 0.05,
                             "ask": mid + 0.05, "iv": 0.4, "delta": delta, "gamma": 0.03,
                             "oi": 3000 if (right == "C" and strike == 90) else 500})
    return ibkr_client.to_chain(spot, rows, today=TODAY)


class IdeaTests(unittest.TestCase):
    def test_short_put_takes_the_30_day_expiry_and_the_quarter_delta_put(self):
        idea = oi.short_put(chain(), CFG)
        self.assertEqual((idea["expiry"], idea["days"]), ("2027-01-22", 32))
        self.assertEqual(idea["strike"], 90.0)  # delta -0.2: nearest -0.25 below the price
        self.assertEqual(idea["breakeven"], round(90 - idea["credit"], 2))
        self.assertEqual(idea["chance_otm"], 80)
        self.assertIn("sell 90P 2027-01-22 (32d)", oi.describe(idea))

    def test_bear_call_spread_buys_back_the_next_strike_at_least_the_width_higher(self):
        idea = oi.bear_call_spread(chain(), CFG)
        self.assertEqual((idea["strike"], idea["long_strike"]), (110.0, 115.0))
        self.assertAlmostEqual(idea["max_loss"], 5 - idea["credit"], places=6)
        self.assertGreater(idea["return_on_risk"], 0)
        self.assertIn("sell 110/115C spread", oi.describe(idea))

    def test_max_pain_is_where_open_options_pay_the_least(self):
        idea = oi.short_put(chain(), CFG)
        self.assertEqual(idea["max_pain"], 90.0)  # heavy call open interest at 90 pays above 90: pulls it down

    def test_no_idea_when_no_expiry_fits_the_window(self):
        self.assertIsNone(oi.short_put(chain(), {**CFG, "dte_min": 100, "dte_max": 200}))

    def test_missing_deltas_come_from_black_scholes(self):
        self.assertAlmostEqual(oi.bs_delta(100, 100, 0.25, 0.4, True), 0.54, places=2)
        self.assertLess(oi.bs_delta(100, 90, 0.25, 0.4, False), 0)


class StoreTests(unittest.TestCase):
    def test_ideas_are_saved_per_day_and_read_back_by_direction(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(oi, "config", return_value=CFG), \
                mock.patch.object(oi.vol, "expirations", wraps=oi.vol.expirations):
            path = Path(tmp) / "app.db"
            moment = datetime(2026, 12, 21, 15, tzinfo=timezone.utc)
            results = oi.refresh(path, ["mu", "BAD"], lambda s: chain() if s == "MU" else 1 / 0,
                                 source="ibkr", now=moment)
            self.assertEqual(results["MU"], "2 ideas")
            self.assertIn("ZeroDivisionError", results["BAD"])
            with mock.patch.object(oi, "datetime", wraps=datetime) as clock:
                clock.now.return_value = moment
                saved = oi.latest(path, ["MU"])
        self.assertIn("P ", saved[("MU", "bullish")]["text"])
        self.assertIn("C spread", saved[("MU", "bearish")]["text"])
        self.assertEqual(saved[("MU", "bullish")]["max_pain"], 90.0)


if __name__ == "__main__":
    unittest.main()
