import unittest

import pandas as pd

from trade_ideas.edge import levels

CFG = dict(levels.DEFAULTS)


def _intraday(prices, volumes, day="2026-12-18"):
    start = pd.Timestamp(f"{day} 14:30", tz="UTC")
    return pd.DataFrame({
        "symbol": "X",
        "ts": [(start + pd.Timedelta(minutes=5 * i)).isoformat() for i in range(len(prices))],
        "open": prices, "high": prices, "low": prices, "close": prices, "volume": volumes,
    })


class LevelsTest(unittest.TestCase):
    def test_vwap_uses_only_the_latest_session(self):
        old = _intraday([50.0] * 5, [1000] * 5, day="2026-12-17")
        new = _intraday([10.0, 20.0], [100, 300])
        self.assertEqual(levels.vwap(pd.concat([old, new])), 17.5)

    def test_point_of_control_is_the_busiest_price(self):
        prices = [100 + (i % 10) for i in range(60)]
        volumes = [5000 if p == 104 else 100 for p in prices]
        profile = levels.volume_profile(_intraday(prices, volumes), CFG)
        self.assertAlmostEqual(profile["poc"], 104, delta=0.3)
        self.assertLessEqual(profile["va_low"], 104)
        self.assertGreaterEqual(profile["va_high"], 104)

    def test_fib_pocket_from_the_high_for_long_and_low_for_short(self):
        daily = pd.DataFrame({"bar_date": pd.date_range("2026-11-20", periods=20).strftime("%Y-%m-%d"),
                              "high": [200.0] * 20, "low": [100.0] * 20})
        self.assertEqual(levels.fib_pocket(daily, "long", CFG), (111.4, 129.5))
        self.assertEqual(levels.fib_pocket(daily, "short", CFG), (170.5, 188.6))
        self.assertIsNone(levels.fib_pocket(daily, "neutral", CFG))

    def test_compute_marks_the_levels_the_price_is_at(self):
        daily = pd.DataFrame({"bar_date": pd.date_range("2026-11-20", periods=20).strftime("%Y-%m-%d"),
                              "high": [200.0] * 20, "low": [100.0] * 20})
        intraday = _intraday([120.0] * 20, [1000] * 20)
        found = levels.compute(intraday, daily, "long", 120.0, CFG)
        self.assertIn("VWAP", found["at"])
        self.assertIn("fib pocket", found["at"])
        self.assertTrue(found["text"].startswith("✓ at"))

    def test_intraday_levels_far_from_the_price_are_dropped(self):
        intraday = _intraday([20.0] * 20, [1000] * 20)
        empty_daily = pd.DataFrame(columns=["bar_date", "high", "low"])
        found = levels.compute(intraday, empty_daily, "long", 90000.0, CFG)
        self.assertIsNone(found["vwap"])
        self.assertIsNone(found["profile"])

    def test_empty_data_gives_an_empty_text(self):
        empty = pd.DataFrame(columns=["symbol", "ts", "open", "high", "low", "close", "volume"])
        found = levels.compute(empty, pd.DataFrame(columns=["bar_date", "high", "low"]), "long", 10.0, CFG)
        self.assertEqual(found["text"], "")


if __name__ == "__main__":
    unittest.main()
