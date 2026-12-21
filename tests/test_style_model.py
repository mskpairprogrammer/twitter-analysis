import tempfile
import unittest
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd

from trade_ideas.core import medallion
from trade_ideas.edge import style_model as sm


def bars(symbol, closes, volume=1e6, start="2025-01-01"):
    days = pd.bdate_range(start, periods=len(closes))
    closes = np.asarray(closes, dtype=float)
    return pd.DataFrame({"symbol": symbol, "bar_date": days.strftime("%Y-%m-%d"), "open": closes,
                         "high": closes * 1.01, "low": closes * 0.99, "close": closes, "volume": volume})


class FeatureTests(unittest.TestCase):
    def test_features_use_only_the_prior_close_and_the_open(self):
        closes = np.linspace(10, 20, 120)
        frame = bars("ABC", closes)
        frame.loc[frame.index[-1], "close"] = 1000.0  # the day's own close must not leak in
        frame.loc[frame.index[-1], "open"] = closes[-2] * 1.05
        last = sm.features(frame).iloc[-1]
        self.assertAlmostEqual(last.gap, 0.05, places=6)
        self.assertAlmostEqual(last.ret1, closes[-2] / closes[-3] - 1, places=6)
        self.assertLess(last.sma20, 0.2)

    def test_index_and_etf_tickers_never_count_as_stocks(self):
        self.assertEqual(sm._clean("SPX"), "")
        self.assertEqual(sm._clean("$qbts"), "QBTS")
        self.assertEqual(sm._clean("SNAP INC"), "")


class TrainTests(unittest.TestCase):
    def test_learns_a_style_and_scores_new_symbols_with_it(self):
        rng = np.random.default_rng(1)
        rows = []
        for i in range(40):  # "your" stocks: falling hard, heavy volume
            rows.append(bars(f"Y{i:02d}", 50 * np.cumprod(1 + rng.normal(-0.01, 0.02, 160)), volume=5e7))
        for i in range(120):  # the rest: drifting up
            rows.append(bars(f"N{i:03d}", 50 * np.cumprod(1 + rng.normal(0.004, 0.02, 160)), volume=5e7))
        feats = sm.features(pd.concat(rows, ignore_index=True))
        days = sorted(feats.date.unique())[70:150]
        data = []
        for n, day in enumerate(days):
            today = feats[feats.date == day]
            data.append(today[today.symbol == f"Y{n % 40:02d}"].assign(label=1))
            data.append(today[today.symbol.str.startswith("N")].sample(10, random_state=n).assign(label=0))
        result = sm.train(Path("unused.db"), data=pd.concat(data, ignore_index=True), save=False)
        self.assertGreater(result["metrics"]["auc"], 0.8)
        model = {"params": result["params"]}
        scored = sm.score(Path("unused.db"), [], model=model, bars=pd.concat(
            [bars("FALL", 50 * np.cumprod(np.full(160, 0.99)), volume=5e7),
             bars("RISE", 50 * np.cumprod(np.full(160, 1.004)), volume=5e7)], ignore_index=True))
        self.assertEqual(scored.iloc[0].symbol, "FALL")
        self.assertTrue(any("past" in line for line in sm.describe(result["params"])))

    def test_history_is_saved_apart_from_the_price_cache_and_not_refetched_while_fresh(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "app.db"
            calls = []

            def fetch(symbol, range_, timeout):
                calls.append((symbol, range_))
                return bars(symbol, np.linspace(10, 11, 5)).drop(columns="symbol"), 11.0

            self.assertEqual(sm.download(path, ["ABC"], fetch=fetch, now=2e9)["fetched"], 1)
            self.assertEqual(sm.download(path, ["ABC"], fetch=fetch, now=2e9 + 3600)["skipped"], 1)
            self.assertEqual(calls, [("ABC", sm.HISTORY_RANGE)])
            self.assertEqual(len(sm.load(path, ["ABC"])), 5)
            with closing(medallion.connect(path)) as db:
                self.assertIsNone(db.execute("SELECT name FROM sqlite_master WHERE name='price_bars'").fetchone())



class StyleAlertTests(unittest.TestCase):
    def test_style_alerts_go_out_once_a_day_per_ticker_and_retry_when_nothing_was_delivered(self):
        from datetime import datetime, timezone
        from unittest import mock

        from trade_ideas.combined import alerts

        frame = pd.DataFrame([{"symbol": "MU", "direction": "long", "verdict": "✅ Take: at entry, no warnings",
                               "style": 95, "style_like": "NVDA 2026-02-19", "state": "At entry",
                               "entry": 410.0, "target": 450.0, "stop": 395.0}])
        sent = []
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(alerts.settings, "alerts", return_value={"enabled": True}), \
                mock.patch.object(alerts.settings, "style", return_value={"enabled": True, "alert": True}):
            path = Path(tmp) / "app.db"
            moment = datetime(2026, 12, 21, 15, 0, tzinfo=timezone.utc)
            failed = alerts.send_style(path, channels={"email": lambda t, b: False}, now=moment,
                                       matches=lambda _p: frame)
            self.assertEqual(failed, [])
            first = alerts.send_style(path, channels={"email": lambda t, b: sent.append((t, b)) or True},
                                      now=moment, matches=lambda _p: frame)
            again = alerts.send_style(path, channels={"email": lambda t, b: sent.append((t, b)) or True},
                                      now=moment, matches=lambda _p: frame)
            tomorrow = alerts.send_style(path, channels={"email": lambda t, b: sent.append((t, b)) or True},
                                         now=datetime(2026, 12, 22, 15, 0, tzinfo=timezone.utc),
                                         matches=lambda _p: frame)
        self.assertEqual(len(first), 1)
        self.assertEqual(again, [])
        self.assertEqual(len(tomorrow), 1)
        self.assertIn("MU long", first[0])
        self.assertIn("my style 95 (like your NVDA 2026-02-19)", first[0])
        self.assertIn("entry 410, target 450, stop 395", first[0])
        self.assertEqual(sent[0][0], "Matches your style: MU")


    def test_style_alerts_wait_for_the_pre_open_and_first_hour_window(self):
        from datetime import datetime, timezone
        from unittest import mock

        from trade_ideas.combined import alerts

        style = {"enabled": True, "alert": True, "alert_from": "09:00", "alert_until": "10:30"}
        called = []
        with mock.patch.object(alerts.settings, "alerts", return_value={"enabled": True}), \
                mock.patch.object(alerts.settings, "style", return_value=style):
            late = alerts.send_style(Path("unused.db"), channels={}, matches=lambda p: called.append(p),
                                     now=datetime(2026, 12, 21, 19, 0, tzinfo=timezone.utc))  # 14:00 New York
        self.assertEqual(late, [])
        self.assertEqual(called, [])  # not even looked up outside the window

    def test_favorites_are_your_most_screenshotted_stocks_lately(self):
        model = {"params": {"examples": [["MU", "2026-12-01", []], ["MU", "2026-11-01", []], ["NVDA", "2026-12-02", []],
                                         ["QBTS", "2025-01-01", []]]}}
        self.assertEqual(sm.favorites(Path("unused.db"), 5, model=model, today="2026-12-21"), ["MU", "NVDA"])


if __name__ == "__main__":
    unittest.main()
