import json
import tempfile
import unittest
import unittest.mock
from pathlib import Path

from PIL import Image

from trade_ideas.edge import screenshot_study as study


class NameTests(unittest.TestCase):
    def test_snagit_names_give_time_ticker_and_kind(self):
        self.assertEqual(study.parse_name("2025-08-07_09-39-33_QBTS_filled-orders.png"),
                         {"taken_at": "2025-08-07 09:39:33", "name_ticker": "QBTS", "name_kind": "filled-orders"})
        self.assertEqual(study.parse_name("2025-06-20_14-32-10_smc-choch-chart.png"),
                         {"taken_at": "2025-06-20 14:32:10", "name_ticker": "", "name_kind": "smc-choch-chart"})
        self.assertEqual(study.parse_name("random.png")["taken_at"], "")

    def test_order_screens_are_told_apart_from_charts(self):
        self.assertEqual(study.kind_of("filled-orders"), "orders")
        self.assertEqual(study.kind_of("order-confirmation"), "orders")
        self.assertEqual(study.kind_of("bookmap"), "chart")


class ReadTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.db = root / "app.db"
        self.folder = root / "shots"
        self.folder.mkdir()
        for name in ("2025-08-07_09-39-33_QBTS_filled-orders.png", "2025-08-07_09-45-00_QBTS_filled-orders.png",
                     "2025-08-07_09-30-00_QBTS_bookmap.png"):
            Image.new("RGB", (40, 20), "black").save(self.folder / name)

    def tearDown(self):
        self.tmp.cleanup()

    def fake(self, model, prompt, image):
        if prompt is study.ORDER_PROMPT:
            return {"screen": "filled orders", "orders": [
                {"time": "8/7/25 09:38:41", "side": "BUY", "pos_effect": "TO CLOSE", "symbol": "QBTS",
                 "type": "STOCK", "price": 17.39},
                {"time": "8/7/25 08:43:20", "side": "SELL", "pos_effect": "TO OPEN", "symbol": "QBTS",
                 "type": "STOCK", "price": 17.66},
                {"time": "8/7/25 09:40:00", "side": "SELL", "symbol": "QBTS", "price": 18.0, "status": "canceled"},
            ]}
        return {"tool": "bookmap", "ticker": "QBTS", "studies": ["CVD"], "annotations": "arrow up"}

    def test_reads_each_screenshot_once_and_resumes(self):
        seen = []

        def ask(model, prompt, image):
            seen.append(prompt)
            return self.fake(model, prompt, image)

        first = study.read(self.db, self.folder, limit=2, model="m", ask=ask, log=lambda _m: None)
        self.assertEqual((first["ok"], first["left"]), (2, 1))
        second = study.read(self.db, self.folder, model="m", ask=ask, log=lambda _m: None)
        self.assertEqual((second["ok"], second["left"]), (1, 0))
        self.assertEqual(len(seen), 3)
        self.assertEqual(study.read(self.db, self.folder, model="m", ask=ask, log=lambda _m: None)["ok"], 0)
        chart = study.shots(self.db).query("kind == 'chart'").iloc[0]
        self.assertEqual(json.loads(chart.data)["annotations"], "arrow up")

    def test_a_failed_image_is_saved_and_tried_again_next_run(self):
        def broken(model, prompt, image):
            raise TimeoutError("busy")

        counts = study.read(self.db, self.folder, model="m", ask=broken, log=lambda _m: None)
        self.assertEqual(counts["failed"], 3)
        self.assertEqual(len(study.pending(self.db, self.folder)), 3)
        study.read(self.db, self.folder, model="m", ask=self.fake, log=lambda _m: None)
        self.assertEqual(study.status(self.db)["read"], 3)

    def test_fills_are_deduped_across_screenshots_and_skip_canceled_orders(self):
        study.read(self.db, self.folder, model="m", ask=self.fake, log=lambda _m: None)
        frame = study.fills(self.db)
        self.assertEqual(list(frame.time), ["2025-08-07 08:43:20", "2025-08-07 09:38:41"])
        self.assertEqual(list(frame.side), ["SELL", "BUY"])
        self.assertEqual(list(frame.price), [17.66, 17.39])


class TradeTests(unittest.TestCase):
    def fills(self, rows):
        import pandas as pd
        cols = ["time", "symbol", "side", "effect", "type", "strike", "exp", "price", "file"]
        return pd.DataFrame([dict(zip(cols, r)) for r in rows], columns=cols)

    def test_opens_pair_with_closes_oldest_first_and_shorts_win_when_price_falls(self):
        frame = study.trades(self.fills([
            ("2025-08-07 08:43:20", "QBTS", "SELL", "TO OPEN", "STOCK", None, "", 17.66, "a"),
            ("2025-08-07 08:47:22", "QBTS", "BUY", "TO CLOSE", "STOCK", None, "", 17.05, "a"),
            ("2025-08-13 14:13:08", "BLSH", "BUY", "", "STOCK", None, "", 80.0, "b"),   # no tag: opens
            ("2025-08-13 14:20:00", "BLSH", "SELL", "", "STOCK", None, "", 79.0, "b"),  # no tag: closes it
            ("2025-08-12 14:54:19", "QBTS", "SELL", "TO OPEN", "CALL", 37.0, "15 JAN 27", 4.4, "c"),
            ("2025-07-14 12:34:50", "BBAI", "SELL", "TO CLOSE", "STOCK", None, "", 6.8, "d"),
        ]))
        by = {(r.symbol, r.type): r for r in frame.itertuples()}
        qbts = by[("QBTS", "STOCK")]
        self.assertEqual((qbts.direction, qbts.result, qbts.ret_pct, qbts.minutes), ("short", "win", 3.45, 4.0))
        blsh = by[("BLSH", "STOCK")]
        self.assertEqual((blsh.direction, blsh.result, blsh.ret_pct), ("long", "loss", -1.25))
        self.assertEqual(by[("QBTS", "CALL")].result, "open")
        self.assertEqual(by[("BBAI", "STOCK")].result, "close only")

    def test_the_record_buckets_times_in_new_york_time(self):
        frame = study.trades(self.fills([
            ("2025-08-07 08:43:20", "QBTS", "SELL", "TO OPEN", "STOCK", None, "", 17.66, "a"),
            ("2025-08-07 08:47:22", "QBTS", "BUY", "TO CLOSE", "STOCK", None, "", 17.05, "a"),
        ]))
        with unittest.mock.patch.object(study.settings, "display_timezone", return_value="America/Chicago"):
            out = study.record(frame)
        self.assertEqual(list(out["by_time"].index), ["first hour"])  # 08:43 Central = 09:43 New York
        self.assertEqual(out["win_rate"], 100.0)



class JournalImportTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Path(self.tmp.name) / "t.db"
        self.folder = Path(self.tmp.name) / "shots"
        self.folder.mkdir()
        Image.new("RGB", (10, 10)).save(self.folder / "open.png")
        Image.new("RGB", (10, 10)).save(self.folder / "close.png")

    def tearDown(self):
        self.tmp.cleanup()

    def _frame(self):
        import pandas as pd
        rows = [
            {"symbol": "QBTS", "type": "PUT", "strike": 15.0, "exp": "20 JUN 25", "direction": "short",
             "opened": "2025-06-02 09:40:00", "entry": 1.2, "closed": "2025-06-05 10:00:00", "exit": 0.4,
             "ret_pct": 66.67, "minutes": 4340.0, "result": "win", "open_file": "open.png", "close_file": "close.png"},
            {"symbol": "TSLA", "type": "STOCK", "strike": None, "exp": "", "direction": "long",
             "opened": "2025-06-03 08:35:00", "entry": 300.0, "closed": None, "exit": None, "ret_pct": None,
             "minutes": None, "result": "open", "open_file": "open.png", "close_file": None},
        ]
        return pd.DataFrame(rows, columns=study.TRADE_COLUMNS)

    def test_paired_trades_become_closed_entries_once(self):
        from trade_ideas.edge import flow_journal
        with unittest.mock.patch.object(flow_journal, "screenshot_dir", return_value=Path(self.tmp.name) / "j"):
            first = study.journal(self.db, self.folder, frame=self._frame())
            again = study.journal(self.db, self.folder, frame=self._frame())
        self.assertEqual((first["added"], first["pictures"]), (1, 2))
        self.assertEqual((again["added"], again["skipped"]), (0, 1))
        rows = flow_journal.trades(self.db)
        self.assertEqual(len(rows), 1)
        row = rows.iloc[0]
        self.assertEqual((row["instrument"], row["action"], row["status"]), ("put", "sell", "closed"))
        self.assertEqual(row["expiry"], "2025-06-20")
        self.assertEqual(row["exit_price"], 0.4)
        self.assertTrue(str(row["broker_ref"]).startswith(study.JOURNAL_REF))

    def test_expiry_formats(self):
        self.assertEqual(study._expiry("20 JUN 25"), "2025-06-20")
        self.assertEqual(study._expiry("2025-06-20"), "2025-06-20")
        self.assertIsNone(study._expiry("soon"))


if __name__ == "__main__":
    unittest.main()
