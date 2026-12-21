import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from trade_ideas.core import short_interest as si

PAYLOAD = {"data": {"shortInterestTable": {"rows": [
    {"settlementDate": "11/30/2026", "interest": "202,220,563", "avgDailyShareVolume": "48,875,895",
     "daysToCover": 4.137429},
    {"settlementDate": "11/13/2026", "interest": "200,926,090", "daysToCover": 4.05},
]}}}


class ShortInterestTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Path(self.tmp.name) / "t.db"

    def tearDown(self):
        self.tmp.cleanup()

    def test_parse_takes_the_latest_report_and_the_one_before(self):
        found = si.parse(PAYLOAD)
        self.assertEqual(found["settlement"], "2026-11-30")
        self.assertEqual(found["interest"], 202220563)
        self.assertEqual(found["previous"], 200926090)
        self.assertIsNone(si.parse({"data": None}))

    def test_refresh_skips_fresh_symbols_and_caps_the_run(self):
        calls = []
        now = datetime(2026, 12, 20, tzinfo=timezone.utc)

        def get(symbol):
            calls.append(symbol)
            return si.parse(PAYLOAD) if symbol != "NONE" else None

        first = si.refresh(self.db, ["SOFI", "NONE", "AMD"], max_per_run=2, now=now, get=get, pause=0)
        self.assertEqual(len(calls), 2)
        self.assertEqual(first["left"], 1)
        si.refresh(self.db, ["SOFI", "NONE", "AMD"], now=now + timedelta(hours=1), get=get, pause=0)
        self.assertEqual(len(calls), 3)  # only the one left over; the others are fresh
        si.refresh(self.db, ["SOFI"], now=now + timedelta(days=4), get=get, pause=0)
        self.assertEqual(calls[-1], "SOFI")

    def test_failures_do_not_stop_the_run(self):
        def get(symbol):
            if symbol == "BAD":
                raise TimeoutError("slow")
            return si.parse(PAYLOAD)

        out = si.refresh(self.db, ["BAD", "SOFI"], get=get, pause=0)
        self.assertEqual(out["fetched"], 1)
        self.assertIn("BAD", out["failed"])
        self.assertEqual(list(si.load(self.db)["symbol"]), ["SOFI"])

    def test_describe(self):
        text = si.describe({**si.parse(PAYLOAD)})
        self.assertEqual(text, "202.2M short · 4.1 days to cover · +0.6% vs prior (Nov 30)")
        self.assertEqual(si.describe(None), "")


if __name__ == "__main__":
    unittest.main()
