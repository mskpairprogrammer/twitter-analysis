"""Catalysts in a swing hold: estimated IPO lock-up expiries and S&P 500 changes, joined with earnings."""

from __future__ import annotations

import contextlib
import os
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from trade_ideas.core import catalysts
from trade_ideas.core import earnings
from trade_ideas.core import market_data
from trade_ideas.core import medallion
from trade_ideas.edge import safety

IPO_PAYLOAD = {"data": {
    "priced": {"rows": [
        {"proposedTickerSymbol": "NEWCO", "companyName": "New Co &amp; Sons", "pricedDate": "06/20/2026"},
        {"proposedTickerSymbol": "", "companyName": "No ticker", "pricedDate": "06/21/2026"},
        {"proposedTickerSymbol": "BADD", "companyName": "Bad date", "pricedDate": "soon"},
    ]},
    "upcoming": {"upcomingTable": {"rows": [{"proposedTickerSymbol": "LATER", "expectedPriceDate": "07/01/2026"}]}},
}}

# The shape of Wikipedia's change table: two header rows, and a date and reason shared by two changes (rowspan).
SP500_PAGE = """
<table class="wikitable"><tr><th>Symbol</th><th>Security</th></tr><tr><td>AAPL</td><td>Apple</td></tr></table>
<table class="wikitable sortable" id="changes">
<tbody>
<tr><th rowspan="2">Effective Date</th><th colspan="2">Added</th><th colspan="2">Removed</th><th rowspan="2">Reason</th></tr>
<tr><th>Ticker</th><th>Security</th><th>Ticker</th><th>Security</th></tr>
<tr><td rowspan="2">December 22, 2026</td><td>ANT</td><td>Ant Holdings</td><td>OLD</td><td>Old Corp.</td>
    <td rowspan="2">Market capitalization change.<sup>[4]</sup></td></tr>
<tr><td>BEE</td><td>Bee Inc.</td><td>GONE</td><td>Gone Co.</td></tr>
<tr><td>March 3, 2025</td><td>PAST</td><td>Past Inc.</td><td></td><td></td><td>Spin-off.</td></tr>
</tbody></table>
"""


class ParseTests(unittest.TestCase):
    def test_ipo_month(self):
        self.assertEqual(catalysts.parse_ipo_month(IPO_PAYLOAD), [("NEWCO", "2026-06-20", "New Co & Sons")])
        self.assertEqual(catalysts.parse_ipo_month({}), [])

    def test_lockup_day_lands_on_a_weekday(self):
        self.assertEqual(catalysts.lockup_day("2026-06-20", 180), "2026-12-17")  # a Thursday
        self.assertEqual(catalysts.lockup_day("2026-06-22", 180), "2026-12-21")  # Dec 19 is a Saturday: Monday

    def test_ipo_months_cover_the_window(self):
        self.assertEqual(catalysts.ipo_months(date(2026, 12, 20), date(2027, 1, 10), 180), ["2026-06", "2026-07"])

    def test_sp500_changes_expand_shared_cells(self):
        rows = catalysts.parse_sp500_changes(SP500_PAGE)
        self.assertIn(("2026-12-22", "ANT", "index_add", "Ant Holdings (Market capitalization change.[4])"), rows)
        self.assertIn(("2026-12-22", "OLD", "index_remove", "Old Corp."), rows)
        self.assertIn(("2026-12-22", "BEE", "index_add", "Bee Inc. (Market capitalization change.[4])"), rows)
        self.assertIn(("2026-12-22", "GONE", "index_remove", "Gone Co."), rows)
        self.assertIn(("2025-03-03", "PAST", "index_add", "Past Inc. (Spin-off.)"), rows)
        self.assertEqual(len(rows), 5)  # the empty "removed" cell adds nothing; the first table is ignored
        self.assertEqual(catalysts.parse_sp500_changes("<p>no table</p>"), [])


class CacheTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "catalysts.db"
        self.today = date(2026, 12, 14)
        self.months: list[str] = []

    def fetch_ipo(self, month):
        self.months.append(month)
        return catalysts.parse_ipo_month(IPO_PAYLOAD) if month == "2026-06" else []

    def refresh(self, **kwargs):
        defaults = {"fetch_ipo": self.fetch_ipo, "fetch_index": lambda: catalysts.parse_sp500_changes(SP500_PAGE),
                    "now": 1_000_000.0}
        return catalysts.refresh(self.path, self.today, 21, **{**defaults, **kwargs})

    def test_refresh_saves_lockups_and_index_changes_once(self):
        summary = self.refresh()
        self.assertEqual(summary["failed"], {})
        self.assertEqual(self.months, ["2026-06", "2026-07"])
        self.assertEqual(catalysts.coverage(self.path, self.today, 21), {"lockup": True, "index": True})
        self.refresh(now=1_000_000.0 + 3600)  # fresh: nothing refetched
        self.assertEqual(self.months, ["2026-06", "2026-07"])
        found = catalysts.in_hold(self.path, ["NEWCO", "ANT", "OLD", "PAST", "AAPL"], self.today, 21)
        self.assertEqual([c.kind for c in found["NEWCO"]], ["lockup"])
        self.assertEqual(found["NEWCO"][0].day, "2026-12-17")
        self.assertEqual([c.kind for c in found["ANT"]], ["index_add"])
        self.assertEqual([c.kind for c in found["OLD"]], ["index_remove"])
        self.assertNotIn("PAST", found)  # outside the window (and older than 60 days: not saved)
        self.assertNotIn("AAPL", found)

    def test_failures_are_reported_and_not_called_coverage(self):
        def down(*_args):
            raise RuntimeError("HTTP 403")

        summary = self.refresh(fetch_ipo=down, fetch_index=down)
        self.assertEqual(set(summary["failed"]), {"IPO calendar 2026-06", "IPO calendar 2026-07", "S&P 500 changes"})
        self.assertEqual(catalysts.coverage(self.path, self.today, 21), {"lockup": False, "index": False})
        self.assertEqual(catalysts.in_hold(self.path, ["NEWCO"], self.today, 21), {})

    def test_a_dropped_index_change_disappears_on_the_next_refresh(self):
        self.refresh()
        self.refresh(fetch_index=lambda: [("2026-12-22", "ANT", "index_add", "Ant")], now=1_000_000.0 + 90_000)
        found = catalysts.in_hold(self.path, ["ANT", "OLD"], self.today, 21)
        self.assertIn("ANT", found)
        self.assertNotIn("OLD", found)

    def test_in_hold_adds_earnings_and_notes_read_plainly(self):
        self.refresh()
        with contextlib.closing(medallion.connect(self.path)) as db:
            earnings.ensure_schema(db)
            db.executemany("INSERT INTO earnings_calendar VALUES (?,?,?)",
                           [("2026-12-16", "NEWCO", "after close"), ("2026-12-30", "NEWCO", None),
                            ("2027-02-01", "ANT", "before open")])
            db.commit()
        found = catalysts.in_hold(self.path, ["NEWCO", "ANT"], self.today, 21)
        self.assertEqual(catalysts.note(found["NEWCO"]), "earnings Dec 16 (after close) · lock-up ends ~Dec 17 (est.)")
        self.assertEqual(catalysts.note(found["ANT"]), "joins the S&P 500 Dec 22")  # the Feb report is past the hold
        self.assertEqual(catalysts.note(None), "")

    def test_off_switch(self):
        with patch.object(catalysts, "config", return_value={**catalysts.DEFAULTS, "enabled": False}):
            self.assertEqual(self.refresh(), {"fetched": 0, "failed": {}})
        self.assertEqual(self.months, [])


class SetupsPageTests(unittest.TestCase):
    def test_setups_shows_catalysts_in_the_hold(self):
        from streamlit.testing.v1 import AppTest

        from trade_ideas.pages.x import dashboard

        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "page.db"
        today = date.today()
        with contextlib.closing(medallion.connect(path)) as db:
            medallion.init_schema(db)
            market_data.ensure_schema(db)
            from trade_ideas.combined import combined_rankings

            combined_rankings.ensure_schema(db)
            db.execute("INSERT INTO combined_ranking_jobs (job_id,created_at,model,x_count,st_count,status) "
                       "VALUES ('j','2026-12-08T15:00:00+00:00','m',1,0,'completed')")
            db.execute("INSERT INTO combined_ranking_items (job_id,rank,source,message_id,ticker,direction,entry,target,"
                       "stop,author,url,thesis,created_at,score,rationale) VALUES ('j',1,'x','1','ANT','long','100','110',"
                       "'95','@pro','https://x.com/pro/status/1','t','2026-12-01T13:00:00Z',80,'r')")
            days = pd.bdate_range(end=today, periods=25).strftime("%Y-%m-%d")
            db.executemany("INSERT INTO price_bars VALUES (?,?,?,?,?,?,?)",
                           [("ANT", d, 99.5, 100, 99, 99.5, 1e6) for d in days])
            catalysts.ensure_schema(db)
            soon = (pd.Timestamp(today) + pd.offsets.BDay(3)).strftime("%Y-%m-%d")
            db.execute("INSERT INTO catalyst_events VALUES (?,?,?,?)", (soon, "ANT", "index_add", "Ant Holdings"))
            db.commit()
        dashboard.load.clear()
        with patch.dict(os.environ, {"DB_PATH": str(path)}), patch.object(safety, "hype_tickers", return_value={}):
            at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "trade_ideas/pages/edge/setups_page.py"),
                                   default_timeout=60).run()
        self.assertEqual(len(at.exception), 0, at.exception)
        self.assertIn("catalyst in the hold", at.dataframe[0].value["why"].iloc[0])  # folded into the verdict
        self.assertTrue(any("Inside the planned hold: joins the S&P 500" in m.value for m in at.markdown))
        with patch.dict(os.environ, {"DB_PATH": str(path)}), patch.object(safety, "hype_tickers", return_value={}):
            at.checkbox(key="setups_each_warning").check().run()
        cell = at.dataframe[0].value["catalysts"].iloc[0]
        self.assertTrue(cell.startswith("joins the S&P 500"), cell)
        self.assertTrue(any("aren't saved yet" in c.value for c in at.caption))  # nothing was fetched


if __name__ == "__main__":
    unittest.main()
