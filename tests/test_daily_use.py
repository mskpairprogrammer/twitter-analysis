"""Daily-use changes: your trades on the Market brief and in alerts, decided setups hidden, takes that wait for
their fill, moved stops, auto picks that close themselves, a compact Setups table, screener ratings (Schwab's
Morningstar and TradingView's), TradingView chart links, and the screenshot / style model in the app."""

import contextlib
import os
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from trade_ideas.combined import alerts
from trade_ideas.combined import combined_rankings
from trade_ideas.combined import refresh_all
from trade_ideas.core import local_prefs
from trade_ideas.core import market_data
from trade_ideas.core import medallion
from trade_ideas.core import morningstar
from trade_ideas.core import tradingview
from trade_ideas.edge import edge_store
from trade_ideas.edge import journal_watch
from trade_ideas.edge import risk
from trade_ideas.edge import style_model
from trade_ideas.stocktwits import stocktwits_store

ROOT = Path(__file__).resolve().parents[1]


def daily(symbol, lows, highs, start="2026-12-01", closes=None, opens=None):
    days = pd.bdate_range(start, periods=len(lows)).strftime("%Y-%m-%d")
    closes = closes or [(lo + hi) / 2 for lo, hi in zip(lows, highs)]
    return pd.DataFrame({"symbol": symbol, "bar_date": days, "open": opens or closes, "high": highs, "low": lows,
                         "close": closes, "volume": 1_000_000})


class TempDb(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.dir = Path(directory.name)
        self.path = self.dir / "daily.db"
        with contextlib.closing(medallion.connect(self.path)) as db:
            medallion.init_schema(db)
            stocktwits_store.ensure_schema(db)
            combined_rankings.ensure_schema(db)
            market_data.ensure_schema(db)
            edge_store.ensure_schema(db)

    def add_bars(self, frame):
        with contextlib.closing(medallion.connect(self.path)) as db:
            db.executemany("INSERT OR REPLACE INTO price_bars VALUES (?,?,?,?,?,?,?)",
                           frame[market_data.BAR_COLUMNS].itertuples(index=False, name=None))
            db.commit()

    def created(self, trade_id, at):
        with contextlib.closing(medallion.connect(self.path)) as db:
            db.execute("UPDATE trade_journal SET created_at=? WHERE id=?", (at, trade_id))
            db.commit()


class MovedStopTests(TempDb):
    def test_a_trailed_stop_counts_from_the_day_it_moved_and_r_keeps_the_first_stop(self):
        trade = edge_store.add_trade(self.path, ticker="NVDA", side="long", entry=100, target=130, stop=90,
                                     status="open")
        self.created(trade, "2026-11-30T12:00:00Z")
        # Fills on day 1 (low 99), dips to 96 on day 2, then climbs; the stop moves up to 98 on Dec 4.
        bars = daily("NVDA", [99, 96, 101, 104, 106], [101, 100, 105, 108, 110])
        edge_store.update_trade(self.path, trade, stop=98, now="2026-12-04T03:00:00Z")
        entry = edge_store.journal(self.path).iloc[0]
        self.assertEqual(entry["initial_stop"], 90)
        self.assertEqual(entry["stop"], 98)
        result = edge_store.replay_entry(bars, entry)
        self.assertEqual(result.outcome, "Open")  # the dip to 96 came before the move, so 98 doesn't count there
        evaluated = edge_store.evaluate_journal(edge_store.journal(self.path), bars,
                                                {"NVDA": {"price": 110.0}})
        self.assertAlmostEqual(evaluated["r_multiple"].iloc[0], 1.0)  # +10% on a 10% first-stop risk

    def test_the_moved_stop_ends_the_trade_after_the_move(self):
        trade = edge_store.add_trade(self.path, ticker="NVDA", side="long", entry=100, target=130, stop=90,
                                     status="open")
        self.created(trade, "2026-11-30T12:00:00Z")
        bars = daily("NVDA", [99, 101, 104, 97, 106], [101, 105, 108, 105, 110])
        edge_store.update_trade(self.path, trade, stop=98, now="2026-12-03T03:00:00Z")
        result = edge_store.replay_entry(bars, edge_store.journal(self.path).iloc[0])
        self.assertEqual((result.outcome, result.exit_px), ("Stopped out", 98))

    def test_a_target_on_the_wrong_side_is_refused(self):
        trade = edge_store.add_trade(self.path, ticker="NVDA", side="long", entry=100, target=130, stop=90)
        with self.assertRaisesRegex(ValueError, "target must be beyond entry"):
            edge_store.update_trade(self.path, trade, target=95)


class SettleTests(TempDb):
    def test_a_take_on_a_waiting_setup_waits_for_its_fill_then_opens(self):
        risk.log_decision(self.path, decision="take", ticker="MU", side="long", entry=100, target=120, stop=95,
                          shares=50, checks=[], state="Waiting")
        entry = edge_store.journal(self.path).iloc[0]
        self.assertEqual(entry["status"], "watching")
        self.assertTrue(entry["notes"].startswith(edge_store.TAKEN_WAITING))
        self.assertEqual(risk.exposure(edge_store.journal(self.path), pd.DataFrame())["risk_dollars"], 0)
        self.created(int(entry["id"]), "2026-11-30T12:00:00Z")
        bars = daily("MU", [103, 101, 99.5], [106, 104, 102])
        evaluated, changes = edge_store.settle(self.path, bars, {"MU": {"price": 101.0}})
        self.assertEqual(evaluated["status"].iloc[0], "open")
        self.assertIn("filled at 100", changes[0])

    def test_a_take_at_entry_opens_at_once(self):
        risk.log_decision(self.path, decision="take", ticker="MU", side="long", entry=100, target=120, stop=95,
                          shares=50, checks=[], state="At entry")
        self.assertEqual(edge_store.journal(self.path)["status"].iloc[0], "open")

    def test_taking_an_auto_pick_before_its_entry_makes_it_yours(self):
        edge_store.add_trade(self.path, ticker="MU", side="long", entry=100, target=120, stop=95,
                             url="https://x.com/a/status/1", notes="auto: Gemini rank 1")
        risk.log_decision(self.path, decision="take", ticker="MU", side="long", entry=100, target=120, stop=95,
                          shares=50, checks=[], url="https://x.com/a/status/1", state="Waiting")
        entries = edge_store.journal(self.path)
        self.assertEqual(len(entries), 1)
        self.assertTrue(entries["notes"].iloc[0].startswith(edge_store.TAKEN_WAITING))

    def test_auto_picks_close_by_themselves_and_your_own_trades_never_do(self):
        stopped = edge_store.add_trade(self.path, ticker="AAA", side="long", entry=100, target=120, stop=95,
                                       notes="auto: Gemini rank 1")
        never = edge_store.add_trade(self.path, ticker="BBB", side="long", entry=50, target=60, stop=45,
                                     notes="auto: Gemini rank 2")
        mine = edge_store.add_trade(self.path, ticker="CCC", side="long", entry=100, target=120, stop=95)
        for trade in (stopped, never, mine):
            self.created(trade, "2026-11-30T12:00:00Z")
        bars = pd.concat([daily("AAA", [99, 94], [101, 99]), daily("BBB", [55, 56, 57, 58], [57, 58, 59, 60]),
                          daily("CCC", [99, 94], [101, 99])])
        evaluated, changes = edge_store.settle(self.path, bars, {}, fill_within=3, hold_for=10)
        status = dict(zip(evaluated["ticker"], evaluated["status"]))
        self.assertEqual(status, {"AAA": "closed", "BBB": "closed", "CCC": "watching"})
        self.assertEqual(len(changes), 2)
        closed = evaluated.set_index("ticker")
        self.assertEqual(closed.loc["AAA", "exit_price"], 95)
        self.assertIn("never reached its entry", closed.loc["BBB", "notes"])


class AttentionAndAlertTests(TempDb):
    def seed(self):
        mine = edge_store.add_trade(self.path, ticker="NVDA", side="long", entry=100, target=130, stop=95,
                                    status="open", shares=10)
        auto = edge_store.add_trade(self.path, ticker="AMD", side="long", entry=100, target=130, stop=95,
                                    notes="auto: Gemini rank 1")
        for trade in (mine, auto):
            self.created(trade, "2026-11-30T12:00:00Z")
        # Both fill and then hit their stops; the auto pick closes itself instead of alerting.
        self.add_bars(pd.concat([daily("NVDA", [99, 94], [101, 99]), daily("AMD", [99, 94], [101, 99])]))

    def test_check_lists_your_trades_and_settles_auto_picks(self):
        self.seed()
        watch = journal_watch.check(self.path)
        self.assertEqual([(i.ticker, i.kind, i.exit_px) for i in watch.items], [("NVDA", "stop", 95.0)])
        self.assertIn("AMD", " ".join(watch.changes))

    def test_trade_alerts_go_out_once_per_trade_and_kind(self):
        self.seed()
        sent = []
        channels = {"email": lambda title, body: sent.append((title, body)) or True}
        first = alerts.send_trades(self.path, channels=channels)
        self.assertEqual(len(first), 1)
        self.assertIn("NVDA long (entry 100): Stopped out", first[0])
        self.assertIn("NVDA stop hit", sent[0][0])
        self.assertEqual(alerts.send_trades(self.path, channels=channels), [])

    def test_nothing_is_recorded_when_no_channel_delivered(self):
        self.seed()
        self.assertEqual(alerts.send_trades(self.path, channels={"email": lambda *_a: False}), [])
        self.assertEqual(len(alerts.send_trades(self.path, channels={"email": lambda *_a: True})), 1)


class DecidedTests(TempDb):
    def test_recent_decisions_are_found_by_ticker_and_side(self):
        risk.log_decision(self.path, decision="pass", ticker="MU", side="long", entry=100, target=None, stop=None,
                          shares=None, checks=[])
        found = risk.decided(self.path)
        self.assertIn(("MU", "long"), found)
        self.assertTrue(found[("MU", "long")].startswith("⛔ passed"))
        self.assertNotIn(("MU", "short"), found)
        later = datetime.now(timezone.utc).replace(year=datetime.now(timezone.utc).year + 1).isoformat()
        self.assertEqual(risk.decided(self.path, now=later), {})

    def test_compact_columns_and_where_warnings_and_decided_go(self):
        from trade_ideas.pages.edge import setups_page

        compact = setups_page.table_columns(False, [])
        self.assertLess(len(compact), 20)
        self.assertIn("chart", compact)
        self.assertNotIn("lookalikes", compact)
        self.assertIn("lookalikes", setups_page.table_columns(True, []))
        with_warn = setups_page.table_columns(False, ["catalysts"], decided=True)
        self.assertEqual(with_warn[with_warn.index("state") + 1], "catalysts")
        self.assertEqual(with_warn[with_warn.index("verdict") + 1], "decided")


SCHWAB = """Stock Screener Results
Exported 12/20/2026
Symbol,Company Name,Last,Morningstar Rating,Morningstar Economic Moat,Morningstar Fair Value
NVDA,NVIDIA Corp,120.00,4 stars,Wide,$140.00
MU,Micron,95.10,★★★,Narrow,--
"BRK.B",Berkshire,450,5,Wide,500
"""

TRADINGVIEW = """Symbol,Description,Price,Technical Rating,Analyst Rating
NASDAQ:NVDA,NVIDIA,120,Buy,Strong Buy
NASDAQ:AMD,AMD,150,-0.62,Neutral
"""


class RatingsTests(TempDb):
    def test_a_schwab_export_reads_stars_moat_and_fair_value(self):
        frame = morningstar.parse(SCHWAB)
        rows = frame.set_index("symbol")
        self.assertEqual(rows.loc["NVDA", "rating"], 4)
        self.assertEqual(rows.loc["MU", "rating"], 3)
        self.assertEqual(rows.loc["BRK-B", "rating"], 5)
        self.assertEqual(rows.loc["NVDA", "fair_value"], 140.0)
        self.assertEqual(rows.loc["NVDA", "moat"], "Wide")

    def test_a_tradingview_export_merges_without_wiping_morningstar(self):
        morningstar.save(self.path, morningstar.parse(SCHWAB))
        morningstar.save(self.path, morningstar.parse(TRADINGVIEW))
        rated = morningstar.ratings(self.path)
        self.assertEqual(rated["NVDA"]["rating"], 4)
        self.assertEqual(rated["NVDA"]["tv_technical"], "Buy")
        self.assertEqual(rated["NVDA"]["tv_analyst"], "Strong buy")
        self.assertEqual(rated["AMD"]["tv_technical"], "Strong sell")
        self.assertEqual(morningstar.label(rated["NVDA"], 120.0), "★★★★ · Wide moat · fair value 140.00 (14% below)")
        self.assertEqual(morningstar.tv_label(rated["NVDA"]), "Technical: Buy · Analysts: Strong buy")

    def test_a_file_without_a_rating_column_says_what_to_add(self):
        with self.assertRaisesRegex(ValueError, "no rating column"):
            morningstar.parse("Symbol,Last\nNVDA,1\n")
        with self.assertRaisesRegex(ValueError, "no Symbol column"):
            morningstar.parse("a,b\n1,2\n")

    def test_remembered_files_are_read_again_only_when_they_change(self):
        schwab, view = self.dir / "schwab.csv", self.dir / "tv.csv"
        schwab.write_text(SCHWAB, encoding="utf-8")
        view.write_text(TRADINGVIEW, encoding="utf-8")
        self.assertEqual(morningstar.remember(self.path, f"{schwab}; {view}"), 5)
        self.assertIsNone(morningstar.refresh_if_changed(self.path))
        view.write_text(TRADINGVIEW.replace("Strong Buy", "Sell"), encoding="utf-8")
        os.utime(view, (view.stat().st_atime, view.stat().st_mtime + 10))
        self.assertEqual(morningstar.refresh_if_changed(self.path), 2)
        self.assertEqual(morningstar.ratings(self.path)["NVDA"]["tv_analyst"], "Sell")


class TradingViewTests(unittest.TestCase):
    def test_chart_links(self):
        self.assertEqual(tradingview.chart_url("nvda"), "https://www.tradingview.com/chart/?symbol=NVDA")
        self.assertEqual(tradingview.chart_url("BRK-B"), "https://www.tradingview.com/chart/?symbol=BRK.B")
        self.assertEqual(tradingview.chart_url("^VIX"), "https://www.tradingview.com/chart/?symbol=CBOE%3AVIX")
        self.assertIsNone(tradingview.chart_url("not a ticker"))
        self.assertEqual(tradingview.md_link(None), "")


class StyleInAppTests(TempDb):
    def test_no_folder_means_skipped_everywhere(self):
        self.assertIsNone(style_model.saved_folder(self.path))
        self.assertFalse(style_model.due(self.path))
        with self.assertRaises(style_model.NoFolder):
            style_model.refresh(self.path)
        with self.assertRaisesRegex(refresh_all.Skipped, "no screenshot folder"):
            refresh_all.style(self.path, lambda _m: None)
        self.assertEqual(style_model.job(self.path, {}, lambda _m: None)[0], "warning")

    def test_a_saved_folder_reads_new_screenshots_then_retrains(self):
        folder = self.dir / "shots"
        folder.mkdir()
        (folder / "2026-12-18_10-00-00_NVDA_bookmap.png").write_bytes(b"x")
        local_prefs.put(self.path, local_prefs.SCREENSHOT_FOLDER, str(folder))
        self.assertTrue(style_model.due(self.path))
        with patch("trade_ideas.edge.screenshot_study.read", return_value={"ok": 1, "failed": 0, "left": 0}) as read, \
                patch.object(style_model, "download", return_value={"fetched": 0}), \
                patch.object(style_model, "train", side_effect=ValueError("not enough screenshot days")):
            text = style_model.refresh(self.path, limit=5)
        self.assertEqual(read.call_args.kwargs["limit"], 5)
        self.assertIn("1 screenshots read", text)
        self.assertIn("not retrained: not enough screenshot days", text)


class PageTests(TempDb):
    def seed_ranking(self):
        with contextlib.closing(medallion.connect(self.path)) as db:
            db.execute("INSERT INTO combined_ranking_jobs (job_id,created_at,model,x_count,st_count,status) "
                       "VALUES ('j','2026-12-19T15:00:00+00:00','m',1,0,'completed')")
            db.execute("INSERT INTO combined_ranking_items (job_id,rank,source,message_id,ticker,direction,entry,"
                       "target,stop,author,url,thesis,created_at,score,rationale) VALUES ('j',1,'x','1','ANT','long',"
                       "'100','120','95','@pro','https://x.com/pro/status/1','t','2026-12-19T13:00:00Z',80,'r')")
            db.commit()

    def app(self, page):
        from streamlit.testing.v1 import AppTest

        return AppTest.from_file(str(ROOT / page), default_timeout=60)

    def test_brief_shows_your_trades_first(self):
        trade = edge_store.add_trade(self.path, ticker="NVDA", side="long", entry=100, target=130, stop=95,
                                     status="open", shares=10)
        self.created(trade, "2026-11-30T12:00:00Z")
        self.add_bars(daily("NVDA", [99, 94], [101, 99]))
        with patch.dict(os.environ, {"DB_PATH": str(self.path)}):
            at = self.app("trade_ideas/pages/combined/brief_page.py").run()
        self.assertEqual(len(at.exception), 0, at.exception)
        self.assertEqual(at.subheader[0].value, "📋 Today")
        self.assertTrue(any(m.value.startswith("**💼 Your trades** · 1 open") for m in at.markdown))
        self.assertTrue(any("NVDA long (entry 100): Stopped out" in e.value and "tradingview.com" in e.value
                            for e in at.error))

    def test_journal_closes_a_stopped_trade_with_one_click_and_moves_a_stop(self):
        trade = edge_store.add_trade(self.path, ticker="NVDA", side="long", entry=100, target=130, stop=95,
                                     status="open", shares=10)
        self.created(trade, "2026-11-30T12:00:00Z")
        self.add_bars(daily("NVDA", [99, 94], [101, 99]))
        with patch.dict(os.environ, {"DB_PATH": str(self.path)}):
            at = self.app("trade_ideas/pages/edge/journal_page.py").run()
            self.assertEqual(len(at.exception), 0, at.exception)
            self.assertIn("chart", at.dataframe[0].value.columns)
            at.button(key=f"journal_close_{trade}").click().run()
            self.assertEqual(len(at.exception), 0, at.exception)
        row = edge_store.journal(self.path).iloc[0]
        self.assertEqual((row["status"], row["exit_price"]), ("closed", 95))

    def test_setups_hides_a_decided_setup_and_today_plan_moves_on(self):
        from trade_ideas.pages.edge import setups_page

        self.seed_ranking()
        self.add_bars(daily("ANT", [97, 98, 99], [101, 102, 103], start="2026-12-15"))
        risk.log_decision(self.path, decision="pass", ticker="ANT", side="long", entry=100, target=120, stop=95,
                          shares=None, checks=[])
        best, empty = setups_page.top_setups(self.path)
        self.assertTrue(best.empty)
        with patch.dict(os.environ, {"DB_PATH": str(self.path)}):
            at = self.app("trade_ideas/pages/edge/setups_page.py").run()
            self.assertEqual(len(at.exception), 0, at.exception)
            self.assertTrue(at.dataframe[0].value.empty)
            self.assertTrue(any("1 you already took or passed are hidden" in c.value for c in at.caption))
            at.checkbox(key="setups_hide_decided").uncheck().run()
            table = at.dataframe[0].value
            self.assertTrue(table["decided"].iloc[0].startswith("⛔ passed"))


if __name__ == "__main__":
    unittest.main()
