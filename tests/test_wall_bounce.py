"""The wall bounce check (edge/wall_bounce.py): the long at a held low on 5-minute bars, its replay, the Setups
column and the once-a-day alert."""

from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

import pandas as pd

from trade_ideas.edge import wall_bounce as wb

DAY = "2026-12-22"  # a Tuesday; New York is UTC-5 in December


def _bar(minute: int, o: float, h: float, l: float, c: float, v: float, day: str = DAY) -> dict:
    """A 5-minute bar `minute` minutes after 09:30 New York on `day`."""
    ts = pd.Timestamp(f"{day} 09:30", tz=wb.NY) + pd.Timedelta(minutes=minute)
    return {"symbol": "ANT", "ts": ts.tz_convert("UTC").strftime("%Y-%m-%dT%H:%M+00:00"),
            "open": o, "high": h, "low": l, "close": c, "volume": v}


def _session(lift: bool = True, day: str = DAY, print_at: int | None = None) -> pd.DataFrame:
    """09:30-13:00 a steady slide from 146 to 135.5 on heavy then lighter volume; 13:00 the low at 135.1 on light
    volume; then (with `lift`) a climb to 137.4."""
    rows, minute, price = [], 0, 146.0
    while minute < 210:  # 09:30-13:00: 42 bars
        step = 10.5 / 42  # ends at 135.5, above the 13:00 low
        volume = 3_000_000 if minute < 90 else 2_000_000
        rows.append(_bar(minute, price, price + 0.1, price - step - 0.05, price - step, volume, day))
        price -= step
        minute += 5
    rows.append(_bar(minute, 135.2, 135.3, 135.1, 135.2, 600_000, day))  # 13:00 the low
    minute += 5
    rows.append(_bar(minute, 135.2, 135.6, 135.2, 135.5, 600_000, day))
    minute += 5
    climb = [135.9, 136.4, 136.9, 137.4] if lift else [135.4, 135.5, 135.3, 135.5]
    for close in climb:
        rows.append(_bar(minute, close - 0.4, close + 0.05, close - 0.45, close, 700_000, day))
        minute += 5
    frame = pd.DataFrame(rows)
    if print_at is not None:
        frame.loc[print_at, "volume"] = 300_000_000  # a late block print 100x its neighbours
    return frame


def _history() -> pd.DataFrame:
    """Five earlier sessions ranging 136-150, so 143 is a busy price above the bounce."""
    rows = []
    for day in ("2026-12-15", "2026-12-16", "2026-12-17", "2026-12-18", "2026-12-21"):
        for i in range(78):
            mid = 143 + (2 if i % 3 == 0 else 0) - (6 if i % 11 == 0 else 0)
            rows.append(_bar(i * 5, mid, mid + 0.3, mid - 0.3, mid, 1_000_000, day))
    return pd.DataFrame(rows)


def _daily() -> pd.DataFrame:
    days = pd.bdate_range("2026-11-20", "2026-12-21")
    return pd.DataFrame({"symbol": "ANT", "bar_date": days.strftime("%Y-%m-%d"), "open": 140.0, "high": 146.0,
                         "low": 134.0, "close": 140.0, "volume": 1e8})  # ATR 12


CFG = {"min_session_bars": 12}


class CheckTests(unittest.TestCase):
    def test_sell_off_held_low_and_lift_pass_with_a_plan_under_the_wall(self):
        bars = pd.concat([_history(), _session()])
        found = wb.check(bars, _daily(), cfg=CFG, today=DAY)
        self.assertEqual(found.verdict, "pass", found.missing)
        self.assertEqual(found.wall, 135.0)  # 135.1 snapped to the round number
        self.assertLess(found.fade, 0.6)
        self.assertEqual(found.stop, round(135.0 - 1.2, 2))  # 0.1 ATR under the wall
        self.assertGreater(found.target, found.entry)
        self.assertGreaterEqual(found.rr, 1.5)
        self.assertIn("✅ Pass: wall 135 (1 test)", found.text)
        self.assertIn("check delta in Bookmap", found.text)

    def test_held_low_without_the_lift_is_a_watch(self):
        found = wb.check(pd.concat([_history(), _session(lift=False)]), _daily(), cfg=CFG, today=DAY)
        self.assertEqual(found.verdict, "partial")
        self.assertIn("waiting for the lift off the wall", found.missing)
        self.assertTrue(found.text.startswith("🟡 Watch: wall 135"))

    def test_no_sell_off_fails(self):
        flat = pd.DataFrame([_bar(i * 5, 140, 140.2, 139.8, 140, 1e6) for i in range(30)])
        found = wb.check(flat, _daily(), cfg=CFG, today=DAY)
        self.assertEqual(found.verdict, "fail")
        self.assertIn("no sell-off into it", found.missing)

    def test_yesterdays_bars_never_pass_today(self):
        found = wb.check(_session(day="2026-12-21"), _daily(), cfg=CFG, today=DAY)
        self.assertEqual(found.verdict, "n/a")
        self.assertIn("no bars today", found.text)

    def test_a_block_print_cannot_undo_the_volume_dry_up(self):
        bars = _session(print_at=42)  # the low bar itself carries a 300M print
        found = wb.check(pd.concat([_history(), bars]), _daily(), cfg=CFG, today=DAY)
        self.assertEqual(found.verdict, "pass", found.missing)
        uncapped = wb.check(pd.concat([_history(), bars]), _daily(), cfg={**CFG, "volume_cap": 1e9}, today=DAY)
        self.assertEqual(uncapped.verdict, "pass")  # the hour's median bar ignores the print even without the cap

    def test_replay_enters_after_the_first_pass_and_walks_to_an_exit(self):
        bars = pd.concat([_history(), _session()])
        results = wb.replay(bars, _daily(), CFG)
        self.assertEqual(len(results), 1)  # one pass; the session ends before a second trade could start
        row = results.iloc[0]
        self.assertEqual((row["symbol"], row["day"], row["wall"]), ("ANT", DAY, 135.0))
        self.assertIn(row["reason"], ("close", "target", "stop"))
        self.assertIn("1 passes", wb.summary(results))


def _retest_session() -> pd.DataFrame:
    """`_session` up to the lift to 137.4, then a pullback to a 135.6 higher low and a second lift past 136.6."""
    frame = _session()
    rows, minute, close = [], 270, 137.4  # 14:00 on
    for close in [136.8, 136.2, 135.8]:  # the pullback
        rows.append(_bar(minute, close + 0.4, close + 0.45, close - 0.05, close, 700_000))
        minute += 5
    rows.append(_bar(minute, 135.8, 136.0, 135.6, 135.9, 700_000))  # the higher low, 0.44% above 135
    minute += 5
    rows.append(_bar(minute, 135.9, 136.7, 135.9, 136.6, 700_000))  # lifts 1.0 off it, above that bar's high
    return pd.concat([frame, pd.DataFrame(rows)], ignore_index=True)


class RetestTests(unittest.TestCase):
    def test_a_higher_low_retest_of_the_wall_passes_with_the_stop_still_under_the_wall(self):
        cfg = {**CFG, "trigger_hours": 1}  # the first low (13:00) is old by 14:00: only the retest can trigger
        found = wb.check(pd.concat([_history(), _retest_session()]), _daily(), cfg=cfg, today=DAY)
        self.assertEqual(found.verdict, "pass", found.missing)
        self.assertEqual((found.wall, found.retest, found.stop), (135.0, 135.6, round(135.0 - 1.2, 2)))
        self.assertIn("higher low 135.6", found.text)
        self.assertIn("a higher low at 135.6 and price lifting again", wb.message("ANT", found))

    def test_a_retest_that_breaks_the_wall_or_has_not_lifted_does_not_pass(self):
        cfg = {**CFG, "trigger_hours": 1}
        waiting = _retest_session().iloc[:-1]  # still sitting on the higher low
        found = wb.check(pd.concat([_history(), waiting]), _daily(), cfg=cfg, today=DAY)
        self.assertEqual(found.verdict, "partial")
        self.assertIn("the low is old, no higher-low retest", found.missing)

    def test_stray_zero_volume_snapshots_are_dropped_but_the_live_one_stays(self):
        bars = _session()
        odd = dict(_bar(0, 1, 1, 1, 1, 0), ts=pd.Timestamp(f"{DAY} 10:14", tz=wb.NY).tz_convert("UTC")
                   .strftime("%Y-%m-%dT%H:%M+00:00"))
        live = dict(_bar(0, 137.5, 137.5, 137.5, 137.5, 0), ts=pd.Timestamp(f"{DAY} 13:41", tz=wb.NY)
                    .tz_convert("UTC").strftime("%Y-%m-%dT%H:%M+00:00"))
        kept = wb.with_session(pd.concat([bars, pd.DataFrame([odd, live])]))
        self.assertEqual(len(kept), len(bars) + 1)
        self.assertEqual(kept["close"].iloc[-1], 137.5)


class SetupsTests(unittest.TestCase):
    def test_the_compact_table_gains_the_column_only_when_filtering_on_it(self):
        from trade_ideas.pages.edge import setups_page

        self.assertNotIn("wall_bounce", setups_page.table_columns(False, []))
        self.assertLess(len(setups_page.table_columns(False, [])), 20)
        compact = setups_page.table_columns(False, [], wall=True)
        self.assertEqual(compact[compact.index("pullback") + 1], "wall_bounce")
        self.assertIn("wall_bounce", setups_page.table_columns(True, []))
        self.assertEqual(setups_page.table_columns(True, [], wall=True).count("wall_bounce"), 1)


class ZeroEntryTests(unittest.TestCase):
    def test_an_entry_of_zero_is_no_entry_not_a_crash(self):
        from trade_ideas.edge import setups

        self.assertEqual(setups.evaluate("long", "0", "150", "130", 140.0).state, "No entry")


class AlertTests(unittest.TestCase):
    def _found(self) -> wb.Check:
        return wb.check(pd.concat([_history(), _session()]), _daily(), cfg=CFG, today=DAY)

    def test_once_a_day_per_ticker_and_retried_when_nothing_went_out(self):
        from trade_ideas.combined import alerts

        found = self._found()
        sent: list = []
        moment = datetime(2026, 12, 22, 18, 30, tzinfo=timezone.utc)  # 13:30 New York
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(alerts.settings, "alerts", return_value={"enabled": True}):
            path = Path(tmp) / "app.db"
            hits = lambda _p, _m: [("ANT", found)]  # noqa: E731
            failed = alerts.send_wall(path, channels={"email": lambda t, b: False}, now=moment, matches=hits)
            first = alerts.send_wall(path, channels={"email": lambda t, b: sent.append((t, b)) or True},
                                     now=moment, matches=hits)
            again = alerts.send_wall(path, channels={"email": lambda t, b: sent.append((t, b)) or True},
                                     now=moment, matches=hits)
        self.assertEqual(failed, [])
        self.assertEqual(len(first), 1)
        self.assertEqual(again, [])
        self.assertEqual(sent[0][0], "Wall bounce: ANT")
        self.assertIn("ANT wall bounce: 135 held", first[0])
        self.assertIn(f"stop {found.stop:g}", first[0])
        self.assertIn("Bookmap", first[0])

    def test_nothing_is_scanned_outside_the_session_window_or_on_a_weekend(self):
        from trade_ideas.combined import alerts

        called: list = []
        look = lambda p, m: called.append(m) or []  # noqa: E731
        with mock.patch.object(alerts.settings, "alerts", return_value={"enabled": True}):
            early = alerts.send_wall(Path("unused.db"), channels={}, matches=look,
                                     now=datetime(2026, 12, 22, 14, 0, tzinfo=timezone.utc))  # 09:00 New York
            saturday = alerts.send_wall(Path("unused.db"), channels={}, matches=look,
                                        now=datetime(2026, 12, 26, 18, 0, tzinfo=timezone.utc))
        self.assertEqual((early, saturday, called), ([], [], []))

    def test_live_skips_stale_bars_and_yesterday(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "app.db"
            from trade_ideas.core import market_data, medallion
            from contextlib import closing

            bars = pd.concat([_history(), _session()])
            with closing(medallion.connect(path)) as db:
                market_data.ensure_schema(db)
                db.executemany("INSERT INTO price_bars_intraday (symbol,ts,open,high,low,close,volume) "
                               "VALUES (?,?,?,?,?,?,?)", bars[market_data.INTRADAY_COLUMNS].values.tolist())
                db.commit()
            newest = pd.Timestamp(bars["ts"].max())
            with mock.patch.object(wb, "config", return_value=wb.config(CFG)):
                fresh = wb.live(path, now=newest + pd.Timedelta(minutes=10), symbols=["ANT"])
                stale = wb.live(path, now=newest + pd.Timedelta(minutes=90), symbols=["ANT"])
                tomorrow = wb.live(path, now=newest + pd.Timedelta(days=1), symbols=["ANT"])
        self.assertEqual([s for s, _ in fresh], ["ANT"])
        self.assertEqual((stale, tomorrow), ([], []))

    def test_the_alert_downloads_fresh_bars_before_it_scans(self):
        from trade_ideas.combined import alerts

        with mock.patch.object(alerts.settings, "alerts", return_value={"enabled": True}), \
                mock.patch.object(wb, "universe", return_value=["ANT"]), \
                mock.patch("trade_ideas.core.market_data.refresh_intraday") as refresh, \
                mock.patch("trade_ideas.core.market_data.load_intraday", return_value=pd.DataFrame()):
            sent = alerts.send_wall(Path("unused.db"), channels={},
                                    now=datetime(2026, 12, 22, 18, 30, tzinfo=timezone.utc))
        self.assertEqual(sent, [])
        self.assertEqual(refresh.call_args.args[1], ["ANT"])



if __name__ == "__main__":
    unittest.main()
