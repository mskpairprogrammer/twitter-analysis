import asyncio
import json
import tempfile
import time
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch
from zoneinfo import ZoneInfo

from trade_ideas.core import schwab_stream
from trade_ideas.edge import book_flow, wall_bounce

NY = ZoneInfo("America/New_York")
CFG = book_flow.config({"wall_mult": 3.0, "min_wall_shares": 5000, "walls_per_side": 3})
INFO = {"streamerSocketUrl": "wss://example", "schwabClientCustomerId": "c", "schwabClientCorrelId": "r",
        "schwabClientChannel": "N9", "schwabClientFunctionId": "APIAPP"}


def ms(day: str, clock: str) -> int:
    hour, minute = (int(x) for x in clock.split(":"))
    moment = datetime.strptime(day, "%Y-%m-%d").replace(hour=hour, minute=minute, tzinfo=NY)
    return int(moment.timestamp() * 1000)


def utc_minute(day: str, clock: str) -> str:
    return book_flow._minute(ms(day, clock))


class TapeTests(unittest.TestCase):
    def setUp(self):
        self.tape = book_flow.Tape()
        self.tape.update({"key": "ANT", "1": 135.0, "2": 135.1, "3": 135.05, "8": 1000}, 0)  # first snapshot

    def test_first_snapshot_counts_nothing(self):
        self.assertEqual(self.tape.state["ANT"]["volume"], 1000)

    def test_trade_at_the_ask_is_a_buy_at_the_bid_a_sell(self):
        buy = self.tape.update({"key": "ANT", "3": 135.1, "8": 1300, "35": ms("2026-12-22", "13:00")}, 0)
        self.assertEqual(buy[3:], (300, 0.0))
        sell = self.tape.update({"key": "ANT", "3": 135.0, "8": 1500}, 0)
        self.assertEqual(sell[3:], (0.0, 200))

    def test_the_quote_before_the_update_decides(self):
        # the bid and ask jump up in the same update as a trade at the old ask: still a buy
        found = self.tape.update({"key": "ANT", "1": 135.1, "2": 135.2, "3": 135.1, "8": 1100}, 0)
        self.assertEqual(found[3:], (100, 0.0))

    def test_midpoint_uses_the_tick(self):
        self.tape.update({"key": "ANT", "3": 135.0, "8": 1100}, 0)  # a sell at the bid
        up = self.tape.update({"key": "ANT", "3": 135.05, "8": 1200}, 0)  # the mid, ticked up
        self.assertEqual(up[3:], (100, 0.0))

    def test_quote_only_update_and_volume_reset_count_nothing(self):
        self.assertIsNone(self.tape.update({"key": "ANT", "1": 134.9}, 0))
        self.assertIsNone(self.tape.update({"key": "ANT", "3": 135.0, "8": 10}, 0))


class WallTests(unittest.TestCase):
    def test_walls_stand_out_of_the_median(self):
        levels = [(135.4, 900), (135.3, 1200), (135.2, 1000), (135.1, 800), (135.0, 210000), (134.9, 4000)]
        self.assertEqual([(p, s) for p, s, _ in book_flow.walls(levels, CFG)], [(135.0, 210000)])

    def test_small_books_and_small_sizes_are_not_walls(self):
        self.assertEqual(book_flow.walls([(1.0, 10), (0.9, 9000)], CFG), [])
        self.assertEqual(book_flow.walls([(1.0, 10), (0.9, 10), (0.8, 4000)], CFG), [])  # under min shares


class TempDb(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.path = Path(self.folder.name) / "t.db"

    def tearDown(self):
        self.folder.cleanup()


def book_row(symbol, bids):
    return {"key": symbol, "2": [{"0": p, "1": s} for p, s in bids], "3": [{"0": 140, "1": 100}]}


class CollectorTests(TempDb):
    def test_minutes_and_walls_are_saved_when_the_minute_turns(self):
        clock = [ms("2026-12-22", "13:00") / 1000 + 5]
        c = book_flow.Collector(self.path, CFG, clock=lambda: clock[0])
        c.on_data("LEVELONE_EQUITIES", 0, [{"key": "ANT", "1": 135.0, "2": 135.1, "3": 135.05, "8": 1000}])
        c.on_data("LEVELONE_EQUITIES", 0, [{"key": "ANT", "3": 135.1, "8": 1300, "35": clock[0] * 1000}])
        small = [(135.4, 900), (135.3, 1200), (135.2, 1000), (135.1, 800)]
        c.on_data("NASDAQ_BOOK", 0, [book_row("ANT", [*small, (135.0, 150000)])])
        c.on_data("NYSE_BOOK", 0, [book_row("ANT", [(135.0, 60000)])])  # added to the Nasdaq level
        c.tick()
        self.assertEqual(c.saved, 0)  # the minute isn't over
        clock[0] += 60
        c.tick()
        self.assertEqual(c.saved, 1)
        flow = book_flow.load_flow(self.path, "ANT", "2026-12-22")
        self.assertEqual(flow[["buy_vol", "sell_vol"]].values.tolist(), [[300, 0]])
        walls = book_flow.load_walls(self.path, "ANT", "2026-12-22")
        self.assertEqual(walls[["side", "price", "size"]].values.tolist(), [["bid", 135.0, 210000]])
        self.assertEqual(walls["minute"].iloc[0], utc_minute("2026-12-22", "13:00"))

    def test_a_restart_inside_a_minute_adds_to_it(self):
        minute = utc_minute("2026-12-22", "13:00")
        for buy in (100, 50):
            c = book_flow.Collector(self.path, CFG)
            c.minutes[("ANT", minute)] = [buy, 0.0, 135.0, 135.0, 135.0]
            c.flush()
        self.assertEqual(book_flow.load_flow(self.path, "ANT", "2026-12-22")["buy_vol"].tolist(), [150])


def seed(path, *, book=True, bid_live=True):
    c = book_flow.Collector(path, CFG)
    day = "2026-12-22"
    rows = [("12:58", 136.0, 0, 5000), ("12:59", 135.4, 0, 8000), ("13:00", 135.1, 2000, 3000),
            ("13:01", 135.6, 9000, 1000), ("13:02", 136.2, 6000, 1000)]
    for clock, price, buy, sell in rows:
        c.minutes[("ANT", utc_minute(day, clock))] = [buy, sell, price, price, price]
    c.flush()
    if book:
        import sqlite3
        from contextlib import closing

        with closing(sqlite3.connect(path)) as db, db:
            for clock in ("12:59", "13:00", "13:01", "13:02"):
                if clock == "13:02" and not bid_live:
                    db.execute("INSERT INTO book_walls VALUES (?,?,?,?,?,?)",
                               ("ANT", utc_minute(day, clock), "ask", 137.0, 50000, 9))
                    continue
                db.execute("INSERT INTO book_walls VALUES (?,?,?,?,?,?)",
                           ("ANT", utc_minute(day, clock), "bid", 135.0, 210000, 40))


class ConfirmTests(TempDb):
    def test_bid_at_the_wall_and_cvd_since_the_low(self):
        seed(self.path)
        found = book_flow.confirm(self.path, "ANT", "2026-12-22", 135.0, 0.34)
        self.assertEqual((found.low_at, found.cvd_since_low), ("13:00", 12000.0))
        self.assertEqual((found.bid_price, found.bid_size, found.bid_minutes, found.bid_live),
                         (135.0, 210000, 4, True))
        self.assertEqual(found.text, "Schwab: bid 210K at 135 for 4 min (still there), CVD +12K since the 13:00 low")

    def test_pulled_bid_and_no_book(self):
        seed(self.path, bid_live=False)
        self.assertIn("(gone now)", book_flow.confirm(self.path, "ANT", "2026-12-22", 135.0, 0.34).text)
        self.assertIn("no big bid at the wall", book_flow.confirm(self.path, "ANT", "2026-12-22", 130.0, 0.3).text)

    def test_flow_without_book_and_nothing_streamed(self):
        seed(self.path, book=False)
        self.assertTrue(book_flow.confirm(self.path, "ANT", "2026-12-22", 135.0, 0.34).text.endswith("(no book data)"))
        self.assertIsNone(book_flow.confirm(self.path, "NVDA", "2026-12-22", 135.0, 0.34))
        self.assertIsNone(book_flow.confirm(self.path, "ANT", "2026-12-21", 135.0, 0.34))

    def test_annotate_puts_it_in_the_check_text_and_the_alert(self):
        seed(self.path)
        passing = wall_bounce.Check("pass", wall=135.0, tests=1, fade=0.4, entry=137.12, stop=133.82,
                                    target=143.48, rr=1.9, drop_atr=0.8)
        failing = wall_bounce.Check("fail", wall=135.0)
        book_flow.annotate(self.path, [("ANT", passing), ("ANT", failing)], "2026-12-22")
        self.assertIn("Schwab: bid 210K at 135", passing.text)
        self.assertNotIn("check delta in Bookmap", passing.text)
        self.assertIn("Confirm in Bookmap.", wall_bounce.message("ANT", passing))
        self.assertEqual(failing.flow, "")
        bare = wall_bounce.Check("pass", wall=135.0, tests=1, fade=0.4, entry=1, stop=0.5, target=2, rr=2)
        self.assertIn("check delta in Bookmap", bare.text)  # nothing streamed: as before


class EnsureRunningTests(TempDb):
    signed = {"configured": True, "signed_in": True}

    def run_at(self, clock, day="2026-12-22", status=None, job="idle"):
        hour, minute = (int(x) for x in clock.split(":"))
        now = datetime.strptime(day, "%Y-%m-%d").replace(hour=hour, minute=minute, tzinfo=NY)
        calls = []
        with patch("trade_ideas.core.schwab_client.status", return_value=status or self.signed), \
                patch("trade_ideas.core.bg_jobs.status", return_value={"state": job}), \
                patch.object(book_flow, "config", return_value=book_flow.config({})):
            note = book_flow.ensure_running(self.path, now=now, start=lambda *a: calls.append(a) or "job1")
        return note, calls

    def test_starts_in_the_window_when_signed_in(self):
        note, calls = self.run_at("09:00")
        self.assertEqual(note, "book flow stream started")
        self.assertEqual(calls[0][1], "book_flow")

    def test_not_outside_the_window_on_weekends_signed_out_or_running(self):
        for kwargs in ({"clock": "06:30"}, {"clock": "16:00"}, {"clock": "10:00", "day": "2026-12-26"},
                       {"clock": "10:00", "status": {"configured": True, "signed_in": False}},
                       {"clock": "10:00", "job": "running"}):
            self.assertEqual(self.run_at(**kwargs), (None, []), kwargs)

    def test_job_needs_a_sign_in(self):
        with patch("trade_ideas.core.schwab_client.status", return_value={"configured": False, "signed_in": False}):
            kind, _ = book_flow.job(self.path, {}, print)
        self.assertEqual(kind, "warning")


class FakeSocket:
    def __init__(self, replies, drop_after=None):
        self.sent, self.replies, self.drop_after = [], list(replies), drop_after

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def send(self, text):
        self.sent.append(json.loads(text))

    async def recv(self):
        await asyncio.sleep(0.01)
        if self.replies:
            return self.replies.pop(0)
        if self.drop_after is not None:
            raise ConnectionError("socket closed")
        return json.dumps({"notify": [{"heartbeat": "1"}]})


LOGIN_OK = json.dumps({"response": [{"service": "ADMIN", "command": "LOGIN", "content": {"code": 0}}]})
QUOTE = json.dumps({"data": [{"service": "LEVELONE_EQUITIES", "timestamp": 1, "content": [{"key": "ANT", "3": 135}]}]})


class StreamTests(unittest.TestCase):
    def test_requests_carry_the_ids_and_fields(self):
        login = json.loads(schwab_stream.login_request(INFO, "tok"))["requests"][0]
        self.assertEqual((login["command"], login["parameters"]["Authorization"]), ("LOGIN", "tok"))
        subs = json.loads(schwab_stream.subs_request(INFO, ["ant", "nvda"], 1))["requests"]
        self.assertEqual([r["service"] for r in subs], ["LEVELONE_EQUITIES", "NASDAQ_BOOK", "NYSE_BOOK"])
        self.assertEqual(subs[0]["parameters"]["keys"], "ANT,NVDA")
        self.assertEqual(subs[0]["SchwabClientCustomerId"], "c")

    def test_parse_data_and_a_refused_login(self):
        self.assertEqual(schwab_stream.parse(QUOTE), [("LEVELONE_EQUITIES", 1, [{"key": "ANT", "3": 135}])])
        self.assertEqual(schwab_stream.parse('{"notify": [{"heartbeat": "1"}]}'), [])
        refused = json.dumps({"response": [{"command": "LOGIN", "content": {"code": 3, "msg": "bad token"}}]})
        with self.assertRaisesRegex(schwab_stream.StreamError, "bad token"):
            schwab_stream.parse(refused)

    def test_stream_logs_in_subscribes_delivers_and_stops(self):
        socket = FakeSocket([LOGIN_OK, QUOTE])
        got, ticks = [], []
        asyncio.run(schwab_stream.stream(lambda: ["ANT"], lambda *a: got.append(a), until=time.time() + 0.5,
                                         every=lambda: ticks.append(1), connect=lambda *a, **k: socket, info=INFO,
                                         token=lambda: "tok", log=lambda _: None))
        commands = [r["command"] for m in socket.sent for r in m["requests"]]
        self.assertEqual(commands[:2], ["LOGIN", "SUBS"])
        self.assertEqual(commands[-1], "LOGOUT")
        self.assertEqual(got, [("LEVELONE_EQUITIES", 1, [{"key": "ANT", "3": 135}])])
        self.assertTrue(ticks)

    def test_a_dropped_socket_reconnects(self):
        connects = iter([FakeSocket([LOGIN_OK], drop_after=0), FakeSocket([LOGIN_OK, QUOTE])])
        got, lines = [], []
        asyncio.run(schwab_stream.stream(lambda: ["ANT"], lambda *a: got.append(a), until=time.time() + 0.5,
                                         connect=lambda *a, **k: next(connects), info=INFO, token=lambda: "tok",
                                         log=lines.append, first_pause_s=0.01))
        self.assertTrue(any("reconnecting" in line for line in lines))
        self.assertEqual(len(got), 1)


if __name__ == "__main__":
    unittest.main()
