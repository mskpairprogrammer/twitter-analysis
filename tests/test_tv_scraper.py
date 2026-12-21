import subprocess
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from trade_ideas.combined import auto_pipeline
from trade_ideas.core import medallion, settings
from trade_ideas.tradingview import tv_scraper as tv


def card(idea_id, *, author="chartguy", symbol="NASDAQ:NVDA", side="Long", title="NVDA breakout",
         text="Buying the retest of 140.", when="2026-12-20T21:09:48.000Z"):
    strategy = (f'<span class="previewRowItem-x root-C2 apply-common-tooltip" title="{side}">'
                f'<span role="img" class="ideaStrategyIcon-C2 strategy{side}-C2"></span></span>') if side else ""
    url = f"https://www.tradingview.com/chart/NVDA/{idea_id}-{title.replace(' ', '-')}/"
    return (
        f'<article data-page="1" class="card-exterior-p ideaCard-l"><div class="text-block-i">'
        f'<a href="{url}" data-qa-id="ui-lib-card-link-title" class="title-i">{title}</a>'
        f'<a href="{url}" data-qa-id="ui-lib-card-link-paragraph"><span><span>{text}</span></span></a></div>'
        f'<div class="preview-k"><a class="logoIcon-P" href="/symbols/NVDA/" title="{symbol}" '
        f'data-qa-id="ui-lib-card-preview-link-icon"><img class="logo-V" src="https://s3/logo.svg"></a>{strategy}'
        f'<a href="{url}" data-qa-id="ui-lib-card-link-image"><picture><img alt="" '
        f'src="https://s3.tradingview.com/q/{idea_id}_mid.png" class="image-ky9"></picture></a></div>'
        f'<address data-qa-id="ui-lib-card-link-author"><a href="/u/{author}/"><span>by {author}</span></a></address>'
        f'<time class="publicationDate-s" datetime="{when}">9 hours ago</time>'
        f'<a data-qa-id="ui-lib-card-comment-button" href="{url}#c" aria-label="1,036 comments">36</a>'
        f'<button data-qa-id="ui-lib-card-like-button"><span data-qa-id="ui-lib-card-like-button-count" '
        f'aria-label="53 boosts"></span></button></article>'
    )


def page(*cards):
    return "<html><body><main>" + "".join(cards) + "</main></body></html>"


class ParseTest(unittest.TestCase):
    def test_reads_every_field_of_a_card(self):
        idea, = tv.parse_cards(page(card("Qks6UD9H", text="Gold &amp; silver at 3657 &gt; support")))
        self.assertEqual(idea.id, "Qks6UD9H")
        self.assertEqual((idea.author, idea.symbol, idea.ticker, idea.direction), ("chartguy", "NASDAQ:NVDA", "NVDA", "long"))
        self.assertEqual(idea.title, "NVDA breakout")
        self.assertEqual(idea.text, "Gold & silver at 3657 > support")
        self.assertEqual(idea.published_at, "2026-12-20T21:09:48+00:00")
        self.assertEqual((idea.comments, idea.boosts), (1036, 53))
        self.assertEqual(idea.image_url, "https://s3.tradingview.com/q/Qks6UD9H_mid.png")

    def test_a_video_length_is_not_the_publish_time(self):
        html = card("VIDEO123", when="2026-12-19T10:00:00.000Z").replace(
            '<time class="publicationDate', '<time datetime="5m 4s">5:04</time><time class="publicationDate')
        self.assertEqual(tv.parse_cards(page(html))[0].published_at, "2026-12-19T10:00:00+00:00")

    def test_short_and_unlabelled_ideas(self):
        ideas = tv.parse_cards(page(card("AAAAAAAA", side="Short"), card("BBBBBBBB", side="")))
        self.assertEqual([i.direction for i in ideas], ["short", None])

    def test_cards_without_an_idea_link_are_ignored(self):
        other = '<article><a data-qa-id="ui-lib-card-link-title" href="/script/abc/">A script</a></article>'
        self.assertEqual(tv.parse_cards(page(other)), [])

    def test_page_urls(self):
        url = "https://www.tradingview.com/ideas/followed-authors/"
        self.assertEqual(tv.page_url(url, 1), url)
        self.assertEqual(tv.page_url(url, 3), url + "page-3/")


class TickerTest(unittest.TestCase):
    def test_exchange_decides_the_ticker_prices_are_fetched_for(self):
        from trade_ideas.core import market_data

        cases = {
            "NASDAQ:NVDA": ("NVDA", "NVDA"), "NASDAQ:BANK": ("BANK", "BANK"), "NYSE:GOLD": ("GOLD", "GOLD"),
            "CRYPTO:XRPUSD": ("XRP.X", "XRP-USD"), "BINANCE:ETHUSDT": ("ETH.X", "ETH-USD"),
            "CME_MINI:NQ1!": ("NQ_F", "NQ=F"), "NYMEX:CL1!": ("CL_F", "CL=F"),
            "FX:EURUSD": ("EURUSD", "EURUSD=X"), "FX_IDC:GBPJPY": ("GBPJPY", "GBPJPY=X"),
            "OANDA:XAUUSD": ("GC_F", "GC=F"), "TVC:USOIL": ("CL_F", "CL=F"), "BLACKBULL:WTI": ("CL_F", "CL=F"),
            "PEPPERSTONE:US500": ("SPX", "^GSPC"), "IC:DE40": ("DE40", "^GDAXI"), "NSE:NIFTY": ("NIFTY", "^NSEI"),
        }
        for symbol, (ticker, yahoo) in cases.items():
            self.assertEqual(tv.app_ticker(symbol), ticker, symbol)
            self.assertEqual(market_data.yahoo_symbol(ticker), yahoo, symbol)
        self.assertEqual(tv.app_ticker("USI:PC"), "")  # the put/call ratio, not the stock PC
        self.assertEqual(market_data.yahoo_symbol("WTI"), "WTI")  # a stock when it comes without TradingView's exchange

    def test_stored_ideas_are_reticked_once(self):
        with tempfile.TemporaryDirectory() as directory, closing(medallion.connect(Path(directory) / "t.db")) as db:
            db.executescript(tv._SCHEMA)
            db.execute("INSERT INTO tv_ideas (id, author, url, symbol, ticker, scraped_at) VALUES "
                       "('a1b2c3d4', 'pro', 'u', 'CRYPTO:BTCUSD', 'BTCUSD', '2026-12-21')")
            db.commit()
            tv.ensure_schema(db)
            self.assertEqual(db.execute("SELECT ticker FROM tv_ideas").fetchone()[0], "BTC.X")
            db.execute("UPDATE tv_ideas SET ticker='KEPT'")
            tv.ensure_schema(db)  # already done: left alone
            self.assertEqual(db.execute("SELECT ticker FROM tv_ideas").fetchone()[0], "KEPT")


class CollectTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = medallion.connect(Path(self.tmp.name) / "t.db")
        tv.ensure_schema(self.db)
        self.url = "https://www.tradingview.com/ideas/followed-authors/"

    def tearDown(self):
        self.db.close()
        self.tmp.cleanup()

    def test_stores_new_ideas_and_stops_at_ones_already_stored(self):
        pages = {self.url: page(*(card(f"NEW{i:05d}") for i in range(3))),
                 self.url + "page-2/": page(*(card(f"OLD{i:05d}") for i in range(5)))}
        asked = []

        def load(url):
            asked.append(url)
            return pages.get(url, page())

        for i in range(5):
            tv.save(self.db, tv.parse_cards(page(card(f"OLD{i:05d}")))[0])
        stats = tv.collect(load, self.url, self.db, max_pages=5, full_text=lambda idea: idea.text + " and more.",
                           log=lambda _m: None)
        self.assertEqual(stats.new, 3)
        self.assertEqual(asked, [self.url, self.url + "page-2/"])  # stopped inside page 2
        row = self.db.execute("SELECT text, full_text FROM tv_ideas WHERE id='NEW00000'").fetchone()
        self.assertEqual(row, ("Buying the retest of 140. and more.", 1))

    def test_older_keeps_paging_and_an_empty_page_ends_the_run(self):
        pages = {self.url: page(card("AAAAAAAA")), self.url + "page-2/": page(card("BBBBBBBB"))}
        tv.save(self.db, tv.parse_cards(page(card("AAAAAAAA")))[0])
        stats = tv.collect(lambda u: pages.get(u, page()), self.url, self.db, max_pages=9, stop_at_seen=False,
                           log=lambda _m: None)
        self.assertEqual((stats.new, stats.pages), (1, 3))

    def test_backfill_pages_past_stored_ideas_until_a_whole_page_is_too_old(self):
        def day(d):
            return f"2026-12-{d:02d}T12:00:00.000Z"
        pages = {
            self.url: page(card("PIN00000", when="2026-10-01T00:00:00.000Z"), card("AAAAAAAA", when=day(20))),
            self.url + "page-2/": page(card("BBBBBBBB", when=day(10)), card("CCCCCCCC", when=day(1))),
            self.url + "page-3/": page(card("DDDDDDDD", when="2026-11-15T00:00:00.000Z")),
            self.url + "page-4/": page(card("EEEEEEEE", when="2026-11-10T00:00:00.000Z")),
        }
        asked = []

        def load(url):
            asked.append(url)
            return pages.get(url, page())

        tv.save(self.db, tv.parse_cards(page(card("AAAAAAAA", when=day(20))))[0])  # stored: doesn't stop it
        stats = tv.collect(load, self.url, self.db, max_pages=50, since="2026-11-20T00:00:00+00:00",
                           log=lambda _m: None)
        self.assertTrue(stats.reached)
        self.assertEqual(len(asked), 3)  # page 3 is all older than the cutoff
        stored = {r[0] for r in self.db.execute("SELECT id FROM tv_ideas")}
        self.assertEqual(stored, {"PIN00000", "AAAAAAAA", "BBBBBBBB", "CCCCCCCC"})

    def test_backfill_runs_once_per_depth(self):
        path = Path(self.tmp.name) / "s.db"
        cfg = {**settings.TRADINGVIEW_DEFAULTS, "backfill_days": 30}
        with patch.object(settings, "tradingview", return_value=cfg):
            self.assertEqual(tv.backfill_days(path, None), 30)
            tv.set_session(path, backfilled_days=30)
            self.assertIsNone(tv.backfill_days(path, None))
            self.assertEqual(tv.backfill_days(path, 90), 90)
            cfg["backfill_days"] = 60
            self.assertEqual(tv.backfill_days(path, None), 60)  # raised: go further back once

    def test_a_failed_full_text_keeps_the_snippet(self):
        def broken(_idea):
            raise TimeoutError("slow")

        tv.collect(lambda u: page(card("AAAAAAAA")), self.url, self.db, max_pages=1, full_text=broken,
                   log=lambda _m: None)
        self.assertEqual(self.db.execute("SELECT text, full_text FROM tv_ideas").fetchone(),
                         ("Buying the retest of 140.", 0))


class _Page:
    def __init__(self, url):
        self.url = url

    def is_closed(self):
        return False


class _Context:
    def __init__(self, steps):
        self.steps = steps  # [(urls, cookie names)] per poll

    @property
    def pages(self):
        return [_Page(u) for u in self.steps[0][0]]

    def cookies(self):
        names = self.steps.pop(0)[1] if len(self.steps) > 1 else self.steps[0][1]
        return [{"name": n, "domain": ".tradingview.com"} for n in names]


class WaitForLoginTest(unittest.TestCase):
    def test_waits_for_the_cookie_and_for_the_sign_in_tab_to_move_on(self):
        signin = "https://www.tradingview.com/accounts/signin/?next=/ideas/followed-authors/"
        feed = "https://www.tradingview.com/ideas/followed-authors/"
        context = _Context([([signin], []), ([signin], ["sessionid"]), ([feed], ["sessionid"])])
        self.assertTrue(tv.wait_for_login(context, timeout_s=60, sleep=lambda _s: None))

    def test_closing_the_window_gives_up(self):
        self.assertFalse(tv.wait_for_login(_Context([([], [])]), timeout_s=60, sleep=lambda _s: None))


class PipelineStepTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "t.db"
        self.profile = Path(self.tmp.name) / "profile"

    def tearDown(self):
        self.tmp.cleanup()

    def cfg(self, **overrides):
        return {**settings.TRADINGVIEW_DEFAULTS, "browser_profile": str(self.profile), **overrides}

    def test_skipped_until_signed_in(self):
        with patch.object(settings, "tradingview", return_value=self.cfg()):
            with self.assertRaisesRegex(auto_pipeline.Skipped, "Sign in"):
                auto_pipeline.run_tradingview(self.path, runner=lambda *a, **k: None)

    def test_runs_reports_and_respects_the_interval(self):
        self.profile.mkdir()
        tv.set_session(self.path, login_at="2026-12-20T10:00:00+00:00")

        def runner(*_a, **_k):
            with closing(medallion.connect(self.path)) as db:
                tv.ensure_schema(db)
                run = tv._start_run(db)
                tv._finish_run(db, run, tv.RunStats(pages=2, seen=10, new=4), "ok")
            return subprocess.CompletedProcess([], 0)

        with patch.object(settings, "tradingview", return_value=self.cfg()):
            self.assertEqual(auto_pipeline.run_tradingview(self.path, runner=runner), "4 new ideas over 2 pages.")
            with self.assertRaisesRegex(auto_pipeline.Skipped, "under 120 min"):
                auto_pipeline.run_tradingview(self.path, runner=runner)

    def test_login_expired_is_an_error_with_the_fix(self):
        self.profile.mkdir()
        tv.set_session(self.path, login_at="2026-12-20T10:00:00+00:00")
        with patch.object(settings, "tradingview", return_value=self.cfg()):
            with self.assertRaisesRegex(RuntimeError, "sign in again"):
                auto_pipeline.run_tradingview(
                    self.path, runner=lambda *a, **k: subprocess.CompletedProcess([], tv.LOGIN_REQUIRED_EXIT))



class ConnectionTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "t.db"
        self.profile = Path(self.tmp.name) / "profile"
        cfg = {**settings.TRADINGVIEW_DEFAULTS, "browser_profile": str(self.profile)}
        self.patches = [patch.object(settings, "tradingview", return_value=cfg),
                        patch.object(settings, "database_path", return_value=self.path),
                        patch.object(tv, "LOCK_PATH", Path(self.tmp.name) / "tv.lock")]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.tmp.cleanup()

    @staticmethod
    def runner(code, out=""):
        return lambda *a, **k: subprocess.CompletedProcess(a[0], code, stdout=out, stderr="")

    def test_sign_in_and_check_report_plainly(self):
        from trade_ideas.tradingview import tv_connection as conn
        self.assertTrue(conn.sign_in(self.runner(0)).ok)
        failed = conn.sign_in(self.runner(1, "Sign-in not detected; the browser was closed or timed out."))
        self.assertEqual((failed.ok, failed.message), (False, "Sign-in not detected; the browser was closed or timed out."))
        self.assertIn("expired", conn.check(self.runner(tv.LOGIN_REQUIRED_EXIT)).message)

        def slow(*_a, **_k):
            raise subprocess.TimeoutExpired("x", 1)
        self.assertIn("no answer", conn.check(slow).message)

    def test_session_status_follows_login_check_and_expired_reads(self):
        self.assertFalse(tv.session(self.path)["profile"])
        self.profile.mkdir()
        self.assertFalse(tv.session(self.path)["signed_in"])  # a profile alone (a failed check) isn't a sign-in
        tv.set_session(self.path, login_at="2026-12-20T10:00:00+00:00")
        self.assertEqual(tv.session(self.path)["expired"], False)
        with closing(medallion.connect(self.path)) as db:
            run = tv._start_run(db)
            tv._finish_run(db, run, tv.RunStats(), "error", "TradingView asked to sign in: run ...")
        self.assertTrue(tv.session(self.path)["expired"])
        tv.set_session(self.path, login_at="2099-01-01T00:00:00+00:00")  # signed in again after that read
        self.assertFalse(tv.session(self.path)["expired"])

    def test_sign_out_deletes_the_profile(self):
        from trade_ideas.tradingview import tv_connection as conn
        self.profile.mkdir()
        (self.profile / "Cookies").write_text("x")
        tv.set_session(self.path, login_at="2026-12-20T10:00:00+00:00")
        self.assertTrue(conn.sign_out().ok)
        self.assertFalse(self.profile.exists())
        self.assertIsNone(tv.session(self.path)["login_at"])



class FeedViewTests(unittest.TestCase):
    """Feed › TradingView: the shared layout's pieces over the tv_ideas table."""

    def test_by_ticker_counts_labels_and_net_lean(self):
        import pandas as pd

        from trade_ideas.pages.tradingview import ideas_page

        frame = pd.DataFrame({"ticker": ["NVDA", "NVDA", "NVDA", "GLD", None],
                              "direction": ["long", "long", "short", None, "long"],
                              "author": ["a", "b", "a", "c", "d"]})
        table = ideas_page.by_ticker(frame)
        self.assertEqual(table["ticker"].tolist(), ["NVDA", "GLD"])
        nvda = table.iloc[0]
        self.assertEqual((nvda["ideas"], nvda["long"], nvda["short"], nvda["authors"]), (3, 2, 1, "a, b"))
        self.assertAlmostEqual(nvda["net"], 1 / 3)
        self.assertEqual(table.iloc[1]["net"], 0.0)
        self.assertTrue(ideas_page.by_ticker(frame.iloc[0:0]).empty)

    def test_load_between_uses_market_days(self):
        import tempfile
        from contextlib import closing
        from pathlib import Path

        from trade_ideas.core import medallion
        from trade_ideas.pages.tradingview import ideas_page
        from trade_ideas.tradingview import tv_scraper

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "t.db"
            with closing(medallion.connect(path)) as db:
                tv_scraper.ensure_schema(db)
                rows = [("a1", "2026-12-18T15:00:00+00:00"), ("a2", "2026-12-19T03:00:00+00:00"),  # Dec 18 in New York
                        ("a3", "2026-12-20T15:00:00+00:00")]
                for idea, published in rows:
                    db.execute("INSERT INTO tv_ideas (id, author, url, published_at, scraped_at) VALUES (?,?,?,?,?)",
                               (idea, "x", f"https://www.tradingview.com/chart/{idea}/", published, published))
                db.commit()
            found = ideas_page.load_between(path, "2026-12-18", "2026-12-19")
        self.assertEqual(sorted(found["id"]), ["a1", "a2"])


class AutomationFlowTests(unittest.TestCase):
    """TradingView ideas as a source downstream: calls, confluence and its alert, and the feed summary."""

    def setUp(self):
        import tempfile
        from contextlib import closing
        from pathlib import Path

        from trade_ideas.core import medallion
        from trade_ideas.tradingview import tv_scraper

        self.dir = tempfile.TemporaryDirectory()
        self.path = Path(self.dir.name) / "t.db"
        with closing(medallion.connect(self.path)) as db:
            medallion.init_schema(db)
            tv_scraper.ensure_schema(db)
            rows = [("i1", "pro", "NVDA", "long", "2026-12-18T15:00:00+00:00", "NVDA breakout", "Buying above 180"),
                    ("i2", "bear", "TSLA", "short", "2026-12-18T16:00:00+00:00", "TSLA top", "Shorting the rally"),
                    ("i3", "edu", None, "long", "2026-12-18T16:00:00+00:00", "How to read RSI", "A lesson"),
                    ("i4", "pro", "AAPL", None, "2026-12-18T17:00:00+00:00", "AAPL analysis", "No call here")]
            for idea, author, ticker, direction, published, title, text in rows:
                db.execute("INSERT INTO tv_ideas (id, author, url, title, text, ticker, direction, published_at, "
                           "scraped_at) VALUES (?,?,?,?,?,?,?,?,?)",
                           (idea, author, f"https://www.tradingview.com/chart/{idea}/", title, text, ticker, direction,
                            published, published))
            db.commit()

    def tearDown(self):
        self.dir.cleanup()

    def test_labelled_ideas_naming_a_ticker_are_calls(self):
        from trade_ideas.edge import scorecard

        calls = scorecard.collect_calls(self.path)
        tv = calls[calls["source"] == "tradingview"].sort_values("ticker")
        self.assertEqual(tv["ticker"].tolist(), ["NVDA", "TSLA"])
        self.assertEqual(tv["direction"].tolist(), [1, -1])
        self.assertEqual(set(tv["call_date"]), {"2026-12-18"})
        self.assertTrue(scorecard.collect_calls(self.path, since="2026-12-19").empty)

    def test_four_sources_in_confluence_and_the_alert(self):
        import pandas as pd

        from trade_ideas.combined import alerts
        from trade_ideas.edge import scorecard

        def call(source, author, direction=1, ticker="MU"):
            return {"source": source, "author": author, "author_key": author, "ticker": ticker,
                    "direction": direction, "call_date": "2026-12-18", "market": ticker}

        window = pd.DataFrame([call("x", "a"), call("stocktwits", "b"), call("youtube", "c"),
                               call("tradingview", "d"), call("x", "e", 1, "AMD"), call("stocktwits", "f", 1, "AMD"),
                               call("tradingview", "g", 1, "AMD"), call("youtube", "h", -1, "AMD"),
                               call("youtube", "k", -1, "AMD")])
        frame = scorecard.ticker_dossier(window, pd.DataFrame(), days=3)
        mu = frame[frame["ticker"] == "MU"].iloc[0]
        self.assertEqual((mu.sources_agree, mu.sources_against, mu.tv_net), (4, 0, 1))
        self.assertIn("All 4 sources agree", mu["flags"])
        amd = frame[frame["ticker"] == "AMD"].iloc[0]
        self.assertEqual((amd.sources_agree, amd.sources_against), (3, 1))
        self.assertNotIn("sources agree", amd["flags"])
        sent = []
        messages = alerts.send_confluence(self.path, channels={"t": lambda title, body: sent.append(title) or True},
                                          dossier=lambda path, *, days, as_of: frame)
        self.assertEqual(sent, ["All 4 sources agree: MU bullish"])
        self.assertIn("TradingView +1", messages[0])

    def test_feed_summary_reads_tradingview_ideas(self):
        from datetime import datetime, timezone

        from trade_ideas.combined import feed_digest

        cfg = {"window_hours": 48, "max_window_hours": 72, "min_posts": 1, "max_posts": 50}
        gathered = feed_digest.gather(self.path, now=datetime(2026, 12, 19, 12, tzinfo=timezone.utc), cfg=cfg)
        tv = {p["by"]: p for p in gathered["posts"] if p["src"] == "TradingView"}
        self.assertEqual(gathered["tv_posts"], 4)
        self.assertEqual((tv["@pro"]["src"], tv["@bear"]["tag"]), ("TradingView", "bearish"))
        self.assertIn("NVDA", [t for p in gathered["posts"] for t in p["tickers"]])

    def test_old_summary_table_gains_the_tradingview_count(self):
        from contextlib import closing

        from trade_ideas.combined import feed_digest
        from trade_ideas.core import medallion

        with closing(medallion.connect(self.path)) as db:
            db.execute("CREATE TABLE feed_digests (id INTEGER PRIMARY KEY AUTOINCREMENT, at TEXT NOT NULL, "
                       "checked_at TEXT NOT NULL, status TEXT NOT NULL, trigger TEXT NOT NULL, model TEXT, "
                       "window_start TEXT, window_end TEXT, x_posts INTEGER, st_posts INTEGER, inputs_hash TEXT, "
                       "digest TEXT, error TEXT)")
            db.commit()
            feed_digest.ensure_schema(db)
            self.assertIn("tv_posts", {row[1] for row in db.execute("PRAGMA table_info(feed_digests)")})
        self.assertIsNone(feed_digest.latest(self.path))


if __name__ == "__main__":
    unittest.main()
