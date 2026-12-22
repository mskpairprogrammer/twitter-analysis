"""The five usability changes: fewer pages (old addresses still work), Refresh all, one verdict per setup,
today's plan on the Market brief and the brief's background schedule."""

from __future__ import annotations

import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

from trade_ideas.combined import market_brief
from trade_ideas.combined import refresh_all
from trade_ideas.core import medallion
from trade_ideas.core import settings
from trade_ideas.edge import verdict
from trade_ideas.stocktwits import attention_trends

ROOT = Path(__file__).resolve().parents[1]


class VerdictTests(unittest.TestCase):
    BASE = {"state": "At entry", "rr": 2.5, "exp_r": 0.4, "target_first": 55.0, "shares": 40,
            "safety_flags": "", "short_risk": "", "catalysts": "", "moves_with": ""}

    def test_clean_actionable_idea_is_a_take(self):
        judged = verdict.judge(self.BASE)
        self.assertEqual(judged.call, verdict.TAKE)
        self.assertEqual(judged.reasons, [])
        self.assertIn("R:R 2.50", judged.headline)
        self.assertTrue(judged.line.startswith("✅ Take"))

    def test_every_warning_becomes_a_reason_under_one_careful_line(self):
        judged = verdict.judge({**self.BASE, "safety_flags": "earnings in 3d", "catalysts": "earnings Dec 23",
                                "short_risk": "Short into a strong uptrend", "moves_with": "NVDA"})
        self.assertEqual(judged.call, verdict.CAREFUL)
        self.assertEqual([name for name, _ in judged.reasons],
                         ["safety flags", "short risk", "catalyst in the hold", "same bet as another"])
        self.assertIn("and 2 more", judged.headline)
        self.assertIn("NVDA", judged.reasons[3][1])
        self.assertEqual(judged.why, "safety flags, short risk, catalyst in the hold, same bet as another")

    def test_low_or_missing_reward_risk_and_a_full_cap_are_warnings(self):
        self.assertEqual(verdict.judge({**self.BASE, "rr": 1.2}, min_rr=2).reasons[0][0], "low reward:risk")
        self.assertEqual(verdict.judge({**self.BASE, "rr": float("nan")}).reasons[0][0], "no reward:risk")
        self.assertEqual(verdict.judge({**self.BASE, "shares": 0}).reasons[0][0], "no room to size")

    def test_not_actionable_or_losing_odds_is_a_pass(self):
        for state in ("Extended", "Invalidated", "Target hit", "Bad levels", "No price"):
            self.assertEqual(verdict.judge({**self.BASE, "state": state}).call, verdict.PASS, state)
        losing = verdict.judge({**self.BASE, "exp_r": -0.3, "odds_note": "12 similar plans"})
        self.assertEqual(losing.call, verdict.PASS)
        self.assertIn("-0.30R", losing.headline)
        self.assertEqual(losing.reasons, [("losing odds", "12 similar plans")])

    def test_unknown_odds_do_not_block_a_take(self):
        self.assertEqual(verdict.judge({**self.BASE, "exp_r": None, "target_first": None}).call, verdict.TAKE)

    def test_top_puts_takes_first_then_state_then_rank_and_drops_passes(self):
        rows = pd.DataFrame([
            {**self.BASE, "rank": 1, "state": "Waiting", "catalysts": "earnings"},   # careful
            {**self.BASE, "rank": 2, "state": "Extended"},                         # pass
            {**self.BASE, "rank": 3, "state": "Waiting"},                          # take
            {**self.BASE, "rank": 4, "state": "At entry"},                         # take, better state
            {**self.BASE, "rank": 5, "state": "Triggered", "moves_with": "AAPL"},   # careful
        ])
        best = verdict.top(rows, verdict.frame(rows), 3)
        self.assertEqual(best["rank"].tolist(), [4, 3, 5])
        self.assertTrue(verdict.top(rows.iloc[[1]], verdict.frame(rows.iloc[[1]]), 3).empty)


class RefreshAllTests(unittest.TestCase):
    def test_steps_run_in_dependency_order_and_a_failure_does_not_stop_the_rest(self):
        ran: list[str] = []

        def step(name, outcome="ok"):
            def run(_path, log):
                ran.append(name)
                if outcome == "error":
                    raise RuntimeError("no network")
                if outcome == "skip":
                    raise refresh_all.Skipped("nothing new")
                return f"{name} done"
            return run

        runners = {"consolidate": step("consolidate", "skip"), "prices": step("prices", "error"),
                   "history": step("history"), "stocktwits": step("stocktwits"), "brief": step("brief"),
                   "style": step("style", "skip")}
        lines: list[str] = []
        rows = refresh_all.run(Path("x.db"), lines.append, runners=runners)
        self.assertEqual(ran, ["consolidate", "prices", "history", "stocktwits", "brief", "style"])
        self.assertEqual([r["status"] for r in rows], ["skipped", "error", "ok", "ok", "ok", "skipped"])
        self.assertIn("Step 1 of 6: Consolidating ideas with Gemini…", lines)
        kind, message = refresh_all.summary(rows)
        self.assertEqual(kind, "warning")
        self.assertIn("1 step failed", message)
        self.assertIn("❌ Downloading prices, earnings and catalyst dates: no network", message)

    def test_skip_and_all_ok(self):
        runners = {name: (lambda _p, _l: "") for name in refresh_all.RUNNERS}
        rows = refresh_all.run(Path("x.db"), lambda _m: None, runners=runners, skip=("stocktwits",))
        self.assertEqual(rows[3]["status"], "skipped")
        self.assertEqual(refresh_all.summary(rows)[0], "success")

    def test_registered_as_a_background_job(self):
        from trade_ideas.core import bg_jobs
        from trade_ideas.ui import bg_ui

        self.assertEqual(bg_jobs.JOBS["refresh_all"], "trade_ideas.combined.refresh_all:job")
        self.assertIn("refresh_all", bg_ui.LABELS)

    def test_job_reports_each_step(self):
        with patch.object(refresh_all, "RUNNERS", {name: (lambda _p, _l, n=name: f"{n} ok") for name in refresh_all.RUNNERS}):
            kind, message = refresh_all.job(Path("x.db"), {}, lambda _m: None)
        self.assertEqual(kind, "success")
        self.assertIn("✅ Writing the Market brief and feed summary: brief ok", message)

    def test_stocktwits_targets_put_unusual_tickers_first(self):
        now = pd.DataFrame({"ticker": ["aaa", "bbb", "ccc"], "timing": ["usual attention", "early", "usual attention"],
                            "mentions": [9, 1, 5]})
        self.assertEqual(attention_trends.targets(now, 2), ["BBB", "AAA"])
        self.assertEqual(attention_trends.targets(pd.DataFrame(), 5), [])


class BriefScheduleTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = Path(self.dir.name) / "t.db"

    def tearDown(self):
        self.dir.cleanup()

    def add_brief(self, at: datetime, status: str = "ok") -> None:
        from contextlib import closing

        with closing(medallion.connect(self.path)) as db:
            market_brief.ensure_schema(db)
            db.execute("INSERT INTO market_briefs(at, status, trigger, model) VALUES (?,?,?,?)",
                       (at.isoformat(), status, "auto", "m"))
            db.commit()

    def due(self, **kwargs) -> bool:
        options = {"market_open": True, "running": False, "pipeline_running": False, "now": self.now}
        return market_brief.auto_due(self.path, **{**options, **kwargs})

    def test_due_only_when_on_idle_and_old_enough(self):
        self.now = datetime(2026, 12, 21, 16, 0, tzinfo=timezone.utc)
        hourly = {**settings.BRIEF_DEFAULTS, "interval_market_minutes": 60}  # not the live config.toml's interval
        with patch.object(settings, "brief", return_value=hourly):
            self.assertTrue(self.due())  # no brief yet
            self.add_brief(self.now - timedelta(minutes=30))
            self.assertFalse(self.due())  # hourly while the market is open
            self.assertTrue(self.due(now=self.now + timedelta(minutes=31)))
            self.assertFalse(self.due(now=self.now + timedelta(minutes=31), running=True))
            self.assertFalse(self.due(now=self.now + timedelta(minutes=31), pipeline_running=True))
        for off in ({"enabled": False}, {"app_schedule": False}):
            with patch.object(settings, "brief", return_value={**settings.BRIEF_DEFAULTS, **off}):
                self.assertFalse(self.due(now=self.now + timedelta(minutes=31)), off)

    def test_a_failed_attempt_counts_so_it_cannot_spin(self):
        self.now = datetime(2026, 12, 21, 16, 0, tzinfo=timezone.utc)
        self.add_brief(self.now - timedelta(minutes=2), status="error")
        self.assertFalse(self.due())

    def test_job_keeps_the_trigger(self):
        with patch.object(market_brief, "make") as make:
            self.assertEqual(market_brief.job(self.path, {"trigger": "auto"}, lambda _m: None)[0], "success")
            make.assert_called_once_with(self.path, trigger="auto")

    def test_the_schedule_waits_after_the_app_opens(self):
        from trade_ideas.ui import refresh_ui

        state: dict = {}
        self.assertFalse(refresh_ui.settled(state, now=1000.0))
        self.assertFalse(refresh_ui.settled(state, now=1000.0 + refresh_ui.SETTLE_S - 1))
        self.assertTrue(refresh_ui.settled(state, now=1000.0 + refresh_ui.SETTLE_S))

    def test_sidebar_starts_a_due_brief_once(self):
        from trade_ideas.ui import refresh_ui

        with patch("trade_ideas.core.bg_jobs.start") as start, \
                patch.object(market_brief, "auto_due", side_effect=[True, False]):
            self.assertTrue(refresh_ui.start_due_brief(self.path))
            self.assertFalse(refresh_ui.start_due_brief(self.path))
        start.assert_called_once_with(self.path, "market_brief", {"trigger": "auto"})


class UpdatedLineTests(unittest.TestCase):
    def test_says_when_and_what_comes_next(self):
        from trade_ideas.pages.combined import brief_page as module

        at = "2026-12-21T15:00:00+00:00"
        now = datetime(2026, 12, 21, 15, 12, tzinfo=timezone.utc)
        line = module.updated_line(at, "gemini", 48, enabled=True, in_app=True, now=now)
        self.assertTrue(line.startswith("🕒 Updated "))
        self.assertIn("(12 min ago) by gemini", line)
        self.assertIn("next update in about 48 min, written in the background while the app is open", line)
        self.assertIn("when the pipeline runs", module.updated_line(at, None, 5, enabled=True, in_app=False, now=now))
        self.assertIn("automatic briefs are off", module.updated_line(at, None, 5, enabled=False, in_app=True, now=now))


class NavigationTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.env = patch.dict(os.environ, {"DB_PATH": str(Path(self.dir.name) / "t.db")})
        self.env.start()

    def tearDown(self):
        self.env.stop()
        self.dir.cleanup()

    def app(self) -> AppTest:
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()
        self.assertEqual(len(at.exception), 0, at.exception)
        return at

    def test_sixteen_pages_in_four_groups_with_settings_together(self):
        catalog = self.app().session_state["_page_catalog"]
        sections = list(dict.fromkeys(p["section"] for p in catalog))
        self.assertEqual(sections, ["Feeds", "Combined", "Edge", "Settings"])
        self.assertEqual(len(catalog), 16)  # TradingView ideas is a Feed view and a Connections tab
        self.assertEqual([p["title"] for p in catalog if p["section"] == "Settings"],
                         ["X admin", "Connections", "Automation", "App usage", "Chat history"])
        import app

        paths = {p["page"] for p in catalog}
        self.assertFalse(paths & set(app.MOVED))
        self.assertTrue(all(target in paths for target, _key, _view in app.MOVED.values()))

    def test_refresh_all_is_in_the_sidebar(self):
        at = self.app()
        self.assertIn("🔄 Refresh all", [b.label for b in at.sidebar.button])

    def test_merged_pages_show_both_views(self):
        at = self.app()
        at.switch_page("trade_ideas/pages/edge/trade_journal_page.py").run()
        self.assertEqual(len(at.exception), 0, at.exception)
        self.assertEqual([t.label for t in at.tabs][:2], ["Paper trades", "Real trades"])
        self.assertTrue(any("Nothing journaled yet" in i.value for i in at.info))
        at.switch_page("trade_ideas/pages/edge/authors_page.py").run()
        self.assertEqual(len(at.exception), 0, at.exception)
        self.assertEqual([t.label for t in at.tabs][:2], ["Authors", "Track record"])

    def test_old_addresses_open_the_new_page_on_the_same_view(self):
        import types

        import app

        sent = []
        with patch.object(app, "page_by_path", side_effect=lambda path: path), \
                patch.object(app.st, "switch_page", side_effect=lambda page, query_params=None: sent.append((page, query_params))):
            for old in ("edge-journal", "edge-track-record", "stocktwits", "edge-setups", "tradingview",
                        "tradingview-connection"):
                app.redirect_moved(types.SimpleNamespace(url_path=old))
        self.assertEqual(sent, [("edge-trade-journal", {"journal_view": "Paper trades"}),
                                ("edge-authors", {"scorecard_view": "Track record"}),
                                ("x", {"feed_view": "Stocktwits"}),
                                ("x", {"feed_view": "TradingView"}),
                                ("stocktwits-connection", {"connections_view": "TradingView ideas (Chrome)"})])

    def test_tradingview_feed_signed_in_shows_kpis_tabs_and_cards(self):
        from contextlib import closing

        from trade_ideas.tradingview import tv_scraper

        path = Path(os.environ["DB_PATH"])
        with closing(medallion.connect(path)) as db:
            tv_scraper.ensure_schema(db)
            stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
            db.execute("INSERT INTO tv_ideas (id, author, url, title, text, ticker, symbol, direction, published_at, "
                       "full_text, scraped_at) VALUES ('ab12cd34', 'pro', 'https://www.tradingview.com/chart/NVDA/ab12cd34/',"
                       " 'NVDA pullback', 'Buying the dip into support', 'NVDA', 'NASDAQ:NVDA', 'long', ?, 1, ?)",
                       (stamp, stamp))
            db.commit()
        signed_in = {"profile": True, "signed_in": True, "expired": False, "login_at": None, "checked_at": None}
        with patch.object(tv_scraper, "session", return_value=signed_in):
            at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90)
            at.run()
            at.switch_page("trade_ideas/pages/x/dashboard.py")
            at.query_params["feed_view"] = "TradingView"
            at.run()
        self.assertEqual(len(at.exception), 0, at.exception)
        self.assertIn("🔄 Read new", [b.label for b in at.button])
        self.assertEqual([t.label for t in at.tabs][3:7], ["💡 Ideas", "📊 By ticker", "🥉 All ideas", "⚙️ Runs"])
        self.assertIn("Bullish", [m.label for m in at.metric])
        self.assertTrue(any("NVDA pullback" in m.value for m in at.markdown))

    def test_tradingview_is_a_feed_view_and_two_labelled_connection_tabs(self):
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90)
        at.run()
        at.switch_page("trade_ideas/pages/x/dashboard.py")
        at.query_params["feed_view"] = "TradingView"
        at.run()
        self.assertEqual(len(at.exception), 0, at.exception)
        self.assertEqual([t.label for t in at.tabs][:3], ["X", "Stocktwits", "TradingView"])
        self.assertTrue(any("Not signed in to TradingView yet" in i.value for i in at.info))
        at.switch_page("trade_ideas/pages/stocktwits/connection.py")
        at.query_params["connections_view"] = "TradingView ideas (Chrome)"
        at.run()
        self.assertEqual(len(at.exception), 0, at.exception)
        self.assertEqual([t.label for t in at.tabs][:3],
                         ["Stocktwits", "TradingView ideas (Chrome)", "TradingView buttons (MCP)"])
        self.assertIn("Sign in to TradingView", [b.label for b in at.button])

    def test_leaving_the_feed_for_another_group_keeps_working(self):
        # The Feed's view tabs are bound to ?feed_view=; switching group used to clear the address and crash.
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90)
        at.run()
        at.switch_page("trade_ideas/pages/x/dashboard.py")
        at.query_params["feed_view"] = "TradingView"
        at.run()
        self.assertEqual(len(at.exception), 0, at.exception)
        for group in ("Combined", "Edge", "Settings", "Feeds"):
            at.segmented_control(key="source_toggle").set_value(group).run()
            self.assertEqual(len(at.exception), 0, (group, at.exception))

    def test_a_view_can_be_opened_from_the_address(self):
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90)
        at.query_params["scorecard_view"] = "Track record"
        at.run()
        at.switch_page("trade_ideas/pages/edge/authors_page.py")
        at.query_params["scorecard_view"] = "Track record"
        at.run()
        self.assertEqual(len(at.exception), 0, at.exception)
        self.assertTrue(any("No rankings tracked yet" in i.value for i in at.info))

def seed_setups(path: Path) -> None:
    """A finished consolidation with three ideas and flat daily bars: ANT just under its entry (waiting) with a clean plan, BEE far above
    its target (target hit: a pass) and CAT at entry with a weak reward:risk (careful)."""
    import contextlib
    from datetime import date

    from trade_ideas.combined import combined_rankings
    from trade_ideas.core import market_data

    with contextlib.closing(medallion.connect(path)) as db:
        medallion.init_schema(db)
        market_data.ensure_schema(db)
        combined_rankings.ensure_schema(db)
        db.execute("INSERT INTO combined_ranking_jobs (job_id,created_at,model,x_count,st_count,status) "
                   "VALUES ('j','2026-12-08T15:00:00+00:00','m',3,0,'completed')")
        rows = [(1, "BEE", "50", "55", "48"), (2, "CAT", "20", "20.5", "19"), (3, "ANT", "100", "110", "95")]
        for rank, ticker, entry, target, stop in rows:
            db.execute("INSERT INTO combined_ranking_items (job_id,rank,source,message_id,ticker,direction,entry,target,"
                       "stop,author,url,thesis,created_at,score,rationale) VALUES ('j',?,'x',?,?,'long',?,?,?,'@pro',"
                       "'https://x.com/pro/status/1','t','2026-12-01T13:00:00Z',80,'r')",
                       (rank, str(rank), ticker, entry, target, stop))
        days = pd.bdate_range(end=date.today(), periods=25).strftime("%Y-%m-%d")
        closes = {"ANT": 99.5, "BEE": 70.0, "CAT": 20.0}
        db.executemany("INSERT INTO price_bars VALUES (?,?,?,?,?,?,?)",
                       [(t, d, c, c * 1.01, c * 0.99, c, 1e6) for t, c in closes.items() for d in days])
        db.commit()


class PlanAndVerdictPageTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)  # Windows: a page may still hold t.db open
        self.path = Path(self.dir.name) / "t.db"
        seed_setups(self.path)
        self.env = patch.dict(os.environ, {"DB_PATH": str(self.path)})
        self.env.start()
        from trade_ideas.edge import safety

        self.hype = patch.object(safety, "hype_tickers", return_value={})
        self.hype.start()

    def tearDown(self):
        self.hype.stop()
        self.env.stop()
        self.dir.cleanup()

    def test_setups_gives_one_verdict_per_idea_and_folds_warnings(self):
        at = AppTest.from_file(str(ROOT / "trade_ideas/pages/edge/setups_page.py"), default_timeout=60)
        at.session_state["setups_states"] = ["At entry", "Waiting", "Target hit"]
        at.run()
        self.assertEqual(len(at.exception), 0, at.exception)
        table = at.dataframe[0].value
        from trade_ideas.ui.ticker_links import shown

        verdicts = dict(zip(shown(table["ticker"]), table["verdict"]))
        self.assertTrue(verdicts["ANT"].startswith("✅ Take"), verdicts)
        self.assertTrue(verdicts["CAT"].startswith("⚠️ Careful: low reward:risk"), verdicts)
        self.assertTrue(verdicts["BEE"].startswith("⛔ Pass"), verdicts)
        self.assertEqual(shown(table["ticker"]), ["ANT", "CAT", "BEE"])  # take, careful, pass
        self.assertNotIn("catalysts", table.columns)  # folded until asked for

    def test_market_brief_opens_with_todays_top_setups(self):
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
        self.assertEqual(len(at.exception), 0, at.exception)
        self.assertIn("📋 Today", [h.value for h in at.subheader])
        self.assertIn("**🎯 Today's plan**", [m.value for m in at.markdown])
        cards = [m.value for m in at.markdown if m.value.startswith("**#")]
        self.assertEqual(cards[:2], ["**#3 ANT** · long · Waiting", "**#2 CAT** · long · At entry"])
        sizes = [m.value for m in at.markdown if m.value.startswith("Entry **")]
        self.assertTrue(sizes[0].startswith("Entry **100.00** · Stop **95.00**"), sizes)
        self.assertIn("shares**", sizes[0])
        self.assertFalse(any("BEE" in c for c in cards))  # a pass never makes the plan
        self.assertIn("**✅ Take: Waiting, R:R 2.00, no warnings**", [m.value for m in at.markdown])
        self.assertTrue(any("Careful: low reward:risk" in m.value for m in at.markdown))
        shown = " ".join([m.value for m in at.markdown] + [c.value for c in at.caption])
        self.assertNotIn("Verdict(", shown)
        self.assertTrue(any("under your 1.5 minimum" in c.value for c in at.caption))  # the reason, in plain words

    def test_a_card_with_no_stop_names_the_atr_stop_its_size_uses(self):
        import sqlite3

        with sqlite3.connect(self.path) as db:
            db.execute("UPDATE combined_ranking_items SET stop = '' WHERE ticker = 'CAT'")
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
        self.assertEqual(len(at.exception), 0, at.exception)
        cat = next(m.value for m in at.markdown if m.value.startswith("Entry **20.00**"))
        self.assertIn("Stop **—**", cat)
        self.assertRegex(cat, r"Size \*\*[\d,]+ shares\*\* \(risked to a 1.5× ATR stop at [\d.]+; the post gives none\)")

    def test_no_stop_and_no_atr_is_unsized_not_zero_shares(self):
        from trade_ideas.pages.combined import brief_page

        self.assertTrue(brief_page.size_text(None, None, None).startswith("Size: needs an entry and a stop"))
        self.assertEqual(brief_page.size_text(6, 95.0, "post"), "Size **6 shares**")
        self.assertIn("the suggested stop at 110.00", brief_page.size_text(6, 110.0, "suggested"))

    def test_empty_plan_points_to_refresh_all(self):
        os.environ["DB_PATH"] = str(Path(self.dir.name) / "empty.db")
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
        self.assertEqual(len(at.exception), 0, at.exception)
        self.assertTrue(any("No ranked ideas yet" in i.value and "Refresh all" in i.value for i in at.info))


if __name__ == "__main__":
    unittest.main()
