"""TradingView MCP buttons: sign-in storage, the on/off switch, call counting, symbol lookup, watchlist sync,
alerts (create, move, skip), rating and news, error messages, and that nothing calls TradingView unattended.
Every MCP call is mocked: a real call needs your TradingView sign-in on your own PC."""

import contextlib
import json
import os
import re
import tempfile
import unittest
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from trade_ideas.core import local_prefs
from trade_ideas.core import medallion
from trade_ideas.core import tradingview_mcp as tv

ROOT = Path(__file__).resolve().parents[1]
SERVER_TOOLS = ["mcp-tv-search-symbols", "mcp-watchlist-list-watchlists", "mcp-watchlist-get-watchlist",
                "mcp-watchlist-create-watchlist", "mcp-watchlist-add-to-watchlist",
                "mcp-watchlist-remove-from-watchlist", "mcp-tv-create-alert", "mcp-tv-delete-alert",
                "mcp-tv-get-technicals-rating", "mcp-tv-get-news", "mcp-tv-place-paper-order",
                "mcp-tv-close-paper-positions"]


class FakeClient:
    """Answers tool calls from `answers` (name suffix -> data or an Exception) and records them."""

    def __init__(self, answers=None):
        self.answers = answers or {}
        self.calls = []

    async def call_tool(self, name, args):
        self.calls.append((name, args))
        for suffix, answer in self.answers.items():
            if name.replace("-", "_").endswith(suffix):
                answer = answer(args) if callable(answer) else answer
                if isinstance(answer, Exception):
                    raise answer
                return SimpleNamespace(structured_content=answer, content=[], is_error=False)
        return SimpleNamespace(structured_content={}, content=[], is_error=False)

    def names(self):
        return [name for name, _ in self.calls]


class Base(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.dir = Path(directory.name)
        self.path = self.dir / "app.db"
        medallion.connect(self.path).close()
        self.tokens = self.dir / "tradingview_oauth.json"
        patcher = patch.object(tv, "token_path", return_value=self.tokens)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.client = FakeClient()

    def sign_in(self):
        tv.TokenStorage(self.tokens)._write({"tokens": {"access_token": "a", "refresh_token": "r",
                                                        "token_type": "Bearer"}})
        tv.set_enabled(self.path, True)

    def fake_server(self, answers):
        self.client = FakeClient(answers)
        client, path = self.client, self.path

        @asynccontextmanager
        async def fake_open(_path, *, login=tv.CHECK_ONLY, read_timeout_s=0):
            yield tv.Session(client, path, tv.resolve_tools(SERVER_TOOLS))

        patcher = patch.object(tv, "open_session", fake_open)
        patcher.start()
        self.addCleanup(patcher.stop)
        return self.client


class SwitchAndStorage(Base):
    def test_buttons_are_off_until_signed_in_and_switched_on(self):
        self.assertFalse(tv.is_enabled(self.path))
        tv.set_enabled(self.path, True)
        self.assertFalse(tv.is_enabled(self.path), "no sign-in yet")
        self.sign_in()
        self.assertTrue(tv.is_enabled(self.path))
        tv.set_enabled(self.path, False)
        self.assertFalse(tv.is_enabled(self.path))

    def test_switched_off_blocks_every_call_before_any_connection(self):
        self.sign_in()
        tv.set_enabled(self.path, False)
        with patch.object(tv, "open_session", side_effect=AssertionError("must not connect")):
            with self.assertRaises(tv.DisabledError):
                tv.lookup(self.path, "NVDA")
        self.assertEqual(tv.calls_today(self.path), 0)

    def test_disconnect_deletes_tokens_and_turns_buttons_off(self):
        self.sign_in()
        tv.disconnect(self.path)
        self.assertFalse(self.tokens.exists())
        self.assertFalse(tv.is_connected())
        self.assertEqual(local_prefs.get(self.path, tv.ENABLED_PREF), "")

    def test_token_file_round_trip_is_private(self):
        storage = tv.TokenStorage(self.tokens)
        storage._save("client_info", {"client_id": "abc", "redirect_uris": ["http://127.0.0.1:8766/callback"]})
        self.assertEqual(storage.load()["client_info"]["client_id"], "abc")
        if os.name != "nt":
            self.assertEqual(self.tokens.stat().st_mode & 0o777, 0o600)

    def test_token_file_is_encrypted_on_windows(self):
        with patch.object(tv.os, "name", "nt"), patch("trade_ideas.core.env_crypto.encrypt",
                                                      lambda text: "dpapi:" + text[::-1]), \
                patch("trade_ideas.core.env_crypto.decrypt",
                      lambda text: text[len("dpapi:"):][::-1] if text.startswith("dpapi:") else text), \
                patch.object(tv.os, "chmod"):
            storage = tv.TokenStorage(self.tokens)
            storage._save("tokens", {"access_token": "secret"})
            self.assertTrue(self.tokens.read_text().startswith("dpapi:"))
            self.assertNotIn("secret", self.tokens.read_text())
            self.assertEqual(storage.load()["tokens"]["access_token"], "secret")

    def test_damaged_token_file_reads_as_signed_out(self):
        self.tokens.write_text("dpapi:not-base64!!")
        self.assertFalse(tv.is_connected())

    def test_unattended_calls_never_open_a_browser(self):
        with self.assertRaises(tv.NotConnectedError):
            with contextlib.ExitStack():
                import asyncio

                async def go():
                    async with tv.open_session(self.path, login=tv.CHECK_ONLY):
                        pass

                asyncio.run(go())


class ToolsAndErrors(Base):
    def test_server_tool_names_are_found_by_suffix_and_order_tools_never(self):
        found = tv.resolve_tools(SERVER_TOOLS)
        self.assertEqual(found["create_alert"], "mcp-tv-create-alert")
        self.assertEqual(found["add_to_watchlist"], "mcp-watchlist-add-to-watchlist")
        self.assertEqual(set(found), set(tv.TOOLS))
        self.assertFalse(any("paper" in name for name in found.values()))
        self.assertEqual(tv.resolve_tools(["create_alert"])["create_alert"], "create_alert")

    def test_session_refuses_tools_outside_the_list(self):
        self.sign_in()
        client = self.fake_server({})

        async def work(session):
            await session.call("place_paper_order", symbol="NASDAQ:NVDA")

        with self.assertRaises(tv.TradingViewError):
            tv.run(self.path, work)
        self.assertEqual(client.calls, [])

    def test_limit_and_sign_in_errors_get_plain_messages(self):
        self.assertIsInstance(tv.classify("Daily limit reached for your plan"), tv.DailyLimitError)
        self.assertIsInstance(tv.classify("HTTP 429 Too Many Requests"), tv.DailyLimitError)
        self.assertIsInstance(tv.classify("401 Unauthorized"), tv.NotConnectedError)
        self.assertIn("Sign in again", str(tv.classify("invalid_token")))
        other = tv.classify("symbol not found", tool="get_news")
        self.assertEqual(type(other), tv.TradingViewError)
        self.assertIn("get_news", str(other))

    def test_every_call_is_counted_even_a_refused_one(self):
        self.sign_in()
        self.fake_server({"get_technicals_rating": RuntimeError("Daily limit reached"),
                          "search_symbols": [{"symbol": "NVDA", "exchange": "NASDAQ"}]})
        with self.assertRaises(tv.DailyLimitError):
            tv.lookup(self.path, "NVDA", rating=True)
        self.assertEqual(tv.calls_today(self.path), 2)

    def test_budget_note_warns_past_the_daily_limit(self):
        with patch.object(tv, "daily_limit", return_value=3):
            self.assertIsNone(tv.budget_note(self.path, 3))
            self.assertIn("3 left", tv.budget_note(self.path, 4))


class Symbols(Base):
    def test_pick_prefers_the_us_listing_and_strips_highlights(self):
        results = {"symbols": [{"symbol": "<em>SHOP</em>", "exchange": "TSX"},
                               {"symbol": "<em>SHOP</em>", "exchange": "NYSE"},
                               {"symbol": "SHOPX", "exchange": "NASDAQ"}]}
        self.assertEqual(tv.pick_symbol("SHOP", results), "NYSE:SHOP")
        self.assertEqual(tv.pick_symbol("BRK-B", [{"full_name": "NYSE:BRK.B"}]), "NYSE:BRK.B")
        self.assertIsNone(tv.pick_symbol("ZZZZ", results))

    def test_lookups_are_remembered_and_indexes_need_none(self):
        self.sign_in()
        client = self.fake_server({"search_symbols": [{"symbol": "NVDA", "exchange": "NASDAQ"}],
                                   "get_technicals_rating": {"Recommend.All": 0.3}})
        self.assertEqual(tv.lookups_needed(self.path, ["NVDA", "^VIX", "NYSE:IBM"]), ["NVDA"])
        tv.lookup(self.path, "NVDA")
        tv.lookup(self.path, "NVDA")
        self.assertEqual(client.names().count("mcp-tv-search-symbols"), 1)
        self.assertEqual(tv.lookups_needed(self.path, ["NVDA"]), [])


class Watchlist(Base):
    def test_first_send_makes_the_watchlist(self):
        self.sign_in()
        client = self.fake_server({
            "search_symbols": lambda a: [{"symbol": a["query"], "exchange": "NASDAQ"}],
            "list_watchlists": [{"id": 7, "name": "Other"}],
            "create_watchlist": {"id": 42, "name": "Trading app plan"},
        })
        result = tv.sync_watchlist(self.path, ["NVDA", "AMD"], "Trading app plan")
        self.assertTrue(result["created"])
        self.assertEqual(result["added"], ["NASDAQ:NVDA", "NASDAQ:AMD"])
        self.assertEqual(client.calls[-1], ("mcp-watchlist-create-watchlist",
                                            {"name": "Trading app plan", "symbols": ["NASDAQ:NVDA", "NASDAQ:AMD"]}))
        self.assertEqual(result["calls"], 4)
        self.assertLessEqual(result["calls"], tv.watchlist_calls(self.path, ["NVDA", "AMD"], prune=False) + 2)
        self.assertEqual(json.loads(local_prefs.get(self.path, tv.WATCHLIST_PREF))["id"], "42")

    def test_later_send_adds_only_new_symbols_and_prunes_when_asked(self):
        self.sign_in()
        local_prefs.put(self.path, tv.WATCHLIST_PREF, json.dumps({"name": "Plan", "id": "42"}))
        for ticker, symbol in (("NVDA", "NASDAQ:NVDA"), ("AMD", "NASDAQ:AMD")):
            tv._remember_symbol(self.path, ticker, symbol)
        client = self.fake_server({"get_watchlist": {"id": 42, "symbols": ["NASDAQ:NVDA", "NYSE:OLD"]}})
        result = tv.sync_watchlist(self.path, ["NVDA", "AMD"], "Plan", prune=True)
        self.assertEqual(result["added"], ["NASDAQ:AMD"])
        self.assertEqual(result["removed"], ["NYSE:OLD"])
        self.assertEqual(client.names(), ["mcp-watchlist-get-watchlist", "mcp-watchlist-add-to-watchlist",
                                          "mcp-watchlist-remove-from-watchlist"])
        self.assertLessEqual(result["calls"], tv.watchlist_calls(self.path, ["NVDA", "AMD"], prune=True))

    def test_watchlist_deleted_in_tradingview_is_found_again_by_name(self):
        self.sign_in()
        local_prefs.put(self.path, tv.WATCHLIST_PREF, json.dumps({"name": "Plan", "id": "42"}))
        tv._remember_symbol(self.path, "NVDA", "NASDAQ:NVDA")
        client = self.fake_server({"get_watchlist": RuntimeError("watchlist not found"),
                                   "list_watchlists": {"watchlists": []},
                                   "create_watchlist": {"id": 99}})
        result = tv.sync_watchlist(self.path, ["NVDA"], "Plan")
        self.assertTrue(result["created"])
        self.assertEqual(result["id"], "99")
        self.assertIn("mcp-watchlist-list-watchlists", client.names())


class Alerts(Base):
    def test_levels_cross_the_way_that_matters(self):
        long_open = tv.trade_levels("NVDA", "long", 100, 95, 112, filled=True)
        self.assertEqual([(lv.kind, lv.condition) for lv in long_open], [("stop", "cross_down"),
                                                                        ("target", "cross_up")])
        short_waiting = tv.trade_levels("TSLA", "short", 200, 210, 180, filled=False)
        self.assertEqual([(lv.kind, lv.condition) for lv in short_waiting],
                         [("entry", "cross"), ("stop", "cross_up"), ("target", "cross_down")])
        self.assertEqual(tv.trade_levels("X", None, None, None, None, filled=False), [])
        self.assertIn("NVDA long stop", long_open[0].name)

    def test_create_then_skip_then_move(self):
        self.sign_in()
        tv._remember_symbol(self.path, "NVDA", "NASDAQ:NVDA")
        ids = iter(range(100, 200))
        client = self.fake_server({"create_alert": lambda a: {"alert_id": next(ids), "status": "starting"}})
        levels = tv.trade_levels("NVDA", "long", 100, 95, 112, filled=True)
        self.assertEqual([a["action"] for a in tv.alert_actions(self.path, levels)], ["create", "create"])
        self.assertEqual(tv.alert_calls(self.path, tv.alert_actions(self.path, levels)), 2)
        first = tv.apply_alerts(self.path, levels)
        self.assertEqual(len(first["done"]), 2)
        stop_call = client.calls[0][1]
        self.assertEqual((stop_call["symbol"], stop_call["price"], stop_call["condition"]), ("NASDAQ:NVDA", 95.0,
                                                                                            "cross_down"))
        self.assertTrue(stop_call["auto_deactivate"])
        self.assertTrue(stop_call["expiration"].endswith("Z"))

        again = tv.alert_actions(self.path, levels)
        self.assertEqual([a["calls"] for a in again], [0, 0])
        self.assertEqual(tv.apply_alerts(self.path, levels)["calls"], 0)

        moved = tv.trade_levels("NVDA", "long", 100, 97, 112, filled=True)
        actions = tv.alert_actions(self.path, moved)
        self.assertEqual(actions[0]["action"], "move from 95.00")
        self.assertEqual(tv.alert_calls(self.path, actions), 2)
        client.calls.clear()
        result = tv.apply_alerts(self.path, moved)
        self.assertEqual(client.names(), ["mcp-tv-delete-alert", "mcp-tv-create-alert"])
        self.assertEqual(client.calls[0][1], {"alert_ids": [100]})
        self.assertEqual(result["calls"], 2)
        self.assertEqual(tv.existing_alerts(self.path)["NVDA|long|stop"]["price"], 97.0)

    def test_daily_limit_stops_the_rest_and_reports_what_was_set(self):
        self.sign_in()
        tv._remember_symbol(self.path, "NVDA", "NASDAQ:NVDA")
        answers = iter([{"alert_id": 1}, RuntimeError("Daily limit reached")])
        client = self.fake_server({"create_alert": lambda a: next(answers)})
        levels = tv.trade_levels("NVDA", "long", 100, 95, 112, filled=False)  # entry, stop, target
        result = tv.apply_alerts(self.path, levels)
        self.assertEqual([lv.kind for lv in result["done"]], ["entry"])
        self.assertIn("limit", result["stopped"])
        self.assertEqual(len(client.calls), 2, "the third alert isn't tried after the refusal")

    def test_ticker_tradingview_cannot_find_is_reported(self):
        self.sign_in()
        self.fake_server({"search_symbols": []})
        result = tv.apply_alerts(self.path, tv.trade_levels("ZZZZ", "long", 10, 9, 12, filled=True))
        self.assertEqual(result["missing"], ["ZZZZ"])
        self.assertEqual(result["done"], [])


class RatingAndNews(Base):
    def test_rating_labels_and_readings(self):
        summary = tv.summarize_rating({"Recommend.All": 0.62, "Recommend.MA": 0.2, "Recommend.Other": -0.3,
                                       "RSI": 61.234, "ADX": 25})
        self.assertEqual(summary["ratings"], {"Summary": "Strong buy", "Moving averages": "Buy",
                                              "Oscillators": "Sell"})
        self.assertEqual(summary["readings"]["RSI"], 61.23)
        self.assertEqual(tv.rating_label(0.0), "Neutral")
        self.assertEqual(tv.rating_label(-0.8), "Strong sell")

    def test_lookup_reads_tradingviews_real_answer_shapes(self):
        # Shapes as TradingView's server answered on 2026-12-21: every answer inside {"data": ..., "success": true},
        # search results carry "EXCHANGE:TICKER" in "symbol", and the rating's labels are words under "summary".
        self.sign_in()
        search = {"data": {"count": 3, "symbols": [
            {"description": "NVIDIA Corporation", "exchange": "Pyth", "symbol": "PYTH:NVDA", "type": "stock"},
            {"description": "NVIDIA Corporation", "exchange": "NASDAQ", "symbol": "NASDAQ:NVDA", "type": "stock"},
            {"description": "NVIDIA Corporation", "exchange": "TSX", "symbol": "TSX:NVDA", "type": "dr"}]},
            "success": True}
        rating = {"data": {"interval": "1D", "moving_averages": {"ema10": 134.85, "sma200": 198.75},
                           "oscillators": {"rsi": 46.287, "adx": 39.03}, "price": 141.53,
                           "summary": {"ma": "SELL", "other": "BUY", "recommendation": "NEUTRAL", "value": -0.04},
                           "symbol": "NASDAQ:NVDA"}, "success": True}
        self.fake_server({"search_symbols": search, "get_technicals_rating": rating})
        result = tv.lookup(self.path, "NVDA")
        self.assertEqual(result["symbol"], "NASDAQ:NVDA")
        self.assertEqual(result["rating"]["ratings"], {"Summary": "Neutral", "Moving averages": "Sell",
                                                       "Oscillators": "Buy"})
        self.assertEqual(result["rating"]["readings"]["rsi"], 46.29)
        self.assertNotIn("value", result["rating"]["readings"])  # the summary score isn't shown as a reading

    def test_a_refused_call_in_the_envelope_is_an_error(self):
        self.sign_in()
        tv._remember_symbol(self.path, "NVDA", "NASDAQ:NVDA")
        self.fake_server({"get_technicals_rating": {"success": False, "error": "Daily limit reached"}})
        with self.assertRaises(tv.TradingViewError):
            tv.lookup(self.path, "NVDA")

    def test_sign_in_requests_carry_a_user_agent(self):
        import asyncio

        request = SimpleNamespace(headers={"host": "www.tradingview.com", "mcp-protocol-version": "2026-07-28"})
        asyncio.run(tv._identify(request))
        self.assertEqual(request.headers["user-agent"], tv.USER_AGENT)  # TradingView's firewall 403s without one
        request = SimpleNamespace(headers={"user-agent": "keep-me"})
        asyncio.run(tv._identify(request))
        self.assertEqual(request.headers["user-agent"], "keep-me")

    def test_news_headlines_keep_only_https_links(self):
        news = tv.headlines({"news": [
            {"title": "NVDA beats", "provider": "Reuters", "published": 1766300000, "storyPath": "/news/abc"},
            {"title": "Odd", "provider": "X", "published": "bad", "link": "javascript:alert(1)"},
        ]}, 5)
        self.assertEqual(news[0]["link"], "https://www.tradingview.com/news/abc")
        self.assertEqual(news[1]["link"], "")

    def test_lookup_uses_one_call_per_button(self):
        self.sign_in()
        tv._remember_symbol(self.path, "NVDA", "NASDAQ:NVDA")
        client = self.fake_server({"get_news": {"news": [{"title": "t", "link": "https://x.test/n"}]}})
        self.assertEqual(tv.lookup_calls(self.path, "NVDA", rating=False, news=True), 1)
        result = tv.lookup(self.path, "NVDA", rating=False, news=True)
        self.assertEqual(client.names(), ["mcp-tv-get-news"])
        self.assertEqual(result["news"][0]["title"], "t")


class OnlyOnAPress(unittest.TestCase):
    def test_only_the_buttons_module_and_the_cli_call_tradingview(self):
        """Refresh all, the schedule, alerts and pages reach TradingView only through tradingview_ui's buttons."""
        users = []
        for file in (ROOT / "trade_ideas").rglob("*.py"):
            text = file.read_text(encoding="utf-8")
            # The module itself, not the [tradingview_mcp] settings section or settings.tradingview_mcp().
            if re.search(r"import tradingview_mcp|core\.tradingview_mcp|tradingview_mcp\.py", text):
                users.append(file.relative_to(ROOT).as_posix())
        self.assertEqual(sorted(users), ["trade_ideas/core/tradingview_mcp.py", "trade_ideas/ui/tradingview_ui.py"])
        for unattended in ("combined/refresh_all.py", "combined/auto_pipeline.py", "combined/alerts.py",
                           "core/bg_jobs.py"):
            self.assertNotIn("tradingview_ui", (ROOT / "trade_ideas" / unattended).read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()


def _plan_page(db: str, tokens: str) -> None:
    from pathlib import Path
    from unittest.mock import patch

    import pandas as pd

    from trade_ideas.core import tradingview_mcp as tv
    from trade_ideas.ui import tradingview_ui

    def fake_apply(path, levels):
        return {"done": levels, "failed": [], "missing": [], "stopped": None, "calls": len(levels)}

    trades = pd.DataFrame([{"ticker": "AMD", "side": "long", "entry": 150.0, "stop": 140.0, "target": 175.0,
                            "status": "open"}])
    with patch.object(tv, "token_path", return_value=Path(tokens)), patch.object(tv, "apply_alerts", fake_apply):
        tradingview_ui.plan_panel(Path(db), [{"ticker": "NVDA", "side": "long", "entry": 100.0, "stop": 95.0,
                                              "target": 112.0, "filled": False}], trades)


def _lookup_page(db: str, tokens: str) -> None:
    from pathlib import Path
    from unittest.mock import patch

    from trade_ideas.core import tradingview_mcp as tv
    from trade_ideas.ui import tradingview_ui

    with patch.object(tv, "token_path", return_value=Path(tokens)):
        tradingview_ui.lookup_panel(Path(db), "NVDA")


class Pages(Base):
    def app(self, page):
        from streamlit.testing.v1 import AppTest

        return AppTest.from_function(page, args=(str(self.path), str(self.tokens)), default_timeout=30)

    def test_nothing_shows_while_the_buttons_are_off(self):
        at = self.app(_plan_page).run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.expander), 0)
        self.assertEqual(len(at.button), 0)

    def test_plan_panel_lists_alerts_then_creates_them_on_the_press(self):
        self.sign_in()
        at = self.app(_plan_page).run()
        self.assertFalse(at.exception, at.exception)
        labels = [b.label for b in at.button]
        self.assertIn("Send 2 tickers to “Trading app plan”", labels)
        self.assertIn("Create 5 alerts in TradingView", labels)  # NVDA entry/stop/target + AMD stop/target
        self.assertEqual(tv.calls_today(self.path), 0, "showing the panel makes no call")
        next(b for b in at.button if b.label.startswith("Create")).click().run()
        self.assertFalse(at.exception, at.exception)
        self.assertTrue(any("Set 5 alerts" in s.value for s in at.success))

    def test_lookup_panel_waits_for_a_press(self):
        self.sign_in()
        at = self.app(_lookup_page).run()
        self.assertFalse(at.exception, at.exception)
        self.assertEqual([b.label for b in at.button], ["Technical rating (2 calls)", "News (2 calls)"])
        self.assertEqual(tv.calls_today(self.path), 0)
