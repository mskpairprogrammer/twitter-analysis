import unittest
from pathlib import Path

import pandas as pd
import streamlit as st
from streamlit.testing.v1 import AppTest

from trade_ideas.core import tradingview
from trade_ideas.ui import ticker_links

ROOT = Path(__file__).resolve().parents[1]


class ChartNameTests(unittest.TestCase):
    def test_every_market_gets_tradingviews_own_name(self):
        cases = {"NVDA": "NVDA", "BRK-B": "BRK.B", "$tsla": "TSLA", "BTC.X": "CRYPTO:BTCUSD",
                 "NQ_F": "CME_MINI:NQ1!", "YM_F": "CBOT_MINI:YM1!", "CL_F": "NYMEX:CL1!", "GC_F": "COMEX:GC1!",
                 "EURUSD": "FX:EURUSD", "SPX": "SP:SPX", "DE40": "XETR:DAX", "NIFTY": "NSE:NIFTY",
                 "^VIX": "CBOE:VIX", "BTC-USD": "CRYPTO:BTCUSD"}
        for ticker, name in cases.items():
            self.assertEqual(tradingview.tv_symbol(ticker), name, ticker)
        self.assertEqual(tradingview.chart_url("NQ_F"), "https://www.tradingview.com/chart/?symbol=CME_MINI%3ANQ1%21")
        self.assertIsNone(tradingview.chart_url("not a ticker"))


class LinkFrameTests(unittest.TestCase):
    def test_a_ticker_column_becomes_links_that_still_show_the_ticker(self):
        frame = pd.DataFrame({"ticker": ["NVDA", "BTC.X", None], "calls": [3, 2, 1]})
        linked, config = ticker_links.link_frame(frame, {"calls": st.column_config.NumberColumn("Calls")})
        self.assertEqual(linked["ticker"][0], "https://www.tradingview.com/chart/?symbol=NVDA#NVDA")
        self.assertEqual(linked["ticker"][1], "https://www.tradingview.com/chart/?symbol=CRYPTO%3ABTCUSD#BTC.X")
        self.assertTrue(pd.isna(linked["ticker"][2]))
        self.assertEqual(config["ticker"]["type_config"]["type"], "link")
        self.assertEqual(config["ticker"]["type_config"]["display_text"], ticker_links.DISPLAY)
        self.assertEqual(config["calls"]["label"], "Calls")  # other columns keep their config
        self.assertEqual(frame["ticker"][0], "NVDA")  # the caller's frame isn't changed

    def test_labels_and_help_carry_over(self):
        frame = pd.DataFrame({"symbol": ["AAPL"]})
        _, config = ticker_links.link_frame(frame, {"symbol": st.column_config.TextColumn("Ticker", help="h")})
        self.assertEqual((config["symbol"]["label"], config["symbol"]["help"]), ("Ticker", "h"))
        _, config = ticker_links.link_frame(frame, {"symbol": "Sym"})
        self.assertEqual(config["symbol"]["label"], "Sym")

    def test_text_that_isnt_a_ticker_still_shows_but_links_nowhere(self):
        raw = pd.DataFrame({"ticker": ["$PLTR", "micron", "Nasdaq 100", "Overall"]})
        linked, _ = ticker_links.link_frame(raw, None)
        self.assertEqual(list(linked["ticker"]), ["https://www.tradingview.com/chart/?symbol=PLTR#$PLTR",
                                                  "#micron", "#Nasdaq 100", "#Overall"])
        words = pd.DataFrame({"ticker": ["Overall", "micron"]})
        self.assertIs(ticker_links.link_frame(words, None)[0], words)  # no ticker at all: not a link column

    def test_configured_columns_are_left_alone(self):
        styled = pd.DataFrame({"ticker": ["NVDA"]})
        config = {"ticker": st.column_config.LinkColumn("t")}
        self.assertIs(ticker_links.link_frame(styled, config)[1], config)
        self.assertIs(ticker_links.link_frame(pd.DataFrame(), None)[0].__class__, pd.DataFrame)
        self.assertEqual(ticker_links.link_frame([1, 2], None), ([1, 2], None))


class InAppTests(unittest.TestCase):
    def test_the_app_shows_linked_tickers_in_tables(self):
        script = """
import pandas as pd
import streamlit as st
from trade_ideas.ui import ticker_links
ticker_links.install()
ticker_links.install()
st.dataframe(pd.DataFrame({"ticker": ["NVDA", "NQ_F"], "n": [1, 2]}), hide_index=True)
st.dataframe(pd.DataFrame({"name": ["x"]}))
"""
        at = AppTest.from_string(script, default_timeout=30)
        at.run()
        self.assertEqual(len(at.exception), 0, at.exception)
        self.assertEqual(list(at.dataframe[0].value["ticker"]),
                         ["https://www.tradingview.com/chart/?symbol=NVDA#NVDA",
                          "https://www.tradingview.com/chart/?symbol=CME_MINI%3ANQ1%21#NQ_F"])
        self.assertEqual(list(at.dataframe[1].value["name"]), ["x"])


if __name__ == "__main__":
    unittest.main()
