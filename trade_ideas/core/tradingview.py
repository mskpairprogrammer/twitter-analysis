"""TradingView chart links: open a ticker's chart in your own TradingView account (signed in in your browser).

Only a link is built; the app never signs in to TradingView or reads anything from it. Screener exports from
TradingView are read by ``trade_ideas.core.morningstar`` (the same upload as Schwab's)."""

from __future__ import annotations

import re
from urllib.parse import quote

_SYMBOL = re.compile(r"^[A-Z0-9.\-]{1,12}$")
_CHART = "https://www.tradingview.com/chart/?symbol="
# The app's tickers -> TradingView's name for the same market (each checked against TradingView's symbol search).
_SPECIAL = {
    # Yahoo-style symbols the app stores
    "^VIX": "CBOE:VIX", "^TNX": "TVC:TNX", "^GSPC": "SP:SPX", "^NDX": "NASDAQ:NDX", "BTC-USD": "CRYPTO:BTCUSD",
    # indexes (market_data.yahoo_symbol maps the same names to Yahoo's)
    "SPX": "SP:SPX", "NDX": "NASDAQ:NDX", "DJI": "TVC:DJI", "RUT": "TVC:RUT", "VIX": "CBOE:VIX", "DXY": "TVC:DXY",
    "TNX": "TVC:TNX", "DE40": "XETR:DAX", "NIFTY": "NSE:NIFTY", "BANKNIFTY": "NSE:BANKNIFTY", "IBEX35": "BME:IBC",
    "UK100": "TVC:UKX", "JP225": "TVC:NI225", "US03MY": "TVC:US03MY", "US10Y": "TVC:US10Y",
}
# Continuous futures (NQ_F) -> the exchange TradingView lists the front month on.
_FUTURES = {"ES": "CME_MINI", "NQ": "CME_MINI", "RTY": "CME_MINI", "MES": "CME_MINI", "MNQ": "CME_MINI",
            "YM": "CBOT_MINI", "MYM": "CBOT_MINI", "ZN": "CBOT", "ZB": "CBOT", "ZF": "CBOT", "ZT": "CBOT",
            "ZC": "CBOT", "ZS": "CBOT", "ZW": "CBOT", "CL": "NYMEX", "NG": "NYMEX", "BZ": "NYMEX", "PL": "NYMEX",
            "RB": "NYMEX", "HO": "NYMEX", "GC": "COMEX", "SI": "COMEX", "HG": "COMEX", "MGC": "COMEX"}
_CURRENCIES = {"USD", "EUR", "JPY", "GBP", "AUD", "NZD", "CAD", "CHF", "CNH", "CNY", "HKD", "SGD", "SEK", "NOK",
               "MXN", "ZAR", "TRY", "INR"}


def tv_symbol(symbol: object) -> str | None:
    """TradingView's name for one of the app's tickers: NVDA, CRYPTO:BTCUSD, CME_MINI:NQ1!, FX:EURUSD, SP:SPX.
    None for something that isn't a ticker."""
    text = str(symbol or "").strip().lstrip("$").upper()
    if text in _SPECIAL:
        return _SPECIAL[text]
    if text.endswith(".X") and len(text) > 2:  # crypto as Stocktwits writes it
        return f"CRYPTO:{text[:-2]}USD"
    if text.endswith("_F") and len(text) > 2:  # continuous futures
        root = text[:-2]
        return f"{_FUTURES[root]}:{root}1!" if root in _FUTURES else f"{root}1!"
    if len(text) == 6 and text[:3] in _CURRENCIES and text[3:] in _CURRENCIES and text[:3] != text[3:]:
        return f"FX:{text}"
    if not _SYMBOL.match(text):
        return None
    return text.replace("-", ".")  # a class share like BRK-B is BRK.B on TradingView


def chart_url(symbol: object) -> str | None:
    """https://www.tradingview.com/chart/?symbol=NVDA, or None for something that isn't a ticker."""
    name = tv_symbol(symbol)
    return f"{_CHART}{quote(name, safe='.')}" if name else None


def md_link(symbol: object, label: str = "📈 chart") -> str:
    """A markdown link to the chart, or "" when there's no chart for it."""
    url = chart_url(symbol)
    return f"[{label}]({url})" if url else ""
