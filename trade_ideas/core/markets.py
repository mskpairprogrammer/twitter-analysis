"""One name per market across X, Stocktwits and YouTube, so their calls can be compared.

Posts name the same market several ways (SPY, SPX, ES_F; BTC, BTC.X), and YouTube summaries use one
symbol per instrument (SPX, GOLD, BTC; see ``yt_summary.ALIASES``). ``market_of`` maps a post ticker
to that shared symbol; single stocks stay as they are. A call keeps its own ticker for pricing.

Only unambiguous tickers are merged: plain ES, CL, GC, SI, USD and GOLD are also stocks or ETFs
(Eversource, Colgate, ...), so posts with those keep their own row.
"""

from __future__ import annotations

POST_ALIASES: dict[str, tuple[str, ...]] = {
    "SPX": ("SPX", "SPY", "ES_F", "/ES", "VOO", "IVV", "SPXL", "UPRO"),
    "NDX": ("NDX", "QQQ", "NQ_F", "/NQ", "TQQQ", "QQQM"),
    "RUT": ("RUT", "IWM", "RTY_F", "/RTY", "TNA"),
    "DJI": ("DJI", "DIA", "YM_F", "/YM"),
    "GOLD": ("GLD", "IAU", "XAUUSD", "GC_F", "/GC"),
    "SILVER": ("SLV", "XAGUSD", "SI_F", "/SI"),
    "OIL": ("USO", "CL_F", "/CL", "WTI", "BZ_F"),
    "BTC": ("BTC", "BTC.X", "BTCUSD", "BITCOIN", "IBIT"),
    "ETH": ("ETH", "ETH.X", "ETHUSD", "ETHA"),
    "DXY": ("DXY", "UUP"),
    "US10Y": ("TNX", "US10Y"),
    "VIX": ("VIX", "VXX", "UVXY"),
}
_POST = {ticker: market for market, tickers in POST_ALIASES.items() for ticker in tickers}

# The ticker a YouTube view is priced on (Yahoo has bars for these; see market_data.yahoo_symbol).
PRICED_AS = {"SPX": "SPX", "NDX": "NDX", "RUT": "RUT", "DJI": "DJI", "VIX": "VIX", "GOLD": "GLD",
             "SILVER": "SLV", "OIL": "USO", "BTC": "BTC.X", "ETH": "ETH.X", "DXY": "DXY", "US10Y": "TNX"}

NAMES = {"SPX": "S&P 500", "NDX": "Nasdaq 100", "RUT": "Russell 2000", "DJI": "Dow", "GOLD": "Gold",
         "SILVER": "Silver", "OIL": "Oil", "BTC": "Bitcoin", "ETH": "Ethereum", "DXY": "US dollar",
         "US10Y": "10-year yield", "VIX": "VIX"}


def market_of(ticker: object) -> str:
    """The shared market symbol for a post ticker: SPY, SPX and ES_F are all SPX; stocks are unchanged."""
    clean = str(ticker or "").strip().lstrip("$#").upper()
    return _POST.get(clean, clean)


def priced_as(symbol: str) -> str:
    """The ticker to price a YouTube view on: GOLD is priced as GLD, stocks as themselves."""
    return PRICED_AS.get(symbol, symbol)


def label(market: str) -> str:
    """Display name: "S&P 500" for SPX, the ticker for stocks."""
    return NAMES.get(market, market)
