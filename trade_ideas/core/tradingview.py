"""TradingView chart links: open a ticker's chart in your own TradingView account (signed in in your browser).

Only a link is built; the app never signs in to TradingView or reads anything from it. Screener exports from
TradingView are read by ``trade_ideas.core.morningstar`` (the same upload as Schwab's)."""

from __future__ import annotations

import re
from urllib.parse import quote

_SYMBOL = re.compile(r"^[A-Z0-9.\-]{1,12}$")
# Yahoo-style symbols the app stores -> TradingView's names for the same market.
_SPECIAL = {"^VIX": "CBOE:VIX", "^TNX": "TVC:TNX", "^GSPC": "SP:SPX", "^NDX": "NASDAQ:NDX", "BTC-USD": "BITSTAMP:BTCUSD"}


def chart_url(symbol: object) -> str | None:
    """https://www.tradingview.com/chart/?symbol=NVDA, or None for something that isn't a ticker.
    A class share like BRK-B becomes BRK.B, TradingView's spelling."""
    text = str(symbol or "").strip().upper()
    if text in _SPECIAL:
        return f"https://www.tradingview.com/chart/?symbol={quote(_SPECIAL[text], safe='')}"
    if not _SYMBOL.match(text):
        return None
    return f"https://www.tradingview.com/chart/?symbol={quote(text.replace('-', '.'), safe='.')}"


def md_link(symbol: object, label: str = "📈 chart") -> str:
    """A markdown link to the chart, or "" when there's no chart for it."""
    url = chart_url(symbol)
    return f"[{label}]({url})" if url else ""
