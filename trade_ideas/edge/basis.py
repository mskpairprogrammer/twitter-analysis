"""What a call is based on: a chart, a catalyst, options flow, several of these, or nothing stated.

Signal lab splits results by this label (feature ``basis``), so the app can test on your own authors
whether chart-based calls do better or worse than calls built on news or options positioning,
instead of taking anyone's word for it.

The label comes from words in the post, so it covers every stored call at no cost and needs no
re-review. It is a rough reading: a post that mentions earnings in passing counts as a catalyst.
"""

from __future__ import annotations

import re
from typing import Iterable

BUCKETS = ("chart", "catalyst", "options flow", "mixed", "unclear", "video")

_WORDS = {
    "chart": [
        r"break ?outs?", r"break ?downs?", r"breaking (?:out|down)", r"support", r"resistance", r"trend ?lines?",
        r"wedges?", r"(?:bull|bear) flags?", r"pennants?", r"triangles?", r"channels?", r"cup (?:and|&|n) handle",
        r"head (?:and|&) shoulders", r"double (?:top|bottom)", r"moving averages?", r"\d{1,3} ?[ds]?ma",
        r"\d{1,3} ?ema", r"[ed]ma ?\d{1,3}", r"ema", r"sma", r"rsi", r"macd", r"fib(?:onacci)?s?", r"vwap",
        r"gap (?:fill|up|down)", r"higher lows?", r"lower highs?", r"consolidat\w*", r"bases?", r"charts?",
        r"patterns?", r"re-?test\w*", r"overbought", r"oversold", r"golden cross", r"death cross",
        r"bounce\w* off", r"reclaim\w*", r"neckline", r"demand zone", r"supply zone", r"key level",
    ],
    "catalyst": [
        r"earnings", r"guidance", r"revenue", r"eps", r"fda", r"pdufa", r"approvals?", r"trials?", r"contracts?",
        r"deals?", r"merger", r"acquisitions?", r"acquir\w+", r"buyout", r"upgrade[sd]?", r"downgrade[sd]?",
        r"price targets?", r"analysts?", r"partnerships?", r"news", r"ceo", r"insider\w*", r"buybacks?",
        r"dividends?", r"launch\w*", r"conference", r"readout", r"catalysts?", r"report\w*", r"quarter",
        r"tariffs?", r"fed", r"cpi", r"rate cuts?", r"valuation", r"undervalued", r"fundamentals?",
    ],
    "options flow": [
        r"calls", r"puts", r"sweeps?", r"unusual (?:options|activity)", r"options? flow", r"flow",
        r"open interest", r"gamma", r"gex", r"dark ?pool", r"block trades?", r"premium", r"implied vol\w*",
        r"\biv\b", r"short interest", r"squeeze", r"max pain", r"call walls?", r"put walls?", r"0dte",
        r"contracts bought", r"whales?",
    ],
}
_PATTERNS = {name: re.compile(r"(?<![\w$])(?:" + "|".join(words) + r")(?!\w)", re.IGNORECASE)
             for name, words in _WORDS.items()}
_EARNINGS_SHORT = re.compile(r"(?<!\w)ER(?!\w)")  # "ER" only in capitals: "er" is too common


def classify(text: object) -> str:
    """``chart``, ``catalyst``, ``options flow``, ``mixed`` (two or more) or ``unclear`` (none)."""
    if not isinstance(text, str) or not text.strip():
        return "unclear"
    found = {name for name, pattern in _PATTERNS.items() if pattern.search(text)}
    if _EARNINGS_SHORT.search(text):
        found.add("catalyst")
    if not found:
        return "unclear"
    return found.pop() if len(found) == 1 else "mixed"


def classify_all(texts: Iterable[object]) -> list[str]:
    return [classify(t) for t in texts]
