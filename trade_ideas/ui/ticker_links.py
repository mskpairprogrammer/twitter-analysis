"""Click a ticker in any table to open its chart in TradingView.

``install()`` (called once per run by app.py) wraps ``st.dataframe``: a column named ``ticker`` or ``symbol``
with at least one ticker in it becomes a link column. Each cell still shows its text; a ticker's link is
TradingView's chart for it (``trade_ideas.core.tradingview.tv_symbol`` maps crypto, futures, forex and indexes to
TradingView's names). Text that isn't a ticker (a reviewer's "micron", a summary row like "Overall") stays as it
is and its link goes nowhere (``#text``). A column the page already configures as something other than plain
text is left alone.

Only a link is built: the app never calls TradingView for it. The chart opens in your browser with your own
TradingView sign-in.
"""

from __future__ import annotations

import functools
from typing import Any

import pandas as pd
import streamlit as st

from trade_ideas.core import tradingview

COLUMNS = ("ticker", "symbol")
# The URL ends with "#<ticker>" (TradingView ignores the fragment) so the cell can show the ticker itself.
DISPLAY = r"#(.+)$"
_WRAPPED = "_ticker_links_wrapped"


def _is_ticker(value: Any) -> bool:
    """Tickers are written in capitals ($PLTR counts); a word like "Overall", "micron" or "Nasdaq 100" isn't one."""
    if not isinstance(value, str):
        return False
    text = value.strip().lstrip("$")
    return (bool(text) and text == text.upper() and " " not in text and any(ch.isalpha() for ch in text)
            and tradingview.chart_url(text) is not None)


def _cell(value: Any) -> Any:
    """A ticker -> its chart URL ending in #<text>; other text -> "#<text>" (shown as is, a link to nowhere)."""
    if not isinstance(value, str) or not value.strip():
        return value
    text = value.strip()
    return f"{tradingview.chart_url(text.lstrip('$'))}#{text}" if _is_ticker(text) else f"#{text}"


def shown(values: Any) -> list[Any]:
    """What the cells of a (possibly linked) column show: the text after "#" for a link, else the value."""
    return [v.rpartition("#")[2] if isinstance(v, str) and "#" in v else v for v in values]


def _plain(config: Any) -> bool:
    """Whether the page left this column as text (no config, a label, or a TextColumn)."""
    if config is None or isinstance(config, str):
        return True
    kind = (config.get("type_config") or {}).get("type") if isinstance(config, dict) else None
    return kind in (None, "text")


def link_frame(data: Any, column_config: dict | None) -> tuple[Any, dict | None]:
    """(data, column_config) with ticker columns turned into TradingView links; unchanged when there are none."""
    if not isinstance(data, pd.DataFrame) or data.empty:
        return data, column_config
    config = dict(column_config or {})
    linked = None
    for column in COLUMNS:
        if column not in data.columns or not _plain(config.get(column)):
            continue
        values = data[column]
        if not (values.dtype == object or pd.api.types.is_string_dtype(values)) or not any(_is_ticker(v) for v in values):
            continue
        if linked is None:
            linked = data.copy()
        linked[column] = values.map(_cell)
        label = config.get(column)
        label = label if isinstance(label, str) else (label or {}).get("label") or column
        help_text = (config.get(column) or {}).get("help") if isinstance(config.get(column), dict) else None
        config[column] = st.column_config.LinkColumn(
            label, display_text=DISPLAY, help=help_text or "Opens the chart in TradingView",
        )
    if linked is None:
        return data, column_config
    return linked, config


def install() -> None:
    """Wrap st.dataframe once per process; safe to call on every run."""
    original = st.dataframe
    if getattr(original, _WRAPPED, False):
        return

    @functools.wraps(original)
    def dataframe(data: Any = None, *args: Any, **kwargs: Any):
        try:
            data, kwargs["column_config"] = link_frame(data, kwargs.get("column_config"))
        except Exception:  # noqa: BLE001 - a link is a nicety; the table must always render
            pass
        if kwargs.get("column_config") is None:
            kwargs.pop("column_config", None)
        return original(data, *args, **kwargs)

    setattr(dataframe, _WRAPPED, True)
    st.dataframe = dataframe
