"""Pure pandas helpers for period selection and gold-layer aggregation."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from datetime import date, datetime, timedelta, timezone
from functools import lru_cache
from zoneinfo import ZoneInfo

import pandas as pd

PERIODS = ["Today", "Last 3 days", "Last 7 days", "Last 30 days", "All time", "Custom"]
DEFAULT_PERIOD = "Last 3 days"  # covers the previous session even early in the morning
_PERIOD_LOOKUP = {name.lower(): name for name in PERIODS}
_MOVER_ORDER = {"flipped": 0, "new": 1, "shifted": 2}


def _parse_iso_date(value: str | None) -> date | None:
    if not value:
        return None
    try:
        return date.fromisoformat(value.strip())
    except ValueError:
        return None


def parse_query_params(
    params: Mapping[str, str],
    today: date,
    earliest: date | None = None,
) -> tuple[str, tuple[date, date] | None]:
    """Read ?start=YYYY-MM-DD&end=YYYY-MM-DD (or ?period=...) from URL query params."""
    start = _parse_iso_date(params.get("start"))
    end = _parse_iso_date(params.get("end"))
    if start is not None or end is not None:
        if start is not None and end is not None:
            low, high = sorted((start, end))
            return "Custom", (low, high)
        if start is not None:
            return "Custom", (start, max(start, today))
        # Only end provided: start from earliest available post (or end itself).
        low = min(earliest, end) if earliest is not None else end
        return "Custom", (low, end)

    raw_period = (params.get("period") or "").strip().lower()
    if raw_period in _PERIOD_LOOKUP:
        return _PERIOD_LOOKUP[raw_period], None
    return DEFAULT_PERIOD, None


def resolve_range(
    period: str, today: date, custom: tuple[date, date] | None = None
) -> tuple[str, str]:
    """Inclusive (start, end) ISO dates for a dashboard period."""
    if period == "Today":
        start = end = today
    elif period == "Last 3 days":
        start, end = today - timedelta(days=2), today
    elif period == "Last 7 days":
        start, end = today - timedelta(days=6), today
    elif period == "Last 30 days":
        start, end = today - timedelta(days=29), today
    elif period == "Custom" and custom:
        start, end = sorted(custom)
    elif period == "All time":
        return "0001-01-01", "9999-12-31"
    else:
        start, end = today - timedelta(days=6), today
    return start.isoformat(), end.isoformat()


def ticker_summary(daily: pd.DataFrame) -> pd.DataFrame:
    """Collapse gold_ticker_daily rows into one row per ticker."""
    columns = ["ticker", "tips", "bullish", "bearish", "neutral", "net_sentiment"]
    if daily.empty:
        return pd.DataFrame(columns=columns)
    summary = daily.groupby("ticker", as_index=False)[["tips", "bullish", "bearish", "neutral"]].sum()
    summary["net_sentiment"] = ((summary.bullish - summary.bearish) / summary.tips).round(2)
    return summary.sort_values(["tips", "ticker"], ascending=[False, True]).reset_index(drop=True)


def author_summary(daily: pd.DataFrame) -> pd.DataFrame:
    """Collapse gold_author_daily rows into one row per author."""
    columns = ["author", "posts_analyzed", "tips", "tip_rate", "bullish", "bearish"]
    if daily.empty:
        return pd.DataFrame(columns=columns)
    summary = daily.groupby("author", as_index=False)[
        ["posts_analyzed", "tips", "bullish", "bearish"]
    ].sum()
    summary["tip_rate"] = (summary.tips / summary.posts_analyzed).round(2)
    summary = summary.sort_values(["tips", "posts_analyzed"], ascending=False).reset_index(drop=True)
    return summary[columns]


def movers(daily: pd.DataFrame, latest: str) -> tuple[pd.DataFrame, str | None]:
    """Tickers whose sentiment changed on `latest` versus the previous active day.

    Returns (frame, previous_date). Status is "flipped" (sign change), "new"
    (not mentioned on the previous active day) or "shifted" (net sentiment
    moved by 0.5 or more).
    """
    columns = ["ticker", "status", "tips", "net_sentiment", "prev_net_sentiment", "change"]
    current = daily[daily.market_date == latest].set_index("ticker")
    earlier = daily[daily.market_date < latest]
    if current.empty or earlier.empty:
        return pd.DataFrame(columns=columns), None

    previous_date = earlier.market_date.max()
    previous = daily[daily.market_date == previous_date].set_index("ticker")
    frame = current[["tips", "net_sentiment"]].join(
        previous[["net_sentiment"]].rename(columns={"net_sentiment": "prev_net_sentiment"})
    )
    frame["change"] = (frame.net_sentiment - frame.prev_net_sentiment).round(2)

    def classify(row: pd.Series) -> str | None:
        if pd.isna(row.prev_net_sentiment):
            return "new"
        if row.prev_net_sentiment * row.net_sentiment < 0:
            return "flipped"
        if abs(row.change) >= 0.5:
            return "shifted"
        return None

    frame["status"] = frame.apply(classify, axis=1)
    frame = frame[frame.status.notna()].reset_index()
    if frame.empty:
        return pd.DataFrame(columns=columns), previous_date
    frame["order"] = frame.status.map(_MOVER_ORDER)
    frame = frame.sort_values(["order", "tips"], ascending=[True, False])
    return frame[columns].reset_index(drop=True), previous_date


@lru_cache(maxsize=16)
def _zone(tz_name: str) -> ZoneInfo:
    return ZoneInfo(tz_name)


def _format_one(value: object, tz: ZoneInfo) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
    else:
        if pd.isna(value):
            return None
        text = str(value).strip()
        if not text:
            return None
    try:
        moment = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return text
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(tz).strftime("%Y-%m-%d %I:%M:%S %p %Z")


def format_timestamp(value: object, tz_name: str = "America/Chicago") -> str | None:
    """Convert an ISO-8601 timestamp string to a readable 12-hour local string (e.g. '2026-11-29 02:41:34 AM CST')."""
    return _format_one(value, _zone(tz_name))


def format_timestamps(
    frame: pd.DataFrame, columns: Iterable[str], tz_name: str = "America/Chicago"
) -> pd.DataFrame:
    """Return a copy of `frame` with the named timestamp columns converted to `tz_name`."""
    out = frame.copy()
    tz = _zone(tz_name)
    for col in columns:
        if col in out.columns:
            out[col] = [_format_one(value, tz) for value in out[col].tolist()]
    return out


def normalize_column_order(saved: Iterable[str] | None, available: Iterable[str]) -> list[str]:
    """Validate a saved column sequence against the table's current columns."""
    avail_list = list(available)
    if not saved:
        return avail_list
    avail_set = set(avail_list)
    seen: set[str] = set()
    ordered: list[str] = []
    for name in saved:
        if name in avail_set and name not in seen:
            ordered.append(name)
            seen.add(name)
    return ordered or avail_list


def move_column(order: list[str], column: str, delta: int) -> list[str]:
    """Return a new column list with `column` shifted by `delta` (-1 left, +1 right)."""
    if column not in order:
        return list(order)
    result = list(order)
    index = result.index(column)
    target = max(0, min(len(result) - 1, index + delta))
    if target != index:
        result.insert(target, result.pop(index))
    return result
