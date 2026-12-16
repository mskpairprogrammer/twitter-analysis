"""Market regime: is the index trending up or down, and is volatility calm or stressed?

Each trading day gets a label from daily closes (settings in `[regime]`):

* **Trend** of the index (SPY): ``up`` when the close is above its `trend_ma`-day average and the
  `slope_ma`-day average is higher than `slope_days` sessions earlier; ``down`` for the mirror image;
  ``chop`` otherwise; ``unknown`` until there are `trend_ma` bars.
* **Volatility** from the VIX close: ``calm`` below `vix_calm`, ``stressed`` above `vix_stressed`,
  ``normal`` in between, ``unknown`` without a VIX bar.
* **VIX spike**: ``spike`` when the VIX close is `vix_spike_pct` % or more above its own
  `vix_avg_days`-session average, ``normal`` otherwise, ``unknown`` until there are enough VIX bars.
  Volatility tends to fall back toward its average after a jump, so a fear spike is tested on its
  own in Signal lab, apart from how high the VIX is.

A call made on day D uses the regime from the last close *before* D, so nothing it is tagged with
was unknown when it was posted. A long in an up trend (or a short in a down trend) is ``with`` the
market, the opposite is ``against``. Whether that matters is left to Signal lab's walk-forward test.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from trade_ideas.core import market_data
from trade_ideas.core import settings

TREND_LABELS = {"up": "📈 up trend", "down": "📉 down trend", "chop": "↔️ no clear trend", "unknown": "trend unknown"}
VOL_LABELS = {"calm": "calm", "normal": "normal", "stressed": "stressed", "unknown": "unknown"}


@dataclass
class Regime:
    as_of: str | None = None  # date of the close the label comes from
    trend: str = "unknown"
    vol: str = "unknown"
    index_close: float | None = None
    trend_ma: float | None = None
    vix: float | None = None
    vix_avg: float | None = None
    spike: str = "unknown"

    def summary(self) -> str:
        if self.as_of is None:
            return "Market regime unknown (no index prices cached yet)."
        cfg = settings.regime()
        parts = [f"{cfg['index']} {TREND_LABELS[self.trend]}"]
        if self.index_close is not None and self.trend_ma is not None:
            side = "above" if self.index_close >= self.trend_ma else "below"
            parts.append(f"{side} its {cfg['trend_ma']}-day average")
        if self.vix is not None:
            parts.append(f"{cfg['volatility']} {self.vix:.1f} ({self.vol})")
            if self.spike == "spike" and self.vix_avg:
                parts.append(f"spike: {(self.vix / self.vix_avg - 1) * 100:.0f}% above its "
                             f"{cfg['vix_avg_days']}-day average")
        return " · ".join(parts) + f" · as of the {self.as_of} close"


def table(bars: pd.DataFrame) -> pd.DataFrame:
    """One row per index trading day: bar_date, trend, vol, close, trend MA, VIX close, its average and spike."""
    cfg = settings.regime()
    cols = ["bar_date", "trend", "vol", "index_close", "trend_ma", "vix", "vix_avg", "spike"]
    index = str(cfg["index"]).upper()
    if bars is None or bars.empty:
        return pd.DataFrame(columns=cols)
    idx = bars[bars["symbol"] == index].sort_values("bar_date")
    if idx.empty:
        return pd.DataFrame(columns=cols)
    close = idx["close"].astype(float).reset_index(drop=True)
    long_ma = close.rolling(int(cfg["trend_ma"]), min_periods=int(cfg["trend_ma"])).mean()
    slope_ma = close.rolling(int(cfg["slope_ma"]), min_periods=int(cfg["slope_ma"])).mean()
    rising = slope_ma - slope_ma.shift(int(cfg["slope_days"]))
    trend = np.where(long_ma.isna() | rising.isna(), "unknown",
                     np.where((close > long_ma) & (rising > 0), "up",
                              np.where((close < long_ma) & (rising < 0), "down", "chop")))
    out = pd.DataFrame({"bar_date": idx["bar_date"].astype(str).to_numpy(), "trend": trend,
                        "index_close": close.to_numpy(), "trend_ma": long_ma.to_numpy()})
    vix = bars[bars["symbol"] == str(cfg["volatility"]).upper()][["bar_date", "close"]]
    vix = vix.assign(bar_date=vix["bar_date"].astype(str)).rename(columns={"close": "vix"}).sort_values("bar_date")
    window = int(cfg["vix_avg_days"])
    # The average of the sessions *before* each close, so a spike day doesn't raise its own bar.
    vix["vix_avg"] = vix["vix"].astype(float).shift(1).rolling(window, min_periods=window).mean()
    out = out.merge(vix, on="bar_date", how="left")
    jump = out["vix"] / out["vix_avg"] - 1
    out["spike"] = np.where(out["vix"].isna() | out["vix_avg"].isna(), "unknown",
                            np.where((jump * 100).round(6) >= float(cfg["vix_spike_pct"]), "spike", "normal"))
    calm, stressed = float(cfg["vix_calm"]), float(cfg["vix_stressed"])
    out["vol"] = np.where(out["vix"].isna(), "unknown",
                          np.where(out["vix"] < calm, "calm", np.where(out["vix"] > stressed, "stressed", "normal")))
    return out[cols]


def as_of(regimes: pd.DataFrame, day: str) -> Regime:
    """The regime from the last close strictly before `day` (YYYY-MM-DD)."""
    if regimes is None or regimes.empty:
        return Regime()
    dates = regimes["bar_date"].to_numpy(dtype=str)
    position = int(np.searchsorted(dates, str(day)[:10], side="left")) - 1
    if position < 0:
        return Regime()
    row = regimes.iloc[position]

    def number(value) -> float | None:
        return None if value is None or pd.isna(value) else float(value)

    return Regime(str(row["bar_date"]), str(row["trend"]), str(row["vol"]),
                  number(row["index_close"]), number(row["trend_ma"]), number(row["vix"]),
                  number(row.get("vix_avg")), str(row.get("spike", "unknown")))


def alignment(trend: str, direction: int) -> str:
    """``with`` / ``against`` the trend, ``chop`` when there is none, ``unknown`` without data."""
    if trend in ("unknown", "chop") or not direction:
        return trend if trend in ("unknown", "chop") else "unknown"
    return "with" if (trend == "up") == (direction > 0) else "against"


def tag(regimes: pd.DataFrame, days, directions) -> tuple[list[str], list[str]]:
    """Per call: (with_market, vol_regime), each from the close before the call's day."""
    with_market, vol = [], []
    for day, direction in zip(days, directions):
        state = as_of(regimes, str(day))
        with_market.append(alignment(state.trend, int(direction or 0)))
        vol.append(state.vol)
    return with_market, vol


def spike_tag(regimes: pd.DataFrame, days) -> list[str]:
    """Per call: ``spike`` / ``normal`` / ``unknown`` from the VIX close before the call's day."""
    return [as_of(regimes, str(day)).spike for day in days]


def load(path: Path) -> pd.DataFrame:
    """Regime table from cached index and VIX bars (empty if none are cached)."""
    cfg = settings.regime()
    return table(market_data.load_bars(path, [str(cfg["index"]), str(cfg["volatility"])]))


def current(path: Path, today: str | None = None) -> Regime:
    """The regime new ideas are judged against: the latest close before today."""
    return as_of(load(path), today or date.today().isoformat())
