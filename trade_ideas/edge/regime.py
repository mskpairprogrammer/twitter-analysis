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
* **Rates**: the 10-year Treasury yield (`rates`, Yahoo ^TNX) change over `rates_days` sessions, in basis
  points. A move of `rates_move_bp` or more either way is a ``jump``.
* **Market state**, one word for the Market brief, from the three above:
  ``stressed`` when the VIX is stressed or spiking, or the index is in a down trend while rates jump;
  ``calm`` when the index is in an up trend, the VIX isn't stressed and rates are steady;
  ``choppy`` otherwise; ``unknown`` while the index trend is unknown (unless the VIX already says stressed).

A call made on day D uses the regime from the last close *before* D, so nothing it is tagged with
was unknown when it was posted. A long in an up trend (or a short in a down trend) is ``with`` the
market, the opposite is ``against``. Whether that matters is left to Signal lab's walk-forward test.

`by_state` measures how longs, shorts and each Signal lab bucket did in each market state, from past
calls tagged that way. `muted_sides` names the side (long or short) that lost money in today's state
often enough to count, so the Market brief can mute it.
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
STATES = ("calm", "choppy", "stressed")
STATE_LABELS = {"calm": "🟢 calm", "choppy": "🟡 choppy", "stressed": "🔴 stressed", "unknown": "⚪ unknown"}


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
    rates: float | None = None  # 10-year yield, %
    rates_change_bp: float | None = None  # change over `rates_days` sessions
    state: str = "unknown"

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
        if self.rates is not None and self.rates_change_bp is not None:
            parts.append(f"10-year yield {self.rates:.2f}% ({self.rates_change_bp:+.0f} bp in {cfg['rates_days']} days)")
        return " · ".join(parts) + f" · as of the {self.as_of} close"


def symbols(cfg: dict | None = None) -> list[str]:
    """The index, volatility and rates symbols whose daily bars the regime is read from."""
    cfg = cfg or settings.regime()
    return [str(cfg[key]).upper() for key in ("index", "volatility", "rates") if str(cfg.get(key) or "").strip()]


def _yield_pct(values: pd.Series) -> pd.Series:
    """Yahoo's ^TNX is the yield in percent; older feeds quote it times ten (42.5 for 4.25%)."""
    values = values.astype(float)
    return values / 10 if not values.empty and float(values.median()) > 20 else values


def market_state(trend: str, vol: str, spike: str, rates_move: str) -> str:
    """``calm`` / ``choppy`` / ``stressed`` / ``unknown`` (see the module docstring)."""
    if vol == "stressed" or spike == "spike":
        return "stressed"
    if trend == "unknown":
        return "unknown"
    if trend == "down" and rates_move == "jump":
        return "stressed"
    if trend == "up" and vol in ("calm", "normal") and rates_move != "jump":
        return "calm"
    return "choppy"


def table(bars: pd.DataFrame) -> pd.DataFrame:
    """One row per index trading day: bar_date, trend, vol, close, trend MA, VIX close, its average and spike,
    the 10-year yield and its change, and the market state."""
    cfg = settings.regime()
    cols = ["bar_date", "trend", "vol", "index_close", "trend_ma", "vix", "vix_avg", "spike",
            "rates", "rates_change_bp", "state"]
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
    rates_symbol = str(cfg.get("rates") or "").upper()
    rates = bars[bars["symbol"] == rates_symbol][["bar_date", "close"]] if rates_symbol else bars.iloc[0:0][["bar_date", "close"]]
    rates = rates.assign(bar_date=rates["bar_date"].astype(str)).sort_values("bar_date")
    rates["rates"] = _yield_pct(rates["close"])
    rates["rates_change_bp"] = (rates["rates"] - rates["rates"].shift(int(cfg["rates_days"]))) * 100
    out = out.merge(rates[["bar_date", "rates", "rates_change_bp"]], on="bar_date", how="left")
    move = np.where(out["rates_change_bp"].isna(), "unknown",
                    np.where(out["rates_change_bp"].abs().round(6) >= float(cfg["rates_move_bp"]), "jump", "steady"))
    out["state"] = [market_state(t, v, k, m) for t, v, k, m in zip(out["trend"], out["vol"], out["spike"], move)]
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
                  number(row.get("vix_avg")), str(row.get("spike", "unknown")),
                  number(row.get("rates")), number(row.get("rates_change_bp")), str(row.get("state", "unknown")))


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


def state_tag(regimes: pd.DataFrame, days) -> list[str]:
    """Per call: the market state from the close before the call's day."""
    if regimes is None or regimes.empty:
        return ["unknown"] * len(list(days))
    return [as_of(regimes, str(day)).state for day in days]


def by_state(outcomes: pd.DataFrame, column: str) -> pd.DataFrame:
    """Longs and shorts per market state: calls, hit rate, average and its standard error (`column` returns).

    `outcomes` needs ``direction``, ``market_state`` and `column` (direction-signed %, e.g. ``exc_10d``)."""
    cols = ["state", "side", "n", "hit_rate", "avg_return_pct", "se_pct"]
    if outcomes is None or outcomes.empty or column not in outcomes or "market_state" not in outcomes:
        return pd.DataFrame(columns=cols)
    scored = outcomes[outcomes[column].notna() & outcomes["market_state"].isin(STATES)]
    rows = []
    for state in STATES:
        for side, sign in (("long", 1), ("short", -1)):
            group = scored.loc[(scored["market_state"] == state) & (np.sign(scored["direction"].astype(float)) == sign), column]
            values = group.astype(float)
            n = len(values)
            rows.append({"state": state, "side": side, "n": n,
                         "hit_rate": float((values > 0).mean()) if n else None,
                         "avg_return_pct": round(float(values.mean()), 2) if n else None,
                         "se_pct": round(float(values.std(ddof=1) / np.sqrt(n)), 2) if n > 1 else None})
    return pd.DataFrame(rows, columns=cols)


def muted_sides(stats: pd.DataFrame, state: str, cfg: dict | None = None) -> dict[str, str]:
    """``{side: reason}`` for the sides whose past calls in `state` lost money clearly enough to mute.

    A side is muted when it has at least `mute_min_calls` scored calls in that state and their average
    return is at least `mute_min_se` standard errors below zero."""
    cfg = cfg or settings.regime()
    out: dict[str, str] = {}
    if stats is None or stats.empty or state not in STATES:
        return out
    for row in stats[stats["state"] == state].itertuples(index=False):
        if row.n < int(cfg["mute_min_calls"]) or row.avg_return_pct is None or not row.se_pct:
            continue
        if row.avg_return_pct < 0 and row.avg_return_pct / row.se_pct <= -float(cfg["mute_min_se"]):
            out[row.side] = (f"past {row.side}s in {state} markets averaged {row.avg_return_pct:+.2f}% "
                             f"over {row.n} calls (hit rate {row.hit_rate:.0%})")
    return out


def signals_by_state(outcomes: pd.DataFrame, horizon: int, basis: str = "excess") -> pd.DataFrame:
    """Each Signal lab bucket's hit rate and average return in each market state (one row per bucket)."""
    from trade_ideas.edge import scorecard  # scorecard imports this module

    cols = ["feature", "bucket"] + [f"{s}_{k}" for s in STATES for k in ("n", "hit_rate", "avg_return_pct")]
    if outcomes is None or outcomes.empty or "market_state" not in outcomes:
        return pd.DataFrame(columns=cols)
    frames = []
    for state in STATES:
        part = scorecard.signal_table(outcomes[outcomes["market_state"] == state], horizon, basis)
        if part.empty:
            continue
        frames.append(part[["feature", "bucket", "n", "hit_rate", "avg_return_pct"]].rename(
            columns={"n": f"{state}_n", "hit_rate": f"{state}_hit_rate", "avg_return_pct": f"{state}_avg_return_pct"}))
    if not frames:
        return pd.DataFrame(columns=cols)
    merged = frames[0]
    for frame in frames[1:]:
        merged = merged.merge(frame, on=["feature", "bucket"], how="outer")
    for column in cols:
        if column not in merged:
            merged[column] = None
    return merged[cols]


def load(path: Path) -> pd.DataFrame:
    """Regime table from cached index, VIX and rates bars (empty if none are cached)."""
    return table(market_data.load_bars(path, symbols()))


def current(path: Path, today: str | None = None) -> Regime:
    """The regime new ideas are judged against: the latest close before today."""
    return as_of(load(path), today or date.today().isoformat())
