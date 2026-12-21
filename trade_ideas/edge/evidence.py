"""Evidence score: the expected market-adjusted return of an idea, from measured history only.

    evidence = author's shrunk average return  +  effects of signals that held up out of sample

* **Author record, shrunk.** An author's average forward return (vs SPY, direction-signed, each call
  capped at ±`return_cap_pct`) is blended
  with the average of all authors as if they had `shrinkage_calls` extra average calls, so a lucky
  2-for-2 author doesn't outrank a steady 60-call one.
* **Signals, walk-forward.** For each Signal-lab feature bucket (setup detail, stated plan, R:R,
  confluence, velocity, call vs market trend, market volatility, the stock's own recent move and daily
  range, and the rest of `scorecard.FEATURES`) the effect is measured on older calls and re-measured on the newest
  `oos_fraction` of calls. Only buckets whose effect has the same sign in both halves, is more than
  one standard error from zero in each, and has enough calls in each, count; the smaller of the two
  effects is used, shrunk the same way.

The setup-detail score is no longer the rank: it is a minimum bar (`min_detail_score`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from trade_ideas.edge import edge_store
from trade_ideas.core import market_data
from trade_ideas.edge import price_signals
from trade_ideas.edge import regime
from trade_ideas.edge import scorecard
from trade_ideas.core import settings
from trade_ideas.edge import setups


@dataclass
class Evidence:
    horizon: int = 10
    basis: str = "none"
    global_mean: float = 0.0
    authors: dict[tuple[str, str], tuple[float, int, float]] = field(default_factory=dict)  # shrunk, n, raw mean
    effects: dict[tuple[str, str], float] = field(default_factory=dict)  # (feature, bucket) -> shrunk test lift
    oos: pd.DataFrame = field(default_factory=pd.DataFrame)
    universe: pd.DataFrame = field(default_factory=pd.DataFrame)
    scores: pd.DataFrame = field(default_factory=pd.DataFrame)
    verdicts: dict[tuple[str, str], str] = field(default_factory=dict)
    notes: dict[tuple[str, str], str] = field(default_factory=dict)
    regimes: pd.DataFrame = field(default_factory=pd.DataFrame)  # regime.table: one row per index trading day
    vols: pd.DataFrame = field(default_factory=pd.DataFrame)  # vol.table: daily option snapshots per ticker
    prices: pd.DataFrame = field(default_factory=pd.DataFrame)  # price_signals.table: momentum and range per close

    @property
    def available(self) -> bool:
        return bool(self.authors)


# Features measured in the Signal lab but never added to an idea's evidence score: the author's own
# record already depends on the source, so adding a source effect on top counts the same thing twice.
# The author's record so far is the same record again, measured at each call. Crowd mood counts the same
# other authors as confluence (plus those calling the other way), so stacking both counts them twice.
# Unusual attention is measured in Signal lab only for now: live ideas aren't tagged with it yet. So are the
# fractal calls (past look-alikes, base breakouts, the Hurst tendency) and the pullback check: Signal lab tests
# whether they beat chance.
NOT_STACKED = {"source", "author_record", "crowd_mood", "attention", "lookalike", "measured_move", "hurst_fit",
               "pullback"}


def walk_forward(outcomes: pd.DataFrame, column: str, *, oos_fraction: float, min_calls: int, k: float,
                 min_se: float = 2.0) -> pd.DataFrame:
    """Per feature bucket: lift on older calls vs lift on the newest calls, and whether it holds.

    A lift has to clear `min_se` standard errors in both halves. With nine features and their
    buckets tested at once, a 1-standard-error bar lets plenty of noise through."""
    cols = ["feature", "bucket", "train_n", "train_lift_pct", "test_n", "test_lift_pct", "holds", "effect_pct"]
    scored = outcomes[outcomes[column].notna()].sort_values("call_date", kind="stable")
    if len(scored) < 2 * min_calls:
        return pd.DataFrame(columns=cols)
    cut = int(len(scored) * (1 - oos_fraction))
    train, test = scored.iloc[:cut], scored.iloc[cut:]
    train_mean, test_mean = float(train[column].mean()), float(test[column].mean())

    def clear(values: pd.Series, lift: float) -> bool:
        # The bucket's lift must exceed `min_se` standard errors, so noise can't pass as a signal.
        return len(values) > 1 and abs(lift) > min_se * float(values.std(ddof=1)) / np.sqrt(len(values))

    rows = []
    for feature in scorecard.FEATURES:
        if feature not in scored:
            continue
        for bucket in sorted(scored[feature].dropna().astype(str).unique()):
            a = train[train[feature].astype(str) == bucket][column]
            b = test[test[feature].astype(str) == bucket][column]
            train_lift = float(a.mean()) - train_mean if len(a) else np.nan
            test_lift = float(b.mean()) - test_mean if len(b) else np.nan
            holds = bool(
                len(a) >= min_calls and len(b) >= min_calls and np.sign(train_lift) == np.sign(test_lift)
                and test_lift != 0 and clear(a, train_lift) and clear(b, test_lift)
            )
            # Conservative: the smaller of the two lifts, shrunk by the test sample size.
            smaller = min(abs(train_lift), abs(test_lift)) * np.sign(test_lift) if holds else 0.0
            effect = smaller * len(b) / (len(b) + k)
            rows.append({
                "feature": scorecard.FEATURES[feature], "key": feature, "bucket": bucket,
                "train_n": len(a), "train_lift_pct": None if np.isnan(train_lift) else round(train_lift, 2),
                "test_n": len(b), "test_lift_pct": None if np.isnan(test_lift) else round(test_lift, 2),
                "holds": holds, "effect_pct": round(effect, 3),
            })
    return pd.DataFrame(rows, columns=cols + ["key"])


def _vols(path: Path) -> pd.DataFrame:
    """Saved option snapshots, or an empty frame (calls are then tagged ``n/a``)."""
    try:
        from trade_ideas.edge import vol

        return vol.table(path)
    except Exception:  # noqa: BLE001 - option data is optional
        return pd.DataFrame()


def build(path: Path, *, bars: pd.DataFrame | None = None, calls: pd.DataFrame | None = None) -> Evidence:
    """Measure author records and out-of-sample signal effects from cached prices (never raises)."""
    cfg = settings.edge()
    horizon = int(cfg["scorecard_horizon"])
    k = float(cfg["shrinkage_calls"])
    try:
        bars = market_data.load_bars(path) if bars is None else bars
        if bars.empty:
            return Evidence(horizon=horizon)
        calls = scorecard.backtest_calls(path) if calls is None else calls
        universe = scorecard.collect_calls(path, youtube=True)
        scores = scorecard.collect_scores(path)
        regimes = regime.table(bars)
        vols = _vols(path)
        prices = price_signals.table(bars)
        outcomes = scorecard.compute_outcomes(calls, bars)
        outcomes = scorecard.add_features(outcomes, universe, scores, regimes, vols, prices)
    except Exception:  # noqa: BLE001 - evidence is enrichment; a failure falls back to detail ranking
        return Evidence(horizon=horizon)
    column, label = scorecard.pick_basis(outcomes, horizon)
    if column in outcomes:
        # One squeeze or collapse shouldn't define an author: cap single-call returns.
        cap = float(cfg["return_cap_pct"])
        outcomes[column] = outcomes[column].clip(-cap, cap)
    scored = outcomes[outcomes[column].notna()] if column in outcomes else outcomes.iloc[0:0]
    if scored.empty:
        return Evidence(horizon=horizon, basis=label, universe=universe, scores=scores, regimes=regimes, vols=vols,
                        prices=prices)
    global_mean = float(scored[column].mean())
    authors = {}
    for (source, key), group in scored.groupby(["source", "author_key"]):
        n = len(group)
        mean = float(group[column].mean())
        authors[(source, key)] = ((n * mean + k * global_mean) / (n + k), n, mean)
    oos = walk_forward(outcomes, column, oos_fraction=float(cfg["oos_fraction"]),
                       min_calls=int(cfg["oos_min_calls"]), k=k, min_se=float(cfg["oos_min_se"]))
    effects = {(r.key, r.bucket): float(r.effect_pct) for r in oos.itertuples(index=False)
               if r.holds and r.key not in NOT_STACKED}
    card = scorecard.author_scorecard(outcomes)
    verdicts = scorecard.verdict_map(card)
    notes = {(r.source, r.author_key): n for r in card.itertuples(index=False) if (n := scorecard.author_note(r))}
    return Evidence(horizon, label, global_mean, authors, effects, oos, universe, scores, verdicts, notes, regimes, vols,
                    prices)


def _dates(frame: pd.DataFrame) -> list[str]:
    """Each idea's day: market_date, else its timestamp's date, else today (features then use 'now')."""
    today = pd.Timestamp.now().date().isoformat()
    out = []
    for position in range(len(frame)):
        day = None
        for column in ("market_date", "created_at"):
            if column in frame and pd.notna(frame[column].iloc[position]) and str(frame[column].iloc[position]):
                day = str(frame[column].iloc[position])[:10]
                break
        out.append(day or today)
    return out


def _post_times(frame: pd.DataFrame) -> list[str]:
    now = pd.Timestamp.now(tz="UTC").isoformat()
    if "created_at" not in frame:
        return [now] * len(frame)
    return [str(v) if pd.notna(v) and str(v) else now for v in frame["created_at"]]


def score(ev: Evidence, ideas: pd.DataFrame) -> pd.DataFrame:
    """Add ``evidence`` (expected excess % at the horizon), ``evidence_note`` and ``author_verdict``.

    `ideas` needs source, author, ticker, direction, message_id and market_date (or created_at).
    """
    out = ideas.copy().reset_index(drop=True)
    if out.empty:
        return out.assign(evidence=None, evidence_note=None, author_verdict=None)
    keys = [edge_store.author_key(a) for a in out["author"]]
    sides = [setups.parse_side(d) for d in out["direction"]]
    calls = pd.DataFrame({
        "source": out["source"],
        "author_key": keys,
        "ticker": [setups.normalize_symbol(t) or "" for t in out["ticker"]],
        "direction": [1 if s == "long" else -1 if s == "short" else 0 for s in sides],
        "call_date": [str(d)[:10] for d in _dates(out)],
        "message_id": out["message_id"].astype(str),
        # Agreement counts same-day calls made before this post (as the effects were measured); an idea
        # with no post time is scored as of now, so every call already stored counts.
        "posted_at": _post_times(out),
    })
    features = (scorecard.add_features(calls, ev.universe, ev.scores, ev.regimes, ev.vols, ev.prices)
                if ev.effects else calls)
    # The validated effects are measured one at a time and overlap, so their sum is capped.
    cap = float(settings.edge()["max_feature_boost_pct"])
    evidence, notes, verdicts = [], [], []
    for position, (source, key) in enumerate(zip(out["source"], keys)):
        parts = []
        shrunk, n, _ = ev.authors.get((source, key), (ev.global_mean, 0, 0.0))
        boost = 0.0
        parts.append(f"author {shrunk:+.2f}% ({n} scored calls)" if n else f"new author {shrunk:+.2f}% (average)")
        for feature in scorecard.FEATURES:
            if feature not in features or feature in NOT_STACKED:
                continue
            bucket = str(features.iloc[position][feature])
            effect = ev.effects.get((feature, bucket))
            if effect:
                boost += effect
                parts.append(f"{scorecard.FEATURES[feature].lower()} = {bucket} {effect:+.2f}%")
        if cap >= 0 and abs(boost) > cap:
            parts.append(f"signals capped at {np.sign(boost) * cap:+.2f}%")
            boost = float(np.sign(boost) * cap)
        total = shrunk + boost
        evidence.append(round(total, 2) if ev.available else None)
        notes.append("; ".join(parts) if ev.available else None)
        verdicts.append(ev.verdicts.get((source, key), "Insufficient data"))
    out["evidence"] = evidence
    out["evidence_note"] = notes
    out["author_verdict"] = verdicts
    return out


def as_records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return [{k: (None if (not isinstance(v, (list, dict, str)) and pd.isna(v)) else v) for k, v in r.items()}
            for r in frame.to_dict("records")]
