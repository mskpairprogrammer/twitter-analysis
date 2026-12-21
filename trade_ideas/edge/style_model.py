"""Your trading style, learned from the stocks you took screenshots of.

Each screenshot (``trading_shots``, see screenshot_study.py) is a stock on a day you cared about. The model
compares those ticker-days with other stocks from the app's universe on the same days (so the market
backdrop cancels out) and learns what your stocks looked like *before* you looked: trend, distance from
the 20/50/200-day averages, volatility, volume surge, the opening gap, price level, distance from the
52-week high and low. Everything is computed from the prior close and that day's open, never later.

It is a small logistic regression, so its weights read as a description of your style. It is tested
honestly: trained on your older days, scored on the newest quarter it never saw (AUC, and how often its
top picks were stocks you actually looked at). Then it is refit on everything and saved to
``style_models``; ``score`` rates today's candidates with it.

Daily history (5 years, OHLCV) goes to its own ``style_bars`` table, so the app's usual one-year price
cache is untouched.

    python -m trade_ideas.edge.style_model download --folder "C:/path/to/screenshots"
    python -m trade_ideas.edge.style_model train --folder "C:/path/to/screenshots"
    python -m trade_ideas.edge.style_model score NVDA QBTS MU
"""

from __future__ import annotations

import argparse
import json
import re
import time
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
import pandas as pd

from trade_ideas.core import market_data, medallion, settings
from trade_ideas.taste import taste

# Indices, futures, crypto and broad ETFs: things you look at for the backdrop, not stocks you'd trade.
NOT_STOCKS = {"SPX", "NDX", "NQ", "ES", "RTY", "YM", "DJIA", "DJI", "BTC", "ETH", "VIX", "SPY", "QQQ", "IWM",
              "DIA", "TNX", "TLT", "GOLD", "OIL", "DXY"}
FEATURES = ["ret1", "ret5", "ret20", "ret60", "sma20", "sma50", "sma200", "atr_pct", "vol_surge", "dollar_vol",
            "log_price", "off_high", "off_low", "gap"]
PLAIN = {  # what a positive weight means, in words
    "ret1": "up the day before", "ret5": "up over the past week", "ret20": "up over the past month",
    "ret60": "up over the past 3 months", "sma20": "above its 20-day average", "sma50": "above its 50-day average",
    "sma200": "above its 200-day average", "atr_pct": "volatile (big daily ranges)",
    "vol_surge": "trading far more volume than usual the day before", "dollar_vol": "heavily traded (large $ volume)",
    "log_price": "higher-priced", "off_high": "close to its 52-week high", "off_low": "far above its 52-week low",
    "gap": "gapping up at the open",
}
HISTORY_RANGE = "5y"
LIQUID_QUANTILE = 0.02  # comparison stocks trade at least as much $ volume as your 2nd-percentile pick
_TICKER = re.compile(r"^[A-Z]{1,5}$")

SCHEMA = """
CREATE TABLE IF NOT EXISTS style_bars (
    symbol TEXT NOT NULL, bar_date TEXT NOT NULL, open REAL, high REAL, low REAL, close REAL, volume REAL,
    PRIMARY KEY (symbol, bar_date)
);
CREATE TABLE IF NOT EXISTS style_bar_fetches (symbol TEXT PRIMARY KEY, fetched_at REAL, status TEXT, error TEXT);
CREATE TABLE IF NOT EXISTS style_models (
    id INTEGER PRIMARY KEY AUTOINCREMENT, trained_at TEXT NOT NULL, positives INTEGER, negatives INTEGER,
    params TEXT NOT NULL, metrics TEXT NOT NULL
);
"""


def ensure_schema(db) -> None:
    db.executescript(SCHEMA)


# ------------------------------------------------------------------ examples


def _clean(ticker) -> str:
    text = str(ticker or "").upper().strip().lstrip("$")
    return text if _TICKER.match(text) and text not in NOT_STOCKS else ""


def looked_at(path: Path, folder: Path | None = None) -> pd.DataFrame:
    """Distinct (symbol, date) pairs from your screenshots: the ticker in the file name, else the one the
    vision model read off the chart. With `folder`, file names not read yet count too."""
    from trade_ideas.edge import screenshot_study

    rows = []
    if folder is not None:
        for file in Path(folder).iterdir():
            meta = screenshot_study.parse_name(file.name)
            if meta["taken_at"] and (symbol := _clean(meta["name_ticker"])):
                rows.append((symbol, meta["taken_at"][:10]))
    for shot in screenshot_study.shots(path).itertuples():
        if not shot.taken_at:
            continue
        symbol = _clean(shot.name_ticker)
        if not symbol and shot.status == "ok" and shot.data:
            try:
                symbol = _clean((json.loads(shot.data) or {}).get("ticker"))
            except (ValueError, AttributeError):
                symbol = ""
        if symbol:
            rows.append((symbol, str(shot.taken_at)[:10]))
    return pd.DataFrame(sorted(set(rows)), columns=["symbol", "date"])


def universe(path: Path) -> list[str]:
    """Stocks the app follows (its price cache), as the 'didn't look at' comparison group."""
    with closing(medallion.connect(path)) as db:
        market_data.ensure_schema(db)
        symbols = [r[0] for r in db.execute("SELECT DISTINCT symbol FROM price_bars")]
    return sorted({s for s in (_clean(x) for x in symbols) if s})


# ------------------------------------------------------------------ history


def download(path: Path, symbols: Iterable[str], *, max_age_days: float = 7.0, workers: int = 8,
             fetch: Callable[..., Any] = market_data.fetch_bars, log: Callable[[str], None] = lambda _m: None,
             now: float | None = None) -> dict[str, int]:
    """5 years of daily bars per symbol, at most once every `max_age_days`. Never raises."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    now = time.time() if now is None else now
    wanted = sorted({s.upper() for s in symbols if s})
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        fresh = {r[0] for r in db.execute("SELECT symbol FROM style_bar_fetches WHERE status='ok' AND fetched_at > ?",
                                          (now - max_age_days * 86400,))}
    todo = [s for s in wanted if s not in fresh]
    counts = {"fetched": 0, "failed": 0, "skipped": len(wanted) - len(todo)}

    def one(symbol: str):
        try:
            bars, _price = fetch(symbol, HISTORY_RANGE, 20.0)
            return symbol, market_data.drop_unfinished(bars, now), None
        except Exception as error:  # noqa: BLE001
            return symbol, None, str(error)[:300]

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for number, future in enumerate(as_completed([pool.submit(one, s) for s in todo]), 1):
            symbol, bars, error = future.result()
            with closing(medallion.connect(path)) as db:
                if bars is not None and len(bars):
                    db.execute("DELETE FROM style_bars WHERE symbol=?", (symbol,))
                    db.executemany(
                        "INSERT OR REPLACE INTO style_bars VALUES (?,?,?,?,?,?,?)",
                        [(symbol, str(r.bar_date), float(r.open), float(r.high), float(r.low), float(r.close),
                          float(r.volume or 0)) for r in bars.itertuples(index=False)])
                    db.execute("INSERT OR REPLACE INTO style_bar_fetches VALUES (?,?,?,?)", (symbol, now, "ok", None))
                    counts["fetched"] += 1
                else:
                    db.execute("INSERT OR REPLACE INTO style_bar_fetches VALUES (?,?,?,?)",
                               (symbol, now, "error", error or "no bars"))
                    counts["failed"] += 1
                db.commit()
            if number % 50 == 0:
                log(f"history: {number}/{len(todo)}")
    return counts


def load(path: Path, symbols: Iterable[str] | None = None) -> pd.DataFrame:
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        if symbols is None:
            return pd.read_sql_query("SELECT * FROM style_bars ORDER BY symbol, bar_date", db)
        wanted = sorted({s.upper() for s in symbols})
        marks = ",".join("?" * len(wanted)) or "''"
        return pd.read_sql_query(f"SELECT * FROM style_bars WHERE symbol IN ({marks}) ORDER BY symbol, bar_date",
                                 db, params=wanted)


# ------------------------------------------------------------------ features


def features(bars: pd.DataFrame) -> pd.DataFrame:
    """One row per (symbol, date): how the stock looked at that day's open, from the prior close and the open.

    A row exists once a symbol has 60 sessions of history; the 200-day and 52-week numbers use what there is
    (at least 60 sessions)."""
    out = []
    for symbol, frame in bars.groupby("symbol", sort=False):
        frame = frame.sort_values("bar_date")
        close, high, low = frame.close.astype(float), frame.high.astype(float), frame.low.astype(float)
        volume = frame.volume.astype(float).clip(lower=0)
        prev = close.shift(1)
        true_range = pd.concat([high - low, (high - prev).abs(), (low - prev).abs()], axis=1).max(axis=1)
        row = pd.DataFrame({"symbol": symbol, "date": frame.bar_date.astype(str).values}, index=frame.index)
        # Everything below is shifted one session: known before the day's open.
        p = prev
        row["ret1"] = (close / close.shift(1) - 1).shift(1)
        row["ret5"] = (p / close.shift(6) - 1)
        row["ret20"] = (p / close.shift(21) - 1)
        row["ret60"] = (p / close.shift(61) - 1)
        for n in (20, 50, 200):
            row[f"sma{n}"] = (p / close.rolling(n, min_periods=min(n, 60)).mean().shift(1) - 1)
        row["atr_pct"] = (true_range.rolling(14).mean().shift(1) / p)
        avg_vol = volume.rolling(20).mean().shift(2)
        row["vol_surge"] = np.log((volume.shift(1) + 1) / (avg_vol + 1))
        row["dollar_vol"] = np.log10((close * volume).rolling(20).mean().shift(1) + 1)
        row["log_price"] = np.log10(p.clip(lower=0.01))
        row["off_high"] = (p / high.rolling(252, min_periods=60).max().shift(1) - 1)
        row["off_low"] = np.log((p / low.rolling(252, min_periods=60).min().shift(1)).clip(lower=1e-6))
        row["gap"] = (frame.open.astype(float) / p - 1)
        row = row.iloc[61:]
        out.append(row)
    if not out:
        return pd.DataFrame(columns=["symbol", "date", *FEATURES])
    frame = pd.concat(out, ignore_index=True).replace([np.inf, -np.inf], np.nan).dropna(subset=FEATURES)
    for name in ("ret1", "ret5", "ret20", "ret60", "gap"):
        frame[name] = frame[name].clip(-0.9, 3.0)
    return frame


def dataset(path: Path, *, folder: Path | None = None, negatives_per_day: int = 10, seed: int = 7,
            feats: pd.DataFrame | None = None) -> pd.DataFrame:
    """Your ticker-days (label 1) and, for each of those days, other universe stocks you didn't look at (0)."""
    seen = looked_at(path, folder)
    if feats is None:
        feats = features(load(path, set(universe(path)) | set(seen.symbol)))
    positives = seen.merge(feats, on=["symbol", "date"], how="inner").assign(label=1)
    # Compare only with stocks traded at least as heavily as nearly all of yours: otherwise the model just
    # learns "liquid vs thin" (in a test that alone gave AUC 0.95, mostly from your repeat favorites).
    floor = float(positives.dollar_vol.quantile(LIQUID_QUANTILE)) if len(positives) else 0.0
    feats = feats[feats.dollar_vol >= floor]
    by_day = feats.groupby("date")
    rng = np.random.default_rng(seed)
    negatives = []
    for day, group in positives.groupby("date"):
        if day not in by_day.groups:
            continue
        pool = by_day.get_group(day)
        pool = pool[~pool.symbol.isin(set(seen.loc[seen.date == day, "symbol"]))]
        if len(pool):
            take = min(len(pool), negatives_per_day * len(group))
            negatives.append(pool.iloc[rng.choice(len(pool), size=take, replace=False)].assign(label=0))
    return pd.concat([positives, *negatives], ignore_index=True)


# ------------------------------------------------------------------ the model


def _fit(X: np.ndarray, y: np.ndarray, *, l2: float = 0.01, steps: int = 600, rate: float = 0.1) -> tuple[np.ndarray, float]:
    """Class-balanced logistic regression by gradient descent on standardized features."""
    w, b = np.zeros(X.shape[1]), 0.0
    weight = np.where(y == 1, 0.5 / max(y.sum(), 1), 0.5 / max((1 - y).sum(), 1))
    for _ in range(steps):
        err = (taste.sigmoid(X @ w + b) - y) * weight
        w -= rate * (X.T @ err + l2 * w)
        b -= rate * err.sum()
    return w, b


def _standardize(frame: pd.DataFrame, mean=None, std=None):
    values = frame[FEATURES].to_numpy(dtype=float)
    mean = values.mean(axis=0) if mean is None else np.asarray(mean)
    std = values.std(axis=0) if std is None else np.asarray(std)
    std = np.where(std > 1e-9, std, 1.0)
    return np.clip((values - mean) / std, -5, 5), mean, std


def train(path: Path, *, folder: Path | None = None, holdout_fraction: float = 0.25,
          data: pd.DataFrame | None = None, save: bool = True) -> dict[str, Any]:
    data = dataset(path, folder=folder) if data is None else data
    if data.empty or data.label.sum() < 20 or (data.label == 0).sum() < 20:
        raise ValueError("not enough screenshot days with price history to learn from yet")
    days = np.array(sorted(data.date.unique()))
    cut = days[int(len(days) * (1 - holdout_fraction))]
    old, new = data[data.date < cut], data[data.date >= cut]
    X_old, mean, std = _standardize(old)
    w, b = _fit(X_old, old.label.to_numpy(float))
    X_new, _, _ = _standardize(new, mean, std)
    scores = taste.sigmoid(X_new @ w + b)
    y_new = new.label.to_numpy()
    # Per day: was the model's top pick among the stocks you looked at? (chance = 1 in 1 + negatives_per_day)
    held = new.assign(score=scores)
    top = held.sort_values("score", ascending=False).groupby("date").head(1)
    metrics = {"auc": taste.auc(y_new, scores), "holdout_days": int(held.date.nunique()),
               "top_pick_hit_rate": round(float(top.label.mean()), 3),
               "chance": round(float(y_new.mean()), 3), "holdout_from": str(cut)}
    X_all, mean, std = _standardize(data)
    w, b = _fit(X_all, data.label.to_numpy(float))
    mine = data.label.to_numpy() == 1
    examples = [[sym, day, [round(float(v), 3) for v in vec]]
                for sym, day, vec in zip(data.symbol[mine], data.date[mine], X_all[mine])]
    params = {"features": FEATURES, "w": w.round(4).tolist(), "b": round(float(b), 4),
              "mean": mean.tolist(), "std": std.tolist(),
              "min_dollar_vol": float(data[data.label == 1].dollar_vol.quantile(LIQUID_QUANTILE)),
              "examples": examples}
    result = {"positives": int(data.label.sum()), "negatives": int((data.label == 0).sum()),
              "metrics": metrics, "params": params}
    if save:
        with closing(medallion.connect(path)) as db:
            ensure_schema(db)
            db.execute("INSERT INTO style_models (trained_at, positives, negatives, params, metrics) VALUES (?,?,?,?,?)",
                       (datetime.now(timezone.utc).isoformat(timespec="seconds"), result["positives"],
                        result["negatives"], json.dumps(params), json.dumps(metrics)))
            db.commit()
    return result


def latest(path: Path) -> dict[str, Any] | None:
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        row = db.execute("SELECT trained_at, positives, negatives, params, metrics FROM style_models "
                         "ORDER BY id DESC LIMIT 1").fetchone()
    if not row:
        return None
    return {"trained_at": row[0], "positives": row[1], "negatives": row[2], "params": json.loads(row[3]),
            "metrics": json.loads(row[4])}


def favorites(path: Path, n: int = 5, *, days: int = 180, model: dict[str, Any] | None = None,
              today: str | None = None) -> list[str]:
    """Your `n` most-screenshotted stocks over the last `days` (from the saved model's examples, so nothing
    about them lives in the repo's config)."""
    model = model or latest(path)
    if not model or n <= 0:
        return []
    examples = model["params"].get("examples") or []
    since = (pd.Timestamp(today or pd.Timestamp.today().date()) - pd.Timedelta(days=days)).strftime("%Y-%m-%d")
    counts = pd.Series([e[0] for e in examples if str(e[1]) >= since], dtype=str).value_counts()
    return list(counts.index[:n])


def describe(params: dict[str, Any], top: int = 6) -> list[str]:
    """The strongest weights in plain words: what your stocks tend to look like before you look."""
    pairs = sorted(zip(params["features"], params["w"]), key=lambda p: -abs(p[1]))[:top]
    return [f"{'more' if w > 0 else 'less'} likely {PLAIN[name]} (weight {w:+.2f})" for name, w in pairs]


def similar(params: dict[str, Any], vector: np.ndarray, k: int = 3) -> str:
    """Your `k` past ticker-days closest to this standardized feature vector (by the features the model weighs
    most), e.g. 'QBTS 2025-08-07, MU 2026-01-12'; one per ticker."""
    examples = params.get("examples") or []
    if not examples or k <= 0:
        return ""
    weight = np.abs(np.array(params["w"]))
    points = np.array([e[2] for e in examples])
    distance = np.sqrt((((points - np.asarray(vector)) ** 2) * weight).sum(axis=1))
    picked, seen = [], set()
    for index in np.argsort(distance):
        symbol, day = examples[index][0], examples[index][1]
        if symbol not in seen:
            seen.add(symbol)
            picked.append(f"{symbol} {day}")
        if len(picked) == k:
            break
    return ", ".join(picked)


def score(path: Path, symbols: Iterable[str], *, model: dict[str, Any] | None = None,
          bars: pd.DataFrame | None = None, k: int = 3) -> pd.DataFrame:
    """0-1 'looks like what you trade' for each symbol, on its latest session in the history table. `liquid`
    is False for a stock traded more thinly than nearly everything you looked at (the model never compared
    against those, so its score there means little)."""
    model = model or latest(path)
    if not model:
        raise ValueError("no style model trained yet")
    params = model["params"]
    feats = features(load(path, symbols) if bars is None else bars)
    if feats.empty:
        return pd.DataFrame(columns=["symbol", "date", "style_score", "liquid", "like"])
    last = feats.sort_values("date").groupby("symbol").tail(1)
    X, _, _ = _standardize(last, params["mean"], params["std"])
    scored = last.assign(style_score=taste.sigmoid(X @ np.array(params["w"]) + params["b"]),
                         liquid=last.dollar_vol >= float(params.get("min_dollar_vol", 0.0)),
                         like=[similar(params, row, k) for row in X])
    return (scored[["symbol", "date", "style_score", "liquid", "like"]]
            .sort_values(["liquid", "style_score"], ascending=False).reset_index(drop=True))


class NoFolder(ValueError):
    """No screenshot folder is set yet (Journal > Real trades > Your screenshots)."""


def saved_folder(path: Path) -> Path | None:
    """The screenshot folder picked in the app (kept in the local database, never in config.toml)."""
    from trade_ideas.core import local_prefs

    name = local_prefs.get(path, local_prefs.SCREENSHOT_FOLDER)
    return Path(name) if name else None


def due(path: Path, *, hours: float | None = None, now: datetime | None = None) -> bool:
    """True when there are screenshots not read yet, or the newest model is older than `hours`
    (``[style] retrain_hours``) or missing. False without a folder."""
    from trade_ideas.edge import screenshot_study

    folder = saved_folder(path)
    if folder is None or not folder.is_dir():
        return False
    if screenshot_study.pending(path, folder):
        return True
    model = latest(path)
    if not model:
        return True
    hours = float(settings.style().get("retrain_hours", 20) if hours is None else hours)
    trained = datetime.fromisoformat(model["trained_at"])
    return ((now or datetime.now(timezone.utc)) - trained).total_seconds() >= hours * 3600


def refresh(path: Path, *, folder: Path | None = None, limit: int | None = None,
            log: Callable[[str], None] = lambda _m: None) -> str:
    """Read new screenshots with the local vision model (at most `limit`), fetch any missing price history, and
    retrain the style model. Returns a one-line summary. Raises NoFolder without a folder."""
    from trade_ideas.edge import screenshot_study

    folder = folder or saved_folder(path)
    if folder is None:
        raise NoFolder("no screenshot folder set yet (Journal › Real trades › Your screenshots)")
    if not Path(folder).is_dir():
        raise ValueError(f"the screenshot folder isn't there any more: {folder}")
    limit = int(settings.style().get("read_per_refresh", 30)) if limit is None else limit
    log(f"Reading up to {limit} new screenshots with the local vision model…")
    counts = screenshot_study.read(path, Path(folder), limit=limit or None, log=log)
    parts = [f"{counts['ok']} screenshots read" + (f", {counts['failed']} failed" if counts["failed"] else "")
             + (f", {counts['left']} left for next time" if counts["left"] else "")]
    log("Fetching price history for the stocks you looked at…")
    symbols = set(universe(path)) | set(looked_at(path, Path(folder)).symbol)
    got = download(path, symbols, log=log)
    if got.get("fetched"):
        parts.append(f"{got['fetched']} histories downloaded")
    log("Retraining your style model…")
    try:
        result = train(path, folder=Path(folder))
    except ValueError as error:
        parts.append(f"not retrained: {error}")
    else:
        metrics = result["metrics"]
        parts.append(f"style model retrained on {result['positives']} ticker-days you looked at "
                     f"(held-back AUC {metrics['auc']:.2f})" if metrics.get("auc") is not None else
                     f"style model retrained on {result['positives']} ticker-days you looked at")
    return "; ".join(parts)


def job(path: Path, args: dict[str, Any], log: Callable[[str], None]) -> tuple[str, str]:
    """Journal's 📸 buttons as a background job (trade_ideas.core.bg_jobs)."""
    try:
        return "success", refresh(path, limit=args.get("limit"), log=log).capitalize() + "."
    except NoFolder as error:
        return "warning", str(error).capitalize() + "."
    except Exception as error:  # noqa: BLE001 - shown on the page
        return "error", f"Couldn't update your style model: {error}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("download", "train"):
        sub.add_parser(name).add_argument("--folder", type=Path, default=None,
                                          help="screenshot folder: its file names count before they're read")
    scoring = sub.add_parser("score")
    scoring.add_argument("symbols", nargs="+")
    args = parser.parse_args(argv)
    path = settings.database_path()
    if args.command == "download":
        symbols = set(universe(path)) | set(looked_at(path, args.folder).symbol)
        print(f"Downloading {HISTORY_RANGE} of daily history for {len(symbols)} symbols...", flush=True)
        print(download(path, symbols, log=lambda m: print(m, flush=True)))
    elif args.command == "train":
        result = train(path, folder=args.folder)
        print(f"{result['positives']} ticker-days you looked at vs {result['negatives']} you didn't.")
        print("Held-back test:", result["metrics"])
        print("Your stocks, before you looked, were:")
        for line in describe(result["params"]):
            print("  -", line)
    else:
        print(score(path, [s.upper() for s in args.symbols]).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
