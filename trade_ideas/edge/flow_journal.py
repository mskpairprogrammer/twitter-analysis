"""Trade journal for real order-flow trades (stocks and options), with chart screenshots.

Each row records the order-flow context at entry (support level and its resting size, CVD and its trend,
book imbalance), the plan, the result, and your own label of whether it was a clean example of the
setup. Setups you watched but did not trade are logged as ``passed``: they are the negative examples a
model needs. Every row with support and resistance levels is settled from 5-minute bars: did the
underlying reach the target level before breaking the invalidation level, how far did it run before
the close (or the break), and did it reach an optional second, higher-timeframe target? Exported rows
are the labelled examples a pattern model can later be trained on.
"""

from __future__ import annotations

from contextlib import closing
from datetime import datetime, time as dtime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

from trade_ideas.core import medallion
from trade_ideas.edge import setups

INSTRUMENTS = ("stock", "call", "put")
ACTIONS = ("buy", "sell")
STATUSES = ("open", "closed", "passed")
CVD_TRENDS = ("rising", "flat", "falling")
LABELS = ("textbook", "partial", "not my setup")
# The four-step checklist (environment, location, confirmation, management): optional, filled in by you.
GAMMA_REGIMES = ("positive", "negative")          # price above the gamma flip = positive (rotation day)
LOCATIONS = ("discount", "value", "premium")      # entry vs the value area of the range or impulse
FIB_POCKET = ("yes", "no")                        # entry inside the 0.705-0.886 retracement pocket
CONFIRMATIONS = ("double failure", "single failure", "none")  # how many times the other side failed at the zone
CHECKLIST = ("gamma_regime", "call_wall", "put_wall", "gamma_flip", "location", "fib_pocket", "confirmation")
_CHOICES = {"gamma_regime": GAMMA_REGIMES, "location": LOCATIONS, "fib_pocket": FIB_POCKET,
            "confirmation": CONFIRMATIONS}
DEFAULT_SETUP = "CVD rising at support"
SHOT_DIR = "journal_screenshots"

# Pattern outcomes from the 5-minute replay. Only the final ones are stored.
TARGET_FIRST = "target first"
BROKE_FIRST = "broke first"
NEITHER = "neither by close"
UNCLEAR = "both in one bar"
PENDING = "pending"
NO_LEVELS = "needs levels"
NO_DATA = "no bar data"
FINAL_OUTCOMES = (TARGET_FIRST, BROKE_FIRST, NEITHER, UNCLEAR)
REACHED, NOT_REACHED = "reached", "not reached"
BREAK_TOLERANCE_PCT = 0.05  # a wick this far (in % of price) through the level still counts as holding
SESSION_CLOSE = dtime(16, 0)  # market timezone
BAR_MINUTES = 5

COLUMNS = [
    "id", "created_at", "opened_at", "ticker", "instrument", "action", "quantity", "strike", "expiry",
    "entry_price", "underlying_entry", "setup", "support", "support_size", "resistance", "cvd", "cvd_trend",
    "book_pct", "thesis", "exit_plan", "entry_shot", "status", "closed_at", "exit_price", "underlying_exit",
    "label", "lesson", "exit_shot", "pattern_outcome", "mfe_r", "mae_r", "settled_at", "target2", "run_r",
    "target2_outcome", "gamma_regime", "call_wall", "put_wall", "gamma_flip", "location", "fib_pocket",
    "confirmation", "notes", "broker_ref", "broker_close_ref",
]
_ADDED_V3 = {"target2": "REAL", "run_r": "REAL", "target2_outcome": "TEXT"}
_ADDED_V4 = {"gamma_regime": "TEXT", "call_wall": "REAL", "put_wall": "REAL", "gamma_flip": "REAL",
             "location": "TEXT", "fib_pocket": "TEXT", "confirmation": "TEXT", "notes": "TEXT",
             "broker_ref": "TEXT", "broker_close_ref": "TEXT"}

_SCHEMA = """
CREATE TABLE IF NOT EXISTS flow_trades (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at       TEXT NOT NULL,
    opened_at        TEXT NOT NULL,
    ticker           TEXT NOT NULL,
    instrument       TEXT NOT NULL CHECK (instrument IN ('stock', 'call', 'put')),
    action           TEXT NOT NULL CHECK (action IN ('buy', 'sell')),
    quantity         REAL NOT NULL CHECK (quantity > 0),
    strike           REAL,
    expiry           TEXT,
    entry_price      REAL,
    underlying_entry REAL,
    setup            TEXT,
    support          REAL,
    support_size     REAL,
    resistance       REAL,
    cvd              REAL,
    cvd_trend        TEXT CHECK (cvd_trend IS NULL OR cvd_trend IN ('rising', 'flat', 'falling')),
    book_pct         REAL,
    thesis           TEXT,
    exit_plan        TEXT,
    entry_shot       TEXT,
    status           TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'closed', 'passed')),
    closed_at        TEXT,
    exit_price       REAL,
    underlying_exit  REAL,
    label            TEXT CHECK (label IS NULL OR label IN ('textbook', 'partial', 'not my setup')),
    lesson           TEXT,
    exit_shot        TEXT,
    pattern_outcome  TEXT,
    mfe_r            REAL,
    mae_r            REAL,
    settled_at       TEXT,
    target2          REAL,
    run_r            REAL,
    target2_outcome  TEXT,
    gamma_regime     TEXT,
    call_wall        REAL,
    put_wall         REAL,
    gamma_flip       REAL,
    location         TEXT,
    fib_pocket       TEXT,
    confirmation     TEXT,
    notes            TEXT,
    broker_ref       TEXT,             -- Schwab order/fill this entry was imported from (or matched to)
    broker_close_ref TEXT              -- ... and the one that closed it
);
"""


def ensure_schema(database) -> None:
    """Create the table, add newer columns in place, or rebuild a first-version table.

    The first version had no 'passed' status (a CHECK constraint, so the table is rebuilt); the second
    lacked ``target2``, ``run_r`` and ``target2_outcome``; the third lacked the checklist columns and
    ``notes`` (both added in place).
    """
    row = database.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name='flow_trades'").fetchone()
    if row is None:
        database.executescript(_SCHEMA)
        database.commit()
        return
    if "pattern_outcome" in row[0]:
        present = {r[1] for r in database.execute("PRAGMA table_info(flow_trades)")}
        missing = {**_ADDED_V3, **_ADDED_V4}.items()
        added = [database.execute(f"ALTER TABLE flow_trades ADD COLUMN {n} {k}") for n, k in missing if n not in present]
        if added:
            database.commit()
        return
    old_columns = [r[1] for r in database.execute("PRAGMA table_info(flow_trades)")]
    keep = ", ".join(c for c in COLUMNS if c in old_columns)
    database.executescript(
        "BEGIN;"
        "ALTER TABLE flow_trades RENAME TO flow_trades_v1;"
        f"{_SCHEMA}"
        f"INSERT INTO flow_trades ({keep}) SELECT {keep} FROM flow_trades_v1;"
        "DROP TABLE flow_trades_v1;"
        "COMMIT;"
    )


def multiplier(instrument: str) -> int:
    return 1 if instrument == "stock" else 100


def bias(instrument: str, action: str) -> str:
    """Direction the trade profits from: buying calls/stock or selling puts is bullish."""
    bullish = (instrument == "put") == (action == "sell")
    return "bullish" if bullish else "bearish"


def _positive(value: float | None) -> float | None:
    """Treat 0 / blank form values as 'not given'."""
    return float(value) if value not in (None, "") and float(value) > 0 else None


def add_trade(
    path: Path,
    *,
    ticker: str,
    instrument: str,
    action: str,
    quantity: float,
    opened_at: datetime | str,
    status: str = "open",
    entry_price: float | None = None,
    strike: float | None = None,
    expiry: str | None = None,
    underlying_entry: float | None = None,
    setup: str | None = DEFAULT_SETUP,
    support: float | None = None,
    support_size: float | None = None,
    resistance: float | None = None,
    target2: float | None = None,
    cvd: float | None = None,
    cvd_trend: str | None = None,
    book_pct: float | None = None,
    thesis: str | None = None,
    exit_plan: str | None = None,
    gamma_regime: str | None = None,
    call_wall: float | None = None,
    put_wall: float | None = None,
    gamma_flip: float | None = None,
    location: str | None = None,
    fib_pocket: str | None = None,
    confirmation: str | None = None,
    notes: str | None = None,
) -> int:
    symbol = setups.normalize_symbol(ticker)
    if symbol is None:
        raise ValueError("a valid ticker is required")
    if instrument not in INSTRUMENTS:
        raise ValueError(f"instrument must be one of {', '.join(INSTRUMENTS)}")
    if action not in ACTIONS:
        raise ValueError("action must be buy or sell")
    if status not in ("open", "passed"):
        raise ValueError("a new entry is either open (taken) or passed (watched only)")
    if not quantity or quantity <= 0:
        raise ValueError("quantity must be positive")
    if instrument != "stock" and (not _positive(strike) or not expiry):
        raise ValueError("options need a strike and an expiry")
    if cvd_trend not in (None, *CVD_TRENDS):
        raise ValueError(f"cvd_trend must be one of {', '.join(CVD_TRENDS)}")
    if entry_price is not None and entry_price < 0:
        raise ValueError("entry price cannot be negative")
    checklist = {"gamma_regime": gamma_regime, "location": location, "fib_pocket": fib_pocket,
                 "confirmation": confirmation}
    _check_choices(checklist)
    _check_levels(_positive(underlying_entry), _positive(support), _positive(resistance))
    _check_target2(bias(instrument, action), _positive(underlying_entry), _positive(support),
                   _positive(resistance), _positive(target2))
    opened = opened_at.isoformat(timespec="seconds") if isinstance(opened_at, datetime) else str(opened_at)
    row = {
        "created_at": medallion.utc_now(), "opened_at": opened, "ticker": symbol, "instrument": instrument,
        "action": action, "quantity": float(quantity), "status": status,
        "strike": _positive(strike) if instrument != "stock" else None,
        "expiry": str(expiry) if instrument != "stock" and expiry else None,
        "entry_price": entry_price, "underlying_entry": _positive(underlying_entry),
        "setup": (setup or "").strip() or None, "support": _positive(support),
        "support_size": _positive(support_size), "resistance": _positive(resistance),
        "target2": _positive(target2), "cvd": cvd,
        "cvd_trend": cvd_trend, "book_pct": book_pct, "thesis": (thesis or "").strip() or None,
        "exit_plan": (exit_plan or "").strip() or None,
        **checklist, "call_wall": _positive(call_wall), "put_wall": _positive(put_wall),
        "gamma_flip": _positive(gamma_flip), "notes": (notes or "").strip() or None,
    }
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        cursor = db.execute(
            f"INSERT INTO flow_trades ({', '.join(row)}) VALUES ({', '.join('?' * len(row))})", tuple(row.values())
        )
        db.commit()
        return int(cursor.lastrowid)


def _check_choices(fields: dict[str, Any]) -> None:
    for name, value in fields.items():
        if name in _CHOICES and value not in (None, *_CHOICES[name]):
            raise ValueError(f"{name.replace('_', ' ')} must be one of {', '.join(_CHOICES[name])}")


def _check_levels(underlying: float | None, support: float | None, resistance: float | None) -> None:
    if support and resistance and support >= resistance:
        raise ValueError("support must be below resistance")
    if underlying and support and resistance and not support <= underlying <= resistance:
        raise ValueError("the underlying price at entry must be between support and resistance")


def _check_target2(direction: str, underlying, support, resistance, target2) -> None:
    """The second target must lie beyond the first one (or beyond entry) in the trade's direction."""
    if not target2:
        return
    sign = 1 if direction == "bullish" else -1
    first = (resistance if sign > 0 else support) or underlying
    if first and (target2 - first) * sign <= 0:
        side = "above resistance" if sign > 0 else "below support"
        raise ValueError(f"the second target must be {side} for a {direction} trade")


_EDITABLE = {"entry_price", "underlying_entry", "exit_price", "underlying_exit", "label", "lesson", "thesis",
             "exit_plan", "support", "support_size", "resistance", "cvd", "cvd_trend", "book_pct", "setup",
             "entry_shot", "exit_shot", "quantity", "opened_at", "target2", "notes", *CHECKLIST}
_LEVEL_FIELDS = ("underlying_entry", "support", "resistance", "target2")
_RESET_OUTCOME = dict(pattern_outcome=None, mfe_r=None, mae_r=None, settled_at=None, run_r=None, target2_outcome=None)


def update_trade(path: Path, trade_id: int, *, status: str | None = None, closed_at: str | None = None,
                 **fields: Any) -> None:
    """Change any editable field; ``status='closed'`` stamps ``closed_at``, other statuses clear it.

    Changing a price level (including the second target) or the entry time clears the stored outcome so
    the next settle recomputes it.
    """
    unknown = set(fields) - _EDITABLE
    if unknown:
        raise ValueError(f"cannot edit {', '.join(sorted(unknown))}")
    if fields.get("label") not in (None, *LABELS):
        raise ValueError(f"label must be one of {', '.join(LABELS)}")
    if fields.get("cvd_trend") not in (None, *CVD_TRENDS):
        raise ValueError(f"cvd_trend must be one of {', '.join(CVD_TRENDS)}")
    _check_choices(fields)
    if "quantity" in fields and (not fields["quantity"] or fields["quantity"] <= 0):
        raise ValueError("quantity must be positive")
    updates = dict(fields)
    if hasattr(updates.get("opened_at"), "isoformat"):
        updates["opened_at"] = updates["opened_at"].isoformat(timespec="seconds")
    if status is not None:
        if status not in STATUSES:
            raise ValueError(f"status must be one of {', '.join(STATUSES)}")
        updates["status"] = status
        updates["closed_at"] = (closed_at or medallion.utc_now()) if status == "closed" else None
    if not updates:
        return
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        names = ("closed_at", "opened_at", "instrument", "action", *_LEVEL_FIELDS)
        found = db.execute(f"SELECT {', '.join(names)} FROM flow_trades WHERE id=?", (trade_id,)).fetchone()
        if found is None:
            return
        current = dict(zip(names, found))
        if status == "closed" and current["closed_at"] and not closed_at:
            updates["closed_at"] = current["closed_at"]  # keep the first close time when re-saving a closed trade
        changed = {k: v for k, v in updates.items() if k in _LEVEL_FIELDS and v != current[k]}
        if changed:
            levels = {**current, **changed}
            _check_levels(levels["underlying_entry"], levels["support"], levels["resistance"])
            _check_target2(bias(current["instrument"], current["action"]), *(levels[k] for k in _LEVEL_FIELDS))
        if changed or updates.get("opened_at", current["opened_at"]) != current["opened_at"]:
            updates.update(_RESET_OUTCOME)
        assignments = ", ".join(f"{name}=?" for name in updates)
        db.execute(f"UPDATE flow_trades SET {assignments} WHERE id=?", (*updates.values(), trade_id))
        db.commit()


def set_broker_refs(path: Path, trade_id: int, *, open_ref: str | None = None, close_ref: str | None = None) -> None:
    """Record which broker order opened / closed an entry, so an import never adds or closes it twice."""
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        if open_ref is not None:
            db.execute("UPDATE flow_trades SET broker_ref=? WHERE id=?", (open_ref, trade_id))
        if close_ref is not None:
            db.execute("UPDATE flow_trades SET broker_close_ref=? WHERE id=?", (close_ref, trade_id))
        db.commit()


def delete_trade(path: Path, trade_id: int) -> None:
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        shots = db.execute("SELECT entry_shot, exit_shot FROM flow_trades WHERE id=?", (trade_id,)).fetchone()
        db.execute("DELETE FROM flow_trades WHERE id=?", (trade_id,))
        db.commit()
    for name in shots or ():
        if name:
            (screenshot_dir(path) / name).unlink(missing_ok=True)


def trades(path: Path) -> pd.DataFrame:
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        return pd.read_sql_query(f"SELECT {', '.join(COLUMNS)} FROM flow_trades ORDER BY opened_at DESC, id DESC", db)


# ------------------------------------------------------------------ levels and pattern outcome


def plan_levels(row) -> tuple[str, float | None, float | None, float | None]:
    """``(bias, target, invalidation, entry)`` for a row; bullish aims at resistance, bearish at support."""
    direction = bias(row["instrument"], row["action"])
    support, resistance, entry = (_num(row[k]) for k in ("support", "resistance", "underlying_entry"))
    if direction == "bullish":
        return direction, resistance, support, entry
    return direction, support, resistance, entry


def _num(value) -> float | None:
    return None if value is None or pd.isna(value) else float(value)


def risk_to_break(direction: str, entry: float | None, invalid: float | None) -> float | None:
    """Distance from entry to where the level counts as broken (the level plus the wick tolerance)."""
    if not entry or not invalid:
        return None
    sign = 1 if direction == "bullish" else -1
    return round(abs(entry - (invalid - sign * invalid * BREAK_TOLERANCE_PCT / 100)), 4)


def replay(row, bars: pd.DataFrame, now: datetime | None = None) -> dict[str, Any]:
    """Replay the 5-minute bars after entry until the invalidation level breaks or the session closes.

    ``bars`` are the ticker's 5-minute bars (``ts`` = UTC bar start). Only bars that start at or after the
    entry time count, so the rest of the entry bar is ignored. A wick less than ``BREAK_TOLERANCE_PCT``
    through the invalidation level still counts as holding. Moves are in R (1R = entry to the break point,
    see ``risk_to_break``):

    - ``pattern_outcome``: target first, broke first, both in one bar, or neither by close;
    - ``mfe_r`` / ``mae_r``: best and worst move until that outcome;
    - ``run_r``: best move until the break or the close, i.e. how far the move really went. The bar that
      breaks the level is left out, because the order of its high and low is unknown;
    - ``target2_outcome``: whether the optional second target was reached in that run;
    - ``complete``: the run is over (broken, or bars through the close), so the result can be stored.
    """
    direction, target, invalid, entry = plan_levels(row)
    result = {"pattern_outcome": NO_LEVELS, "mfe_r": None, "mae_r": None, "run_r": None,
              "target2_outcome": None, "complete": False}
    if not (target and invalid and entry):
        return result
    target2 = _num(row.get("target2"))
    tz = medallion.market_tz()
    opened = pd.Timestamp(row["opened_at"])
    opened = (opened.tz_localize(tz) if opened.tzinfo is None else opened).tz_convert(tz)
    close = pd.Timestamp(datetime.combine(opened.date(), SESSION_CLOSE), tz=tz)
    window = bars.assign(start=pd.to_datetime(bars["ts"], utc=True).dt.tz_convert(tz)) if not bars.empty else bars
    if not window.empty:
        window = window[(window["start"] >= opened) & (window["start"] < close)].sort_values("start")
    now_ts = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz)
    now_ts = (now_ts.tz_localize(tz) if now_ts.tzinfo is None else now_ts).tz_convert(tz)
    day_over = now_ts >= close
    risk = risk_to_break(direction, entry, invalid)
    sign = 1 if direction == "bullish" else -1
    tolerance = invalid * BREAK_TOLERANCE_PCT / 100
    outcome, best, worst, run, reached2, broken = None, 0.0, 0.0, 0.0, False, False
    for bar in window.itertuples(index=False):
        favourable = bar.high if sign > 0 else bar.low
        adverse = bar.low if sign > 0 else bar.high
        hit = (favourable - target) * sign >= 0
        broke = (invalid - adverse) * sign > tolerance
        if outcome is None:
            best = max(best, (favourable - entry) * sign / risk)
            worst = min(worst, (adverse - entry) * sign / risk)
            if hit or broke:
                outcome = UNCLEAR if hit and broke else TARGET_FIRST if hit else BROKE_FIRST
        if broke:
            broken = True
            break
        run = max(run, (favourable - entry) * sign / risk)
        reached2 = reached2 or bool(target2 and (favourable - target2) * sign >= 0)
    if window.empty:
        result["pattern_outcome"] = NO_DATA if day_over else PENDING
        return result
    finished = day_over and window["start"].iloc[-1] >= close - timedelta(minutes=BAR_MINUTES)
    complete = broken or finished
    if outcome is None:
        outcome = NEITHER if finished else PENDING
    t2 = None if not target2 else REACHED if reached2 else NOT_REACHED if complete else None
    return {"pattern_outcome": outcome, "mfe_r": round(best, 2), "mae_r": round(worst, 2), "run_r": round(run, 2),
            "target2_outcome": t2, "complete": complete}


def unsettled_tickers(frame: pd.DataFrame) -> list[str]:
    todo = frame[frame["settled_at"].isna()] if not frame.empty else frame
    return sorted(set(todo["ticker"])) if not todo.empty else []


def settle(path: Path, bars: pd.DataFrame, now: datetime | None = None) -> int:
    """Replay every unsettled row and store the ones whose run is over. Returns how many were settled."""
    frame = trades(path)
    todo = frame[frame["settled_at"].isna()]
    done = 0
    with closing(medallion.connect(path)) as db:
        for _, row in todo.iterrows():
            result = replay(row, bars[bars["symbol"] == row["ticker"]] if not bars.empty else bars, now)
            if result["complete"] and result["pattern_outcome"] in FINAL_OUTCOMES:
                db.execute(
                    "UPDATE flow_trades SET pattern_outcome=?, mfe_r=?, mae_r=?, run_r=?, target2_outcome=?, "
                    "settled_at=? WHERE id=?",
                    (result["pattern_outcome"], result["mfe_r"], result["mae_r"], result["run_r"],
                     result["target2_outcome"], medallion.utc_now(), int(row["id"])),
                )
                done += 1
        db.commit()
    return done


# ------------------------------------------------------------------ evaluation


def evaluate(frame: pd.DataFrame, bars: pd.DataFrame | None = None, now: datetime | None = None) -> pd.DataFrame:
    """Add P&L, result, reward/risk geometry and (for unsettled rows, if ``bars`` given) a live outcome."""
    out = frame.copy()
    extra = ("pnl", "result", "bias", "risk", "room", "rr", "room2", "rr2", "support_gap", "strike_gap",
             "minutes_after_open", "trade_of_day", "losses_before")
    if out.empty:
        for column in extra:
            out[column] = pd.Series(dtype="object" if column in ("result", "bias") else "float64")
        return out
    sign = out["action"].map({"buy": 1, "sell": -1})
    mult = out["instrument"].map(multiplier)
    closed = out["status"].eq("closed") & out["exit_price"].notna() & out["entry_price"].notna()
    pnl = (out["exit_price"] - out["entry_price"]) * out["quantity"] * mult * sign
    out["pnl"] = pnl.where(closed).round(2)
    out["result"] = [
        None if pd.isna(value) else ("win" if value > 0 else "loss" if value < 0 else "flat") for value in out["pnl"]
    ]
    out.loc[out["status"].eq("open"), "result"] = "open"
    out.loc[out["status"].eq("passed"), "result"] = "passed"
    geometry = [plan_levels(row) for _, row in out.iterrows()]
    out["bias"] = [g[0] for g in geometry]
    risk = pd.to_numeric(pd.Series([risk_to_break(d, e, i) for d, _, i, e in geometry], index=out.index))
    room = pd.to_numeric(pd.Series([abs(t - e) if e and t else None for _, t, _, e in geometry], index=out.index))
    out["risk"], out["room"] = risk.round(2), room.round(2)
    out["rr"] = (room / risk.where(risk > 0)).round(1)
    room2 = (out["target2"] - out["underlying_entry"]).abs()
    out["room2"] = room2.round(2)
    out["rr2"] = (room2 / risk.where(risk > 0)).round(1)
    out = session_context(out)
    out["support_gap"] = (out["underlying_entry"] - out["support"]).round(2)
    out["strike_gap"] = (out["underlying_entry"] - out["strike"]).round(2)
    if bars is not None:
        for index, row in out.iterrows():
            if pd.isna(row["settled_at"]):
                live = replay(row, bars[bars["symbol"] == row["ticker"]] if not bars.empty else bars, now)
                live.pop("complete")
                for key, value in live.items():
                    out.at[index, key] = value
    return out


def session_context(frame: pd.DataFrame) -> pd.DataFrame:
    """Add minutes_after_open (vs 9:30 New York), trade_of_day (taken trades only) and losses_before.

    losses_before counts the losing trades in a row just before this one on the same day, so the
    results can be split the way the video's "stop after two losses" rule needs."""
    out = frame.copy()
    stamps = pd.to_datetime(out["opened_at"], utc=True, errors="coerce", format="ISO8601").dt.tz_convert(medallion.EXCHANGE_TZ)
    opens = stamps.dt.normalize() + pd.Timedelta(hours=9, minutes=30)
    out["minutes_after_open"] = ((stamps - opens).dt.total_seconds() / 60).round()
    out["trade_of_day"] = pd.Series([None] * len(out), index=out.index, dtype="object")
    out["losses_before"] = pd.Series([None] * len(out), index=out.index, dtype="object")
    taken = out[out["status"] != "passed"].assign(_day=stamps.dt.date, _at=stamps)
    for _day, group in taken.sort_values("_at", kind="stable").groupby("_day"):
        streak = 0
        for number, (index, row) in enumerate(group.iterrows(), start=1):
            out.at[index, "trade_of_day"] = number
            out.at[index, "losses_before"] = streak
            pnl = row.get("pnl")
            streak = streak + 1 if pnl is not None and not pd.isna(pnl) and pnl < 0 else 0
    return out


def minutes_bucket(minutes) -> str | None:
    """The time-of-day groups the results are split by (the video's trader stopped at 90 minutes)."""
    if minutes is None or pd.isna(minutes):
        return None
    return ("pre-market" if minutes < 0 else "first 30 min" if minutes < 30 else "30-90 min" if minutes < 90
            else "after 90 min")


def summary(evaluated: pd.DataFrame) -> dict[str, Any]:
    done = evaluated[evaluated["pnl"].notna()] if not evaluated.empty else evaluated
    textbook = done[done["label"] == "textbook"] if not done.empty else done
    return {
        "trades": int((evaluated["status"] != "passed").sum()) if not evaluated.empty else 0,
        "passed": int((evaluated["status"] == "passed").sum()) if not evaluated.empty else 0,
        "open": int(evaluated["status"].eq("open").sum()) if not evaluated.empty else 0,
        "closed": len(done),
        "win_rate": float((done["pnl"] > 0).mean()) if len(done) else None,
        "total_pnl": float(done["pnl"].sum()) if len(done) else 0.0,
        "textbook_closed": len(textbook),
        "textbook_win_rate": float((textbook["pnl"] > 0).mean()) if len(textbook) else None,
    }


# The checklist steps the winners view counts: (label, column, the value that means the step was met).
STEPS = (("Gamma regime positive", "gamma_regime", "positive"), ("Gamma regime negative", "gamma_regime", "negative"),
         ("Entry at a discount", "location", "discount"), ("Inside the 0.705-0.886 pocket", "fib_pocket", "yes"),
         ("Double failure at the zone", "confirmation", "double failure"),
         ("Single failure at the zone", "confirmation", "single failure"))


def steps_by_result(evaluated: pd.DataFrame) -> pd.DataFrame:
    """Per checklist step, over closed trades where it was filled in: how often winners and losers had it, and
    the win rate with and without it."""
    columns = ["step", "trades", "in_winners", "in_losers", "win_rate_with", "win_rate_without"]
    if evaluated.empty or "pnl" not in evaluated:
        return pd.DataFrame(columns=columns)
    done = evaluated[evaluated["pnl"].notna() & (evaluated["pnl"] != 0)]
    rows = []
    for label, column, value in STEPS:
        filled = done[done[column].notna()] if column in done else done.iloc[0:0]
        if filled.empty:
            continue
        met, won = filled[column] == value, filled["pnl"] > 0
        rows.append({"step": label, "trades": len(filled),
                     "in_winners": float(met[won].mean()) if won.any() else None,
                     "in_losers": float(met[~won].mean()) if (~won).any() else None,
                     "win_rate_with": float(won[met].mean()) if met.any() else None,
                     "win_rate_without": float(won[~met].mean()) if (~met).any() else None})
    return pd.DataFrame(rows, columns=columns)


def outcome_table(evaluated: pd.DataFrame) -> pd.DataFrame:
    """Pattern hit rate by taken/passed and by label: is your filter (and your label) adding anything?"""
    columns = ["group", "settled", "target_first", "broke_first", "hit_rate", "avg_rr", "avg_mfe_r", "avg_run_r",
               "target2_set", "target2_rate"]
    if evaluated.empty:
        return pd.DataFrame(columns=columns)
    decided = evaluated[evaluated["pattern_outcome"].isin((TARGET_FIRST, BROKE_FIRST))]
    if decided.empty:
        return pd.DataFrame(columns=columns)
    decided = decided.assign(
        taken=decided["status"].map(lambda s: "passed" if s == "passed" else "taken"),
        label_group=decided["label"].fillna("unlabelled"),
    )
    groups = [("all", decided)]
    groups += [(name, part) for name, part in decided.groupby("taken")]
    groups += [(f"label: {name}", part) for name, part in decided.groupby("label_group")]
    # The checklist: each filled-in condition gets its own rows, so you can see which ones matter for you.
    conditions = {
        "gamma": decided.get("gamma_regime"), "location": decided.get("location"),
        "fib pocket": decided.get("fib_pocket"), "confirmation": decided.get("confirmation"),
        "time": decided["minutes_after_open"].map(minutes_bucket) if "minutes_after_open" in decided else None,
        "losses before": decided["losses_before"].map(lambda n: None if n is None or pd.isna(n) else
                                                      ("0" if n == 0 else "1" if n == 1 else "2+"))
        if "losses_before" in decided else None,
    }
    for title, values in conditions.items():
        if values is None:
            continue
        for name, part in decided.groupby(values.dropna()):
            groups.append((f"{title}: {name}", part))
    rows = []
    for name, part in groups:
        hits = int((part["pattern_outcome"] == TARGET_FIRST).sum())
        rows.append({
            "group": name, "settled": len(part), "target_first": hits, "broke_first": len(part) - hits,
            "hit_rate": hits / len(part), "avg_rr": part["rr"].mean(), "avg_mfe_r": part["mfe_r"].mean(),
            "avg_run_r": part["run_r"].mean(), "target2_set": int(part["target2_outcome"].notna().sum()),
            "target2_rate": (part["target2_outcome"] == REACHED).mean() if part["target2_outcome"].notna().any()
            else None,
        })
    return pd.DataFrame(rows, columns=columns)


# ------------------------------------------------------------------ screenshots and export


def screenshot_dir(path: Path) -> Path:
    return Path(path).resolve().parent / SHOT_DIR


def save_screenshot(path: Path, trade_id: int, kind: str, data: bytes, filename: str) -> str:
    """Store an uploaded chart image next to the database and record it on the trade."""
    if kind not in ("entry", "exit"):
        raise ValueError("kind must be entry or exit")
    suffix = Path(filename).suffix.lower()
    if suffix not in (".png", ".jpg", ".jpeg", ".webp", ".gif"):
        raise ValueError("screenshot must be a PNG, JPG, WEBP or GIF image")
    folder = screenshot_dir(path)
    folder.mkdir(parents=True, exist_ok=True)
    name = f"trade{trade_id}_{kind}_{datetime.now():%Y%m%d%H%M%S}{suffix}"
    (folder / name).write_bytes(data)
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        old = db.execute(f"SELECT {kind}_shot FROM flow_trades WHERE id=?", (trade_id,)).fetchone()
    update_trade(path, trade_id, **{f"{kind}_shot": name})
    if old and old[0] and old[0] != name:
        (folder / old[0]).unlink(missing_ok=True)
    return name


def export_csv(evaluated: pd.DataFrame) -> bytes:
    """Every row with its context, label, geometry and outcome: the training rows for a pattern model."""
    return evaluated.to_csv(index=False).encode("utf-8")
