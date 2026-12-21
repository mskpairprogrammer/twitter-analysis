"""Import Schwab fills into the Trade journal, so price, time and size are never typed by hand.

* **Fills to orders.** Each Schwab TRADE transaction carries the instrument (stock or option), the signed
  amount (negative = sold), the price and whether it opened or closed a position. Fills of one order on one
  contract are combined into one (volume-weighted price, earliest time).
* **Opening orders** become journal entries ("open"), with that day's gamma snapshot filled in when there is
  one. An entry you typed yourself for the same contract, side and roughly the same time (within
  `MATCH_MINUTES`) is matched instead of duplicated: it keeps your notes and context and gains the broker's
  prices.
* **Closing orders** close the oldest matching open entry (same contract, opposite side) at the fill price
  and time. An entry you already closed by hand gets the broker's exit price and time.
* Each entry remembers the order ids it came from, so importing the same days again changes nothing.

Options that expire worthless have no closing trade at Schwab: close those by hand (exit price 0).
The order-flow context (support, CVD, checklist, notes) is yours to add; the import only fills the facts.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

import pandas as pd

from trade_ideas.core import settings
from trade_ideas.edge import flow_journal

MATCH_MINUTES = 15
ASSETS = {"OPTION", "EQUITY", "COLLECTIVE_INVESTMENT", "ETF"}


def _time(stamp: str) -> datetime | None:
    text = str(stamp or "").strip().replace("Z", "+00:00")
    for parse in (datetime.fromisoformat, lambda t: datetime.strptime(t, "%Y-%m-%dT%H:%M:%S%z")):
        try:
            moment = parse(text)
            return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    return None


def fills(transactions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One row per stock/option leg of each TRADE transaction (fees and cash legs are skipped)."""
    rows = []
    for txn in transactions:
        if txn.get("type", "TRADE") != "TRADE" or str(txn.get("status", "VALID")).upper() not in ("VALID", ""):
            continue
        moment = _time(txn.get("time") or txn.get("tradeDate"))
        for item in txn.get("transferItems") or []:
            instrument = item.get("instrument") or {}
            asset = str(instrument.get("assetType", "")).upper()
            amount, price = item.get("amount"), item.get("price")
            if asset not in ASSETS or not amount or price is None or moment is None:
                continue
            option = asset == "OPTION"
            put_call = str(instrument.get("putCall", "")).lower()
            expiry = str(instrument.get("expirationDate") or "")[:10] or None
            rows.append({
                "order": str(txn.get("orderId") or txn.get("activityId")), "activity": str(txn.get("activityId")),
                "time": moment, "contract": str(instrument.get("symbol") or ""),
                "ticker": str(instrument.get("underlyingSymbol") or instrument.get("symbol") or "").upper()
                if option else str(instrument.get("symbol") or "").upper(),
                "instrument": put_call if option and put_call in ("put", "call") else "stock",
                "strike": float(instrument["strikePrice"]) if option and instrument.get("strikePrice") else None,
                "expiry": expiry if option else None,
                "action": "buy" if float(amount) > 0 else "sell", "quantity": abs(float(amount)),
                "price": float(price), "effect": str(item.get("positionEffect") or "").upper(),
            })
    return rows


def orders(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Combine the fills of one order on one contract: total size, volume-weighted price, earliest time."""
    grouped: dict[tuple, dict[str, Any]] = {}
    for row in rows:
        key = (row["order"], row["contract"], row["action"], row["effect"])
        found = grouped.get(key)
        if found is None:
            grouped[key] = {**row, "ref": f"schwab:{row['order']}:{row['contract'].replace(' ', '')}:{row['action']}",
                            "_value": row["price"] * row["quantity"]}
            continue
        found["quantity"] += row["quantity"]
        found["_value"] += row["price"] * row["quantity"]
        found["time"] = min(found["time"], row["time"])
    out = []
    for order in grouped.values():
        order["price"] = round(order.pop("_value") / order["quantity"], 4)
        out.append(order)
    return sorted(out, key=lambda o: o["time"])


def _same_contract(row: Any, order: dict[str, Any]) -> bool:
    if row["ticker"] != order["ticker"] or row["instrument"] != order["instrument"]:
        return False
    if order["instrument"] == "stock":
        return True
    return (row["strike"] is not None and not pd.isna(row["strike"]) and abs(float(row["strike"]) - order["strike"]) < 1e-6
            and str(row["expiry"])[:10] == order["expiry"])


def import_orders(path: Path, found: list[dict[str, Any]], *, gamma_fields: Callable[[str, str], dict] | None = None,
                  checklist_fields: Callable[[str, str, str], dict] | None = None) -> dict[str, int]:
    """Apply opening and closing orders to the journal (see the module docstring); returns counts.

    New entries get the day's gamma levels and the pullback checklist (location, pocket, confirmation) from the
    daily bars before the trade day."""
    from trade_ideas.edge import gamma
    from trade_ideas.edge import pullback

    steps = checklist_fields or (lambda ticker, side, day: pullback.journal_fields(path, ticker, side, day))

    zone = ZoneInfo(settings.display_timezone())
    lookup = gamma_fields or (lambda ticker, day: gamma.journal_fields(path, ticker, day))
    counts = {"added": 0, "matched": 0, "closed": 0, "unchanged": 0, "unmatched_closes": 0}
    for order in found:
        journal = flow_journal.trades(path)
        refs = set(journal["broker_ref"].dropna()) | set(journal["broker_close_ref"].dropna())
        if order["ref"] in refs:
            counts["unchanged"] += 1
            continue
        opened = order["time"].astimezone(zone)
        closing = order["effect"] == "CLOSING" or (order["effect"] != "OPENING" and _is_close(journal, order))
        if not closing:
            when = pd.to_datetime(journal["opened_at"], utc=True, errors="coerce", format="ISO8601")
            near = (when - order["time"]).abs() <= timedelta(minutes=MATCH_MINUTES)
            manual = [i for i, r in journal.iterrows() if near[i] and pd.isna(r["broker_ref"]) and r["status"] != "passed"
                      and r["action"] == order["action"] and _same_contract(r, order)]
            if manual:
                trade_id = int(journal.loc[manual[0], "id"])
                fields = {"entry_price": order["price"], "quantity": order["quantity"], "opened_at": opened}
                flow_journal.update_trade(path, trade_id, **fields)
                flow_journal.set_broker_refs(path, trade_id, open_ref=order["ref"])
                counts["matched"] += 1
                continue
            day = order["time"].astimezone(ZoneInfo("America/New_York")).date().isoformat()
            trade_id = flow_journal.add_trade(
                path, ticker=order["ticker"], instrument=order["instrument"], action=order["action"],
                quantity=order["quantity"], opened_at=opened, entry_price=order["price"], strike=order["strike"],
                expiry=order["expiry"], setup=None, **lookup(order["ticker"], day),
                **steps(order["ticker"], "long" if flow_journal.bias(order["instrument"], order["action"]) == "bullish"
                        else "short", day))
            flow_journal.set_broker_refs(path, trade_id, open_ref=order["ref"])
            counts["added"] += 1
            continue
        candidates = [i for i, r in journal.iterrows() if pd.isna(r["broker_close_ref"]) and r["status"] != "passed"
                      and r["action"] != order["action"] and _same_contract(r, order)
                      and pd.to_datetime(r["opened_at"], utc=True, format="ISO8601") <= order["time"]]
        if not candidates:
            counts["unmatched_closes"] += 1
            continue
        oldest = min(candidates, key=lambda i: pd.to_datetime(journal.loc[i, "opened_at"], utc=True, format="ISO8601"))
        trade_id = int(journal.loc[oldest, "id"])
        flow_journal.update_trade(path, trade_id, status="closed", exit_price=order["price"],
                                  closed_at=order["time"].astimezone(timezone.utc).isoformat(timespec="seconds"))
        flow_journal.set_broker_refs(path, trade_id, close_ref=order["ref"])
        counts["closed"] += 1
    return counts


def _is_close(journal: pd.DataFrame, order: dict[str, Any]) -> bool:
    """Without a positionEffect (some stock fills), an order opposite an open entry is taken as its close."""
    return any(r["status"] == "open" and r["action"] != order["action"] and _same_contract(r, order)
               for _, r in journal.iterrows())


def run(path: Path, *, days: int | None = None, now: datetime | None = None) -> dict[str, int]:
    """Fetch the last `days` of fills from every Schwab account and import them."""
    from trade_ideas.core import schwab_client

    span = int(days or settings.schwab()["import_days"])
    end = now or datetime.now(timezone.utc)
    start = end - timedelta(days=span)
    stamp = (lambda m: m.strftime("%Y-%m-%dT%H:%M:%S.000Z"))
    transactions: list[dict[str, Any]] = []
    for account in schwab_client.account_hashes():
        transactions += schwab_client.transactions(account, stamp(start), stamp(end))
    return import_orders(path, orders(fills(transactions)))
