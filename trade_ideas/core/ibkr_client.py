"""Read-only option data from Interactive Brokers, through TWS or IB Gateway running on this PC.

The app asks for an option chain and gets it back in the same shape as Schwab's (``underlyingPrice``,
``callExpDateMap`` / ``putExpDateMap`` keyed ``"YYYY-MM-DD:days"`` then strike, each contract with
``bid``, ``ask``, ``mark``, ``last``, ``volatility`` in %, ``delta``, ``gamma``, ``theta``, ``vega``,
``openInterest``, ``daysToExpiration``). So implied volatility, expected move, IV rank and the gamma levels
(edge/vol.py, edge/gamma.py) work unchanged whichever broker supplied the chain.

**Read-only.** The connection is opened with ``readonly=True`` and downloads no positions, orders or
account data; nothing here can place an order. Also tick *Read-Only API* in TWS (File > Global
Configuration > API > Settings), with *Enable ActiveX and Socket Clients* on and connections limited to
localhost.

**Which library.** ``[ibkr] backend`` picks the implementation behind one small interface (``Backend``):

* ``"ib_async"`` (built): the maintained successor of ib_insync. Short, readable and widely used.
* ``"ibapi"`` (IBKR's official TWS API): the slot is defined (``IbApiBackend``) for a future switch;
  only this module would change.

**Market data.** ``[ibkr] market_data_type`` 4 (delayed-frozen) returns live data when the account has the
subscriptions (OPRA for options) and 15-minute-delayed or last-known values otherwise, so it also works
outside market hours. IBKR allows about 100 simultaneous quote lines, so contracts are requested in
batches of ``[ibkr] batch``.

    python -m trade_ideas.core.ibkr_client status
    python -m trade_ideas.core.ibkr_client chain MU
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
from datetime import date, datetime
from typing import Any, Protocol

from trade_ideas.core import settings

DEFAULTS: dict[str, Any] = {
    "enabled": True,
    "backend": "ib_async",
    "host": "127.0.0.1",
    "port": 7496,            # TWS live; 7497 TWS paper, 4001 / 4002 IB Gateway live / paper
    "client_id": 23,         # any number not used by another API app connected to the same TWS
    "market_data_type": 4,   # 1 live, 2 frozen, 3 delayed, 4 delayed-frozen (live when subscribed)
    "max_expiries": 4,       # nearest expirations within `days`
    "strike_pct": 12,        # strikes within this % of the price
    "batch": 45,             # contracts quoted at once (IBKR caps simultaneous lines at ~100)
    "wait_s": 3.0,           # seconds a batch streams before it is read
    "timeout_s": 8.0,        # connect timeout
}


class NotReachable(RuntimeError):
    """TWS / IB Gateway isn't running, logged in or accepting API connections."""


def config() -> dict[str, Any]:
    try:
        return {**DEFAULTS, **settings.section("ibkr")}
    except KeyError:
        return dict(DEFAULTS)


# ------------------------------------------------------------------ the shared shape


def _num(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) and number != -1 else None  # IBKR sends -1 for "no value"


def to_chain(spot: float | None, rows: list[dict[str, Any]], *, today: date | None = None) -> dict[str, Any]:
    """Schwab-shaped chain from flat rows: {expiry 'YYYYMMDD', strike, right 'C'/'P', bid, ask, last, iv
    (a fraction), delta, gamma, theta, vega, oi}."""
    today = today or date.today()
    chain: dict[str, Any] = {"underlyingPrice": spot, "callExpDateMap": {}, "putExpDateMap": {}, "source": "ibkr"}
    for row in rows:
        expiry = datetime.strptime(str(row["expiry"]), "%Y%m%d").date()
        days = (expiry - today).days
        side = "callExpDateMap" if str(row["right"]).upper().startswith("C") else "putExpDateMap"
        bid, ask, last = _num(row.get("bid")), _num(row.get("ask")), _num(row.get("last"))
        mark = (bid + ask) / 2 if bid is not None and ask is not None and ask > 0 and bid >= 0 else None
        iv = _num(row.get("iv"))
        item = {
            "strikePrice": float(row["strike"]), "bid": bid, "ask": ask, "last": last, "mark": mark,
            "volatility": round(iv * 100, 3) if iv is not None and iv > 0 else None,
            "delta": _num(row.get("delta")), "gamma": _num(row.get("gamma")), "theta": _num(row.get("theta")),
            "vega": _num(row.get("vega")), "openInterest": _num(row.get("oi")) or 0.0, "daysToExpiration": days,
        }
        strikes = chain[side].setdefault(f"{expiry.isoformat()}:{days}", {})
        strikes.setdefault(f"{float(row['strike']):.1f}", []).append(item)
    return chain


def pick_contracts(spot: float, expirations: list[str], strikes: list[float], *, days: int, max_expiries: int,
                   strike_pct: float, today: date | None = None, min_days: int = 2) -> tuple[list[str], list[float]]:
    """The nearest `max_expiries` expirations between `min_days` and `days` out, and the strikes within
    `strike_pct`% of the price."""
    today = today or date.today()
    near = []
    for text in sorted(set(expirations)):
        left = (datetime.strptime(text, "%Y%m%d").date() - today).days
        if min_days <= left <= days:
            near.append(text)
    band = spot * strike_pct / 100
    return near[:max_expiries], sorted(s for s in set(strikes) if abs(s - spot) <= band)


# ------------------------------------------------------------------ backends


class Backend(Protocol):
    def option_rows(self, symbol: str, *, days: int, min_days: int = 2) -> tuple[float | None, list[dict[str, Any]]]:
        """(spot price, flat contract rows) for one underlying."""

    def close(self) -> None: ...


class IbAsyncBackend:
    """TWS / IB Gateway through ib_async."""

    def __init__(self, cfg: dict[str, Any]):
        try:
            asyncio.get_event_loop()
        except RuntimeError:  # a worker thread without a loop (e.g. a Streamlit job)
            asyncio.set_event_loop(asyncio.new_event_loop())
        import ib_async

        self.cfg, self.lib = cfg, ib_async
        self.ib = ib_async.IB()
        try:
            self.ib.connect(cfg["host"], int(cfg["port"]), clientId=int(cfg["client_id"]),
                            timeout=float(cfg["timeout_s"]), readonly=True,
                            fetchFields=ib_async.StartupFetch(0))  # no positions, orders or account data
        except Exception as error:  # noqa: BLE001 - refused, timed out, not logged in
            raise NotReachable(f"can't reach TWS / IB Gateway at {cfg['host']}:{cfg['port']} "
                               f"({type(error).__name__}: {error})") from error
        self.ib.reqMarketDataType(int(cfg["market_data_type"]))

    def _spot(self, stock) -> float | None:
        [ticker] = self.ib.reqTickers(stock)
        for value in (ticker.marketPrice(), ticker.last, ticker.close):
            if _num(value):
                return float(value)
        return None

    def option_rows(self, symbol: str, *, days: int, min_days: int = 2) -> tuple[float | None, list[dict[str, Any]]]:
        lib, cfg = self.lib, self.cfg
        stock = lib.Stock(symbol.upper(), "SMART", "USD")
        if not self.ib.qualifyContracts(stock):
            raise ValueError(f"IBKR doesn't know {symbol}")
        spot = self._spot(stock)
        if not spot:
            return None, []
        params = [p for p in self.ib.reqSecDefOptParams(stock.symbol, "", "STK", stock.conId)
                  if p.exchange == "SMART"]
        if not params:
            return spot, []
        chosen = max(params, key=lambda p: len(p.strikes))
        expiries, strikes = pick_contracts(spot, list(chosen.expirations), list(chosen.strikes), days=days,
                                           max_expiries=int(cfg["max_expiries"]),
                                           strike_pct=float(cfg["strike_pct"]), min_days=min_days)
        wanted = [lib.Option(stock.symbol, e, k, r, "SMART", tradingClass=chosen.tradingClass,
                             multiplier=chosen.multiplier, currency="USD")
                  for e in expiries for k in strikes for r in ("C", "P")]
        contracts = [c for c in self.ib.qualifyContracts(*wanted) if c and getattr(c, "conId", 0)]
        rows: list[dict[str, Any]] = []
        size = max(1, int(cfg["batch"]))
        for start in range(0, len(contracts), size):
            batch = contracts[start:start + size]
            tickers = [self.ib.reqMktData(c, genericTickList="101", snapshot=False) for c in batch]
            self.ib.sleep(float(cfg["wait_s"]))
            for contract, ticker in zip(batch, tickers):
                greeks = ticker.modelGreeks
                oi = ticker.callOpenInterest if contract.right == "C" else ticker.putOpenInterest
                rows.append({"expiry": contract.lastTradeDateOrContractMonth, "strike": contract.strike,
                             "right": contract.right, "bid": ticker.bid, "ask": ticker.ask,
                             "last": ticker.last if _num(ticker.last) else ticker.close,
                             "iv": getattr(greeks, "impliedVol", None), "delta": getattr(greeks, "delta", None),
                             "gamma": getattr(greeks, "gamma", None), "theta": getattr(greeks, "theta", None),
                             "vega": getattr(greeks, "vega", None), "oi": oi})
                self.ib.cancelMktData(contract)
        return spot, rows

    def close(self) -> None:
        try:
            self.ib.disconnect()
        except Exception:  # noqa: BLE001
            pass


class IbApiBackend:
    """IBKR's official TWS API (``ibapi``), for a future switch: implement ``option_rows`` and ``close`` with
    EClient / EWrapper (request ids, callbacks on a reader thread) and set ``[ibkr] backend = "ibapi"``."""

    def __init__(self, cfg: dict[str, Any]):
        raise NotImplementedError('the ibapi backend isn\'t built yet: set [ibkr] backend = "ib_async"')

    def option_rows(self, symbol: str, *, days: int, min_days: int = 2):  # pragma: no cover - not built
        raise NotImplementedError

    def close(self) -> None:  # pragma: no cover - not built
        pass


BACKENDS = {"ib_async": IbAsyncBackend, "ibapi": IbApiBackend}


def connect(cfg: dict[str, Any] | None = None) -> Backend:
    cfg = cfg or config()
    name = str(cfg.get("backend") or "ib_async")
    if name not in BACKENDS:
        raise ValueError(f"unknown [ibkr] backend {name!r}: use one of {', '.join(BACKENDS)}")
    return BACKENDS[name](cfg)


# ------------------------------------------------------------------ what the app calls


def option_chain(symbol: str, *, days: int = 45, min_days: int = 2, backend: Backend | None = None) -> dict[str, Any]:
    """One underlying's option chain, Schwab-shaped. Opens and closes its own connection unless given one."""
    own = backend is None
    backend = backend or connect()
    try:
        spot, rows = backend.option_rows(symbol, days=days, min_days=min_days)
    finally:
        if own:
            backend.close()
    return to_chain(spot, rows)


def chain_fetcher(days: int = 45, min_days: int = 2):
    """A ``fetch(symbol)`` for gamma.snapshot that reuses one connection for every symbol of a run. Call
    ``.close()`` on it when done."""
    state: dict[str, Any] = {"backend": None}

    def fetch(symbol: str) -> dict[str, Any]:
        if state["backend"] is None:
            state["backend"] = connect()
        return option_chain(symbol, days=days, min_days=min_days, backend=state["backend"])

    def close() -> None:
        if state["backend"] is not None:
            state["backend"].close()
            state["backend"] = None

    fetch.close = close  # type: ignore[attr-defined]
    return fetch


def status(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """{"enabled", "reachable", "error"}: is TWS / IB Gateway up and accepting this app?"""
    cfg = cfg or config()
    if not cfg["enabled"]:
        return {"enabled": False, "reachable": False, "error": "turned off ([ibkr] enabled)"}
    try:
        connect(cfg).close()
    except Exception as error:  # noqa: BLE001
        return {"enabled": True, "reachable": False, "error": str(error)[:300]}
    return {"enabled": True, "reachable": True, "error": None}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status")
    one = sub.add_parser("chain")
    one.add_argument("symbol")
    one.add_argument("--days", type=int, default=45)
    args = parser.parse_args(argv)
    if args.command == "status":
        print(status())
        return 0
    from trade_ideas.edge import gamma, vol

    data = option_chain(args.symbol, days=args.days)
    count = sum(len(v) for side in ("callExpDateMap", "putExpDateMap") for e in data[side].values() for v in e.values())
    iv, iv_days = vol.atm_iv(data)
    print(json.dumps({"symbol": args.symbol.upper(), "spot": data["underlyingPrice"], "contracts": count,
                      "atm_iv": iv, "iv_days": iv_days, "gamma": gamma.levels(data)}, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
