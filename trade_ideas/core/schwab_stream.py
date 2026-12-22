"""Schwab streaming (read-only): Level 1 quotes and the Level 2 order book over Schwab's websocket.

The same feed thinkorswim draws from. Sign-in is the one in `schwab_client` (the access token goes in the LOGIN
request); the socket address and ids come from `/trader/v1/userPreference`. Nothing here places orders: only
the LOGIN, SUBS, ADD and LOGOUT commands are ever sent.

Services used:

- `LEVELONE_EQUITIES`: bid, ask, last, sizes and the day's total volume. Updates carry only the fields that
  changed, so the caller keeps the last value of each field.
- `NASDAQ_BOOK` / `NYSE_BOOK`: price levels on each side (`"2"` bids, `"3"` asks), each
  `{"0": price, "1": shares, "2": number of market makers, "3": [...]}`. A stock shows up on the book of the
  exchange that lists it, so both are subscribed.
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any, Callable, Iterable

from trade_ideas.core import schwab_client

LEVEL_ONE = "LEVELONE_EQUITIES"
BOOKS = ("NASDAQ_BOOK", "NYSE_BOOK")
# 0 symbol, 1 bid, 2 ask, 3 last, 4 bid size, 5 ask size, 8 total volume, 9 last size, 34 quote time, 35 trade time
LEVEL_ONE_FIELDS = "0,1,2,3,4,5,8,9,34,35"
BOOK_FIELDS = "0,1,2,3"


class StreamError(schwab_client.SchwabError):
    """The streamer refused the login or a subscription."""


def streamer_info(*, get: Callable[..., Any] = schwab_client.get) -> dict[str, Any]:
    """Socket URL and the customer / correlation / channel / function ids Schwab wants in every request."""
    prefs = get("/trader/v1/userPreference") or {}
    info = (prefs.get("streamerInfo") or [None])[0] if isinstance(prefs, dict) else None
    if not info or not info.get("streamerSocketUrl"):
        raise StreamError("Schwab's user preferences have no streamer address (is Market Data Production on the app?)")
    return info


def _request(info: dict[str, Any], requestid: int, service: str, command: str,
             parameters: dict[str, Any]) -> dict[str, Any]:
    return {"requestid": str(requestid), "service": service, "command": command,
            "SchwabClientCustomerId": info.get("schwabClientCustomerId", ""),
            "SchwabClientCorrelId": info.get("schwabClientCorrelId", ""), "parameters": parameters}


def login_request(info: dict[str, Any], token: str, requestid: int = 0) -> str:
    return json.dumps({"requests": [_request(info, requestid, "ADMIN", "LOGIN", {
        "Authorization": token, "SchwabClientChannel": info.get("schwabClientChannel", ""),
        "SchwabClientFunctionId": info.get("schwabClientFunctionId", "")})]})


def subs_request(info: dict[str, Any], symbols: Iterable[str], requestid: int, *, command: str = "SUBS") -> str:
    """Level 1 and both books for `symbols` in one message. SUBS replaces what's subscribed; ADD adds to it."""
    keys = ",".join(s.upper() for s in symbols)
    reqs = [_request(info, requestid, LEVEL_ONE, command, {"keys": keys, "fields": LEVEL_ONE_FIELDS})]
    reqs += [_request(info, requestid + 1 + i, book, command, {"keys": keys, "fields": BOOK_FIELDS})
             for i, book in enumerate(BOOKS)]
    return json.dumps({"requests": reqs})


def parse(raw: str | bytes) -> list[tuple[str, int, list[dict[str, Any]]]]:
    """(service, timestamp ms, content rows) for each data block of a message. A failed LOGIN raises StreamError;
    other responses and heartbeats give nothing."""
    try:
        message = json.loads(raw)
    except ValueError:
        return []
    for response in message.get("response", []) or []:
        code = (response.get("content") or {}).get("code", 0)
        if response.get("command") == "LOGIN" and code not in (0, None):
            raise StreamError(f"Schwab streamer login failed: {(response.get('content') or {}).get('msg', code)}")
        if code not in (0, None, 26):  # 26: subscription changed, fine
            raise StreamError(f"Schwab streamer {response.get('service')} {response.get('command')} failed: "
                              f"{(response.get('content') or {}).get('msg', code)}")
    out = []
    for block in message.get("data", []) or []:
        content = block.get("content")
        if isinstance(content, list):
            out.append((str(block.get("service")), int(block.get("timestamp") or 0), content))
    return out


async def stream(symbols: Callable[[], list[str]], on_data: Callable[[str, int, list[dict[str, Any]]], None], *,
                 until: float, every: Callable[[], None] | None = None, resubscribe_s: float = 1800,
                 connect: Callable[..., Any] | None = None, info: dict[str, Any] | None = None,
                 token: Callable[[], str] = schwab_client.access_token, log: Callable[[str], None] = print,
                 first_pause_s: float = 2.0) -> None:
    """Stream Level 1 and the books for `symbols()` until the unix time `until`, calling `on_data` per block and
    `every` about once a second. New symbols from `symbols()` are added every `resubscribe_s`. A dropped socket
    reconnects with a growing pause (up to a minute); a refused login stops it."""
    if connect is None:
        import websockets

        connect = websockets.connect
    pause = first_pause_s
    while time.time() < until:
        try:
            details = info or streamer_info()
            async with connect(details["streamerSocketUrl"], max_size=None) as socket:
                await socket.send(login_request(details, token()))
                parse(await asyncio.wait_for(socket.recv(), 30))  # raises when the login is refused
                watched = list(dict.fromkeys(symbols()))
                if not watched:
                    log("Nothing to watch")
                    return
                await socket.send(subs_request(details, watched, 1))
                log(f"Streaming {len(watched)} symbols: {', '.join(watched)}")
                pause, requestid, checked = first_pause_s, 10, time.time()
                while time.time() < until:
                    try:
                        raw = await asyncio.wait_for(socket.recv(), 1.0)
                        for service, stamp, rows in parse(raw):
                            on_data(service, stamp, rows)
                    except asyncio.TimeoutError:
                        pass
                    if every:
                        every()
                    if time.time() - checked > resubscribe_s:
                        checked = time.time()
                        new = [s for s in dict.fromkeys(symbols()) if s not in watched]
                        if new:
                            await socket.send(subs_request(details, new, requestid, command="ADD"))
                            requestid += 5
                            watched += new
                            log(f"Added {', '.join(new)}")
                try:
                    await socket.send(json.dumps({"requests": [_request(details, 99, "ADMIN", "LOGOUT", {})]}))
                except Exception:  # noqa: BLE001 - closing anyway
                    pass
                return
        except (StreamError, schwab_client.NotSignedIn):
            raise
        except Exception as error:  # noqa: BLE001 - network drops: reconnect
            if every:
                every()
            log(f"Stream dropped ({type(error).__name__}: {error}); reconnecting in {pause:.0f}s")
            await asyncio.sleep(pause)
            pause = min(pause * 2, 60.0)
