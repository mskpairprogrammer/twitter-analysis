"""Your TradingView account through TradingView's MCP server, only when you press a button.

What it does (and nothing else): send a list of tickers to a named watchlist, set or move price alerts at your
entries, stops and targets, and read one ticker's technical rating or news headlines. It never places orders, paper
or real, and nothing here runs from Refresh all, the schedule or the alert emails: every call starts from a button
on Market brief, Setups or Journal (see trade_ideas/ui/tradingview_ui.py).

Why only on a press: TradingView's MCP terms are personal use with no bots or automated trading, and every tool call
counts toward your plan's daily limit (50 a day on Premium, 500 on Ultimate, per tradingview.com/mcp/docs).

Sign-in is OAuth 2.1 with your TradingView account (the same flow the app uses for Stocktwits: the app registers
itself, a browser tab asks you to approve, tokens refresh by themselves). Tokens are saved to the git-ignored
``[tradingview_mcp] token_file``; on Windows the whole file is encrypted with DPAPI, like the secrets in .env.

    python -m trade_ideas.core.tradingview_mcp login | status | logout
"""

from __future__ import annotations

import argparse
import asyncio
import http.server
import json
import os
import re
import sys
import time
import webbrowser
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager, closing
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from trade_ideas.core import local_prefs
from trade_ideas.core import medallion
from trade_ideas.core import settings
from trade_ideas.core import tradingview

CLIENT_NAME = "Trading app (personal)"
USER_AGENT = "trading-app-mcp-client/1.0"
LOGIN_TIMEOUT_S = 300
QUICK_READ_TIMEOUT_S = 60.0
ENABLED_PREF = "tradingview_enabled"
WATCHLIST_PREF = "tradingview_watchlist"  # {"name": ..., "id": ...} of the watchlist the app last wrote
TAB = "tab"  # sign-in button: open the authorization page in your browser
CHECK_ONLY = "check"  # every other call: never open a browser; an expired sign-in raises NotConnectedError
SIGN_IN_AGAIN = "Sign in again on Settings > Connections > TradingView buttons (MCP)."
# Tools the app uses, by the names in TradingView's docs. The server may prefix them (e.g. "mcp-tv-create-alert"),
# so the real name is found by suffix from the server's tool list (listing tools isn't a tool call).
TOOLS = ("search_symbols", "list_watchlists", "get_watchlist", "create_watchlist", "add_to_watchlist",
         "remove_from_watchlist", "create_alert", "delete_alert", "get_technicals_rating", "get_news")
# Never called by the app, whatever the server offers: orders and paper trading stay in your hands.
FORBIDDEN = re.compile(r"paper|order|position|trade", re.I)
_LIMIT_WORDS = ("daily limit", "rate limit", "usage limit", "quota", "too many requests", "limit exceeded",
                "limit reached", "429")
_AUTH_WORDS = ("401", "unauthorized", "invalid_token", "invalid token", "token expired", "invalid_grant",
               "not authenticated")
US_EXCHANGES = ("NASDAQ", "NYSE", "AMEX", "CBOE", "BATS", "OTC")
_SIGN_IN_PAGE = ("<html><body style='font-family:sans-serif;padding:2rem'><h3>{title}</h3>"
                 "<p>You can close this tab and return to the app.</p></body></html>")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS tradingview_calls (
    day   TEXT PRIMARY KEY,
    calls INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS tradingview_symbols (
    ticker     TEXT PRIMARY KEY,
    tv_symbol  TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS tradingview_alerts (
    key        TEXT PRIMARY KEY,
    alert_id   TEXT NOT NULL,
    tv_symbol  TEXT NOT NULL,
    kind       TEXT NOT NULL,
    price      REAL NOT NULL,
    created_at TEXT NOT NULL
);
"""


class TradingViewError(RuntimeError):
    """A TradingView call failed (tool error, network problem, sign-in problem or the daily limit)."""


class NotConnectedError(TradingViewError):
    """No usable TradingView sign-in."""


class DailyLimitError(TradingViewError):
    """TradingView refused the call because the plan's daily (or per-minute) limit is used up."""


class DisabledError(TradingViewError):
    """The TradingView buttons are turned off in Settings."""


# ---------------------------------------------------------------- settings, switch, call count


def config() -> dict[str, Any]:
    return settings.tradingview_mcp()


def token_path() -> Path:
    return settings.resolve_path(config()["token_file"])


def is_connected() -> bool:
    tokens = TokenStorage(token_path()).load().get("tokens") or {}
    return bool(tokens.get("access_token") or tokens.get("refresh_token"))


def is_enabled(path: Path) -> bool:
    """The Settings switch is on and there is a saved sign-in. Off until you sign in."""
    return local_prefs.get(path, ENABLED_PREF) == "1" and is_connected()


def set_enabled(path: Path, on: bool) -> None:
    local_prefs.put(path, ENABLED_PREF, "1" if on else "")


def disconnect(path: Path | None = None) -> None:
    """Delete the saved sign-in (and turn the buttons off)."""
    token_path().unlink(missing_ok=True)
    if path is not None:
        set_enabled(path, False)


def _ensure(db) -> None:
    db.executescript(_SCHEMA)


def _today() -> str:
    return datetime.now(medallion.market_tz()).strftime("%Y-%m-%d")


def calls_today(path: Path) -> int:
    """Tool calls this app made today (your market time zone). TradingView also counts calls from other places,
    such as Claude, so this is a floor, not the account's total."""
    with closing(medallion.connect(path)) as db:
        _ensure(db)
        row = db.execute("SELECT calls FROM tradingview_calls WHERE day = ?", (_today(),)).fetchone()
    return int(row[0]) if row else 0


def _count_call(path: Path) -> None:
    with closing(medallion.connect(path)) as db:
        _ensure(db)
        db.execute("INSERT INTO tradingview_calls (day, calls) VALUES (?, 1) "
                   "ON CONFLICT(day) DO UPDATE SET calls = calls + 1", (_today(),))
        db.commit()


def daily_limit() -> int:
    return int(config().get("daily_limit") or 0)


def calls_left(path: Path) -> int | None:
    """Calls left today by the app's own count, or None when no limit is set."""
    limit = daily_limit()
    return max(limit - calls_today(path), 0) if limit else None


def budget_note(path: Path, needed: int) -> str | None:
    """A warning when a press would go past the daily limit by the app's count, else None."""
    left = calls_left(path)
    if left is None or needed <= left:
        return None
    return (f"This needs up to {needed} calls and the app counts {left} left of your {daily_limit()} today. "
            "TradingView may refuse some of them; any it refuses are reported and nothing else is changed.")


# ---------------------------------------------------------------- tokens


class TokenStorage:
    """OAuth tokens and the registered client in one JSON file; DPAPI-encrypted on Windows (see env_crypto)."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def load(self) -> dict[str, Any]:
        try:
            text = self.path.read_text(encoding="utf-8").strip()
        except OSError:
            return {}
        try:
            from trade_ideas.core import env_crypto

            data = json.loads(env_crypto.decrypt(text))
        except Exception:  # noqa: BLE001 - damaged, or encrypted by another Windows account: treat as signed out
            return {}
        return data if isinstance(data, dict) else {}

    def _write(self, data: dict[str, Any]) -> None:
        text = json.dumps(data, indent=2)
        if os.name == "nt":
            from trade_ideas.core import env_crypto

            text = env_crypto.encrypt(text)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(f".{self.path.name}.tmp")
        tmp.write_text(text, encoding="utf-8")
        if os.name != "nt":
            os.chmod(tmp, 0o600)
        tmp.replace(self.path)

    def _save(self, key: str, value: dict[str, Any]) -> None:
        data = self.load()
        data[key] = value
        self._write(data)

    def pop(self, key: str) -> dict[str, Any] | None:
        data = self.load()
        value = data.pop(key, None)
        if value is not None:
            self._write(data)
        return value

    async def get_tokens(self):
        from mcp.shared.auth import OAuthToken

        raw = self.load().get("tokens")
        return OAuthToken.model_validate(raw) if raw else None

    async def set_tokens(self, tokens) -> None:
        self._save("tokens", tokens.model_dump(mode="json", exclude_none=True))

    async def get_client_info(self):
        from mcp.shared.auth import OAuthClientInformationFull

        raw = self.load().get("client_info")
        return OAuthClientInformationFull.model_validate(raw) if raw else None

    async def set_client_info(self, client_info) -> None:
        self._save("client_info", client_info.model_dump(mode="json", exclude_none=True))


class _Loopback:
    """One-shot localhost listener that receives the OAuth redirect."""

    def __init__(self, port: int) -> None:
        self.params: dict[str, str] = {}
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802 (http.server API)
                parsed = urlparse(self.path)
                if parsed.path != "/callback":
                    self.send_response(404)
                    self.end_headers()
                    return
                query = {k: v[0] for k, v in parse_qs(parsed.query).items()}
                if "code" in query or "error" in query:
                    outer.params = query
                title = "TradingView sign-in failed" if "error" in query else "TradingView connected"
                body = _SIGN_IN_PAGE.format(title=title).encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args: object) -> None:
                pass

        try:
            self.server = http.server.HTTPServer(("127.0.0.1", port), Handler)
        except OSError as exc:
            raise TradingViewError(f"Port {port} is busy, so the sign-in redirect can't be received. "
                                   "Change [tradingview_mcp] callback_port in config.toml.") from exc

    def close(self) -> None:
        self.server.server_close()

    def wait(self, timeout_s: float) -> dict[str, str]:
        self.server.timeout = 0.5
        deadline = time.monotonic() + timeout_s
        try:
            while not self.params and time.monotonic() < deadline:
                self.server.handle_request()
        finally:
            self.close()
        return self.params


def _provider(storage: TokenStorage, *, login: str, cleanup: list[_Loopback]):
    from mcp.client.auth import OAuthClientProvider
    from mcp.shared.auth import AuthorizationCodeResult, OAuthClientMetadata

    cfg = config()
    port = int(cfg["callback_port"])
    redirect_uri = f"http://127.0.0.1:{port}/callback"
    metadata = OAuthClientMetadata(
        client_name=CLIENT_NAME,
        redirect_uris=[redirect_uri],
        grant_types=["authorization_code", "refresh_token"],
        response_types=["code"],
        token_endpoint_auth_method="none",
    )
    loopback: _Loopback | None = None

    async def redirect(url: str) -> None:
        nonlocal loopback
        if login != TAB:
            raise NotConnectedError(f"Your TradingView sign-in has expired. {SIGN_IN_AGAIN}")
        loopback = _Loopback(port)
        cleanup.append(loopback)
        if not webbrowser.open(url):
            print(f"Open this URL to sign in to TradingView:\n{url}", file=sys.stderr)

    async def callback() -> AuthorizationCodeResult:
        if loopback is None:
            raise TradingViewError("Sign-in redirect listener was not started.")
        params = await asyncio.to_thread(loopback.wait, LOGIN_TIMEOUT_S)
        if "error" in params:
            raise TradingViewError(f"TradingView sign-in was denied: {params.get('error_description') or params['error']}")
        if "code" not in params:
            raise TradingViewError("Timed out waiting for the TradingView sign-in to complete.")
        return AuthorizationCodeResult(code=params["code"], state=params.get("state"), iss=params.get("iss"))

    return OAuthClientProvider(server_url=cfg["url"], client_metadata=metadata, storage=storage,
                               redirect_handler=redirect, callback_handler=callback)


# ---------------------------------------------------------------- errors and results


def _unwrap(exc: BaseException) -> BaseException:
    while isinstance(exc, BaseExceptionGroup) and exc.exceptions:
        inner = [e for e in exc.exceptions if not isinstance(e, asyncio.CancelledError)]
        exc = (inner or list(exc.exceptions))[0]
    return exc


def _message(exc: BaseException) -> str:
    exc = _unwrap(exc)
    text = str(getattr(exc, "message", "") or exc).strip()
    return text or type(exc).__name__


def classify(text: str, *, tool: str = "") -> TradingViewError:
    """The right error for a failure's text: the daily limit, an expired sign-in, or anything else."""
    low = text.lower()
    if any(word in low for word in _LIMIT_WORDS):
        return DailyLimitError(f"TradingView says your call limit is used up ({text}). It resets each day; "
                               "nothing more was sent.")
    if any(word in low for word in _AUTH_WORDS):
        return NotConnectedError(f"TradingView didn't accept the saved sign-in ({text}). {SIGN_IN_AGAIN}")
    where = f" {tool}" if tool else ""
    return TradingViewError(f"TradingView{where} failed: {text}")


def _decode(result: Any, tool: str) -> Any:
    text = "\n".join(block.text for block in (result.content or []) if getattr(block, "text", None) is not None)
    if getattr(result, "is_error", False):
        raise classify(text or "the tool call failed", tool=tool)
    if getattr(result, "structured_content", None) is not None:
        return _unwrap_envelope(result.structured_content, tool)
    try:
        return _unwrap_envelope(json.loads(text), tool)
    except ValueError:
        return text


def _unwrap_envelope(data: Any, tool: str) -> Any:
    """TradingView answers ``{"data": ..., "success": true}``: return what's inside, and a refused call
    (``"success": false``) as an error."""
    if isinstance(data, dict) and "success" in data and set(data) <= {"data", "success", "error", "message"}:
        if data["success"] is False:
            raise classify(str(data.get("error") or data.get("message") or "the tool call failed"), tool=tool)
        return data.get("data")
    return data


def resolve_tools(names: list[str]) -> dict[str, str]:
    """Map each name in TOOLS to the server's own tool name ("create_alert" -> "mcp-tv-create-alert")."""
    found: dict[str, str] = {}
    for wanted in TOOLS:
        for name in names:
            plain = name.replace("-", "_").lower()
            if (plain == wanted or plain.endswith("_" + wanted)) and not FORBIDDEN.search(name):
                found.setdefault(wanted, name)
    return found


class Session:
    """One open connection. Every tool call is counted, made once (no retries: a write retried after a dropped
    answer could create a second alert) and mapped to a readable error."""

    def __init__(self, client: Any, path: Path, tools: dict[str, str]) -> None:
        self._client = client
        self.path = path
        self.tools = tools
        self.calls = 0

    async def call(self, tool: str, **arguments: Any) -> Any:
        if tool not in TOOLS:
            raise TradingViewError(f"The app doesn't call {tool}.")
        name = self.tools.get(tool)
        if name is None:
            raise TradingViewError(f"TradingView's server doesn't offer {tool} right now.")
        args = {key: value for key, value in arguments.items() if value is not None}
        _count_call(self.path)
        self.calls += 1
        try:
            result = await self._client.call_tool(name, args)
        except TradingViewError:
            raise
        except Exception as exc:  # noqa: BLE001 - MCPError, HTTP and network errors
            raise classify(_message(exc), tool=tool) from exc
        return _decode(result, tool)


async def _identify(request) -> None:
    """The MCP library builds its sign-in requests (OAuth discovery, registration, token) without the client's
    default headers, so they go out with no User-Agent. TradingView's firewall answers those with 403, the
    library then guesses a registration address that doesn't exist, and sign-in fails with "Registration
    failed: 404". Every request gets a User-Agent and an Accept header when it has none."""
    request.headers.setdefault("user-agent", USER_AGENT)
    request.headers.setdefault("accept", "application/json")


@asynccontextmanager
async def open_session(path: Path, *, login: str = CHECK_ONLY, read_timeout_s: float = QUICK_READ_TIMEOUT_S):
    import httpx2
    from mcp import Client
    from mcp.client.streamable_http import create_mcp_http_client, streamable_http_client
    from mcp.shared._httpx_utils import MCP_DEFAULT_TIMEOUT

    if login != TAB and not is_connected():
        raise NotConnectedError(f"TradingView isn't connected. {SIGN_IN_AGAIN}")
    storage = TokenStorage(token_path())
    cleanup: list[_Loopback] = []
    timeout = httpx2.Timeout(MCP_DEFAULT_TIMEOUT, read=read_timeout_s)
    http = create_mcp_http_client(timeout=timeout, auth=_provider(storage, login=login, cleanup=cleanup))
    http.event_hooks["request"].append(_identify)
    try:
        async with http:
            async with Client(streamable_http_client(config()["url"], http_client=http)) as client:
                listed = await client.list_tools()
                yield Session(client, path, resolve_tools([tool.name for tool in listed.tools]))
    finally:
        for listener in cleanup:
            listener.close()


def run(path: Path, work: Callable[[Session], Awaitable[Any]], *, login: str = CHECK_ONLY) -> Any:
    """Run `work(session)` from a button. Raises DisabledError when the switch is off (except for sign-in)."""
    if login != TAB and not is_enabled(path):
        raise DisabledError("TradingView buttons are off. Turn them on in Settings > Connections > TradingView.")

    async def main() -> Any:
        async with open_session(path, login=login) as session:
            return await work(session)

    try:
        return asyncio.run(main())
    except TradingViewError:
        raise
    except (KeyboardInterrupt, SystemExit):
        raise
    except BaseException as exc:  # noqa: BLE001 - exception groups from the MCP client's task group
        error = _unwrap(exc)
        if isinstance(error, TradingViewError):
            raise error from None
        raise classify(_message(error)) from error


def login(path: Path) -> int:
    """Sign in (a browser tab asks you to approve), turn the buttons on and return how many tools the server
    offers. Uses no tool calls. An abandoned sign-in keeps the old tokens."""
    storage = TokenStorage(token_path())
    previous = storage.pop("tokens")

    async def count(session: Session) -> int:
        return len(session.tools)

    try:
        found = run(path, count, login=TAB)
    except BaseException:
        if previous is not None and "tokens" not in storage.load():
            storage._save("tokens", previous)
        raise
    set_enabled(path, True)
    return found


# ---------------------------------------------------------------- symbols


def tv_ticker(symbol: object) -> str:
    """The app's ticker in TradingView's spelling, without an exchange: BRK-B -> BRK.B."""
    return str(symbol or "").strip().upper().replace("-", ".")


def known_symbol(path: Path, ticker: str) -> str | None:
    """EXCHANGE:TICKER without a call: already in that form, a fixed index name, or found earlier."""
    text = str(ticker or "").strip().upper()
    if ":" in text:
        return text
    if text in tradingview._SPECIAL:
        return tradingview._SPECIAL[text]
    with closing(medallion.connect(path)) as db:
        _ensure(db)
        row = db.execute("SELECT tv_symbol FROM tradingview_symbols WHERE ticker = ?", (text,)).fetchone()
    return row[0] if row else None


def _remember_symbol(path: Path, ticker: str, tv_symbol: str) -> None:
    with closing(medallion.connect(path)) as db:
        _ensure(db)
        db.execute("INSERT INTO tradingview_symbols (ticker, tv_symbol, updated_at) VALUES (?, ?, ?) "
                   "ON CONFLICT(ticker) DO UPDATE SET tv_symbol = excluded.tv_symbol, updated_at = excluded.updated_at",
                   (str(ticker).strip().upper(), tv_symbol, medallion.utc_now()))
        db.commit()


def lookups_needed(path: Path, tickers: list[str]) -> list[str]:
    """Tickers whose exchange the app doesn't know yet: each costs one symbol search."""
    return [t for t in dict.fromkeys(str(t).strip().upper() for t in tickers if t) if known_symbol(path, t) is None]


def _items(data: Any) -> list[Any]:
    """The list inside a tool result, whatever key the server put it under."""
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("symbols", "results", "items", "data", "watchlists", "alerts", "news", "companies", "list"):
            if isinstance(data.get(key), list):
                return data[key]
        if len(data) == 1 and isinstance(next(iter(data.values())), list):
            return next(iter(data.values()))
    return []


def _strip_tags(text: object) -> str:
    return re.sub(r"<[^>]+>", "", str(text or "")).strip().upper()


def pick_symbol(ticker: str, results: Any) -> str | None:
    """The US listing of `ticker` among symbol-search results, as EXCHANGE:TICKER."""
    want = tv_ticker(ticker)
    matches: list[str] = []
    for item in _items(results):
        if isinstance(item, str):
            full = item.upper()
        elif isinstance(item, dict):
            full = next((_strip_tags(item.get(k)) for k in ("full_name", "id", "symbol")
                         if ":" in str(item.get(k) or "")), "")
            if not full:
                exchange = _strip_tags(item.get("exchange") or item.get("prefix") or item.get("source_id") or "")
                name = _strip_tags(item.get("symbol") or item.get("ticker") or item.get("name") or "")
                full = f"{exchange}:{name}" if exchange and name else ""
        else:
            continue
        if ":" in full and full.split(":", 1)[1] == want:
            matches.append(full)
    if not matches:
        return None
    for exchange in US_EXCHANGES:
        for full in matches:
            if full.split(":", 1)[0] == exchange:
                return full
    return matches[0]


async def resolve_symbols(session: Session, tickers: list[str]) -> tuple[dict[str, str], list[str]]:
    """({ticker: EXCHANGE:TICKER}, tickers TradingView couldn't find). Searches only for ones not known yet."""
    found: dict[str, str] = {}
    missing: list[str] = []
    for ticker in dict.fromkeys(str(t).strip().upper() for t in tickers if t):
        known = known_symbol(session.path, ticker)
        if known:
            found[ticker] = known
            continue
        result = await session.call("search_symbols", query=tv_ticker(ticker))
        symbol = pick_symbol(ticker, result)
        if symbol:
            _remember_symbol(session.path, ticker, symbol)
            found[ticker] = symbol
        else:
            missing.append(ticker)
    return found, missing


# ---------------------------------------------------------------- watchlist


def watchlist_calls(path: Path, tickers: list[str], *, prune: bool) -> int:
    """Most calls a watchlist send can use: symbol searches, finding the list, then add (and remove)."""
    return len(lookups_needed(path, tickers)) + 1 + 1 + (2 if prune else 0)


def _symbols_in(data: Any) -> list[str] | None:
    items = _items(data)
    if not items and not (isinstance(data, dict) and any(k in data for k in ("symbols", "companies"))):
        return None
    out = []
    for item in items:
        text = item if isinstance(item, str) else (item.get("full_name") or item.get("symbol") or item.get("id")
                                                   if isinstance(item, dict) else None)
        if text and ":" in str(text):
            out.append(_strip_tags(text))
    return out


def _id_of(data: Any) -> str | None:
    if isinstance(data, dict):
        for key in ("watchlist_id", "id", "alert_id"):
            if data.get(key) not in (None, ""):
                return str(data[key])
        for value in data.values():
            if isinstance(value, dict) and (found := _id_of(value)):
                return found
    return None


def sync_watchlist(path: Path, tickers: list[str], name: str, *, prune: bool = False) -> dict[str, Any]:
    """Put `tickers` on the TradingView watchlist called `name` (made if missing). With `prune`, symbols on that
    list that aren't in `tickers` are removed. Returns {"name", "id", "added", "removed", "missing", "created",
    "calls"}."""

    async def work(session: Session) -> dict[str, Any]:
        symbols, missing = await resolve_symbols(session, tickers)
        wanted = list(dict.fromkeys(symbols.values()))
        saved = json.loads(local_prefs.get(path, WATCHLIST_PREF) or "{}")
        current: list[str] | None = None
        list_id = saved.get("id") if saved.get("name") == name else None
        if list_id:
            try:
                current = _symbols_in(await session.call("get_watchlist", watchlist_id=str(list_id)))
            except DailyLimitError:
                raise
            except TradingViewError:
                list_id = None  # deleted in TradingView since: look it up by name
        if not list_id:
            for item in _items(await session.call("list_watchlists")):
                if isinstance(item, dict) and str(item.get("name") or "").strip().lower() == name.strip().lower():
                    list_id = _id_of(item)
                    current = _symbols_in(item)
                    break
        if prune and list_id and current is None:
            current = _symbols_in(await session.call("get_watchlist", watchlist_id=str(list_id)))
        result = {"name": name, "id": list_id, "added": [], "removed": [], "missing": missing, "created": False}
        if not list_id:
            if wanted:
                list_id = _id_of(await session.call("create_watchlist", name=name, symbols=wanted))
                result.update(id=list_id, added=wanted, created=True)
        else:
            have = set(current or [])
            to_add = [s for s in wanted if s not in have] if current is not None else wanted
            if to_add:
                await session.call("add_to_watchlist", watchlist_id=str(list_id), symbols=to_add)
                result["added"] = to_add
            if prune and current is not None:
                to_remove = [s for s in current if s not in set(wanted)]
                if to_remove:
                    await session.call("remove_from_watchlist", watchlist_id=str(list_id), symbols=to_remove)
                    result["removed"] = to_remove
        if list_id:
            local_prefs.put(path, WATCHLIST_PREF, json.dumps({"name": name, "id": str(list_id)}))
        result["calls"] = session.calls
        return result

    return run(path, work)


# ---------------------------------------------------------------- alerts


@dataclass(frozen=True)
class Level:
    """One price alert the app proposes for a trade."""

    ticker: str
    side: str  # long | short
    kind: str  # entry | stop | target
    price: float
    condition: str  # TradingView's: cross | cross_up | cross_down

    @property
    def key(self) -> str:
        return f"{self.ticker}|{self.side}|{self.kind}"

    @property
    def name(self) -> str:
        return f"App: {self.ticker} {self.side} {self.kind} {self.price:,.2f}"

    @property
    def message(self) -> str:
        what = {"entry": "reached its entry", "stop": "hit its stop", "target": "reached its target"}[self.kind]
        return f"{self.ticker} {self.side} {what} at {self.price:,.2f} (set from your trading app)."


def trade_levels(ticker: object, side: object, entry: object, stop: object, target: object, *,
                 filled: bool) -> list[Level]:
    """Alerts for one trade: the entry while it hasn't filled, then the stop and the target, each crossing the way
    that matters (a long's stop from above, its target from below; the reverse for a short)."""
    from trade_ideas.edge import setups

    plan = setups.evaluate(side, entry, target, stop, None)
    name = str(ticker or "").strip().upper()
    if plan.side not in ("long", "short") or not name:
        return []
    long = plan.side == "long"
    levels = []
    if not filled and plan.entry_px:
        levels.append(Level(name, plan.side, "entry", float(plan.entry_px), "cross"))
    if plan.stop_px:
        levels.append(Level(name, plan.side, "stop", float(plan.stop_px), "cross_down" if long else "cross_up"))
    if plan.target_px:
        levels.append(Level(name, plan.side, "target", float(plan.target_px), "cross_up" if long else "cross_down"))
    return levels


def existing_alerts(path: Path) -> dict[str, dict[str, Any]]:
    """Alerts the app created earlier, by Level.key."""
    with closing(medallion.connect(path)) as db:
        _ensure(db)
        rows = db.execute("SELECT key, alert_id, tv_symbol, kind, price, created_at FROM tradingview_alerts").fetchall()
    return {r[0]: {"alert_id": r[1], "tv_symbol": r[2], "kind": r[3], "price": r[4], "created_at": r[5]} for r in rows}


def alert_actions(path: Path, levels: list[Level]) -> list[dict[str, Any]]:
    """What a press would do for each level: create it, move it (delete the old alert, create the new one: a
    TradingView alert's price can't be edited), or nothing because the same alert is already set."""
    have = existing_alerts(path)
    out = []
    for level in levels:
        old = have.get(level.key)
        if old is None:
            action, calls = "create", 1
        elif abs(float(old["price"]) - level.price) < 0.005:
            action, calls = "already set", 0
        else:
            action, calls = f"move from {float(old['price']):,.2f}", 2
        out.append({"level": level, "action": action, "calls": calls})
    return out


def alert_calls(path: Path, actions: list[dict[str, Any]]) -> int:
    tickers = [a["level"].ticker for a in actions if a["calls"]]
    return len(lookups_needed(path, tickers)) + sum(int(a["calls"]) for a in actions)


def _forget_alert(path: Path, key: str) -> None:
    with closing(medallion.connect(path)) as db:
        _ensure(db)
        db.execute("DELETE FROM tradingview_alerts WHERE key = ?", (key,))
        db.commit()


def _remember_alert(path: Path, level: Level, alert_id: str, tv_symbol: str) -> None:
    with closing(medallion.connect(path)) as db:
        _ensure(db)
        db.execute("INSERT OR REPLACE INTO tradingview_alerts (key, alert_id, tv_symbol, kind, price, created_at) "
                   "VALUES (?, ?, ?, ?, ?, ?)",
                   (level.key, alert_id, tv_symbol, level.kind, level.price, medallion.utc_now()))
        db.commit()


def apply_alerts(path: Path, levels: list[Level]) -> dict[str, Any]:
    """Create or move the alerts for `levels` (the ones you confirmed). Stops at the first daily-limit refusal and
    reports what was done. Returns {"done": [...], "failed": [(level, reason)], "missing": [...], "calls",
    "stopped"}."""
    cfg = config()
    expires = (datetime.now(timezone.utc) + timedelta(days=int(cfg["alert_days"]))).replace(microsecond=0)

    async def work(session: Session) -> dict[str, Any]:
        out: dict[str, Any] = {"done": [], "failed": [], "missing": [], "stopped": None}
        plans = [a for a in alert_actions(path, levels) if a["calls"]]
        try:
            symbols, out["missing"] = await resolve_symbols(session, [a["level"].ticker for a in plans])
        except DailyLimitError as error:
            out["stopped"] = str(error)
            plans = []
            symbols = {}
        have = existing_alerts(path)
        for item in plans:
            level = item["level"]
            symbol = symbols.get(level.ticker)
            if symbol is None:
                continue
            try:
                if (old := have.get(level.key)) is not None:
                    try:
                        await session.call("delete_alert", alert_ids=[_as_id(old["alert_id"])])
                    except DailyLimitError:
                        raise
                    except TradingViewError:
                        pass  # already deleted in TradingView: just set the new one
                    _forget_alert(path, level.key)
                created = await session.call(
                    "create_alert", symbol=symbol, price=level.price, condition=level.condition, name=level.name,
                    message=level.message, resolution=str(cfg["alert_resolution"]),
                    expiration=expires.isoformat().replace("+00:00", "Z"), auto_deactivate=True,
                    mobile_push=bool(cfg["alert_push"]), email=bool(cfg["alert_email"]), popup=True)
                alert_id = _id_of(created)
                if alert_id:
                    _remember_alert(path, level, alert_id, symbol)
                out["done"].append(level)
            except DailyLimitError as error:
                out["stopped"] = str(error)
                break
            except TradingViewError as error:
                out["failed"].append((level, str(error)))
        out["calls"] = session.calls
        return out

    return run(path, work)


def _as_id(value: object) -> Any:
    text = str(value)
    return int(text) if text.isdigit() else text


# ---------------------------------------------------------------- rating and news


def rating_label(value: object) -> str:
    """TradingView's own wording for a Recommend value from -1 to 1."""
    if isinstance(value, str) and value.strip() and not re.fullmatch(r"[-+.\d\s]+", value):
        return value.strip().replace("_", " ").capitalize()  # the server's own word: "STRONG_BUY" -> "Strong buy"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    if number > 0.5:
        return "Strong buy"
    if number > 0.1:
        return "Buy"
    if number >= -0.1:
        return "Neutral"
    if number >= -0.5:
        return "Sell"
    return "Strong sell"


def _flatten(data: Any, prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    if isinstance(data, dict):
        for key, value in data.items():
            out.update(_flatten(value, f"{prefix}{key}."))
    elif prefix:
        out[prefix[:-1]] = data
    return out


def summarize_rating(data: Any) -> dict[str, Any]:
    """{"ratings": {"Summary": "Buy", "Moving averages": ..., "Oscillators": ...}, "readings": {name: value}}."""
    flat = _flatten(data)
    ratings, readings = {}, {}
    summary = data.get("summary") if isinstance(data, dict) else None
    if isinstance(summary, dict):  # {"recommendation": "NEUTRAL", "ma": "SELL", "other": "BUY", "value": -0.04}
        for key, label in (("recommendation", "Summary"), ("ma", "Moving averages"), ("other", "Oscillators")):
            if summary.get(key) not in (None, ""):
                ratings[label] = rating_label(summary[key])
        if "Summary" not in ratings and summary.get("value") is not None:
            ratings["Summary"] = rating_label(summary["value"])
        flat = {k: v for k, v in flat.items() if not k.startswith("summary.")}
    for key, value in flat.items():
        low = key.lower()
        short = key.split(".")[-1]
        if "recommend" in low and not isinstance(value, (dict, list)):
            words = set(re.split(r"[^a-z]+", low))
            label = ("Moving averages" if words & {"ma", "moving", "averages"}
                     else "Oscillators" if words & {"other", "oscillators", "osc"} else "Summary")
            ratings[label] = rating_label(value)
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            readings[short] = round(float(value), 2)
    return {"ratings": ratings, "readings": readings}


def headlines(data: Any, limit: int) -> list[dict[str, Any]]:
    """[{"title", "provider", "published", "link"}] newest first, from get_news."""
    out = []
    for item in _items(data)[:limit]:
        if not isinstance(item, dict):
            continue
        link = item.get("link") or ""
        if not link and item.get("storyPath"):
            link = "https://www.tradingview.com" + str(item["storyPath"])
        published = item.get("published")
        try:
            when = datetime.fromtimestamp(float(published), tz=timezone.utc).astimezone(medallion.market_tz())
            published = when.strftime("%b %d %I:%M %p")
        except (TypeError, ValueError, OSError):
            published = str(published or "")
        out.append({"title": str(item.get("title") or ""), "provider": str(item.get("provider") or ""),
                    "published": published, "link": link if str(link).startswith("https://") else ""})
    return out


def lookup_calls(path: Path, ticker: str, *, rating: bool, news: bool) -> int:
    return len(lookups_needed(path, [ticker])) + int(rating) + int(news)


def lookup(path: Path, ticker: str, *, rating: bool = True, news: bool = False,
           interval: str = "1D") -> dict[str, Any]:
    """One ticker's TradingView technical rating and/or latest headlines."""
    limit = int(config()["news_limit"])

    async def work(session: Session) -> dict[str, Any]:
        symbols, missing = await resolve_symbols(session, [ticker])
        if missing:
            raise TradingViewError(f"TradingView couldn't find {ticker}.")
        symbol = symbols[str(ticker).strip().upper()]
        out: dict[str, Any] = {"symbol": symbol, "interval": interval}
        if rating:
            out["rating"] = summarize_rating(await session.call("get_technicals_rating", symbol=symbol,
                                                                interval=interval))
        if news:
            out["news"] = headlines(await session.call("get_news", symbol=symbol, limit=limit), limit)
        out["calls"] = session.calls
        return out

    return run(path, work)


# ---------------------------------------------------------------- command line


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("command", choices=["login", "status", "logout"])
    args = parser.parse_args()
    path = settings.database_path()
    try:
        if args.command == "logout":
            disconnect(path)
            print("TradingView sign-in removed.")
        elif args.command == "login":
            found = login(path)
            print(f"Connected to TradingView ({found} of the app's {len(TOOLS)} tools offered). Buttons are on.")
        else:
            state = "connected" if is_connected() else "not connected"
            print(f"TradingView: {state}; buttons {'on' if is_enabled(path) else 'off'}; "
                  f"{calls_today(path)} calls by this app today.")
    except TradingViewError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
