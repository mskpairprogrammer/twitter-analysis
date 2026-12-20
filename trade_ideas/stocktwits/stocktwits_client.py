"""Stocktwits MCP client: OAuth sign-in, token storage and tool calls.

Tools are called directly over MCP (Streamable HTTP). Sign in once with
`python -m trade_ideas.stocktwits.stocktwits_client login`; tokens are saved to the git-ignored
`token_file` from config.toml and refreshed automatically.

When the refresh token itself expires, unattended calls renew the sign-in from a
saved real-Chrome session (see stocktwits_browser.py) if you set one up with
`python -m trade_ideas.stocktwits.stocktwits_client login --browser` (or "Sign in with saved browser").

    python -m trade_ideas.stocktwits.stocktwits_client login [--browser] | status | logout
"""

from __future__ import annotations

import argparse
import asyncio
import http.server
import json
import os
import sys
import tempfile
import time
import webbrowser
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import httpx2
from mcp import Client, MCPError
from mcp.client.auth import OAuthClientProvider
from mcp.client.streamable_http import create_mcp_http_client, streamable_http_client
from mcp.shared._httpx_utils import MCP_DEFAULT_SSE_READ_TIMEOUT, MCP_DEFAULT_TIMEOUT
from mcp.shared.auth import (
    AuthorizationCodeResult,
    OAuthClientInformationFull,
    OAuthClientMetadata,
    OAuthToken,
)

from trade_ideas.core import settings

CLIENT_NAME = "X Trade Scraper"
LOGIN_TIMEOUT_S = 300
AUTO_RENEW_TIMEOUT_S = 60
RATE_LIMIT_RETRIES = 8
# A sign-in check or "whoami" is one small request: don't let a server that never answers hold the page
# for the 5-minute stream timeout. (Waiting for you to approve in the browser isn't an HTTP read, so it
# isn't cut short by this.)
QUICK_READ_TIMEOUT_S = 30.0
# How a sign-in that needs the authorization page is handled.
UNATTENDED = ""  # renew from the saved browser session if allowed, else raise NotConnectedError
TAB = "tab"  # open the authorization page in your default browser
SAVED_BROWSER = "browser"  # open a visible Chrome on the saved profile and let you finish there
CHECK_ONLY = "check"  # never open a browser, not even the hidden renewal: raise NotConnectedError (status checks)
_SIGN_IN_PAGE = (
    "<html><body style='font-family:sans-serif;padding:2rem'><h3>{title}</h3>"
    "<p>You can close this tab and return to the app.</p></body></html>"
)


class StocktwitsError(RuntimeError):
    """A Stocktwits call failed (tool error, network problem, or sign-in problem)."""


class NotConnectedError(StocktwitsError):
    """No usable Stocktwits sign-in; run `python -m trade_ideas.stocktwits.stocktwits_client login`."""


class BudgetExceededError(StocktwitsError):
    """Raised when retrying a call would exceed the session's time budget."""


def token_path() -> Path:
    return settings.resolve_path(settings.stocktwits()["token_file"])


class FileTokenStorage:
    """Persist OAuth tokens and the dynamically registered client in a JSON file."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def load(self) -> dict[str, Any]:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def _save(self, key: str, value: dict[str, Any]) -> None:
        data = self.load()
        data[key] = value
        self._write(data)

    def pop(self, key: str) -> dict[str, Any] | None:
        """Remove one entry (e.g. the tokens) and return it."""
        data = self.load()
        value = data.pop(key, None)
        if value is not None:
            self._write(data)
        return value

    def _write(self, data: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=self.path.parent, prefix=f".{self.path.stem}.", suffix=".tmp")
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(data, handle, indent=2)
            if os.name != "nt":
                os.chmod(tmp_path, 0o600)
            tmp_path.replace(self.path)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise

    async def get_tokens(self) -> OAuthToken | None:
        raw = self.load().get("tokens")
        return OAuthToken.model_validate(raw) if raw else None

    async def set_tokens(self, tokens: OAuthToken) -> None:
        self._save("tokens", tokens.model_dump(mode="json", exclude_none=True))

    async def get_client_info(self) -> OAuthClientInformationFull | None:
        raw = self.load().get("client_info")
        return OAuthClientInformationFull.model_validate(raw) if raw else None

    async def set_client_info(self, client_info: OAuthClientInformationFull) -> None:
        self._save("client_info", client_info.model_dump(mode="json", exclude_none=True))


def is_connected() -> bool:
    tokens = FileTokenStorage(token_path()).load().get("tokens") or {}
    return bool(tokens.get("access_token") or tokens.get("refresh_token"))


def disconnect() -> None:
    token_path().unlink(missing_ok=True)


def can_auto_renew() -> bool:
    """True when unattended calls may renew an expired sign-in from the saved Chrome session."""
    if not settings.stocktwits().get("auto_renew_login", True):
        return False
    from trade_ideas.stocktwits import stocktwits_browser

    return stocktwits_browser.has_session()


def _saved_browser_signon(url: str, redirect_uri: str, *, human: bool) -> dict[str, str]:
    """Run the authorization page in the saved Chrome profile and return the callback's parameters."""
    from trade_ideas.stocktwits import stocktwits_browser

    cfg = settings.stocktwits()
    account = str(cfg.get("google_account") or "")
    try:
        if human:
            return stocktwits_browser.signon(
                url, redirect_uri, headless=False, timeout_s=LOGIN_TIMEOUT_S,
                wait_for_human=True, google_account=account,
            )
        # Hidden first; Google sometimes behaves differently headless, so retry once in a window.
        modes = [True, False] if cfg.get("login_headless", True) else [False]
        for index, headless in enumerate(modes):
            try:
                return stocktwits_browser.signon(
                    url, redirect_uri, headless=headless, timeout_s=AUTO_RENEW_TIMEOUT_S,
                    wait_for_human=False, google_account=account,
                )
            except stocktwits_browser.BrowserLoginError as error:
                if error.needs_human or index == len(modes) - 1:
                    raise
        raise AssertionError("unreachable")  # pragma: no cover
    except stocktwits_browser.BrowserLoginError as error:
        if error.needs_human:
            raise NotConnectedError(f"Stocktwits sign-in expired and couldn't renew automatically: {error}") from error
        raise StocktwitsError(f"Stocktwits automatic sign-in failed: {error}") from error


class _Loopback:
    """One-shot localhost listener that receives the OAuth redirect."""

    def __init__(self, port: int) -> None:
        self.params: dict[str, str] = {}
        self._closed = False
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
                title = "Stocktwits connected" if "code" in query else "Waiting for sign-in"
                if "error" in query:
                    title = "Stocktwits sign-in failed"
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
            raise StocktwitsError(
                f"Port {port} is busy, so the sign-in redirect can't be received. "
                "Change [stocktwits] callback_port in config.toml."
            ) from exc

    def close(self) -> None:
        if not self._closed:
            self._closed = True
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


def _provider(
    storage: FileTokenStorage, *, login: str, cleanup: list[_Loopback]
) -> OAuthClientProvider:
    cfg = settings.stocktwits()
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
    browser_params: dict[str, str] | None = None

    async def redirect(url: str) -> None:
        nonlocal loopback, browser_params
        if login == SAVED_BROWSER or (login == UNATTENDED and can_auto_renew()):
            # Sync Playwright can't run inside this event loop, so drive Chrome from a worker thread.
            browser_params = await asyncio.to_thread(
                _saved_browser_signon, url, redirect_uri, human=(login == SAVED_BROWSER)
            )
            return
        if login != TAB:
            raise NotConnectedError(
                "Stocktwits sign-in expired. Reconnect on Settings > Stocktwits connection "
                "or run `python -m trade_ideas.stocktwits.stocktwits_client login`."
            )
        loopback = _Loopback(port)
        cleanup.append(loopback)
        if not webbrowser.open(url):
            print(f"Open this URL to sign in to Stocktwits:\n{url}", file=sys.stderr)

    async def callback() -> AuthorizationCodeResult:
        if browser_params is not None:
            params = browser_params
        elif loopback is None:
            raise StocktwitsError("Sign-in redirect listener was not started.")
        else:
            params = await asyncio.to_thread(loopback.wait, LOGIN_TIMEOUT_S)
        if "error" in params:
            raise StocktwitsError(f"Stocktwits sign-in was denied: {params.get('error_description') or params['error']}")
        if "code" not in params:
            raise StocktwitsError("Timed out waiting for the Stocktwits sign-in to complete.")
        return AuthorizationCodeResult(code=params["code"], state=params.get("state"), iss=params.get("iss"))

    return OAuthClientProvider(
        server_url=cfg["url"],
        client_metadata=metadata,
        storage=storage,
        redirect_handler=redirect,
        callback_handler=callback,
    )


_TRANSIENT_ERROR_NAMES = (
    "timeout",
    "connection",
    "connecterror",
    "readerror",
    "writeerror",
    "networkerror",
    "remoteprotocol",
    "protocolerror",
    "sslerror",
)


def _is_transient(exc: BaseException) -> bool:
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, (TimeoutError, ConnectionError)):
            return True
        if getattr(current, "winerror", None) in {10053, 10054, 10060}:
            return True
        if any(token in type(current).__name__.lower() for token in _TRANSIENT_ERROR_NAMES):
            return True
        current = current.__cause__ or current.__context__
    return False


def describe_error(exc: BaseException) -> str:
    """A readable reason for a failed request, even when the exception has no message (e.g. ReadTimeout(''))."""
    exc = _unwrap(exc)
    name = type(exc).__name__
    text = str(exc).strip()
    if isinstance(exc, MCPError):
        text = exc.message.strip() or text
    if not text and "timeout" in name.lower():
        return f"Stocktwits didn't answer in time ({name})"
    if not text:
        return name
    return text if name in text or isinstance(exc, (StocktwitsError, MCPError)) else f"{text} ({name})"


def _decode(result: Any) -> Any:
    """Return a tool result as parsed JSON (structured content, else JSON text, else text)."""
    text = "\n".join(
        block.text for block in (result.content or []) if getattr(block, "text", None) is not None
    )
    if result.is_error:
        raise StocktwitsError(text or "Stocktwits tool call failed.")
    if result.structured_content is not None:
        return result.structured_content
    try:
        return json.loads(text)
    except ValueError:
        return text


class Session:
    """An open MCP connection; reuse it for several calls instead of reconnecting."""

    def __init__(self, client: Client, *, deadline: float | None = None) -> None:
        self._client = client
        self.deadline = deadline

    async def _sleep_for_retry(self, delay: float) -> None:
        if self.deadline is not None and time.monotonic() + delay > self.deadline:
            raise BudgetExceededError("Stocktwits time budget reached while waiting to retry.")
        await asyncio.sleep(delay)

    async def call(self, tool: str, **arguments: Any) -> Any:
        """Call a tool, waiting out Stocktwits' rate limit and transient socket resets."""
        args = {key: value for key, value in arguments.items() if value is not None}
        delay = 2.0
        for attempt in range(RATE_LIMIT_RETRIES + 1):
            if self.deadline is not None and time.monotonic() >= self.deadline:
                raise BudgetExceededError("Stocktwits time budget reached.")
            try:
                result = await self._client.call_tool(tool, args)
                return _decode(result)
            except MCPError as exc:
                if "rate limit" in exc.message.lower() and attempt < RATE_LIMIT_RETRIES:
                    await self._sleep_for_retry(delay)
                    delay = min(delay * 1.5, 8.0)
                    continue
                raise StocktwitsError(f"Stocktwits {tool} failed: {exc.message}") from exc
            except StocktwitsError as exc:
                if "rate limit" in str(exc).lower() and attempt < RATE_LIMIT_RETRIES:
                    await self._sleep_for_retry(delay)
                    delay = min(delay * 1.5, 8.0)
                    continue
                raise
            except Exception as exc:
                if _is_transient(exc) and attempt < RATE_LIMIT_RETRIES:
                    await self._sleep_for_retry(delay)
                    delay = min(delay * 1.5, 8.0)
                    continue
                raise StocktwitsError(f"Stocktwits {tool} failed: {describe_error(exc)}") from exc
        raise AssertionError("unreachable")  # pragma: no cover


@asynccontextmanager
async def open_session(*, login: str = UNATTENDED, read_timeout_s: float = MCP_DEFAULT_SSE_READ_TIMEOUT):
    if login == UNATTENDED and not is_connected() and not can_auto_renew():
        raise NotConnectedError(
            "Stocktwits isn't connected. Use Settings > Stocktwits connection "
            "or run `python -m trade_ideas.stocktwits.stocktwits_client login`."
        )
    storage = FileTokenStorage(token_path())
    cleanup: list[_Loopback] = []
    timeout = httpx_timeout(read_timeout_s)
    http = create_mcp_http_client(timeout=timeout, auth=_provider(storage, login=login, cleanup=cleanup))
    try:
        async with http:
            async with Client(streamable_http_client(settings.stocktwits()["url"], http_client=http)) as client:
                yield Session(client)
    finally:
        for listener in cleanup:
            listener.close()


def httpx_timeout(read_timeout_s: float) -> httpx2.Timeout:
    """The MCP client's timeouts with a chosen read timeout (connect/write/pool stay at MCP's default)."""
    return httpx2.Timeout(MCP_DEFAULT_TIMEOUT, read=read_timeout_s)


def _unwrap(exc: BaseException) -> BaseException:
    """The first real error inside (possibly nested) exception groups, skipping cancellations."""
    while isinstance(exc, BaseExceptionGroup) and exc.exceptions:
        inner = [e for e in exc.exceptions if not isinstance(e, asyncio.CancelledError)]
        exc = (inner or list(exc.exceptions))[0]
    return exc


def run(
    work: Callable[[Session], Awaitable[Any]],
    *,
    login: str = UNATTENDED,
    read_timeout_s: float = MCP_DEFAULT_SSE_READ_TIMEOUT,
) -> Any:
    """Run `work(session)` against Stocktwits from synchronous code (e.g. Streamlit)."""

    async def main() -> Any:
        async with open_session(login=login, read_timeout_s=read_timeout_s) as session:
            return await work(session)

    try:
        return asyncio.run(main())
    except BaseExceptionGroup as group:
        error = _unwrap(group)
        if isinstance(error, StocktwitsError):
            raise error from None
        raise StocktwitsError(f"Stocktwits request failed: {describe_error(error)}") from error
    except StocktwitsError:
        raise
    except Exception as exc:
        raise StocktwitsError(f"Stocktwits request failed: {describe_error(exc)}") from exc


def call(tool: str, **arguments: Any) -> Any:
    return run(lambda session: session.call(tool, **arguments))


def whoami(*, login: str = UNATTENDED) -> dict[str, Any]:
    return run(lambda session: session.call("whoami"), login=login, read_timeout_s=QUICK_READ_TIMEOUT_S)


def login(*, saved_browser: bool = False) -> dict[str, Any]:
    """Start a fresh sign-in, then return your Stocktwits profile.

    The saved tokens are set aside first, so the authorization page always opens: a stale token could
    otherwise make Stocktwits fail or never answer before the sign-in starts. If you abandon the sign-in,
    the old tokens are put back. `saved_browser` signs in inside a visible Chrome on the dedicated profile,
    so later expired sign-ins can be renewed from it without you. Otherwise the page opens in your default
    browser.
    """
    storage = FileTokenStorage(token_path())
    previous = storage.pop("tokens")
    try:
        return whoami(login=SAVED_BROWSER if saved_browser else TAB)
    except BaseException:
        if previous is not None and "tokens" not in storage.load():
            storage._save("tokens", previous)  # abandoned: keep the sign-in that still worked
        raise


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("command", choices=["login", "status", "logout"])
    parser.add_argument(
        "--browser", action="store_true",
        help="login: sign in inside the saved Chrome profile so expired sign-ins renew automatically",
    )
    args = parser.parse_args()
    try:
        if args.command == "logout":
            disconnect()
            print("Stocktwits sign-in removed.")
        elif args.command == "login":
            profile = login(saved_browser=args.browser)
            print(f"Connected as @{profile.get('username')} ({profile.get('following')} following).")
        else:
            profile = whoami()
            print(f"Connected as @{profile.get('username')} ({profile.get('following')} following).")
    except StocktwitsError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
