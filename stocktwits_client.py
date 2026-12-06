"""Stocktwits MCP client: OAuth sign-in, token storage and tool calls.

No browser automation: tools are called directly over MCP (Streamable HTTP).
Sign in once with `python stocktwits_client.py login`; tokens are saved to the
git-ignored `token_file` from config.toml and refreshed automatically.

    python stocktwits_client.py login | status | logout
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

from mcp import Client, MCPError
from mcp.client.auth import OAuthClientProvider
from mcp.client.streamable_http import create_mcp_http_client, streamable_http_client
from mcp.shared.auth import (
    AuthorizationCodeResult,
    OAuthClientInformationFull,
    OAuthClientMetadata,
    OAuthToken,
)

import settings

CLIENT_NAME = "X Trade Scraper"
LOGIN_TIMEOUT_S = 300
RATE_LIMIT_RETRIES = 8
_SIGN_IN_PAGE = (
    "<html><body style='font-family:sans-serif;padding:2rem'><h3>{title}</h3>"
    "<p>You can close this tab and return to the app.</p></body></html>"
)


class StocktwitsError(RuntimeError):
    """A Stocktwits call failed (tool error, network problem, or sign-in problem)."""


class NotConnectedError(StocktwitsError):
    """No usable Stocktwits sign-in; run `python stocktwits_client.py login`."""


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
    storage: FileTokenStorage, *, interactive: bool, cleanup: list[_Loopback]
) -> OAuthClientProvider:
    cfg = settings.stocktwits()
    port = int(cfg["callback_port"])
    metadata = OAuthClientMetadata(
        client_name=CLIENT_NAME,
        redirect_uris=[f"http://127.0.0.1:{port}/callback"],
        grant_types=["authorization_code", "refresh_token"],
        response_types=["code"],
        token_endpoint_auth_method="none",
    )
    loopback: _Loopback | None = None

    async def redirect(url: str) -> None:
        nonlocal loopback
        if not interactive:
            raise NotConnectedError(
                "Stocktwits sign-in expired. Reconnect on the Stocktwits > Connection page "
                "or run `python stocktwits_client.py login`."
            )
        loopback = _Loopback(port)
        cleanup.append(loopback)
        if not webbrowser.open(url):
            print(f"Open this URL to sign in to Stocktwits:\n{url}", file=sys.stderr)

    async def callback() -> AuthorizationCodeResult:
        if loopback is None:
            raise StocktwitsError("Sign-in redirect listener was not started.")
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
                raise StocktwitsError(f"Stocktwits {tool} failed: {exc}") from exc
        raise AssertionError("unreachable")  # pragma: no cover


@asynccontextmanager
async def open_session(*, interactive: bool = False):
    if not interactive and not is_connected():
        raise NotConnectedError(
            "Stocktwits isn't connected. Use the Stocktwits > Connection page "
            "or run `python stocktwits_client.py login`."
        )
    storage = FileTokenStorage(token_path())
    cleanup: list[_Loopback] = []
    http = create_mcp_http_client(auth=_provider(storage, interactive=interactive, cleanup=cleanup))
    try:
        async with http:
            async with Client(streamable_http_client(settings.stocktwits()["url"], http_client=http)) as client:
                yield Session(client)
    finally:
        for listener in cleanup:
            listener.close()


def _unwrap(exc: BaseException) -> BaseException:
    while isinstance(exc, BaseExceptionGroup) and exc.exceptions:
        exc = exc.exceptions[0]
    return exc


def run(work: Callable[[Session], Awaitable[Any]], *, interactive: bool = False) -> Any:
    """Run `work(session)` against Stocktwits from synchronous code (e.g. Streamlit)."""

    async def main() -> Any:
        async with open_session(interactive=interactive) as session:
            return await work(session)

    try:
        return asyncio.run(main())
    except BaseExceptionGroup as group:
        error = _unwrap(group)
        if isinstance(error, StocktwitsError):
            raise error from None
        raise StocktwitsError(f"Stocktwits request failed: {error}") from error
    except StocktwitsError:
        raise
    except Exception as exc:
        raise StocktwitsError(f"Stocktwits request failed: {exc}") from exc


def call(tool: str, **arguments: Any) -> Any:
    return run(lambda session: session.call(tool, **arguments))


def whoami(*, interactive: bool = False) -> dict[str, Any]:
    return run(lambda session: session.call("whoami"), interactive=interactive)


def login() -> dict[str, Any]:
    """Open the browser sign-in (first time), then return your Stocktwits profile."""
    return whoami(interactive=True)


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("command", choices=["login", "status", "logout"])
    args = parser.parse_args()
    try:
        if args.command == "logout":
            disconnect()
            print("Stocktwits sign-in removed.")
        elif args.command == "login":
            profile = login()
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
