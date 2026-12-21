"""Sign in to TradingView in a tab of the browser you already use, like Stocktwits' Connect button.

Stocktwits hands its sign-in back to the app through an OAuth callback on 127.0.0.1. TradingView has no OAuth
for apps, so a small extension (extensions/tradingview_connector, loaded once) plays that part:

1. The app listens on 127.0.0.1:<callback_port> with a one-time `state` and opens /connect?state=... in your
   default browser, as a new tab.
2. The extension sees that tab, says hello, and the page moves on to TradingView's sign-in.
3. Once TradingView's session cookie exists (at once if you're already signed in), the extension posts the
   tradingview.com cookies with the state. Anything without the right state is refused.

The cookies are then copied into the reader's own Chrome profile (tv_scraper --import-cookies) and never
stored anywhere else.
"""

from __future__ import annotations

import json
import secrets
import threading
import time
import webbrowser
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

from trade_ideas.core import settings

EXTENSION_DIR = settings.ROOT / "extensions" / "tradingview_connector"
HELLO_WAIT_S = 20          # no hello by then: the extension isn't installed (or is off)
SIGNIN_URL = "https://www.tradingview.com/accounts/signin/?next=/ideas/followed-authors/"

_CONNECT_PAGE = """<!doctype html><meta charset="utf-8"><title>Connecting to TradingView</title>
<body style="font-family:system-ui;margin:3em;max-width:40em">
<h2>Connecting the app to TradingView…</h2>
<p>This tab moves on to TradingView's sign-in in a moment. Sign in there (or, if you already are, just wait):
the app picks up the sign-in by itself, and you can close the tab afterwards.</p>
<p style="color:#777">Nothing happens? The <b>Trading Tips: TradingView sign-in</b> extension isn't installed in
this browser: see Settings › TradingView connection in the app.</p>
<script>setTimeout(function () { location.replace(%s); }, 1500);</script>
"""


class NoExtension(RuntimeError):
    """The tab opened but the helper extension never answered."""


@dataclass
class _Inbox:
    state: str
    hello: threading.Event = field(default_factory=threading.Event)
    done: threading.Event = field(default_factory=threading.Event)
    cookies: list[dict[str, Any]] = field(default_factory=list)


def _handler(inbox: _Inbox):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args) -> None:  # keep the app's console quiet
            pass

        def _reply(self, code: int, body: bytes = b"", kind: str = "text/plain") -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802 - http.server API
            if self.path.startswith("/connect"):
                page = _CONNECT_PAGE % json.dumps(SIGNIN_URL)
                self._reply(200, page.encode("utf-8"), "text/html; charset=utf-8")
            else:
                self._reply(404)

        def do_POST(self) -> None:  # noqa: N802
            size = min(int(self.headers.get("Content-Length") or 0), 1_000_000)
            body = self.rfile.read(size)
            if self.path == "/hello":
                if body.decode("utf-8", "replace").strip() == inbox.state:
                    inbox.hello.set()
                    return self._reply(200)
                return self._reply(403)
            if self.path == "/cookies":
                try:
                    data = json.loads(body or b"{}")
                except ValueError:
                    return self._reply(400)
                if data.get("state") != inbox.state:
                    return self._reply(403)
                cookies = [c for c in data.get("cookies") or [] if isinstance(c, dict)
                           and str(c.get("domain", "")).lstrip(".").endswith("tradingview.com")]
                if not any(c.get("name") == "sessionid" for c in cookies):
                    return self._reply(400)
                inbox.hello.set()
                inbox.cookies = cookies
                inbox.done.set()
                return self._reply(200)
            self._reply(404)

    return Handler


def open_in_browser(url: str) -> str:
    """Open `url` as a tab in the browser `[tradingview] signin_browser` names: "chrome" (your installed Chrome,
    or Edge if there is no Chrome; the tab joins the window you used last) or "default" (Windows' default
    browser). Returns the browser's name, for the message when the extension doesn't answer."""
    if str(settings.tradingview().get("signin_browser", "chrome")).lower() != "default":
        import subprocess

        import launch_app

        found = launch_app.find_app_browser()
        if found is not None:
            subprocess.Popen([str(found), url], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL)
            return "Edge" if "edge" in found.name.lower() else "Chrome"
    webbrowser.open(url)
    return "your default browser"


def receive_cookies(*, port: int | None = None, timeout_s: float = 300, hello_wait_s: float = HELLO_WAIT_S,
                    open_tab: Callable[[str], Any] = open_in_browser, state: str | None = None) -> list[dict[str, Any]]:
    """Open the sign-in tab in your browser and wait for the extension to send the cookies."""
    port = int(port or settings.tradingview()["callback_port"])
    inbox = _Inbox(state or secrets.token_urlsafe(24))
    try:
        server = ThreadingHTTPServer(("127.0.0.1", port), _handler(inbox))
    except OSError as error:
        raise RuntimeError(f"Port {port} on this PC is busy (another sign-in still waiting?). Try again in a minute.") from error
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        where = open_tab(f"http://127.0.0.1:{port}/connect?state={inbox.state}")
        where = where if isinstance(where, str) else "the browser"
        if not inbox.hello.wait(hello_wait_s):
            raise NoExtension(
                f"The TradingView tab opened in {where}, but the app's extension didn't answer there. In {where}'s "
                "window that has the tab, open chrome://extensions, turn on Developer mode, click Load unpacked and "
                f"choose {EXTENSION_DIR}; check that \"Trading Tips: TradingView sign-in\" is on. Then click Sign in "
                "again.")
        if not inbox.done.wait(max(1.0, timeout_s - hello_wait_s)):
            raise RuntimeError("Timed out waiting for the TradingView sign-in in your browser.")
        return inbox.cookies
    finally:
        server.shutdown()
        server.server_close()


def to_playwright(cookies: list[dict[str, Any]], now: float | None = None) -> list[dict[str, Any]]:
    """Chrome extension cookies as Playwright `add_cookies` wants them. A cookie with no expiry would vanish
    when the reader's Chrome closes, so it is kept for 30 days."""
    now = time.time() if now is None else now
    same_site = {"no_restriction": "None", "lax": "Lax", "strict": "Strict"}
    out = []
    for c in cookies:
        expires = c.get("expirationDate")
        out.append({
            "name": str(c["name"]), "value": str(c.get("value", "")), "domain": str(c["domain"]),
            "path": str(c.get("path") or "/"), "secure": bool(c.get("secure")), "httpOnly": bool(c.get("httpOnly")),
            "sameSite": same_site.get(str(c.get("sameSite", "")).lower(), "Lax"),
            "expires": float(expires) if expires else now + 30 * 86400,
        })
    return out


def extension_dir() -> Path:
    return EXTENSION_DIR
