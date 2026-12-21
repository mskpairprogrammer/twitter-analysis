import json
import socket
import subprocess
import threading
import unittest
import urllib.error
import urllib.request

from trade_ideas.tradingview import tv_browser_link as link
from trade_ideas.tradingview import tv_connection, tv_scraper

COOKIES = [
    {"name": "sessionid", "value": "abc", "domain": ".tradingview.com", "path": "/", "secure": True,
     "httpOnly": True, "sameSite": "lax", "expirationDate": 1900000000.5},
    {"name": "sessionid_sign", "value": "sig", "domain": ".tradingview.com", "secure": True, "httpOnly": True,
     "sameSite": "no_restriction"},
    {"name": "tracker", "value": "x", "domain": ".example.com"},
]


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def post(url, body, kind="application/json"):
    data = body if isinstance(body, bytes) else json.dumps(body).encode()
    request = urllib.request.Request(url, data=data, headers={"Content-Type": kind}, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=5) as answer:
            return answer.status
    except urllib.error.HTTPError as error:
        return error.code


class ReceiveTest(unittest.TestCase):
    def test_the_extension_hands_over_only_tradingview_cookies_with_the_right_state(self):
        port = free_port()
        codes = {}

        def fake_extension(url):  # what the browser + extension do once the tab opens
            def run():
                base = f"http://127.0.0.1:{port}"
                with urllib.request.urlopen(url, timeout=5) as page:
                    codes["page"] = (page.status, b"tradingview.com/accounts/signin" in page.read())
                state = url.split("state=")[1]
                codes["hello"] = post(f"{base}/hello", state.encode(), "text/plain")
                codes["wrong"] = post(f"{base}/cookies", {"state": "guess", "cookies": COOKIES})
                codes["right"] = post(f"{base}/cookies", {"state": state, "cookies": COOKIES})
            threading.Thread(target=run, daemon=True).start()

        got = link.receive_cookies(port=port, timeout_s=20, hello_wait_s=10, open_tab=fake_extension)
        self.assertEqual([c["name"] for c in got], ["sessionid", "sessionid_sign"])
        self.assertEqual(codes["page"], (200, True))
        self.assertEqual((codes["hello"], codes["wrong"], codes["right"]), (200, 403, 200))

    def test_no_answer_means_the_extension_is_missing(self):
        with self.assertRaisesRegex(link.NoExtension, "Load unpacked"):
            link.receive_cookies(port=free_port(), timeout_s=5, hello_wait_s=0.3, open_tab=lambda _u: None)

    def test_playwright_cookie_shape(self):
        out = link.to_playwright(COOKIES[:2], now=1000.0)
        self.assertEqual(out[0]["sameSite"], "Lax")
        self.assertEqual(out[0]["expires"], 1900000000.5)
        self.assertEqual(out[1]["sameSite"], "None")
        self.assertEqual(out[1]["expires"], 1000.0 + 30 * 86400)  # no expiry: kept 30 days
        self.assertEqual(out[1]["path"], "/")


class SignInInBrowserTest(unittest.TestCase):
    def test_cookies_go_to_the_reader_on_stdin(self):
        seen = {}

        def runner(command, **kwargs):
            seen["command"], seen["input"] = command, kwargs.get("input")
            return subprocess.CompletedProcess(command, 0, stdout="Signed in.", stderr="")

        result = tv_connection.sign_in_in_browser(runner, receive=lambda: COOKIES[:2])
        self.assertTrue(result.ok)
        self.assertIn("--import-cookies", seen["command"])
        self.assertEqual(json.loads(seen["input"])[0]["name"], "sessionid")

    def test_missing_extension_and_rejected_cookies_say_what_to_do(self):
        def missing():
            raise link.NoExtension("didn't answer: Load unpacked")

        self.assertIn("Load unpacked", tv_connection.sign_in_in_browser(lambda *a, **k: None, receive=missing).message)
        rejected = tv_connection.sign_in_in_browser(
            lambda c, **k: subprocess.CompletedProcess(c, tv_scraper.LOGIN_REQUIRED_EXIT, stdout="", stderr=""),
            receive=lambda: COOKIES[:2])
        self.assertIn("didn't accept", rejected.message)


if __name__ == "__main__":
    unittest.main()
