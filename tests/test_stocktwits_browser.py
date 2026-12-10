import unittest

from playwright.sync_api import sync_playwright

from trade_ideas.stocktwits import stocktwits_browser as sb


class StepTests(unittest.TestCase):
    """Drive `step()` against real Chromium pages served at the real hostnames via request routing."""

    @classmethod
    def setUpClass(cls):
        cls._pw = sync_playwright().start()
        cls.browser = cls._pw.chromium.launch()

    @classmethod
    def tearDownClass(cls):
        cls.browser.close()
        cls._pw.stop()

    def page_at(self, url, html):
        context = self.browser.new_context()
        self.addCleanup(context.close)
        clicks = []
        context.expose_function("recordClick", lambda value: clicks.append(value))
        context.route("**/*", lambda route: route.fulfill(status=200, content_type="text/html", body=html))
        page = context.new_page()
        page.goto(url)
        return page, clicks

    def test_clicks_stocktwits_authorize(self):
        page, clicks = self.page_at(
            "https://api.stocktwits.com/oauth/authorize",
            "<button onclick=\"recordClick('deny')\">Deny</button>"
            "<button onclick=\"recordClick('ok')\">Authorize</button>",
        )
        self.assertTrue(sb.step(page, {}))
        page.wait_for_timeout(100)
        self.assertEqual(clicks, ["ok"])

    def test_picks_configured_google_account_and_refuses_ambiguous_chooser(self):
        html = (
            "<div data-identifier='a@gmail.com' onclick=\"recordClick('a')\">A</div>"
            "<div data-identifier='b@gmail.com' onclick=\"recordClick('b')\">B</div>"
        )
        page, clicks = self.page_at("https://accounts.google.com/o/oauth2/auth", html)
        self.assertTrue(sb.step(page, {}, google_account="B@gmail.com"))
        page.wait_for_timeout(100)
        self.assertEqual(clicks, ["b"])
        with self.assertRaises(sb.BrowserLoginError) as caught:
            sb.step(page, {})
        self.assertTrue(caught.exception.needs_human)

    def test_password_and_challenge_pages_need_a_person_and_are_not_clicked(self):
        for url, html in (
            ("https://accounts.google.com/signin", "<input type='password'><button>Continue</button>"),
            ("https://api.stocktwits.com/oauth/authorize", "<p>Verify you are human</p><button>Authorize</button>"),
        ):
            with self.subTest(url=url):
                page, clicks = self.page_at(url, html)
                with self.assertRaises(sb.BrowserLoginError) as caught:
                    sb.step(page, {})
                self.assertTrue(caught.exception.needs_human)
                self.assertEqual(clicks, [])

    def test_ignores_other_sites(self):
        page, _ = self.page_at("https://example.com/", "<button>Authorize</button>")
        self.assertFalse(sb.step(page, {}))


if __name__ == "__main__":
    unittest.main()
