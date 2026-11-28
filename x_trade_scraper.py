"""Incrementally inspect an authenticated X feed for trading tips."""

from __future__ import annotations

import argparse
import os
import random
import re
import sqlite3
import sys
import time
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urljoin, urlsplit

from dotenv import load_dotenv
from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import BrowserContext, Page, TimeoutError as PlaywrightTimeoutError
from playwright.sync_api import sync_playwright

import medallion
import settings
from extractors import TipExtractor, TradeTip, build_extractor, missing_key, resolve_settings


TWEET_SELECTOR = 'article[data-testid="tweet"]'
STATUS_PATH = re.compile(r"^/([A-Za-z0-9_]+)/status/(\d+)/?$")


@dataclass(frozen=True)
class Tweet:
    id: str
    author: str
    url: str
    text: str
    posted_at: str | None = None


def deny_media_permissions(context: BrowserContext, page: Page) -> None:
    session = context.new_cdp_session(page)
    for permission in ("camera", "microphone"):
        session.send(
            "Browser.setPermission",
            {"permission": {"name": permission}, "setting": "denied"},
        )


def mask_headless_user_agent(context: BrowserContext, page: Page) -> None:
    """Headless Chrome announces itself as 'HeadlessChrome'; present as regular Chrome."""
    agent = page.evaluate("navigator.userAgent")
    if "HeadlessChrome" in agent:
        context.new_cdp_session(page).send(
            "Emulation.setUserAgentOverride",
            {"userAgent": agent.replace("HeadlessChrome", "Chrome")},
        )


def read_tweets(page: Page) -> list[Tweet]:
    # Snapshot all visible DOM nodes at once, before virtualization can remove them.
    rows = page.locator(TWEET_SELECTOR).evaluate_all(
        """articles => articles.map(article => {
            const name = article.querySelector('div[data-testid="User-Name"]');
            const time = article.querySelector('time');
            const link = time && time.closest('a[href]');
            const text = Array.from(article.querySelectorAll('div[data-testid="tweetText"]'))
                .find(node => !node.closest('[role="link"]'));
            const ad = Array.from(article.querySelectorAll('span'))
                .some(node => /^(ad|promoted)$/i.test(node.textContent.trim()) &&
                    !node.closest('div[data-testid="tweetText"]') &&
                    !node.closest('[role="link"]'));
            return {
                name: name ? name.innerText : '',
                href: link ? link.getAttribute('href') : '',
                posted_at: time ? (time.getAttribute('datetime') || '') : '',
                text: text ? text.innerText : '',
                ad
            };
        })"""
    )
    tweets = []
    for row in rows:
        if row["ad"] or not row["href"]:
            continue
        url = urlsplit(urljoin("https://x.com", row["href"]))
        match = STATUS_PATH.fullmatch(url.path)
        if (
            url.hostname not in ("x.com", "www.x.com", "twitter.com", "www.twitter.com")
            or not match
        ):
            continue
        handle, tweet_id = match.groups()
        author_match = re.search(r"(?<!\w)@([A-Za-z0-9_]{1,15})\b", row["name"])
        author = handle
        if author_match and author_match.group(1).lower() == handle.lower():
            author = author_match.group(1)
        tweets.append(
            Tweet(
                tweet_id,
                f"@{author}",
                f"https://x.com/{handle}/status/{tweet_id}",
                row["text"].strip(),
                row["posted_at"] or None,
            )
        )
    return tweets


class FeedProcessor:
    def __init__(
        self,
        database: sqlite3.Connection,
        extractor: TipExtractor,
        max_posts: int | None = None,
        feed_url: str = "",
        model_name: str = "unknown",
    ) -> None:
        self.database = database
        self.extractor = extractor
        self.max_posts = max_posts
        self.feed_url = feed_url
        self.model_name = model_name
        self.captured = 0
        self.tips_found = 0
        self.encountered: set[str] = set()
        self.consecutive_seen = 0
        medallion.init_schema(self.database)

    def process(self, tweets: list[Tweet]) -> bool:
        for tweet in tweets:
            if tweet.id in self.encountered:
                continue
            self.encountered.add(tweet.id)
            seen = self.database.execute(
                "SELECT 1 FROM seen_tweets WHERE id = ?", (tweet.id,)
            ).fetchone()
            if seen:
                self.consecutive_seen += 1
                if self.consecutive_seen >= 3:
                    print("Stopping after 3 consecutive previously processed posts.")
                    return True
                continue

            self.consecutive_seen = 0
            # Bronze first: the raw post is kept even if the LLM call fails.
            medallion.write_bronze(
                self.database,
                tweet_id=tweet.id,
                author=tweet.author,
                url=tweet.url,
                text=tweet.text,
                feed_url=self.feed_url,
                posted_at=tweet.posted_at,
            )
            if tweet.text:
                tip = self.extractor.extract(tweet)
                medallion.write_silver(
                    self.database,
                    tweet_id=tweet.id,
                    author=tweet.author,
                    url=tweet.url,
                    text=tweet.text,
                    is_trading_tip=tip.is_trading_tip,
                    ticker=tip.ticker,
                    sentiment=tip.sentiment,
                    entry_or_level=tip.entry_or_level,
                    thesis=tip.thesis,
                    model=self.model_name,
                    posted_at=tweet.posted_at,
                )
                if tip.is_trading_tip:
                    self.tips_found += 1
                    print(f"\nTrading tip from {tweet.author}: {tweet.url}")
                    print(tip.model_dump_json(indent=2), flush=True)
            else:
                print(f"Skipping textless post {tweet.url}", flush=True)
            self.database.execute("INSERT INTO seen_tweets (id) VALUES (?)", (tweet.id,))
            self.database.commit()
            self.captured += 1
            if self.max_posts is not None and self.captured >= self.max_posts:
                print(f"\nStopping after capturing {self.captured} new posts.")
                return True
        return False


def is_home_url(url: str) -> bool:
    return urlsplit(url).path.rstrip("/") == "/home"


def select_feed_tab(page: Page, name: str, timeout_ms: int = 20000) -> None:
    """Make sure the named home-timeline tab (e.g. 'Following') is the active one.

    X remembers the last tab you used, so a plain visit to /home may show 'For you'.
    The tab is only clicked when it isn't already selected: clicking the selected
    'Following' tab opens its dropdown menu instead.
    """
    tab = page.get_by_role("tab", name=re.compile(rf"^\s*{re.escape(name)}\b", re.IGNORECASE)).first
    try:
        tab.wait_for(state="visible", timeout=timeout_ms)
    except PlaywrightTimeoutError as exc:
        raise RuntimeError(
            f"Could not find the '{name}' tab on {page.url}. Check the login session, or set "
            "scraper.feed_tab to \"\" in config.toml to scrape whatever tab is showing."
        ) from exc
    if tab.get_attribute("aria-selected") != "true":
        previous = first_post_url(page)
        tab.click()
        deadline = time.monotonic() + timeout_ms / 1000
        while tab.get_attribute("aria-selected") != "true":
            if time.monotonic() > deadline:
                raise RuntimeError(f"Clicked the '{name}' tab but it did not become active.")
            page.wait_for_timeout(200)
        # Wait for the new timeline to replace the old one so stale posts are never read.
        while previous and first_post_url(page) == previous and time.monotonic() < deadline:
            page.wait_for_timeout(200)
        page.wait_for_timeout(1000)


def first_post_url(page: Page) -> str | None:
    link = page.locator(f'{TWEET_SELECTOR} a[href*="/status/"]').first
    try:
        return link.get_attribute("href", timeout=1000)
    except PlaywrightTimeoutError:
        return None


def scrape(page: Page, processor: FeedProcessor, max_scrolls: int) -> None:
    try:
        page.locator(TWEET_SELECTOR).first.wait_for(state="attached", timeout=30000)
    except PlaywrightTimeoutError as exc:
        if "login" in page.url or "/i/flow" in page.url:
            raise RuntimeError(
                "The X session has expired (redirected to login). Run with --login again."
            ) from exc
        raise RuntimeError(
            f"No posts loaded at {page.url}. Check the feed URL, login session, "
            "network, or whether the feed is empty."
        ) from exc

    limit = "no post limit" if processor.max_posts is None else f"up to {processor.max_posts} new posts"
    print(f"Limits: {limit}, {max_scrolls} scrolls.", flush=True)
    if processor.process(read_tweets(page)):
        return
    for _ in range(max_scrolls):
        page.mouse.wheel(0, random.randint(600, 1200))
        time.sleep(random.uniform(2.5, 6.0))
        if processor.process(read_tweets(page)):
            return
        if random.random() < 0.2:
            page.mouse.wheel(0, -random.randint(50, 180))
            time.sleep(random.uniform(0.5, 1.5))
            if processor.process(read_tweets(page)):
                return
    print(
        f"\nStopping after {max_scrolls} scrolls (the max-scrolls limit) with {processor.captured} new posts; "
        "raise Max scrolls to read further down the feed.",
        flush=True,
    )


def wait_for_manual_login(context: BrowserContext, timeout_s: int = 900) -> bool:
    """Wait until the user finishes logging in (or closes the browser)."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if not context.pages:
            return False
        if any(c["name"] == "auth_token" for c in context.cookies("https://x.com")):
            time.sleep(5)  # let X finish writing session state
            return True
        context.pages[0].wait_for_timeout(1000)
    return False


def nonnegative_int(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be non-negative")
    return number


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--login", action="store_true", help="Log in manually using a visible browser")
    parser.add_argument("--target-url", default=settings.target_url())
    parser.add_argument("--max-scrolls", type=nonnegative_int, default=settings.get("scraper.max_scrolls"))
    parser.add_argument(
        "--max-posts",
        type=positive_int,
        default=None,
        help="Stop after capturing this many new posts (default: no limit)",
    )
    parser.add_argument(
        "--headless",
        action=argparse.BooleanOptionalAction,
        default=settings.get("scraper.headless"),
        help="Hide the browser window (default from config.toml)",
    )
    parser.add_argument(
        "--channel",
        default=settings.get("scraper.channel"),
        help="Installed browser channel (default from config.toml); pass '' for bundled Chromium",
    )
    parser.add_argument(
        "--feed-tab",
        default=settings.get("scraper.feed_tab"),
        help="Home-timeline tab to select when scraping x.com/home, e.g. Following or 'For you' "
        "(default from config.toml; pass '' to leave the tab as X shows it)",
    )
    parser.add_argument(
        "--log-file",
        help="Append all output to this file (used by windowless scheduled runs)",
    )
    parser.add_argument(
        "--provider",
        help="LLM provider: openai, anthropic or gemini (default: LLM_PROVIDER or openai)",
    )
    parser.add_argument("--model", help="LLM model name (default: LLM_MODEL or the provider's default)")
    args = parser.parse_args()
    if args.log_file:
        Path(args.log_file).parent.mkdir(parents=True, exist_ok=True)
        sys.stdout = sys.stderr = open(args.log_file, "a", encoding="utf-8", buffering=1)
        print(f"\n=== run started {time.strftime('%Y-%m-%d %H:%M:%S')} ===")
    extractor = None
    if not args.login:
        target = urlsplit(args.target_url)
        if target.scheme != "https" or target.hostname not in ("x.com", "www.x.com"):
            parser.error("--target-url must be an HTTPS URL on x.com")
        try:
            provider, model = resolve_settings(args.provider, args.model)
        except ValueError as exc:
            parser.error(str(exc))
        if key := missing_key(provider):
            parser.error(f"set {key} before scraping with the {provider} provider")
        try:
            extractor = build_extractor(provider, model)
        except ImportError as exc:
            parser.error(f"the {provider} provider needs its SDK: pip install -r requirements.txt ({exc})")
    try:
        with sync_playwright() as playwright:
            # Installed Chrome without the automation flag is accepted by Google
            # sign-in; the bundled Chromium is usually rejected.
            headless = False if args.login else args.headless
            context = playwright.chromium.launch_persistent_context(
                str(settings.profile_dir()),
                channel=args.channel or None,
                headless=headless,
                no_viewport=not headless,  # use the real (maximized) window size
                ignore_default_args=["--enable-automation"],
                args=["--disable-blink-features=AutomationControlled", "--start-maximized"],
            )
            try:
                page = context.pages[0] if context.pages else context.new_page()
                deny_media_permissions(context, page)
                if headless:
                    mask_headless_user_agent(context, page)
                if args.login:
                    page.goto("https://x.com/login", wait_until="domcontentloaded")
                    print("Log in manually in the browser window (Google sign-in is fine).")
                    print("The session is saved automatically once login is detected.")
                    if wait_for_manual_login(context):
                        print(f"Login detected; session saved to {settings.profile_dir()}.")
                    else:
                        print("Login not detected; the browser was closed or timed out.", file=sys.stderr)
                        return 1
                else:
                    with closing(sqlite3.connect(settings.database_path())) as database:
                        processor = FeedProcessor(
                            database, extractor, args.max_posts, args.target_url, extractor.label
                        )
                        run_id = medallion.start_run(database, args.target_url, extractor.label)
                        try:
                            page.goto(args.target_url, wait_until="domcontentloaded")
                            if args.feed_tab and is_home_url(args.target_url):
                                select_feed_tab(page, args.feed_tab)
                            scrape(page, processor, args.max_scrolls)
                        except BaseException as exc:
                            medallion.finish_run(
                                database,
                                run_id,
                                posts_captured=processor.captured,
                                tips_found=processor.tips_found,
                                status="error",
                                error=str(exc) or type(exc).__name__,
                            )
                            raise
                        medallion.finish_run(
                            database,
                            run_id,
                            posts_captured=processor.captured,
                            tips_found=processor.tips_found,
                            status="ok",
                        )
            finally:
                context.close()
    except (PlaywrightError, sqlite3.Error, OSError, RuntimeError, EOFError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
