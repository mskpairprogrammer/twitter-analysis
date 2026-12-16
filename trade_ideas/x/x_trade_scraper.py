"""Incrementally inspect an authenticated X feed for trading tips."""

from __future__ import annotations

import argparse
import os
import random
import re
import sqlite3
import sys
import time
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urljoin, urlsplit

from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import BrowserContext, Page, TimeoutError as PlaywrightTimeoutError
from playwright.sync_api import sync_playwright

from trade_ideas.core import medallion
from trade_ideas.core import settings
from trade_ideas.x import x_login
from trade_ideas.taste import images
from trade_ideas.taste.images import x_image_url
from trade_ideas.core.extractors import (ExtractionError, TipExtractor, TradeTip, build_extractor, classify_model,
                                         missing_key, resolve_settings)


TWEET_SELECTOR = 'article[data-testid="tweet"]'
STATUS_PATH = re.compile(r"^/([A-Za-z0-9_]+)/status/(\d+)/?$")
STAGNANT_SCROLL_LIMIT = 5
MAX_LOG_BYTES = 5 * 1024 * 1024
PROFILE_LOCK_PATH = settings.ROOT / "logs" / "scraper.lock"
# Exit code when the X login expired and couldn't be renewed without you (auto_pipeline.py reads it).
LOGIN_REQUIRED_EXIT = 3


class LoginRequired(RuntimeError):
    """The X session is gone and needs `--login` (or the automatic renewal failed)."""


@dataclass(frozen=True)
class Tweet:
    id: str
    author: str
    url: str
    text: str
    posted_at: str | None = None
    images: tuple[tuple[str, str], ...] = ()  # (photo link, alt text) of the post's own photos
    quoted: str = ""  # text of the post it quotes
    card: str = ""    # link preview (title, site)


@contextmanager
def profile_lock(lock_path: Path | None = None):
    """Hold an exclusive non-blocking OS lock so two runs never share the browser profile."""
    path = lock_path or PROFILE_LOCK_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+b")
    locked = False
    try:
        if os.name == "nt":
            import msvcrt

            if handle.tell() == 0:
                handle.write(b"0")
                handle.flush()
            handle.seek(0)
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RuntimeError("Another scraper run is already using the browser profile.") from exc
        else:
            import fcntl

            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise RuntimeError("Another scraper run is already using the browser profile.") from exc
        locked = True
        yield path
    finally:
        if locked:
            try:
                if os.name == "nt":
                    import msvcrt

                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
        handle.close()


def _rotate_log(path: Path, max_bytes: int = MAX_LOG_BYTES) -> None:
    """Keep scheduled log files bounded by rolling over once they exceed max_bytes."""
    try:
        if path.exists() and path.stat().st_size >= max_bytes:
            rotated = path.with_name(f"{path.name}.1")
            path.replace(rotated)
    except OSError:
        pass


def deny_media_permissions(context: BrowserContext, page: Page, session=None) -> None:
    """Deny camera/microphone via CDP (session must stay attached to keep overrides active)."""
    cdp = session or context.new_cdp_session(page)
    for permission in ("camera", "microphone"):
        cdp.send(
            "Browser.setPermission",
            {"permission": {"name": permission}, "setting": "denied"},
        )


def mask_headless_user_agent(context: BrowserContext, page: Page, session=None) -> None:
    """Headless Chrome announces itself as 'HeadlessChrome'; present as regular Chrome."""
    agent = page.evaluate("navigator.userAgent")
    if "HeadlessChrome" in agent:
        cdp = session or context.new_cdp_session(page)
        cdp.send(
            "Emulation.setUserAgentOverride",
            {"userAgent": agent.replace("HeadlessChrome", "Chrome")},
        )


def read_tweets(
    page: Page,
    *,
    skip_reposts: bool = True,
    skip_reply_parents: bool = True,
) -> list[Tweet]:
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
                    !node.closest('div[data-testid="User-Name"]') &&
                    !node.closest('div[data-testid="tweetText"]') &&
                    !node.closest('[role="link"]'));
            const social = article.querySelector('[data-testid="socialContext"]');
            const repost = Boolean(social && /\\b(reposted|retweeted)\\b/i.test(social.textContent));
            const has_follow_button = Boolean(
                Array.from(article.querySelectorAll('[data-testid$="-follow"]'))
                    .some(node => !node.closest('[role="link"]'))
            );
            const replyBanner = Array.from(article.querySelectorAll('div'))
                .find(node => /^Replying to\\b/i.test(node.textContent.trim()) &&
                    !node.closest('div[data-testid="User-Name"]') &&
                    !node.closest('div[data-testid="tweetText"]') &&
                    !node.closest('[role="link"]'));
            const photos = Array.from(article.querySelectorAll('div[data-testid="tweetPhoto"] img'))
                .filter(node => !node.closest('div[role="link"]'))  // a quoted post's photos sit in a div link; our own in an <a>
                .map(node => ({src: node.getAttribute('src') || '', alt: node.getAttribute('alt') || ''}))
                .filter(photo => photo.src.startsWith('https://pbs.twimg.com/media/'));
            const quoteBox = Array.from(article.querySelectorAll('div[role="link"]'))
                .find(node => node.querySelector('div[data-testid="tweetText"]'));
            const quoteText = quoteBox && quoteBox.querySelector('div[data-testid="tweetText"]');
            const card = article.querySelector('[data-testid="card.wrapper"]');
            return {
                photos,
                quoted: quoteText ? quoteText.innerText : '',
                card: card ? card.innerText : '',
                name: name ? name.innerText : '',
                href: link ? link.getAttribute('href') : '',
                posted_at: time ? (time.getAttribute('datetime') || '') : '',
                text: text ? text.innerText : '',
                ad,
                repost,
                has_follow_button,
                reply_banner: replyBanner ? replyBanner.innerText : ''
            };
        })"""
    )
    parsed: list[tuple[Tweet, str, set[str], bool]] = []
    for row in rows:
        if row["ad"] or not row["href"]:
            continue
        if skip_reposts and (row["repost"] or row["has_follow_button"]):
            continue
        url = urlsplit(urljoin("https://x.com", row["href"]))
        match = STATUS_PATH.fullmatch(url.path)
        if (
            url.hostname not in ("x.com", "www.x.com", "twitter.com", "www.twitter.com")
            or not match
        ):
            continue
        handle, tweet_id = match.groups()
        author = next(
            (
                candidate
                for candidate in re.findall(r"(?<!\w)@([A-Za-z0-9_]{1,15})\b", row["name"])
                if candidate.lower() == handle.lower()
            ),
            handle,
        )
        replying_to = {
            target.lower()
            for target in re.findall(r"(?<!\w)@([A-Za-z0-9_]{1,15})\b", row.get("reply_banner", ""))
        }
        tweet = Tweet(
            tweet_id,
            f"@{author}",
            f"https://x.com/{handle}/status/{tweet_id}",
            row["text"].strip(),
            row["posted_at"] or None,
            tuple(
                (x_image_url(photo["src"]), photo.get("alt") or "")
                for photo in row.get("photos") or []
            ),
            " ".join((row.get("quoted") or "").split()),
            " ".join((row.get("card") or "").split()),
        )
        parsed.append((tweet, handle.lower(), replying_to, bool(row["repost"])))

    tweets: list[Tweet] = []
    for index, (tweet, handle_lower, _replying_to, _is_repost) in enumerate(parsed):
        if skip_reply_parents and index + 1 < len(parsed):
            _next_tweet, next_handle, next_replying_to, _next_repost = parsed[index + 1]
            # Parent tweet shown above a followed account's reply to a different user.
            if next_handle != handle_lower and handle_lower in next_replying_to:
                continue
        tweets.append(tweet)
    return tweets


class FeedProcessor:
    def __init__(
        self,
        database: sqlite3.Connection,
        extractor: TipExtractor,
        max_posts: int | None = None,
        feed_url: str = "",
        model_name: str = "unknown",
        max_retries: int = 3,
        retry_delay: float = 1.0,
        stop_at_seen: bool = True,
    ) -> None:
        self.database = database
        # False = "load older": keep scrolling past posts already stored (max_scrolls still applies).
        self.stop_at_seen = stop_at_seen
        self.extractor = extractor
        self.max_posts = max_posts
        self.feed_url = feed_url
        self.model_name = model_name
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.captured = 0
        self.tips_found = 0
        self.skipped_errors = 0
        self.encountered: set[str] = set()
        self.consecutive_seen = 0
        medallion.init_schema(self.database)

    def _extract_with_retries(self, tweet: Tweet) -> TradeTip:
        for attempt in range(self.max_retries + 1):
            try:
                return self.extractor.extract(tweet)
            except ExtractionError as exc:
                if not exc.retryable or attempt >= self.max_retries:
                    raise
                delay = self.retry_delay * (2**attempt)
                print(
                    f"Transient LLM error on post {tweet.id} ({exc}); "
                    f"retrying ({attempt + 1}/{self.max_retries}) in {delay:.1f}s...",
                    file=sys.stderr,
                    flush=True,
                )
                time.sleep(delay)
        raise AssertionError("unreachable")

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
                if self.stop_at_seen and self.consecutive_seen >= 3:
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
            if tweet.images:
                images.save(self.database, "x", tweet.id, tweet.images)
            images.save_context(self.database, "x", tweet.id, [("quote", tweet.quoted), ("card", tweet.card)])
            if tweet.text:
                try:
                    tip = self._extract_with_retries(tweet)
                except ExtractionError as exc:
                    if not exc.per_post:
                        raise
                    # A refusal or malformed output on one post must not poison-pill future runs.
                    self.skipped_errors += 1
                    print(f"Skipping post {tweet.url} after per-post LLM error: {exc}", file=sys.stderr, flush=True)
                    self.database.execute("INSERT OR IGNORE INTO seen_tweets (id) VALUES (?)", (tweet.id,))
                    self.database.commit()
                    continue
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
                    commit=False,
                )
                self.database.execute("INSERT INTO seen_tweets (id) VALUES (?)", (tweet.id,))
                self.database.commit()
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


def _on_login_page(page: Page) -> bool:
    return "login" in page.url or "/i/flow" in page.url


def _check_login_redirect(page: Page, exc: Exception) -> None:
    if _on_login_page(page):
        raise LoginRequired(
            "The X session has expired (redirected to login). Run with --login again."
        ) from exc


def open_feed(
    context: BrowserContext, page: Page, target_url: str, *, auto_relogin: bool, wait_ms: int = 30000
) -> None:
    """Open the feed, renewing an expired X login from the saved Google session when allowed."""
    page.goto(target_url, wait_until="domcontentloaded")
    if x_login.logged_in(context):
        try:
            page.locator(TWEET_SELECTOR).first.wait_for(state="attached", timeout=wait_ms)
            return
        except PlaywrightTimeoutError:
            if not _on_login_page(page):
                return  # not a login problem: scrape() reports what went wrong
    if not auto_relogin:
        raise LoginRequired("The X session has expired. Run with --login again.")
    print("X session expired; renewing it from the saved Google sign-in...", flush=True)
    try:
        x_login.renew(context, page)
    except x_login.BrowserLoginError as exc:
        raise LoginRequired(f"The X session has expired and couldn't be renewed automatically: {exc}") from exc
    print("X login renewed.", flush=True)
    page.goto(target_url, wait_until="domcontentloaded")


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
        _check_login_redirect(page, exc)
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


def scrape(
    page: Page,
    processor: FeedProcessor,
    max_scrolls: int,
    *,
    skip_reposts: bool = True,
    skip_reply_parents: bool = True,
) -> None:
    try:
        page.locator(TWEET_SELECTOR).first.wait_for(state="attached", timeout=30000)
    except PlaywrightTimeoutError as exc:
        _check_login_redirect(page, exc)
        raise RuntimeError(
            f"No posts loaded at {page.url}. Check the feed URL, login session, "
            "network, or whether the feed is empty."
        ) from exc

    def _read() -> list[Tweet]:
        if skip_reposts and skip_reply_parents:
            return read_tweets(page)
        return read_tweets(page, skip_reposts=skip_reposts, skip_reply_parents=skip_reply_parents)

    limit = "no post limit" if processor.max_posts is None else f"up to {processor.max_posts} new posts"
    print(f"Limits: {limit}, {max_scrolls} scrolls.", flush=True)
    seen_on_page: set[str] = set()
    initial = _read()
    seen_on_page.update(t.id for t in initial)
    if processor.process(initial):
        return
    stagnant = 0
    for scroll_index in range(1, max_scrolls + 1):
        before = len(seen_on_page)
        page.mouse.wheel(0, random.randint(600, 1200))
        time.sleep(random.uniform(2.5, 6.0))
        batch = _read()
        seen_on_page.update(t.id for t in batch)
        if processor.process(batch):
            return
        if random.random() < 0.2:
            page.mouse.wheel(0, -random.randint(50, 180))
            time.sleep(random.uniform(0.5, 1.5))
            jitter_batch = _read()
            seen_on_page.update(t.id for t in jitter_batch)
            if processor.process(jitter_batch):
                return
        if len(seen_on_page) == before:
            stagnant += 1
            if stagnant >= STAGNANT_SCROLL_LIMIT:
                print(
                    f"\nStopping after {scroll_index} scrolls ({STAGNANT_SCROLL_LIMIT} consecutive scrolls "
                    f"with no new posts visible) with {processor.captured} new posts.",
                    flush=True,
                )
                return
        else:
            stagnant = 0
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


def _configure_utf8_streams() -> None:
    """Ensure stdout/stderr never fail with cp1252 UnicodeEncodeError when printing tips on Windows."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass


def main() -> int:
    _configure_utf8_streams()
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
        "--skip-reposts",
        action=argparse.BooleanOptionalAction,
        default=settings.get("scraper.skip_reposts"),
        help="Skip reposted posts and non-followed cards with a Follow button (default from config.toml)",
    )
    parser.add_argument(
        "--skip-reply-parents",
        action=argparse.BooleanOptionalAction,
        default=settings.get("scraper.skip_reply_parents"),
        help="Skip parent posts shown above a followed account's reply to another user (default from config.toml)",
    )
    parser.add_argument(
        "--older",
        action="store_true",
        help="Load older posts: keep scrolling past posts already stored instead of stopping at them",
    )
    parser.add_argument(
        "--auto-relogin",
        action=argparse.BooleanOptionalAction,
        default=x_login.enabled(),
        help="Renew an expired X login via the saved Google sign-in (default: [scraper] auto_relogin)",
    )
    parser.add_argument(
        "--log-file",
        help="Append all output to this file (used by windowless scheduled runs)",
    )
    parser.add_argument(
        "--provider",
        help="LLM provider: ollama, openai, anthropic or gemini (default: LLM_PROVIDER or config.toml)",
    )
    parser.add_argument("--model", help="LLM model name (default: LLM_MODEL or the provider's default)")
    args = parser.parse_args()
    with ExitStack() as stack:
        if args.log_file:
            log_path = Path(args.log_file)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            _rotate_log(log_path)
            orig_stdout, orig_stderr = sys.stdout, sys.stderr
            log_handle = stack.enter_context(
                log_path.open("a", encoding="utf-8", errors="replace", buffering=1)
            )
            sys.stdout = sys.stderr = log_handle

            def _restore_streams() -> None:
                sys.stdout, sys.stderr = orig_stdout, orig_stderr

            stack.callback(_restore_streams)
            print(f"\n=== run started {time.strftime('%Y-%m-%d %H:%M:%S')} ===")
        extractor = None
        if not args.login:
            target = urlsplit(args.target_url)
            if target.scheme != "https" or target.hostname not in ("x.com", "www.x.com"):
                parser.error("--target-url must be an HTTPS URL on x.com")
            try:
                provider, model = resolve_settings(args.provider, args.model or classify_model(args.provider))
            except ValueError as exc:
                parser.error(str(exc))
            if key := missing_key(provider):
                parser.error(f"set {key} before scraping with the {provider} provider")
            try:
                extractor = build_extractor(provider, model)
            except ImportError as exc:
                parser.error(f"the {provider} provider needs its SDK: pip install -r requirements.txt ({exc})")
        try:
            with profile_lock(), sync_playwright() as playwright:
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
                cdp = None
                try:
                    page = context.pages[0] if context.pages else context.new_page()
                    cdp = context.new_cdp_session(page)
                    deny_media_permissions(context, page, session=cdp)
                    if headless:
                        mask_headless_user_agent(context, page, session=cdp)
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
                        with closing(medallion.connect(settings.database_path())) as database:
                            processor = FeedProcessor(
                                database, extractor, args.max_posts, args.target_url, extractor.label,
                                stop_at_seen=not args.older,
                            )
                            run_id = medallion.start_run(database, args.target_url, extractor.label)
                            try:
                                open_feed(context, page, args.target_url, auto_relogin=args.auto_relogin)
                                if args.feed_tab and is_home_url(args.target_url):
                                    select_feed_tab(page, args.feed_tab)
                                scrape(
                                    page,
                                    processor,
                                    args.max_scrolls,
                                    skip_reposts=args.skip_reposts,
                                    skip_reply_parents=args.skip_reply_parents,
                                )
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
                    if cdp is not None:
                        try:
                            cdp.detach()
                        except PlaywrightError:
                            pass
                    context.close()
        except LoginRequired as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return LOGIN_REQUIRED_EXIT
        except (PlaywrightError, sqlite3.Error, OSError, RuntimeError, EOFError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
