"""Incrementally read TradingView ideas from the authors you follow (ideas/followed-authors), like the X scraper.

TradingView labels each idea itself (symbol, Long / Short, title, chart picture), so no LLM is needed to find
the ticker or the direction. New ideas are stored in the `tv_ideas` table; a run stops at the first few ideas it
already has (or pages back further with --older).

Sign in once, in a visible browser, with a profile kept next to the app (git-ignored):

    python -m trade_ideas.tradingview.tv_scraper --login

Then:

    python -m trade_ideas.tradingview.tv_scraper [--max-pages N] [--older] [--no-headless]
"""

from __future__ import annotations

import argparse
import re
import sqlite3
import sys
import time
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urljoin, urlsplit

from trade_ideas.core import medallion
from trade_ideas.core import settings

BASE = "https://www.tradingview.com"
SIGNIN_PATH = "/accounts/signin"
LOCK_PATH = settings.ROOT / "logs" / "tradingview.lock"
LOG_PATH = settings.ROOT / "logs" / "tradingview.log"
LOGIN_REQUIRED_EXIT = 3          # auto_pipeline reads it, as for X
STOP_AFTER_SEEN = 3
MAX_BACKFILL_PAGES = 60          # a backfill's safety stop (24 ideas a page)
ISO_TIME = re.compile(r"\d{4}-\d{2}-\d{2}T")
IDEA_ID = re.compile(r"/chart/(?:[^/]+/)?([A-Za-z0-9]{8})-")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS tv_ideas (
    id            TEXT PRIMARY KEY,      -- TradingView's 8-character idea id (from the link)
    author        TEXT NOT NULL,
    url           TEXT NOT NULL,
    title         TEXT,
    text          TEXT,                  -- the full description when it could be read, else the card's snippet
    symbol        TEXT,                  -- exchange:ticker as TradingView shows it, e.g. NASDAQ:NVDA
    ticker        TEXT,                  -- the ticker part, e.g. NVDA
    direction     TEXT,                  -- long / short / NULL (no strategy label: education, analysis)
    image_url     TEXT,
    published_at  TEXT,                  -- UTC ISO time from the card
    comments      INTEGER,
    boosts        INTEGER,
    full_text     INTEGER NOT NULL DEFAULT 0,
    scraped_at    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS tv_ideas_published ON tv_ideas (published_at);
CREATE TABLE IF NOT EXISTS tv_session (
    key    TEXT PRIMARY KEY,               -- login_at / checked_at / check_ok
    value  TEXT
);
CREATE TABLE IF NOT EXISTS tv_runs (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at   TEXT NOT NULL,
    finished_at  TEXT,
    pages        INTEGER NOT NULL DEFAULT 0,
    ideas_seen   INTEGER NOT NULL DEFAULT 0,
    ideas_new    INTEGER NOT NULL DEFAULT 0,
    status       TEXT NOT NULL DEFAULT 'running',
    error        TEXT
);
"""


class LoginRequired(RuntimeError):
    """TradingView sent the browser to its sign-in page: run --login once."""


@dataclass
class Idea:
    id: str
    url: str
    author: str = ""
    title: str = ""
    text: str = ""
    symbol: str = ""
    direction: str | None = None
    image_url: str = ""
    published_at: str | None = None
    comments: int | None = None
    boosts: int | None = None
    full_text: bool = False

    @property
    def ticker(self) -> str:
        return app_ticker(self.symbol)


# A TradingView symbol names its exchange, so crypto, futures, forex and CFD index names can be put in the form
# the rest of the app uses for prices: crypto as Stocktwits writes it (BTC.X), continuous futures as NQ_F, and
# CFD indexes as the cash index. US stock exchanges keep the ticker as it is (NASDAQ:BANK stays BANK).
US_STOCK_EXCHANGES = {"NASDAQ", "NYSE", "AMEX", "NYSEARCA", "ARCA", "BATS", "CBOE", "OTC", "NYSEMKT"}
CRYPTO_EXCHANGES = {"CRYPTO", "CRYPTOCAP", "BITSTAMP", "COINBASE", "BITFINEX", "GEMINI", "KRAKEN", "BINANCE",
                    "BINANCEUS", "BYBIT", "OKX", "KUCOIN", "MEXC", "BITGET", "PHEMEX", "POLONIEX", "HTX"}
_CRYPTO_QUOTES = ("USDT", "USDC", "USD")
# Breadth, ratio and economic series: not tradable, and their names collide with real tickers (USI:PC is the
# put/call ratio, not the stock PC), so they get no ticker.
STATISTICS_EXCHANGES = {"USI", "INDEX", "ECONOMICS", "FRED", "QUANDL", "CBOE_INDEX"}
_NAMES = {  # CFD and spot names on non-US exchanges -> the app's ticker (market_data.yahoo_symbol maps these)
    "USOIL": "CL_F", "WTI": "CL_F", "UKOIL": "BZ_F", "BRENT": "BZ_F", "XAUUSD": "GC_F", "GOLD": "GC_F",
    "XAGUSD": "SI_F", "SILVER": "SI_F", "XPTUSD": "PL_F", "NATGAS": "NG_F", "COPPER": "HG_F",
    "US500": "SPX", "SPX500": "SPX", "US100": "NDX", "NAS100": "NDX", "USTEC": "NDX", "US30": "DJI",
    "US2000": "RUT", "GER40": "DE40", "DAX": "DE40",
}


def app_ticker(symbol: str | None) -> str:
    """``EXCHANGE:TICKER`` as TradingView shows it -> the ticker the app stores and fetches prices for."""
    exchange, _, ticker = (symbol or "").upper().rpartition(":")
    if not ticker or exchange in US_STOCK_EXCHANGES:
        return ticker
    if exchange in STATISTICS_EXCHANGES:
        return ""
    if exchange in CRYPTO_EXCHANGES:
        for quote in _CRYPTO_QUOTES:
            if ticker.endswith(quote) and len(ticker) > len(quote):
                return f"{ticker[:-len(quote)]}.X"
        return ticker
    if (futures := re.fullmatch(r"([A-Z0-9]+?)[12]!", ticker)):
        return f"{futures.group(1)}_F"
    return _NAMES.get(ticker, ticker)


def ensure_schema(db) -> None:
    db.executescript(_SCHEMA)
    _retick(db)


TICKER_VERSION = "2"  # bump when app_ticker changes, so stored ideas are re-ticked once


def _retick(db) -> None:
    """Ideas saved before app_ticker get their ticker recomputed from the stored symbol, once."""
    done = db.execute("SELECT value FROM tv_session WHERE key='ticker_version'").fetchone()
    if done and done[0] == TICKER_VERSION:
        return
    rows = db.execute("SELECT id, symbol, ticker FROM tv_ideas WHERE symbol IS NOT NULL").fetchall()
    db.executemany("UPDATE tv_ideas SET ticker=? WHERE id=?",
                   [(app_ticker(symbol) or None, idea_id) for idea_id, symbol, ticker in rows
                    if (app_ticker(symbol) or None) != ticker])
    db.execute("INSERT OR REPLACE INTO tv_session (key, value) VALUES ('ticker_version', ?)", (TICKER_VERSION,))
    db.commit()


def _count(label: str | None) -> int | None:
    found = re.search(r"[\d,]+", label or "")
    return int(found.group().replace(",", "")) if found else None


class _CardParser(HTMLParser):
    """Idea cards (<article>) on a TradingView ideas list. Keyed on the stable data-qa-id attributes; class
    names carry build hashes, so only their readable prefix is matched."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.cards: list[dict[str, Any]] = []
        self._depth = 0          # <article> nesting
        self._card: dict[str, Any] | None = None
        self._capture: str | None = None   # "title" / "text" while inside that link

    def handle_starttag(self, tag: str, attrs_list) -> None:
        attrs = {k: v or "" for k, v in attrs_list}
        if tag == "article":
            self._depth += 1
            if self._depth == 1:
                self._card = {"title": "", "text": ""}
            return
        card = self._card
        if card is None:
            return
        qa = attrs.get("data-qa-id", "")
        classes = attrs.get("class", "")
        if tag == "a" and qa == "ui-lib-card-link-title":
            card["url"] = urljoin(BASE, attrs.get("href", ""))
            self._capture = "title"
        elif tag == "a" and qa == "ui-lib-card-link-paragraph":
            self._capture = "text"
        elif tag == "a" and qa == "ui-lib-card-preview-link-icon":
            card.setdefault("symbol", attrs.get("title", ""))
        elif tag == "a" and qa == "ui-lib-card-comment-button":
            card["comments"] = _count(attrs.get("aria-label"))
        elif qa == "ui-lib-card-like-button-count":
            card["boosts"] = _count(attrs.get("aria-label"))
        elif tag == "span" and "strategyLong" in classes:
            card["direction"] = "long"
        elif tag == "span" and "strategyShort" in classes:
            card["direction"] = "short"
        elif tag == "img" and "image-" in classes and attrs.get("src", "").startswith("http"):
            card.setdefault("image_url", attrs["src"])
        elif tag == "a" and attrs.get("href", "").startswith("/u/") and not card.get("author"):
            card["author"] = attrs["href"].strip("/").split("/")[-1]
        elif tag == "time" and ISO_TIME.match(attrs.get("datetime", "")):
            card.setdefault("published_at", attrs["datetime"])  # a video's <time> holds its length ("5m 4s")

    def handle_endtag(self, tag: str) -> None:
        if tag == "a":
            self._capture = None
        elif tag == "article" and self._depth:
            self._depth -= 1
            if self._depth == 0 and self._card is not None:
                self.cards.append(self._card)
                self._card = None

    def handle_data(self, data: str) -> None:
        if self._card is not None and self._capture:
            self._card[self._capture] += data


def _utc(stamp: str | None) -> str | None:
    if not stamp:
        return None
    return stamp.replace(".000Z", "Z").replace("Z", "+00:00")


def parse_cards(html: str) -> list[Idea]:
    """Every idea card on a list page, in page order (newest first on followed-authors)."""
    parser = _CardParser()
    parser.feed(html)
    ideas: list[Idea] = []
    for card in parser.cards:
        url = card.get("url") or ""
        found = IDEA_ID.search(urlsplit(url).path)
        if not found:
            continue  # not an idea (a script, an ad, a stream)
        ideas.append(Idea(
            id=found.group(1), url=url, author=card.get("author", ""), title=card["title"].strip(),
            text=card["text"].strip(), symbol=card.get("symbol", ""), direction=card.get("direction"),
            image_url=card.get("image_url", ""), published_at=_utc(card.get("published_at")),
            comments=card.get("comments"), boosts=card.get("boosts"),
        ))
    return ideas


def known(db, ids: list[str]) -> set[str]:
    if not ids:
        return set()
    marks = ",".join("?" * len(ids))
    return {row[0] for row in db.execute(f"SELECT id FROM tv_ideas WHERE id IN ({marks})", ids)}


def save(db, idea: Idea) -> None:
    db.execute(
        "INSERT OR IGNORE INTO tv_ideas (id, author, url, title, text, symbol, ticker, direction, image_url, "
        "published_at, comments, boosts, full_text, scraped_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (idea.id, idea.author, idea.url, idea.title, idea.text, idea.symbol or None, idea.ticker or None,
         idea.direction, idea.image_url or None, idea.published_at, idea.comments, idea.boosts,
         int(idea.full_text), medallion.utc_now()))
    db.commit()


def page_url(feed_url: str, number: int) -> str:
    """Page `number` of a list: /ideas/followed-authors/page-2/."""
    base = feed_url.rstrip("/") + "/"
    return base if number <= 1 else f"{base}page-{number}/"


@dataclass
class RunStats:
    pages: int = 0
    seen: int = 0
    new: int = 0
    added: list[str] = field(default_factory=list)
    oldest: str | None = None      # oldest publish time met on a backfill
    reached: bool = False          # the backfill got past its `since` date


def collect(
    load_page: Callable[[str], str], feed_url: str, db, *, max_pages: int, stop_at_seen: bool = True,
    full_text: Callable[[Idea], str | None] | None = None, log: Callable[[str], None] = print,
    since: str | None = None,
) -> RunStats:
    """Walk the list pages, store new ideas, stop at `STOP_AFTER_SEEN` stored ones in a row (unless
    `stop_at_seen` is off) or at an empty page. With `since` (UTC ISO), a backfill: ideas already stored don't
    stop it; it ends at the first page whose ideas are all older than `since` (an old pinned idea on a newer
    page doesn't). `load_page` returns a page's HTML; `full_text` reads one idea's whole description (None
    keeps the card's snippet)."""
    stats = RunStats()
    in_a_row = 0
    stop_at_seen = stop_at_seen and since is None
    for number in range(1, max(1, max_pages) + 1):
        ideas = parse_cards(load_page(page_url(feed_url, number)))
        stats.pages += 1
        if not ideas:
            log(f"Page {number}: no ideas; stopping.")
            break
        if since is not None:
            stats.oldest = min([stats.oldest or "9999", *(i.published_at for i in ideas if i.published_at)])
            if all(i.published_at and i.published_at < since for i in ideas):
                log(f"Page {number}: every idea is older than {since[:10]}; backfill done.")
                stats.reached = True
                break
        stored = known(db, [i.id for i in ideas])
        for idea in ideas:
            stats.seen += 1
            if idea.id in stored or idea.id in stats.added:
                in_a_row += 1
                if stop_at_seen and in_a_row >= STOP_AFTER_SEEN:
                    log(f"Stopping after {STOP_AFTER_SEEN} ideas already stored.")
                    return stats
                continue
            in_a_row = 0
            if full_text is not None:
                try:
                    text = full_text(idea)
                except Exception as error:  # noqa: BLE001 - the snippet is still worth keeping
                    log(f"Couldn't read the full text of {idea.url}: {error}")
                    text = None
                if text and len(text) >= len(idea.text):
                    idea.text, idea.full_text = text.strip(), True
            save(db, idea)
            stats.new += 1
            stats.added.append(idea.id)
            label = f"{idea.direction or 'idea'} {idea.ticker}".strip()
            log(f"New {label} by {idea.author}: {idea.title} ({idea.url})")
    return stats


# ------------------------------------------------------------------ browser


def _on_signin(url: str) -> bool:
    return urlsplit(url).path.startswith(SIGNIN_PATH)


def _signed_in(context) -> bool:
    return any(c.get("name") == "sessionid" and "tradingview.com" in c.get("domain", "")
               for c in context.cookies())


def wait_for_login(context, timeout_s: int = 900, *, sleep: Callable[[float], None] = time.sleep) -> bool:
    """Wait until TradingView has set its session cookie and no open tab is still on the sign-in page.
    False when the window is closed (every tab gone) or after `timeout_s`."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            pages = [p for p in context.pages if not p.is_closed()]
            if not pages:
                return False
            if _signed_in(context) and not any(_on_signin(p.url) for p in pages):
                return True
        except Exception:  # noqa: BLE001 - the browser went away
            return False
        sleep(2)
    return False


@contextmanager
def real_chrome(headless: bool):
    """Your installed Chrome (not a Playwright-launched one) on the reader's own profile, driven over its
    debugging port: the same way the Stocktwits saved-browser sign-in works, so Google accepts the sign-in and
    the reads use the very browser that saved the cookie. Chrome is asked to close itself at the end, which
    writes the cookies to disk."""
    from playwright.sync_api import sync_playwright

    from trade_ideas.stocktwits import stocktwits_browser

    profile = settings.resolve_path(settings.tradingview()["browser_profile"])
    with ExitStack() as stack:
        for attempt in range(3):  # a Chrome that just closed can hold the profile for a few more seconds
            try:
                port = stack.enter_context(stocktwits_browser._chrome(headless, profile=profile, name="TradingView"))
                break
            except stocktwits_browser.BrowserLoginError as error:
                if "closed immediately" not in str(error) or attempt == 2:
                    raise RuntimeError(str(error)) from error
                time.sleep(3)
        playwright = stack.enter_context(sync_playwright())
        browser = playwright.chromium.connect_over_cdp(f"http://127.0.0.1:{port}")
        try:
            yield browser.contexts[0]
        finally:
            try:
                browser.new_browser_cdp_session().send("Browser.close")
            except Exception:  # noqa: BLE001 - already closed
                pass


def _browser_page_loader(page) -> Callable[[str], str]:
    def load(url: str) -> str:
        page.goto(url, wait_until="domcontentloaded", timeout=60000)
        if _on_signin(page.url):
            raise LoginRequired("TradingView asked to sign in: sign in on Settings › Connections › TradingView ideas "
                                "(or `python -m trade_ideas.tradingview.tv_scraper --login`).")
        try:
            page.wait_for_selector("article", timeout=15000)
        except Exception:  # noqa: BLE001 - an empty page (no ideas yet / past the last page)
            pass
        page.wait_for_timeout(800)
        return page.content()
    return load


def _full_text_reader(context) -> Callable[[Idea], str | None]:
    from trade_ideas.x import x_trade_scraper as xs

    reader = context.new_page()
    xs.mask_headless_user_agent(context, reader)

    def read(idea: Idea) -> str | None:
        reader.goto(idea.url, wait_until="domcontentloaded", timeout=45000)
        box = reader.locator("div[class^='description-'], div[class*=' description-']").first
        box.wait_for(timeout=15000)
        return box.inner_text()
    return read


def _start_run(db) -> int:
    cursor = db.execute("INSERT INTO tv_runs (started_at) VALUES (?)", (medallion.utc_now(),))
    db.commit()
    return int(cursor.lastrowid)


def _finish_run(db, run_id: int, stats: RunStats, status: str, error: str | None = None) -> None:
    db.execute("UPDATE tv_runs SET finished_at=?, pages=?, ideas_seen=?, ideas_new=?, status=?, error=? WHERE id=?",
               (medallion.utc_now(), stats.pages, stats.seen, stats.new, status, error, run_id))
    db.commit()


def backfill_days(path: Path, asked: int | None) -> int | None:
    """Days to backfill on this run: `asked` (--days), else `[tradingview] backfill_days` until a backfill that
    deep has finished once; None for a normal read."""
    if asked:
        return asked
    wanted = int(settings.tradingview().get("backfill_days") or 0)
    done = int(session(path)["backfilled_days"] or 0)
    return wanted if wanted > done else None


def set_session(path: Path, **values: Any) -> None:
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        db.executemany("INSERT OR REPLACE INTO tv_session (key, value) VALUES (?, ?)",
                       [(k, None if v is None else str(v)) for k, v in values.items()])
        db.commit()


def session(path: Path) -> dict[str, Any]:
    """What the app knows about the sign-in: `profile` (a saved browser profile exists), `login_at`,
    `checked_at` and `check_ok` (the last --check), `signed_in` (a profile and a sign-in or passing check on
    record) and `expired` (since then a read or a check was sent to the sign-in page)."""
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        stored = dict(db.execute("SELECT key, value FROM tv_session").fetchall())
    last = last_run(path)
    expired = bool(last and last["status"] == "error" and "sign in" in str(last["error"] or "").lower()
                   and (not stored.get("login_at") or last["started_at"] > stored["login_at"]))
    if stored.get("check_ok") == "0" and stored.get("checked_at", "") > (stored.get("login_at") or ""):
        expired = True
    profile = settings.resolve_path(settings.tradingview()["browser_profile"]).is_dir()
    return {"profile": profile, "signed_in": profile and bool(stored.get("login_at") or stored.get("check_ok") == "1"),
            "login_at": stored.get("login_at"), "checked_at": stored.get("checked_at"),
            "backfilled_days": stored.get("backfilled_days"),
            "check_ok": stored.get("check_ok"), "expired": expired}


def last_run(path: Path) -> dict[str, Any] | None:
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        row = db.execute("SELECT started_at, finished_at, pages, ideas_seen, ideas_new, status, error "
                         "FROM tv_runs ORDER BY id DESC LIMIT 1").fetchone()
    names = ("started_at", "finished_at", "pages", "ideas_seen", "ideas_new", "status", "error")
    return dict(zip(names, row)) if row else None


def main(argv: list[str] | None = None) -> int:
    from trade_ideas.x import x_trade_scraper as xs  # same profile lock and log handling as X

    cfg = settings.tradingview()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--login", action="store_true", help="sign in to TradingView in a visible browser")
    parser.add_argument("--check", action="store_true", help="check the saved sign-in (hidden), exit 3 if it's gone")
    parser.add_argument("--max-pages", type=int, default=int(cfg["max_pages"]))
    parser.add_argument("--older", action="store_true", help="keep paging past ideas already stored")
    parser.add_argument("--days", type=int, default=None,
                        help="backfill: page back until every idea on a page is older than this many days "
                             "(default: [tradingview] backfill_days, once; later reads stop at stored ideas)")
    parser.add_argument("--headless", action=argparse.BooleanOptionalAction, default=bool(cfg["headless"]))
    parser.add_argument("--full-text", action=argparse.BooleanOptionalAction, default=bool(cfg["full_text"]),
                        help="open each new idea once to read its whole description")
    parser.add_argument("--log-file", help="append all output to this file (scheduled runs)")
    args = parser.parse_args(argv)
    feed_url = str(cfg["url"])
    if urlsplit(feed_url).hostname not in ("www.tradingview.com", "tradingview.com"):
        parser.error("[tradingview] url must be on tradingview.com")
    with ExitStack() as stack:
        if args.log_file:
            log_path = Path(args.log_file)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            xs._rotate_log(log_path)
            handle = stack.enter_context(log_path.open("a", encoding="utf-8", errors="replace", buffering=1))
            saved = sys.stdout, sys.stderr
            sys.stdout = sys.stderr = handle
            stack.callback(lambda: (setattr(sys, "stdout", saved[0]), setattr(sys, "stderr", saved[1])))
            print(f"\n=== run started {time.strftime('%Y-%m-%d %H:%M:%S')} ===")
        path = settings.database_path()
        try:
            with xs.profile_lock(LOCK_PATH), real_chrome(False if args.login else args.headless) as context:
                page = context.pages[0] if context.pages else context.new_page()
                if not args.login and args.headless:
                    xs.mask_headless_user_agent(context, page)
                if args.login:
                    page.goto(f"{BASE}{SIGNIN_PATH}/?next={urlsplit(feed_url).path}", wait_until="domcontentloaded")
                    print("Sign in to TradingView in the Chrome window; the session is saved when it's detected.")
                    if not wait_for_login(context):
                        print("Sign-in not detected; the browser was closed or timed out.", file=sys.stderr)
                        return 1
                    set_session(path, login_at=medallion.utc_now(), check_ok=1, checked_at=medallion.utc_now())
                    print("Signed in; session saved.")
                    return 0
                if args.check:
                    ok = True
                    try:
                        _browser_page_loader(page)(feed_url)
                    except LoginRequired:
                        ok = False
                    set_session(path, checked_at=medallion.utc_now(), check_ok=int(ok))
                    print("Signed in." if ok else "Not signed in.")
                    return 0 if ok else LOGIN_REQUIRED_EXIT
                days = backfill_days(path, args.days)
                since = None
                if days:
                    since = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat(timespec="seconds")
                    print(f"Backfilling the last {days} days (ideas since {since[:10]}).")
                with closing(medallion.connect(path)) as db:
                    ensure_schema(db)
                    run_id = _start_run(db)
                    stats = RunStats()
                    try:
                        stats = collect(_browser_page_loader(page), feed_url, db,
                                        max_pages=MAX_BACKFILL_PAGES if since else args.max_pages,
                                        stop_at_seen=not args.older, since=since,
                                        full_text=_full_text_reader(context) if args.full_text else None)
                    except BaseException as error:
                        _finish_run(db, run_id, stats, "error", str(error) or type(error).__name__)
                        raise
                    _finish_run(db, run_id, stats, "ok")
                    if since and (stats.reached or stats.pages < MAX_BACKFILL_PAGES):
                        set_session(path, backfilled_days=max(days, int(session(path)["backfilled_days"] or 0)))
                    print(f"Done: {stats.new} new ideas over {stats.pages} pages ({stats.seen} seen).")
        except LoginRequired as error:
            print(f"Error: {error}", file=sys.stderr)
            return LOGIN_REQUIRED_EXIT
        except (sqlite3.Error, OSError, RuntimeError) as error:
            print(f"Error: {error}", file=sys.stderr)
            return 1
        except Exception as error:  # noqa: BLE001 - Playwright errors
            print(f"Error: {type(error).__name__}: {error}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
