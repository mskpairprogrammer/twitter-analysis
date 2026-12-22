"""One unattended run of everything, with no clicks:

    Ollama -> X scrape (+ classify) -> Stocktwits sync -> Stocktwits classify
           -> X review -> Stocktwits review -> prices + earnings -> Gemini combined ranking
           -> your liked posts + the "For you" taste model -> alerts

Reviews and the Gemini ranking cover the period chosen in the app's shared date panel (saved in the
database by date_window.py; "Last 3 days" until you pick one). `--review-days N` overrides it.

    python -m trade_ideas.combined.auto_pipeline [--skip STEP ...] [--review-days N] [--force-x] [--force-gemini]

The Windows scheduled task from Settings > Automation repeats every `market_hours_interval_minutes`.
Outside US market hours a run that started within `interval_minutes` of the last one exits at once,
so the pipeline is fast while the market is open and quiet otherwise.
Sign-ins renew themselves: X from the Google session in `x_browser_profile/` (x_login.py) and
Stocktwits from `stocktwits_browser_profile/` (stocktwits_browser.py). Ollama is started if it isn't
running. Every step runs even when an earlier one fails, so stored posts still get reviewed and ranked.
Results go to `logs/pipeline.log` and `logs/pipeline_status.json`; the exit code is non-zero when a
step failed, so Task Scheduler shows it as the last result.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

from trade_ideas.combined import alerts
from trade_ideas.combined import health
from trade_ideas.youtube import yt_client
from trade_ideas.youtube import yt_rerank
from trade_ideas.taste import taste_rerank
from trade_ideas.youtube import yt_store
from trade_ideas.youtube import yt_summary
from trade_ideas.youtube import yt_taste
from trade_ideas.combined import combined_rankings
from trade_ideas.core import date_window
from trade_ideas.core import earnings
from trade_ideas.core import gemini_credits
from trade_ideas.edge import edge_store
from trade_ideas.edge import hold_risk
from trade_ideas.core import extractors
from trade_ideas.edge import idea_tracker
from trade_ideas.taste import likes
from trade_ideas.core import market_data
from trade_ideas.core import medallion
from trade_ideas.core import settings
from trade_ideas.stocktwits import stocktwits_auto
from trade_ideas.stocktwits import stocktwits_rankings
from trade_ideas.edge import setups
from trade_ideas.stocktwits import stocktwits_store
from trade_ideas.taste import taste
from trade_ideas.taste import taste_edge
from trade_ideas.x import x_trade_scraper

PROJECT_DIR = settings.ROOT
LOG_PATH = PROJECT_DIR / "logs" / "pipeline.log"
STATUS_PATH = PROJECT_DIR / "logs" / "pipeline_status.json"
LOCK_PATH = PROJECT_DIR / "logs" / "pipeline.lock"
SCRAPE_LOG = PROJECT_DIR / "logs" / "scrape.log"
STEPS = ("ollama", "x_scrape", "tradingview", "st_sync", "st_classify", "x_review", "st_review", "tv_review",
         "prices", "gemini", "likes", "taste_rerank", "youtube", "yt_rerank", "schwab", "brief", "digest", "style",
         "alerts")
STEP_LABELS = {
    "ollama": "Ollama",
    "x_scrape": "X scrape + classify",
    "tradingview": "TradingView ideas",
    "st_sync": "Stocktwits sync",
    "st_classify": "Stocktwits classify",
    "x_review": "X review",
    "st_review": "Stocktwits review",
    "tv_review": "TradingView review",
    "prices": "Prices + earnings",
    "gemini": "Gemini ranking",
    "likes": "Likes + For you model",
    "taste_rerank": "For you rerank with Gemini",
    "youtube": "YouTube likes + recommendations",
    "yt_rerank": "YouTube rerank with Gemini",
    "schwab": "Schwab gamma + trade import",
    "brief": "Market brief",
    "digest": "Feed summary",
    "style": "Screenshots + style model",
    "alerts": "Alerts",
}
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


market_open = medallion.market_open  # kept here too: the schedule below and its tests use it


def is_due(cfg: dict[str, Any], last: dict[str, Any] | None, now: datetime | None = None) -> bool:
    """Whether a scheduled run should do work now (the task fires at the faster market-hours rate)."""
    now = now or datetime.now(timezone.utc)
    if market_open(now) or not last or not last.get("started_at"):
        return True
    started = datetime.fromisoformat(str(last["started_at"]))
    started = started if started.tzinfo else started.replace(tzinfo=timezone.utc)
    # A little slack so a task firing every 15 min still runs on the hour.
    return now - started >= timedelta(minutes=int(cfg["interval_minutes"])) - timedelta(minutes=2)


class Skipped(Exception):
    """A step had nothing to do (not a failure)."""


def _log(message: str) -> None:
    stocktwits_auto._log(message, LOG_PATH)


# ------------------------------------------------------------------ Ollama


def _ollama_root() -> str | None:
    """`http://host:port` of the configured Ollama server, or None when it isn't on this computer."""
    base = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
    parts = urlsplit(base)
    if (parts.hostname or "").lower() not in ("localhost", "127.0.0.1", "::1"):
        return None
    return f"{parts.scheme}://{parts.netloc}"


def _ollama_up(root: str) -> bool:
    try:
        urllib.request.urlopen(f"{root}/api/tags", timeout=3).close()
        return True
    except OSError:
        return False


def _ollama_executable() -> str | None:
    found = shutil.which("ollama")
    if found:
        return found
    local = os.getenv("LOCALAPPDATA")
    if local:
        candidate = Path(local) / "Programs" / "Ollama" / "ollama.exe"
        if candidate.is_file():
            return str(candidate)
    return None


def ensure_ollama(
    *, start: bool = True, timeout_s: float = 60.0,
    sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic,
) -> str:
    root = _ollama_root()
    if root is None:
        raise Skipped("Ollama is on another computer; not managed here")
    if _ollama_up(root):
        return "already running"
    if not start:
        raise RuntimeError("Ollama isn't running (start_ollama = false)")
    executable = _ollama_executable()
    if executable is None:
        raise RuntimeError("Ollama isn't running and the `ollama` program wasn't found")
    flags = _NO_WINDOW | getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    subprocess.Popen(
        [executable, "serve"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        creationflags=flags, start_new_session=(sys.platform != "win32"),
    )
    deadline = clock() + timeout_s
    while clock() < deadline:
        sleep(1.0)
        if _ollama_up(root):
            return "started"
    raise RuntimeError(f"Started Ollama but it didn't answer within {int(timeout_s)}s")


# ------------------------------------------------------------------ X scrape


X_INTERVAL_SLACK = timedelta(minutes=5)
YOUTUBE_INTERVAL_SLACK = timedelta(minutes=30)


def _last_x_run(path: Path) -> dict[str, Any] | None:
    with closing(medallion.connect(path)) as db:
        medallion.init_schema(db)
        row = db.execute(
            "SELECT started_at, finished_at, posts_captured, tips_found, status, error "
            "FROM runs ORDER BY run_id DESC LIMIT 1"
        ).fetchone()
    if row is None:
        return None
    return dict(zip(("started_at", "finished_at", "posts_captured", "tips_found", "status", "error"), row))


def _scrape_command(cfg: dict[str, Any], *, headless: bool) -> list[str]:
    return [
        sys.executable, "-u", "-m", "trade_ideas.x.x_trade_scraper",
        "--max-posts", str(int(cfg["x_max_posts"])), "--max-scrolls", str(int(cfg["x_max_scrolls"])),
        "--headless" if headless else "--no-headless", "--log-file", str(SCRAPE_LOG),
    ]


def run_x_scrape(
    path: Path, cfg: dict[str, Any], *, force: bool = False,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
    now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
) -> str:
    last = _last_x_run(path)
    gap_key = "x_min_interval_market_minutes" if market_open(now()) else "x_min_interval_minutes"
    min_gap = timedelta(minutes=int(cfg[gap_key]))
    if not force and last and last["status"] == "ok" and last["started_at"]:
        started = datetime.fromisoformat(last["started_at"])
        if started.tzinfo is None:
            started = started.replace(tzinfo=timezone.utc)
        # A few minutes' slack: the scheduled run lands just short of the gap after an hourly or 15-minute
        # cadence, and skipping it would stretch a 2-hour gap to 3 hours.
        if now() - started < min_gap - X_INTERVAL_SLACK:
            raise Skipped(f"last X scrape was under {int(cfg[gap_key])} min ago")

    timeout_s = int(cfg["step_timeout_minutes"]) * 60

    def scrape(headless: bool) -> int:
        result = runner(
            _scrape_command(cfg, headless=headless), cwd=str(PROJECT_DIR), stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=_NO_WINDOW,
            env={**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}, timeout=timeout_s,
        )
        return result.returncode

    try:
        code = scrape(headless=True)
        if code == x_trade_scraper.LOGIN_REQUIRED_EXIT and cfg.get("x_visible_login_retry", True):
            # Google sometimes refuses a hidden browser; one visible try usually gets through.
            code = scrape(headless=False)
    except subprocess.TimeoutExpired as error:
        raise RuntimeError(f"X scrape still running after {int(cfg['step_timeout_minutes'])} min") from error
    if code == x_trade_scraper.LOGIN_REQUIRED_EXIT:
        raise RuntimeError(
            "X login expired and couldn't be renewed automatically. "
            "Run `python -m trade_ideas.x.x_trade_scraper --login` once (sign in with Google). See logs/scrape.log."
        )
    latest = _last_x_run(path) or {}
    if code != 0:
        reason = latest.get("error") if latest.get("status") == "error" else None
        raise RuntimeError(f"X scrape failed (exit {code}): {reason or 'see logs/scrape.log'}")
    return f"{latest.get('posts_captured') or 0} new posts, {latest.get('tips_found') or 0} tips"


def run_tradingview(
    path: Path, *, runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
    now: Callable[[], datetime] = lambda: datetime.now(timezone.utc), force: bool = False,
) -> str:
    """New ideas from the TradingView authors you follow (a separate process, like the X scrape)."""
    from trade_ideas.tradingview import tv_connection, tv_scraper

    cfg = settings.tradingview()
    if not cfg.get("enabled", True):
        raise Skipped("turned off ([tradingview] enabled)")
    if not tv_scraper.session(path)["signed_in"]:
        raise Skipped("not signed in yet: Settings › Connections › TradingView ideas › Sign in")
    last = tv_scraper.last_run(path)
    if not force and last and last["status"] == "ok":
        started = datetime.fromisoformat(last["started_at"].replace("Z", "+00:00"))
        started = started if started.tzinfo else started.replace(tzinfo=timezone.utc)
        gap = timedelta(minutes=int(cfg["min_interval_minutes"]))
        if now() - started < gap - X_INTERVAL_SLACK:
            raise Skipped(f"last TradingView read was under {int(cfg['min_interval_minutes'])} min ago")
    result = tv_connection.read_now(runner, path=path, timeout_s=int(settings.pipeline()["step_timeout_minutes"]) * 60)
    if not result.ok:
        raise RuntimeError(result.message)
    return result.message


# ------------------------------------------------------------------ reviews and Gemini


def run_review(
    path: Path, source: str, first: str, last: str, *, timeout_s: float, poll_s: float,
    sleep: Callable[[float], None],
) -> tuple[str, int]:
    """Review the date range for one source; returns (detail, posts newly scored by Ollama)."""
    try:
        status = stocktwits_auto._run_worker_job(
            lambda: stocktwits_rankings.start(path, first, last, source=source),
            lambda: stocktwits_rankings.status(path, source=source),
            timeout_s=timeout_s, interval_s=poll_s, sleep=sleep,
        )
    except ValueError as error:  # e.g. no actionable posts in the range
        raise Skipped(str(error)) from error
    if status.state == "error":
        raise RuntimeError(status.error or "review worker failed")
    fresh = max(status.completed - status.reused - status.failed, 0)
    detail = f"{first} → {last}: {status.completed}/{status.total} reviewed ({fresh} new"
    detail += f", {status.failed} failed)" if status.failed else ")"
    return detail, fresh


def run_tv_review(path: Path, cfg: dict[str, Any], first: str, *,
                  log: Callable[[str], None] = lambda _m: None) -> tuple[str, int]:
    """Review new TradingView ideas from `first` on with the local reviewer; returns (detail, ideas newly scored)."""
    from trade_ideas.tradingview import tv_rankings

    if tv_rankings.counts(path)["ideas"] == 0:
        raise Skipped("no TradingView ideas yet (read them on the TradingView step or Feed > TradingView)")
    done = tv_rankings.review(path, limit=int(cfg["tv_review_limit"]), since=first, log=log)
    detail = f"{done['reviewed']} new reviewed"
    if done["failed"]:
        detail += f", {done['failed']} failed"
    if done["left"]:
        detail += f", {done['left']} left for the next run"
    return detail, done["reviewed"]


def run_gemini(path: Path, cfg: dict[str, Any], first: str, last: str, *, fresh: int, force: bool = False) -> str:
    missing = extractors.missing_key("gemini")
    if missing:
        raise Skipped(f"set {missing} in .env to enable the Gemini ranking")
    previous = combined_rankings.latest(path)
    same_window = (previous.x_start_date, previous.x_end_date, previous.st_start_date, previous.st_end_date) == (
        first, last, first, last,
    )
    if not force and fresh == 0 and previous.status == "completed" and same_window and not previous.tickers:
        raise Skipped("no newly reviewed posts since the last ranking")
    try:
        with combined_rankings.ranking_lock(path, on_wait=lambda: _log("Waiting for a ranking started in the app…")):
            combined_rankings.consolidate(
                path,
                x_limit=int(cfg["gemini_x_limit"]), st_limit=int(cfg["gemini_st_limit"]),
                combined_limit=int(cfg["gemini_combined_limit"]),
                tv_limit=int(cfg["gemini_tv_limit"]),
                x_start=first, x_end=last, st_start=first, st_end=last,
            )
    except ValueError as error:  # no reviewed ideas in the window
        raise Skipped(str(error)) from error
    current = combined_rankings.latest(path)
    detail = f"{first} → {last}: ranked from {current.x_count} X + {current.st_count} Stocktwits"
    detail += f" + {current.tv_count} TradingView ideas" if current.tv_count else " ideas"
    return detail


def run_prices(path: Path, first: str, last: str) -> str:
    """Daily bars for every candidate idea, 5-minute bars for recent tracked ideas, and earnings dates."""
    edge = settings.edge()
    pool = int(edge["candidate_pool"])
    from trade_ideas.edge import regime  # index, VIX and 10-year yield for the market state

    symbols: set[str] = {str(edge["benchmark"]).upper(), "SPY", "QQQ", *regime.symbols()}
    for source in ("x", "stocktwits"):
        for idea in stocktwits_rankings.top_ideas(path, source=source, limit=pool, start_date=first, end_date=last):
            if (symbol := setups.normalize_symbol(idea.get("ticker"))):
                symbols.add(symbol)
    from trade_ideas.tradingview import tv_rankings

    for idea in tv_rankings.top_ideas(path, limit=pool, start_date=first, end_date=last):
        if (symbol := setups.normalize_symbol(idea.get("ticker"))):
            symbols.add(symbol)
    journal = edge_store.journal(path)
    symbols |= set(journal["ticker"].dropna()) if not journal.empty else set()
    tracked = set(idea_tracker.tracked_symbols(path))
    daily = market_data.refresh(path, sorted(symbols | tracked))
    # Intraday bars only matter for honest entries on recent ideas: the latest ranking's pool + journal.
    # ... plus the stocks the wall bounce alert watches (today's ideas, your favorites, [wall_bounce] symbols).
    from trade_ideas.edge import wall_bounce

    try:
        watched = set(wall_bounce.universe(path)) if wall_bounce.config()["alert"] else set()
    except Exception:  # noqa: BLE001 - extra symbols only
        watched = set()
    intraday = market_data.refresh_intraday(
        path, sorted((tracked & symbols) | {"SPY"} | set(journal.get("ticker", [])) | watched))
    calendar = earnings.refresh(path, days=hold_risk.earnings_window_days())
    past = backfill_earnings(path)
    from trade_ideas.core import catalysts  # lock-up expiries and S&P 500 changes for the Setups page

    others = catalysts.refresh(path, days=hold_risk.hold_calendar_days())
    from trade_ideas.core import short_interest  # Setups "short interest" column, twice-monthly data
    from trade_ideas.edge import style_model

    try:
        shorts = short_interest.refresh(path, sorted((symbols | tracked) - set(style_model.NOT_STOCKS)))
    except Exception as error:  # noqa: BLE001 - an extra column never fails the prices step
        shorts = {"fetched": 0, "failed": {"all": str(error)}}
    failed = len(daily["failed"]) + len(intraday["failed"])
    detail = (f"{daily['fetched']} daily + {intraday['fetched']} intraday downloads, "
              f"{daily['skipped']} up to date, {calendar['fetched']} earnings days")
    if past["fetched"] or past["failed"]:
        detail += f", {past['fetched']} past earnings days ({past['missing']} still to fetch)"
    if others["fetched"] or others["failed"]:
        detail += f", {others['fetched']} catalyst lists" + (f" ({len(others['failed'])} failed)" if others["failed"] else "")
    if shorts["fetched"]:
        detail += f", {shorts['fetched']} short-interest reports"
    if failed:
        detail += f", {failed} failed"
    if daily["fetched"] == 0 and daily["failed"] and len(daily["failed"]) >= len(symbols | tracked):
        raise RuntimeError(f"no prices could be downloaded ({next(iter(daily['failed'].values()))})")
    return detail


def backfill_earnings(path: Path, today: date | None = None, *, fetch: Callable[..., Any] | None = None) -> dict[str, Any]:
    """Save past earnings-calendar days so backtests can mark holds that crossed a report.

    A few dozen free Nasdaq requests per run until `[safety] earnings_backfill_days` is filled, then none."""
    cfg = settings.safety()
    days, per_run = int(cfg["earnings_backfill_days"]), int(cfg["earnings_backfill_per_run"])
    if days <= 0 or per_run <= 0:
        return {"fetched": 0, "failed": {}, "missing": 0}
    today = today or date.today()
    kwargs = {"fetch": fetch} if fetch is not None else {}
    try:
        return earnings.backfill(path, today - timedelta(days=days), today - timedelta(days=1), max_days=per_run, **kwargs)
    except Exception as error:  # noqa: BLE001 - the backfill must never fail the prices step
        return {"fetched": 0, "failed": {"backfill": str(error)}, "missing": 0}


def _likes_due(path: Path, source: str, interval_minutes: int, now: datetime) -> bool:
    with closing(medallion.connect(path)) as db:
        likes.ensure_schema(db)
        last = likes.last_collection(db, source)
    if not last or last["status"] != "ok":
        return True
    return now - datetime.fromisoformat(last["at"]) >= timedelta(minutes=interval_minutes)


def run_likes(
    path: Path, cfg: dict[str, Any], *,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
    now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    train: Callable[[Path], dict[str, Any]] = taste.train,
    edge_check: Callable[[Path], dict[str, Any]] = lambda p: taste_edge.evaluate(p, fetch_prices=True),
) -> str:
    """Collect new likes (at most every `[taste] collect_interval_minutes`) and retrain when they changed.

    Stocktwits is read in this process (plain HTTP); X runs `likes.py --source x --headless` in its own
    process, like the X scrape, so a stuck browser can be timed out."""
    taste_cfg = settings.taste()
    moment = now()
    interval = int(taste_cfg["collect_interval_minutes"])
    notes, failures = [], []
    if _likes_due(path, "stocktwits", interval, moment):
        result = likes.collect(path, ["stocktwits"], log=lambda _m: None)["stocktwits"]
        if result["status"] == "ok":
            notes.append(f"Stocktwits +{result['new']}")
        else:
            failures.append(f"Stocktwits likes: {result['detail']}")
    if _likes_due(path, "x", interval, moment):
        try:
            code = runner(
                [sys.executable, "-u", "-m", "trade_ideas.taste.likes", "--source", "x", "--headless"],
                cwd=str(PROJECT_DIR), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                creationflags=_NO_WINDOW, env={**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"},
                timeout=int(cfg["step_timeout_minutes"]) * 60,
            ).returncode
        except subprocess.TimeoutExpired:
            code = None
        with closing(medallion.connect(path)) as db:
            likes.ensure_schema(db)
            last = likes.last_collection(db, "x") or {}
        if code == 0 and last.get("status") == "ok":
            notes.append(f"X +{last.get('new_posts', 0)}")
        else:
            failures.append(f"X likes: {last.get('detail') or ('timed out' if code is None else f'exit {code}')}")
    try:
        if pulled := taste.ensure_embed_model():
            notes.append(pulled)
    except (OSError, RuntimeError, ValueError) as error:  # Ollama down: train on words alone
        notes.append(f"embedding model not downloaded ({error})")
    try:
        described = taste.describe_images(path)
        if described.startswith("described"):
            notes.append(described)
    except (OSError, RuntimeError, ValueError) as error:  # Ollama down: images wait for the next run
        notes.append(f"images not described ({error})")
    if taste.needs_training(path, now=moment):
        try:
            metrics = train(path)
            top_k, _, lift = taste.top_summary(metrics)
            notes.append(f"model retrained on {metrics['positives']} likes"
                         + (f", top-{top_k} {lift:.1f}x better than chance" if lift else ""))
        except ValueError as reason:
            notes.append(f"not trained: {reason}")
    stored = taste_edge.result(path)
    stale = stored is None or moment - datetime.fromisoformat(stored["computed_at"]) > timedelta(hours=24)
    if (stale or any(note.startswith("model retrained") for note in notes)) and taste.load_metrics(path):
        try:
            checked = edge_check(path)
            notes.append("taste " + ("beats random: now breaks ties" if checked["passes"] else "not proven to make money"))
        except Exception as error:  # noqa: BLE001 - the money test is a report; never fail the step on it
            notes.append(f"money test failed ({type(error).__name__}: {error})")
    if failures:
        raise RuntimeError("; ".join(failures + notes))
    if not notes:
        raise Skipped(f"likes were collected under {interval} min ago and the model is current")
    return ", ".join(notes)


BRIEF_SLACK_MINUTES = 5  # a run a few minutes early still writes the brief, so an hourly brief isn't skipped to 2h


def in_window(moment: datetime, window: list[str] | tuple[str, ...], tz: str) -> bool:
    """Whether `moment` falls in a ["HH:MM", "HH:MM"] local-time window (it may cross midnight); empty means always."""
    if not window:
        return True
    start, end = (tuple(int(part) for part in str(t).split(":")) for t in window)
    local = moment.astimezone(ZoneInfo(tz))
    now = (local.hour, local.minute)
    return start <= now < end if start <= end else now >= start or now < end


def run_youtube(
    path: Path, *,
    now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    sync: Callable[..., dict[str, Any]] = yt_store.sync,
    train: Callable[[Path], dict[str, Any]] = yt_taste.train,
    summarize: Callable[[Path], str] = yt_summary.run,
) -> str:
    """Sync YouTube likes and subscription uploads (at most every `[youtube] sync_interval_minutes`), retrain,
    then summarize the new picks and alert when channels agree on a direction."""
    cfg = settings.youtube()
    if not cfg["enabled"]:
        raise Skipped("YouTube is turned off in config.toml")
    if not yt_client.signed_in():
        raise Skipped("not signed in to YouTube (Combined > YouTube for you)")
    moment = now()
    window = cfg.get("sync_window") or []
    if not in_window(moment, window, settings.display_timezone()):
        raise Skipped(f"syncs only between {window[0]} and {window[1]} (Sync now works any time)")
    with closing(medallion.connect(path)) as db:
        last = yt_store.last_sync(db)
    # The sync is stamped when it finishes and the pipeline runs on the hour, so allow some slack: without it
    # a 4-hour interval would come round only every 5 hours.
    if last and last["status"] == "ok" and moment - datetime.fromisoformat(last["at"]) < timedelta(
            minutes=int(cfg["sync_interval_minutes"])) - YOUTUBE_INTERVAL_SLACK:
        raise Skipped(f"synced under {cfg['sync_interval_minutes']} min ago")
    try:
        result = sync(path)
    except yt_store.SyncBusy as busy:
        raise Skipped(str(busy)) from busy
    notes = [f"{result['new_likes']} new likes, {result['new_uploads']} new uploads"]
    if yt_taste.needs_training(path, now=moment):
        try:
            metrics = train(path)
            notes.append(f"model retrained on {metrics['positives']} liked videos")
        except ValueError as reason:
            notes.append(f"not trained: {reason}")
    try:
        notes += [note for note in [summarize(path)] if note]
    except Exception as error:  # noqa: BLE001 - summaries are extra: a failure must not fail the sync step
        notes.append(f"summaries failed ({type(error).__name__}: {error})"[:200])
    return ", ".join(notes + ([yt_store.summarize(result["problems"])] if result["problems"] else []))


def run_yt_rerank(path: Path, *, rerank: Callable[..., dict[str, Any]] = yt_rerank.rerank) -> str:
    """Stage-2 Gemini rerank of the current YouTube picks, every run (not only after a sync). Scores are cached per
    video, so a run sends Gemini only uploads it hasn't scored yet, and skips when there are none."""
    cfg = settings.youtube()
    if not cfg["enabled"]:
        raise Skipped("YouTube is turned off in config.toml")
    if not cfg.get("rerank", True):
        raise Skipped("turned off ([youtube] rerank)")
    if (missing := extractors.missing_key("gemini")):
        raise Skipped(f"needs {missing} in .env")
    if yt_taste.load_metrics(path) is None:
        raise Skipped("no YouTube model yet (sync first)")
    counts = rerank(path)
    if not counts["scored"]:
        raise Skipped(f"no new picks to rerank ({counts['cached']} already scored)")
    return (f"{counts['scored']} reranked with {counts['model']}"
            + (f", {counts['filtered']} demoted" if counts["filtered"] else "")
            + (f", {counts['cached']} already scored" if counts["cached"] else ""))


def run_taste_rerank(path: Path, *, rerank: Callable[..., dict[str, Any]] = taste_rerank.rerank) -> str:
    """Stage-2 Gemini rerank of the current For you picks, every run, like the YouTube one: scores are cached per
    post, so a run sends Gemini only posts it hasn't scored yet, and skips when there are none."""
    if not settings.taste().get("rerank", True):
        raise Skipped("turned off ([taste] rerank)")
    if (missing := extractors.missing_key("gemini")):
        raise Skipped(f"needs {missing} in .env")
    if taste.load_metrics(path) is None:
        raise Skipped("no For you model yet (collect likes first)")
    counts = rerank(path)
    if not counts["scored"]:
        raise Skipped(f"no new picks to rerank ({counts['cached']} already scored)")
    return (f"{counts['scored']} reranked with {counts['model']}"
            + (f", {counts['filtered']} demoted" if counts["filtered"] else "")
            + (f", {counts['cached']} already scored" if counts["cached"] else ""))


def run_schwab(path: Path, *, now: datetime | None = None) -> str:
    """Take today's gamma snapshot (once per trading day) and import new Schwab fills into the Trade journal.

    The snapshot also covers the top consolidated ideas (`[schwab] vol_idea_symbols`), so Setups can show
    their implied volatility, expected move and earnings move."""
    from trade_ideas.core import schwab_client
    from trade_ideas.edge import flow_journal, gamma, option_ideas, schwab_import, vol

    cfg = settings.schwab()
    if not cfg["enabled"]:
        raise Skipped("Schwab is turned off ([schwab] enabled)")
    state = schwab_client.status()
    why = ("Schwab isn't set up (SCHWAB_APP_KEY / SCHWAB_APP_SECRET in .env)" if not state["configured"] else
           "Schwab sign-in expired: sign in again on Edge > Journal (Real trades)" if not state["signed_in"] else None)
    if why:
        return _options_from_ibkr(path, cfg, why, now=now)
    notes = []
    try:
        from trade_ideas.edge import book_flow

        started = book_flow.ensure_running(path, now=now)
        if started:
            notes.append(started)
    except Exception as error:  # noqa: BLE001 - gamma and the import still run
        notes.append(f"book flow stream failed to start ({error})")
    journal = flow_journal.trades(path)
    open_tickers = journal.loc[journal["status"] == "open", "ticker"].tolist() if not journal.empty else []
    core = list(dict.fromkeys(s.upper() for s in [*cfg["gex_symbols"], *open_tickers, *_style_core(path)] if s))
    ideas = [s for s in vol.idea_symbols(path, int(cfg.get("vol_idea_symbols", 0) or 0)) if s not in core]
    levels = gamma.snapshot(path, [*core, *ideas], now=now)
    saved = [f"{s} {v['regime']} (flip {v['flip']})" for s, v in levels.items()
             if isinstance(v, dict) and s in core]
    failed = [f"{s}: {v}" for s, v in levels.items() if isinstance(v, str) and s in core]
    notes.append(("gamma " + ", ".join(saved)) if saved else "gamma already taken today")
    if failed:
        notes.append("gamma failed for " + "; ".join(failed))
    if ideas:
        done = sum(1 for s in ideas if isinstance(levels.get(s), dict))
        missed = sum(1 for s in ideas if isinstance(levels.get(s), str))
        if done or missed:
            notes.append(f"options data for {done} idea tickers" + (f" ({missed} without a chain)" if missed else ""))
    oc = option_ideas.config()
    notes.append(_option_ideas(path, core, lambda sym: schwab_client.option_chain(
        sym, strike_count=int(cfg["gex_strikes"]), days=int(oc["dte_max"])), "schwab", now=now))
    counts = schwab_import.run(path, now=now)
    notes.append(f"trades: {counts['added']} added, {counts['matched']} matched, {counts['closed']} closed")
    return ", ".join(notes)


def _option_ideas(path: Path, core: list[str], fetch: Callable[[str], dict[str, Any]], source: str, *,
                  now: datetime | None = None) -> str:
    """Short-put / bear-call-spread ideas for your core names and today's style matches (never fails the step)."""
    from trade_ideas.edge import option_ideas

    if not option_ideas.config()["enabled"]:
        return "option ideas off"
    symbols = list(core)
    try:
        from trade_ideas.pages.edge import setups_page

        matches = setups_page.style_matches(path)
        symbols = [*(matches["symbol"].tolist() if not matches.empty else []), *symbols]
    except Exception:  # noqa: BLE001 - core names still get ideas
        pass
    try:
        done = option_ideas.refresh(path, symbols, fetch, source=source, now=now)
    except Exception as error:  # noqa: BLE001
        return f"option ideas failed ({type(error).__name__})"
    made = sum(1 for v in done.values() if v.endswith("ideas") and not v.startswith("0"))
    return f"option ideas for {made} of {len(done)} tickers"


def _style_core(path: Path) -> list[str]:
    """Your most-screenshotted stocks ([style] core_symbols), so their option levels are always ready."""
    try:
        from trade_ideas.edge import style_model

        return style_model.favorites(path, int(settings.style().get("core_symbols", 0) or 0))
    except Exception:  # noqa: BLE001 - extra symbols only
        return []


def _options_from_ibkr(path: Path, cfg: dict[str, Any], why: str, *, now: datetime | None = None) -> str:
    """Without Schwab: the same option data (gamma levels, IV, expected move) from Interactive Brokers when TWS
    / IB Gateway is running. No trade import: that needs Schwab."""
    from trade_ideas.core import ibkr_client
    from trade_ideas.edge import flow_journal, gamma, vol

    reach = ibkr_client.status()
    if not reach["reachable"]:
        raise Skipped(f"{why}; IBKR not available either ({reach['error']})"[:300])
    journal = flow_journal.trades(path)
    open_tickers = journal.loc[journal["status"] == "open", "ticker"].tolist() if not journal.empty else []
    core = list(dict.fromkeys(s.upper() for s in [*cfg["gex_symbols"], *open_tickers, *_style_core(path)] if s))
    ideas = [s for s in vol.idea_symbols(path, int(cfg.get("vol_idea_symbols", 0) or 0)) if s not in core]
    fetch = ibkr_client.chain_fetcher(days=int(cfg["gex_days"]))
    try:
        levels = gamma.snapshot(path, [*core, *ideas], chain=fetch, now=now)
    finally:
        fetch.close()
    from trade_ideas.edge import option_ideas

    oc = option_ideas.config()
    wide = ibkr_client.chain_fetcher(days=int(oc["dte_max"]), min_days=int(oc["dte_min"]))
    try:
        idea_note = _option_ideas(path, core, wide, "ibkr", now=now)
    finally:
        wide.close()
    done = [s for s, v in levels.items() if isinstance(v, dict)]
    failed = [f"{s}: {v}" for s, v in levels.items() if isinstance(v, str)]
    note = f"options data from IBKR for {len(done)} tickers" if done else "options data already taken today"
    return (note + (f"; failed for {'; '.join(failed[:3])}" if failed else "") + f", {idea_note}"
            + f" ({why.split(':')[0]})")


def run_brief(path: Path, *, now: datetime | None = None, make: Callable[..., dict[str, Any]] | None = None) -> str:
    """Write a fresh Market brief when one is due (hourly while the market is open, less often otherwise)."""
    from trade_ideas.combined import market_brief

    if not settings.brief()["enabled"]:
        raise Skipped("market briefs are turned off ([brief] enabled)")
    moment = now or datetime.now(timezone.utc)
    wait = market_brief.minutes_until_due(path, market_open=market_open(moment), now=moment)
    if wait > BRIEF_SLACK_MINUTES:
        raise Skipped(f"next brief in {wait:.0f} min")
    brief = (make or market_brief.make)(path, trigger="auto")
    ideas = (brief or {}).get("brief", {}).get("ideas", [])
    notes = (brief or {}).get("snapshot", {}).get("notes", [])
    return f"{len(ideas)} ideas: " + ", ".join(f"{i['symbol']} {i['stance']}" for i in ideas) + (
        f" ({notes[0]})" if notes else "")


def run_digest(path: Path, *, now: datetime | None = None, make: Callable[..., dict[str, Any]] | None = None) -> str:
    """Summarize what your X and Stocktwits follows posted, when one is due; no Gemini call if no new posts."""
    from trade_ideas.combined import feed_digest

    if not settings.digest()["enabled"]:
        raise Skipped("feed summaries are turned off ([digest] enabled)")
    moment = now or datetime.now(timezone.utc)
    wait = feed_digest.minutes_until_due(path, market_open=market_open(moment), now=moment)
    if wait > BRIEF_SLACK_MINUTES:
        raise Skipped(f"next feed summary in {wait:.0f} min")
    made = (make or feed_digest.make)(path, trigger="auto")
    if made.get("reused"):
        return "no new posts since the last summary (no Gemini call)"
    groups = (made.get("digest") or {}).get("groups", [])
    posts = int(made.get("x_posts") or 0) + int(made.get("st_posts") or 0) + int(made.get("tv_posts") or 0)
    return (f"{posts} posts, {len(groups)} groups: " + ", ".join("/".join(g["tickers"]) for g in groups))[:300]


def run_style(path: Path) -> str:
    """New screenshots read and the style model retrained (before the alerts, so style alerts use it)."""
    from trade_ideas.edge import style_model

    if not settings.style()["enabled"]:
        raise Skipped("the style model is off ([style] enabled)")
    if style_model.saved_folder(path) is None:
        raise Skipped("no screenshot folder set (Journal > Real trades > Your screenshots)")
    if not style_model.due(path):
        raise Skipped("no new screenshots, and the model is recent")
    return style_model.refresh(path)


def run_alerts(path: Path) -> str:
    if not settings.alerts()["enabled"]:
        raise Skipped("alerts are turned off ([alerts] enabled)")
    sent = alerts.send(path)
    note = f"{len(sent)} new alert{'s' if len(sent) != 1 else ''}" + (f": {sent[0]}" if sent else "")
    try:
        agreed = alerts.send_confluence(path)
    except Exception as error:  # noqa: BLE001 - confluence alerts are extra: they must not fail the idea alerts
        return note + f", confluence alerts failed ({type(error).__name__}: {error})"[:200]
    note += f", {len(agreed)} confluence alert{'s' if len(agreed) != 1 else ''}: {agreed[0]}" if agreed else ""
    try:
        trades = alerts.send_trades(path)
    except Exception as error:  # noqa: BLE001 - trade alerts are extra: they must not fail the others
        note += f", trade alerts failed ({type(error).__name__}: {error})"[:200]
    else:
        note += f", {len(trades)} trade alert{'s' if len(trades) != 1 else ''}: {trades[0]}" if trades else ""
    try:
        walls = alerts.send_wall(path)
    except Exception as error:  # noqa: BLE001 - wall bounce alerts are extra: they must not fail the others
        note += f", wall bounce alerts failed ({type(error).__name__}: {error})"[:200]
    else:
        note += f", {len(walls)} wall bounce alert{'s' if len(walls) != 1 else ''}: {walls[0]}" if walls else ""
    try:
        styled = alerts.send_style(path)
    except Exception as error:  # noqa: BLE001 - style alerts are extra: they must not fail the others
        return note + f", style alerts failed ({type(error).__name__}: {error})"[:200]
    return note + (f", {len(styled)} style alert{'s' if len(styled) != 1 else ''}: {styled[0]}" if styled else "")


# ------------------------------------------------------------------ the pipeline


def run_pipeline(
    path: Path,
    *,
    skip: tuple[str, ...] = (),
    review_days: int | None = None,
    force_x: bool = False,
    force_gemini: bool = False,
    poll_s: float = 5.0,
    sleep: Callable[[float], None] = time.sleep,
    log: Callable[[str], None] = _log,
) -> dict[str, Any]:
    cfg = settings.pipeline()
    today = datetime.now(medallion.market_tz()).date()
    if review_days:
        days = max(int(review_days), 1)
        first, last = (today - timedelta(days=days - 1)).isoformat(), today.isoformat()
        window_label = f"Last {days} days ({first} → {last})"
    else:
        first, last, window_label = date_window.saved_window(path, today)
    timeout_s = int(cfg["step_timeout_minutes"]) * 60
    steps: dict[str, dict[str, str]] = {}
    result: dict[str, Any] = {
        "started_at": medallion.utc_now(), "window": [first, last], "window_label": window_label, "steps": steps,
    }
    log(f"Window: {window_label}")

    def record(name: str, status: str, detail: str = "") -> None:
        steps[name] = {"status": status, "detail": detail}
        log(f"[{name}] {status}{': ' + detail if detail else ''}")
        gemini_credits.note(path, name, status, detail)  # the Market brief warns when Gemini's credits ran out

    def attempt(name: str, action: Callable[[], str]) -> None:
        if name in skip:
            record(name, "skipped", "turned off for this run")
            return
        try:
            record(name, "ok", action())
        except Skipped as reason:
            record(name, "skipped", str(reason))
        except Exception as error:  # noqa: BLE001 - one failed step must not stop the others
            record(name, "error", str(error) or type(error).__name__)

    with closing(medallion.connect(path)) as db:
        medallion.init_schema(db)
        stocktwits_store.ensure_schema(db)
        combined_rankings.ensure_schema(db)

    attempt("ollama", lambda: ensure_ollama(start=bool(cfg["start_ollama"]), sleep=sleep))
    attempt("x_scrape", lambda: run_x_scrape(path, cfg, force=force_x))
    attempt("tradingview", lambda: run_tradingview(path))

    stocktwits_steps = {"sync": "st_sync", "classify": "st_classify"}
    if {"st_sync", "st_classify"} <= set(skip):
        record("st_sync", "skipped", "turned off for this run")
        record("st_classify", "skipped", "turned off for this run")
    else:
        try:
            st_result = stocktwits_auto.run_pipeline(
                path, sync="st_sync" not in skip, classify="st_classify" not in skip, review=False,
                wait_timeout_s=timeout_s, poll_s=poll_s, sleep=sleep, log=lambda _message: None,
            )
            for name, step in st_result["steps"].items():
                record(stocktwits_steps[name], step["status"], step.get("detail", ""))
            for name in ("st_sync", "st_classify"):
                if name in skip:
                    record(name, "skipped", "turned off for this run")
        except Exception as error:  # noqa: BLE001
            record("st_sync", "error", f"{type(error).__name__}: {error}")

    fresh = 0

    def review(source: str) -> str:
        nonlocal fresh
        detail, new = run_review(path, source, first, last, timeout_s=timeout_s, poll_s=poll_s, sleep=sleep)
        fresh += new
        return detail

    attempt("x_review", lambda: review("x"))
    attempt("st_review", lambda: review("stocktwits"))

    def tv_review() -> str:
        nonlocal fresh
        detail, new = run_tv_review(path, cfg, first)
        fresh += new
        return detail

    attempt("tv_review", tv_review)
    attempt("prices", lambda: run_prices(path, first, last))
    attempt("gemini", lambda: run_gemini(path, cfg, first, last, fresh=fresh, force=force_gemini))
    attempt("likes", lambda: run_likes(path, cfg))
    attempt("taste_rerank", lambda: run_taste_rerank(path))
    attempt("youtube", lambda: run_youtube(path))
    attempt("yt_rerank", lambda: run_yt_rerank(path))
    attempt("schwab", lambda: run_schwab(path))
    attempt("brief", lambda: run_brief(path))
    attempt("digest", lambda: run_digest(path))
    attempt("style", lambda: run_style(path))
    attempt("alerts", lambda: run_alerts(path))

    result["finished_at"] = medallion.utc_now()
    result["ok"] = all(step["status"] != "error" for step in steps.values())
    return result


def write_status(result: dict[str, Any], status_path: Path | None = None) -> None:
    stocktwits_auto.write_status(result, status_path or STATUS_PATH)


def read_status(status_path: Path | None = None) -> dict[str, Any] | None:
    return stocktwits_auto.read_status(status_path or STATUS_PATH)


def run_in_background() -> None:
    """Start one pipeline run as a detached process (the app's "Run now" button)."""
    flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    subprocess.Popen(
        [sys.executable, "-m", "trade_ideas.combined.auto_pipeline"],
        cwd=str(PROJECT_DIR), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        creationflags=flags, start_new_session=(sys.platform != "win32"),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--skip", nargs="*", default=[], choices=STEPS, metavar="STEP",
                        help=f"steps to leave out: {', '.join(STEPS)}")
    parser.add_argument("--review-days", type=int, default=None, help="review the last N days instead of the app's date panel choice")
    parser.add_argument("--force-x", action="store_true", help="scrape X even if it ran recently")
    parser.add_argument("--force-gemini", action="store_true", help="re-rank with Gemini even if nothing is new")
    parser.add_argument("--scheduled", action="store_true",
                        help="started by the scheduled task: outside market hours, skip if a run was recent")
    args = parser.parse_args(argv)
    if args.scheduled and not is_due(settings.pipeline(), read_status()):
        return 0
    try:
        lock = x_trade_scraper.profile_lock(LOCK_PATH)
        lock.__enter__()
    except RuntimeError:
        _log("Another pipeline run is still going; this one stops.")
        return 0
    try:
        _log("Pipeline run started")
        result = run_pipeline(
            settings.database_path(), skip=tuple(args.skip), review_days=args.review_days,
            force_x=args.force_x, force_gemini=args.force_gemini,
        )
        write_status(result)
        _log(f"Pipeline run finished ({'ok' if result['ok'] else 'with errors'})")
        try:  # tell you what broke or recovered since the last run
            health.check_and_notify(settings.database_path(), result, log=_log)
        except Exception as error:  # noqa: BLE001 - a notification problem must never fail the run
            _log(f"Health check failed: {type(error).__name__}: {error}")
        return 0 if result["ok"] else 1
    finally:
        lock.__exit__(None, None, None)


if __name__ == "__main__":
    raise SystemExit(main())
