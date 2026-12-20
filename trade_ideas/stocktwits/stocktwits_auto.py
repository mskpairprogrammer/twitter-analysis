"""Unattended Stocktwits pipeline: sync new posts -> classify -> review, with no clicks.

Run it by hand or let the Windows scheduled task (Settings > Stocktwits connection) run it:

    python -m trade_ideas.stocktwits.stocktwits_auto [--no-sync] [--no-classify] [--no-review] [--review-days N]

Each step is independent: a failed sync (for example an expired Stocktwits sign-in that the saved
browser session couldn't renew) does not stop classification and review of posts that are already stored. Results go to `logs/stocktwits_auto.log` and `logs/stocktwits_auto_status.json`; the exit
code is non-zero when any step failed so Task Scheduler shows it as "last result".
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable

from trade_ideas.core import medallion
from trade_ideas.core import settings
from trade_ideas.stocktwits import stocktwits_analysis
from trade_ideas.stocktwits import stocktwits_client
from trade_ideas.stocktwits import stocktwits_rankings
from trade_ideas.stocktwits import stocktwits_store
from trade_ideas.stocktwits import stocktwits_web

LOG_PATH = settings.ROOT / "logs" / "stocktwits_auto.log"
STATUS_PATH = settings.ROOT / "logs" / "stocktwits_auto_status.json"
MAX_LOG_BYTES = 2 * 1024 * 1024
STEPS = ("sync", "classify", "review")


def _log(message: str, log_path: Path | None = None) -> None:
    path = log_path or LOG_PATH
    line = f"{datetime.now().isoformat(timespec='seconds')} {message}"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and path.stat().st_size >= MAX_LOG_BYTES:
            path.replace(path.with_name(f"{path.name}.1"))
        with path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
    except OSError:
        pass
    if sys.stdout is not None:  # pythonw has no console
        print(line)


def _wait_until_finished(
    poll: Callable[[], Any], *, timeout_s: float, interval_s: float,
    sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic,
) -> Any:
    deadline = clock() + timeout_s
    while True:
        status = poll()
        if status.state != "running":
            return status
        if clock() >= deadline:
            raise TimeoutError(f"still running after {int(timeout_s)}s")
        sleep(interval_s)


def _run_worker_job(
    start: Callable[[], bool], poll: Callable[[], Any], *, timeout_s: float, interval_s: float,
    sleep: Callable[[float], None],
) -> Any:
    """Start a background worker job (waiting out one already running), then wait for it to finish."""
    if not start():
        # Another job (for example one started from the app) holds the lease: let it finish, then go again.
        _wait_until_finished(poll, timeout_s=timeout_s, interval_s=interval_s, sleep=sleep)
        start()
    return _wait_until_finished(poll, timeout_s=timeout_s, interval_s=interval_s, sleep=sleep)


def run_pipeline(
    path: Path,
    *,
    sync: bool = True,
    classify: bool = True,
    review: bool = True,
    review_days: int | None = None,
    wait_timeout_s: float = 3000.0,
    poll_s: float = 5.0,
    sleep: Callable[[float], None] = time.sleep,
    log: Callable[[str], None] = _log,
) -> dict[str, Any]:
    """Run the enabled steps in order and return `{"steps": {name: {status, detail}}, "ok": bool, ...}`."""
    cfg = settings.stocktwits()
    days = max(int(review_days or cfg.get("auto_review_days", 7)), 1)
    steps: dict[str, dict[str, str]] = {}
    result: dict[str, Any] = {"started_at": medallion.utc_now(), "steps": steps}

    def record(name: str, status: str, detail: str = "") -> None:
        steps[name] = {"status": status, "detail": detail}
        log(f"[{name}] {status}{': ' + detail if detail else ''}")

    with closing(medallion.connect(path)) as db:
        medallion.init_schema(db)
        stocktwits_store.ensure_schema(db)

    if sync:
        try:
            if (not stocktwits_client.is_connected() and not stocktwits_client.can_auto_renew()
                    and not stocktwits_web.enabled()):
                raise stocktwits_client.NotConnectedError(
                    "Stocktwits isn't signed in. Open Settings > Stocktwits connection and click Connect once."
                )
            with closing(medallion.connect(path)) as db:
                synced = stocktwits_store.sync_following(db, direction="new")
            detail = f"{synced.messages_added} new messages, {synced.pages} pages, {synced.prices_saved} prices"
            if synced.warning:
                detail += f" (warning: {synced.warning})"
            record("sync", "ok", detail)
        except stocktwits_client.StocktwitsError as error:
            record("sync", "error", str(error))
        except Exception as error:  # noqa: BLE001 - one failed step must not stop the others
            record("sync", "error", f"{type(error).__name__}: {error}")

    if classify:
        try:
            with closing(medallion.connect(path)) as db:
                pending = stocktwits_store.pending_analysis_count(db)
            if pending == 0:
                record("classify", "skipped", "no unclassified posts")
            else:
                status = _run_worker_job(
                    lambda: stocktwits_analysis.start(path), lambda: stocktwits_analysis.status(path),
                    timeout_s=wait_timeout_s, interval_s=poll_s, sleep=sleep,
                )
                if status.state == "error":
                    record("classify", "error", status.error or "classification worker failed")
                else:
                    record("classify", "ok", f"{status.completed} classified, {status.actionable} actionable")
        except Exception as error:  # noqa: BLE001
            record("classify", "error", f"{type(error).__name__}: {error}")

    if review:
        try:
            today = datetime.now(medallion.market_tz()).date()
            first = (today - timedelta(days=days - 1)).isoformat()
            last = today.isoformat()
            try:
                status = _run_worker_job(
                    lambda: stocktwits_rankings.start(path, first, last),
                    lambda: stocktwits_rankings.status(path, source="stocktwits"),
                    timeout_s=wait_timeout_s, interval_s=poll_s, sleep=sleep,
                )
            except ValueError as error:
                record("review", "skipped", str(error))
            else:
                if status.state == "error":
                    record("review", "error", status.error or "review worker failed")
                else:
                    record("review", "ok", f"{first} → {last}: {status.completed}/{status.total} posts reviewed")
        except Exception as error:  # noqa: BLE001
            record("review", "error", f"{type(error).__name__}: {error}")

    result["finished_at"] = medallion.utc_now()
    result["ok"] = all(step["status"] != "error" for step in steps.values())
    return result


def write_status(result: dict[str, Any], status_path: Path | None = None) -> None:
    path = status_path or STATUS_PATH
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    except OSError:
        pass


def read_status(status_path: Path | None = None) -> dict[str, Any] | None:
    try:
        data = json.loads((status_path or STATUS_PATH).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def run_in_background() -> None:
    """Start the pipeline as a detached process (used by the app's "Run now" button)."""
    flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    subprocess.Popen(
        [sys.executable, "-m", "trade_ideas.stocktwits.stocktwits_auto"],
        cwd=str(settings.ROOT),
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        creationflags=flags, start_new_session=(sys.platform != "win32"),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--no-sync", action="store_true", help="skip pulling new posts from Stocktwits")
    parser.add_argument("--no-classify", action="store_true", help="skip local classification of new posts")
    parser.add_argument("--no-review", action="store_true", help="skip the local review of recent posts")
    parser.add_argument("--review-days", type=int, default=None, help="review the last N days (default from config)")
    args = parser.parse_args(argv)
    path = settings.database_path()
    _log("Stocktwits automatic run started")
    result = run_pipeline(
        path, sync=not args.no_sync, classify=not args.no_classify, review=not args.no_review,
        review_days=args.review_days,
    )
    write_status(result)
    _log(f"Stocktwits automatic run finished ({'ok' if result['ok'] else 'with errors'})")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
