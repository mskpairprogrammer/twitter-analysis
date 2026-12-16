"""Persistent Stocktwits classification jobs run outside the Streamlit process."""

from __future__ import annotations

import subprocess
import sys
import threading
import time
import uuid
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from trade_ideas.core import extractors
from trade_ideas.core import medallion
from trade_ideas.stocktwits import stocktwits_store

_LEASE_SECONDS = 45
_HEARTBEAT_SECONDS = 5


@dataclass(frozen=True)
class AnalysisStatus:
    state: str = "idle"
    completed: int = 0
    total: int = 0
    actionable: int = 0
    failed: int = 0
    error: str | None = None


def status(path: Path) -> AnalysisStatus:
    with closing(medallion.connect(path)) as db:
        row = db.execute(
            "SELECT job_id, status, heartbeat_at, error FROM st_analysis_jobs "
            "ORDER BY started_at DESC LIMIT 1"
        ).fetchone()
        if row is None:
            return AnalysisStatus()
        job_id, state, heartbeat, error = row
        total, completed, actionable, failed = db.execute(
            "SELECT COUNT(*), COALESCE(SUM(status != 'pending'), 0), "
            "COALESCE(SUM(actionable), 0), COALESCE(SUM(status = 'error'), 0) "
            "FROM st_analysis_queue WHERE job_id = ?", (job_id,)
        ).fetchone()
    if state == "running" and heartbeat < time.time() - _LEASE_SECONDS:
        state = "error"
        error = "Worker stopped responding. Retry to resume"
    return AnalysisStatus(state, completed, total, actionable, failed, error)


def start(path: Path) -> bool:
    """Reserve a durable snapshot of pending posts and start a separate worker."""
    path = path.resolve()
    job_id = uuid.uuid4().hex
    now = time.time()
    with closing(medallion.connect(path)) as db:
        stocktwits_store.ensure_schema(db)
        db.execute("BEGIN IMMEDIATE")
        db.execute(
            "UPDATE st_analysis_jobs SET status = 'error', finished_at = ?, "
            "error = 'Worker stopped responding. Retry to resume' "
            "WHERE status = 'running' AND heartbeat_at < ?",
            (now, now - _LEASE_SECONDS),
        )
        if db.execute("SELECT 1 FROM st_analysis_jobs WHERE status = 'running'").fetchone():
            db.commit()
            return False
        db.execute(
            "INSERT INTO st_analysis_jobs (job_id, status, started_at, heartbeat_at) "
            "VALUES (?, 'running', ?, ?)", (job_id, now, now)
        )
        db.execute(
            "INSERT INTO st_analysis_queue (job_id, message_id, status) "
            "SELECT ?, m.message_id, 'pending' FROM st_messages m "
            "LEFT JOIN st_message_analysis a ON a.message_id = m.message_id "
            "WHERE a.message_id IS NULL OR a.status = 'error'", (job_id,)
        )
        db.commit()
    try:
        _spawn(path, job_id)
    except (OSError, RuntimeError, subprocess.SubprocessError) as error:
        _finish(path, job_id, "error", f"Could not start worker: {error}")
        raise RuntimeError(f"Could not start worker: {error}") from error
    return True


# Workers run as `python -m <module>` from the project folder, so package imports resolve.
_PROJECT_DIR = Path(__file__).resolve().parents[2]
_MODULE = "trade_ideas.stocktwits.stocktwits_analysis"


# The launcher only starts the detached worker, so it imports nothing but the standard library: importing
# the worker's module first took 12-30 s when the machine was busy (antivirus scanning every file read),
# which hit the launch timeout and the job failed with "Could not start worker".
_LAUNCHER = (
    "import subprocess, sys\n"
    "flags = getattr(subprocess, 'DETACHED_PROCESS', 0) | getattr(subprocess, 'CREATE_NEW_PROCESS_GROUP', 0)\n"
    "subprocess.Popen([sys.executable, '-m', sys.argv[1], '--worker', sys.argv[2], sys.argv[3]],\n"
    "                 stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,\n"
    "                 creationflags=flags, start_new_session=(sys.platform != 'win32'))\n"
)
_LAUNCH_TIMEOUT_S = 60


def _spawn(path: Path, job_id: str, *, module: str | None = None) -> None:
    # The short-lived launcher exits before returning, so closing the app's process tree
    # does not also terminate the detached worker on Windows.
    try:
        subprocess.run(
            [sys.executable, "-c", _LAUNCHER, module or _MODULE, str(path), job_id],
            cwd=str(_PROJECT_DIR),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            check=True,
            timeout=_LAUNCH_TIMEOUT_S,
        )
    except subprocess.CalledProcessError as error:
        details = error.stderr.decode("utf-8", errors="replace").strip() if error.stderr else str(error)
        raise RuntimeError(details) from error


def _spawn_worker(path: Path, job_id: str, *, module: str | None = None) -> None:
    flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    subprocess.Popen(
        [sys.executable, "-m", module or _MODULE, "--worker", str(path), job_id],
        cwd=str(_PROJECT_DIR),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=flags,
        start_new_session=(sys.platform != "win32"),
    )


def _finish(
    path: Path, job_id: str, state: str, error: str | None = None, *,
    table: Literal["st_analysis_jobs", "st_ranking_jobs", "x_ranking_jobs"] = "st_analysis_jobs",
) -> None:
    with closing(medallion.connect(path)) as db:
        db.execute(
            f"UPDATE {table} SET status = ?, finished_at = ?, error = ? "
            "WHERE job_id = ? AND status = 'running'",
            (state, time.time(), error, job_id),
        )
        db.commit()


def _heartbeat(
    path: Path, job_id: str, stop: threading.Event, lost: threading.Event, errors: list[str],
    table: Literal["st_analysis_jobs", "st_ranking_jobs", "x_ranking_jobs"] = "st_analysis_jobs",
) -> None:
    worker = "Classification" if table == "st_analysis_jobs" else "Review"
    try:
        with closing(medallion.connect(path)) as db:
            while not stop.wait(_HEARTBEAT_SECONDS):
                result = db.execute(
                    f"UPDATE {table} SET heartbeat_at = ? WHERE job_id = ? AND status = 'running'",
                    (time.time(), job_id),
                )
                db.commit()
                if result.rowcount != 1:
                    errors.append(f"{worker} worker lost its lease")
                    lost.set()
                    return
    except Exception as error:
        errors.append(f"{worker} heartbeat failed: {error}")
        lost.set()


def _run(path: Path, job_id: str) -> None:
    stop, lost = threading.Event(), threading.Event()
    heartbeat_errors: list[str] = []
    heartbeat = threading.Thread(target=_heartbeat, args=(path, job_id, stop, lost, heartbeat_errors), daemon=True)
    heartbeat.start()
    try:
        extractor = extractors.build_extractor("ollama", extractors.classify_model("ollama"))
        with closing(medallion.connect(path)) as db:
            pending = db.execute(
                "SELECT m.message_id, m.body, m.sentiment, m.symbols FROM st_analysis_queue q "
                "JOIN st_messages m ON m.message_id = q.message_id "
                "WHERE q.job_id = ? AND q.status = 'pending' ORDER BY q.message_id DESC",
                (job_id,),
            ).fetchall()
            for message_id, body, source_sentiment, symbols in pending:
                try:
                    tip = extractor.extract(stocktwits_store.StocktwitsPost(str(message_id), body))
                except extractors.ExtractionError as error:
                    if not error.per_post:
                        raise
                    result, actionable, message_error = "error", None, str(error)
                    inferred_ticker, inferred_sentiment = None, None
                else:
                    result, actionable, message_error = "classified", int(tip.is_trading_tip), None
                    inferred_ticker, inferred_sentiment = stocktwits_store.inferred_direction(
                        tip, source_sentiment, symbols
                    )
                db.execute("BEGIN IMMEDIATE")
                owner = db.execute(
                    "UPDATE st_analysis_jobs SET heartbeat_at = ? "
                    "WHERE job_id = ? AND status = 'running'", (time.time(), job_id)
                )
                if lost.is_set() or owner.rowcount != 1:
                    db.rollback()
                    raise RuntimeError(heartbeat_errors[0] if heartbeat_errors else "Classification worker lost its lease")
                db.execute(
                    "INSERT OR REPLACE INTO st_message_analysis "
                    "(message_id, status, is_trading_tip, model, error, analyzed_at, inferred_ticker, inferred_sentiment) "
                    "VALUES (?, ?, ?, ?, ?, CURRENT_TIMESTAMP, ?, ?)",
                    (message_id, result, actionable, extractor.label, message_error, inferred_ticker, inferred_sentiment),
                )
                db.execute(
                    "UPDATE st_analysis_queue SET status = ?, actionable = ? WHERE job_id = ? AND message_id = ?",
                    (result, actionable or 0, job_id, message_id),
                )
                db.commit()
        if lost.is_set():
            raise RuntimeError(heartbeat_errors[0])
    except Exception as error:
        _finish(path, job_id, "error", str(error))
    else:
        _finish(path, job_id, "completed")
    finally:
        stop.set()
        heartbeat.join()


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] not in ("--launch", "--worker"):
        raise SystemExit("Usage: python -m trade_ideas.stocktwits.stocktwits_analysis --launch|--worker DATABASE JOB_ID")
    if sys.argv[1] == "--launch":
        _spawn_worker(Path(sys.argv[2]), sys.argv[3])
    else:
        _run(Path(sys.argv[2]), sys.argv[3])
