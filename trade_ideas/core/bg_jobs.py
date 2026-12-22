"""Background jobs for the app's long buttons, so a page can be left, rerun or closed while they work.

A page calls ``start(path, name, args)``; a detached ``python -m trade_ideas.core.bg_jobs --worker DB NAME:JOB``
runs the job named in ``JOBS`` and keeps a small JSON status file beside the database (progress lines, a
heartbeat, then the outcome), which ``status`` reads. One job of each name runs at a time.

A job is ``fn(path, args, log) -> (kind, message)`` where kind is success / info / warning / error;
an exception it raises is reported as an error.
"""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator

HEARTBEAT_S = 10
STALE_S = 120  # no heartbeat for this long: the worker died (PC asleep, killed)
CLAIM_STALE_S = 30  # a start's claim file older than this was left by a start that crashed
MODULE = "trade_ideas.core.bg_jobs"

# name -> "module:function"; imported only in the worker, so the app never loads the jobs' heavy modules.
JOBS: dict[str, str] = {
    "youtube_sync": "trade_ideas.youtube.yt_worker:job",
    "taste_likes": "trade_ideas.taste.taste_jobs:collect_likes",
    "taste_edge": "trade_ideas.taste.taste_jobs:test_taste",
    "market_brief": "trade_ideas.combined.market_brief:job",
    "feed_digest": "trade_ideas.combined.feed_digest:job",
    "attention_trends": "trade_ideas.stocktwits.attention_trends:job",
    "consolidate": "trade_ideas.combined.combined_rankings:job",
    "youtube_rerank": "trade_ideas.youtube.yt_rerank:job",
    "taste_rerank": "trade_ideas.taste.taste_rerank:job",
    "youtube_judge": "trade_ideas.youtube.yt_judge:job",
    "youtube_people": "trade_ideas.youtube.yt_people:job",
    "youtube_speakers": "trade_ideas.youtube.yt_speakers:job",
    "youtube_summary": "trade_ideas.youtube.yt_summary:job",
    "refresh_all": "trade_ideas.combined.refresh_all:job",
    "style_refresh": "trade_ideas.edge.style_model:job",
    "book_flow": "trade_ideas.edge.book_flow:job",
}

Job = Callable[[Path, dict[str, Any], Callable[[str], None]], tuple[str, str]]


def status_file(path: Path, name: str) -> Path:
    path = Path(path)
    return path.with_name(f"{path.name}.job-{name}.json")


def status(path: Path, name: str) -> dict[str, Any]:
    """{"state": "idle" | "running" | "done" | "error", "job", "lines", "kind", "message", "error", ...}."""
    try:
        state = json.loads(status_file(path, name).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"state": "idle", "lines": []}
    if state.get("state") == "running" and time.time() - float(state.get("heartbeat") or 0) > STALE_S:
        state.update(state="error", error="it stopped responding (the PC may have slept or the job was killed); "
                                          "start it again")
    return state


def write(path: Path, name: str, state: dict[str, Any], *, tries: int = 20) -> None:
    """Replace the status file in one step. On Windows the replace fails while a page is reading the file at
    that instant, so it's retried for about a second."""
    target = status_file(path, name)
    temp = target.with_name(f"{target.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    temp.write_text(json.dumps(state, default=str), encoding="utf-8")
    for attempt in range(tries):
        try:
            os.replace(temp, target)
            return
        except PermissionError:
            if attempt == tries - 1:
                temp.unlink(missing_ok=True)
                raise
            time.sleep(0.05)


def start(path: Path, name: str, args: dict[str, Any] | None = None, *,
          spawn: Callable[[Path, str, str], None] | None = None) -> str | None:
    """Start job `name` in the background; its job id, or None when one is already running (or it failed to
    start: `status` then says why)."""
    if name not in JOBS:
        raise KeyError(name)
    path = Path(path).resolve()
    # Two clicks (or two reruns) can arrive together: a claim file created atomically makes the
    # "is it running? then mark it running" step one at a time, so only one worker is spawned.
    claim = _claim(path, name)
    if claim is None:
        return None
    try:
        return _start_claimed(path, name, args, spawn)
    finally:
        claim.unlink(missing_ok=True)


def _claim(path: Path, name: str) -> Path | None:
    """Create the start claim for job `name`; None when another start holds a fresh one."""
    claim = status_file(path, name).with_suffix(".starting")
    for _ in range(2):
        try:
            os.close(os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            return claim
        except FileExistsError:
            try:
                age = time.time() - claim.stat().st_mtime
            except OSError:
                continue  # it was just released: try once more
            if age < CLAIM_STALE_S:
                return None
            claim.unlink(missing_ok=True)
    return None


def _start_claimed(path: Path, name: str, args: dict[str, Any] | None,
                   spawn: Callable[[Path, str, str], None] | None) -> str | None:
    if status(path, name)["state"] == "running":
        return None
    job = uuid.uuid4().hex[:12]
    now = time.time()
    write(path, name, {"state": "running", "job": job, "args": args or {}, "started": now, "heartbeat": now,
                       "lines": ["Starting…"]})
    try:
        (spawn or _spawn)(path, name, job)
    except (OSError, RuntimeError, subprocess.SubprocessError) as error:
        write(path, name, {"state": "error", "job": job, "lines": [], "heartbeat": time.time(),
                           "error": f"could not start it: {error}"})
        return None
    return job


@contextmanager
def exclusive(lock_path: Path, *, wait_s: float = 0, poll_s: float = 5,
              on_wait: Callable[[], None] | None = None) -> Iterator[Path]:
    """Hold an OS lock on `lock_path`, waiting up to `wait_s` seconds for another holder (in any process)
    to finish. Raises RuntimeError if it is still held after that. The lock goes when the process ends."""
    lock_path = Path(lock_path)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    handle = lock_path.open("a+b")
    deadline = time.monotonic() + wait_s
    waited = False
    try:
        while True:
            try:
                if os.name == "nt":
                    import msvcrt

                    if handle.seek(0, 2) == 0:
                        handle.write(b"0")
                        handle.flush()
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise RuntimeError("another run still holds it") from None
                if not waited and on_wait is not None:
                    on_wait()
                waited = True
                time.sleep(poll_s)
        try:
            yield lock_path
        finally:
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
    finally:
        handle.close()


def _spawn(path: Path, name: str, job: str) -> None:
    from trade_ideas.stocktwits import stocktwits_analysis  # the shared stdlib-only detached launcher

    stocktwits_analysis._spawn(path, f"{name}:{job}", module=MODULE)


def _resolve(name: str) -> Job:
    module, _, attr = JOBS[name].partition(":")
    return getattr(importlib.import_module(module), attr)


def run(path: Path, name: str, job: str, *, fn: Job | None = None) -> dict[str, Any]:
    """The worker: run the job, keeping the status file's lines and heartbeat current."""
    previous = status(path, name)
    args = previous.get("args") if previous.get("job") == job else {}
    state: dict[str, Any] = {"state": "running", "job": job, "args": args or {}, "started": time.time(),
                             "heartbeat": time.time(), "lines": []}
    lock = threading.Lock()

    def save(**changes: Any) -> None:
        with lock:
            state.update(changes, heartbeat=time.time())
            try:
                write(path, name, state)
            except OSError:  # the file stayed busy: the next write (heartbeat every few seconds) catches up
                if changes.get("state") in ("done", "error"):
                    time.sleep(1)
                    write(path, name, state)

    def log(line: str) -> None:
        with lock:
            state["lines"] = (state["lines"] + [str(line)])[-30:]
            state["line_at"] = time.time()
        save()

    stop = threading.Event()

    def beat() -> None:
        while not stop.wait(HEARTBEAT_S):
            try:
                save()
            except Exception:  # noqa: BLE001 - the heartbeat must outlive any one failed write
                pass

    threading.Thread(target=beat, daemon=True).start()
    try:
        kind, message = (fn or _resolve(name))(path, args or {}, log)
        save(state="done", kind=kind, message=message, finished=time.time())
    except Exception as error:  # noqa: BLE001 - shown on the page
        save(state="error", error=f"{type(error).__name__}: {error}", finished=time.time())
    finally:
        stop.set()
    return state


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] != "--worker":
        raise SystemExit("Usage: python -m trade_ideas.core.bg_jobs --worker DATABASE NAME:JOB")
    job_name, _, job_id = sys.argv[3].partition(":")
    run(Path(sys.argv[2]), job_name, job_id)
