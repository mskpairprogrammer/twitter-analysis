"""The YouTube sync as a background job (see ``trade_ideas.core.bg_jobs``): sync, then retrain.

The sync still takes ``yt_store.sync_lock``, so it never overlaps the pipeline's sync.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable

WAIT_FOR_OTHER_S = 45 * 60  # longest wait for a sync that was already running


def job(path: Path, args: dict[str, Any], log: Callable[[str], None], *,
        sync: Callable[..., dict[str, Any]] | None = None,
        train: Callable[..., dict[str, Any]] | None = None,
        running: Callable[[Path], bool] | None = None, pause: Callable[[float], None] = time.sleep,
        rerank: Callable[..., str] | bool | None = None) -> tuple[str, str]:
    from trade_ideas.youtube import yt_client, yt_store, yt_taste

    try:
        result = (sync or yt_store.sync)(path, full=bool(args.get("full")), log=log)
    except yt_store.SyncBusy:
        # Another sync (the pipeline's, or another window's) is already doing the work: wait for it rather than
        # give up, so the page refreshes with its results when it ends.
        log("Another YouTube sync is already running (the pipeline's or another window's): "
            "waiting for it to finish…")
        deadline = time.monotonic() + WAIT_FOR_OTHER_S
        while (running or yt_store.sync_running)(path):
            if time.monotonic() > deadline:
                return "info", "Another YouTube sync is still running; this page refreshes when it finishes."
            pause(5)
        return "success", "The sync that was already running has finished; showing its results."
    except yt_client.NotSignedIn as error:
        return "error", str(error)
    try:
        metrics = (train or yt_taste.train)(path, log=log)
        trained = f"model trained on {metrics['positives']} liked videos"
    except ValueError as reason:
        trained = f"not trained yet: {reason}"
    extra = ""
    if rerank is not False:
        try:
            from trade_ideas.youtube import yt_rerank

            if note := (rerank or yt_rerank.run)(path, log=log):  # extra, like in the pipeline: never fails the sync
                extra = f"; {note}"
        except Exception as error:  # noqa: BLE001
            extra = f"; rerank failed ({type(error).__name__})"
    return "success", (f"Synced: {result['new_likes']} new likes, {result['new_uploads']} new uploads; "
                       f"{trained}{extra}.")
