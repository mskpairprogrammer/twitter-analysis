"""The For you page's long buttons as background jobs (see ``trade_ideas.core.bg_jobs``)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

from trade_ideas.core import settings


def collect_x(path: Path) -> str:
    """Run the X likes collector in its own process (it drives the saved browser profile)."""
    result = subprocess.run(
        [sys.executable, "-u", "-m", "trade_ideas.taste.likes", "--source", "x", "--headless"],
        cwd=str(settings.ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=20 * 60, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        env={**os.environ, "PYTHONUTF8": "1", "DB_PATH": str(path)},
    )
    lines = [line for line in (result.stdout + result.stderr).splitlines() if line.strip()]
    return lines[-1] if lines else f"exit {result.returncode}"


def train_note(path: Path, log: Callable[[str], None]) -> str:
    from trade_ideas.taste import taste

    log("Learning your taste (the first run with embeddings embeds every post once: several minutes)…")
    try:
        taste.train(path)
        return "Model retrained."
    except ValueError as reason:
        return f"Not trained yet: {reason}."


def collect_likes(path: Path, args: dict[str, Any], log: Callable[[str], None], *,
                  x: Callable[[Path], str] = collect_x) -> tuple[str, str]:
    """Collect my likes: Stocktwits, then X, then retrain if the likes changed."""
    from trade_ideas.taste import likes, taste

    log("Reading your Stocktwits likes…")
    st_result = likes.collect(path, ["stocktwits"], log=lambda _m: None)["stocktwits"]
    st_note = (f"Stocktwits: {st_result['new']} new" if st_result["status"] == "ok"
               else f"Stocktwits: {st_result['detail']}")
    log(st_note)
    log("Reading your X likes (about a minute)…")
    try:
        x_note = x(path)
    except subprocess.TimeoutExpired:
        x_note = "X: timed out"
    log(x_note)
    note = f"{st_note} · {x_note}"
    if taste.needs_training(path):
        note += " · " + train_note(path, log)
    return "info", note


def test_taste(path: Path, args: dict[str, Any], log: Callable[[str], None]) -> tuple[str, str]:
    """Test my taste: price every call and store the verdict (the page reads it back)."""
    from trade_ideas.taste import taste_edge

    log("Pricing every call (downloads missing prices)…")
    edge = taste_edge.evaluate(path, fetch_prices=True)
    if not edge:
        return "info", "Not enough priced calls to test yet."
    return ("success" if edge["passes"] else "info"), edge["verdict"]
