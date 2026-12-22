"""🔄 Refresh all: the refresh buttons of Combined ideas, Setups, Signal lab and Market brief in one background job.

The steps run in the order each needs the one before:

1. **consolidate**: Gemini ranks the saved window's reviewed ideas (Combined ideas > Consolidate with Gemini).
2. **prices**: daily and 5-minute bars for every candidate idea, journal trade and tracked idea, the market-state
   symbols, earnings and catalyst dates, and the recent IPOs the Setups template compares with (Setups > Refresh
   prices; the pipeline's prices step).
3. **history**: daily bars for every ticker your feeds have called, for the scorecards (Signal lab and Author
   scorecard > Refresh price history).
4. **stocktwits**: watchers and message volume for the tickers Signal lab's attention tab would check
   (Signal lab > Check Stocktwits). It reads the bars from step 3.
5. **brief**: a new Market brief and feed summary from all of the above (Market brief > Refresh now).
6. **style**: new screenshots read with the local vision model and your style model retrained, when a screenshot
   folder is set (Journal > Real trades > Your screenshots). Skipped otherwise.

A step that fails or has nothing to do is reported and the next one still runs. Started from the sidebar on every
page (``trade_ideas.ui.refresh_ui``) as the ``refresh_all`` job of ``trade_ideas.core.bg_jobs``.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from trade_ideas.core import gemini_credits
from trade_ideas.core import settings

Log = Callable[[str], None]
STEPS: tuple[tuple[str, str], ...] = (
    ("consolidate", "Consolidating ideas with Gemini"),
    ("prices", "Downloading prices, earnings and catalyst dates"),
    ("history", "Downloading price history for the scorecards"),
    ("stocktwits", "Checking attention on Stocktwits"),
    ("brief", "Writing the Market brief and feed summary"),
    ("style", "Reading new screenshots and retraining your style model"),
)
MAX_ROUNDS = 5  # market_data.refresh defers symbols past its per-call cap: keep going a few rounds


class Skipped(Exception):
    """Nothing to do for this step (shown as skipped, not failed)."""


def _window(path: Path) -> tuple[str, str]:
    from trade_ideas.core import date_window

    first, last, _label = date_window.saved_window(path)
    return first, last


def consolidate(path: Path, log: Log) -> str:
    from trade_ideas.combined import auto_pipeline

    first, last = _window(path)
    try:
        return auto_pipeline.run_gemini(path, settings.pipeline(), first, last, fresh=0, force=True)
    except auto_pipeline.Skipped as reason:
        raise Skipped(str(reason)) from reason


def _download(path: Path, symbols: list[str], log: Log, noun: str) -> dict[str, Any]:
    """market_data.refresh until nothing is deferred (or MAX_ROUNDS), logging progress now and then."""
    from trade_ideas.core import market_data

    total = {"fetched": 0, "skipped": 0, "failed": {}, "deferred": 0}
    seen = [0.0]

    def progress(done: int, count: int, symbol: str) -> None:
        if count and (done == count or done / count - seen[0] >= 0.25):
            seen[0] = done / count
            log(f"{noun}: {done} / {count} ({symbol})")

    for _ in range(MAX_ROUNDS):
        seen[0] = 0.0
        summary = market_data.refresh(path, symbols, on_progress=progress)
        total["fetched"] += summary["fetched"]
        total["skipped"] = summary["skipped"]
        total["failed"].update(summary["failed"])
        total["deferred"] = summary["deferred"]
        if not summary["deferred"] or not summary["fetched"]:
            break
    return total


def prices(path: Path, log: Log) -> str:
    from trade_ideas.combined import auto_pipeline
    from trade_ideas.combined import combined_rankings
    from trade_ideas.core import catalysts
    from trade_ideas.edge import ipo_base

    first, last = _window(path)
    detail = auto_pipeline.run_prices(path, first, last)
    extra: set[str] = set()
    current = combined_rankings.latest(path)
    if current.job_id is not None and current.status != "error":  # the ranking step 1 just made
        extra |= set(combined_rankings.job_tickers(path, current.job_id))
    try:  # the IPO calendar names the recent IPOs the Setups template compares with
        catalysts.refresh_ipo_history(path)
        extra |= set(ipo_base.compare_symbols(catalysts.ipo_deals(path)))
    except Exception as error:  # noqa: BLE001 - the template is optional
        log(f"IPO calendar skipped: {error}")
    if extra:
        more = _download(path, sorted(extra), log, "Setups tickers")
        detail += f"; {more['fetched']} more for the latest ranking and IPO template"
    return detail


def history(path: Path, log: Log) -> str:
    from trade_ideas.edge import scorecard

    calls = scorecard.collect_calls(path, youtube=True)
    benchmark = str(settings.edge().get("benchmark") or "SPY").upper()
    symbols = sorted({benchmark, *(calls["ticker"].dropna().astype(str) if not calls.empty else [])})
    if len(symbols) <= 1:
        raise Skipped("no directional calls yet")
    total = _download(path, symbols, log, "Price history")
    text = f"{total['fetched']} downloaded, {total['skipped']} up to date"
    if total["failed"]:
        text += f", {len(total['failed'])} failed"
    if total["deferred"]:
        text += f", {total['deferred']} left for the next refresh"
    return text


def stocktwits(path: Path, log: Log) -> str:
    import pandas as pd

    from trade_ideas.core import market_data
    from trade_ideas.edge import attention
    from trade_ideas.edge import scorecard
    from trade_ideas.stocktwits import attention_trends

    universe = scorecard.collect_calls(path, youtube=True)
    if universe.empty:
        raise Skipped("no calls to check")
    symbols = sorted({*universe["ticker"].dropna().astype(str)})
    now = attention.live(universe, attention.price_table(market_data.load_bars(path, symbols)),
                         pd.Timestamp.now().date())
    targets = attention_trends.targets(now, int(attention_trends.config()["trend_symbols"]))
    if not targets:
        raise Skipped("no busy tickers to check")
    kind, message = attention_trends.job(path, {"symbols": targets}, log)
    if kind == "error":
        raise RuntimeError(message)
    return message


def brief(path: Path, log: Log) -> str:
    from trade_ideas.combined import feed_digest
    from trade_ideas.combined import market_brief
    from trade_ideas.core import bg_jobs

    parts = []
    if not settings.brief()["enabled"]:
        parts.append("briefs are off ([brief] enabled)")
    elif bg_jobs.status(path, "market_brief")["state"] == "running":
        parts.append("a brief was already being written")
    else:
        made = market_brief.make(path, trigger="refresh all")
        parts.append(f"brief with {len((made or {}).get('brief', {}).get('ideas', []))} ideas")
    if settings.digest()["enabled"]:
        log("Summarizing your feeds…")
        try:
            made = feed_digest.make(path, trigger="refresh all")
            parts.append("feed summary " + ("unchanged (no new posts)" if made.get("reused") else "written"))
        except RuntimeError as error:  # already being written by another run
            parts.append(f"feed summary skipped ({error})")
    return "; ".join(parts)


def style(path: Path, log: Log) -> str:
    from trade_ideas.edge import style_model

    if not settings.style()["enabled"]:
        raise Skipped("the style model is off ([style] enabled)")
    if style_model.saved_folder(path) is None:
        raise Skipped("no screenshot folder set (Journal › Real trades › Your screenshots)")
    if not style_model.due(path):
        raise Skipped("no new screenshots, and the model is recent")
    return style_model.refresh(path, log=log)


RUNNERS: dict[str, Callable[[Path, Log], str]] = {
    "consolidate": consolidate, "prices": prices, "history": history, "stocktwits": stocktwits, "brief": brief,
    "style": style,
}


def run(path: Path, log: Log, *, runners: dict[str, Callable[[Path, Log], str]] | None = None,
        skip: tuple[str, ...] = ()) -> list[dict[str, str]]:
    """Run every step in order; one row per step: name, label, status (ok / skipped / error) and detail."""
    runners = runners or RUNNERS
    rows = []
    for number, (name, label) in enumerate(STEPS, start=1):
        if name in skip:
            rows.append({"name": name, "label": label, "status": "skipped", "detail": "turned off"})
            continue
        log(f"Step {number} of {len(STEPS)}: {label}…")
        try:
            detail = runners[name](path, log) or ""
            rows.append({"name": name, "label": label, "status": "ok", "detail": detail})
        except Skipped as reason:
            rows.append({"name": name, "label": label, "status": "skipped", "detail": str(reason)})
        except Exception as error:  # noqa: BLE001 - one failed step must not stop the others
            rows.append({"name": name, "label": label, "status": "error",
                         "detail": str(error) or type(error).__name__})
        log(f"{label}: {rows[-1]['status']}" + (f" ({rows[-1]['detail']})" if rows[-1]["detail"] else ""))
        gemini_credits.note(path, name, rows[-1]["status"], rows[-1]["detail"])
    return rows


ICONS = {"ok": "✅", "skipped": "⏭️", "error": "❌"}


def summary(rows: list[dict[str, str]]) -> tuple[str, str]:
    """(kind, message) for the page: success when nothing failed, else a warning naming what failed."""
    failed = [r for r in rows if r["status"] == "error"]
    lines = [f"{ICONS[r['status']]} {r['label']}" + (f": {r['detail']}" if r["detail"] else "") for r in rows]
    head = ("Refreshed everything." if not failed else
            f"Refreshed, but {len(failed)} step{'' if len(failed) == 1 else 's'} failed.")
    return ("warning" if failed else "success"), head + "  \n" + "  \n".join(lines)


def job(path: Path, args: dict[str, Any], log: Log) -> tuple[str, str]:
    """🔄 Refresh all as a background job (see trade_ideas.core.bg_jobs)."""
    started = datetime.now()
    rows = run(path, log, skip=tuple(args.get("skip") or ()))
    kind, message = summary(rows)
    minutes = (datetime.now() - started).total_seconds() / 60
    return kind, message + f"  \nTook {minutes:.0f} min."
