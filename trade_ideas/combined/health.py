"""Tell you when part of the app breaks, instead of leaving it on the Automation page.

After each pipeline run, `check_and_notify` compares every step's result, and a few freshness checks for
breakage that raises no error (likes or uploads quietly stop arriving), with the previous run:

* a step that starts failing is reported once, with its error;
* while it keeps failing, one reminder every `remind_hours` (never every run);
* when it works again, one "recovered" note.

Delivery uses the alert channels (`alerts.delivery_channels`): a Windows pop-up, plus email and an ntfy.sh phone
push when set in .env. Email is also how Claude Duet sees these: it reads your inbox through its Gmail connector.
What was already reported is kept in `logs/health_state.json`.
"""

from __future__ import annotations

import json
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

from trade_ideas.core import medallion
from trade_ideas.core import settings

PROJECT_DIR = Path(__file__).resolve().parents[2]
STATE_PATH = PROJECT_DIR / "logs" / "health_state.json"
SUBJECT_PREFIX = "Trade app"
FRESHNESS_CHECKS = {"x_likes_stale": "X likes", "youtube_stale": "YouTube uploads", "x_scrape_empty": "X scrape"}


def _parse(stamp: str | None) -> datetime | None:
    if not stamp:
        return None
    try:
        moment = datetime.fromisoformat(str(stamp).replace("Z", "+00:00"))
    except ValueError:
        return None
    return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)


def _ago(moment: datetime, now: datetime) -> str:
    hours = (now - moment).total_seconds() / 3600
    return f"{hours / 24:.1f} days" if hours >= 48 else f"{hours:.0f} hours"


def freshness_problems(path: Path, cfg: dict[str, Any], *, now: datetime) -> dict[str, str]:
    """Breakage that raises no error: things that should keep arriving and have stopped. {check: problem}."""
    problems: dict[str, str] = {}
    with closing(medallion.connect(path)) as db:
        def one(sql: str, *args: Any) -> Any:
            try:
                row = db.execute(sql, args).fetchone()
            except Exception:  # noqa: BLE001 - a table that doesn't exist yet: nothing to check
                return None
            return row[0] if row else None

        days = float(cfg["x_likes_stale_days"])
        newest = _parse(one("SELECT MAX(collected_at) FROM liked_posts WHERE source = 'x'"))
        if days > 0 and newest and now - newest > timedelta(days=days):
            problems["x_likes_stale"] = (f"No new X likes collected for {_ago(newest, now)}. If you have liked posts "
                                         "since, the likes reader may have broken (X changes its pages).")
        hours = float(cfg["youtube_stale_hours"])
        newest = _parse(one("SELECT MAX(fetched_at) FROM yt_videos"))
        if hours > 0 and newest and settings.youtube().get("enabled", True) and now - newest > timedelta(hours=hours):
            problems["youtube_stale"] = (f"No new YouTube uploads read for {_ago(newest, now)}: the sync or a "
                                         "sign-in may be broken.")
        runs = int(cfg["x_scrape_zero_runs"])
        if runs > 0:
            try:
                counts = [r[0] for r in db.execute(
                    "SELECT posts_captured FROM runs WHERE status = 'ok' ORDER BY run_id DESC LIMIT ?", (runs,))]
            except Exception:  # noqa: BLE001
                counts = []
            if len(counts) == runs and not any(counts):
                problems["x_scrape_empty"] = (f"The last {runs} X scrapes captured 0 posts: X may have signed you out "
                                              "or changed its pages.")
    return problems


def plan(result: dict[str, Any], problems: dict[str, str], state: dict[str, Any], *, now: datetime,
         remind_hours: float, labels: dict[str, str]) -> tuple[list[str], list[str], dict[str, Any]]:
    """What to report: (new or still-broken lines, recovered lines, the state to keep). No side effects."""
    open_items: dict[str, dict[str, Any]] = dict(state.get("open") or {})
    stamp = now.isoformat(timespec="seconds")
    current: dict[str, str] = {}
    healthy: set[str] = set(FRESHNESS_CHECKS) - set(problems)
    for name, step in (result.get("steps") or {}).items():
        if step.get("status") == "error":
            current[name] = step.get("detail") or "failed"
        elif step.get("status") == "ok":
            healthy.add(name)
        # "skipped" says nothing either way: keep whatever was known
    current.update(problems)
    broken: list[str] = []
    recovered: list[str] = []
    for key, detail in current.items():
        label = labels.get(key, key.replace("_", " "))
        item = open_items.get(key)
        if item is None:
            open_items[key] = {"since": stamp, "notified": stamp, "detail": detail}
            broken.append(f"❌ {label}: {detail}")
            continue
        item["detail"] = detail
        since, notified = _parse(item.get("since")) or now, _parse(item.get("notified")) or now
        if now - notified >= timedelta(hours=remind_hours):
            item["notified"] = stamp
            broken.append(f"❌ {label} (still failing, for {_ago(since, now)}): {detail}")
    for key in list(open_items):
        if key in healthy and key not in current:
            item = open_items.pop(key)
            since = _parse(item.get("since")) or now
            recovered.append(f"✅ {labels.get(key, key.replace('_', ' '))} works again (was failing for {_ago(since, now)})")
    return broken, recovered, {"open": open_items, "checked_at": stamp}


def read_state(state_path: Path | None = None) -> dict[str, Any]:
    try:
        return json.loads((state_path or STATE_PATH).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def write_state(state: dict[str, Any], state_path: Path | None = None) -> None:
    target = state_path or STATE_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps(state, indent=1, ensure_ascii=False), encoding="utf-8")
    temporary.replace(target)


def message(broken: list[str], recovered: list[str]) -> tuple[str, str]:
    """(subject, body) of one notification covering this run's news."""
    if broken:
        subject = (f"{SUBJECT_PREFIX}: {len(broken)} problems need attention" if len(broken) > 1
                   else f"{SUBJECT_PREFIX}: 1 problem needs attention")
    else:
        subject = f"{SUBJECT_PREFIX}: {len(recovered)} problem{'s' if len(recovered) > 1 else ''} fixed"
    body = "\n".join([*broken, *recovered])
    if broken:
        body += "\n\nDetails: the app's Automation page, or logs/pipeline.log."
    return subject, body


def check_and_notify(path: Path, result: dict[str, Any], *, now: datetime | None = None,
                     channels: dict[str, Callable[[str, str], bool]] | None = None,
                     state_path: Path | None = None, log: Callable[[str], None] = print) -> list[str]:
    """Report what broke or recovered since the last run; returns the channels that delivered (empty if nothing new)."""
    cfg = settings.health()
    if not cfg["enabled"]:
        return []
    from trade_ideas.combined import alerts, auto_pipeline

    moment = now or datetime.now(timezone.utc)
    problems = freshness_problems(path, cfg, now=moment)
    labels = {**auto_pipeline.STEP_LABELS, **FRESHNESS_CHECKS}
    broken, recovered, state = plan(result, problems, read_state(state_path), now=moment,
                                    remind_hours=float(cfg["remind_hours"]), labels=labels)
    if not cfg["notify_recovered"]:
        recovered = []
    delivered: list[str] = []
    if broken or recovered:
        subject, body = message(broken, recovered)
        for name, send in (channels if channels is not None else alerts.delivery_channels()).items():
            try:
                if send(subject, body):
                    delivered.append(name)
            except Exception:  # noqa: BLE001 - one channel failing must not stop the others
                pass
        log(f"Health: {subject} -> {', '.join(delivered) or 'no channel delivered it'}")
    write_state(state, state_path)
    return delivered
