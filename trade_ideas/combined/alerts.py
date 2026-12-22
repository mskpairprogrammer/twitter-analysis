"""Strong-setup alerts: a top-ranked idea from a proven author, with a full plan, that hasn't triggered.

An idea alerts once (keyed by source and post id) when all of these hold:

* it is in the latest Gemini ranking at rank <= `alerts.min_rank`;
* the post states an entry and a stop or target, and it is a stock idea (not options);
* its author's measured record is positive ("Follow", or at least `min_calls` scored calls with a shrunk
  average above both zero and the average call) when
  `require_follow_author` is on (or, with `taste_min` set and your taste proven to beat random calls
  by taste_edge.py, the post matches your taste at least that well and has positive evidence);
* it has no serious safety flag (penny stock, thin volume, earnings soon, stale, hype);
* the price is still at or before the entry ("At entry" or "Waiting").

Confluence alerts: a market where 3 or more of X, Stocktwits, YouTube and TradingView lean the same way, and none
leans the other, over the last `confluence_days` (the Confluence page's "All N sources agree"). Each repeats only if
the direction flips
or `confluence_days` have passed.

Trade alerts: one of your journal trades reached its entry, hit its stop or target, has earnings coming while you
hold it, or is a short running into strength (``journal_watch``). Each trade alerts once per kind.

Wall bounce alerts: a watched stock (today's ideas, your most-screenshotted stocks, `[wall_bounce] symbols`) sold off
into its session low, held it on drying-up volume and is lifting off it (``wall_bounce``), once a day per ticker,
during `[wall_bounce] alert_from`-`alert_until` New York time.

Delivery: a Windows toast on this PC (no data leaves it), plus optional email (SMTP settings in .env)
and optional phone push via ntfy.sh (ALERT_NTFY_TOPIC in .env), which do send the alert text out.
"""

from __future__ import annotations

import os
import smtplib
import subprocess
from contextlib import closing
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from trade_ideas.combined import combined_rankings
from trade_ideas.edge import edge_store
from trade_ideas.edge import evidence
from trade_ideas.core import market_data
from trade_ideas.core import medallion
from trade_ideas.edge import safety
from trade_ideas.edge import scorecard
from trade_ideas.core import settings
from trade_ideas.edge import setups

_SCHEMA = """
CREATE TABLE IF NOT EXISTS confluence_alerts (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    market    TEXT NOT NULL,
    direction TEXT NOT NULL,
    message   TEXT NOT NULL,
    channels  TEXT,
    at        TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS style_alerts (
    ticker    TEXT NOT NULL,
    direction TEXT NOT NULL,
    day       TEXT NOT NULL,
    message   TEXT NOT NULL,
    channels  TEXT,
    at        TEXT NOT NULL,
    PRIMARY KEY (ticker, direction, day)
);
CREATE TABLE IF NOT EXISTS wall_alerts (
    ticker    TEXT NOT NULL,
    day       TEXT NOT NULL,
    message   TEXT NOT NULL,
    channels  TEXT,
    at        TEXT NOT NULL,
    PRIMARY KEY (ticker, day)
);
CREATE TABLE IF NOT EXISTS trade_alerts (
    trade_id  INTEGER NOT NULL,
    kind      TEXT NOT NULL,
    message   TEXT NOT NULL,
    channels  TEXT,
    at        TEXT NOT NULL,
    PRIMARY KEY (trade_id, kind)
);
CREATE TABLE IF NOT EXISTS idea_alerts (
    source     TEXT NOT NULL,
    message_id TEXT NOT NULL,
    created_at TEXT NOT NULL,
    ticker     TEXT,
    message    TEXT NOT NULL,
    channels   TEXT,
    PRIMARY KEY (source, message_id)
);
"""
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def ensure_schema(database) -> None:
    if database.execute("SELECT COUNT(*) FROM sqlite_master WHERE type='table' "
                        "AND name IN ('idea_alerts','confluence_alerts','style_alerts','trade_alerts','wall_alerts')"
                        ).fetchone()[0] == 5:
        return
    database.executescript(_SCHEMA)
    database.commit()


def candidates(path: Path, *, ev: evidence.Evidence | None = None) -> pd.DataFrame:
    """Ideas in the latest ranking that meet every alert rule, not yet alerted."""
    cfg = settings.alerts()
    current = combined_rankings.latest(path)
    if current.job_id is None or current.status != "completed":
        return pd.DataFrame()
    with closing(medallion.connect(path)) as db:
        combined_rankings.ensure_schema(db)
        ensure_schema(db)
        frame = pd.read_sql_query(
            "SELECT rank, source, message_id, ticker, direction, entry, target, stop, author, url, thesis, evidence "
            "FROM combined_ranking_items WHERE job_id=? AND rank<=? ORDER BY rank",
            db, params=(current.job_id, int(cfg["min_rank"])),
        )
        done = {(s, m) for s, m in db.execute("SELECT source, message_id FROM idea_alerts")}
    if frame.empty:
        return frame
    frame = frame[[(s, str(m)) not in done for s, m in zip(frame["source"], frame["message_id"])]]
    if frame.empty:
        return frame
    from trade_ideas.edge import idea_tracker  # local: idea_tracker imports nothing from here, but keep startup light

    keep = []
    for row in frame.itertuples(index=False):
        plan = setups.evaluate(row.direction, row.entry, row.target, row.stop, None)
        kind = idea_tracker.asset_type(row.direction, row.entry, row.target, row.stop, row.thesis)
        keep.append(bool(plan.side and plan.entry_px and (plan.stop_px or plan.target_px)) and kind == "stock")
    frame = frame[keep].reset_index(drop=True)
    if frame.empty:
        return frame
    if cfg["require_follow_author"]:
        ev = evidence.build(path) if ev is None else ev
        min_calls = int(settings.edge()["min_calls"])
        good = []
        for source, author in zip(frame["source"], frame["author"]):
            key = (source, edge_store.author_key(author))
            shrunk, n, _ = ev.authors.get(key, (0.0, 0, 0.0))
            # Shrinkage pulls a thin record toward the average call, so one lucky call can beat the
            # average, and when the average itself is negative a losing record can too. Without a Follow
            # verdict, require enough scored calls and a shrunk record that beats both the average and zero.
            good.append(ev.verdicts.get(key) == "Follow"
                        or (n >= min_calls and shrunk > max(ev.global_mean, 0.0)))
        good = [g or t for g, t in zip(good, _taste_ok(path, frame, cfg))]
        frame = frame[good].reset_index(drop=True)
    if frame.empty:
        return frame
    flagged = safety.flag_frame(path, frame)
    frame = flagged[flagged["flag_count"] == 0].reset_index(drop=True)
    if frame.empty:
        return frame
    quotes = market_data.quotes(path, [s for s in frame["symbol"] if s])
    states = [
        setups.evaluate(r.direction, r.entry, r.target, r.stop, (quotes.get(r.symbol or "") or {}).get("price")).state
        for r in frame.itertuples(index=False)
    ]
    frame["state"] = states
    return frame[frame["state"].isin(["At entry", "Waiting"])].reset_index(drop=True)


def _taste_ok(path: Path, frame: pd.DataFrame, cfg: dict[str, Any]) -> list[bool]:
    """The optional taste route: a strong match with your likes and positive evidence, once taste is proven."""
    threshold = float(cfg.get("taste_min") or 0)
    if threshold <= 0 or frame.empty:
        return [False] * len(frame)
    from trade_ideas.taste import taste
    from trade_ideas.taste import taste_edge

    if not taste_edge.passes(path):
        return [False] * len(frame)
    scores = taste.score_keys(path, list(zip(frame["source"], frame["message_id"].astype(str))))
    return [scores.get((s, str(m)), 0) * 100 >= threshold and pd.notna(e) and float(e) > 0
            for s, m, e in zip(frame["source"], frame["message_id"], frame["evidence"])]


def message_for(row: Any) -> str:
    plan = setups.evaluate(row.direction, row.entry, row.target, row.stop, None)
    levels = [f"entry {plan.entry_px:g}"]
    if plan.stop_px:
        levels.append(f"stop {plan.stop_px:g}")
    if plan.target_px:
        levels.append(f"target {plan.target_px:g}")
    return f"#{int(row.rank)} {row.symbol} {plan.side} · {', '.join(levels)} · {row.state} · by {row.author}"


# ------------------------------------------------------------------ delivery


def windows_toast(title: str, body: str) -> bool:
    """Show a Windows notification through PowerShell's built-in WinRT toast API."""
    if os.name != "nt":
        return False

    def quote(text: str) -> str:
        escaped = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        return escaped.replace("'", "''")  # PowerShell single-quoted string

    script = (
        "[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType=WindowsRuntime] > $null;"
        "[Windows.Data.Xml.Dom.XmlDocument, Windows.Data.Xml.Dom.XmlDocument, ContentType=WindowsRuntime] > $null;"
        "$x = New-Object Windows.Data.Xml.Dom.XmlDocument;"
        f"$x.LoadXml('<toast><visual><binding template=\"ToastGeneric\"><text>{quote(title)}</text>"
        f"<text>{quote(body)}</text></binding></visual></toast>');"
        "$t = [Windows.UI.Notifications.ToastNotification]::new($x);"
        # PowerShell's own AppUserModelID, so the toast shows without registering an app.
        "[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier("
        "'{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\\WindowsPowerShell\\v1.0\\powershell.exe').Show($t)"
    )
    try:
        result = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
                                capture_output=True, timeout=20, creationflags=_NO_WINDOW)
    except (OSError, subprocess.SubprocessError):
        return False
    return result.returncode == 0


def email(subject: str, body: str) -> bool:
    host, to = os.environ.get("SMTP_HOST"), os.environ.get("ALERT_EMAIL_TO")
    if not host or not to:
        return False
    message = EmailMessage()
    message["Subject"], message["To"] = subject, to
    message["From"] = os.environ.get("SMTP_USER") or to
    message.set_content(body)
    try:
        with smtplib.SMTP(host, int(os.environ.get("SMTP_PORT", "587")), timeout=20) as smtp:
            smtp.starttls()
            if os.environ.get("SMTP_USER"):
                smtp.login(os.environ["SMTP_USER"], os.environ.get("SMTP_PASSWORD", ""))
            smtp.send_message(message)
    except (OSError, smtplib.SMTPException):
        return False
    return True


def ntfy(title: str, body: str) -> bool:
    topic = os.environ.get("ALERT_NTFY_TOPIC")
    if not topic:
        return False
    import requests

    try:
        response = requests.post(f"https://ntfy.sh/{topic}", data=body.encode("utf-8"),
                                 headers={"Title": title}, timeout=10)
    except requests.RequestException:
        return False
    return response.status_code < 300


def delivery_channels() -> dict[str, Callable[[str, str], bool]]:
    """The configured ways to deliver an alert: Windows toast (if on), email and ntfy (if set in .env)."""
    channels: dict[str, Callable[[str, str], bool]] = {"email": email, "ntfy": ntfy}
    if settings.alerts()["windows_toast"]:
        channels = {"toast": windows_toast, **channels}
    return channels


def _deliver(deliver: Callable[[str, str], bool], title: str, body: str) -> bool:
    """One channel's delivery; a channel that raises counts as not delivered."""
    try:
        return bool(deliver(title, body))
    except Exception:  # noqa: BLE001 - one broken channel must not stop the others or the record
        return False


def send(path: Path, *, ev: evidence.Evidence | None = None,
         channels: dict[str, Callable[[str, str], bool]] | None = None) -> list[str]:
    """Find new alert-worthy ideas, deliver them, and record them so they never repeat."""
    cfg = settings.alerts()
    if not cfg["enabled"]:
        return []
    frame = candidates(path, ev=ev)
    if frame.empty:
        return []
    if channels is None:
        channels = delivery_channels()
    messages = [message_for(r) for r in frame.itertuples(index=False)]
    title = f"{len(messages)} strong setup{'s' if len(messages) > 1 else ''} not yet triggered"
    body = "\n".join(messages)
    delivered = [name for name, deliver in channels.items() if _deliver(deliver, title, body)]
    if not delivered:
        return []  # nothing went out: leave the ideas unrecorded so the next run tries again
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        db.executemany(
            "INSERT OR IGNORE INTO idea_alerts (source,message_id,created_at,ticker,message,channels) VALUES (?,?,?,?,?,?)",
            [(r.source, str(r.message_id), medallion.utc_now(), r.symbol, m, ",".join(delivered))
             for r, m in zip(frame.itertuples(index=False), messages)],
        )
        db.commit()
    return messages


def _nets(row: Any) -> dict[str, int]:
    """Each source's net vote on the row (TradingView is 0 on rows made before it was a source)."""
    return {"X": int(row.x_net), "Stocktwits": int(row.st_net), "YouTube": int(row.yt_net),
            "TradingView": int(getattr(row, "tv_net", 0) or 0)}


def _agreeing(row: Any) -> int:
    """Sources on the consensus side (the dossier's count), or 0 when any source leans the other way."""
    return 0 if int(getattr(row, "sources_against", 0) or 0) else int(row.sources_agree)


def confluence_message(row: Any) -> str:
    voted = ", ".join(f"{name} {net:+d}" for name, net in _nets(row).items() if net or name != "TradingView")
    return (f"{row.ticker} {row.consensus.lower()}: all {_agreeing(row)} sources agree ({voted}; "
            f"{row.authors} authors)")


def send_confluence(path: Path, *, channels: dict[str, Callable[[str, str], bool]] | None = None,
                    now: datetime | None = None,
                    dossier: Callable[..., pd.DataFrame] = scorecard.load_dossier) -> list[str]:
    """Alert on markets where 3 or more of X, Stocktwits, YouTube and TradingView lean the same way and none leans
    the other, once per direction and window."""
    cfg = settings.alerts()
    if not (cfg["enabled"] and cfg["confluence"]):
        return []
    days = max(int(cfg["confluence_days"]), 1)
    moment = now or datetime.now(timezone.utc)
    frame = dossier(path, days=days, as_of=moment.astimezone(medallion.market_tz()).date())
    # 3 or more of X, Stocktwits, YouTube and TradingView on the consensus side, and none against.
    agreed = frame[[_agreeing(r) >= 3 for r in frame.itertuples(index=False)]] if not frame.empty else frame
    since = (moment - timedelta(days=days)).isoformat(timespec="seconds")
    fresh = []
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        for row in agreed.itertuples(index=False):
            last = db.execute("SELECT direction, at FROM confluence_alerts WHERE market = ? ORDER BY id DESC LIMIT 1",
                              (row.ticker,)).fetchone()
            if last and last[0] == row.consensus and last[1] >= since:
                continue
            fresh.append(row)
    if not fresh:
        return []
    if channels is None:
        channels = delivery_channels()
    messages = [confluence_message(row) for row in fresh]
    counts = {_agreeing(r) for r in fresh}
    lead = f"All {counts.pop()} sources agree: " if len(counts) == 1 else "3 or more sources agree: "
    title = lead + ", ".join(f"{r.ticker} {r.consensus.lower()}" for r in fresh)
    delivered = [name for name, deliver in channels.items() if _deliver(deliver, title[:120], "\n".join(messages))]
    if not delivered:
        return []  # nothing went out: the next run tries again
    with closing(medallion.connect(path)) as db:
        db.executemany(
            "INSERT INTO confluence_alerts (market, direction, message, channels, at) VALUES (?, ?, ?, ?, ?)",
            [(r.ticker, r.consensus, m, ",".join(delivered), moment.isoformat(timespec="seconds"))
             for r, m in zip(fresh, messages)])
        db.commit()
    return messages


def _price(value) -> str:
    return "?" if value is None or pd.isna(value) else f"{float(value):g}"


def style_message(row: Any) -> str:
    like = f" (like your {row.style_like})" if getattr(row, "style_like", "") else ""
    return (f"{row.symbol} {row.direction or ''}: {row.verdict}; my style {int(row.style)}{like}. "
            f"{row.state}: entry {_price(row.entry)}, target {_price(row.target)}, stop {_price(row.stop)}. "
            "Check the order flow in Bookmap before taking it.").replace("  ", " ")


def send_style(path: Path, *, channels: dict[str, Callable[[str, str], bool]] | None = None,
               now: datetime | None = None, matches: Callable[[Path], pd.DataFrame] | None = None) -> list[str]:
    """Alert on actionable setups whose stock matches your style ([style] min_score), once a day per ticker and
    direction."""
    style = settings.style()
    if not (settings.alerts()["enabled"] and style["enabled"] and style["alert"]):
        return []
    moment = now or datetime.now(timezone.utc)
    clock = moment.astimezone(medallion.market_tz()).strftime("%H:%M")
    if not (str(style.get("alert_from", "00:00")) <= clock <= str(style.get("alert_until", "23:59"))):
        return []  # outside the window (just before the open and the first hour): the next run in it sends
    if matches is None:
        from trade_ideas.pages.edge import setups_page  # lazy: page code, and only needed here

        matches = setups_page.style_matches
    frame = matches(path)
    if frame is None or frame.empty:
        return []
    day = moment.astimezone(medallion.market_tz()).date().isoformat()
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        done = {(r[0], r[1]) for r in db.execute("SELECT ticker, direction FROM style_alerts WHERE day = ?", (day,))}
    fresh = [r for r in frame.itertuples(index=False) if (r.symbol, str(r.direction or "")) not in done]
    if not fresh:
        return []
    if channels is None:
        channels = delivery_channels()
    messages = [style_message(r) for r in fresh]
    title = "Matches your style: " + ", ".join(r.symbol for r in fresh)
    delivered = [name for name, deliver in channels.items() if _deliver(deliver, title[:120], "\n".join(messages))]
    if not delivered:
        return []  # nothing went out: the next run tries again
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        db.executemany("INSERT OR IGNORE INTO style_alerts (ticker, direction, day, message, channels, at) "
                       "VALUES (?,?,?,?,?,?)",
                       [(r.symbol, str(r.direction or ""), day, m, ",".join(delivered), moment.isoformat(timespec="seconds"))
                        for r, m in zip(fresh, messages)])
        db.commit()
    return messages


def send_wall(path: Path, *, channels: dict[str, Callable[[str, str], bool]] | None = None,
              now: datetime | None = None, matches: Callable[[Path, datetime], list] | None = None) -> list[str]:
    """Alert on watched stocks passing the wall bounce check on today's bars, once a day per ticker."""
    from trade_ideas.edge import wall_bounce

    cfg = wall_bounce.config()
    if not (settings.alerts()["enabled"] and cfg["alert"]):
        return []
    moment = now or datetime.now(timezone.utc)
    local = pd.Timestamp(moment).tz_convert(wall_bounce.NY)
    if local.weekday() >= 5 or not (str(cfg["alert_from"]) <= local.strftime("%H:%M") <= str(cfg["alert_until"])):
        return []  # outside the session window: nothing live to scan
    if matches is None:
        matches = lambda p, m: wall_bounce.live(p, now=pd.Timestamp(m), refresh=True)  # noqa: E731
    found = matches(path, moment)
    if not found:
        return []
    day = local.strftime("%Y-%m-%d")
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        done = {r[0] for r in db.execute("SELECT ticker FROM wall_alerts WHERE day = ?", (day,))}
    fresh = [(s, c) for s, c in found if s not in done]
    if not fresh:
        return []
    if channels is None:
        channels = delivery_channels()
    messages = [wall_bounce.message(s, c) for s, c in fresh]
    title = "Wall bounce: " + ", ".join(s for s, _ in fresh)
    delivered = [name for name, deliver in channels.items() if _deliver(deliver, title[:120], "\n".join(messages))]
    if not delivered:
        return []  # nothing went out: the next run tries again
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        db.executemany("INSERT OR IGNORE INTO wall_alerts (ticker, day, message, channels, at) VALUES (?,?,?,?,?)",
                       [(s, day, m, ",".join(delivered), moment.isoformat(timespec="seconds"))
                        for (s, _), m in zip(fresh, messages)])
        db.commit()
    return messages


def send_trades(path: Path, *, channels: dict[str, Callable[[str, str], bool]] | None = None,
                watch: Callable[[Path], Any] | None = None) -> list[str]:
    """Alert on what needs you on your journal trades (entry reached, stop or target hit, earnings while held, a
    short into strength), once per trade and kind. Auto-journaled picks you never took don't alert."""
    if not (settings.alerts()["enabled"] and settings.alerts().get("trades", True)):
        return []
    if watch is None:
        from trade_ideas.edge import journal_watch

        watch = journal_watch.check
    items = watch(path).items
    if not items:
        return []
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        done = {(r[0], r[1]) for r in db.execute("SELECT trade_id, kind FROM trade_alerts")}
    fresh = [i for i in items if (i.trade_id, i.kind) not in done]
    if not fresh:
        return []
    if channels is None:
        channels = delivery_channels()
    from trade_ideas.edge import journal_watch

    messages = [journal_watch.message(i) for i in fresh]
    title = "Your trades: " + ", ".join(f"{i.ticker} {TRADE_WORDS.get(i.kind, i.kind)}" for i in fresh)
    body = "\n".join(messages) + "\n\nOpen Journal > Paper trades to close or update them."
    delivered = [name for name, deliver in channels.items() if _deliver(deliver, title[:120], body)]
    if not delivered:
        return []  # nothing went out: the next run tries again
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        db.executemany("INSERT OR IGNORE INTO trade_alerts (trade_id, kind, message, channels, at) VALUES (?,?,?,?,?)",
                       [(i.trade_id, i.kind, m, ",".join(delivered), medallion.utc_now()) for i, m in zip(fresh, messages)])
        db.commit()
    return messages


TRADE_WORDS = {"stop": "stop hit", "target": "target hit", "entry": "at entry", "earnings": "earnings ahead",
               "short": "short into strength"}


def recent(path: Path, limit: int = 50) -> pd.DataFrame:
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        return pd.read_sql_query(
            "SELECT created_at, ticker, message, channels FROM idea_alerts ORDER BY created_at DESC LIMIT ?",
            db, params=(limit,),
        )
