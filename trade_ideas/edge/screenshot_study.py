"""Read your own trading screenshots with the local vision model, to learn how you actually trade.

A folder of screenshots (Snagit names them ``YYYY-MM-DD_HH-MM-SS_[TICKER_]kind.png``) is read once, image by
image, by the local Ollama vision model (``[taste] vision_model``, qwen2.5vl:7b): nothing leaves this PC.

* Broker order screens (filled orders, order confirmations, order tickets) become order rows: time, side,
  open/close, symbol, stock or option, strike, expiry, price. These are your real trades.
* Every other screenshot (Bookmap, TradingView, thinkorswim charts, option chains, ...) becomes a short
  description: tool, ticker, timeframe, studies, marked levels, what you drew, and the setup being marked.
  The 7B model can't reliably judge CVD against price or the bias (it got a Bookmap divergence backwards in
  a test), so it isn't asked; the direction of your trades comes from the order screens.

Results go to ``trading_shots`` in the app database (git-ignored). The run is resumable: a screenshot
already read is skipped, so stop it any time and start it again. The folder is given on the command line,
never stored in config (the repository is public):

    python -m trade_ideas.edge.screenshot_study read "C:/path/to/screenshots" [--limit 50]
    python -m trade_ideas.edge.screenshot_study status
    python -m trade_ideas.edge.screenshot_study fills [--csv out.csv]
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import re
import time
import urllib.error
import urllib.request
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from trade_ideas.core import medallion, settings
from trade_ideas.taste import images

ORDER_KINDS = ("filled-orders", "order-confirmation", "order-entry")
ORDER_SIDE = 1600   # order screens are wide strips of small text: keep them sharp
CHART_SIDE = 1280   # longest side of a chart sent to the model (a 7B model reads ~10 s per chart at this size)

SCHEMA = """
CREATE TABLE IF NOT EXISTS trading_shots (
    file TEXT PRIMARY KEY,          -- file name inside the folder
    taken_at TEXT,                  -- from the file name, local time
    name_ticker TEXT,               -- ticker from the file name ('' when none)
    name_kind TEXT,                 -- what Snagit called it: bookmap, tradingview, filled-orders, ...
    kind TEXT NOT NULL,             -- 'orders' or 'chart'
    status TEXT NOT NULL,           -- 'ok' or 'failed'
    model TEXT,
    data TEXT,                      -- the model's JSON
    error TEXT,
    seconds REAL,
    at TEXT NOT NULL
)
"""

ORDER_PROMPT = """This is a screenshot from a broker (thinkorswim): filled orders, an order confirmation, an order ticket,
or the Monitor tab with positions. Use only what is visible; never guess a number. Quantities may be blanked out.
"orders": only rows listed under Filled Orders, an order confirmation or an order ticket (empty if there are none;
a position is not an order). "positions": open positions from a position statement, one row per stock or option
line (empty if none are shown). Keep it short: no account numbers, totals or news.
Return JSON: {"screen": "filled orders" | "order confirmation" | "order entry" | "positions" | "other",
 "orders": [{"time": "M/D/YY HH:MM:SS or empty", "side": "BUY|SELL", "pos_effect": "TO OPEN|TO CLOSE|",
 "symbol": "", "type": "STOCK|CALL|PUT", "strike": number or null, "exp": "", "price": number or null,
 "status": "filled|working|canceled|"}],
 "positions": [{"symbol": "", "type": "STOCK|CALL|PUT", "strike": number or null, "exp": "",
 "side": "long|short", "cost": number or null}]}"""

CHART_PROMPT = """This is a trader's screenshot of a chart or order-flow tool (TradingView, thinkorswim, Bookmap,
an option chain, Stocktwits, an AI answer, ...). Describe what the trader was looking at, using only what is
visible; leave a field empty rather than guess.
Return JSON: {"tool": "bookmap|tradingview|thinkorswim|option chain|stocktwits|other",
 "ticker": "", "timeframe": "the chart's bar interval if it is shown (e.g. 1m, 5m, 1h, 1D), else empty",
 "price": number or null, "trend": "up|down|sideways|",
 "studies": ["indicators or drawings actually visible, e.g. CVD, VWAP, volume profile, fibonacci, order block, CHoCH, BOS, FVG, MACD, TTM squeeze, trendline, support/resistance, heatmap"],
 "levels": [{"price": number, "label": "what the line or zone marks"}],
 "annotations": "arrows, boxes, circles or text the trader drew, and what each points at; empty if none",
 "setup": "one short sentence: the setup the trader seems to be marking"}"""

_NAME = re.compile(r"^(\d{4}-\d{2}-\d{2})_(\d{2})-(\d{2})-(\d{2})_(.+)$")
_TICKER = re.compile(r"^([A-Z]{1,5})_(.+)$")


def ensure_schema(db) -> None:
    db.executescript(SCHEMA)


def parse_name(name: str) -> dict[str, str]:
    """Date, ticker and kind from a Snagit file name; blanks when the name doesn't follow the pattern."""
    stem = Path(name).stem
    match = _NAME.match(stem)
    if not match:
        return {"taken_at": "", "name_ticker": "", "name_kind": stem.lower()}
    day, hh, mm, ss, rest = match.groups()
    ticker, kind = "", rest
    if tick := _TICKER.match(rest):
        ticker, kind = tick.groups()
    return {"taken_at": f"{day} {hh}:{mm}:{ss}", "name_ticker": ticker, "name_kind": kind.lower()}


def kind_of(name_kind: str) -> str:
    return "orders" if any(k in name_kind for k in ORDER_KINDS) else "chart"


def _png(path: Path, side: int) -> str:
    from PIL import Image

    with Image.open(path) as image:
        picture = image.convert("RGB")
    picture.thumbnail((side, side))
    out = io.BytesIO()
    picture.save(out, format="PNG")
    return base64.b64encode(out.getvalue()).decode("ascii")


def ask_ollama(model: str, prompt: str, image_b64: str, *, opener: Callable[..., Any] = urllib.request.urlopen) -> dict:
    """One JSON answer from the local vision model (retried once fresh if the model loops)."""
    for attempt in range(2):
        body = json.dumps({
            "model": model, "stream": False, "format": "json",
            "messages": [{"role": "user", "content": prompt, "images": [image_b64]}],
            "options": {"temperature": 0, "repeat_penalty": 1.1, "num_predict": 1500},
        }).encode("utf-8")
        request = urllib.request.Request(f"{images._ollama_root()}/api/chat", data=body,
                                         headers={"Content-Type": "application/json"})
        try:
            with opener(request, timeout=600) as response:
                text = (json.loads(response.read()).get("message") or {}).get("content") or ""
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", "replace") if error.fp else ""
            if "repeat limit" not in detail or attempt:
                raise
            images.unload(model, opener=opener)
            continue
        return json.loads(text)
    raise ValueError("no answer from the vision model")  # pragma: no cover


def pending(path: Path, folder: Path) -> list[Path]:
    """Screenshots in `folder` not read yet: order screens first (your real trades), then oldest first.
    Failed ones are tried again."""
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        done = {r[0] for r in db.execute("SELECT file FROM trading_shots WHERE status = 'ok'")}
    files = sorted((p for p in folder.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg")),
                   key=lambda p: (kind_of(parse_name(p.name)["name_kind"]) != "orders", p.name))
    return [p for p in files if p.name not in done]


def read(path: Path, folder: Path, *, limit: int | None = None, model: str | None = None,
         ask: Callable[[str, str, str], dict] | None = None,
         log: Callable[[str], None] = print) -> dict[str, int]:
    """Read every screenshot not read yet; each result is saved as soon as it's made."""
    model = model or str(settings.taste().get("vision_model") or "qwen2.5vl:7b")
    ask = ask or ask_ollama
    todo = pending(path, folder)
    total = len(todo)
    if limit:
        todo = todo[:limit]
    counts = {"ok": 0, "failed": 0, "left": total - len(todo)}
    started = time.time()
    for number, file in enumerate(todo, 1):
        meta = parse_name(file.name)
        kind = kind_of(meta["name_kind"])
        began = time.time()
        data, error, status = None, None, "ok"
        try:
            image = _png(file, ORDER_SIDE if kind == "orders" else CHART_SIDE)
            data = ask(model, ORDER_PROMPT if kind == "orders" else CHART_PROMPT, image)
        except Exception as exc:  # noqa: BLE001 - one bad image never stops the run
            status, error = "failed", f"{type(exc).__name__}: {exc}"[:500]
        seconds = round(time.time() - began, 1)
        with closing(medallion.connect(path)) as db:
            ensure_schema(db)
            db.execute(
                "INSERT OR REPLACE INTO trading_shots (file, taken_at, name_ticker, name_kind, kind, status, model,"
                " data, error, seconds, at) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (file.name, meta["taken_at"], meta["name_ticker"], meta["name_kind"], kind, status, model,
                 json.dumps(data) if data is not None else None, error, seconds,
                 datetime.now(timezone.utc).isoformat(timespec="seconds")))
            db.commit()
        counts[status] += 1
        rate = (time.time() - started) / number
        log(f"[{number}/{len(todo)}] {file.name}: {status} in {seconds:.0f}s"
            f"{' - ' + error if error else ''} (about {rate * (len(todo) - number) / 60:.0f} min left)")
    return counts


def shots(path: Path) -> pd.DataFrame:
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        return pd.read_sql_query("SELECT * FROM trading_shots ORDER BY taken_at", db)


def _num(value) -> float | None:
    try:
        number = float(str(value).replace("$", "").replace(",", ""))
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


def _when(text: str, fallback: str) -> str:
    """'8/7/25 09:38:41' -> '2025-08-07 09:38:41'; the screenshot's own time when unreadable."""
    for fmt in ("%m/%d/%y %H:%M:%S", "%m/%d/%Y %H:%M:%S", "%m/%d/%y %H:%M", "%m/%d/%Y %H:%M"):
        try:
            return datetime.strptime(str(text).strip(), fmt).strftime("%Y-%m-%d %H:%M:%S")
        except ValueError:
            continue
    return fallback


def fills(path: Path) -> pd.DataFrame:
    """Every order row read from the order screens, one row per distinct order (the same fill shown on
    several screenshots counts once). Canceled and working orders are left out."""
    rows = []
    for shot in shots(path).itertuples():
        if shot.kind != "orders" or shot.status != "ok" or not shot.data:
            continue
        try:
            orders = (json.loads(shot.data) or {}).get("orders") or []
        except (ValueError, AttributeError):
            continue
        for order in orders:
            if not isinstance(order, dict):
                continue
            status = str(order.get("status") or "").lower()
            if status in ("canceled", "cancelled", "working"):
                continue
            side = str(order.get("side") or "").upper()
            symbol = str(order.get("symbol") or shot.name_ticker or "").upper().lstrip("$").strip()
            price = _num(order.get("price"))
            if side not in ("BUY", "SELL") or not symbol or price is None:
                continue
            kind = str(order.get("type") or "STOCK").upper()
            rows.append({
                "time": _when(order.get("time") or "", shot.taken_at),
                "symbol": symbol, "side": side,
                "effect": str(order.get("pos_effect") or "").upper(),
                "type": kind if kind in ("STOCK", "CALL", "PUT") else "STOCK",
                "strike": _num(order.get("strike")), "exp": str(order.get("exp") or ""),
                "price": price, "file": shot.file,
            })
    frame = pd.DataFrame(rows, columns=["time", "symbol", "side", "effect", "type", "strike", "exp", "price", "file"])
    if frame.empty:
        return frame
    key = ["time", "symbol", "side", "type", "strike", "price"]
    return frame.drop_duplicates(subset=key).sort_values("time").reset_index(drop=True)


def status(path: Path) -> dict[str, Any]:
    frame = shots(path)
    return {
        "read": int((frame.status == "ok").sum()),
        "failed": int((frame.status == "failed").sum()),
        "orders": int(((frame.kind == "orders") & (frame.status == "ok")).sum()),
        "charts": int(((frame.kind == "chart") & (frame.status == "ok")).sum()),
        "avg_seconds": round(float(frame.seconds.mean()), 1) if len(frame) else None,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("read", help="read screenshots not read yet")
    run.add_argument("folder", type=Path)
    run.add_argument("--limit", type=int, default=None)
    run.add_argument("--model", default=None)
    sub.add_parser("status", help="how many screenshots have been read")
    out = sub.add_parser("fills", help="the orders read from broker screens")
    out.add_argument("--csv", type=Path, default=None)
    args = parser.parse_args(argv)
    path = settings.database_path()
    if args.command == "read":
        if not args.folder.is_dir():
            parser.error(f"not a folder: {args.folder}")
        counts = read(path, args.folder, limit=args.limit, model=args.model,
                      log=lambda m: print(m, flush=True))
        print(f"Done: {counts['ok']} read, {counts['failed']} failed, {counts['left']} left for another run.")
    elif args.command == "status":
        print(status(path))
    else:
        frame = fills(path)
        if args.csv:
            frame.to_csv(args.csv, index=False)
            print(f"{len(frame)} orders written to {args.csv}")
        else:
            print(frame.to_string(index=False) if len(frame) else "No orders read yet.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
