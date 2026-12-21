"""Review TradingView ideas for the Gemini ranking, like the X and Stocktwits reviews (stocktwits_rankings.py).

Each idea from the authors you follow (`tv_ideas`) is read once by the same local Ollama reviewer, with the same
prompt and the same rule that every field is a verbatim quote from the idea (its title and description). Two things
come from TradingView itself instead of the model, because TradingView states them as data:

* **ticker**: the idea's symbol (e.g. NVDA from NASDAQ:NVDA);
* **direction**: the author's own Long or Short label, when the model found no direction quote. It earns the
  same 15 points a quoted direction does, so a labelled idea with an entry, a target and a stop scores like a post
  that wrote all four.

`top_ideas` returns reviewed ideas in the same shape as `stocktwits_rankings.top_ideas`, for
`combined_rankings.consolidate`. A review is redone when the review rules change (`REVIEW_VERSION`).
"""

from __future__ import annotations

from contextlib import closing
from pathlib import Path
from typing import Any, Callable

from trade_ideas.core import extractors
from trade_ideas.core import medallion
from trade_ideas.edge import setups
from trade_ideas.stocktwits import stocktwits_rankings as review_rules
from trade_ideas.tradingview import tv_scraper

SOURCE = "tradingview"
REVIEW_VERSION = review_rules.REVIEW_VERSION
LABEL_POINTS = 15  # what a quoted direction earns in review_quotes

_SCHEMA = """
CREATE TABLE IF NOT EXISTS tv_ranking_reviews (
    idea_id         TEXT PRIMARY KEY REFERENCES tv_ideas(id),
    review_version  TEXT NOT NULL,
    model           TEXT,
    score           INTEGER,
    direction_quote TEXT,
    entry_quote     TEXT,
    target_quote    TEXT,
    stop_quote      TEXT,
    thesis_quote    TEXT,
    reviewed_at     TEXT NOT NULL,
    error           TEXT
);
"""


def ensure_schema(db) -> None:
    tv_scraper.ensure_schema(db)
    db.executescript(_SCHEMA)


def body(title: str | None, text: str | None) -> str:
    """What the reviewer reads: the idea's title, then its description."""
    return "\n".join(x for x in (title, text) if x)


def apply_label(review: review_rules.Review, label: str | None) -> tuple[int, str | None]:
    """(score, direction): the model's direction quote, else the author's Long / Short label with its points."""
    if review.direction or label not in ("long", "short"):
        return review.score, review.direction
    return min(review.score + LABEL_POINTS, 100), label


def pending(path: Path, *, limit: int, since: str | None = None) -> list[dict[str, Any]]:
    """Ideas naming a ticker with no review under the current rules, newest first."""
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        rows = db.execute(
            "SELECT i.id, i.title, i.text, i.direction FROM tv_ideas i "
            "LEFT JOIN tv_ranking_reviews r ON r.idea_id = i.id AND r.review_version = ? "
            "WHERE i.ticker IS NOT NULL AND r.idea_id IS NULL "
            + ("AND COALESCE(i.published_at, i.scraped_at) >= ? " if since else "")
            + "ORDER BY COALESCE(i.published_at, i.scraped_at) DESC LIMIT ?",
            (REVIEW_VERSION, *([since] if since else []), limit)).fetchall()
    return [{"id": r[0], "title": r[1], "text": r[2], "direction": r[3]} for r in rows]


def review(path: Path, *, limit: int = 100, since: str | None = None,
           reviewer: Any = None, model: str | None = None,
           log: Callable[[str], None] = lambda _m: None) -> dict[str, int]:
    """Review up to `limit` unreviewed ideas with the local reviewer; returns {"reviewed", "failed", "left"}.

    A per-idea failure (bad model output) is saved with its error so it isn't retried every run; a reviewer that
    can't be reached stops the run and raises, so the next run tries again."""
    todo = pending(path, limit=limit, since=since)
    if not todo:
        return {"reviewed": 0, "failed": 0, "left": 0}
    if reviewer is None:
        _, model = extractors.resolve_settings("ollama", model)
        reviewer = review_rules.LocalReviewer(model)
    name = model or getattr(reviewer, "model", None)
    reviewed = failed = 0
    for number, idea in enumerate(todo, start=1):
        log(f"Reviewing TradingView idea {number} of {len(todo)}…")
        text = body(idea["title"], idea["text"])
        try:
            found = reviewer.review(text)
        except extractors.ExtractionError as error:
            if not getattr(error, "per_post", False):
                raise
            _save(path, idea["id"], name, None, error=str(error)[:300])
            failed += 1
            continue
        _save(path, idea["id"], name, found, label=idea["direction"])
        reviewed += 1
    left = len(pending(path, limit=10_000, since=since))
    return {"reviewed": reviewed, "failed": failed, "left": left}


def _save(path: Path, idea_id: str, model: str | None, found: review_rules.Review | None, *,
          label: str | None = None, error: str | None = None) -> None:
    if found is None:
        fields: tuple = (None, None, None, None, None, None)
    else:
        score, direction = apply_label(found, label)
        fields = (score, direction, found.entry, found.target, found.stop, found.thesis)
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        db.execute(
            "INSERT OR REPLACE INTO tv_ranking_reviews (idea_id, review_version, model, score, direction_quote, "
            "entry_quote, target_quote, stop_quote, thesis_quote, reviewed_at, error) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (idea_id, REVIEW_VERSION, model, *fields, medallion.utc_now(), error))
        db.commit()


def top_ideas(path: Path, *, limit: int, start_date: str | None = None, end_date: str | None = None,
              tickers: list[str] | tuple[str, ...] | None = None) -> list[dict[str, Any]]:
    """Reviewed ideas in the window (market days of their publish time), best score first, in the shape of
    `stocktwits_rankings.top_ideas`."""
    wanted = set(review_rules._normalize_tickers(tickers))
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        rows = db.execute(
            "SELECT i.id, r.score, i.ticker, r.direction_quote, r.entry_quote, r.target_quote, r.stop_quote, "
            "r.thesis_quote, i.title, i.text, i.author, i.url, COALESCE(i.published_at, i.scraped_at), i.scraped_at "
            "FROM tv_ranking_reviews r JOIN tv_ideas i ON i.id = r.idea_id "
            "WHERE r.review_version = ? AND r.error IS NULL AND r.score IS NOT NULL",
            (REVIEW_VERSION,)).fetchall()
    out = []
    for (idea_id, score, ticker, direction, entry, target, stop, thesis, title, text, author, url, created,
         scraped) in rows:
        day = medallion.market_date(created, scraped)
        if (start_date and day < start_date) or (end_date and day > end_date):
            continue
        symbol = setups.normalize_symbol(ticker)
        if wanted and symbol not in wanted:
            continue
        out.append({"message_id": idea_id, "score": int(score), "ticker": symbol, "direction": direction,
                    "entry": entry, "target": target, "stop": stop, "thesis": thesis or title,
                    "text": body(title, text), "author": author, "url": url, "created_at": created,
                    "market_date": day})
    out.sort(key=lambda i: i["created_at"] or "", reverse=True)  # newest first among equal scores
    out.sort(key=lambda i: -i["score"])
    return out[:limit]


def counts(path: Path) -> dict[str, int]:
    """{"ideas": with a ticker, "reviewed": under the current rules, "failed"} for status lines."""
    with closing(medallion.connect(path)) as db:
        ensure_schema(db)
        ideas = db.execute("SELECT COUNT(*) FROM tv_ideas WHERE ticker IS NOT NULL").fetchone()[0]
        reviewed, failed = db.execute(
            "SELECT COALESCE(SUM(error IS NULL), 0), COALESCE(SUM(error IS NOT NULL), 0) FROM tv_ranking_reviews "
            "WHERE review_version = ?", (REVIEW_VERSION,)).fetchone()
    return {"ideas": int(ideas), "reviewed": int(reviewed), "failed": int(failed)}
