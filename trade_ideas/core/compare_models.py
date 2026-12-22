"""Compare LLM providers/models on your own stored posts.

1. Export a labeling sheet:   python -m trade_ideas.core.compare_models sample --n 50
2. Fill the label_* columns in eval/labels.csv (Excel is fine).
3. Score candidates:          python -m trade_ideas.core.compare_models run --models openai:gpt-4o-mini anthropic gemini
4. Publish the scores:        add --markdown docs/model_comparison.md to step 3 (scores only, no post text)

Models are given as provider[:model]; omit the model for the provider default.
Rows without a label_is_tip still get predictions and model-agreement stats.
"""

from __future__ import annotations

import argparse
import csv
import random
import sqlite3
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

from trade_ideas.core import extractors
from trade_ideas.core import medallion
from trade_ideas.core import settings

LABELS_PATH = settings.ROOT / "eval" / "labels.csv"
PREDICTIONS_PATH = settings.ROOT / "eval" / "predictions.csv"
LABEL_FIELDS = [
    "tweet_id", "url", "text",
    "label_is_tip", "label_ticker", "label_sentiment", "label_level",
    "current_is_tip", "current_ticker", "current_sentiment",
]
PREDICTION_FIELDS = [
    "tweet_id", "model", "is_tip", "ticker", "sentiment", "level", "thesis", "error", "seconds",
]


@dataclass(frozen=True)
class Post:
    id: str
    text: str


@dataclass
class Prediction:
    tip: extractors.TradeTip | None
    seconds: float
    error: str = ""


def parse_bool(value: str | None) -> bool | None:
    """Read a hand-entered yes/no label; blank or unrecognized means unlabeled."""
    text = (value or "").strip().lower()
    if text in {"1", "y", "yes", "true", "t", "tip"}:
        return True
    if text in {"0", "n", "no", "false", "f"}:
        return False
    return None


def normalize(value: str | None) -> str | None:
    cleaned = medallion.clean_text(value)
    return cleaned.lower() if cleaned else None


def levels_match(label: str | None, predicted: str | None) -> bool:
    a, b = normalize(label), normalize(predicted)
    if a is None or b is None:
        return a is b
    return a in b or b in a


# ----------------------------------------------------------------------- sample


def sample_rows(database: sqlite3.Connection, count: int, seed: int) -> list[dict]:
    """A balanced sample of stored posts (half currently flagged as tips, half not)."""
    rows = database.execute(
        "SELECT b.tweet_id, b.url, b.text, s.is_trading_tip, s.ticker, s.sentiment "
        "FROM bronze_tweets b JOIN silver_tips s ON s.tweet_id = b.tweet_id WHERE b.text <> ''"
    ).fetchall()
    tips = [row for row in rows if row[3]]
    others = [row for row in rows if not row[3]]
    rng = random.Random(seed)
    rng.shuffle(tips)
    rng.shuffle(others)
    half = count // 2
    chosen = tips[: count - min(half, len(others))] + others[:half]
    rng.shuffle(chosen)
    return [
        {
            "tweet_id": tweet_id, "url": url, "text": " ".join(text.split()),
            "label_is_tip": "", "label_ticker": "", "label_sentiment": "", "label_level": "",
            "current_is_tip": "yes" if is_tip else "no", "current_ticker": ticker or "",
            "current_sentiment": sentiment or "",
        }
        for tweet_id, url, text, is_tip, ticker, sentiment in chosen[:count]
    ]


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


# ------------------------------------------------------------------------ score


def score_model(labels: list[dict], predictions: dict[str, Prediction]) -> dict:
    """Accuracy of one model against hand labels (only rows with label_is_tip)."""
    tp = fp = fn = tn = 0
    ticker_ok = sentiment_ok = level_ok = tips = 0
    for row in labels:
        truth = parse_bool(row.get("label_is_tip"))
        prediction = predictions.get(row["tweet_id"])
        if truth is None or prediction is None or prediction.tip is None:
            continue
        guess = prediction.tip.is_trading_tip
        tp += truth and guess
        fp += (not truth) and guess
        fn += truth and not guess
        tn += (not truth) and not guess
        if truth and guess:
            tips += 1
            tip = prediction.tip
            ticker_ok += medallion.clean_ticker(tip.ticker) == medallion.clean_ticker(row.get("label_ticker"))
            sentiment_ok += tip.sentiment == normalize(row.get("label_sentiment"))
            level_ok += levels_match(row.get("label_level"), tip.entry_or_level)

    scored = tp + fp + fn + tn
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    if precision and recall:
        f1 = 2 * precision * recall / (precision + recall)
    elif tp + fp + fn > 0:
        f1 = 0.0
    else:
        f1 = None
    return {
        "scored": scored,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "ticker_acc": ticker_ok / tips if tips else None,
        "sentiment_acc": sentiment_ok / tips if tips else None,
        "level_acc": level_ok / tips if tips else None,
        "failures": sum(1 for p in predictions.values() if p.tip is None),
        "avg_seconds": (
            sum(p.seconds for p in predictions.values()) / len(predictions) if predictions else None
        ),
    }


def agreement(a: dict[str, Prediction], b: dict[str, Prediction]) -> float | None:
    """Share of posts where two models agree on is_trading_tip."""
    shared = [i for i in a if i in b and a[i].tip is not None and b[i].tip is not None]
    if not shared:
        return None
    return sum(a[i].tip.is_trading_tip == b[i].tip.is_trading_tip for i in shared) / len(shared)


# -------------------------------------------------------------------------- run


def parse_model_spec(spec: str) -> tuple[str, str]:
    provider, _, model = spec.partition(":")
    return extractors.resolve_settings(provider, model or None) if provider else extractors.resolve_settings()


def predict(extractor: extractors.TipExtractor, posts: list[Post], workers: int) -> dict[str, Prediction]:
    def one(post: Post) -> tuple[str, Prediction]:
        started = time.perf_counter()
        try:
            return post.id, Prediction(extractor.extract(post), time.perf_counter() - started)
        except Exception as exc:  # one bad post must not abort the comparison
            return post.id, Prediction(None, time.perf_counter() - started, str(exc))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return dict(pool.map(one, posts))


def fmt(value: float | None, percent: bool = True) -> str:
    if value is None:
        return "-"
    return f"{value:.0%}" if percent else f"{value:.1f}"


def results_markdown(
    labels: list[dict], results: dict[str, dict[str, Prediction]], posts: int, labeled: int, when: str
) -> str:
    """A publishable score table: model names and scores only, never the posts' text."""
    lines = [
        "# Model comparison: is this post a trade idea?",
        "",
        f"Run on {when} with `trade_ideas/core/compare_models.py`: {posts} stored posts, "
        f"{labeled} of them hand-labelled. Every model gets the same prompt and output schema.",
        "",
        "| Model | Scored | Precision | Recall | F1 | Ticker | Sentiment | Level | Failures | Seconds per post |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, predictions in results.items():
        s = score_model(labels, predictions)
        lines.append(
            f"| {label} | {s['scored']} | {fmt(s['precision'])} | {fmt(s['recall'])} | {fmt(s['f1'])} "
            f"| {fmt(s['ticker_acc'])} | {fmt(s['sentiment_acc'])} | {fmt(s['level_acc'])} "
            f"| {s['failures']} | {fmt(s['avg_seconds'], percent=False)} |"
        )
    lines += [
        "",
        "Precision, recall and F1 are for spotting a trade idea. Ticker, sentiment and level are the share of "
        "correctly spotted ideas where that field was also right. A dash means there was nothing to score.",
    ]
    if labeled == 0:
        lines += ["", "No hand labels yet, so these rows show speed and failures only."]
    return "\n".join(lines) + "\n"


def cmd_sample(args: argparse.Namespace) -> int:
    if args.out.exists() and not args.force:
        print(f"{args.out} already exists; refusing to overwrite your labels (use --force).", file=sys.stderr)
        return 1
    with closing(medallion.connect(args.db)) as database:
        medallion.init_schema(database)
        rows = sample_rows(database, args.n, args.seed)
    if not rows:
        print("No stored posts with text yet. Run the scraper first.", file=sys.stderr)
        return 1
    write_csv(args.out, LABEL_FIELDS, rows)
    print(f"Wrote {len(rows)} posts to {args.out}.")
    print("Fill label_is_tip (yes/no); for tips also label_ticker, label_sentiment "
          "(bullish/bearish/neutral) and label_level. 'current_*' is the existing model's guess, "
          "shown for convenience only; correct it where it's wrong.")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    if not args.labels.exists():
        print(f"{args.labels} not found. Run: python -m trade_ideas.core.compare_models sample", file=sys.stderr)
        return 1
    rows = read_csv(args.labels)
    if args.limit is not None:
        rows = rows[: args.limit]
    posts = [Post(row["tweet_id"], row["text"]) for row in rows if row.get("text", "").strip()]
    labeled = sum(parse_bool(row.get("label_is_tip")) is not None for row in rows)

    results: dict[str, dict[str, Prediction]] = {}
    seen_specs: set[tuple[str, str]] = set()
    for spec in args.models:
        try:
            provider, model = parse_model_spec(spec)
        except ValueError as exc:
            print(f"Skipping {spec}: {exc}", file=sys.stderr)
            continue
        if (provider, model) in seen_specs:
            continue
        seen_specs.add((provider, model))
        if key := extractors.missing_key(provider):
            print(f"Skipping {provider}:{model}: set {key}.", file=sys.stderr)
            continue
        try:
            extractor = extractors.build_extractor(provider, model)
        except ImportError as exc:
            print(f"Skipping {provider}:{model}: SDK not installed ({exc}).", file=sys.stderr)
            continue
        print(f"Running {extractor.label} on {len(posts)} posts...", flush=True)
        results[extractor.label] = predict(extractor, posts, args.workers)
    if not results:
        print("No models ran.", file=sys.stderr)
        return 1

    write_csv(
        args.out,
        PREDICTION_FIELDS,
        [
            {
                "tweet_id": post_id, "model": label,
                "is_tip": prediction.tip.is_trading_tip if prediction.tip else "",
                "ticker": (prediction.tip.ticker if prediction.tip else "") or "",
                "sentiment": (prediction.tip.sentiment if prediction.tip else "") or "",
                "level": (prediction.tip.entry_or_level if prediction.tip else "") or "",
                "thesis": (prediction.tip.thesis if prediction.tip else "") or "",
                "error": prediction.error, "seconds": f"{prediction.seconds:.2f}",
            }
            for label, predictions in results.items()
            for post_id, prediction in predictions.items()
        ],
    )

    print(f"\n{len(posts)} posts, {labeled} hand-labeled.")
    header = f"{'model':<40}{'scored':>7}{'prec':>6}{'recall':>8}{'F1':>6}{'ticker':>8}{'sent.':>7}{'level':>7}{'fail':>6}{'s/post':>8}"
    print(header)
    print("-" * len(header))
    for label, predictions in results.items():
        s = score_model(rows, predictions)
        print(
            f"{label:<40}{s['scored']:>7}{fmt(s['precision']):>6}{fmt(s['recall']):>8}{fmt(s['f1']):>6}"
            f"{fmt(s['ticker_acc']):>8}{fmt(s['sentiment_acc']):>7}{fmt(s['level_acc']):>7}"
            f"{s['failures']:>6}{fmt(s['avg_seconds'], percent=False):>8}"
        )
    if labeled == 0:
        print("\nNo hand labels yet, so accuracy can't be scored; showing agreement only.")
    if len(results) > 1:
        print("\nAgreement on 'is a trading tip':")
        for (name_a, a), (name_b, b) in combinations(results.items(), 2):
            print(f"  {name_a} vs {name_b}: {fmt(agreement(a, b))}")
    print(f"\nPer-post predictions: {args.out}")
    markdown = getattr(args, "markdown", None)
    if markdown:
        markdown.parent.mkdir(parents=True, exist_ok=True)
        when = time.strftime("%Y-%m-%d")
        markdown.write_text(results_markdown(rows, results, len(posts), labeled, when), encoding="utf-8")
        print(f"Score table for publishing: {markdown}")
    return 0


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def _nonnegative_int(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be non-negative")
    return number


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--db", type=Path, default=settings.database_path())
    commands = parser.add_subparsers(dest="command", required=True)

    sample = commands.add_parser("sample", help="export a labeling sheet from stored posts")
    sample.add_argument("--n", type=_positive_int, default=50)
    sample.add_argument("--seed", type=int, default=1)
    sample.add_argument("--out", type=Path, default=LABELS_PATH)
    sample.add_argument("--force", action="store_true", help="overwrite an existing labels file")
    sample.set_defaults(handler=cmd_sample)

    run = commands.add_parser("run", help="run models on the labeling sheet and score them")
    run.add_argument("--models", nargs="+", required=True, metavar="PROVIDER[:MODEL]")
    run.add_argument("--labels", type=Path, default=LABELS_PATH)
    run.add_argument("--out", type=Path, default=PREDICTIONS_PATH)
    run.add_argument("--limit", type=_nonnegative_int, help="only use the first N rows")
    run.add_argument("--workers", type=_positive_int, default=4)
    run.add_argument(
        "--markdown", type=Path, help="also write the score table as Markdown, e.g. docs/model_comparison.md"
    )
    run.set_defaults(handler=cmd_run)

    args = parser.parse_args()
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
