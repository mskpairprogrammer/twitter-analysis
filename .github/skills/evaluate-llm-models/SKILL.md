---
name: evaluate-llm-models
description: Sample stored posts, score candidate LLM providers/models on precision, recall, F1, and field accuracy using compare_models.py, and promote the winner in config.toml. Use when benchmarking models, comparing providers, or deciding whether to switch the default extractor model.
---

# Evaluate and compare LLM models

`trade_ideas/core/compare_models.py` runs candidate models through the exact same `trade_ideas/core/extractors.py` pipeline (`SYSTEM_PROMPT` + `TradeTip` schema) on your own stored X posts so you can compare quality, agreement, and latency before switching defaults.

## Workflow

1. **Export a balanced sample** (50% currently flagged as tips, 50% non-tips) to `eval/labels.csv`:
   ```powershell
   .\.venv\Scripts\python.exe -m trade_ideas.core.compare_models sample --n 50
   ```
   `sample` refuses to overwrite an existing `eval/labels.csv` unless `--force` is passed.
2. **Hand-label** (optional, recommended): open `eval/labels.csv` (UTF-8 with BOM, Excel-friendly) and fill `label_is_tip` (`yes`/`no`), `label_ticker`, `label_sentiment`, and `label_level`. Leave rows blank to measure inter-model agreement without ground-truth labels.
3. **Run candidate models** (`provider` uses the `[llm.models]` default; `provider:model` tests a specific model):
   ```powershell
   .\.venv\Scripts\python.exe -m trade_ideas.core.compare_models run --models gemini openai:gpt-4o-mini anthropic
   ```
   - Useful flags: `--limit N` (quick smoke test), `--workers N` (default `4`), `--labels PATH`, `--out PATH` (default `eval/predictions.csv`).
   - `--markdown docs/model_comparison.md` also writes the score table as Markdown for the README. It holds model names and scores only, never post text, so it is safe to commit.
   - Models whose API key is missing from `.env` or whose SDK is not installed are skipped automatically.
4. **Inspect results**: review precision, recall, F1, ticker/sentiment/level accuracy, failure count, `s/post`, pairwise agreement, and per-post diffs in `eval/predictions.csv`.
5. **Promote the winner**: update `[llm] provider` and/or `[llm.models]` in `config.toml` (never hard-code model names in Python), then verify:
   ```powershell
   .\.venv\Scripts\python.exe -m unittest tests.test_settings tests.test_providers
   ```

## Rules

- Do not commit `eval/labels.csv` or `eval/predictions.csv` if they contain private feed text (keep `eval/` git-ignored or local).
- Keep `trade_ideas/core/compare_models.py` unit tests in `tests/test_providers.py` (`CompareTests`) using fake extractors and temp SQLite databases—never make live LLM calls in tests.
