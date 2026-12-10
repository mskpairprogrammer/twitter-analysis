---
name: add-llm-provider
description: Add or change an LLM provider or default model for trading-tip extraction. Use when asked to support a new provider (for example Mistral or Ollama), swap a retired model name, or change how provider/model settings are resolved.
---

# Add an LLM provider

All providers share one prompt (`SYSTEM_PROMPT`) and one schema (`TradeTip`) in `trade_ideas/core/extractors.py`, so results stay comparable. Do not fork either per provider.

## Steps

1. **Extractor class** in `trade_ideas/core/extractors.py`, next to `OpenAITipExtractor` / `AnthropicTipExtractor` / `GeminiTipExtractor`:
   - `__init__(self, model, client=None, timeout=DEFAULT_TIMEOUT)`: build the SDK client lazily (import inside `if client is None`), set `self.label = "<provider>:<model>"`.
   - `extract(self, tweet) -> TradeTip`: send `SYSTEM_PROMPT` plus `tweet.text`, request structured output, return a `TradeTip`.
2. **Errors** must be `ExtractionError`:
   - Output that is invalid, empty or refused for this post: `per_post=True` (the post is marked seen and skipped so it can't block later runs).
   - Timeouts, connection resets, rate limits, 5xx: `retryable=_is_retryable_exception(exc)` (the post stays unseen and is retried).
3. **Register** it in `PROVIDERS`: `Provider((<KEY_ENV>,), "<PROVIDER>_MODEL", <Class>)`.
4. **Defaults** go in `config.toml` under `[llm.models]` (never hard-code model names in Python).
5. **Dependencies**: add the SDK to `requirements.txt`.
6. **Docs**: add a row to the provider table in `README.md`.
7. **Tests** in `tests/test_providers.py`: inject a fake `client` and cover a good result, an invalid result (per-post) and a transient error (retryable).

## Model resolution order (do not change without updating README)

`--model` flag, then the provider's own variable (`OPENAI_MODEL`, ...), then `LLM_MODEL` (only for the selected provider), then `config.toml`.

Silver rows store the `provider:model` label, so a new provider appears in the dashboard and in `trade_ideas/core/compare_models.py` automatically once registered.
