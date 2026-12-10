---
name: manage-stocktwits-mcp
description: Extend or modify the Stocktwits MCP client, OAuth loopback auth, sync pipeline, price snapshotting, or Stocktwits Streamlit pages (trade_ideas/stocktwits/, trade_ideas/ui/stocktwits_ui.py, trade_ideas/pages/stocktwits/). Use when adding a new Stocktwits MCP tool call, changing sync/retry behavior, or handling Stocktwits API payloads.
---

# Manage the Stocktwits MCP integration

Stocktwits runs over Streamable HTTP MCP with OAuth (`mcp>=2.3.0`, no browser automation). Tokens live in `stocktwits_oauth.json` (sensitive, git-ignored).

## Key modules and invariants

- **`trade_ideas/stocktwits/stocktwits_client.py`**:
  - Use `stocktwits_client.call(tool, **args)` for single tool calls or `stocktwits_client.run(work)` to reuse one `Session` across multiple calls.
  - `Session.call()` automatically retries rate limits (both `MCPError` and tool `is_error=True` rate-limit responses) and transient transport drops (`TimeoutError`, `ConnectionError`, WinError `10053`/`10054`/`10060`).
  - All client failures exposed to callers must raise `StocktwitsError` (or its subclass `NotConnectedError`).
  - `FileTokenStorage._save()` writes via `tempfile.mkstemp()` + atomic `replace()`. `_Loopback` only accepts `/callback` and must always be closed in `finally`.
- **`trade_ideas/stocktwits/stocktwits_store.py`**:
  - `sync_following()` acquires `_SYNC_LOCK`, calls `ensure_schema()` and `reap_stale_syncs()`, rejects overlapping `running` rows, and persists **each page as it arrives** via `on_page` so failures never drop already-fetched pages.
  - Guard cursor pagination (`_fetch_pages`) against missing/non-integer IDs and non-advancing cursors (`oldest_id >= max_id`).
  - Guard numeric inputs (`_finite_number`): in Python `isinstance(True, int)` is `True`, so explicitly reject `bool` and non-finite floats before storing in `st_prices`.
  - Deduplicate and uppercase `symbols` in `parse_message()`, and normalize symbols in `stocktwits_ui.messages_for()` (`UPPER(value)` + optional SQL `LIMIT`).
- **`trade_ideas/pages/stocktwits/`**:
  - Call `ui.require_connection()` at the top of pages needing auth (`feed.py`, `pulse.py`).
  - Treat every field in MCP JSON payloads as nullable (`price`, `change`, `bull_pct`, `watchers`, `volume` columns, `user.username`); never format `None` or build URLs with missing `username`/`id`.

## Rules

- Never read, print, or commit `stocktwits_oauth.json`.
- Test all client, store, and page changes in `tests/test_stocktwits.py` using `FakeSession`, patched `stocktwits_client.run`/`call`/`is_connected`, in-memory or temp SQLite, and `AppTest` (run with `.\.venv\Scripts\python.exe -m unittest tests.test_stocktwits`).
