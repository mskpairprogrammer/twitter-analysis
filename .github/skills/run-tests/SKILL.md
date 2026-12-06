---
name: run-tests
description: Run the x_trade_scraper test suite correctly. Use when asked to run, verify or fix tests, or when tests fail with import errors such as "cannot import name 'MCPError' from 'mcp'".
---

# Run the tests

Always use the project virtual environment. The global Python has an older `mcp` package, so `tests/test_stocktwits.py` fails to import there (`MCPError` only exists in `mcp>=2.3.0`).

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests          # full suite
.\.venv\Scripts\python.exe -m unittest tests.test_stocktwits      # one module
.\.venv\Scripts\python.exe -m unittest tests.test_medallion.<Class>.<test_name>
```

## Rules

- The suite makes no network or LLM calls and must not touch the real `seen_tweets.db`, the Task Scheduler job or `.env`. Use in-memory SQLite (`sqlite3.connect(":memory:")`) or temp files, and patch `settings` / `stocktwits_client.run` as the existing tests do.
- Browser tests need `playwright install chromium` once.
- Test files map to modules: `test_x_trade_scraper` (scraper), `test_providers` (extractors), `test_medallion` (storage), `test_admin` (admin_ops and the Admin page), `test_stocktwits` (client, store, pages), `test_settings`, `test_launcher`.
- Add tests to the matching existing file, only for behavior you introduce or fix.
- If dependencies are missing, run `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`.
