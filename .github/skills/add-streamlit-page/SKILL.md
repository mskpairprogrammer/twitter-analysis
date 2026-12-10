---
name: add-streamlit-page
description: Add or modify a Streamlit page, tab, chart, table, or sidebar filter in the trading-tips app (app.py and the pages under trade_ideas/pages/, plus shared helpers in trade_ideas/ui/). Use when building new UI views, wiring multipage navigation, or writing Streamlit AppTest tests.
---

# Add or edit a Streamlit page

`app.py` is the multipage shell that switches between **X** (`trade_ideas/pages/x/dashboard.py`, `trade_ideas/pages/x/Admin.py`) and **Stocktwits** (`trade_ideas/pages/stocktwits/{feed,pulse,connection}.py`). Pages are run through `streamlit run app.py`, which puts the project folder on the import path.

## Steps

1. **Register new pages** in `app.py` under `SOURCES` with a unique `url_path`, title, and icon.
2. **Guard `st.set_page_config`**: `app.py` configures the page and sets `st.session_state["_app_shell"] = True` before calling `current.run()`. Any page that supports standalone execution must wrap its call in `if not st.session_state.get("_app_shell"):`.
3. **Resolve the database dynamically**: read via `dashboard.query()` / `dashboard.db_path()` / `stocktwits_ui.db_path()` (which call `settings.database_path()`). Never freeze `settings.database_path()` at module import time. After any write (sync, purge), call `dashboard.load.clear()` (or `st.cache_data.clear()`).
4. **Reuse shared UI helpers**:
   - Tables with persistent column ordering (`dashboard_prefs.json`): `dashboard.render_table("<unique_table_id>", frame, column_config=...)`.
   - Stacked clickable sentiment bars: `dashboard.build_sentiment_chart(top)` + `dashboard.parse_bar_selection(event)` (filter by `(ticker, sentiment)` and include a "Show all sentiments" toggle).
   - Timestamps: `analytics.format_timestamps(frame, cols, settings.display_timezone())` (12-hour CST/CDT by default).
   - Date filters: mirror `dashboard.choose_period()` / `stocktwits_ui.choose_period()` with `analytics.parse_query_params()` so `?start=YYYY-MM-DD&end=YYYY-MM-DD` bookmarks work.
5. **Cache live network calls**: wrap MCP/API reads in `@st.cache_data(ttl=60, show_spinner=False)` and call `.clear()` on Connect, Disconnect, or mutation buttons.

## Testing with `AppTest`

- Add tests to `tests/test_medallion.py` (X dashboard), `tests/test_admin.py` (Admin), or `tests/test_stocktwits.py` (`app.py` and Stocktwits pages).
- Use `st.rerun()`, never `st.rerun(scope="fragment")` (breaks `AppTest`).
- Always re-fetch widget handles from the `AppTest` instance after each `.run()`.
- `at.query_params["key"]` returns a `str` (not a list), and pandas 3.0 turns `None` string values into `NaN` (check with `pd.isna(...)`).
