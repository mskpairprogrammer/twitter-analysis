---
name: change-database-schema
description: Change the SQLite schema, views or migrations for the X (medallion.py) or Stocktwits (stocktwits_store.py) data. Use when adding a column, table or gold view, or when dashboards read a column that does not exist yet.
---

# Change the database schema

One SQLite file (`seen_tweets.db`, WAL mode) holds both sources. The dashboard calls the schema setup on every refresh while a scraper may be writing, so setup must be a cheap read once the schema is current.

## X data: `trade_ideas/core/medallion.py`

Layers: `bronze_tweets` (raw), `silver_tips` (analyzed), gold views (`gold_ticker_daily`, `gold_author_daily`, `gold_daily_overview`), `runs`, plus `seen_tweets` for dedup.

1. Edit `_TABLES`, `_INDEXES` or `_VIEWS`. Views are dropped and recreated; tables use `CREATE TABLE IF NOT EXISTS`.
2. For a new column on an existing table, add it in `_migrate` (`ALTER TABLE ... ADD COLUMN`) and backfill, because old databases already have the table.
3. **Bump `SCHEMA_VERSION`**. Setup is skipped when `PRAGMA user_version` is already current, so without a bump nothing changes on existing databases.

## Stocktwits data: `trade_ideas/stocktwits/stocktwits_store.py`

Tables `st_meta`, `st_messages`, `st_prices`, `st_syncs`; views `gold_st_symbol_daily`, `gold_st_author_daily` (same column shape as the X gold views so the dashboard helpers work on both).

1. Edit `_SCHEMA`.
2. **Bump `ST_SCHEMA_VERSION`** (stored in `st_meta`). Add any new table or view to `_SCHEMA_MARKERS`.
3. Keep the gold view columns (`market_date`, `ticker`/`author`, `tips`, `bullish`, `bearish`, `neutral`, `net_sentiment`) compatible with `trade_ideas/core/analytics.py`.

## Rules

- Never write `ALTER`/`DROP` outside the migration path, and never edit the real `seen_tweets.db` while testing. Back it up first (Admin page purge makes `seen_tweets.db.bak-<timestamp>`).
- Edit each SQL statement once; do not leave old and new lines side by side (a past partial edit broke `trade_ideas/stocktwits/stocktwits_store.py` that way).
- Add a test that opens an **older-shaped** in-memory database, runs the setup, and checks the new column or view (see `test_ensure_schema_upgrades_preexisting_unversioned_db` in `tests/test_stocktwits.py` the migration test `test_old_database_is_migrated_and_dated` in `tests/test_medallion.py`).
- Update the data-model table in `README.md`.
