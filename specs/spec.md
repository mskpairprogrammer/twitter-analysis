# Feature Specification: Social Trading-Tip Intelligence (X Trade Scraper)

**Status**: Draft (aligned with current implementation)  
**Created**: 2026-12-05

> Alerts are model interpretations of social media posts, not financial advice.

## Scope

A local Windows tool that collects posts from a user's **X** feed and **Stocktwits** following feed, turns X posts into structured trading tips with an AI model, stores everything in layers (raw → analyzed → daily summaries), and shows it in a multipage dashboard with admin controls and Windows scheduling.

Covered: X capture, tip extraction, data storage, dashboard, admin and scheduling, Stocktwits, desktop launcher, model comparison.

## User Stories

### 1. Capture new tips from X (P1)
After a one-time manual sign-in, the user runs a capture that reads their feed, skips posts already seen, and records each new post as a tip (ticker, bullish/bearish/neutral, entry level, thesis) or "not a tip".

- **Given** a saved login, **when** a run starts, **then** only new posts are analyzed and stored.
- **Given** `x.com/home` with a configured `feed_tab` (default `Following`), **when** that tab is missing, **then** the run fails rather than silently scraping an algorithmic feed.
- **Given** 3 consecutive already-seen posts, 5 stagnant scrolls, or reaching `max_posts`/`max_scrolls`, **then** the run stops early.
- **Given** an expired session, **then** the run fails with a clear "log in again" message.

### 2. Review results in a dashboard (P1)
The user filters by period and sees ticker sentiment, author activity, trends and "what changed", parsed tips, raw posts, and operational logs.

- **Given** a period preset or custom date range (also bookmarkable via `?start=YYYY-MM-DD&end=YYYY-MM-DD`), **then** all analytics views (KPIs, Gold, Trends, Silver, Bronze/Messages) reflect only that range, while operational/latest views (**Runs**, **Prices**, **Syncs**) remain global and **What changed** compares the latest active day on or before `end` against its previous active day.
- **Given** the stacked sentiment bar chart, **when** the user clicks (or Shift+clicks) bar segments, **then** matching tips/messages are shown below with a **Show all sentiments** toggle; a **Top N** slider adjusts how many tickers/symbols are shown.
- **Given** any dashboard table, **when** the user reorders or hides columns and clicks **Save order**, **then** the preference persists locally across restarts (with a **Reset** option).
- **Given** two active days, **then** new, flipped, and shifted (`≥ 0.5`) tickers are listed.

### 3. Run and schedule captures without a terminal (P2)
The user starts, watches, and stops a run from an Admin page, manages weekday/weekend schedules, clears stale runs, and can reset X data.

- **Given** a run is active, **then** a second start and data reset are refused.
- **Given** an abandoned/crashed run, **then** it is cleared automatically after `stale_run_minutes` (default 90) or manually via **Clear stale run**.
- **Given** the user types `PURGE`, **then** a timestamped database backup is created before X tables (`seen_tweets`, `bronze_tweets`, `silver_tips`, and optionally `runs`) are cleared—leaving Stocktwits tables intact—with an option to start a fresh scrape immediately.
- **Given** an invalid time or out-of-range limit, **then** a clear validation error is shown.

### 4. Follow Stocktwits alongside X (P2)
The user connects once via OAuth, syncs their following feed forward (`Sync new`) or backward (`Load older`), views symbol sentiment/messages/prices/syncs, and looks up live price, sentiment, and volume for any symbol.

- **Given** `Sync new`, **then** messages newer than the latest stored ID (or within `lookback_days` on first sync) are fetched.
- **Given** `Load older`, **then** messages older than the oldest stored ID are fetched backward without being cut off by `lookback_days`, bounded by `max_pages` and `time_budget_s`.
- **Given** the rate limit or time budget is hit, **then** the sync stops cleanly, keeps every page already saved, and states how many messages were added and why it stopped.
- **Given** a sync with remaining time budget, **then** price snapshots are recorded for trending symbols plus the top `max_price_symbols` most-mentioned symbols from that sync.

### 5. Choose and compare AI providers (P3)
The user picks OpenAI, Anthropic, or Google, and can score providers on their own hand-labelled posts.

### 6. Open as a desktop app (P3)
A shortcut opens the dashboard in a standalone Chrome/Edge `--app` window (separate profile); closing the window stops Streamlit only if the launcher started it (an already-running server is reused and left alive).

### Edge Cases
- Image-only (textless) X posts are recorded as seen in `seen_tweets` but not sent to the AI model.
- Ads/promoted cards are always skipped. Reposts (plus inline "Follow" cards) and reply parents above a followed account's reply to another user are skipped by default and toggleable; pinned posts and self-threads are kept.
- A temporary AI failure (timeout, rate limit, 5xx) retries with back-off and leaves the post unseen if exhausted; a post-specific failure (validation error, refusal, length/content-filter stop) marks it seen so it cannot block later runs.
- A missing post timestamp falls back to capture time; naive timestamps are treated as UTC.
- Dashboard reads run in SQLite WAL mode with a busy timeout and never block a running capture.
- Null, boolean, or missing fields in Stocktwits MCP payloads degrade gracefully to `n/a` / empty cells without crashing.

## Requirements

**X capture**
- **REQ-001**: Sign in manually once in installed Chrome; keep the session locally for unattended runs.
- **REQ-002**: Capture from a configurable feed URL with limits on new posts and scrolls, in visible or hidden mode; enforce `feed_tab` on `x.com/home`.
- **REQ-003**: Never analyze a post twice; stop after 3 consecutive seen posts or 5 stagnant scrolls.
- **REQ-004**: Allow only one capture at a time (OS file lock on the browser profile plus ad-hoc lock).

**Tip extraction**
- **REQ-005**: For each text post produce `is_trading_tip`, `ticker`, `sentiment`, `entry_or_level`, and `thesis`; mark a tip only for a specific trade idea; normalize null-like placeholders to empty.
- **REQ-006**: Support OpenAI, Anthropic, and Google with one shared prompt and schema; record `provider:model` on each silver row.
- **REQ-007**: Retry temporary AI failures with exponential back-off; skip post-specific parse/refusal failures.

**Data**
- **REQ-008**: Keep raw posts (`bronze_tweets`) before analysis so they survive AI failures.
- **REQ-009**: Provide daily summary views per ticker/symbol, per author, and overall, bucketed by market-time-zone day (`America/New_York`).
- **REQ-010**: Log every X run and Stocktwits sync; create and version-upgrade schemas automatically.

**Dashboard and Admin**
- **REQ-011**: Dashboard with period presets, custom date inputs, bookmarkable URL params, clickable sentiment bar drill-down, Top N slider, persistent column ordering, and views for tickers, trends, tips, raw posts, and runs; timestamps displayed in `market.display_timezone`.
- **REQ-012**: Admin page to start, monitor (live post/tip counts and log tail), and stop runs; reap dead runs automatically after `stale_run_minutes` and allow manual **Clear stale run**.
- **REQ-013**: X data reset requires typing `PURGE`, creates a timestamped backup first, is refused during an active run, leaves Stocktwits tables intact, and optionally triggers a fresh capture.
- **REQ-014**: Create, edit, enable/disable, and delete a Windows Task Scheduler job with separate weekday and weekend 24-hour times.
- **REQ-015**: Optional `ADMIN_PASSWORD`; the Streamlit server binds to `127.0.0.1` only.

**Stocktwits**
- **REQ-016**: One-time OAuth loopback sign-in over MCP; tokens saved atomically to a local git-ignored file; connection profile lookups cached (60s TTL).
- **REQ-017**: Sync new (`lookback_days`, page cap, time budget) and older (page cap, time budget) messages while respecting rate limits and retry deadlines; allow one sync at a time; save each page incrementally; reap stale `running` syncs.
- **REQ-018**: Messages with `$SYMBOL`s (deduplicated per message) feed symbol sentiment, author activity, trends, messages, prices, and syncs in the same layout as X.
- **REQ-019**: Symbol pulse (cached 60s TTL) shows price, watchers, sentiment, volume breakdown, up to 50 recent followed posts from local storage, and the most-engaged public posts (excluding zero-engagement posts).
- **REQ-020**: A single sidebar switch toggles between X and Stocktwits while remembering each source's last visited page.

**Other**
- **REQ-021**: Desktop launcher and shortcut installer (Chrome with Edge fallback, separate `--app` window profile, reuses an already-running server without stopping it on close).
- **REQ-022**: Model comparison (`trade_ideas/core/compare_models.py`) exports a balanced labeling sheet and reports precision, recall, F1, ticker/sentiment/level accuracy, latency, and pairwise model agreement.
- **REQ-023**: Non-secret defaults live in `config.toml`; override precedence is CLI flag > environment / `.env` > `config.toml` (whitespace-only env vars fall back to config).
- **REQ-024**: Secrets, browser sessions, OAuth tokens, databases, preferences, eval sheets, and logs stay out of version control; `README.md` warns that posts go to the configured AI provider and that scraping may breach X's terms.

## Key Entities

- **Seen Post (`seen_tweets`)**: Deduplication registry keyed by `id` (X `tweet_id`).
- **Raw Post (`bronze_tweets`)**: Unmodified X post keyed by `tweet_id`, with `author`, `url`, `text`, `feed_url`, `scraped_at`, `posted_at`, and `market_date`.
- **Trading Tip (`silver_tips`)**: LLM extraction output keyed by `tweet_id`, with `is_trading_tip`, `ticker`, `sentiment`, `entry_or_level`, `thesis`, `model`, `processed_at`, and `market_date`.
- **Daily Summary (`gold_*` views)**: Per-day market-timezone aggregates (`gold_ticker_daily`, `gold_author_daily`, `gold_daily_overview`, `gold_st_symbol_daily`, `gold_st_author_daily`).
- **Run (`runs`)**: X scrape execution record keyed by `run_id` with start/finish timestamps, model, counts, `status`, and `error`.
- **Stocktwits Message (`st_messages`)**: Synced following-feed post keyed by `message_id`, with author, body, sentiment, deduplicated JSON `symbols`, engagement counts, `market_date`, and `raw` payload.
- **Price Snapshot (`st_prices`)**: Point-in-time quote keyed by `(symbol, captured_at)` with `quoted_at`, `price`, and `change_pct`.
- **Sync (`st_syncs`)**: Stocktwits sync record keyed by `sync_id` with direction (`new`/`older`), pages, messages added, prices saved, `status` (`running`/`ok`/`partial`/`error`), and `error`.
- **Schedule**: Windows Task Scheduler job (`schedule.task_name`) with weekday/weekend triggers and scrape arguments.
- **Settings (`config.toml` + `.env`)**: Layered configuration for LLM, scraper, market/display timezones, Stocktwits, ad-hoc runs, and scheduling.

## Assumptions

- Single local Windows user with Chrome or Edge, and at least one AI API key.
- A Stocktwits "tip" is any message mentioning at least one symbol (no AI used); untagged or non-Bullish/Bearish sentiment counts as neutral.
- Net sentiment = `(bullish − bearish) / tips`.

## Verification

- All automated tests run offline with no live network/LLM calls and never modify the real `seen_tweets.db`, Task Scheduler job, or `.env` (in-memory/temp SQLite, mocked clients, synthetic HTML fixtures, and Streamlit `AppTest`).
- `SC-004` (50,000-post query latency) should be validated with a synthetic database benchmark when schema or gold views change.

## Open Questions

- [NEEDS CLARIFICATION: Should stored Stocktwits prices be used to score past calls, or only kept for now?]
- [NEEDS CLARIFICATION: Is scraping X acceptable for the intended use, or is an official source needed?]
- [NEEDS CLARIFICATION: Windows-only, or also macOS/Linux?]
- [NEEDS CLARIFICATION: Should Admin's `PURGE` reset stay X-only, or also allow purging Stocktwits tables?]
- [NEEDS CLARIFICATION: Should Stocktwits syncs be schedulable via Windows Task Scheduler like X runs, or remain manual?]

## Success Criteria

- **SC-001**: After manual login, the scraper detects the authenticated session within seconds and displays extracted tips on the dashboard immediately after the first run completes.
- **SC-002**: A repeat run over an unchanged feed stores zero duplicates.
- **SC-003**: No captured post is lost when the AI service fails.
- **SC-004**: Changing the period filter updates views in under 3 seconds at 50,000 posts (target to benchmark on synthetic data).
- **SC-005**: Runs, schedules, and resets are possible without a terminal; default scheduled runs show no console or browser window.
- **SC-006**: Every confirmed reset leaves a timestamped backup.
- **SC-007**: A Stocktwits sync respects `time_budget_s` across both paging and price snapshots (completing within `time_budget_s` plus in-flight request completion, ~10 seconds) and reports how many messages were added and why it stopped.
