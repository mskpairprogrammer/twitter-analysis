# Reference guide

The full, detailed manual. For a quick overview start with the [README](../README.md).

Scrolls an authenticated X (Twitter) feed with Playwright, captures new posts
incrementally, and asks an LLM (OpenAI, Anthropic Claude or Google Gemini) to
extract actionable trading tips as structured data. Results are stored in a
bronze / silver / gold SQLite model and shown in a Streamlit dashboard, with an
admin page for on-demand runs and Windows scheduling.

Alerts are model interpretations of social media posts, not financial advice.

## Features

- **Persistent login, no automated sign-in.** You log in once by hand (Google
  sign-in works); the session is kept in a local browser profile.
- **Virtualized-feed scraping.** Posts are read after every scroll step using
  stable `data-testid` selectors, with randomized scroll distances, pauses and
  small upward jitter. Ads and image-only posts are handled.
- **No repeats.** Post IDs are tracked in SQLite; a run stops after 3
  consecutive already-seen posts.
- **Swappable LLMs.** One prompt and schema (`TradeTip`) across providers, plus a
  tool to compare models on your own posts.
- **Bronze / silver / gold data model**, daily aggregates, and a run log.
- **Dashboard** with period filters, trends and "what changed", and an
  **Admin page** to start runs and manage the schedule.
- **Stocktwits source.** Your Stocktwits following feed is pulled over
  MCP into the same gold/silver layout, with live symbol pulse and a one-click switch
  between X and Stocktwits (see [Stocktwits](#stocktwits-mcp)).
- **Background runs.** Headless by default so you can keep using the computer.

## Quick start (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
playwright install chromium
copy .env.example .env          # then add at least GEMINI_API_KEY to .env
python -m trade_ideas.x.x_trade_scraper --login               # one time: log in by hand
python -m trade_ideas.x.x_trade_scraper --max-posts 50 --headless   # scrape in the background
streamlit run app.py                            # open http://localhost:8501
```


`playwright install chromium` is needed by the test suite. The scraper itself
uses your installed Google Chrome (see below).

## Project layout

| File | Purpose |
|---|---|
| `trade_ideas/x/x_trade_scraper.py` | Playwright scraper and command-line entry point |
| `trade_ideas/core/extractors.py` | LLM providers (OpenAI, Claude, Gemini) and the `TradeTip` schema |
| `trade_ideas/core/medallion.py` | SQLite schema: bronze, silver, gold views, run log |
| `config.toml`, `trade_ideas/core/settings.py` | Non-secret settings and the loader |
| `trade_ideas/core/analytics.py` | Period and aggregation helpers for the dashboard |
| `app.py`, `trade_ideas/pages/x/dashboard.py`, `trade_ideas/pages/x/Admin.py`, `trade_ideas/core/admin_ops.py` | Streamlit UI (`app.py` is the entrypoint with the X / Stocktwits switch) and the operations behind the Admin page |
| `trade_ideas/stocktwits/stocktwits_client.py`, `trade_ideas/stocktwits/stocktwits_store.py`, `trade_ideas/ui/stocktwits_ui.py`, `trade_ideas/pages/stocktwits/` | Stocktwits over MCP: OAuth client, storage and sync, shared UI helpers, and the Feed / Symbol pulse / Connections pages |
| `trade_ideas/core/tradingview_mcp.py`, `trade_ideas/ui/tradingview_ui.py` | TradingView over MCP, on a button press only: OAuth client, watchlist / alerts / rating / news calls, and the buttons on Market brief, Setups, Journal and Connections |
| `launch_app.py`, `scripts\install_shortcut.ps1` | Standalone desktop-app launcher (Chrome/Edge `--app` mode) and Windows shortcut installer |
| `trade_ideas/core/compare_models.py` | Score LLMs against your own hand labels |
| `scripts\schedule_task.ps1` | Windows Task Scheduler setup |
| `trade_ideas/combined/auto_pipeline.py`, `scripts\schedule_pipeline.ps1` | Unattended end-to-end run (X + Stocktwits + reviews + Gemini) and its scheduled task |
| `trade_ideas/x/x_login.py` | Renews an expired X login from the saved Google sign-in |
| `specs/spec.md` | Feature specification (stories, requirements, entities, success criteria) |
| `.github/skills/` | Project agent skills for schema changes, LLM providers, UI pages, scraping, testing, and troubleshooting |
| `tests/` | Unit, headless-browser, and Streamlit `AppTest` tests |

## First run: manual login (once)

```powershell
python -m trade_ideas.x.x_trade_scraper --login
```

A visible browser opens at `https://x.com/login`. Log in yourself (Google
sign-in works). The script detects the session, saves it to
`x_browser_profile/`, and closes the browser. That folder holds your logged-in
session, so never share or commit it (it is git-ignored). If the session
expires, repeat `--login`. No API key is needed for login.

The browser is your installed Google Chrome (`--channel chrome`) because Google
rejects sign-in from the bundled Chromium. Use the same channel for login and
scraping. Without Chrome, use `--channel ""` and sign in with your X
username and password instead. Camera and microphone permissions are denied, and
the window opens maximized when not headless.

## Normal runs

```powershell
python -m trade_ideas.x.x_trade_scraper
python -m trade_ideas.x.x_trade_scraper --target-url https://x.com/i/lists/123456789 --max-scrolls 20 --headless
python -m trade_ideas.x.x_trade_scraper --max-posts 100 --no-headless
```

- `--target-url`: feed to scrape (default from `config.toml`, or `TARGET_URL`).
  A List or the "Following" tab is chronological, which makes early stopping
  reliable; the algorithmic "For You" feed re-surfaces old posts.
- `--max-scrolls N`: scroll steps per run (default `scraper.max_scrolls`).
- `--feed-tab NAME`: for `https://x.com/home`, click this tab before scraping
  (default `scraper.feed_tab = "Following"`). X remembers your last tab, so
  without this a visit to `/home` may show "For you". The run fails with a clear
  error if the tab can't be found rather than scraping the wrong feed. Pass
  `''` to scrape whatever tab is showing; Lists and other URLs are never changed.
- `--skip-reposts` / `--no-skip-reposts` and `--skip-reply-parents` /
  `--no-skip-reply-parents`: skip reposted tweets, non-followed cards with an
  inline Follow button, and parent tweets pulled in above a followed account's
  reply (both enabled by default in `config.toml`; self-threads and pinned posts
  are kept).
- `--max-posts N`: stop after capturing N new posts (default: no limit).
- `--headless` / `--no-headless`: hide or show the browser window (default
  `scraper.headless`). Headless runs mask the "HeadlessChrome" user agent.
- `--provider`, `--model`: choose the LLM (see below).
- `--log-file PATH`: append all output to a file (used by windowless runs).

Processed post IDs are stored in `seen_tweets.db`. Textless posts are recorded
and skipped. Transient LLM failures (timeouts, rate limits, 5xx) are retried
with back-off and left unseen if exhausted so the next run retries them;
post-specific failures (malformed output, refusals, length/content filters) are
marked seen so they can't block future runs. Each new text post is sent to the
chosen LLM provider and may incur charges.

## Configuration

Settings live in two places:

- **`config.toml`** (committed, no secrets): default LLM provider and model per
  provider, scraper defaults (feed URL, scrolls, browser channel, headless,
  profile and database paths), the timezone used to bucket days, "Run now" form
  defaults, and the scheduled-task defaults (name, times, posts, scrolls,
  background mode). Edit it to change a default everywhere, including the Admin
  page and `scripts\schedule_task.ps1`.
- **`.env`** (never committed): API keys (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`,
  `GEMINI_API_KEY`) and `ADMIN_PASSWORD`, plus optional per-machine overrides
  such as `LLM_PROVIDER`, `OPENAI_MODEL`, `TARGET_URL`, `DB_PATH` and
  `SCHEDULE_TASK_NAME`. See `.env.example`.

Precedence is command-line flag, then environment / `.env`, then `config.toml`.
`python -m trade_ideas.core.settings [section]` prints the active configuration. Relative paths
resolve from the project folder.

## Choosing the LLM

| Provider | Model variable | API key variable |
|---|---|---|
| OpenAI (`openai`) | `OPENAI_MODEL` | `OPENAI_API_KEY` |
| Anthropic Claude (`anthropic`) | `ANTHROPIC_MODEL` | `ANTHROPIC_API_KEY` |
| Google Gemini (`gemini`) | `GEMINI_MODEL` | `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) |
| Ollama (`ollama`, local) | `OLLAMA_MODEL` | None; Ollama must be running locally |

The default provider is local Ollama (`llama3.2:latest`); Ollama must be running.
The default provider and each provider's default model are in `config.toml`
(`[llm]` and `[llm.models]`). Model precedence is: `--model` flag, then the
provider's own variable above, then `LLM_MODEL` (which applies only to the
provider chosen by `LLM_PROVIDER`), then `config.toml`. Because each provider has
its own variable, comparisons across providers never send one provider's model
name to another.
Explicit provider flags, environment variables, and model-comparison commands can
still select a remote provider; existing processes must be restarted to pick up
changes to `.env`.

```powershell
python -m trade_ideas.x.x_trade_scraper --provider anthropic --model claude-haiku-5-5
```

All providers share one prompt and the same `TradeTip` schema, so output is
comparable (`trade_ideas/core/extractors.py`; add a provider there). Silver records which model
produced each row, as `provider:model`. Model names change often; when a default
is retired, update `[llm.models]` in `config.toml`.

The Stocktwits feed uses Ollama locally by default for on-demand actionable-tip
classification (`llama3.2:latest` in `config.toml`). If needed, download the configured
model with `ollama pull llama3.2:latest` and start the local service. By default, message
text is sent only to the local Ollama endpoint, not to a hosted LLM. The same classification
call can infer bullish or bearish direction for a tagged ticker when the source has no sentiment;
unclear, mixed, unrecognized, or unmatched tickers remain unknown. The original source label
takes precedence. Existing classifications are not automatically reprocessed. **Classify all**
processes a persistent snapshot of pending posts in a separate background process, which
continues if Streamlit is closed. Results are saved as they arrive. If the worker or computer
stops, click **Classify all** to resume; an unresponsive worker is detected after about 45 seconds.
Posts added after a run starts are included in the next run. Message text will go to another configured
endpoint if you set `OLLAMA_BASE_URL` to one.

### Comparing models on your own posts

```powershell
python -m trade_ideas.core.compare_models sample --n 50          # writes eval\labels.csv
# open eval\labels.csv, fill label_is_tip (yes/no) and, for tips, label_ticker,
# label_sentiment (bullish/bearish/neutral) and label_level
python -m trade_ideas.core.compare_models run --models openai anthropic gemini
python -m trade_ideas.core.compare_models run --models openai:gpt-4o-mini anthropic:claude-haiku-5-5
```

The sample is half posts the current model called tips and half it didn't, and
never overwrites an existing labels file without `--force`. The table reports
precision, recall and F1 for "is a tip", ticker/sentiment/level accuracy on the
tips a model detected, failures and seconds per post. Models without an API key
are skipped. Without labels you still get per-post predictions
(`eval\predictions.csv`) and how often the models agree. The `current_*` columns
are the existing model's guess, there only to speed up labeling.

## Data model (bronze / silver / gold)

Everything lives in one SQLite file (`seen_tweets.db`, WAL mode), defined in
`trade_ideas/core/medallion.py` (X) and `trade_ideas/stocktwits/stocktwits_store.py` (Stocktwits):

| Layer | Object | Contents |
|---|---|---|
| 🥉 Bronze (X) | `bronze_tweets` | Raw scraped posts (author, link, text, feed URL, the post's own `posted_at`, scrape time). Written before the LLM call, so raw data survives LLM failures. |
| 🥈 Silver (X) | `silver_tips` | One row per analyzed post: LLM-parsed `is_trading_tip`, `ticker` (uppercased, `$` stripped), `sentiment`, `entry_or_level`, `thesis`, model, timestamps. Placeholder values like "not specified" become NULL. |
| 🥇 Gold (X) | `gold_ticker_daily`, `gold_author_daily`, `gold_daily_overview` | Daily SQL views per ticker, per author, and headline totals. The dashboard sums days to answer any period. |
| ⚙️ Ops (X) | `runs`, `seen_tweets`, `x_ranking_jobs`, `x_ranking_queue`, `x_ranking_cache` | Scraper runs, deduplication, persistent trade-idea review jobs, and reusable per-post reviews. |
| 🥉 Bronze (Stocktwits) | `st_messages` | Original payload and normalized message fields, retained even for rejected posts. |
| 🥈 Silver (Stocktwits) | `silver_st_messages`, `st_message_analysis` | Messages joined to classification results, model metadata, and separately recorded inferred ticker and sentiment. Rejected posts are excluded from the view; unclassified posts and errors remain visible. Legacy classifications have no recorded analysis timestamp. |
| 🥇 Gold (Stocktwits) | `gold_st_symbol_daily`, `gold_st_author_daily` | Daily per-symbol and per-author views derived only from Silver messages classified as actionable tips. |
| Stocktwits operations | `st_analysis_jobs`, `st_analysis_queue`, `st_ranking_jobs`, `st_ranking_queue`, `st_ranking_cache`, `st_prices`, `st_syncs`, `st_meta` | Persistent classification and trade-idea review jobs and cache, price snapshots, sync logs, and schema version. |
| Combined ops | `combined_ranking_jobs`, `combined_ranking_items` | The latest Gemini-consolidated ranking across X and Stocktwits, created by `trade_ideas/pages/combined/combined_ideas.py`. |

Every post has a `market_date`: the calendar day of its own timestamp in the
configured timezone (US/Eastern by default), falling back to when it was
captured. Both schemas upgrade automatically (`PRAGMA user_version` for X,
`ST_SCHEMA_VERSION` in `st_meta` for Stocktwits).

## Dashboard

```powershell
streamlit run app.py
```

Opens at http://localhost:8501 (with the **X scraper / Stocktwits / Combined**
switch at the top of the sidebar). The sidebar **Period** presets (Today, Last 3 days (the default), Last 7 days, Last
30 days, All time, Custom) and **Created from / Created to** date pickers
filter all analytics views by post creation date and stay synced with URL query
parameters (`?start=YYYY-MM-DD&end=YYYY-MM-DD` or `?period=Today`). Timestamps
render in `market.display_timezone` (12-hour CST/CDT by default), and every
table has a **⚙️ Columns** menu to reorder or hide columns persistently in
`dashboard_prefs.json`. Tabs:

- **Gold:** clickable stacked sentiment bar chart (click or Shift+click bar
  segments to inspect matching tips with a **Show all sentiments** toggle), Top
  N slider, consensus table, and author leaderboard.
- **Top ideas:** explicitly start a background review of actionable X
  Silver posts in the selected date range. Compatible saved reviews are reused;
  only new or changed posts require Ollama calls. **Review all again** forces a
  fresh review. Local Ollama scores stated entry (30),
  stop (25), target (20), direction (15), and thesis (10) details, not expected
  profit. Results are unverified verbatim excerpts, with no live-price check;
  verify the original posts. Partial results may change, and failed or interrupted
  reviews can be resumed. Choose 1–50 displayed ideas (default 10) without rerunning
  the review. New reviews require one call per post and may slow other Ollama work.
  Cache entries depend on post text, model name, prompt, and scoring version.
  Existing unversioned results remain visible but are not reusable. If an Ollama
  model tag is updated in place, use **Review all again** to refresh its results.
- **Trends:** net sentiment over time, plus "what changed" (new, flipped and
  shifted tickers versus the previous active day).
- **Silver:** parsed tips, filterable, with post links.
- **Bronze:** searchable raw posts.
- **Runs:** global scraper history and failures (last 100 runs).

Run the scraper in another terminal and refresh to see new data. The database
location is `scraper.database` in `config.toml` (or `DB_PATH`).

### Standalone app (Windows)

To launch the dashboard as a standalone chromeless window (no terminal, no browser
tabs) that automatically stops Streamlit when you close the window:

```powershell
.\scripts\install_shortcut.ps1            # creates Desktop and Start Menu shortcuts
.\scripts\install_shortcut.ps1 -Remove    # removes them
```

Or run it directly without a console window:

```powershell
.\.venv\Scripts\pythonw.exe launch_app.py
```

The launcher uses a separate window profile under `logs/app_window_profile/` (never
touching `x_browser_profile/`), falls back to Microsoft Edge if Chrome isn't
installed, and accepts `--port` and `--keep-running`.

## Admin page (ad hoc runs and schedule)

The app has an **Admin** page in the X sidebar (http://localhost:8501/x-admin
via `app.py`, or `/Admin` via `trade_ideas/pages/x/dashboard.py`):

- **Run now:** start a scrape immediately with a chosen number of posts and
  scrolls and an optional feed URL. Right under the Start button you get an
  instant confirmation (and a toast), then a live banner with the run's PID,
  elapsed time and posts/tips so far, plus a **Stop run** button (or **Clear
  stale run** if a previous run crashed and left an orphaned `running` row
  before the automatic `adhoc.stale_run_minutes` reap window). Below that, a
  counter strip (trips made, posts retrieved, trading tips found, tip rate)
  shows totals from the run log. A "trip" is one run of the scraper to X,
  scheduled or manual, and the totals count up while a run is in progress. It
  runs in the background (headless, no window) by default; untick that to watch
  the browser. The log and recent runs are listed underneath. Only one run at a
  time is allowed because the browser profile can't be shared.
- **Schedule:** create, edit, enable or disable, and delete the Windows Task
  Scheduler job (weekday and weekend times, posts and scrolls per run, and
  background mode). It shows the next run, last run and last result. This is the
  same task that `scripts\schedule_task.ps1` manages.
- **Reset data:** purge X tables (bronze, silver, and the seen-post list;
  Stocktwits tables are left untouched) and optionally start a fresh load
  straight away. You must type `PURGE` to confirm. A backup copy of the database
  (`seen_tweets.db.bak-<timestamp>`) is saved first, and you can keep or clear
  the run history and counters. It refuses to run while a scrape is in progress.

The Admin page can launch scrapes using your X session and LLM API keys, so the
server is bound to `127.0.0.1` (see `.streamlit/config.toml`). Set
`ADMIN_PASSWORD` in `.env` to also require a password. Don't expose the port to a
network.

## Daily scheduling (Windows Task Scheduler)

```powershell
.\scripts\schedule_task.ps1 -DryRun                    # preview
.\scripts\schedule_task.ps1                            # register the task "XTradeScraper"
Start-ScheduledTask -TaskName XTradeScraper    # run once now
.\scripts\schedule_task.ps1 -Unregister
```

Defaults come from `config.toml` `[schedule]`: weekdays at 07:00, 11:30, 14:30
and 19:00 and weekends at 11:00 (local time, chosen for US Central so runs fall
before the open, midday, late afternoon and after the close). Override per call
with `-WeekdayTimes`, `-WeekendTimes`, `-MaxPosts`, `-MaxScrolls` and
`-TaskName`. You can also manage the same task from the Admin page.

Runs are headless and windowless by default (`pythonw`, no console flash), so
they never interrupt your work; use `-Visible` or `-Headless` to override
`schedule.headless`. The task runs only while you are logged on, because your
saved X login is tied to your Windows account. Output goes to
`logs\scrape.log`. Each run stops at 3 consecutive already-seen posts, so
repeated runs are cheap.

## Stocktwits (MCP)

The Stocktwits side uses [Stocktwits' MCP server](https://ai.stocktwits.com/) directly (no
Playwright); actionable-tip classification is an optional local Ollama step. In the app, use
the **X scraper / Stocktwits** switch at the top of the sidebar.

```powershell
python -m trade_ideas.stocktwits.stocktwits_client login      # one time: authorize in your browser (or use the Connection page)
python -m trade_ideas.stocktwits.stocktwits_client status     # shows the connected account
streamlit run app.py
```

**Automatic sign-in renewal.** When the refresh token expires, unattended runs (the scheduled
task, Sync) renew it from a saved Chrome session instead of failing. Set it up once with
`python -m trade_ideas.stocktwits.stocktwits_client login --browser` (or **Sign in with saved browser** on the
Connection page): a Chrome window opens on the git-ignored `stocktwits_browser_profile/`
and you sign in with Google there. Later renewals open that profile hidden and click through
Stocktwits' **Authorize** and Google's account chooser. It never types a password or answers
a CAPTCHA/2-step prompt; when Google asks for one, the run reports it and you sign in again.
Settings: `auto_renew_login`, `login_headless`, `google_account` under `[stocktwits]`.

- **Feed** pulls your *following* feed into `st_messages` (same SQLite database) and shows it in
  the same gold / trends / silver layout as X, with **Period** presets, **Created from / Created
  to** date pickers (`?start=&end=`), clickable sentiment bar drill-down, Top N slider, persistent
  column ordering, plus global **Prices** and **Syncs** tabs. **Sync new** fetches everything newer
  than what is stored (or `lookback_days` on first sync); **Load older** backfills backwards past
  `lookback_days` within `max_pages` and `time_budget_s`. Each page is saved incrementally as it
  arrives. Gold aggregates only messages classified in Silver as actionable tips, so unclassified
  and non-actionable posts do not affect its symbol sentiment. Gold uses a source sentiment label
  when present, otherwise the Ollama-inferred direction only for its matched ticker; uncertain
  direction is shown as unknown. The Silver messages tab defaults to
  actionable tips only; turn that filter off to also see unclassified posts and errors, or use **Classify all** to process
  the pending queue locally. Actionable technical setups, options ideas, and other specific trade
  theses qualify; generic sentiment and vague predictions do not. In **Bronze · messages**, choose
  **Rejected** (the default) to review excluded posts or **All messages** to inspect the full feed;
  the sidebar date range applies to both.
- **Top ideas** reviews actionable Silver posts in the selected date range using local
  Ollama in a background process. Compatible per-post reviews are reused across date ranges;
  new or changed posts require one call each. **Review all again** bypasses the cache.
  Older unversioned results remain visible but cannot be reused or resumed. Start a review explicitly; it can take a
  long time and may slow other Ollama work. Choose 1–50 displayed ideas (default 10) without
  rerunning the review. The ranking measures stated detail, not expected return:
  entry (30 points), stop (25), target (20), direction (15), and thesis (10). Fields are
  model-selected verbatim quotes, not independently verified facts. Posts with model errors are
  counted and can be retried; partial rankings can change until the review finishes. Results are
  tied to the review's date-range snapshot and may be stale; no current prices are checked.
  Treat them as ideas for independent review, not personalized investment advice. To prevent
  sending feed text to a remote service, this feature requires a loopback Ollama endpoint.
- **Symbol pulse** (cached 60 s) shows live price, sentiment, watchers and message volume for any
  ticker, then up to 50 recent posts about it from **people you follow** (from your synced feed)
  and the **most-engaged public posts** (ranked by likes + replies + reshares; zero-engagement
  posts are left out).
- **Connection** (profile cached 60 s) shows the signed-in account and lets you connect or disconnect.
- Each sync also snapshots prices (`st_prices`) for trending symbols plus the top `max_price_symbols`
  most-mentioned symbols while time budget remains, because MCP only exposes current prices.
- Tokens live in `stocktwits_oauth.json` (git-ignored, written atomically). Settings are in `config.toml` `[stocktwits]`.
- **Rate limit & time budget:** Stocktwits allows a burst of about 25 calls, then roughly one every
  5 seconds. Transient drops and rate limits retry automatically up to `time_budget_s` (default 90 s,
  enforced across both paging and price snapshots), only one sync runs at a time, and stale `running`
  syncs are reaped automatically.
- `.vscode/mcp.json` also registers the same server for Copilot/VS Code chat.

## TradingView (MCP, on a button press only)

`trade_ideas/core/tradingview_mcp.py` talks to [TradingView's MCP server](https://www.tradingview.com/mcp/docs)
(`https://mcp.tradingview.com/mcp`) with your own TradingView account; `trade_ideas/ui/tradingview_ui.py` puts the
buttons on existing pages: **Market brief › 📤 Send to TradingView** (Today's plan and your trades to a watchlist,
price alerts at entries / stops / targets), **Journal › 🔔 TradingView alerts for your trades** and **Setups › Decide ›
📊 TradingView rating and news**. Sign in and the on/off switch are on **Settings › Connections › TradingView buttons (MCP)**.

```powershell
python -m trade_ideas.core.tradingview_mcp login     # one time: approve in your browser (or the Connections page)
python -m trade_ideas.core.tradingview_mcp status    # signed in? buttons on? calls by the app today
python -m trade_ideas.core.tradingview_mcp logout
```

- Sign-in is OAuth 2.1 with dynamic client registration and PKCE through the MCP SDK, like Stocktwits: a loopback
  redirect on `callback_port` (8766). Tokens are in `tradingview_oauth.json` (git-ignored; the whole file is
  DPAPI-encrypted on Windows) and refresh by themselves. When they can't, a press says to sign in again; no page
  ever opens a browser by itself.
- Every call is a button press: nothing in Refresh all, the pipeline, the schedule or alerts imports these modules
  (a test checks this). Calls are never retried, so a dropped answer can't create a second alert.
- Each button shows how many calls it can use; the app counts its own calls per day (`tradingview_calls`) and warns
  before a press past `daily_limit`. TradingView counts calls from every client (Claude too), so the count is a floor.
  A limit refusal stops the rest of that press and says so.
- Tickers become `EXCHANGE:TICKER` with one symbol search the first time (US listing preferred), remembered in
  `tradingview_symbols`. Alerts the app set are kept in `tradingview_alerts` (one per ticker, side and level), so a
  moved stop deletes the old alert and creates the new one, and an unchanged one costs nothing.
- Only watchlist, alert, symbol-search, technical-rating and news tools are used; paper-trading and order tools are
  never called. TradingView's MCP terms: personal use, no bots or automated trading.
- Settings: `[tradingview_mcp]` in config.toml.

## Combined ideas (X + Stocktwits)

The app opens on this page (**Combined > Combined ideas**); the X feed is at `/x`.

The **Combined** switcher entry (`trade_ideas/pages/combined/combined_ideas.py`) takes whatever is already scored on
the X and Stocktwits **Top ideas** tabs and sends Google Gemini the top N from each (ticker,
direction, entry, target, stop, and thesis quotes, plus the local setup-detail score) to pick
and rank a single blended list of up to 50 ideas, each with a short rationale. Unlike the
per-source reviews, this is one on-demand call, not a background worker, and only the latest
result is kept (`combined_ranking_jobs`, `combined_ranking_items`). It requires
`GEMINI_API_KEY` (or `GOOGLE_API_KEY`) and review posts on the X or Stocktwits tab first;
Gemini may pick fewer ideas than requested if it finds duplicates or invalid picks. This is
not personalized financial advice.

The counts at the top ("ideas matching filters"), the ticker list and the ideas sent to Gemini use
**each post's most recent review from any review run** (current review version first), limited to
the sidebar period. Reviews are cached per post and each run only covers the period it was started
for, so a longer period counts every reviewed post in it, not just the posts of the newest run.
Posts in the period that were never reviewed are picked up by the next pipeline run, which reviews
the saved period.

### Saved Gemini chats

Every chat on **Combined ideas** is saved in the database (`chat_conversations`, `chat_messages`, `chat_images`), together with attached chart images and the model used. **Combined › Chat history** lists the chats with search. Each chat opens at its own bookmarkable link, `/chat-history?id=<id>`, and **Continue this chat** reloads it into the Combined chat. **New chat** starts a fresh conversation and keeps the old one saved. A chat is deleted `[chat] retention_days` (default 30) after its last message. Chats are stored only in the local database.

### For you (taste model)

**Combined › For you** suggests recent feed posts you would probably like. It never likes anything itself.

- **Collecting likes** (`trade_ideas/taste/likes.py`, table `liked_posts`):
  - Stocktwits likes come from the public `api.stocktwits.com/api/2/streams/user/liked/<you>.json` stream, 30 per page. Your username comes from the Stocktwits sign-in or `[taste] stocktwits_username`.
  - X likes are read from `x.com/<you>/likes` in the saved X browser profile, using the same lock as the scraper. Your handle is found from the profile link or `[taste] x_handle`.
  - Collection stops at likes already stored; `--full` backfills.
  - The pipeline's `likes` step collects at most every `collect_interval_minutes` (default 6 h). It runs X in its own process, retrains when likes or 👍/👎 verdicts changed or the model is a day old, and reports the holdout lift.
- **Training data** (`trade_ideas/taste/taste.py`):
  - Positives are your likes, plus posts marked 👍.
  - Negatives are the newest unliked feed posts (`bronze_tweets`, `st_messages`), up to `max_negatives`, split by how many likes each source has. Posts marked 👎 count 3×.
  - Only sources you have likes on are used. Otherwise the model would learn "X vs Stocktwits" instead of your taste, and posts from a source with no likes aren't scored.
- **Features**: words and word pairs, `$tickers`, the author, sentiment and post shape, hashed into 131k slots. Stocktwits HTML entities are unescaped first. A cached text embedding from Ollama's `embed_model` (default `nomic-embed-text`) is added (table `taste_embeddings`). The pipeline downloads the model when it's missing (`auto_pull_embed_model`); without Ollama it trains on words alone. On the author's data, embeddings raised holdout AUC from 0.73 to 0.76 and the top-10 hit rate from 6/10 to 7/10.
- **Images**: a post's pictures are read too (`trade_ideas/taste/images.py`). The X scraper and likes collector store each post's photo links and alt text (table `post_images`); Stocktwits uses `st_messages.image_url`. The pipeline has a local Ollama vision model (`vision_model`, default `qwen2.5vl:3b`, about 3 GB, `ollama pull qwen2.5vl:3b`) describe new images, at most `max_images_per_run` per run with liked posts first. Each image is described once and cached in `image_captions`, and an image that fails isn't retried. The description and alt text are added to the post's text for word features and the embedding, plus a `shape:image` feature. To stop the model learning "has a picture, so liked", X image text only counts for posts made on or after the scraper's first captured image: older X feed posts were stored without their images. `use_images = false` turns this off.
- **Quotes and link previews**: the X scraper and likes collector also keep the text of the post a post quotes and its link preview (table `post_context`). Like image text, this is added to the post's text as "Quoting: …" / "Link: …", so a bare "This 👇" carries its context.
- **Older X posts** (`trade_ideas/taste/x_backfill.py`, `python -m trade_ideas.taste.x_backfill`): X posts stored before capture began are filled in from X's public embed service (`cdn.syndication.twimg.com/tweet-result`, no sign-in, about one request a second), with liked posts first. Each attempt is recorded in `x_backfill`. Filled-in posts count for image and quote features just like newly captured ones. The service is unofficial; after 5 errors in a row a run stops and the rest waits for the next run.
- **One model for both sources**: an X-only model was tested against the shared one on the same held-back X likes. The shared model ranked better (AUC 0.686 vs 0.649), so X and Stocktwits stay in one model.
- **Model**: class-balanced, L2 logistic regression, written in numpy. The page shows its scores on a time holdout, where the newest `holdout_fraction` of each class is never trained on:
  - top-10 hit rate vs the base rate (lift);
  - AUC, overall and per source.

  The saved model (`taste_models`) is then retrained on everything.
- **Suggestions**: posts from the last `lookback_days` that you haven't liked or dismissed, at most `per_author` (6) per author first. Each comes with the features that pushed it up and the most similar post you liked.
- **Good picks / Hidden tabs**: `taste.marked(path, "liked")` lists the newest `liked_posts` (origin `collected` from X / Stocktwits, or `marked` by 👍); `taste.marked(path, "dismiss")` lists `taste_feedback` dismissals, with text from `bronze_tweets` / `st_messages`. `taste.unmark` deletes the dismissal or the `marked` like; collected likes stay until you unlike the post at its source.

### YouTube for you (`trade_ideas/youtube/`)

**Combined › YouTube for you** ranks new uploads from your YouTube subscriptions by what you like on YouTube. It's read-only: the only Google permission asked for is `youtube.readonly`.

- **Setup, once**: create a Google Cloud project, enable *YouTube Data API v3*, add yourself as a test user on the OAuth consent screen and create an OAuth client of type *Desktop app*. Put its id and secret in `.env` as `YOUTUBE_CLIENT_ID` / `YOUTUBE_CLIENT_SECRET` (more clients: `_2`, `_3`…; `youtube_client_secret.json` still works). Click **Sign in with Google** on the page, and **Add another account** for each further account. One token per account is kept in `youtube_tokens/` (git-ignored); signing the same account in twice is refused.
- **Accounts**: likes (`yt_likes`) and subscriptions (`yt_channels`) are stored per account and pooled. One account whose sign-in lapsed doesn't stop the others syncing.
- **Lock**: `yt_store.sync` takes an OS lock (`<db>.youtube-sync.lock`), so the page, the pipeline and the CLI never sync at once (`SyncBusy`). The page also skips a click within `RECENT_SYNC_MINUTES` (3) of a finished sync. Dropped RSS connections are retried 3 times and summarized in one line.
- **Sync** (`yt_store.py`, page button or the pipeline's `youtube` step every `sync_interval_minutes`, only inside `sync_window`, 01:00-06:00 local by default in config.toml): your liked videos (`videos?myRating=like`, newest first, stopping at a page with nothing new unless you backfill), your subscriptions, each subscribed channel's public RSS feed for new uploads (no quota), then full details for the new uploads (duration, tags; 50 per quota unit). A typical sync uses a handful of the free 10,000 daily units.
- **Markets tag**: the local Ollama model tags each new upload as about trading, investing, markets or the economy, or not (table `yt_markets`, `classify_per_run` per sync). With `markets_only` only tagged videos are suggested. All likes still teach the model.
- **Model** (`yt_taste.py`): the For you model's code reused on the title, tags, start of the description, channel and duration, plus the cached `nomic-embed-text` embedding. Positives: your liked videos and 👍 Good pick. Negatives: subscription uploads at least 3 days old you didn't like, with 👎 Not for me counting 3x. It's checked on the newest 25% first, and the page shows that top-10 lift. Suggestions skip live streams, anything shorter than `min_duration_seconds` (Shorts) and more than `per_channel` (3) videos from one channel, and show `top_n` (50).
- **Favorite channels** (`favorite_channels`, names or channel ids, case and surrounding spaces ignored): their recent uploads skip the markets filter and are pinned first, best match first, marked ⭐ on the page.
- **Markets prompt** counts financial and mundane astrology and cycle forecasts as markets.
- **Tabs**: **👍 Good picks** (`yt_taste.marked(path, "liked")`, with Remove) and **👎 Hidden** (`"dismiss"`, with Undo); `yt_taste.unmark` deletes the verdict.

### For you and the Gemini ranking (`trade_ideas/taste/taste_edge.py`)

- **Taste column and ⭐🎯 badge** (Combined ideas). Each ranked item's post is scored by the taste model (`taste.score_keys`). The badge marks rank ≤ 10 with taste ≥ `[taste] agree_threshold` (default 0.8). Sources you have no likes on get no score.
- **"You'd like these, but they weren't ranked."** Feed posts in the ranking's date window with taste ≥ `agree_threshold` that aren't in the ranking and that you haven't dismissed. Each gets the first reason that applies:
  1. in the candidate pool but not picked by Gemini, or not sent to Gemini (with its evidence and flags);
  2. muted author;
  3. not classified yet, or not a trade idea;
  4. outside the ranking's ticker filter;
  5. not reviewed yet;
  6. review score below `[edge] min_detail_score`;
  7. outside the candidate pool.
- **Money test** (`taste_edge.evaluate`).
  - **Calls tested:**
    - liked calls: Stocktwits likes with one symbol and a Bullish/Bearish tag, or the local AI's inferred ticker and sentiment; X likes classified as tips in `silver_tips`;
    - feed calls: `scorecard.collect_calls`, excluding liked posts.
  - **Pricing:** `idea_tracker.evaluate`, i.e. first 5-minute bar after the post, slippage, and the `[edge] scorecard_horizon` return vs SPY, capped at `return_cap_pct`.
  - **The gate:** among unliked feed calls, the top quarter by taste vs the rest. It passes when the top quarter has ≥ `[taste] edge_min_calls` priced calls and the gap minus 1.645 standard errors (Welch) is above 0. The model never sees prices, only likes, so this is out of sample for returns.
  - The result is stored in `app_settings` (`taste_edge`). The pipeline's `likes` step re-runs it after a retrain, or when it is a day old, downloading prices for liked tickers that have none.
- **When the gate passes:**
  - Combined ideas re-orders only within runs of ideas whose evidence falls in the same `[taste] tie_tier_pct` (0.5%) tier, best taste first. Ranks are kept as Gemini gave them.
  - With `[alerts] taste_min` > 0, an idea whose author isn't proven can still alert when taste ≥ `taste_min`% and its evidence is positive. Every other alert rule still applies.
- **🏅 Best authors over the last 30 days** (`trade_ideas/edge/leaders.py`, an expander near the top of For you). Calls posted in the last 30 days, scored like the Author scorecard (`[edge] scorecard_horizon` hold, excess vs the benchmark, capped at `return_cap_pct`). A call counts only once its hold has closed. Authors with 3 or more such calls, ranked by average return, then hit rate, with their best call and their all-time verdict beside it.

## Fully automatic pipeline (no clicks)

`trade_ideas/combined/auto_pipeline.py` runs everything in one go, on one Windows scheduled task:

1. starts Ollama if it isn't running;
2. scrapes and classifies X (at most every `x_min_interval_minutes`);
3. syncs and classifies Stocktwits;
4. reviews X and Stocktwits ideas for the period chosen in the app's shared date panel (saved
   in the database; presets like "Last 7 days" roll forward, Custom keeps its dates);
5. ranks the best ideas with Gemini, only when something new was reviewed (or the window moved).

Each step runs even if an earlier one failed. Results: **Combined > Automation** in the app,
`logs/pipeline.log`, `logs/pipeline_status.json`. Settings: `[pipeline]` in `config.toml`.

**One-time setup** so sign-ins renew themselves:

- X: `python -m trade_ideas.x.x_trade_scraper --login` and sign in **with Google**. When X later drops the
  session, the scraper clicks X's "Sign in with Google" and your saved Google account
  (`[scraper] auto_relogin`); if a hidden browser is refused it retries once in a window.
- Stocktwits: Connection page > **Sign in with saved browser** (see above).
- `GEMINI_API_KEY` in `.env`.

Then click **Save schedule** on Combined > Automation (or run `.\scripts\schedule_pipeline.ps1`). Saving
disables the separate X scrape and Stocktwits tasks it replaces; they are kept, not deleted.
Neither re-login ever types a password or answers a CAPTCHA/2-step prompt: when Google or X
asks for one, that step reports it and you repeat the one-time sign-in. The task runs while
you're signed in to Windows (the saved sessions are encrypted for your account).

```powershell
python -m trade_ideas.combined.auto_pipeline                     # one full run now
python -m trade_ideas.combined.auto_pipeline --skip x_scrape     # leave out steps
python -m trade_ideas.combined.auto_pipeline --force-x --force-gemini
```

## Trading tools: evidence, safety, risk, alerts, track record

| Module | What it does | Settings |
|---|---|---|
| `trade_ideas/edge/evidence.py` | Expected return vs SPY per idea over the `[edge] scorecard_horizon` hold (10 trading days). It combines the author's average return (each call capped at ±`return_cap_pct`), shrunk toward the average by `shrinkage_calls`, with Signal-lab bucket effects that keep their sign on the newest `oos_fraction` of calls, are beyond one standard error, and have ≥ `oos_min_calls` calls in each half. | `[edge]` |
| `trade_ideas/edge/scorecard.py` (`signal_scorecard`) | Signal lab's **Signal scorecard across holds**: one row per signal with the spread between its best and worst bucket and its IC (rank correlation with the forward return) at 5, 10 and 20 trading days. *Steady* means the IC has one sign at every hold and is at least 2 standard errors from zero at each. Two signals were added: *Other authors' lean on the market* (crowd agrees / split / against, from the same prior window as confluence, so it can feed evidence once it holds out of sample) and *Author's record so far* (only the author's calls that closed before this entry; never added to evidence, since the author record already is). | `[edge]` |
| `trade_ideas/combined/combined_rankings.py` | Takes up to `candidate_pool` reviewed ideas per source. It drops muted authors and ideas under `min_detail_score`, and orders the rest by safety flags, then evidence, then detail. One slot per author and ticker, at most 2 per author. The top N go to Gemini, which is told to rank by evidence. | `[edge]`, `[pipeline]` |
| `trade_ideas/edge/strategy.py` | Signal lab's **Strategy backtest**: trades a rule like a small account with the scorecard's entry timing, `slippage_bps` each way, and an author record built only from calls already closed. Open trades are marked at every close from the cached daily bars, so the curve, Sharpe and drawdown include dips while a trade is open. An optional stop sits a chosen number of ATRs from the entry (ATR from the 14 sessions before the fill); a day that opens past it exits at that open. Besides older vs newer calls, the calls are cut into 4 equal stretches and the rule is run on each alone, with whether it beat SPY in each. | `[edge]` |
| `trade_ideas/edge/safety.py`, `trade_ideas/core/earnings.py` | Flags: price < `min_price`, 20-day $ volume < `min_dollar_volume`, earnings within `earnings_lookahead_days` (Nasdaq calendar, cached per day), already Extended/Target hit/Invalidated, and possible hype. Hype is a burst of 3× the usual calls on a thin stock, or mostly from authors first seen recently. Against market: the idea's direction fights the current SPY trend (serious only with `hard_filter`). | `[safety]`, `[regime]` |
| `trade_ideas/edge/regime.py` | Labels each trading day: SPY trend `up` (close above the `trend_ma`-day average and the `slope_ma`-day average higher than `slope_days` sessions ago), `down` (the mirror), `chop` otherwise; VIX `calm` < `vix_calm`, `stressed` > `vix_stressed`. A call takes the label from the last close *before* its day (no look-ahead). Signal lab features *Call vs market trend* (with / against / chop) and *Market volatility* count in evidence only if they hold out of sample. Badge on Combined ideas and Setups. | `[regime]` |
| `trade_ideas/edge/price_signals.py` | Two Signal lab signals from the stock's own bars, read at the close *before* the call: *Call vs the stock's own recent move* (the `momentum_days` return signed by the call: strongly against / against / with / strongly with, split at ±`momentum_strong_pct`) and *Stock's daily range* (14-day ATR % under `stock_vol_low_pct`, between, or over `stock_vol_high_pct`). Like every signal they reach the evidence score (and so the ranking on Combined ideas) only once a bucket holds up on newer calls, and they can filter the Strategy backtest. | `[edge]` |
| `trade_ideas/edge/attention.py` | **Unusual attention** (Signal lab's 👀 tab and the signal *Unusual attention: crowd early or late*): mentions of a market over `attention_days` (X, Stocktwits and YouTube calls, either way) against its own rate over the `attention_baseline_days` before; `attention_ratio`× with at least `attention_min_mentions` is unusual. The price move over the same sessions in 14-day ATRs then says **early** (under `attention_late_atr` ATRs the crowd's way), **late** (that far or more) or **against the move**. A past call counts only mentions on days before it and the close before it. Tested in Signal lab; not added to the evidence score yet, since live ideas aren't tagged with it. | `[edge]` |
| `trade_ideas/stocktwits/attention_trends.py` | **Building or fading on Stocktwits** (under Signal lab's 👀 tab): the 📡 button reads, in the background, watchers (`get_symbol`) and Stocktwits' daily message-volume score (`get_message_volume_history`) for up to `trend_symbols` tickers, unusual ones first, and saves each check in `st_attention`. Chatter: the last `trend_recent_days` closed days against the `trend_base_days` before (`trend_min_points` either way). Watchers: now against the oldest saved count at least `trend_watch_days` back, from earlier checks and Market brief trending lists (`trend_watch_pct`). Context only, not a tested signal. | `[edge]` |
| `trade_ideas/edge/idea_tracker.py` | Records every ranking's candidate pool (`idea_candidates`). It scores each idea with a 5-minute entry after the post (else the daily rule), `slippage_bps` each way, returns vs SPY, and a replay of the plan. Options ideas are counted separately. It also auto-journals the top `auto_journal_top` picks. | `[edge]` |
| `trade_ideas/edge/your_edge.py` | **🆚 Your edge versus the app's** on the Journal: trades you took (journal entries marked open or closed) against the ideas the consolidation ranked 1 to 3 from 10 days before your first trade on, both scored like the Track record (first tradeable price after logging or ranking, `slippage_bps` each way, the `scorecard_horizon`-day return vs SPY). Your trades are matched with the ranked idea they came from (same post, else same ticker and side ranked in the 10 days before), which splits them into the app's picks and your own; setups you passed on are scored too. Shows your average minus the app's top 3, and the top-3 ideas you took minus those you skipped. | `[edge]` |
| `trade_ideas/edge/risk.py` | Position size = account × risk % ÷ distance to stop (or `atr_stop_multiple` × ATR), cut to the room left under `max_portfolio_risk_pct` of the account at risk across trades marked open (watching entries don't count; each open trade uses its saved shares, else the size from its stop, and one with no stop counts at an ATR stop, never zero). Taking a setup journals it as open with its shares. Warns about too many trades, all-one-direction books, risk above the cap, open trades with no stop and 60-day correlation ≥ `correlation_threshold` between trades on the same side; correlated tickers are grouped so Setups and Journal show how many *separate* bets the book holds, and the net exposure weighted by each stock's 60-day beta to SPY. Logs take/pass decisions (`trade_decisions`) and replays them in hindsight. | `[risk]` |
| `trade_ideas/core/catalysts.py` | **Catalysts in hold** on Setups (a column and the take/pass panel): earnings, an estimated IPO lock-up expiry and S&P 500 adds or removals from today to the end of a full plan hold. Lock-ups are the pricing date in Nasdaq's free IPO calendar plus `lockup_days` (an estimate: the calendar doesn't state the lock-up). Index changes come from the change table on Wikipedia's S&P 500 list, which is updated when S&P announces them. Both are cached in SQLite and refreshed by the pipeline and Setups' **Refresh prices**; until a source is saved, Setups says so instead of showing a blank as "none". | `[catalysts]` |
| `trade_ideas/edge/odds.py` | **Target first** and **exp. R** on Setups (columns and the take/pass panel): past plans with an entry, target and stop are replayed (`plan_fill_bars`, `plan_hold_bars`) and matched to the idea by side, reward:risk (under 1.5 / 1.5-2.5 / 2.5+) and stop distance in 14-day ATRs from the close before each post (under 1 / 1-2 / 2+), loosened until there are `odds_min_similar`. The chance of each ending has one imaginary target and stop added; expected R = P(target) × the idea's R:R + P(stop) × the average stopped R + P(time-out) × the average timed-out R, before costs. A caption re-runs it on the newest 30% of plans using only plans that had ended before each was posted. | `[edge]` |
| `trade_ideas/edge/hold_risk.py` | Swing-hold warnings: earnings inside the hold, ideas that move together, and **shorts into strength**. A short is flagged when the stock is above its rising 20- and 50-day averages, within 5% of its 20-day high after a 10%+ climb, or a new listing (under 60 sessions) within 10% of its day-1 high; any short with no stop is flagged too. The warning gives a stop (the post's, or just above the 20-day high, or a new listing's high since it listed) and the size and dollar risk that stop gives, under the portfolio cap. Shown on Setups (a **short risk** column, the take/pass panel and its checklist) and in the Journal's **Needs attention**. | `[risk]` |
| `trade_ideas/edge/fractal.py` | Fractal tools from cached daily bars, each read at the close *before* a call. **Look-alikes** (Setups column and take/pass panel): the last `window` closes as a shape (log prices minus their mean, over their spread) matched by correlation with every past window of every cached ticker, starting every `stride` sessions; the best `matches` (none from one ticker within a window of each other, and in Signal lab only windows whose outcomes ended before the call) with what they did `horizons` sessions later, scaled to the ticker's volatility. **Hurst exponent** (Signal lab's 🌀 section): slope of log root-mean-square L-day moves on log L over `hurst_window` sessions; ≥ `hurst_trending` trends, ≤ `hurst_reverting` snaps back. A short into strength in a trending stock adds that to its warning; a mean-reverting one adds a note. **Measured move** (Setups): the longest base of `base_min_bars`-`base_max_bars` sessions ending within `breakout_window` sessions whose range is ≤ `base_tightness` × ATR × √length, with 0.5× and 1× targets from the side the idea bets on; **1× first** replays past calls' measured-move plans (entry at the close before the call, stop at the base's other side) through `odds.estimate`. Signal lab signals *Past look-alikes*, *Call vs a base breakout* and *Call vs the stock's tendency (Hurst)* are scorecard-only (not in evidence). **Market look-alikes** on the Market brief: `market_symbol`'s last `market_window` sessions against its own full history (📚 button: Yahoo range max, own table `price_bars_long`, at most every `long_history_days`). | `[fractal]` |
| `trade_ideas/edge/ipo_base.py` | **IPO path** on Setups for IPOs priced within `ipo_recent_days`: the stage against the offer price (Nasdaq's IPO calendar, saved in `ipo_deals` by `catalysts.refresh_ipo_history` for `ipo_history_days`) and the day-1 high: holding above the offer, under it, reclaimed it after a dip, or above the day-1 high (with or without a dip first). The take/pass panel lists past saved IPOs that reached the same stage the same way and what they did `ipo_horizons` sessions later (only those whose sessions ended before today). Setups' **Refresh prices** also refreshes the newest `ipo_compare_max` IPOs. | `[fractal]`, `[catalysts]` |
| `trade_ideas/combined/alerts.py` | Alerts once (`idea_alerts`) for ideas ranked ≤ `min_rank` with a full plan, a positive author record, no flags, and price at or before the entry. Delivery is a Windows toast, plus optional SMTP email or ntfy.sh push (see `.env.example`). | `[alerts]` |
| `trade_ideas/edge/regime.py` (`market_state`, `by_state`) | **Market state** on the Market brief: `stressed` (VIX stressed or spiking, or a down trend while the 10-year yield, Yahoo ^TNX, moves `rates_move_bp` in `rates_days`), `calm` (up trend, VIX not stressed, yield steady), else `choppy`. The brief shows how longs, shorts and each Signal lab bucket did in each state (each call tagged from the close before it) and mutes a side with at least `mute_min_calls` calls in today's state averaging `mute_min_se` standard errors below zero; Gemini is told which side is muted. | `[regime]` |
| `trade_ideas/combined/market_brief.py` (`top_posts`, `checked`) | **Why it's trending** on the Market brief: the brief reads the most-engaged Stocktwits posts of the top `why_symbols` trending names (posts that are only tickers dropped, `why_posts` most-liked kept) and the same Gemini call writes one line per name from those posts only. Lines for names whose posts weren't read are dropped, and the post texts are not saved with the brief (only how many were read). | `[brief]` |
| `trade_ideas/combined/market_brief.py` (`themes`) | **Theme groups** on the Market brief: candidates whose daily returns over the last `theme_days` sessions (closes up to the brief's day only) average at least `theme_min_corr` correlation are grouped by average-linkage clustering (at most `max_themes` groups of up to 6). The brief's Gemini call names each group and writes one shared summary; the page shows the group in place of separate trending rows. Notes for groups that weren't computed are dropped. | `[brief]` |
| `trade_ideas/combined/market_brief.py` (`mood_change`, `mood_read`) | **Mood change** on the Market brief and For you: for the `mood_symbols` busiest names the brief reads Stocktwits' daily mood history and compares today's score with the day `mood_days` closed sessions back (today's unfinished day is never used). A move of `mood_min_move` points with a 5-day price move of `mood_min_price_pct` the same way is *momentum*; the opposite way is *contrarian* (flagged on idea cards). For you shows the newest brief's moods on each post's tickers, without calling Stocktwits. | `[brief]` |

The pipeline adds a **prices** step (daily bars for every candidate, 5-minute bars for tracked ideas, earnings dates) before Gemini, and an **alerts** step after it. The scheduled task repeats every `market_hours_interval_minutes` with `--scheduled`. Outside 9:30–16:00 New York time a run exits unless `interval_minutes` have passed since the last one. X is scraped at most every `x_min_interval_market_minutes` in market hours and `x_min_interval_minutes` otherwise. An alert that no channel delivered isn't recorded, so the next run tries it again. Without a Follow verdict, an author passes the alert check only with at least `min_calls` scored calls and a shrunk record above both zero and the average call. Journal entries and take/pass decisions are replayed from the first daily bar after they were logged (New York time).

Market hours (entry timing, cadence) always use New York time. Calendar days follow `[market] timezone`.

## Troubleshooting

| Symptom | Fix |
|---|---|
| Run fails with "X session has expired" | Run `python -m trade_ideas.x.x_trade_scraper --login` again. |
| Google says "This browser or app may not be secure" | Use installed Chrome (`--channel chrome`, the default), not the bundled Chromium. |
| "set ANTHROPIC_API_KEY ..." | Add the named key to `.env`, or pick another `--provider`. |
| A run seems stuck or the Admin page says one is running | Use **Stop run** or **Clear stale run** on the Admin page; stale locks and runs also clear automatically after `adhoc.stale_run_minutes`. |
| Few new posts per run | Scrape a chronological feed (a List or "Following") so early stopping works. |
| Stocktwits says it isn't connected or the sign-in expired | Use **Sign in with saved browser** on the Stocktwits **Connection** page (or `python -m trade_ideas.stocktwits.stocktwits_client login --browser`) so future expiries renew automatically. |
| Stocktwits sync stops early ("time budget") | Normal for a first sync or a long gap; click **Load older** for history, and sync more often to avoid skipped posts. |

## Privacy, security and terms

- `.env`, `x_browser_profile/` (your logged-in session), `stocktwits_oauth.json` (Stocktwits
  tokens), `seen_tweets.db*` (database and backups), `dashboard_prefs.json`, `logs/` and `eval/`
  are git-ignored. Never commit them.
- Posts you scrape are sent to your chosen LLM provider; don't use the tool if
  you can't share that content with them.
- Automated scraping may be restricted by X's terms of service. You are
  responsible for how you use this tool.

## Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The suite includes headless-browser tests (it needs `playwright install
chromium`) and Streamlit page tests. It makes no network or LLM calls, and it
doesn't touch your real database, schedule or `.env` secrets.
