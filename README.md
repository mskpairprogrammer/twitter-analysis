<img width="2550" height="1347" alt="2026-11-27_22-56-30" src="https://github.com/user-attachments/assets/45f55393-8c32-4a11-a19a-87239c80e3ab" />
# X trading-tip scraper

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
- **Stocktwits source (no Playwright).** Your Stocktwits following feed is pulled over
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
python x_trade_scraper.py --login               # one time: log in by hand
python x_trade_scraper.py --max-posts 50 --headless   # scrape in the background
streamlit run app.py                            # open http://localhost:8501
```

`streamlit run dashboard.py` still opens the X dashboard on its own.

`playwright install chromium` is needed by the test suite. The scraper itself
uses your installed Google Chrome (see below).

## Project layout

| File | Purpose |
|---|---|
| `x_trade_scraper.py` | Playwright scraper and command-line entry point |
| `extractors.py` | LLM providers (OpenAI, Claude, Gemini) and the `TradeTip` schema |
| `medallion.py` | SQLite schema: bronze, silver, gold views, run log |
| `config.toml`, `settings.py` | Non-secret settings and the loader |
| `analytics.py` | Period and aggregation helpers for the dashboard |
| `app.py`, `dashboard.py`, `pages/Admin.py`, `admin_ops.py` | Streamlit UI (`app.py` is the entrypoint with the X / Stocktwits switch) and the operations behind the Admin page |
| `stocktwits_client.py`, `stocktwits_store.py`, `stocktwits_ui.py`, `stocktwits_pages/` | Stocktwits over MCP: OAuth client, storage and sync, shared UI helpers, and the Feed / Symbol pulse / Connection pages |
| `launch_app.py`, `install_shortcut.ps1` | Standalone desktop-app launcher (Chrome/Edge `--app` mode) and Windows shortcut installer |
| `compare_models.py` | Score LLMs against your own hand labels |
| `schedule_task.ps1` | Windows Task Scheduler setup |
| `tests/` | Unit and browser tests |

## First run: manual login (once)

```powershell
python x_trade_scraper.py --login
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
python x_trade_scraper.py
python x_trade_scraper.py --target-url https://x.com/i/lists/123456789 --max-scrolls 20 --headless
python x_trade_scraper.py --max-posts 100 --no-headless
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
and skipped. A failed LLM call is not recorded as seen, so the post is retried
on the next run. Each new text post is sent to the chosen LLM provider and may
incur charges.

## Configuration

Settings live in two places:

- **`config.toml`** (committed, no secrets): default LLM provider and model per
  provider, scraper defaults (feed URL, scrolls, browser channel, headless,
  profile and database paths), the timezone used to bucket days, "Run now" form
  defaults, and the scheduled-task defaults (name, times, posts, scrolls,
  background mode). Edit it to change a default everywhere, including the Admin
  page and `schedule_task.ps1`.
- **`.env`** (never committed): API keys (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`,
  `GEMINI_API_KEY`) and `ADMIN_PASSWORD`, plus optional per-machine overrides
  such as `LLM_PROVIDER`, `OPENAI_MODEL`, `TARGET_URL`, `DB_PATH` and
  `SCHEDULE_TASK_NAME`. See `.env.example`.

Precedence is command-line flag, then environment / `.env`, then `config.toml`.
`python settings.py [section]` prints the active configuration. Relative paths
resolve from the project folder.

## Choosing the LLM

| Provider | Model variable | API key variable |
|---|---|---|
| OpenAI (`openai`) | `OPENAI_MODEL` | `OPENAI_API_KEY` |
| Anthropic Claude (`anthropic`) | `ANTHROPIC_MODEL` | `ANTHROPIC_API_KEY` |
| Google Gemini (`gemini`) | `GEMINI_MODEL` | `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) |

The default provider and each provider's default model are in `config.toml`
(`[llm]` and `[llm.models]`). Model precedence is: `--model` flag, then the
provider's own variable above, then `LLM_MODEL` (which applies only to the
provider chosen by `LLM_PROVIDER`), then `config.toml`. Because each provider has
its own variable, comparisons across providers never send one provider's model
name to another.

```powershell
python x_trade_scraper.py --provider anthropic --model claude-haiku-5-5
```

All providers share one prompt and the same `TradeTip` schema, so output is
comparable (`extractors.py`; add a provider there). Silver records which model
produced each row, as `provider:model`. Model names change often; when a default
is retired, update `[llm.models]` in `config.toml`.

### Comparing models on your own posts

```powershell
python compare_models.py sample --n 50          # writes eval\labels.csv
# open eval\labels.csv, fill label_is_tip (yes/no) and, for tips, label_ticker,
# label_sentiment (bullish/bearish/neutral) and label_level
python compare_models.py run --models openai anthropic gemini
python compare_models.py run --models openai:gpt-4o-mini anthropic:claude-haiku-5-5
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
`medallion.py`:

| Layer | Object | Contents |
|---|---|---|
| 🥉 Bronze | `bronze_tweets` | Raw scraped posts (author, link, text, feed URL, the post's own `posted_at`, scrape time). Written before the LLM call, so raw data survives LLM failures. |
| 🥈 Silver | `silver_tips` | One row per analyzed post: LLM-parsed `is_trading_tip`, `ticker` (uppercased, `$` stripped), `sentiment`, `entry_or_level`, `thesis`, model, timestamps. Placeholder values like "not specified" become NULL. |
| 🥇 Gold | `gold_ticker_daily`, `gold_author_daily`, `gold_daily_overview` | Daily SQL views per ticker, per author, and headline totals. The dashboard sums days to answer any period. |
| ⚙️ Ops | `runs` | One row per scraper run: start and end, posts captured, tips found, status and error. |

Every post has a `market_date`: the calendar day of its own timestamp in the
configured timezone (US/Eastern by default), falling back to when it was
captured. `seen_tweets` is the dedup table used for early stopping. Schema setup
runs once per database (tracked with `PRAGMA user_version`), and older databases
are migrated automatically.

## Dashboard

```powershell
streamlit run dashboard.py
```

Opens at http://localhost:8501. The sidebar **Period** presets (Today, Last 7
days, Last 30 days, All time, Custom) and **Created from / Created to** date
pickers filter every chart and table by post creation date, and stay synced
with URL query parameters (`?start=YYYY-MM-DD&end=YYYY-MM-DD` or
`?period=Today`). Tabs:

- **Gold:** ticker sentiment chart, consensus table, author leaderboard.
- **Trends:** net sentiment over time, plus "what changed" (new, flipped and
  shifted tickers versus the previous active day).
- **Silver:** parsed tips, filterable, with post links.
- **Bronze:** searchable raw posts.
- **Runs:** scraper history and failures.

Run the scraper in another terminal and refresh to see new data. The database
location is `scraper.database` in `config.toml` (or `DB_PATH`).

### Standalone app (Windows)

To launch the dashboard as a standalone chromeless window (no terminal, no browser
tabs) that automatically stops Streamlit when you close the window:

```powershell
.\install_shortcut.ps1            # creates Desktop and Start Menu shortcuts
.\install_shortcut.ps1 -Remove    # removes them
```

Or run it directly without a console window:

```powershell
.\.venv\Scripts\pythonw.exe launch_app.py
```

The launcher uses a separate window profile under `logs/app_window_profile/` (never
touching `x_browser_profile/`), falls back to Microsoft Edge if Chrome isn't
installed, and accepts `--port` and `--keep-running`.

## Admin page (ad hoc runs and schedule)

The dashboard has an **Admin** page in its sidebar (http://localhost:8501/Admin):

- **Run now:** start a scrape immediately with a chosen number of posts and
  scrolls and an optional feed URL. Right under the Start button you get an
  instant confirmation (and a toast), then a live banner with the run's PID,
  elapsed time and posts/tips so far, plus a Stop button. Below that, a counter
  strip (trips made, posts retrieved, trading tips found, tip rate) shows
  totals from the run log. A "trip" is one run of the scraper to X, scheduled or
  manual, and the totals count up while a run is in progress. It runs in the
  background (headless, no window) by default; untick that to watch the browser.
  The log and recent runs are listed underneath. Only one run at a time is
  allowed because the browser profile can't be shared.
- **Schedule:** create, edit, enable or disable, and delete the Windows Task
  Scheduler job (weekday and weekend times, posts and scrolls per run, and
  background mode). It shows the next run, last run and last result. This is the
  same task that `schedule_task.ps1` manages.
- **Reset data:** purge bronze, silver and the seen-post list (gold is views over
  them) and optionally start a fresh load straight away. You must type `PURGE`
  to confirm. A backup copy of the database (`seen_tweets.db.bak-<timestamp>`) is
  saved first, and you can keep or clear the run history and counters. It refuses
  to run while a scrape is in progress.

The Admin page can launch scrapes using your X session and LLM API keys, so the
server is bound to `127.0.0.1` (see `.streamlit/config.toml`). Set
`ADMIN_PASSWORD` in `.env` to also require a password. Don't expose the port to a
network.

## Daily scheduling (Windows Task Scheduler)

```powershell
.\schedule_task.ps1 -DryRun                    # preview
.\schedule_task.ps1                            # register the task "XTradeScraper"
Start-ScheduledTask -TaskName XTradeScraper    # run once now
.\schedule_task.ps1 -Unregister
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
Playwright, no LLM). In the app, use the **X scraper / Stocktwits** switch at the top of the sidebar.

```powershell
python stocktwits_client.py login      # one time: authorize in your browser (or use the Connection page)
python stocktwits_client.py status     # shows the connected account
streamlit run app.py
```

- **Feed** pulls your *following* feed into `st_messages` (same SQLite database) and shows it in
  the familiar gold / trends / silver layout. **Sync new** fetches what is new; **Load older**
  continues backwards. Posts that mention a `$SYMBOL` count toward symbol sentiment.
- **Symbol pulse** shows live price, sentiment, volume and message volume for any ticker, then
  posts about it from **people you follow** (from your synced feed) and the **most-engaged public
  posts** (ranked by likes + replies + reshares; not limited to people you follow).
- **Connection** shows the signed-in account and lets you connect or disconnect.
- Each sync also snapshots prices (`st_prices`), because MCP only exposes current prices;
  these accumulate so past calls can be scored later.
- Tokens live in `stocktwits_oauth.json` (git-ignored). Settings are in `config.toml` `[stocktwits]`.
- **Rate limit:** Stocktwits allows a burst of about 25 calls, then roughly one every 5 seconds. A
  feed page holds about 30 messages, so a sync stops after `time_budget_s` (default 90 s, about a
  day and a half of your feed) and says so. Sync regularly so catching up stays cheap.
- `.vscode/mcp.json` also registers the same server for Copilot/VS Code chat.

## Troubleshooting

| Symptom | Fix |
|---|---|
| Run fails with "X session has expired" | Run `python x_trade_scraper.py --login` again. |
| Google says "This browser or app may not be secure" | Use installed Chrome (`--channel chrome`, the default), not the bundled Chromium. |
| "set ANTHROPIC_API_KEY ..." | Add the named key to `.env`, or pick another `--provider`. |
| A run seems stuck or the Admin page says one is running | Use **Stop run** on the Admin page; stale locks clear themselves after `adhoc.stale_run_minutes`. |
| Few new posts per run | Scrape a chronological feed (a List or "Following") so early stopping works. |
| Stocktwits says it isn't connected or the sign-in expired | Use the Stocktwits **Connection** page, or run `python stocktwits_client.py login`. |
| Stocktwits sync stops early ("time budget") | Normal for a first sync or a long gap; click **Load older** for history, and sync more often to avoid skipped posts. |

## Privacy, security and terms

- `.env`, `x_browser_profile/` (your logged-in session), `stocktwits_oauth.json` (Stocktwits
  tokens), `seen_tweets.db`, `logs/` and `eval/` are git-ignored. Never commit them.
- Posts you scrape are sent to your chosen LLM provider; don't use the tool if
  you can't share that content with them.
- Automated scraping may be restricted by X's terms of service. You are
  responsible for how you use this tool.

## Tests

```powershell
python -m unittest discover -s tests -v
```

The suite includes headless-browser tests (it needs `playwright install
chromium`) and Streamlit page tests. It makes no network or LLM calls, and it
doesn't touch your real database, schedule or `.env` secrets.
