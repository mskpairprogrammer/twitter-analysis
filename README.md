<img width="2550" height="1347" alt="App screenshot" src="https://github.com/user-attachments/assets/45f55393-8c32-4a11-a19a-87239c80e3ab" />

# Trading-idea finder for X and Stocktwits

Reads the posts of the people you follow on **X** and **Stocktwits**, finds the ones that contain a
real trade idea, ranks them by **how well each author's past calls actually did**, and checks every
idea against live prices before you act on it.

It runs on your own PC. Once set up, one scheduled task keeps everything current with no clicks.

> ⚠️ Results are an AI's reading of social media posts, not financial advice. Check the original
> post and the chart yourself before trading.

---

## What you get

- **One ranked list** of trade ideas from both networks (Combined ideas). Each idea shows its entry,
  stop and target, an **evidence** score and safety flags.
- **A track record** that shows whether the top picks beat a random idea from the same feed. If they
  don't, the app says so.
- **Checks before you trade:** whether price is still at the entry, reward:risk, upcoming earnings,
  penny stocks and thin volume, position size, and a take/pass checklist.
- **Alerts** (Windows pop-up, optionally email or phone) when a strong setup appears that hasn't
  triggered yet.
- **A Gemini chat** about your ideas, charts and scenarios. Every conversation is saved for 30 days,
  each with its own link.

---

## The big picture

```mermaid
flowchart LR
    subgraph Collect["1 · Collect"]
        X["𝕏 X feed<br/>(your Chrome)"]
        ST["💬 Stocktwits feed<br/>(MCP API)"]
    end
    subgraph Read["2 · Read (local Ollama, free)"]
        C["Is it a trade idea?<br/>ticker · bullish / bearish"]
        R["Score the setup detail<br/>entry · stop · target"]
    end
    subgraph Rank["3 · Rank"]
        E["Evidence<br/>author track record vs SPY"]
        G["✨ Gemini<br/>final combined list"]
    end
    subgraph Act["4 · Decide"]
        UI["🧭 App: ideas, setups,<br/>journal, track record, chat"]
        A["🔔 Alerts"]
    end
    X --> C
    ST --> C
    C --> R --> E --> G --> UI
    G --> A
    DB[("SQLite<br/>seen_tweets.db")]
    C -.-> DB
    R -.-> DB
    G -.-> DB
    DB -.-> UI
```

Posts are stored in three layers in one local SQLite file:

| Layer | Holds |
|---|---|
| 🥉 Bronze | Raw posts, exactly as collected |
| 🥈 Silver | Each post after the AI read it: trade idea or not, ticker, sentiment |
| 🥇 Gold | Daily totals per ticker and per author, used for the charts |

---

## Quick start (Windows PowerShell)

```powershell
# 1. Install
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
playwright install chromium
copy .env.example .env                       # put your GEMINI_API_KEY in .env

# 2. Local AI (free, runs on your PC)
ollama pull llama3.2:latest

# 3. One-time sign-ins (both with Google)
python x_trade_scraper.py --login
python stocktwits_client.py login --browser

# 4. Open the app
streamlit run app.py                         # http://localhost:8501
```

Then:

1. On **Combined › Automation**, check the setup list and click **Save schedule**.
2. In `config.toml`, set `[risk] account_size` and `risk_per_trade_pct` to match your account.
3. Optional: add email or phone alert settings to `.env` (see `.env.example`).

`.\install_shortcut.ps1` adds a desktop shortcut that opens the app in its own window.

---

## Day-to-day use

```mermaid
flowchart LR
    A[🧭 Combined ideas<br/>read the ranked list] --> B[🎯 Setups<br/>still at entry? flags? size?]
    B --> C{Checklist}
    C -- Take --> D[📓 Journal<br/>paper trade + exposure]
    C -- Pass --> E[Logged pass]
    D --> F[📈 Track record<br/>is the ranking any good?]
    E --> F
    A --> G[💬 Ask Gemini<br/>about a chart or scenario]
    G --> H[🗂️ Chat history]
```

1. **Combined ideas:** the ranked list for the period chosen in the sidebar. The `evidence` column
   is the expected 5-day return vs SPY, from measured history. `flags` lists any safety warnings.
2. **Edge › Setups:** live price check. Prefer setups that are **At entry** or **Waiting**, have no
   flags, and have a sensible size. Then click **Take** (journals it) or **Pass**.
3. **Edge › Journal:** your paper trades, total risk, correlated positions, and whether your
   take/pass decisions were right in hindsight.
4. **Edge › Track record:** after a few weeks of data, this tells you whether the top ranks beat a
   random idea. Until they do, treat the list as reading material, not signals.

---

## The automatic pipeline

One Windows scheduled task (`auto_pipeline.py`) does everything:

```mermaid
flowchart TD
    S([⏱️ Every 15 min in market hours,<br/>hourly otherwise]) --> O[Start Ollama if needed]
    O --> X[X: renew login if needed →<br/>scrape + classify]
    X --> T[Stocktwits: renew sign-in if needed →<br/>sync + classify]
    T --> R[Review ideas for the period<br/>chosen in the app]
    R --> P[💲 Prices, 5-minute bars,<br/>earnings dates]
    P --> N{Anything new?}
    N -- yes --> G[Order by evidence, flag unsafe ideas →<br/>✨ Gemini ranking → track record]
    N -- no --> A
    G --> A[🔔 Alerts for strong,<br/>untriggered setups]
    A --> D([✅ Status on Combined › Automation])
```

- Market hours are 9:30–16:00 New York time. In market hours X is scraped every 30 minutes,
  otherwise every 2 hours.
- A failed step never stops the later steps.
- Sign-ins renew themselves from your saved Google sessions. The tool **never types a password or
  solves a CAPTCHA**: if Google asks for one, that step says so and you sign in once more.
- An alert fires once per idea. It needs a top-10 rank, a proven author, a full plan (entry plus
  stop or target), no flags, and price still at or before the entry.

---

## How ideas are ranked

```mermaid
flowchart LR
    P[Reviewed ideas] --> G1{Setup detail<br/>≥ 40?}
    G1 -- no --> X1[left out]
    G1 -- yes --> E[Evidence score]
    E --> F[Safety flags]
    F --> GM[✨ Gemini picks<br/>the final list]
```

| Step | What it means |
|---|---|
| **Detail is only a bar** | A post must state enough (entry, stop, target, thesis) to be considered, but more detail doesn't make an idea rank higher. |
| **Evidence** | The author's average past return vs SPY. Few calls are pulled toward the average, and one huge move is capped. Signal-lab patterns are added only if they also held up on newer calls. |
| **Safety flags** | Penny stock, thin volume, earnings within 14 days, setup already ran or got stopped out, possible hype. Flagged ideas go to the bottom and never alert. |
| **Variety** | One slot per author and ticker, at most 2 per author. |
| **Honest scoring** | Outcomes use the first 5-minute bar after the post, slippage on both sides, and returns vs SPY. Options ideas are counted separately. |

---

## The app at a glance

The app opens on **Combined ideas**. The sidebar has the section switcher and **one date panel**
shared by every page and by the pipeline.

| Section | Page | What it's for |
|---|---|---|
| 🧭 **Combined** | Combined ideas | The ranked list, a sentiment chart and the Gemini chat |
| | Automation | Setup checklist, last run, schedule, alerts (with a test button) |
| | Chat history | Saved Gemini chats with search. Each has its own link (`/chat-history?id=…`) and can be continued |
| 𝕏 **X** | Feed | Gold · Top ideas · Trends · Silver · Bronze · Prices · Runs |
| | Admin | Run a scrape now, schedule it, reset the data |
| 💬 **Stocktwits** | Feed | The same tabs and layout as X |
| | Symbol pulse | Live price, sentiment and recent posts for any ticker |
| | Connection | Your account and the saved-browser sign-in |
| 🎯 **Edge** | Setups | Live price check, flags, position size, take/pass checklist |
| | Author scorecard | Which authors' calls actually worked (Follow / Fade) |
| | Signal lab | Which signals predict returns, and whether they hold up on newer data |
| | Confluence | Tickers where several people agree, or disagree |
| | Journal | Paper trades, exposure warnings, decisions in hindsight |
| | Track record | Do the top-ranked ideas beat a random idea? |

---

## Settings

| Where | What |
|---|---|
| `config.toml` (in git, no secrets) | Every default, by section: `[llm]` models · `[scraper]` X feed · `[stocktwits]` · `[pipeline]` schedule and limits · `[market]` timezone · `[edge]` ranking and backtests · `[safety]` flags · `[risk]` account size and risk per trade · `[alerts]` · `[chat]` retention days |
| `.env` (never committed) | `GEMINI_API_KEY`, optional `OPENAI_API_KEY` / `ANTHROPIC_API_KEY`, `ADMIN_PASSWORD`, optional alert channels (`SMTP_*`, `ALERT_EMAIL_TO`, `ALERT_NTFY_TOPIC`) |

`python settings.py` prints the active settings.

---

## What stays on your PC

| Data | Goes to |
|---|---|
| Every post's text | Local **Ollama** only |
| Top ideas (ticker, levels, short quotes), your chat questions and images | **Google Gemini** |
| Tickers | Yahoo Finance (prices) and Nasdaq (earnings dates) |
| Alert text | ntfy.sh or your email provider, **only if you set them up** |
| Logins, tokens, database, saved chats, logs | Stay local and are git-ignored |

Automated scraping may be restricted by X's terms of service. You are responsible for how you use
this tool.

---

## Useful commands

```powershell
python auto_pipeline.py                        # run the whole pipeline once, now
python auto_pipeline.py --skip x_scrape        # leave out a step
python auto_pipeline.py --force-gemini         # re-rank even if nothing is new
python x_trade_scraper.py --max-posts 50       # scrape X only
python stocktwits_client.py status             # check the Stocktwits sign-in
python settings.py pipeline                    # show one settings section
.\.venv\Scripts\python.exe -m unittest discover -s tests   # run the tests
```

## Troubleshooting

| Symptom | Fix |
|---|---|
| A step on Automation says the X login expired | Run `python x_trade_scraper.py --login` and sign in with Google |
| Stocktwits says it isn't connected | Stocktwits › Connection › **Sign in with saved browser** |
| No evidence scores or flags | Edge › Setups › **Refresh prices** (or wait for the next pipeline run) |
| Track record says "not enough data" | Normal at first. It needs about 30 top-10 ideas that are at least 5 trading days old |
| "Page not found" pop-up on the first visit to a direct link | Close it. A Streamlit quirk right after the app starts; the right page is already open behind it |

## Project map

```
app.py                     app entry point: sidebar, sections, pages
auto_pipeline.py           the scheduled end-to-end run
x_trade_scraper.py         X scraper          x_login.py             X auto re-login
stocktwits_client.py       Stocktwits API     stocktwits_browser.py  Stocktwits auto sign-in
extractors.py              LLM providers (Ollama, Gemini, OpenAI, Claude)
combined_rankings.py       Gemini ranking and chat
evidence.py · safety.py    evidence score · safety flags
idea_tracker.py            track record of every ranking
risk.py · alerts.py        sizing, exposure, decisions · alerts
earnings.py · market_data.py   earnings calendar · daily and 5-minute prices
chat_store.py              saved Gemini chats
date_window.py · feed_ui.py    shared date panel · shared feed layout
medallion.py · stocktwits_store.py   database schema
edge_pages/ · stocktwits_pages/      pages          tests/   test suite
```

📖 Every flag, setting, table and edge case is in [docs/REFERENCE.md](docs/REFERENCE.md).
