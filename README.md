<img width="2550" height="1347" alt="App screenshot" src="https://github.com/user-attachments/assets/45f55393-8c32-4a11-a19a-87239c80e3ab" />

# Trading-idea finder for X and Stocktwits

This tool reads the posts of the people you follow on **X** and **Stocktwits**. It
picks out the posts that contain real trade ideas (a ticker, a direction, an entry,
a stop or a target) and scores them. **Google Gemini** then merges the best ideas
into one ranked list.

Everything runs on your own computer, and one scheduled task can keep it up to date
with no clicks.

> ⚠️ The results are an AI's reading of social media posts. They are **not financial advice**.

---

## How it works

```mermaid
flowchart LR
    subgraph Collect["1 · Collect"]
        X["𝕏 X feed<br/>(Chrome + Playwright)"]
        ST["💬 Stocktwits feed<br/>(MCP API)"]
    end

    subgraph Understand["2 · Understand (local Ollama)"]
        C["Classify each post<br/>is it a trade idea?<br/>ticker · bullish/bearish"]
        R["Review & score ideas<br/>entry · stop · target ·<br/>direction · thesis"]
    end

    subgraph Rank["3 · Rank"]
        G["✨ Gemini<br/>merges both lists into<br/>one ranked top list"]
    end

    subgraph Use["4 · Use"]
        UI["🧭 Streamlit app<br/>Combined ideas · Feeds ·<br/>Edge tools"]
    end

    X --> C
    ST --> C
    C --> R --> G --> UI
    DB[("SQLite<br/>seen_tweets.db")]
    C -.saves.-> DB
    R -.saves.-> DB
    G -.saves.-> DB
    DB -.reads.-> UI
```

The data is kept in three layers inside one SQLite file:

| Layer | What it holds |
|---|---|
| 🥉 **Bronze** | Raw posts, exactly as collected |
| 🥈 **Silver** | Each post after the AI read it: trade tip or not, ticker, sentiment |
| 🥇 **Gold** | Daily totals per ticker and per author, used for the charts |

---

## The automatic pipeline

A single Windows scheduled task (`auto_pipeline.py`) runs every step in order. It
needs no clicks after the one-time setup below.

```mermaid
flowchart TD
    S([⏱️ Scheduled run<br/>every 15 min in market hours,<br/>hourly otherwise]) --> O{Ollama running?}
    O -- no --> OS[Start ollama serve] --> XS
    O -- yes --> XS
    XS{X scraped in the<br/>last 2 hours?}
    XS -- yes --> STS
    XS -- no --> XL{X session valid?}
    XL -- no --> XR[Auto re-login with<br/>saved Google account] --> XG
    XL -- yes --> XG[Scrape + classify X posts]
    XG --> STS
    STS{Stocktwits sign-in valid?}
    STS -- no --> SR[Auto renew from<br/>saved Chrome session] --> SY
    STS -- yes --> SY[Sync + classify Stocktwits posts]
    SY --> RV[Review X and Stocktwits ideas<br/>for the period chosen in the app]
    RV --> PR[💲 Prices, 5-min bars,<br/>earnings dates]
    PR --> N{Anything new<br/>reviewed?}
    N -- yes --> EV[Order candidates by evidence,<br/>flag unsafe ones]
    EV --> GM[✨ Gemini combined ranking<br/>+ record the pool for the track record]
    N -- no --> AL
    GM --> AL[🔔 Alert strong setups<br/>not yet triggered]
    AL --> D([✅ Done · results in<br/>Combined › Automation])
```

- During US market hours (9:30–16:00 New York) it runs every 15 minutes and scrapes X every 30. Otherwise it runs hourly.
- A step that fails does not stop the steps after it.
- The review window is the **date period selected in the app** (for example "Last 7 days"). It is shared by every page.
- Sign-ins renew themselves. The tool **never types a password or solves a CAPTCHA**. If Google asks for one, that step reports it and you sign in again once.

---

## Quick start (Windows PowerShell)

```powershell
# 1. Install
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
playwright install chromium
copy .env.example .env            # then put your GEMINI_API_KEY in .env

# 2. Local AI (free, runs on your PC)
ollama pull llama3.2:latest

# 3. One-time sign-ins
python x_trade_scraper.py --login                 # sign in to X with Google
python stocktwits_client.py login --browser       # sign in to Stocktwits with Google

# 4. Open the app
streamlit run app.py                              # http://localhost:8501
```

Then go to **Combined › Automation** and click **Save schedule** to turn on the hourly pipeline.

---

## The app at a glance

The app opens on **Combined ideas**. The sidebar has a source switcher and **one
shared date panel** that every page uses.

| Section | Page | What you do there |
|---|---|---|
| 🧭 **Combined** | Combined ideas | The Gemini-ranked top ideas from X and Stocktwits, plus a chat about them |
| | Automation | Setup checklist, last pipeline run, schedule on/off |
| 𝕏 **X** | Feed | Gold · Top ideas · Trends · Silver · Bronze · Prices · Runs tabs |
| | Admin | Start or stop a scrape, schedule it, reset the data |
| 💬 **Stocktwits** | Feed | The same tabs and layout as the X feed |
| | Symbol pulse | Live price, sentiment and recent posts for any ticker |
| | Connection | Your account and the saved-browser sign-in |
| 🎯 **Edge** | Setups | Ranked ideas checked against live prices (state, R:R, ATR) |
| | Author scorecard | Backtests showing which authors' calls actually worked |
| | Signal lab | Tests which features predict future returns |
| | Confluence | Tickers where several people agree |
| | Journal | Paper trades, exposure and correlation warnings, and your take/pass decisions in hindsight |
| | Track record | Whether the top-ranked ideas actually beat a random idea from the same feed |

---

## How ideas are ranked, and checked before you trade

```mermaid
flowchart LR
    P[Reviewed ideas] --> G1{Detail score ≥ 40?}
    G1 -- no --> X1[dropped]
    G1 -- yes --> E[Evidence score<br/>author's record vs SPY, shrunk<br/>+ signals that held up on newer data]
    E --> F[Safety flags<br/>penny · thin volume · earnings ·<br/>stale · possible hype]
    F --> GM[Gemini picks the final list]
    GM --> T[📈 Track record<br/>picks vs a random idea]
    GM --> S[🎯 Setups<br/>size · checklist · take / pass]
    S --> J[📓 Journal<br/>exposure · hindsight]
```

- **Evidence, not detail.** Ideas are ordered by measured history. That means the author's average return vs SPY, shrunk toward the average when they have few calls. Signal-lab effects count only if they also held up on the newest 30% of calls. Setup detail is only a minimum bar.
- **Honest outcomes.** The entry is the first 5-minute bar after the post. Slippage is charged on both sides, and results are measured against SPY. Options ideas are counted separately.
- **Prove it first.** **Edge › Track record** shows whether the top picks beat a random reviewed idea. Until they do, treat the ranking as a reading list.
- **Risk.** Position size comes from your `[risk]` account size and the post's stop (or 1.5×ATR). The Journal warns about too many trades, all-one-direction books and correlated positions.
- **Alerts** go to a Windows pop-up on this PC. Optionally they also go to email (SMTP settings in `.env`) or your phone via ntfy.sh (`ALERT_NTFY_TOPIC`). An alert fires once, for a top-10 idea from a proven author with a full plan, no flags, and price still at or before the entry.

Tune all of it in `config.toml`: `[edge]`, `[safety]`, `[risk]`, `[alerts]`.

---

## Configuration

| File | Holds | In git? |
|---|---|---|
| `config.toml` | All the defaults: models, feed URL, schedule, pipeline limits | ✅ yes (no secrets) |
| `.env` | API keys (`GEMINI_API_KEY`, optional `OPENAI_API_KEY` / `ANTHROPIC_API_KEY`), `ADMIN_PASSWORD` | ❌ never |

`python settings.py` prints the active settings.

## Useful commands

```powershell
python auto_pipeline.py                       # run the whole pipeline once, now
python auto_pipeline.py --skip x_scrape       # leave out a step
python x_trade_scraper.py --max-posts 50      # scrape X only
python stocktwits_client.py status            # check the Stocktwits sign-in
.\.venv\Scripts\python.exe -m unittest discover -s tests    # run the tests
```

## Project map

```
app.py                  → app entry point (sidebar and page switcher)
x_trade_scraper.py      → X scraper           x_login.py          → X auto re-login
stocktwits_client.py    → Stocktwits API      stocktwits_browser.py → Stocktwits auto sign-in
extractors.py           → LLM providers (Ollama, Gemini, OpenAI, Claude)
auto_pipeline.py        → the scheduled end-to-end run
evidence.py, safety.py  → evidence ranking and safety flags
idea_tracker.py         → track record of every ranking
risk.py, alerts.py      → position sizing, exposure, decisions; strong-setup alerts
earnings.py             → upcoming earnings dates (Nasdaq calendar)
combined_rankings.py    → Gemini combined ranking
date_window.py          → the shared date panel
feed_ui.py              → layout shared by the X and Stocktwits feeds
medallion.py, stocktwits_store.py → database schema
edge_pages/             → Edge tools        tests/ → test suite
```

## Privacy

- `.env`, the browser profiles, `stocktwits_oauth.json`, the database and `logs/` are git-ignored. Never commit them.
- Post text goes to local Ollama. Only the top-ranked ideas are sent to Gemini.
- Automated scraping may be restricted by X's terms of service. You are responsible for how you use this tool.

📖 **Full details:** [docs/REFERENCE.md](docs/REFERENCE.md) covers every flag, setting, table and troubleshooting tip.
