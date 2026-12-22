# Trading-idea finder for X, Stocktwits and YouTube

A personal trading dashboard that runs on your own Windows PC. It reads what the people you follow post
on **X**, **Stocktwits** and **YouTube**, and:

1. **Finds the trade ideas**: keeps only the posts with a real trade idea in them.
2. **Ranks them by evidence**: orders ideas by how well each author's past calls actually did.
3. **Writes a market brief**: your watchlist, trending names and your own sources, checked against prices.
4. **Learns your taste** from the posts and videos you liked, and suggests new ones.
5. **Keeps your trade journal** honest, with order-flow context and results checked against real bars.

One scheduled task keeps everything current with no clicks, and an assistant on every page answers
questions about what you're looking at.

![Market brief, the home page](docs/screenshots/brief.png)

> ⚠️ An AI reading social media is not financial advice. Check the original post and the chart yourself
> before you trade.

📘 **How to use it:** the [User guide](docs/USER_GUIDE.md) covers first-time setup, a daily swing-trading routine,
every page and button, how to read the verdicts, warnings and odds, alerts, and troubleshooting.

🛠️ **For engineers:** about 42,000 lines of Python in 140 modules, about 950 automated tests, 16 Streamlit
pages. Local models through Ollama (Qwen 2.5, Qwen2.5-VL, Whisper, nomic-embed-text) and Gemini, routed by
task and cost; JSON-schema and Pydantic outputs wherever a model's answer feeds code; an MCP client with
OAuth; a model comparison harness; point-in-time backtests. The [project overview](docs/PORTFOLIO.md) explains
the design decisions, and [How this was built](#how-this-was-built) covers how AI coding tools were used.

---

## What you get

| | Feature | In one line |
|---|---|---|
| 🗞️ | **Market brief** (home page) | Trade ideas from your Stocktwits watchlist and trending list, checked against your X, Stocktwits and YouTube calls, prices, earnings and gamma |
| 🤖 | **Assistant** | A side panel on every page that answers questions about that page, from what it shows and how it works |
| 🧭 | **Combined ideas** | One ranked list from X and Stocktwits, with entry, stop, target, evidence and safety flags |
| ⭐ | **For you** | Recent posts you'd probably like, learned from your own likes. It never likes anything for you |
| 📺 | **YouTube for you** | New market videos from your subscriptions, ranked by your likes, with summaries and channel agreement |
| 🎯 | **Setups** | Is the price still at the entry? Reward:risk, odds of target before stop, earnings, lock-up or index change inside the hold, position size, take or pass |
| 🏆 | **Author scorecard** | Whose calls actually beat SPY: follow, fade or mute |
| 🧪 | **Signal lab** | Which signals predict returns, a strategy backtest with no hindsight, and which tickers are unusually busy (is the crowd early or late?) |
| 🧩 | **Confluence** | Tickers where several independent authors, or all three sources, agree |
| 📒 | **Trade journal** | Your real trades with order-flow context, a pre-trade checklist and results checked against 5-minute bars |
| 🔗 | **Schwab** (read-only) | Free daily gamma levels from the option chain, and your fills imported into the journal |
| 🔔 | **Alerts** | Windows pop-up, and optionally email or phone, when a strong setup appears before its entry |

---

## A tour

### 🗞️ Market brief and the 🤖 Assistant

The **Market brief** is the first page you see. Gemini reads your Stocktwits watchlist and trending list,
your own sources' calls, price action, earnings dates and (with Schwab connected) gamma levels, then
writes a short backdrop and a handful of ideas. Each idea has a signal, a caution and a plan. The
pipeline refreshes it hourly in market hours, less often otherwise.

The **🤖 Assistant** button in the sidebar opens a chat panel docked on the right, like a browser's AI side
panel. It sees what the page shows right now (tables, numbers, filters) and how the page works, so you
can ask "what stands out here?" or "how is this number calculated?". One conversation follows you across
pages, answers stream in, and past chats are a click away under 🕘.

![The assistant panel next to the Market brief](docs/screenshots/assistant.png)

### ⭐ For you and 📺 YouTube for you

Suggestions learned from your likes on X and Stocktwits. The model is tested on your newest likes, which
it never trained on, and tells you how good it really is: "top-50 hit rate 48%, 3.6× chance" means it
picks posts you like 3.6 times better than random.

![For you](docs/screenshots/for-you.png)

The same idea for YouTube: new uploads from your subscriptions (several Google accounts can be pooled),
only about markets, ranked by the videos you liked. Each video is summarized, and **Channels in agreement**
shows when several channels say the same thing about a market; past agreements are kept in a history.

![YouTube for you](docs/screenshots/youtube.png)

### 𝕏 Feeds and 💓 Symbol pulse

Each network has a feed page in three layers: 🥉 raw posts, 🥈 the AI's reading of each post
(trade idea, ticker, direction, levels) and 🥇 daily sentiment per ticker.

![X feed](docs/screenshots/x-feed.png)

**Symbol pulse** is a live Stocktwits snapshot for any ticker: price, watchers, sentiment and message
volume, plus posts from the people you follow.

**TradingView ideas** lists new ideas from the TradingView authors you follow, read by the pipeline like the
X feed. TradingView labels each idea Long or Short itself, so no AI is needed to read the ticker or the side.
The first read goes back `[tradingview] backfill_days` (30) days; later reads stop at ideas already stored.
Raise the setting, or run `python -m trade_ideas.tradingview.tv_scraper --days 90`, to fetch more history.

![Symbol pulse](docs/screenshots/symbol-pulse.png)

### 🎯 Edge: who and what actually works

**Author scorecard** prices every call the way you could have traded it and ranks authors against SPY.
Proven winners are marked *Follow*, consistent losers *Fade*. YouTube calls count under the person who
gave the view when the video's summary names them, so a guest's TV interviews and their own channel add up
to one record (**Source › YouTube**; other spellings of a name go in `[youtube] speaker_aliases`).

![Author scorecard](docs/screenshots/author-scorecard.png)

**Signal lab** checks which signals predict winners and tests them on newer data. Its **Strategy
backtest** tab trades a rule like a small account (positions, holding period, slippage), using only
what was known at the time, and warns when the sample is too small to trust.

![Signal lab strategy backtest](docs/screenshots/signal-lab.png)

**Confluence** finds tickers where many independent authors agree, where all three sources agree (also
sent as an alert), or where the proven winners disagree with the crowd.

![Confluence](docs/screenshots/confluence.png)

### 📒 Trade journal

Log your real trades, and setups you passed on, with the order-flow context at entry (support and its
size, resistance, CVD, book imbalance, a chart) and a pre-trade checklist based on a volume-profile
process:

- **Environment:** gamma regime, flip, call and put walls (filled in from Schwab when connected).
- **Location:** discount, value or premium, and whether entry was in the 0.705–0.886 Fibonacci pocket.
- **Confirmation:** double failure, single failure or none.
- **Automatic:** minutes after the open, the trade's number for the day, losses before it.

Each entry is settled against 5-minute bars: did price reach the target before the invalidation level?
**Does the pattern work?** then splits the results by every condition, so after 30 or so trades you find
your own rules (for example, a time-of-day cut-off) instead of copying someone else's.

![Trade journal](docs/screenshots/trade-journal.png)

---

## How it works

```mermaid
flowchart LR
    subgraph In["1 · Collect"]
        X["𝕏 X feed + your likes<br/>(your Chrome)"]
        ST["💬 Stocktwits feed,<br/>watchlist, trending"]
        YT["📺 YouTube subscriptions<br/>+ your likes"]
        SW["🔗 Schwab (read-only)<br/>option chains, fills"]
    end
    subgraph Local["2 · Read on your PC (free)"]
        C["Ollama: trade idea?<br/>ticker · direction · levels"]
        T["Taste models:<br/>what do you like?"]
    end
    subgraph Rank["3 · Rank and write"]
        E["Evidence:<br/>author record vs SPY"]
        G["✨ Gemini: ranking,<br/>market brief, video summaries"]
    end
    subgraph You["4 · You decide"]
        UI["🗞️ App + 🤖 Assistant"]
        A["🔔 Alerts"]
        J["📒 Trade journal"]
    end
    X --> C
    ST --> C
    X --> T
    ST --> T
    YT --> T
    YT --> G
    C --> E --> G --> UI
    G --> A
    SW --> UI
    SW --> J
    T --> UI
```

Everything lives in one local SQLite file, `seen_tweets.db`, in three layers:

| Layer | Holds |
|---|---|
| 🥉 Bronze | Raw posts, exactly as collected |
| 🥈 Silver | Each post after the AI read it: trade idea or not, ticker, sentiment |
| 🥇 Gold | Daily totals per ticker and per author, for the charts |

---

## Quick start (Windows PowerShell)

```powershell
# 1. Install
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
playwright install chromium
copy .env.example .env                    # put your GEMINI_API_KEY in .env

# 2. Local AI models (free, run on your PC)
ollama pull llama3.2:latest               # reads the posts
ollama pull nomic-embed-text              # helps For you match posts by meaning (optional)
ollama pull qwen2.5vl:3b                  # lets For you read charts and images in posts (optional, ~3 GB)

# 3. Sign in to X once (with Google, in the scraper's own Chrome profile)
python -m trade_ideas.x.x_trade_scraper --login

# 4. Open the app
streamlit run app.py                      # http://localhost:8501
```

Then, in the app:

1. **Stocktwits › Connection**: connect your account (see [Signing in](#signing-in)).
2. **Combined › Automation**: check the setup list, then click **Save schedule**.
3. **Combined › For you**: click **Collect my likes** once. **YouTube for you**: sign in and **Sync now**.
4. In `config.toml`, set `[risk] account_size` and `risk_per_trade_pct` for your account.
5. Optional: email or phone alerts, YouTube and Schwab keys in `.env` (see `.env.example`).

`.\scripts\install_shortcut.ps1` adds a desktop shortcut that opens the app in its own window, always
maximized.

---

## A normal day

```mermaid
flowchart LR
    B[🗞️ Market brief<br/>backdrop + ideas] --> S[🎯 Setups<br/>at entry? flags? size?]
    S --> C{Checklist}
    C -- Take --> J[📒 Journal]
    C -- Pass --> P[Logged pass]
    J --> R[🏆 Track record + Signal lab<br/>does any of it work?]
    P --> R
    Y[⭐ For you · 📺 YouTube<br/>posts and videos you'd like] --> B
    Q[🤖 Assistant] -.-> B
    Q -.-> S
    Q -.-> J
```

1. **Market brief.** Read the backdrop and the ideas. Ask the 🤖 Assistant about anything unclear.
2. **Combined ideas / Edge › Setups.** Prefer setups that are **At entry** or **Waiting**, have no flags
   and a sensible size. Then click **Take** or **Pass**.
3. **Edge › Journal › Real trades.** Log what you actually traded, with the checklist and a note. With Schwab
   connected, fills come in by themselves.
4. **Edge › Author scorecard › Track record, and Signal lab.** After a few weeks, these show whether the ranking and your
   signals beat a random pick. Until they do, treat the lists as reading material, not signals.
5. **For you / YouTube for you.** Open a pick and like it yourself, or mark 👍 / 👎 to teach it faster.

---

## The automatic pipeline

One Windows scheduled task runs `python -m trade_ideas.combined.auto_pipeline`:

```mermaid
flowchart TD
    S([⏱️ Every 15 min in market hours,<br/>hourly otherwise]) --> O[Start Ollama if needed]
    O --> X[X: renew login if needed → scrape + classify]
    X --> T[Stocktwits: sync + classify]
    T --> R[Review new or changed ideas for the chosen period]
    R --> P[💲 Prices, 5-minute bars, earnings dates]
    P --> G[Evidence + safety flags → ✨ Gemini ranking → track record]
    G --> K[⭐ New likes → retrain For you · 📺 YouTube sync + summaries]
    K --> W[🔗 Schwab: gamma levels + trade import]
    W --> M[🗞️ Market brief, when due]
    M --> A[🔔 Alerts: strong setups, all 3 sources agree]
    A --> D([✅ Status on Combined › Automation])
```

- **Market hours** are 9:30–16:00 New York time. X is scraped every 30 minutes in market hours,
  otherwise every 2 hours.
- **A failed step never stops the later ones.** Each step's result is on Combined › Automation and in
  `logs/pipeline.log`. Steps that need a sign-in you haven't done (Schwab, YouTube) are skipped.
- **Reviews reuse saved work.** A post is only sent to Ollama again if its text, the model or the review
  prompt changed.
- **Each idea alerts once.** An alert needs a top-10 rank, a proven author, a full plan, no flags, and a
  price still at or before the entry.

---

## Signing in

The tool never types a password and never solves a CAPTCHA.

| Service | How | What's stored |
|---|---|---|
| **X** | `python -m trade_ideas.x.x_trade_scraper --login` once, with Google, in the scraper's own Chrome profile. Expired logins are renewed from that session | A Google sign-in cookie in `x_browser_profile/` |
| **TradingView** | Settings › Connections › TradingView ideas (Chrome): **Sign in to TradingView** opens Chrome in its own window on the reader's profile (like Stocktwits' saved browser); sign in there. Or `python -m trade_ideas.tradingview.tv_scraper --login`. **Check sign-in**, **Read new ideas now** and **Sign out** are there too. The pipeline's TradingView step is skipped until then | A sign-in cookie in `tradingview_browser_profile/` |
| **Stocktwits** | Stocktwits › Connection: **Connect to Stocktwits** (approve in your browser) or **Sign in with saved browser** (renews by itself). If sign-in fails, sync falls back to reading the website | `stocktwits_oauth.json`, and optionally a Google cookie in `stocktwits_browser_profile/` |
| **YouTube** | YouTube for you › accounts: sign in with each Google account. Read-only | Tokens in `youtube_tokens/` |
| **Schwab** | Edge › Journal › Real trades › 🔗 Schwab: open the Schwab sign-in, approve, paste back the address you land on. Lasts 7 days. Read-only: it never places orders | `schwab_tokens.json` |

All of these are git-ignored. Schwab needs an app at [developer.schwab.com](https://developer.schwab.com)
with the callback URL `https://127.0.0.1`, and its key and secret in `.env`.

---

## How ideas are ranked

```mermaid
flowchart LR
    P[Reviewed ideas] --> G1{Enough setup detail?}
    G1 -- no --> X1[left out]
    G1 -- yes --> E[Evidence score] --> F[Safety flags] --> GM[✨ Gemini picks the final list]
```

| Rule | Meaning |
|---|---|
| **Detail is only a bar** | A post must give an entry, stop, target or thesis to count. More detail doesn't rank it higher |
| **Evidence** | The author's average past return vs SPY. Few calls are pulled toward the average, and one huge move is capped |
| **Safety flags** | Penny stock, thin volume, earnings within 14 days, the move already happened, possible hype. Flagged ideas sink and never alert |
| **Market regime** | SPY trend, VIX level and the 10-year yield from the last close, as one state: calm, choppy or stressed. A long in a down trend, or a short in an up trend, is flagged *Against market*. The Market brief shows how your calls did in each state and mutes longs (or shorts) that have lost money in today's state |
| **Variety** | At most 2 ideas per author |
| **Honest scoring** | Entry at the first 5-minute bar after the post, slippage both ways, returns vs SPY |

---

## Pages

The sidebar has the section switcher, the page links, **🔄 Refresh all**, the **🤖 Assistant** button and
**one date panel**, shared by every page and by the pipeline.

**🔄 Refresh all** runs every refresh in the order each needs, in the background: Gemini consolidation, prices
with earnings and catalyst dates, price history for the scorecards, the Stocktwits attention check, then a new
Market brief and feed summary. Each page's own refresh button still works for a quick single refresh. While the
app is open it also writes a due Market brief in the background (every 2 hours in market hours, `[brief] app_schedule`),
so the brief page shows when it was last updated instead of making you wait for it.

| Section | Page | What it's for |
|---|---|---|
| 📰 **Feeds** | Feed | Two tabs, **X** and **Stocktwits**, each with Gold · Top ideas · Trends · Silver · Bronze · Prices · Runs |
| | Symbol pulse | Live price, sentiment and posts for any ticker |
| | TradingView ideas | New ideas from the TradingView authors you follow: chart, Long/Short label, full text; filter by side, author or symbol |
| 🧭 **Combined** | Market brief | Home page: today's top 3 setups (entry, stop, size), backdrop and ideas from your watchlist, trending list and own sources |
| | Combined ideas | Ranked list, sentiment chart, Gemini scenario chat |
| | For you | Posts you'd probably like, with the reason, plus ticker filters |
| | YouTube for you | Market videos from your subscriptions, summaries, channel agreement and its history |
| 🎯 **Edge** | Setups | Live price check and one take / careful / pass verdict per idea (its warnings folded under it), size, take or pass |
| | Author scorecard | Two tabs: **Authors** (whose calls actually worked, Follow / Fade) and **Track record** (do the top-ranked ideas beat a random idea?) |
| | Signal lab | Which signals predict returns; strategy backtest |
| | Confluence | Tickers where several people, or all three sources, agree or disagree |
| | Journal | Two tabs: **Paper trades** (exposure, decisions in hindsight, your edge versus the app's top picks) and **Real trades** (order-flow context, checklist, notes, results; Schwab import and gamma levels) |
| ⚙️ **Settings** | X admin | Scrape now, schedule, reset data |
| | Connections | Your account and sign-in |
| | Automation | Setup checklist, last run, schedule, alerts |
| | App usage | Which pages and controls you use |
| | Chat history | Saved Gemini and assistant chats, each with its own link |

Old addresses of the merged pages still work: `/stocktwits`, `/edge-journal` and `/edge-track-record` open the
page they moved into on the same tab.

---

## Settings

| Where | What |
|---|---|
| `config.toml` (in git, no secrets) | Every default, by section: `[llm]` · `[scraper]` · `[market]` · `[stocktwits]` · `[pipeline]` · `[edge]` · `[safety]` · `[regime]` · `[chat]` · `[taste]` · `[youtube]` · `[brief]` · `[assistant]` · `[schwab]` · `[risk]` · `[alerts]` |
| `.env` (never committed) | `GEMINI_API_KEY`, optional `OPENAI_API_KEY` / `ANTHROPIC_API_KEY`, `ADMIN_PASSWORD`, `YOUTUBE_CLIENT_ID` / `_SECRET`, `SCHWAB_APP_KEY` / `_SECRET`, alert channels (`SMTP_*`, `ALERT_EMAIL_TO`, `ALERT_NTFY_TOPIC`) |

`python -m trade_ideas.core.settings` prints the active settings. Restart the app after editing
`config.toml`.

## What leaves your PC

| Data | Goes to |
|---|---|
| Every post's text | Local **Ollama** only |
| Your likes, hidden tickers and the taste models | Stay local |
| Top ideas (ticker, levels, short quotes), brief inputs, chat questions and images | **Google Gemini** |
| The page you ask the 🤖 Assistant about (what it shows, and its source code) | **Google Gemini** |
| Video transcripts (read from YouTube's captions), for summaries | **Google Gemini** |
| Tickers | Yahoo Finance (prices), Nasdaq (earnings dates), Schwab (option chains, if connected) |
| Alert text | ntfy.sh or your email provider, **only if you set them up** |
| Logins, tokens, database, saved chats, logs | Stay local and are git-ignored |

Automated scraping may be restricted by X's terms of service. You are responsible for how you use
this tool.

---

## Useful commands

```powershell
python -m trade_ideas.combined.auto_pipeline                   # run the whole pipeline once, now
python -m trade_ideas.combined.auto_pipeline --skip x_scrape   # leave out a step
python -m trade_ideas.combined.auto_pipeline --force-gemini    # re-rank even if nothing is new
python -m trade_ideas.x.x_trade_scraper --max-posts 50         # scrape X only
python -m trade_ideas.stocktwits.stocktwits_client status      # check the Stocktwits sign-in
python -m trade_ideas.taste.likes                              # collect new X and Stocktwits likes
python -m trade_ideas.core.settings brief                      # show one settings section
.\.venv\Scripts\python.exe -m unittest discover -s tests       # run the tests
```

## Troubleshooting

| Symptom | Fix |
|---|---|
| Automation says the X login expired | `python -m trade_ideas.x.x_trade_scraper --login`, then sign in with Google |
| Stocktwits sync: "sign-in expired" | Stocktwits › Connection › **Connect to Stocktwits** |
| "Could not start worker / review … timed out" | Fixed: the worker launcher no longer imports the app. If it comes back, the PC is very busy (antivirus scans can slow Python start-up a lot) |
| Schwab section says "sign-in needed" | The 7-day sign-in ran out: sign in again on Edge › Journal › Real trades |
| No evidence scores or flags | Edge › Setups › **Refresh prices**, or wait for the next run |
| Track record says "not enough data" | Normal at first: it needs about 30 top-10 ideas at least 5 trading days old |
| For you says "Not trained yet" | Click **Collect my likes**. It needs 20 likes and some feed posts |
| The assistant's answer looks out of date | It reads the page as it was when you asked; close and reopen the panel after the page changes |
| A page shows an old error after an update | Close the app window and reopen it, so the server restarts with the new code |

## How this was built

I built this app with Claude Code as a pair programmer, and the commit history shows it: many commits have
Claude as the author or carry a `Co-authored-by: Claude` line. I'm saying so up front, because how
AI-written code gets designed, checked and owned is part of what this project shows.

<!-- SEN: replace each [fill in] line with what you actually did, keep only what's true, then delete this comment. -->
**My part**

- [fill in] What I designed: for example the pipeline stages, the bronze/silver/gold storage, which model
  handles which task.
- [fill in] What I decided from the results: for example the leakage shortcut in the style model, or moving the
  biggest LLM consumer to a cheaper model.
- [fill in] How I review changes before they reach `main`: for example reading each pull request, running the
  tests, trying the change on my PC.
- [fill in] What I wrote or labelled by hand: for example prompts, evaluation labels, schedule scripts.

**How changes are checked**

- About 950 automated tests make no network or LLM calls: `python -m unittest discover -s tests`. GitHub
  Actions runs them on every push and pull request (Windows-only and browser tests are skipped there).
- Model changes are compared on hand-labelled posts with
  [`compare_models.py`](trade_ideas/core/compare_models.py) (precision, recall, F1, field accuracy, seconds
  per post) before a default model changes.
- Backtests, author scores and the style model use only data known at the time. For the style model, a unit
  test plants a fake later price to check that nothing leaks.

**Personal use**

The X collector drives my own signed-in Chrome for personal, read-only research. It reads my feed and my likes,
and never posts, likes, replies or follows. Stocktwits, YouTube and Schwab go through their own sign-ins, and
Schwab access is read-only.

## Project map

```
app.py                  app entry point: sidebar, sections, pages, assistant panel (streamlit run app.py)
launch_app.py           desktop-app launcher (used by the desktop shortcut; opens maximized)
config.toml             settings
scripts/                Windows scheduled-task setup and the shortcut installer
tests/                  test suite
docs/                   USER_GUIDE.md (how to use the app) · REFERENCE.md (every flag, setting and table) ·
                        ideas/ (parked designs) · screenshots/

trade_ideas/
  core/         settings, database schema (medallion), LLM providers, prices, earnings, date window,
                saved chats, Schwab client, Admin operations
  x/            X scraper, X auto re-login, X review worker
  stocktwits/   Stocktwits API client, website fallback, saved-browser sign-in, storage, reviews
  youtube/      YouTube client, storage, video summaries, taste model
  edge/         setups, evidence, safety flags, risk, scorecards, strategy backtest, trade journal,
                gamma levels, Schwab trade import, track record
  combined/     Gemini ranking and chat, market brief, the scheduled pipeline, alerts
  taste/        your likes, the For you model, taste next to the ranking
  ui/           shared feed and review UI, the page assistant
  pages/        every Streamlit page: x/, stocktwits/, combined/, edge/
```

📘 Day-to-day use, page by page: [docs/USER_GUIDE.md](docs/USER_GUIDE.md).
📖 Every flag, setting, table and edge case is in [docs/REFERENCE.md](docs/REFERENCE.md).
Parked designs and plans are in [docs/ideas/](docs/ideas/).
