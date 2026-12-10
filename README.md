

# Trading-idea finder for X and Stocktwits

This app runs on your own PC. It reads what the people you follow post on **X** and **Stocktwits**, and does four things:

1. **Finds the trade ideas.** It keeps the posts that contain a real trade idea.
2. **Ranks them by evidence.** Ideas are ordered by how well each author's past calls actually did.
3. **Checks them against live prices** before you act.
4. **Learns your taste** from the posts you liked, and suggests new ones you'd like.

Once set up, one scheduled task keeps everything current with no clicks.

> ⚠️ This is an AI reading social media posts, not financial advice. Check the original post and the
> chart yourself before you trade.

---

## What it does for you

| | Feature | In one line |
|---|---|---|
| 🧭 | **Combined ideas** | One ranked list from both networks, with entry, stop, target, evidence and safety flags |
| ⭐ | **For you** | Recent posts you'd probably like, learned from your own likes (it never likes for you) |
| 🎯 | **Setups** | Is the price still at the entry? Reward:risk, earnings soon, position size, take/pass |
| 📈 | **Track record** | Do the top picks beat a random idea from the same feed? It tells you if they don't |
| 🔔 | **Alerts** | Windows pop-up (optionally email or phone) when a strong, untriggered setup appears |
| 💬 | **Gemini chat** | Ask about ideas, charts and scenarios. Chats are saved for 30 days, each with a link |

---

## How it works

```mermaid
flowchart LR
    subgraph In["1 · Collect"]
        X["𝕏 X feed + your likes<br/>(your Chrome)"]
        ST["💬 Stocktwits feed + your likes"]
    end
    subgraph Local["2 · Read on your PC (free)"]
        C["Ollama: trade idea?<br/>ticker · bullish/bearish · levels"]
        T["Taste model:<br/>what do you like?"]
    end
    subgraph Rank["3 · Rank"]
        E["Evidence:<br/>author record vs SPY"]
        G["✨ Gemini:<br/>final list"]
    end
    subgraph You["4 · You decide"]
        UI["🧭 App"]
        A["🔔 Alerts"]
    end
    X --> C
    ST --> C
    X --> T
    ST --> T
    C --> E --> G --> UI
    G --> A
    T --> UI
```

Everything is stored in one local SQLite file (`seen_tweets.db`), in three layers:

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
copy .env.example .env                 # put your GEMINI_API_KEY in .env

# 2. Local AI models (free, run on your PC)
ollama pull llama3.2:latest            # reads the posts
ollama pull nomic-embed-text           # helps "For you" match posts by meaning (optional; auto-downloaded)

# 3. One-time sign-ins (both with Google)
python -m trade_ideas.x.x_trade_scraper --login
python -m trade_ideas.stocktwits.stocktwits_client login --browser

# 4. Open the app
streamlit run app.py                   # http://localhost:8501
```

Then:

1. On **Combined › Automation**, check the setup list and click **Save schedule**.
2. On **Combined › For you**, click **Collect my likes** once.
3. In `config.toml`, set `[risk] account_size` and `risk_per_trade_pct` for your account.
4. Optional: add email or phone alerts in `.env` (see `.env.example`).

`.\scripts\install_shortcut.ps1` adds a desktop shortcut that opens the app in its own window.

---

## A normal day

```mermaid
flowchart LR
    A[🧭 Combined ideas<br/>read the list] --> B[🎯 Setups<br/>at entry? flags? size?]
    B --> C{Checklist}
    C -- Take --> D[📓 Journal<br/>paper trade]
    C -- Pass --> E[Logged pass]
    D --> F[📈 Track record<br/>is the ranking any good?]
    E --> F
    Y[⭐ For you<br/>posts you'd like] -- open it, like it yourself --> Y
    A --> G[💬 Ask Gemini] --> H[🗂️ Chat history]
```

1. **Combined ideas.** Read the ranked list for the period in the sidebar.
   - The `evidence` column is the expected 5-day return vs SPY, from measured history.
   - `flags` lists safety warnings.
2. **Edge › Setups.** Prefer setups that:
   - are **At entry** or **Waiting**;
   - have no flags;
   - have a sensible size.

   Then click **Take** or **Pass**.
3. **Edge › Journal.** Your paper trades, total risk, correlated positions, and whether your take/pass
   calls were right in hindsight.
4. **Edge › Track record.** After a few weeks, this shows whether the top ranks beat a random idea.
   Until they do, treat the list as reading material, not signals.
5. **Combined › For you.** Posts picked for your taste.
   - Click **Open to like ↗** and like the post yourself.
   - Or mark 👍 / 👎 to teach the model faster.

---

## ⭐ For you: an agent that learns what you like

```mermaid
flowchart LR
    LX[Your X likes] --> M
    LS[Your Stocktwits likes] --> M
    F[Feed posts you saw<br/>but didn't like] --> M
    V[👍 / 👎 in the app] --> M
    M[Local model<br/>words · $tickers · authors · style<br/>+ meaning via nomic-embed-text] --> Q{Honest test<br/>on the newest 25%<br/>it never saw}
    Q --> S[Ranked picks with<br/>'why' and 'because you liked…']
    S -- you like it yourself --> LX
```

- **Suggest-only.** It never likes anything for you. Automated liking breaks X's rules, and the model
  would end up learning from its own guesses instead of from you.
- **Where your likes come from:**
  - X likes are read from `x.com/<you>/likes` in your signed-in X browser.
  - Stocktwits likes come from your public liked list.
  - Only new likes are read each time.
- **It's honest about how good it is.**
  - The model is first tested on your newest likes and posts, which it never saw.
  - "Top-10 hit rate 70%, 6.1× chance" means 7 of its 10 best picks were posts you really liked,
    while only about 1 in 9 posts is one you like.
  - Near 1× means it hasn't learned your taste yet.
- **It keeps itself current.** The pipeline collects new likes every 6 hours and retrains when they
  change. It also downloads `nomic-embed-text` if it's missing.
- **The first training with embeddings takes a few minutes**, while each post is embedded once. After
  that, retraining takes seconds.
- **It stays on your PC.** Nothing about your likes or the model leaves it.

### For you next to the Gemini ranking

Your taste is shown beside the ranking, but it isn't trusted until it proves itself:

```mermaid
flowchart LR
    R[✨ Gemini ranked table] --> C[⭐ taste column<br/>+ ⭐🎯 badge when a top-10 pick<br/>also matches your taste]
    T[⭐ Taste model] --> C
    T --> M[You'd like these, but they weren't ranked<br/>+ the reason for each]
    T --> Q{Does your taste make money?<br/>unliked feed calls it rates highest<br/>vs the rest, 5 days vs SPY}
    Q -- proven --> B[Taste breaks ties between ideas<br/>with similar evidence · optional alerts]
    Q -- not proven --> D[Display only]
```

1. **Taste column and ⭐🎯 badge.** Each ranked idea shows how well its post matches your taste. The order
   doesn't change.
2. **"You'd like these, but they weren't ranked."** Under the table, posts from the ranking's period that
   match your taste, each with the reason it was left out:
   - not a trade idea;
   - too little detail;
   - weaker evidence or safety flags;
   - muted author;
   - not reviewed yet.
3. **Does your taste make money?** For you › **Test my taste** (the pipeline also runs it after each
   retrain). It prices every call with the Track record's honest rules and checks whether the unliked
   calls the model rates highest beat the rest.
   - Only if they clearly do does taste break ties in the ranking.
   - If you set `[alerts] taste_min`, it can also trigger alerts.
   - Until then, taste stays display-only.

---

## The automatic pipeline

One Windows scheduled task (`trade_ideas/combined/auto_pipeline.py`) does everything:

```mermaid
flowchart TD
    S([⏱️ Every 15 min in market hours,<br/>hourly otherwise]) --> O[Start Ollama if needed]
    O --> X[X: renew login if needed → scrape + classify]
    X --> T[Stocktwits: renew sign-in if needed → sync + classify]
    T --> R[Review ideas for the chosen period]
    R --> P[💲 Prices, 5-minute bars, earnings dates]
    P --> N{Anything new?}
    N -- yes --> G[Evidence + safety flags →<br/>✨ Gemini ranking → track record]
    N -- no --> K
    G --> K[⭐ New likes every 6 h →<br/>retrain For you if they changed]
    K --> A[🔔 Alerts for strong, untriggered setups]
    A --> D([✅ Status on Combined › Automation])
```

- **Market hours** are 9:30–16:00 New York time. X is scraped every 30 minutes in market hours,
  otherwise every 2 hours.
- **A failed step never stops the later steps.**
- **Sign-ins renew themselves** from your saved Google sessions. The tool never types a password or
  solves a CAPTCHA. If Google asks for one, that step says so and you sign in once more.
- **Each idea alerts once.** An alert needs:
  - a top-10 rank;
  - a proven author;
  - a full plan (entry plus stop or target);
  - no flags;
  - price still at or before the entry.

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
| **Detail is only a bar** | A post must give entry, stop, target or a thesis to count. More detail doesn't rank it higher |
| **Evidence** | The author's average past return vs SPY. Few calls are pulled toward the average, and one huge move is capped |
| **Safety flags** | Penny stock, thin volume, earnings within 14 days, the move already happened, possible hype. Flagged ideas sink and never alert |
| **Variety** | At most 2 ideas per author |
| **Honest scoring** | Entry at the first 5-minute bar after the post, slippage both ways, returns vs SPY |

---

## Pages

The sidebar has the section switcher and **one date panel**, shared by every page and by the pipeline.
It defaults to **Last 3 days**, so a run early in the morning still ranks the previous session's ideas
instead of the few posts made since midnight.

| Section | Page | What it's for |
|---|---|---|
| 🧭 **Combined** | Combined ideas | Ranked list, sentiment chart, Gemini chat |
| | For you | Posts you'd probably like, with why |
| | Automation | Setup checklist, last run, schedule, alerts |
| | Chat history | Saved Gemini chats, each with its own link (`/chat-history?id=…`) |
| 𝕏 **X** | Feed | Gold · Top ideas · Trends · Silver · Bronze · Prices · Runs |
| | Admin | Scrape now, schedule, reset data |
| 💬 **Stocktwits** | Feed | Same tabs as X |
| | Symbol pulse | Live price, sentiment and posts for any ticker |
| | Connection | Your account and sign-in |
| 🎯 **Edge** | Setups | Live price check, flags, size, take/pass |
| | Author scorecard | Whose calls actually worked (Follow / Fade) |
| | Signal lab | Which signals predict returns, checked on newer data |
| | Confluence | Tickers where several people agree or disagree |
| | Journal | Paper trades, exposure, decisions in hindsight |
| | Track record | Do the top-ranked ideas beat a random idea? |

---

## Settings

| Where | What |
|---|---|
| `config.toml` (in git, no secrets) | Every default, by section: `[llm]` · `[scraper]` · `[stocktwits]` · `[pipeline]` · `[market]` · `[edge]` · `[safety]` · `[risk]` · `[alerts]` · `[chat]` · `[taste]` (For you) |
| `.env` (never committed) | `GEMINI_API_KEY`, optional `OPENAI_API_KEY` / `ANTHROPIC_API_KEY`, `ADMIN_PASSWORD`, alert channels (`SMTP_*`, `ALERT_EMAIL_TO`, `ALERT_NTFY_TOPIC`) |

`python -m trade_ideas.core.settings` prints the active settings.

## What leaves your PC

| Data | Goes to |
|---|---|
| Every post's text | Local **Ollama** only |
| Your likes and the For you model | Stay local |
| Top ideas (ticker, levels, short quotes), your chat questions and images | **Google Gemini** |
| Tickers | Yahoo Finance (prices), Nasdaq (earnings dates) |
| Alert text | ntfy.sh or your email provider, **only if you set them up** |
| Logins, tokens, database, saved chats, logs | Stay local and are git-ignored |

Automated scraping may be restricted by X's terms of service. You are responsible for how you use
this tool.

---

## Useful commands

```powershell
python -m trade_ideas.combined.auto_pipeline                     # run the whole pipeline once, now
python -m trade_ideas.combined.auto_pipeline --skip x_scrape     # leave out a step
python -m trade_ideas.combined.auto_pipeline --force-gemini      # re-rank even if nothing is new
python -m trade_ideas.x.x_trade_scraper --max-posts 50    # scrape X only
python -m trade_ideas.stocktwits.stocktwits_client status          # check the Stocktwits sign-in
python -m trade_ideas.taste.likes                             # collect new X and Stocktwits likes
python -m trade_ideas.taste.likes --source x --full           # re-read all your X likes (backfill)
python -m trade_ideas.core.settings taste                    # show one settings section
.\.venv\Scripts\python.exe -m unittest discover -s tests   # run the tests
```

## Troubleshooting

| Symptom | Fix |
|---|---|
| Automation says the X login expired | `python -m trade_ideas.x.x_trade_scraper --login`, then sign in with Google |
| Stocktwits isn't connected | Stocktwits › Connection › **Sign in with saved browser** |
| No evidence scores or flags | Edge › Setups › **Refresh prices**, or wait for the next run |
| Track record says "not enough data" | Normal at first: it needs about 30 top-10 ideas at least 5 trading days old |
| For you says "Not trained yet" | Click **Collect my likes**. It needs 20 likes and some feed posts |
| For you found few X likes | Run `python -m trade_ideas.taste.likes --source x --full`, then **Retrain now** |
| Taste never changes the ranking order | By design until **Does your taste make money?** passes. It needs 30 priced calls in the top taste quarter and a clear lead |
| For you collected no X likes | The X sign-in expired (see the first row), or the scraper was using the browser; try again |
| "Page not found" pop-up on a direct link | Close it. It's a Streamlit quirk right after start-up; the right page is open behind it |

## Project map

```
app.py                  app entry point: sidebar, sections, pages (streamlit run app.py)
launch_app.py           desktop-app launcher (used by the desktop shortcut)
config.toml             settings          scripts/   Windows scheduled tasks, shortcut installer
tests/                  test suite        docs/      full reference

trade_ideas/
  core/         settings, database schema (medallion), LLM providers (extractors), prices,
                earnings, date window, saved chats, Admin operations, model comparison
  x/            X scraper, X auto re-login, X review worker
  stocktwits/   Stocktwits API client, auto sign-in, storage, reviews, scheduled sync
  edge/         setups, evidence, safety flags, risk, scorecards, track record
  combined/     Gemini ranking and chat, the scheduled end-to-end pipeline, alerts
  taste/        your likes, the taste model, taste next to the ranking
  ui/           shared feed and Stocktwits UI pieces
  pages/        every Streamlit page: x/, stocktwits/, combined/, edge/
```

Command-line tools run as modules from the project folder, e.g.
`python -m trade_ideas.combined.auto_pipeline`.

📖 Every flag, setting, table and edge case is in [docs/REFERENCE.md](docs/REFERENCE.md).
