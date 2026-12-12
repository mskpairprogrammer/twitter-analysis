# Trading-idea finder for X and Stocktwits

A personal app that runs on your own Windows PC. It reads what the people you follow post on **X** and
**Stocktwits**, and:

1. **Finds the trade ideas**: keeps only the posts with a real trade idea in them.
2. **Ranks them by evidence**: orders ideas by how well each author's past calls actually did.
3. **Checks them against live prices** before you act.
4. **Learns your taste** from the posts you liked, and suggests new ones.

Once it's set up, one scheduled task keeps everything current with no clicks.

> ⚠️ An AI reading social media is not financial advice. Check the original post and the chart yourself
> before you trade.

---

## What you get

| | Feature | In one line |
|---|---|---|
| 🧭 | **Combined ideas** | One ranked list from both networks, with entry, stop, target, evidence and safety flags |
| ⭐ | **For you** | Recent posts you'd probably like, learned from your own likes. It never likes anything for you |
| 📺 | **YouTube for you** | New uploads from your YouTube subscriptions about markets, ranked by the videos you've liked. Read-only |
| 🎯 | **Setups** | Is the price still at the entry? Reward:risk, earnings soon, position size, take or pass |
| 📈 | **Track record** | Do the top picks beat a random idea from the same feed? It tells you when they don't |
| 🔔 | **Alerts** | Windows pop-up, and optionally email or phone, when a strong setup appears before its entry |
| 💬 | **Gemini chat** | Ask about ideas, charts and scenarios. Chats are kept for 30 days, each with its own link |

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

1. **Stocktwits › Connection**: connect your account (see [Stocktwits sign-in](#stocktwits-sign-in)).
2. **Combined › Automation**: check the setup list, then click **Save schedule**.
3. **Combined › For you**: click **Collect my likes** once.
4. In `config.toml`, set `[risk] account_size` and `risk_per_trade_pct` for your account.
5. Optional: email or phone alerts in `.env` (see `.env.example`).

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

1. **Combined ideas.** Read the ranked list for the period chosen in the sidebar.
   - `evidence` is the expected 5-day return vs SPY, from measured history.
   - `flags` lists safety warnings.
2. **Edge › Setups.** Prefer setups that are **At entry** or **Waiting**, have no flags, and have a
   sensible size. Then click **Take** or **Pass**.
3. **Edge › Journal.** Your paper trades, total risk, correlated positions, and whether your take/pass
   calls were right in hindsight.
4. **Edge › Track record.** After a few weeks, this shows whether the top ranks beat a random idea.
   Until they do, treat the list as reading material, not signals.
5. **Combined › For you.** Posts picked for your taste. Click **Open to like ↗** and like the post
   yourself, or mark 👍 / 👎 to teach it faster.

---

## ⭐ For you: suggestions learned from your likes

```mermaid
flowchart LR
    LX[Your X likes] --> M
    LS[Your Stocktwits likes] --> M
    F[Feed posts you<br/>didn't like] --> M
    V[👍 / 👎 in the app] --> M
    M[Local model<br/>words · $tickers · authors · style<br/>+ meaning via nomic-embed-text<br/>+ charts read by qwen2.5vl] --> B[Balanced by how often you<br/>really like each source]
    B --> Q{Tested on your newest<br/>posts it never saw}
    Q --> S[Ranked picks with<br/>'why' and 'because you liked…']
    S -- you like it yourself --> LX
```

- **Suggest-only.** It never likes anything for you. Automated liking breaks X's rules, and the model
  would end up learning from its own guesses instead of from you.
- **Filters on the page:**
  - **Posted in the last (days)**: 1 by default (`[taste] lookback_days`).
  - **Show only tickers**: just posts that mention these tickers. Resets when you reload the page.
  - **Hide tickers**: never suggest posts that mention these, e.g. a stock you don't trade. Saved, so
    they stay hidden. Hiding doesn't teach the model anything; use 👎 for that.
  - Filters are applied before the list is cut to **Show N**, so you still get N posts.
- **Nothing you judged is lost.** A post you like (here with 👍, or on X or Stocktwits) or dismiss (👎)
  leaves **Recommended**. Find it again on the other tabs:
  - **👍 Good picks**: your newest likes, with where you liked each one. A 👍 made here can be removed.
  - **👎 Hidden**: everything you dismissed, with **Undo: show it again**.
- **Fair between X and Stocktwits.** Training gives both sources the same like rate, but you like
  fewer of your Stocktwits feed's posts. After each training run, scores are adjusted by how often
  you actually liked each source's feed posts over the last 60 days, so a Stocktwits post isn't
  ranked as if it were as likely to be liked as a similar X post. Order within a source doesn't change.
- **Honest about how good it is.** It's tested on your newest likes and posts, which it never trained on.
  "Top-10 hit rate 60%, 4.9× chance" means 6 of its 10 best picks were posts you really liked, about
  five times better than picking at random. Near 1× means it hasn't learned your taste yet.
- **Keeps itself current.** The pipeline collects new likes every 6 hours and retrains when they
  change. It also downloads `nomic-embed-text` if it's missing.
- **Stays on your PC.** Nothing about your likes or the model leaves it.

### 📺 YouTube for you

The same idea for YouTube: new uploads from the channels you subscribe to, ranked by the videos you've liked.

- **Several Google accounts.** Sign in with each account that has trading likes. Their likes and
  subscriptions are pooled into one model. OAuth clients come from `YOUTUBE_CLIENT_ID` /
  `YOUTUBE_CLIENT_SECRET` in `.env` (`_2`, `_3`… for more). Access is read-only.
- **Favorite channels** (`[youtube] favorite_channels`, names or channel ids). Their uploads always come
  first, marked ⭐, even ones the markets-only filter would skip, such as financial astrology.
- **Variety.** At most `per_channel` (3) videos from any other one channel. The page shows `top_n` (50) videos.
- **Tabs.** **Recommended**, **👍 Good picks** and **👎 Hidden** (with Undo), as on For you.
- **One sync at a time.** Repeated **Sync now** clicks, the pipeline and the command line share a lock,
  and a click within 3 minutes of a finished sync is skipped.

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

1. **Taste column and ⭐🎯 badge.** Each ranked idea shows how well its post matches your taste. The
   order doesn't change.
2. **"You'd like these, but they weren't ranked."** Posts from the ranking's period that match your taste,
   each with the reason it was left out: not a trade idea, too little detail, weaker evidence or
   safety flags, muted author, or not reviewed yet.
3. **Does your taste make money?** For you › **Test my taste** (the pipeline also runs it after each
   retrain). It prices every call with the Track record's honest rules and checks whether the unliked
   calls the model rates highest beat the rest. Only if they clearly do does taste break ties in the
   ranking, or trigger alerts when `[alerts] taste_min` is set.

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
    P --> N{Anything new?}
    N -- yes --> G[Evidence + safety flags →<br/>✨ Gemini ranking → track record]
    N -- no --> K
    G --> K[⭐ New likes every 6 h →<br/>retrain For you if they changed]
    K --> A[🔔 Alerts for strong setups<br/>still before their entry]
    A --> D([✅ Status on Combined › Automation])
```

- **Market hours** are 9:30–16:00 New York time. X is scraped every 30 minutes in market hours,
  otherwise every 2 hours.
- **A failed step never stops the later ones.** Each step's result is on Combined › Automation and in
  `logs/pipeline.log`.
- **Reviews reuse saved work.** A post is only sent to Ollama again if its text, the model or the review
  prompt changed. The review button shows exactly that: "Review new or changed posts (0 new of 204)",
  and it's turned off when the range is fully reviewed.
- **Each idea alerts once.** An alert needs a top-10 rank, a proven author, a full plan (entry plus stop
  or target), no flags, and a price still at or before the entry.

---

## Signing in

The tool never types a password and never solves a CAPTCHA.

**X:** `python -m trade_ideas.x.x_trade_scraper --login` opens the scraper's own Chrome profile once;
you sign in with Google. After that the pipeline renews an expired X login from that saved Google
session by itself.

### Stocktwits sign-in

Stocktwits uses a standard OAuth sign-in. The app keeps only the resulting token
(`stocktwits_oauth.json`, git-ignored, revocable), which it refreshes by itself while it's valid.
When the token finally expires, sync stops until you sign in again. There are two ways:

| | How | What's stored on the PC |
|---|---|---|
| **Connect to Stocktwits** | Stocktwits › Connection. Approve in your normal browser each time the token expires | Only the token |
| **Sign in with saved browser** | Stocktwits › Connection. Sign in once in a dedicated Chrome profile; after that renewals click through by themselves | The token, plus a Google sign-in cookie (not your password) in `stocktwits_browser_profile/` |

Approving from a phone, with nothing extra stored, is planned: see
[docs/ideas/stocktwits-phone-signin.md](docs/ideas/stocktwits-phone-signin.md).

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
| **Market regime** | SPY trend (above/below its 50-day average, 20-day average rising/falling) and VIX level (calm/normal/stressed) from the last close. A long in a down trend, or a short in an up trend, is flagged *Against market*. It only sinks and blocks alerts with `[regime] hard_filter = true`. Signal lab tests whether going with the trend actually helped |
| **Variety** | At most 2 ideas per author |
| **Honest scoring** | Entry at the first 5-minute bar after the post, slippage both ways, returns vs SPY |

---

## Pages

The sidebar has the section switcher and **one date panel**, shared by every page and by the pipeline.

| Section | Page | What it's for |
|---|---|---|
| 🧭 **Combined** | Combined ideas | Ranked list, sentiment chart, Gemini chat |
| | For you | Posts you'd probably like, with the reason, plus ticker filters |
| | Automation | Setup checklist, last run, schedule, alerts |
| | Chat history | Saved Gemini chats, each with its own link (`/chat-history?id=…`) |
| 𝕏 **X** | Feed | Gold · Top ideas · Trends · Silver · Bronze · Prices · Runs |
| | Admin | Scrape now, schedule, reset data |
| 💬 **Stocktwits** | Feed | Same tabs as X |
| | Symbol pulse | Live price, sentiment and posts for any ticker |
| | Connection | Your account and sign-in |
| 🎯 **Edge** | Setups | Live price check, flags, size, take or pass |
| | Author scorecard | Whose calls actually worked (Follow / Fade) |
| | Signal lab | Which signals predict returns, checked on newer data |
| | Confluence | Tickers where several people agree or disagree |
| | Journal | Paper trades, exposure, decisions in hindsight |
| | Trade journal | Your real stock and option trades with order-flow context (support, CVD, book), screenshots, results and setup labels; exports a CSV for training a pattern model |
| | Track record | Do the top-ranked ideas beat a random idea? |

---

## Settings

| Where | What |
|---|---|
| `config.toml` (in git, no secrets) | Every default, by section: `[llm]` · `[scraper]` · `[stocktwits]` · `[pipeline]` · `[market]` · `[edge]` · `[safety]` · `[regime]` · `[risk]` · `[alerts]` · `[chat]` · `[taste]` (For you) |
| `.env` (never committed) | `GEMINI_API_KEY`, optional `OPENAI_API_KEY` / `ANTHROPIC_API_KEY`, `ADMIN_PASSWORD`, alert channels (`SMTP_*`, `ALERT_EMAIL_TO`, `ALERT_NTFY_TOPIC`) |

`python -m trade_ideas.core.settings` prints the active settings. `config.toml` is read when the app
starts, so restart the app after editing it.

## What leaves your PC

| Data | Goes to |
|---|---|
| Every post's text | Local **Ollama** only |
| Your likes, hidden tickers and the For you model | Stay local |
| Top ideas (ticker, levels, short quotes), your chat questions and images | **Google Gemini** |
| Tickers | Yahoo Finance (prices), Nasdaq (earnings dates) |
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
python -m trade_ideas.taste.likes --source x --full            # re-read all your X likes (backfill)
python -m trade_ideas.core.settings taste                      # show one settings section
.\.venv\Scripts\python.exe -m unittest discover -s tests       # run the tests
```

## Troubleshooting

| Symptom | Fix |
|---|---|
| Automation says the X login expired | `python -m trade_ideas.x.x_trade_scraper --login`, then sign in with Google |
| Every run ends "with errors" at Stocktwits sync: "sign-in expired" | Stocktwits › Connection › **Connect to Stocktwits** (see [Stocktwits sign-in](#stocktwits-sign-in)) |
| No evidence scores or flags | Edge › Setups › **Refresh prices**, or wait for the next run |
| Track record says "not enough data" | Normal at first: it needs about 30 top-10 ideas at least 5 trading days old |
| For you says "Not trained yet" | Click **Collect my likes**. It needs 20 likes and some feed posts |
| For you shows a stock you don't trade | Add it to **Hide tickers** on the For you page |
| For you shows few or no posts | Widen **Posted in the last (days)**, or clear **Show only tickers** |
| For you found few X likes | Run `python -m trade_ideas.taste.likes --source x --full`, then **Retrain now** |
| Taste never changes the ranking order | By design until **Does your taste make money?** passes. It needs 30 priced calls in the top taste quarter and a clear lead |
| A page shows an old error after an update | Close the app window and reopen it, so the server restarts with the new code |
| "Page not found" pop-up on a direct link | Close it. It's a Streamlit quirk right after start-up; the right page is open behind it |

## Project map

```
app.py                  app entry point: sidebar, sections, pages (streamlit run app.py)
launch_app.py           desktop-app launcher (used by the desktop shortcut)
config.toml             settings
scripts/                Windows scheduled-task setup and the shortcut installer
tests/                  test suite
docs/                   REFERENCE.md (every flag, setting and table) · ideas/ (parked designs)

trade_ideas/
  core/         settings, database schema (medallion), LLM providers (extractors), prices,
                earnings, date window, saved chats, Admin operations, model comparison
  x/            X scraper, X auto re-login, X review worker
  stocktwits/   Stocktwits API client, saved-browser sign-in, storage, reviews, scheduled sync
  edge/         setups, evidence, safety flags, risk, scorecards, track record
  combined/     Gemini ranking and chat, the scheduled end-to-end pipeline, alerts
  taste/        your likes, the For you model, taste next to the ranking
  ui/           shared feed, review and Stocktwits UI pieces
  pages/        every Streamlit page: x/, stocktwits/, combined/, edge/
```

Command-line tools run as modules from the project folder, for example
`python -m trade_ideas.combined.auto_pipeline`.

📖 Every flag, setting, table and edge case is in [docs/REFERENCE.md](docs/REFERENCE.md).
