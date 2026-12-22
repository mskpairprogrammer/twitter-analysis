# User guide

How to use the app day to day: what to set up once, a routine for swing trades (holds of days to a few weeks),
and what every page shows and which button to click first. The [README](../README.md) explains what the app is
and how it works inside; [REFERENCE.md](REFERENCE.md) lists every setting, flag and table.

> ⚠️ The app reads social media and price data and does arithmetic on it. Nothing it shows is advice. Every
> verdict, plan and alert is a starting point for your own check of the chart and the original post.

**Contents**

1. [Finding your way around](#1-finding-your-way-around)
2. [First-time setup](#2-first-time-setup)
3. [A swing-trading routine](#3-a-swing-trading-routine)
4. [Feeds pages](#4-feeds-pages)
5. [Combined pages](#5-combined-pages)
6. [Edge pages](#6-edge-pages)
7. [Settings pages](#7-settings-pages)
8. [Reading the numbers](#8-reading-the-numbers)
9. [Alerts and problem emails](#9-alerts-and-problem-emails)
10. [Troubleshooting](#10-troubleshooting)

---

## 1. Finding your way around

Open the app with the desktop shortcut, or `streamlit run app.py` and then <http://localhost:8501>. It opens on
the **Market brief**.

### The sidebar

What's in it:

| Part | What it does |
|---|---|
| **Group switcher** (📰 Feeds · 🧭 Combined · 🎯 Edge · ⚙️ Settings) | Shows that group's pages below it. Each group remembers the page you were last on |
| **Page links** | The pages of the chosen group. A page you dropped on **App usage** is hidden here |
| **🔄 Refresh all** | Runs every refresh in the right order, in the background (see below) |
| **Background jobs** | What's running now (a brief, Refresh all, a review, the pipeline), the step it's on and when it last moved. 🟢 is fine, 🟡 means a long step, ⚠️ means the job stopped responding |
| **🤖 Assistant** | Opens a chat panel on the right that can see the page you're on |
| **Period / Created from / Created to** | The date panel. It filters posts by the date they were posted, on every Feeds and Combined page, and the scheduled pipeline reviews and ranks the same period |

Pages that need it add their own filters under the date panel (for example **Tickers** on Combined ideas).

### 🔄 Refresh all

One click brings everything up to date, in this order:

1. Gemini consolidation (a new combined ranking of the reviewed ideas)
2. Prices, earnings dates and catalyst dates for the ranked tickers
3. Price history for the scorecards
4. The Stocktwits attention check
5. A new Market brief and feed summary
6. Your screenshots and style model: new screenshots read and the model retrained, when a screenshot folder is
   set (see [Journal](#-journal)). Skipped otherwise

It runs in the background, so you can keep using the app. If one step fails, the others still run and the
sidebar says which failed. The individual refresh buttons on each page (**Refresh prices**, **Refresh price
history**, **Refresh now**) still work when you only need one thing.

You rarely need it if the scheduled pipeline is on (see [Automation](#automation)). Click it when you sit down
and the data looks old, or after you change something.

### The background Market brief

While the app is open, it checks once a minute whether a new Market brief is due (every 2 hours in market hours, every
8 hours otherwise) and writes it in the background. It waits 45 seconds after you open the app before the first
check, and skips a check while a brief, Refresh all or a pipeline run is going. The brief page shows when it was
last updated and when the next one is due. Turn this off with `app_schedule = false` under `[brief]` in
`config.toml`.

### The date panel

**Period** offers Today, Last 3 days (the default), Last 7 days, Last 30 days, All time and Custom. Picking dates
in **Created from / to** switches to Custom. The choice is saved, shared by every page, and used by the next
pipeline run. For swing trading, **Last 3 days** or **Last 7 days** keeps ideas fresh without dropping the
previous session.

### The 🤖 Assistant

Click **🤖 Assistant** to open the panel. It reads what the page shows right now (tables, numbers, filters) and
the page's own code, so it can answer "what stands out here?" or "how is this column calculated?". One
conversation follows you between pages. **＋** starts a new chat, **🕘** opens past ones, **✕** closes the
panel. What you ask, and what the page shows, goes to Google Gemini.

### Tabs inside a page

Three pages hold views as tabs: **Feed** (X · Stocktwits · TradingView), **Author scorecard** (Authors · Track record)
and **Journal** (Paper trades · Real trades). Only the open tab runs, so switching is quick. The open tab is kept
in the address, so a bookmark opens the same tab. Old bookmarks to the pages these replaced still work.

### Ticker links

A ticker in any table (Combined ideas, the Feed, Setups, Confluence, Signal lab and the rest) opens its chart in
TradingView, signed in as you in your browser. Crypto, futures, forex and indexes open TradingView's own symbol for
them (BTC.X opens CRYPTO:BTCUSD, NQ_F opens CME_MINI:NQ1!). Text that isn't a ticker, such as a word the reviewer
picked up, shows as it is and opens nothing. The app only builds the link; it never calls TradingView for it.

---

## 2. First-time setup

The [README's Quick start](../README.md#quick-start-windows-powershell) has the install commands (Python
packages, Chromium for the scraper, the Ollama models). After that:

### 2.1 Keys in `.env`

Copy `.env.example` to `.env` and fill in what you use. `.env` is never committed.

| Key | Needed for | Without it |
|---|---|---|
| `GEMINI_API_KEY` | Combined ranking, Market brief, feed summary, video summaries, the Assistant and chat | No Gemini ranking or brief |
| `ADMIN_PASSWORD` | Locks the **X admin** page | X admin is open to anyone who can reach the app (it only listens on this PC) |
| `YOUTUBE_CLIENT_ID` / `_SECRET` | **YouTube for you** (an OAuth client of type "Desktop app" from Google Cloud) | No YouTube page |
| `SCHWAB_APP_KEY` / `_SECRET` | Gamma levels, implied-volatility columns and importing your fills | Those columns stay blank |
| `SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`, `SMTP_PASSWORD`, `ALERT_EMAIL_TO` | Email alerts and problem emails | Windows pop-ups only |
| `ALERT_NTFY_TOPIC` | Phone push through ntfy.sh | No phone push |

For Gmail, `SMTP_HOST=smtp.gmail.com`, `SMTP_PORT=587`, and `SMTP_PASSWORD` is a Google app password, not your
normal password. You can encrypt values in `.env` with `python -m trade_ideas.core.env_crypto encrypt` (Windows
only; readable only by your Windows account). Restart the app after editing `.env`.

### 2.2 Sign-ins

The app never types a password for you and never solves a CAPTCHA. Each sign-in is done once by you:

| Service | Where | Notes |
|---|---|---|
| **X** | Terminal: `python -m trade_ideas.x.x_trade_scraper --login`, then sign in **with Google** | Expired logins renew from that saved session |
| **Stocktwits** | **Settings › Connections › Stocktwits**: **Connect to Stocktwits**, then **Sign in with saved browser** | The saved browser session lets expired sign-ins renew by themselves |
| **YouTube** | **Combined › YouTube for you**, under *YouTube accounts* | Read-only. Add each Google account whose likes should count |
| **Schwab** (optional) | **Edge › Journal › Real trades**, Schwab section | Read-only, lasts 7 days, then sign in again |
| **TradingView buttons** (optional) | **Settings › Connections › TradingView buttons (MCP)**: **Sign in to TradingView** | Approve the app in the browser tab with your TradingView account. Turns on the TradingView buttons; renews by itself |

### 2.3 Your account size and risk

In `config.toml`, under `[risk]`:

| Setting | Default | What it controls |
|---|---|---|
| `account_size` | 25000 | The dollar size every share count is based on |
| `risk_per_trade_pct` | 1.0 | % of the account you lose if a trade's stop is hit |
| `atr_stop_multiple` | 1.5 | The stop used to size a post that gives no stop |
| `max_open_positions` | 8 | Warns on the Journal when you hold more |
| `max_portfolio_risk_pct` | 6.0 | Most of the account at risk to stops across open trades. New sizes shrink to fit under it |

Restart the app after editing `config.toml`. `python -m trade_ideas.core.settings risk` prints what's active.

### 2.4 Turn on the schedule

Go to **Settings › Automation**:

1. Check **One-time setup**: every line should be ✅ (X login saved, Stocktwits saved browser session, Gemini
   key, Ollama installed). A ⚠️ line says how to fix it.
2. Pick **Run every, during market hours (minutes)** and click **Save schedule**. This creates one Windows
   scheduled task that runs the whole pipeline. It only runs while you're signed in to Windows.
3. Click **Send a test alert** and check that it arrives where you expect.

### 2.5 Teach it your taste

1. **Combined › For you**: click **Collect my likes**. It needs at least 20 likes to train.
2. **Combined › YouTube for you**: sign in, then **Sync now**.

The pipeline keeps both up to date after this.

---

## 3. A swing-trading routine

The app scores authors and plans over a **10-trading-day hold** by default (`scorecard_horizon` under `[edge]`),
which fits trades held for days to a few weeks. Intraday detail (5-minute bars) is only used to price entries
honestly, not to time them.

### Before the open (10 to 15 minutes)

1. **Market brief** (opens first).
   - Check the **Updated** line under the title. If it's hours old, click **🔄 Refresh all** in the sidebar.
   - **📋 Today**: first **💼 Your trades** (any open trade that reached its entry, stop or target, earnings
     coming while you hold, and your money at risk), then **🎯 Today's plan**, the top 3 setups you haven't
     decided on yet, with entry, stop and share count. This is your short list.
   - **🌡️ Market** (Calm, Choppy or Stressed) with the backdrop. A **🔇 Longs muted** or **🔇 Shorts muted**
     warning means your sources' calls on that side have lost money in this kind of market. Be pickier there.
   - Skim the idea cards. Ask the Assistant about anything unclear.
2. **Edge › Setups**.
   - Work down the list: it's sorted ✅ take, then ⚠️ careful, then ⛔ pass.
   - For each idea you like, pick it under **Decide: take or pass**, read the checklist, the verdict and its
     **Why** list, the odds and the share count.
   - Type a short reason, then click **✅ Take (journal it)** or **⛔ Pass**. Both are saved, so you can later see
     whether your judgement was right, and the setup leaves the list (and Today's plan) for a few days.
3. Place any orders yourself in your broker. The app never places orders.

### After the close (5 minutes)

1. **Edge › Journal › Paper trades**.
   - **🔔 Needs attention** lists trades that reached their entry, stop or target, and shorts running into
     strength. A stopped or finished trade has a **Close at …** button. You also get these as alerts.
   - A setup you took before its entry turns **open** by itself once price fills it. Use **Update an entry** to
     change **Shares held**, move the **Stop** or **Target** (a trailing stop), or close at your own price.
   - Check **$ at risk to stops** against the cap before adding more.
2. If you trade real money, log it on **Real trades**, or click **⬇️ Import trades** if Schwab is connected.

### Once a week (20 minutes)

1. **Edge › Author scorecard › Authors**: who is ✅ Follow and who is ⛔ Fade. Use **⭐ Star or 🔇 Mute an
   author** to give Gemini a hint or to drop an author from rankings.
2. **Author scorecard › Track record**: do the top-ranked ideas beat a random reviewed idea? Until they clearly
   do, treat the ranking as reading material.
3. **Journal › Paper trades**: **🧭 Your take/pass decisions in hindsight** and **🆚 Your edge versus the
   app's**. If the app's top 3 beat your own picks, lean on it more; if not, lean on your own filter.
4. **Signal lab**: which signals hold up on newer calls.
5. **Settings › App usage**: hide pages you never use.

---

## 4. Feeds pages

### 📈 Feed

Your raw feeds, in two tabs: **X** and **Stocktwits**. Each has the same seven sub-tabs:

| Sub-tab | Shows |
|---|---|
| **🥇 Gold · insights** | Daily sentiment per ticker: bar chart, consensus, author activity, net sentiment over time, and **What changed** (new tickers, flips, big shifts) |
| **💡 Top ideas** | The local review of each trade idea, ranked by how complete its setup is. **Review new or changed posts** runs it; **Review all again** redoes everything |
| **📊 Trends** | Sentiment trend lines for the tickers you pick |
| **🥈 Silver · tips** | Every post the AI read, with ticker, direction and levels. Turn off **Tips only** to see rejected posts too |
| **🥉 Bronze · raw posts** | Every post exactly as collected, searchable |
| **💲 Prices** | The latest close of each ticker mentioned in the period. **🔄 Refresh prices** updates them |
| **⚙️ Runs** | Recent scrape or sync runs and their errors |

**⚙️ Columns** on a table lets you choose and reorder columns, then **💾 Save order**.

The pipeline scrapes, classifies and reviews on its own. You only need **Review new or changed posts** if you want
a fresh review now, before a manual **Consolidate with Gemini**.

### 💓 Symbol pulse

Type a ticker and click **Look up**. Shows a live Stocktwits snapshot (price, watchers, sentiment, message volume),
posts about it from the people you follow, and the most-engaged public posts.

---

## 5. Combined pages

### 🗞️ Market brief (home page)

Four parts, top to bottom, under a Gemini credits line:

| Part | What it is |
|---|---|
| **💳 Gemini credit balance** (top) | A link to your Gemini prepaid balance on AI Studio (Google doesn't let apps read it). When Gemini starts refusing calls because the credits ran out, a red warning replaces it, saying since when and which step; it clears after the next Gemini step that works |
| **🔄 Refresh now** and the **Brief** picker (top) | Writes a new brief now (a few minutes; Stocktwits limits how fast it can be read) and shows it as soon as it is written. Usually not needed: the app and the pipeline write it when due. The picker holds earlier briefs |
| **📋 Today** | **⏸️ Pause new entries** shows first when your newest closed trades (paper and real) lost 3 times in a row within 30 days (`[pullback] loss_streak`). **💼 Your trades**: what needs you on your journal trades (entry reached, stop or target hit, earnings while you hold, a short into strength) and your money at risk against the cap, each with a 📈 TradingView chart link. **🎯 Today's plan**: the top 3 setups from Setups you haven't taken or passed: take before careful, then the ones at their entry, then rank. Each shows entry, stop, share count and its verdict. When the post gives no stop, the share count is risked to a 1.5× ATR stop and the card names that level. **📤 Send to TradingView** (only when the TradingView buttons are on): send the plan, and your open and watching trades if you tick it, to a TradingView watchlist, and set price alerts at their entries, stops and targets. See [TradingView buttons](#tradingview-buttons) |
| **🌡️ Market** | Calm, Choppy or Stressed from SPY's trend, the VIX and the 10-year yield, any muted side, and Gemini's backdrop. **More on the market** folds away how your calls did in each state and the **📜 Look-alikes** (earlier stretches when SPY's last sessions had the same shape, and what followed; **📚 Load all SPY history** reaches back decades) |
| **💡 Ideas from Stocktwits** and **🔥 What's trending and why** | One card per idea (stance, confidence, signal, caution, plan, why it's trending, and the numbers in small print). Then groups of trending names that moved together, and the other trending names with what posters say (names that already have a card aren't repeated). **All trending names** folds the full list. These are posters' claims, not checked facts |
| **Folded at the bottom** | **🗣️ What your feeds are saying** (a summary of what the accounts you follow posted; **🔄 Refresh summary** writes a new one) and **🧾 Data behind this brief** (your watchlist's talk and every candidate's numbers) |

A **mood** figure (for example "mood 72 ↑15 in 5d") is the Stocktwits crowd's mood score and how it changed.
**📈 Mood and price agree** marks a momentum setup; **⚖️ Mood and price disagree** marks a contrarian one.

### 🧭 Combined ideas

Merges the best X, Stocktwits and TradingView ideas into one list ranked by Gemini. The list feeds Setups and
Today's plan.

1. Set the period in the sidebar, and optionally **Tickers**.
2. Choose how many **X ideas to send**, **Stocktwits ideas to send**, **TradingView ideas to send** (0 leaves
   TradingView out) and the **Combined ranking size**.
3. Click **Consolidate with Gemini**. (Refresh all and the pipeline do this for you.)

Below the ranking: **⭐ Your taste vs this ranking** (posts you'd probably like that didn't make the list), a
**Sentiment by ticker** chart (click a bar to see its posts), and the **💬 Gemini scenario & impact chat**. In the
chat you can paste a scenario, a link or a chart screenshot and ask how it affects your current ideas. Tick **Web
search & URL lookup** to let it look things up. Chats are saved on **Settings › Chat history**.

### ⭐ For you

Recent feed posts you'd probably like, learned from your own likes on X and Stocktwits. It never likes anything
for you.

- **Collect my likes** pulls new likes; **Retrain now** retrains; **✨ Rerank with Gemini** reorders the picks.
- Tabs: **Recommended**, **👍 Good picks** and **👎 Hidden**. Mark a pick **👍 I liked it** or **👎 Not for me**
  to teach it faster.
- The metrics at the top say how good it really is on likes it never trained on. "Top-50 hit rate 48%, 3.6×
  chance" means it picks posts you like 3.6 times better than random. If it says it barely beats chance, treat
  the picks as a weak hint.
- **Test my taste** checks whether calls in posts you liked made money compared with other calls.
- **🏅 Best authors** lists who did best over recent days.

### 📺 YouTube for you

New uploads from your subscriptions about markets, ranked by the videos you liked. Read-only.

- **Sync now** reads new uploads and likes; **Backfill likes** reads older likes; **✨ Rerank with Gemini**
  reorders.
- Each video has a summary (open **Summary**). **Channels in agreement** shows when several channels take the same
  side on one market; **📜 Past agreements** keeps the history.
- Tabs: **Recommended**, **👍 Good picks**, **👎 Hidden**, **⚖️ AI Judge** (an audit of how well the selection
  works) and, if set up, **🎯 People** (what a named person has said about markets and whether it was right so
  far).

---

## 6. Edge pages

### 🎯 Setups

The most important page for deciding. It takes the latest combined ranking and checks each idea against current
prices.

**Top of the page**

- **🔄 Refresh prices** loads prices, earnings, IPO and S&P 500 change dates. Refresh all does this too.
- SPY and QQQ against their 50- and 200-day averages, and the market state.
- **Exposure**: your open trades and any warning about the portfolio risk cap.
- A warning when several ideas move together (taking all of them is one bigger bet).
- A count of ✅ take, ⚠️ careful and ⛔ pass.

**Filters**

- **Setup state**: hides Invalidated, Target hit and Bad levels by default.
- **Hide setups I already took or passed** (on by default): setups you decided on in the last 3 days
  (`decided_days` under `[edge]`). Untick to see them, marked in a **decided** column.
- **Show all columns**: the table starts with the columns you need to decide (verdict, ticker, 📈 TradingView
  chart, my style, ratings, state, price, levels, R:R, exp. R, size). Tick this for the odds, fractal, options and
  plan-detail columns.
- **Show each warning as a column**: by default the warnings are folded into the verdict; tick this to see
  safety, short risk, catalysts and moves-with as separate columns.
- **Only R:R ≥ 1.5**, **Hide flagged ideas**, **Only my style**, **Only Morningstar ≥ 4★**.

**⭐ Screener ratings**: upload a screener export, or give its path so the page reads it again whenever you
export a new one (several paths separated by `;`). From Schwab's screener, add the Morningstar rating column (moat
and fair value too, if you like); from TradingView's, show the Technical Rating and Analyst Rating columns. They
fill the **Morningstar** and **TradingView** columns. The path is kept in the local database, never in
config.toml.

**The table** is sorted take → careful → pass, then by state. The columns are explained in
[Reading the numbers](#8-reading-the-numbers).

**Decide: take or pass**

1. Pick a setup.
2. Read **Would I take this?** (✅ passed, ❌ failed, ⬜ unknown).
3. Read **Target before stop** (the odds and the expected result in R) and **Position size**.
4. Read the verdict box. Open **Why** to see each warning in full.
5. Look at **Fractals: what similar price paths did** if it's there (measured move, IPO template, past
   look-alikes).
6. Optional: **📊 TradingView rating and news** (when the TradingView buttons are on) reads TradingView's technical
   rating (daily or weekly) or the latest headlines for that ticker, each on its own button.
7. Type a reason, then **✅ Take (journal it)** or **⛔ Pass**. A take goes to the Journal as a paper trade:
   **open** when price is at or past the entry, or **watching** when the setup is still Waiting, until price fills
   the entry (then it turns open by itself, and only then counts as money at risk).

### 🏆 Author scorecard

Two tabs.

**Authors**: every author's calls priced the way you could have traded them, against SPY.

- **🔄 Refresh price history** if the page says prices are missing.
- **Holding period** (10 days is the swing default), **Min scored calls**, **Source**, **Return basis** (vs SPY,
  or raw).
- **Source › YouTube**: a YouTube call counts under the person who gave the view when the video's summary
  names them, so a guest's TV interviews and their own channel make one record; otherwise under the channel.
  A video is scored once its holding period has passed. Older summaries don't name speakers: **🗣️ Find
  speakers** asks the summary model to name them from the saved summary, title and description (no
  re-summarizing). Other spellings of a name go in `[youtube] speaker_aliases` in config.toml.
- Verdicts: **Follow** (beats the average call and keeps doing so recently), **Fade** (consistently loses),
  **Neutral**, or **Insufficient data**.
- Tab **🎯 Stated trade plans**: tick **Compute trade-plan backtest** to replay every posted entry, target and
  stop: did the target or the stop hit first?
- **⭐ Star or 🔇 Mute an author**: ⭐ Tier 1 authors are highlighted for Gemini; 🔇 muted ones are left out of
  rankings and Confluence. Works for X, Stocktwits and TradingView authors. Pick the author and tier, then **Save tier**.

**Track record**: does a high rank pay? Every ranking saves its whole candidate list, and each idea is scored as
you could have traded it (first 5-minute bar after the post, slippage both ways, against SPY). The headline says
whether the top ranks beat a random reviewed idea. It needs about 30 top-10 ideas at least 5 trading days old
before it says much. **Import past rankings** scores rankings made before tracking started.

#### Pullback check

The **pullback check** column is a daily-bar version of the order-flow pullback from Chris Creamer's Robbins Cup
video: (1) the stock trends your way, (2) the price is inside the 0.705-0.886 retracement of the last 20-day swing
and below the value the move built (a discount), (3) sellers failed twice at the low (a long lower wick on heavy
volume, then a bar that holds that low and closes up), and (4) the swing high is at least 1.5R away. **Pass** has
all four; **Partial** is trending and in the pocket with something missing. Daily bars stand in for order flow,
and the gamma regime isn't scored (no gamma history to test it). Tick **Only pullback check passes** to filter.
On **Decide**, the **Pullback check** panel lists the steps and the plan (stop below the failed low, target the
swing high); tick **Use the pullback stop and target** to size and journal with them. Settings: `[pullback]`.

#### Wall bounce

The **wall bounce** column is a 5-minute-bar version of a long taken at a big resting bid in Bookmap. It's a long
setup whatever the idea's direction: (1) the stock sold off into today's low, snapped to a round number (the "wall"),
and no bar closed below it, (2) the sell-off was at least half a daily ATR, (3) volume dried up on the last leg (the
low's hour trades under 60% of the busiest hour's volume per bar), and (4) price lifted off the wall within 2 hours
of the low. A second chance also counts: a higher low within 0.75% above the wall that lifts again. (5) The plan
puts the stop under the wall and targets the next volume node above, at least 1.5R away. **Pass** has all five;
**Watch** means the low held after a sell-off (worth opening in Bookmap). Bars can't show the resting bid or the
delta: estimates of delta from 5-minute bars disagree with a real footprint, so check both in Bookmap. Tick **Only
wall bounces** to filter; the column also shows under **Show all columns**.

An alert goes out (pop-up and email) once a day per stock, 09:45-15:30 New York time, for today's idea stocks,
your most-screenshotted stocks and any tickers in `[wall_bounce] symbols`. The alert downloads fresh 5-minute bars
for those stocks before it scans. `python -m trade_ideas.edge.wall_bounce replay` runs the rule on every cached
session. It's a candidate scan, not a strategy: unfiltered, it has averaged about -0.1R a trade. Settings:
`[wall_bounce]`.

**Book and flow from Schwab.** When Schwab is signed in (Edge → Trade journal → 🔗 Schwab), the pipeline's Schwab
step starts a background stream on weekdays from 07:00 New York time until the close. It streams Level 1 quotes and
the Nasdaq and NYSE order books for the wall bounce's stocks (up to 40) and saves, each minute, buy and sell volume
and the biggest resting levels on each side. For a Pass or Watch, the column and the alert then add what the stream
saw at the wall, for example *Schwab: bid 210K at 135 for 95 min (still there), CVD +1.2M since the 13:00 low*,
in place of "check delta in Bookmap". The verdict doesn't use it yet: there's no history to test it against.
Trades are classed as buys or sells against the quote (Schwab doesn't report the aggressor), so CVD is an estimate,
and Schwab's book shows fewer levels than Bookmap. Nothing is stored from before the stream first ran. Read only:
the stream never places orders. Run it by hand with `python -m trade_ideas.edge.book_flow run [SYMBOLS]`; see a
day with `python -m trade_ideas.edge.book_flow show ANT`. Settings: `[book_flow]`.

### 🧪 Signal lab

Which signals actually predict returns in your feeds. Three tabs:

- **📊 Signals**: each signal split into buckets, with lift over the baseline hit rate (`+pp` beats your feed's
  average, `-pp` trails it). **Does it hold up on newer calls?** keeps only effects that hold on the newest calls
  too. **In sample vs out of sample** puts each signal bucket's average trade, profit factor and win rate on older
  calls next to the newest 30% of call days, and flags buckets that stopped working or dropped a lot (likely
  fitted to the older calls). **🌀 Trend or snap back (Hurst exponent)** is near the bottom (see
  [Hurst](#8-reading-the-numbers)). **🎯 Pullback check** shows how past calls did by pullback verdict; tick
  **Also trade it on every stock with cached prices** to replay the rule on every cached stock (win rate,
  average R and profit factor, older vs newer half, longs vs shorts).
- **📈 Strategy backtest**: trade a rule like a small account. Set the hold, direction, P&L (stock's own move or
  hedged with SPY), slippage, max positions, max new trades a day, author filters and an optional ATR stop. Read
  total and annualized return, Sharpe, worst drawdown, trades and win rate. Heed the **Small sample** warning,
  and check that the rule holds in most of the separate periods, not just one.
- **👀 Unusual attention**: tickers talked about far more than usual, and whether the crowd is **early** (price
  hasn't moved yet), **late** (it already moved the crowd's way) or **against the move**. **📡 Check Stocktwits**
  adds whether attention is building or fading across all of Stocktwits.

Click **🔄 Refresh price history** first if it says prices are missing.

### 🧩 Confluence

Tickers where several independent authors agree. Pick a **Window** (1, 3 or 7 days). Each author gets one vote per
ticker. Columns: unique authors, bullish and bearish, net votes per source, **Follow net** (votes from Follow
authors only), **sources agree** (how many of X, Stocktwits, YouTube and TradingView lean the same way) and **velocity**
(calls a day against the usual rate). **Flags** mark *All 3 (or 4) sources agree* (3 or more agree and none leans the other way; also sent as an
alert), *Sources
split*, *Smart vs crowd divergence*, *Unanimous* and *Mention spikes*. Tick **Only tickers with flags** to cut the
list.

### 📒 Journal

Two tabs.

**Paper trades**: setups you took on Setups, or added by hand.

- **🔄 Refresh prices** updates P&L %, R and alerts.
- The exposure row: **Open + watching**, **Long / short**, **$ at risk to stops** (with the room left under the
  cap), **Separate bets** (correlated tickers count as one) and **Beta-weighted net**.
- **🔔 Needs attention**: entries hit, stops hit, targets hit, shorts into strength. A trade whose stop or target
  was hit has a **Close at …** button that closes it at that level.
- **Update an entry**: set **Status** (watching, open, closed), **Exit price** when closing, **Shares held** (0 =
  size it from the stop), move the **Stop** or **Target** (the new level counts from today; R stays measured
  against the first stop) and notes, then **Save**. **Delete** removes it.
- The table's **chart** column opens each ticker in TradingView.
- **🔔 TradingView alerts for your trades** (when the TradingView buttons are on): alerts at the stop and target
  of each open trade, and at the entry of trades still waiting for it. After you move a stop, press the button again
  to move its alert.
- **➕ Add a trade manually**: ticker, side, entry, optional target and stop.
- **🧭 Your take/pass decisions in hindsight**: were your takes and passes right?
- **🆚 Your edge versus the app's**: your trades against the app's top 3 over the same period, scored the same way.

The top 3 ranked picks with full levels are added here automatically as *watching* (`auto_journal_top` under
`[edge]`; 0 turns it off). They close by themselves when their plan ends (target, stop, timed out after
`plan_hold_bars`, or never filled within `plan_fill_bars`), so they don't wait for you and never alert. Only
trades marked **open** count as money at risk.

**Real trades**: your actual trades, and setups you passed on, with the order-flow context at entry. Left blank, the checklist's location, pocket and confirmation are filled from the daily bars before the trade day (the pullback check), for entries you add and Schwab imports. **🏆 Which steps your winners had** compares how often each step showed up in winning and losing closed trades.

**📸 Your screenshots and trading style** (at the bottom of Real trades): set your screenshot folder once (kept in
the local database, never in config.toml). **📸 Read new screenshots** reads up to 30 new ones with the local
vision model (`read_per_refresh` under `[style]`, about 10 seconds each) and retrains the style model; **🧠 Retrain
only** skips the reading. Refresh all and the pipeline do the same by themselves (the pipeline at most every 20
hours, `retrain_hours`, unless new screenshots are waiting). The section shows what the model learned and the
record of trades paired from your order screens.

- **➕ Add a trade or a passed setup**: ticker, instrument, side, size, entry, setup name, support and its resting
  size, resistance, CVD and its trend, book imbalance, and the gamma levels (left blank, they're filled from
  Schwab when connected).
- **🔄 Check outcomes** settles entries against 5-minute bars: target first or stop first.
- **🧪 Does the pattern work?** splits the settled results by every condition, so after 30 or so trades you see
  which conditions matter for you. Compare taken with passed.
- **Review or close an entry**: set status, exit price and label, add a screenshot, or delete.
- **⬇️ Export CSV** downloads everything.
- **Schwab** section: sign in (open the Schwab page, approve, paste back the address you land on, **Finish
  sign-in**), then **⬇️ Import trades** and **📐 Refresh gamma levels**.

---

## 7. Settings pages

### ⚙️ X admin

Manual control of the X scraper. Locked by `ADMIN_PASSWORD` if set.

- **▶️ Run now**: start a scrape now (max posts, max scrolls, background or with a visible browser, optional feed
  address). **⏹ Stop run** stops it.
- **🗓️ Schedule**: a separate X-only schedule. Not needed if Automation is on.
- **🧹 Reset data**: empties the raw and classified post tables so the next run reloads from scratch. A backup is
  saved first; type PURGE to confirm.

### 🔌 Connections

Three tabs. TradingView has two separate connections, each with its own sign-in.

**Stocktwits**: whether you're connected and as whom. **Connect to Stocktwits** signs in through your browser;
**Sign in with saved browser** saves a session so expired sign-ins renew by themselves. **Disconnect** removes the
saved tokens.

**TradingView ideas (Chrome)**: reads the ideas of the TradingView authors you follow into **Feed › TradingView**.
**Sign in to TradingView** opens Chrome in its own window on the reader's profile; sign in there once. **Check
sign-in**, **Read new ideas now** and **Disconnect** (tick the box first) are here too. The pipeline's TradingView
step is skipped until you sign in. Once read, ideas the author labelled Long or Short and that name a ticker
count as calls like X and Stocktwits posts: in the Author scorecard (Source › TradingView), Signal lab, Confluence
and its alert, and the Market brief's feed summary. Each run's **TradingView review** step also reads new ideas
with the same local Ollama reviewer as X and Stocktwits posts (the idea's title and description, quotes only; the
author's Long or Short label counts as the direction), and the reviewed ideas go to the Gemini ranking on
**Combined ideas**, so they can reach Setups and Today's plan. Settings: `[tradingview]`, and `gemini_tv_limit` and
`tv_review_limit` under `[pipeline]`.

**TradingView buttons (MCP)**: **Sign in to TradingView** opens a browser tab where you approve the app with your TradingView
account (no password or key is stored; the sign-in is saved encrypted and renews by itself). The switch **Show the
TradingView buttons** is off until you sign in and turns on when you do; turn it off to hide every TradingView button
and block every call. The page also shows how many TradingView calls the app made today. **Disconnect** deletes the
sign-in and turns the buttons off.

#### TradingView buttons

They use your own TradingView account through TradingView's MCP server, and only when you press one:

| Where | Button | Calls it can use |
|---|---|---|
| Market brief › Today › **📤 Send to TradingView** | **Send N tickers to “Trading app plan”**: puts Today's plan (and, ticked, your open and watching trades) on that watchlist, making it the first time. Tick **Also remove symbols…** to drop ones no longer in the list | 1 per ticker the app hasn't looked up before (to find its exchange, then remembered), plus 2 to 4 for the watchlist |
| Market brief › **📤 Send to TradingView**, and Journal › **🔔 TradingView alerts for your trades** | **Create N alerts in TradingView**: the table above the button lists every alert (ticker, entry / stop / target, price, which way price must cross) and what happens to an alert the app set before. Untick the ones you don't want, then press the button | 1 per new alert; 2 to move one (TradingView can't change an alert's price, so the old one is deleted) |
| Setups › Decide › **📊 TradingView rating and news** | **Technical rating** (daily or weekly) and **News**, one button each | 1 each, plus 1 the first time for a new ticker |

Each button shows how many calls it can use. Every call counts toward your TradingView plan's daily limit (50 a day
on Premium, 500 on Ultimate), together with calls from Claude or other apps, so the app's count is a floor. Set
`daily_limit` under `[tradingview_mcp]` in config.toml to your plan's number; the app warns before a press that would go
past it. Alerts fire once, notify you in the TradingView app (email too with `alert_email = true`) and expire after
`alert_days` (30). Nothing here runs from Refresh all, the schedule or alert emails, and the app never places
orders, paper or real. TradingView's MCP terms are personal use only, with no bots or automated trading.

### Automation

The one scheduled pipeline that keeps everything current: scrape and classify X → sync and classify Stocktwits →
review both for the sidebar period → rank with Gemini when something new was reviewed → prices, likes, YouTube,
Schwab, Market brief → alerts.

- **One-time setup** checklist.
- **Last run**: each step ✅ ok, ⏭️ skipped (for example a sign-in you haven't done) or ❌ error. A failed step never
  stops the later ones. Full log: `logs/pipeline.log`.
- **Schedule**: **Save schedule**, **Run now**, **Remove**.
- **Alerts**: which channels are on, and whether problem alerts are on and how many problems are open now. **Send
  a test alert**.

### 📊 App usage

Counts which pages and controls you use (on this PC only; never what a page shows or what you type). Mark each
page keep, learn or drop. Dropped pages disappear from the sidebar and can be brought back here.

### 🗂️ Chat history

Every Gemini chat from Combined ideas and the Assistant, kept 30 days after its last message (`retention_days`
under `[chat]`). Search, read, **Continue this chat** or **Delete**. Each chat has its own link you can bookmark.

---

## 8. Reading the numbers

### Setup states

| State | Meaning | Actionable? |
|---|---|---|
| **At entry** | Price is within 0.5% of the entry | Yes |
| **Triggered** | Price passed the entry but has gone less than half the way to the target | Yes |
| **Waiting** | Price hasn't reached the entry yet | Yes |
| **Extended** | Price has already gone half or more of the way to the target | No |
| **Invalidated** | Price went through the stop | No |
| **Target hit** | The target was already reached | No |
| **No entry**, **No price**, **Bad levels** | The post has no entry, there's no price yet, or the levels don't make a valid plan | No |

### The verdict (✅ take · ⚠️ careful · ⛔ pass)

One line per setup that sums up everything else on the row. It adds no data of its own.

- **⛔ Pass**: not actionable now (any state in the second half of the table above), or similar past plans lost
  money on average (expected R below zero).
- **⚠️ Careful**: actionable, but at least one warning applies. Each one is listed under **why**: safety flags,
  short risk, catalyst in the hold, same bet as another, no or low reward:risk (under 1.5), or no room to size
  (the open trades already use the portfolio risk cap).
- **✅ Take**: actionable with nothing against it.

### Plan columns on Setups

| Column | Meaning |
|---|---|
| **evidence** | The author's expected 10-day return against SPY, from their measured history. Few calls are pulled toward the average |
| **R:R** | Reward to the target divided by risk to the stop |
| **target first** | How often similar past plans (same side, similar R:R and stop distance) reached the target before the stop. Needs a target and a stop |
| **exp. R** | Expected result per trade in multiples of the risk, before costs. Below 0 turns the verdict to pass |
| **size** | Shares that risk your `risk_per_trade_pct` of `account_size` to the stop (or a 1.5 ATR stop if the post has none), shrunk to fit under the portfolio risk cap |
| **vs entry %**, **to target %** | How far price is from the entry, and how much of the way to the target it has gone |
| **stop (ATRs)** | Stop distance in multiples of the stock's average daily range. Under 0.5 is noise-tight |
| **exp. move**, **IV**, **IV / realized**, **IV rank** | From the daily Schwab option snapshot: the move options price in over 10 days, implied volatility, how it compares with recent real movement, and where today's IV sits in its saved range. Blank without Schwab |
| **plan notes** | Problems with the plan itself, such as a tight stop or a target beyond the expected move |

### Warnings

| Warning | Meaning | What to do |
|---|---|---|
| **safety** | Penny stock, thin volume, earnings inside the hold, a stale setup, or possible hype | Read the flag; earnings inside a swing hold can gap the stock past your stop |
| **short risk** | A short against a strong uptrend (above rising 20- and 50-day averages, near a recent high after a climb, or a new listing near its first-day high), or a short with no stop. Shows a stop level and the size and dollar risk it gives | Size down, wait for the trend to break, or pass |
| **catalysts in hold** | Earnings, an estimated IPO lock-up expiry (about 180 days after pricing) or an S&P 500 add or removal between today and the end of a full hold | Any of these can gap the stock. Plan to exit before, or size for the gap |
| **moves with** | A higher-ranked idea or an open trade in the same direction whose last 60 daily returns correlate 0.7 or more with this one | Taking both is one bigger bet. Pick one, or split the size |
| **Exposure** / **no room to size** | Open trades already use most or all of the 6% portfolio risk cap | Close or tighten something first |

### Fractal columns (patterns in price history)

| Column | Meaning |
|---|---|
| **look-alikes** | The 10 past 20-session price shapes (any ticker in the cache, this one included) most like this ticker's last 20, and what they did 5, 10 and 20 sessions later, scaled to this ticker's volatility. A spread of outcomes, not a forecast. The take/pass panel lists them |
| **measured move** | The newest base (a tight sideways stretch) and targets at 0.5× and 1× its height in the idea's direction |
| **1× first** | How often similar past measured-move plans reached the 1× target before the stop |
| **IPO path** | For IPOs from the last year: where the stock is against its offer price and first-day high, compared with past IPOs that got there the same way |

**Hurst exponent** (Signal lab, *Trend or snap back*): how a ticker's moves have grown over its last 100
sessions. About 0.5 is a random walk. **0.55 or more** means moves have tended to keep going, so breakouts have
worked better than fades. **0.45 or less** means moves have tended to snap back, so fades have worked better. A
100-session reading is rough (about ±0.08), so the page also shows whether calls that *fit* the tendency actually
did better. Use it as a tiebreaker, not a signal on its own.

### Market state and muting

The state comes from the last close: SPY's trend against its 50-day average and the direction of its 20-day
average, the VIX level (under 15 is calm, over 25 is stressed, or a spike against its 20-day average) and whether
the 10-year yield jumped 30 basis points or more in 20 sessions.

- **Calm**: SPY in an up trend, VIX not stressed, yield steady.
- **Stressed**: VIX stressed or spiking, or a down trend while the yield jumps.
- **Choppy**: anything in between.

Every past call is tagged with the state at the close before it was posted. A side (longs or shorts) is
**muted** when it has enough calls in today's state and they average clearly below zero. Muted ideas are marked
on the brief. On Setups and Combined ideas, a long in a down trend or a short in an up trend is flagged *Against
market*.

### Author verdicts and Track record

- **Follow**: the author's calls beat the average call over the holding period, and their most recent calls
  agree. **Fade**: they consistently lose. Repeat posts on one ticker within 5 days count once, and one huge move
  is capped at ±15%.
- **Track record** rows compare rank groups (Top 3, Ranks 4-10, Ranks 11+, sent to Gemini but not picked, reviewed but not sent) with a random reviewed idea. **hit rate
  lower bound** is a cautious estimate that's low when a group is small. **crossed earnings** is the share of
  results that held through a report; compare the plain average with **no earnings** to see how much a report
  gap drove it.

---

## 9. Alerts and problem emails

Alerts go to a Windows pop-up, plus email and phone if you set them up in `.env`. Turn them off with `enabled =
false` under `[alerts]`.

**Signal alerts** (sent once per idea, after each ranking):

- **Strong setup**: ranked 10 or better, a full plan, a Follow author, no safety flags, and price still at or
  before the entry. Open Setups and check it before acting.
- **All 3 (or 4) sources agree: …**: 3 or more of X, Stocktwits, YouTube and TradingView lean the same way on a
  market over the last 3 days, and none leans the other way. TradingView counts the Long / Short labels on ideas
  from the authors you follow.
  Repeats only if it flips or after 3 days.

**Trade alerts** (subject **Your trades: …**, after each pipeline run): one of your journal trades reached its
entry, hit its stop or target, has earnings coming while you hold it, or is a short running into strength. Each
trade alerts once for each of these. Auto-added picks you never took don't alert. Off with `trades = false` under
`[alerts]`.

**Problem alerts** (`[health]` in `config.toml`): after each pipeline run, the app checks whether a step started
failing, or whether X likes, YouTube uploads or X posts stopped arriving.

- Subject **Trade app: … need attention**: something broke. The body names the step and the error. Open
  **Settings › Automation › Last run** and fix the step it names (most often an expired sign-in; see
  Troubleshooting).
- While it stays broken you get one reminder every 24 hours, never one per run.
- Subject **Trade app: … fixed**: it works again. Nothing to do.

---

## 10. Troubleshooting

### A page is empty

| Page says | Do this |
|---|---|
| "No ranked ideas yet" (Setups, Today's plan) | **🔄 Refresh all**, or **Consolidate with Gemini** on Combined ideas |
| "No cached prices yet" / "No price history cached yet" | **🔄 Refresh prices** or **🔄 Refresh price history** on that page, or Refresh all |
| "No brief yet" | Wait a few minutes after opening the app, or click **🔄 Refresh now** |
| "Review posts on the X or Stocktwits tab first" | Feed › X or Stocktwits › **💡 Top ideas** › **Review new or changed posts**, or let the pipeline run |
| "Not trained yet" / "No model yet" (For you) | **Collect my likes**. It needs 20 likes and some feed posts |
| Track record "not enough data" | Normal at first: it needs about 30 top-10 ideas at least 5 trading days old |
| Author scorecard shows only "Insufficient data" | Lower **Min scored calls**, or switch **Holding period** to a shorter one while history builds up |
| Columns like IV or gamma are blank | Connect Schwab (Journal › Real trades). They fill in after the next daily snapshot |
| Nothing new since yesterday | Check **Settings › Automation › Last run** for ❌ steps |

### Errors and sign-ins

| Symptom | Fix |
|---|---|
| Automation says the X login expired | `python -m trade_ideas.x.x_trade_scraper --login`, sign in with Google |
| Stocktwits: "sign-in expired" | **Settings › Connections › Stocktwits › Connect to Stocktwits**, then **Sign in with saved browser** |
| TradingView: "sign-in has expired" or "didn't accept the saved sign-in" | **Settings › Connections › TradingView buttons (MCP) › Sign in again** |
| TradingView: "call limit is used up" | Your plan's daily MCP limit is spent (calls from Claude count too). It resets each day. Nothing after the refused call was sent |
| TradingView buttons don't show | Turn them on in **Settings › Connections › TradingView buttons (MCP)** (they're off until you sign in) |
| Schwab says "sign-in needed" | The 7-day sign-in ran out: sign in again on **Journal › Real trades** |
| "Set GEMINI_API_KEY in .env" | Add the key to `.env` and restart the app |
| A step shows ⏭️ skipped | A sign-in or key it needs isn't set up. That's fine if you don't use it |
| Refresh all reports a failed step | The other steps still ran. Click that page's own refresh button to retry just that step |
| "Could not start worker / review … timed out" | The PC is very busy (antivirus scans slow Python start-up). Try again in a minute |
| Background jobs shows ⚠️ not responding | The job stopped. Click its button again (or Refresh all); if it keeps happening, check `logs/pipeline.log` |
| A page shows an old error after an update | Close the app window and reopen it, so the server restarts with the new code |
| No email alerts arrive | Check the five `SMTP_*` / `ALERT_EMAIL_TO` keys, then **Send a test alert** on Automation. For Gmail, use an app password |
| The Assistant's answer looks out of date | It read the page when you asked; close and reopen the panel after the page changes |

### Where to look

- `logs/pipeline.log`: every pipeline run, step by step. `logs/scrape.log`: the X scraper.
- `python -m trade_ideas.core.settings`: the settings in effect.
- `python -m trade_ideas.combined.auto_pipeline`: run the whole pipeline once, now, and watch it.
- The **🤖 Assistant** on the page in question: "Why is this page empty?" usually gets a useful answer.
