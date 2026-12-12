# Idea: learn chart, options, footprint and order-book patterns

**Status:** parked (not started) · **Raised:** 2026-12-10

## Goal

Recognise market patterns from technical charts, options positioning, footprint (order flow) and
Bookmap-style order-book depth, so the app can:

1. **Find similar moments:** "show me past moments that looked like this one, and what happened after."
2. **Name patterns:** absorption at the bid, failed breakout, call-wall rejection, and similar, from
   examples the owner has labelled.
3. **Prove value:** a pattern only affects the ranking once it beats a baseline after costs. These are
   the same rules as Edge › Track record.

## Open question (answer before starting)

Which data is available? This decides the scope:

- a Bookmap subscription with recorded sessions, and whether its API or add-ons can export them;
- a futures feed (Rithmic, CQG) or a tick-data vendor (Databento, Polygon trades);
- historical options data (ThetaData, Polygon, CBOE DataShop).

Start with **one or two instruments** (for example ES futures or SPY). Tick and order-book data is
gigabytes per day per instrument.

## 1. Data: the underlying numbers, not screenshots

| Type | What's needed | Possible sources | Notes |
|---|---|---|---|
| Technical charts | OHLCV bars, 1-min to daily | Already have Yahoo daily and 5-minute bars (`trade_ideas/core/market_data.py`) | Free; enough for a first version |
| Options | Chain snapshots over time: IV, skew, open interest, volume, GEX | ThetaData, Polygon, CBOE DataShop | Live chains are easy; history costs money. Could start snapshotting live chains for watched tickers now |
| Footprint | Every trade with its aggressor side, grouped by price inside each bar | Databento, Polygon trades, Rithmic/CQG (futures) | Calculated from tick data; not a separate source |
| Order book (Bookmap) | Level-2 or full order-by-order depth over time | Bookmap recordings and exports, Databento order-book data | Heavy storage; keep only summarised numbers per window |

Screenshots are a fallback only. Similar-looking pictures can come from very different numbers.

**Storage:** keep raw tick and order-book files outside SQLite (Parquet, one file per instrument per
day, git-ignored). Store only the per-window numbers below in `seen_tweets.db` or a separate
`patterns.db`.

## 2. Turn each moment into numbers

For each instrument and time, take a window (for example the last 60 bars) and compute:

- **Price action:** returns scaled by volatility, position in the recent range, trend slope, gap size.
- **Volume and footprint:** delta (buying minus selling volume) and cumulative delta, stacked
  imbalances, absorption (heavy volume with little price movement), point of control, value area.
- **Order book:** bid/ask depth imbalance, large resting orders and how often they're pulled,
  liquidity refill speed.
- **Options:** IV rank, skew, put/call volume ratio, GEX sign and level, distance to large
  open-interest strikes.

**Later:** a learned summary of each window from a small model trained on many windows, the chart
equivalent of the `nomic-embed-text` embeddings used by For you.

## 3. Labels

- **Outcome labels (automatic):** forward 5-day return vs SPY, and whether target or stop was hit
  first, with entry at the next bar and slippage. Reuse Edge › Track record's pricing rules
  (`trade_ideas/edge/idea_tracker.py`, `trade_ideas/edge/scorecard.py`) rather than writing new ones.
- **Owner labels:** a small labelling page to tag examples with a pattern name. A few hundred
  careful examples beat thousands of sloppy ones.

## 4. Models, in order

1. **Similarity search (first version):** store every window's numbers, find the nearest past
   windows to the current one, and show their outcomes (win rate, average return, spread, match
   count). It's easy to read, needs no training, and is useful straight away.
2. **Pattern classifier:** gradient boosting (LightGBM or XGBoost) on the window numbers and owner
   labels. Runs fast on the PC and shows which inputs drove each answer.
3. **Deep models on raw sequences or images:** only if steps 1–2 hit a ceiling and there's a lot of
   data.

Gemini can describe charts but isn't a reliable pattern detector. Use it to explain the similarity
results in plain language.

## 5. Honest testing (required before any pattern affects the ranking)

- **Walk forward in time:** train on the past, test on later months. Never shuffle dates.
- **Hold out tickers and market regimes** (trending vs ranging, high vs low volatility).
- **Include costs:** slippage and commissions, and options bid/ask spreads.
- **Baseline:** a random setup from the same ticker and day. No lead over the baseline means no
  influence on the ranking.
- **Minimum sample** before showing a number as evidence (for example 30 or more matches, and more
  before trusting it).

## 6. Fit with the app

- **Edge › Pattern lab** page: pick a ticker and time, see the closest historical matches and their
  outcomes, and label patterns.
- **Pipeline step** after prices: compute windows for new ideas' tickers and attach the pattern
  plus the historical outcome of similar setups as an extra evidence column. It only counts in the
  Combined ranking once it passes section 5, the same gate as the taste model's "Does your taste
  make money?" check (`trade_ideas/taste/taste_edge.py`).
- **Possible code layout:** `trade_ideas/patterns/` for data loaders, window features, similarity
  index and classifier; `trade_ideas/pages/edge/pattern_lab_page.py` for the page;
  `tests/test_patterns.py` for tests.

## Suggested milestones

1. Window numbers from existing Yahoo bars, plus similarity search on Pattern lab (no new data cost).
2. Start snapshotting live options chains for watched tickers, and add the options numbers.
3. Owner-labelling page and the gradient-boosting classifier.
4. Footprint and order-book numbers for one instrument, once a data source is chosen.
5. Wire the passing patterns into the ranking as evidence.
