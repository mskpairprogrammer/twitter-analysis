# Idea: Schwab read-only integration (gamma levels + trade import)

**Status:** built, waiting on Schwab API approval · **Raised:** 2026-12-13 · **Access requested:** 2026-12-13
("Trader API - Individual", review takes up to two business days)

## Why

The journal checklist (gamma regime, call wall, put wall, flip, location, confirmation) follows the
four-step volume-profile / order-flow process in Chris Kremer's video (YouTube 6XK4yzgT9M0), which matches
how the owner trades. Gamma levels normally need a paid service; Schwab's option chain gives them for free.
Trades are placed at Schwab, so importing the fills removes typing prices, times and sizes by hand.

**Read-only by design:** nothing here places, changes or cancels orders.

## What's built (uncommitted at time of writing)

- `trade_ideas/core/schwab_client.py`: OAuth sign-in by pasting the redirect address, automatic refresh of
  the 30-minute access token, a 7-day sign-in, and read-only GETs (option chains, account numbers,
  transactions). Tokens are stored in the git-ignored `schwab_tokens.json`.
- `trade_ideas/edge/gamma.py`: dealer gamma exposure per strike from open interest, giving call wall,
  put wall, flip (Black-Scholes sweep of ±15%) and regime. One snapshot per trading day goes to the
  `gamma_levels` table.
- `trade_ideas/edge/schwab_import.py`: fills are combined into orders. An opening order matches an entry
  typed within 15 minutes or creates a new one; a closing order closes the oldest matching open entry.
  Importing the same trades again changes nothing.
- Trade journal page: a 🔗 Schwab section with sign-in, Import trades, Refresh gamma levels and a table of
  today's levels. New entries get gamma filled in when those fields are left blank.
- Pipeline step `schwab`, which runs before the Market brief. The Market brief shows gamma in its data
  strip and its prompt.
- `[schwab]` in `config.toml`: symbols NVDA, SPY and QQQ, 80 strikes, 45 days, 7 import days.
- Tests: `tests/test_schwab.py` (14).

## To do once Schwab approves

1. On developer.schwab.com: **Dashboard → Apps → Create App**.
   - Add both products: Accounts and Trading Production, and Market Data Production.
   - Callback URL: `https://127.0.0.1`.
   - Wait for the app's status to show "Ready For Use".
2. Put the app key and secret in `.env` as `SCHWAB_APP_KEY` and `SCHWAB_APP_SECRET`, then restart the app.
3. Sign in at **Edge → Trade journal → 🔗 Schwab**.
4. **First live checks** (only fake data has been tested so far):
   - Do the Friday 2026-12-11 NVDA 125 put fills match manual trade #1 (sold ×20 at 1.04, exit 0.60)
     rather than create a duplicate?
   - Check the real transaction fields against what the import expects: `positionEffect`, `orderId`,
     `underlyingSymbol`, `expirationDate`.
   - Does the chain's `gamma` / `volatility` come back usable, or does every contract need re-pricing?
   - Compare the gamma levels with the Moomoo app or another public GEX chart. Walls should agree; the flip
     can differ.
5. Commit the work (the journal checklist and notes are uncommitted too).
6. **Book and flow stream** (branch `schwab-book-flow`, `trade_ideas/edge/book_flow.py`), only tested on fake
   messages so far. Run `python -m trade_ideas.edge.book_flow run ANT` during market hours and check:
   - Login works with the access token, and `/trader/v1/userPreference` has `streamerInfo`.
   - `LEVELONE_EQUITIES` field numbers: 8 is total volume and 35 the trade time in milliseconds.
   - `NASDAQ_BOOK` / `NYSE_BOOK` sizes are shares (not round lots), and how many levels come back.
   - `show ANT` afterwards: does the CVD move the way Bookmap's did, and does a known wall show up?
   - How many symbols one stream accepts before Schwab refuses (`max_symbols` is 40).

## Possible follow-ups

- Options that expire worthless have no closing fill at Schwab. Auto-close those at 0 after expiry.
- A reminder (toast or email) a day before the 7-day sign-in runs out.
- Intraday gamma refresh. Open interest only updates overnight, so this would only re-price for spot.
- Use the Schwab price history in place of the current price source, if it proves more reliable.
- Interactive Brokers: not used for a long time, so not planned.
