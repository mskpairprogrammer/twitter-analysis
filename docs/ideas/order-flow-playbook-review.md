# Idea: test the order-flow playbook against my own trades

**Status:** parked: review when the Trade journal has 30 trades · **Raised:** 2026-12-14

**Source:** Chris Kremer's volume-profile / order-flow video, https://www.youtube.com/watch?v=6XK4yzgT9M0.
It closely matches how I traded NVDA on Friday 2026-12-11 (journal trade #1: sold 20 NVDA $125 puts
expiring that day at $1.04, bought back at $0.60).

## Why

The video's process has four steps:
1. **Environment:** the gamma regime.
2. **Location:** buy at a discount, below the value area, in the 0.705–0.886 Fibonacci pocket.
3. **Confirmation:** sellers absorbed, then failing a second time.
4. **Management:** stop just past the failure point, target the nearby swing high at 1.5–2R.

His edge came from **his own limits, found in his own data**:
- no trades after 90 minutes from the open;
- stop after two losses in a row;
- no trading on low-volume days.

The goal is to find my limits, not to copy his.

## Already in place

The Trade journal records gamma regime and levels, location, Fibonacci pocket, confirmation and notes.
It works out minutes after the open, the trade's number for the day and losses before it automatically.

"Does the pattern work?" splits win rate and average R by each of those, including time buckets
(pre-market / first 30 min / 30–90 min / after 90 min) and losses before (0 / 1 / 2+).
Once the Schwab connection is live, trades and gamma fill in automatically: see
[schwab-integration.md](schwab-integration.md).

## The review (at about 30 trades)

For each question, keep a rule only if my own results show it. Treat any split with fewer than about
20 trades as a hint.

| Question | Where to look |
|---|---|
| Is there a time cut-off for me, and is it 90 minutes? (Trade #1 worked at 96 minutes.) | "time:" rows |
| Do results get worse after 1 or 2 losses that day? | "losses before:" rows |
| Do double-failure entries beat single-failure entries? | "confirmation:" rows |
| Do discount entries and Fibonacci-pocket entries beat the rest? | "location:" and "fib pocket:" rows |
| Does negative gamma suit my trend trades, and positive gamma my fades? | "gamma:" rows |
| Which target is better: the nearby swing high, or the next higher-timeframe zone (trade #1 ran to $127.55)? | target 2 and how far each trade ran |

Write the rules I keep into the setup's checklist, and record the date and sample size each was based on.

## Not built yet (decide after the review)

- **Relative volume** at entry, filled in automatically from the price data (today's volume compared with
  its usual level for the time of day), for the low-volume-day rule.
- **Value area and Fibonacci levels worked out automatically**: VAL / POC / VAH from the prior session's
  volume profile, and the 0.705 / 0.886 levels of the latest swing. Location and Fibonacci pocket could
  then be pre-filled rather than judged by eye.
- **Size check for options:** given the exit level on the stock, estimate what the contracts would cost to
  buy back there, and cap the quantity so that exit costs no more than 1R. This matters most for puts sold
  the same day they expire, where losses speed up once price falls through the strike.
- **Rule alerts:** once rules are kept, warn on the Trade journal's Add form when an entry breaks one, for
  example after the time cut-off or after the loss limit.

## Open questions

- Is 30 trades enough, given the number of splits? It may need about 50 before the splits mean anything.
- Should paper trades from the Journal count, or only real Schwab trades?
