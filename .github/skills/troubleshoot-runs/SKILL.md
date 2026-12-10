---
name: troubleshoot-runs
description: Diagnose failed, stuck or empty scraper runs and Stocktwits sync problems. Use when a run says the X session expired, the Admin page claims a run is active, a scheduled task did nothing, few posts are captured, or Stocktwits says it is not connected or stops early.
---

# Troubleshoot runs and syncs

Start with the evidence, then match the symptom.

## Where to look

- `logs\scrape.log`: scheduled and windowless runs. `logs\adhoc_<timestamp>.log`: runs started from the Admin page. `logs\dashboard.log`: Streamlit.
- Run history: `SELECT * FROM runs ORDER BY run_id DESC LIMIT 10;` and for Stocktwits `SELECT * FROM st_syncs ORDER BY sync_id DESC LIMIT 10;` in `seen_tweets.db` (read-only; the dashboard Runs tab shows the same).
- Active configuration: `python -m trade_ideas.core.settings` (or `python -m trade_ideas.core.settings scraper`).

## Symptoms

| Symptom | Cause and fix |
|---|---|
| "X session has expired" | Saved login is stale. Run `python -m trade_ideas.x.x_trade_scraper --login` and sign in by hand. Never script credentials. |
| Google blocks sign-in ("browser not secure") | Use installed Chrome (`channel = "chrome"`), not bundled Chromium. |
| Admin says a run is active but nothing runs | Stale lock at `logs\adhoc.lock` or `logs\scraper.lock`. Use **Stop run**; locks clear after `adhoc.stale_run_minutes` (90) or when the process is gone. |
| "Could not find the 'Following' tab" | Login session is bad, or `scraper.feed_tab` does not match X's tab name. Re-login, set it to `"Following"` / `"For you"`, or `""` to scrape whatever tab is showing. |
| Few new posts per run | Feed is not chronological. Use a List or the Following tab so the 3-consecutive-seen early stop works. |
| Run fails with a missing key message | Add the named key (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`) to `.env`, or pick another `--provider`. |
| Posts missing tips after an AI outage | Transient failures are not marked seen; the next run retries them. Per-post failures (refusals, malformed output) are skipped on purpose. |
| Scheduled task never ran | The task runs only while the user is logged on. Check `Get-ScheduledTaskInfo -TaskName XTradeScraper` (`LastTaskResult`) or the Admin Schedule tab. |
| Stocktwits "not connected" or sign-in expired | Connection page, or `python -m trade_ideas.stocktwits.stocktwits_client login`; `python -m trade_ideas.stocktwits.stocktwits_client status` to verify. |
| Stocktwits sync stops early | Normal: rate limit and `time_budget_s`. Use **Load older** for history and sync more often. |
| "A Stocktwits sync is already running" | Another sync holds the lock, or a crashed one is stale; stale rows are marked as errors after about 15 minutes. |

## Rules

- Do not delete `x_browser_profile/` or `stocktwits_oauth.json` unless the user asks; they hold the logged-in sessions.
- Do not purge or edit the database to "fix" a run; use the Admin page reset (it backs up first).
- Confirm the fix with a short run, for example `python -m trade_ideas.x.x_trade_scraper --max-posts 5 --headless`.
