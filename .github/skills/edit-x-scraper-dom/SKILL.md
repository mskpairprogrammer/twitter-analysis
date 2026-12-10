---
name: edit-x-scraper-dom
description: Update X (Twitter) feed scraping, Playwright selectors, repost/reply/ad filtering, scroll stopping, or browser session handling in x_trade_scraper.py. Use when X changes its DOM markup, unwanted posts leak into bronze_tweets, or scroll/login behavior needs adjustment.
---

# Edit the X scraper and DOM parsing

`trade_ideas/x/x_trade_scraper.py` scrapes an authenticated X feed using a persistent Chrome profile (`x_browser_profile/`) and Playwright.

## Core invariants

1. **Virtualized DOM**: X removes off-screen tweets from the DOM as you scroll. Always read visible `article[data-testid="tweet"]` nodes in a single `evaluate_all` snapshot after every scroll step (never store element handles across scrolls).
2. **Stable selectors only**: rely on `data-testid` (`tweet`, `User-Name`, `tweetText`, `socialContext`, `*-follow`), `<time datetime>`, and `role="link"`—never obfuscated CSS class names.
3. **Filtering rules in `read_tweets()`**:
   - Exclude ads/promoted spans outside `User-Name`, `tweetText`, and quoted-tweet `[role="link"]` cards.
   - Read primary `tweetText` only (exclude quoted-tweet text inside `[role="link"]`).
   - When `skip_reposts=True`: skip reposts (`socialContext` matching `reposted`/`retweeted`) and non-followed cards with an inline `[data-testid$="-follow"]` button outside quoted cards.
   - When `skip_reply_parents=True`: skip a parent tweet immediately above a followed account's reply (`Replying to @...`) to a *different* user, while keeping self-threads and pinned posts.
4. **Feed tab & early stop**: on `x.com/home`, select `scraper.feed_tab` (default `"Following"`) and fail loudly if the tab is missing rather than scraping the wrong feed. Keep the 3-consecutive-seen early stop and `STAGNANT_SCROLL_LIMIT` guard.
5. **Browser & locking**:
   - Keep `profile_lock()` (`logs/scraper.lock`) so two runs never corrupt `x_browser_profile/`.
   - Keep installed Chrome (`channel = "chrome"`) for Google login compatibility, CDP `Browser.setPermission` denial for camera/microphone, and `Emulation.setUserAgentOverride` to mask `HeadlessChrome`.
   - Keep UTF-8 `reconfigure(encoding="utf-8", errors="replace")` on `stdout`/`stderr` so Unicode arrows/emojis never crash Windows `cp1252` runs.

## Verification

- Never scrape live X in automated tests. Add synthetic HTML fixtures to `tests/test_x_trade_scraper.py` and run:
  ```powershell
  .\.venv\Scripts\python.exe -m unittest tests.test_x_trade_scraper
  ```
- Confirm real-world DOM changes with a small manual run: `.\.venv\Scripts\python.exe -m trade_ideas.x.x_trade_scraper --max-posts 5 --no-headless`.
