# Idea: approve the Stocktwits sign-in from a phone

**Status:** parked (not started) · **Raised:** 2026-12-10

## Problem

When the Stocktwits token can't refresh, every pipeline run fails at `st_sync` with
"Stocktwits sign-in expired" until someone signs in again at the laptop. The automatic
renewal that exists today needs a saved Google session in `stocktwits_browser_profile/`.
That's a Google sign-in cookie, not a password, but the owner prefers not to keep any Google
session on the laptop.

**Goal:** approve the sign-in on a phone, with no password and no Google session stored on the
laptop. The laptop keeps running the app and the pipeline.

## How sign-in works today

- `trade_ideas/stocktwits/stocktwits_client.py` runs an OAuth authorization-code flow (with
  PKCE, through the MCP SDK's `OAuthClientProvider`).
- The redirect URI is `http://127.0.0.1:{callback_port}/callback` (`callback_port = 8765` in
  `[stocktwits]`), so it only resolves on the laptop. `_Loopback` is a one-shot local listener
  that receives the code.
- There are three login modes: `UNATTENDED` (saved browser if allowed, else raise), `TAB`
  (default browser plus loopback) and `SAVED_BROWSER` (visible Chrome on the saved profile).
- `LOGIN_TIMEOUT_S = 300`: an interactive flow waits up to 5 minutes for the code.
- The only thing kept is the token file `stocktwits_oauth.json` (git-ignored, revocable).

## Option A: QR code plus paste-back, at the laptop (recommended first step)

1. Connection page: a **Sign in from phone** button starts the flow in a new `PHONE` login mode
   and shows the authorize URL as a QR code, with the URL as text underneath.
2. The person scans it, signs in on the phone and taps **Authorize**.
3. The phone is redirected to `http://127.0.0.1:8765/callback?code=…&state=…`, which fails to
   load there ("can't reach this page"), but the address bar holds the code.
4. The person copies that URL into a text box on the Connection page. The app parses `code`,
   `state` (and `iss` if present) and hands them to the waiting `callback()`; the SDK exchanges
   the code using the PKCE verifier it holds in memory.

**Why it's safe:** the code is single-use, expires within minutes, and is useless without the
PKCE verifier that never leaves the laptop. Nothing new is stored.

**Implementation notes**
- Add a `PHONE` mode next to `TAB`. Its `redirect()` doesn't open a browser or a listener: it
  publishes the URL, for example through a small module-level slot or a file under `logs/` that
  the Streamlit page reads.
- Its `callback()` waits on a thread-safe queue (or polls a file) for the pasted URL, up to
  `LOGIN_TIMEOUT_S`.
- Streamlit reruns the page script, so the flow must run in a background thread or process that
  outlives a rerun. `stocktwits_analysis` already starts detached workers and could serve as a
  model.
- Accept either the full pasted URL or just the code. Reject a `state` that doesn't match, and
  show a clear message on timeout.
- QR rendering: the `qrcode` package (add it to `requirements.txt`), or a pure-Python SVG
  generator, to avoid adding a dependency.
- Keep `TAB` working: it is still the easiest path at the laptop's own browser.

**Tests**
- Paste parsing: full URL, bare code, `error=` URL, wrong `state`.
- `PHONE`-mode provider: a stub pastes a URL and the provider returns the code.
- Connection page `AppTest`: the button shows a QR code and the text box; a pasted URL completes
  the flow (with the token exchange stubbed).

## Option B: approve from anywhere (builds on A)

- **Notify:** when `st_sync` hits "sign-in expired", email the authorize link with the existing
  alerts SMTP path (`trade_ideas/combined/alerts.py`, settings `SMTP_HOST` / `SMTP_PORT` /
  `SMTP_USER` / `ALERT_EMAIL_TO` in `.env`). It could also appear in the Windows toast.
- **Paste back remotely:** the phone needs to reach the app on the laptop. Use Tailscale on both
  devices, so the app is reachable only from the owner's own devices and is never exposed to the
  internet. Note that Streamlit binds to localhost by default (`.streamlit/config.toml`), so this
  needs `server.address` set to the Tailscale interface, and the app has no login apart from the
  Admin password.
- **Long wait:** the pending flow must survive for hours, not 5 minutes. Either keep a detached
  worker holding the provider (and so the PKCE verifier), or persist the verifier and `state`
  (sensitive: store them next to `stocktwits_oauth.json`, git-ignored, and delete them after use)
  so a later process can finish the exchange.
- **Pipeline:** while a phone sign-in is pending, `st_sync` should report "waiting for your
  approval" and not raise the same error every run.

## Rejected alternatives

- **Record and replay the login (for example Playwright codegen):** Google blocks sign-ins in
  browsers launched by automation, and replaying a password or a 2-step code means storing it.
  `stocktwits_browser.py` already replays the click-only pages.
- **A non-loopback redirect URI (the laptop's LAN IP):** the authorization server may reject
  plain-`http` redirects that aren't loopback, and it exposes a listener on the network.
  Not checked.
- **Saved-browser profile (Option C, already built):** fully automatic, but keeps a Google
  sign-in cookie on the laptop. Turned down by the owner for now.

## Open questions

- How long does a Stocktwits refresh token last without use? That decides whether A alone is
  enough.
- Does Stocktwits' authorize page work in a phone's in-app browser (for example after tapping a
  link in Gmail), or only in the system browser?
