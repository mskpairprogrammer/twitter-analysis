"""Schwab Trader API: sign-in, token refresh and read-only requests (option chains, price history, trades).

Nothing here places or changes orders. One-time setup:

1. Create an app at https://developer.schwab.com (both "Accounts and Trading Production" and "Market Data
   Production"), with the callback URL `https://127.0.0.1` (or whatever you put in SCHWAB_CALLBACK_URL).
2. Put its key and secret in `.env` as SCHWAB_APP_KEY / SCHWAB_APP_SECRET.
3. Edge > Journal > Real trades > Schwab > Sign in: Schwab's page opens, you log in and approve, and the browser
   then lands on an address that won't load (https://127.0.0.1/?code=...). Paste that address back.

Schwab's access token lasts 30 minutes and is refreshed automatically; the refresh token lasts 7 days, after
which you sign in again (the page says when). Tokens live in the git-ignored `[schwab] token_file`.
"""

from __future__ import annotations

import base64
import json
import os
import time
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, urlencode, urlparse

import requests

from trade_ideas.core import settings

AUTH_URL = "https://api.schwabapi.com/v1/oauth/authorize"
TOKEN_URL = "https://api.schwabapi.com/v1/oauth/token"
API = "https://api.schwabapi.com"
REFRESH_LIFETIME_S = 7 * 24 * 3600  # Schwab refresh tokens expire after 7 days
TIMEOUT_S = 20


class SchwabError(RuntimeError):
    """A Schwab request failed."""


class NotSignedIn(SchwabError):
    """No usable sign-in: set the app key/secret, or sign in again (the 7-day refresh token expired)."""


def _env(name: str) -> str:
    return os.getenv(name, "").strip()


def configured() -> bool:
    return bool(_env("SCHWAB_APP_KEY") and _env("SCHWAB_APP_SECRET"))


def callback_url() -> str:
    return _env("SCHWAB_CALLBACK_URL") or "https://127.0.0.1"


def token_path() -> Path:
    return settings.resolve_path(settings.schwab()["token_file"])


def _load() -> dict[str, Any]:
    try:
        return json.loads(token_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _save(tokens: dict[str, Any]) -> None:
    path = token_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(tokens, indent=2), encoding="utf-8")
    temporary.replace(path)


def sign_in_url() -> str:
    """The Schwab page to open in a browser for the one-time sign-in."""
    if not configured():
        raise NotSignedIn("Set SCHWAB_APP_KEY and SCHWAB_APP_SECRET in .env first (see developer.schwab.com)")
    return f"{AUTH_URL}?{urlencode({'client_id': _env('SCHWAB_APP_KEY'), 'redirect_uri': callback_url()})}"


def _basic() -> str:
    raw = f"{_env('SCHWAB_APP_KEY')}:{_env('SCHWAB_APP_SECRET')}".encode()
    return "Basic " + base64.b64encode(raw).decode()


def _token_request(data: dict[str, str], *, post=requests.post) -> dict[str, Any]:
    response = post(TOKEN_URL, data=data, timeout=TIMEOUT_S,
                    headers={"Authorization": _basic(), "Content-Type": "application/x-www-form-urlencoded"})
    if response.status_code != 200:
        raise NotSignedIn(f"Schwab sign-in failed ({response.status_code}): {response.text[:200]}")
    return response.json()


def finish_sign_in(redirected: str, *, post=requests.post, now: float | None = None) -> None:
    """Exchange the code in the address the browser landed on (https://127.0.0.1/?code=...) for tokens."""
    query = parse_qs(urlparse(redirected.strip()).query)
    code = (query.get("code") or [""])[0]
    if not code:
        raise NotSignedIn("That address has no ?code=...; copy the whole address after approving on Schwab")
    moment = time.time() if now is None else now
    tokens = _token_request({"grant_type": "authorization_code", "code": code, "redirect_uri": callback_url()},
                            post=post)
    _save({**tokens, "obtained_at": moment, "refresh_obtained_at": moment})


def status(*, now: float | None = None) -> dict[str, Any]:
    """configured, signed_in, and days_left on the 7-day sign-in."""
    tokens = _load()
    moment = time.time() if now is None else now
    left = REFRESH_LIFETIME_S - (moment - float(tokens.get("refresh_obtained_at", 0)))
    return {"configured": configured(), "signed_in": bool(tokens.get("refresh_token")) and left > 0,
            "days_left": round(max(left, 0) / 86400, 1) if tokens else None}


def access_token(*, post=requests.post, now: float | None = None) -> str:
    """A valid access token, refreshing it when it's within a minute of its 30-minute expiry."""
    if not configured():
        raise NotSignedIn("Schwab isn't set up: add SCHWAB_APP_KEY and SCHWAB_APP_SECRET to .env")
    tokens = _load()
    moment = time.time() if now is None else now
    if not tokens.get("refresh_token") or moment - float(tokens.get("refresh_obtained_at", 0)) > REFRESH_LIFETIME_S:
        raise NotSignedIn("Schwab sign-in expired (it lasts 7 days): sign in again on Edge > Journal (Real trades)")
    if moment < float(tokens.get("obtained_at", 0)) + float(tokens.get("expires_in", 1800)) - 60:
        return str(tokens["access_token"])
    fresh = _token_request({"grant_type": "refresh_token", "refresh_token": tokens["refresh_token"]}, post=post)
    tokens.update(fresh, obtained_at=moment)  # the refresh token's 7-day clock keeps running from sign-in
    _save(tokens)
    return str(tokens["access_token"])


def get(path: str, params: dict[str, Any] | None = None, *, session=requests) -> Any:
    """GET an API path (e.g. /marketdata/v1/chains) with a fresh token; raises SchwabError on failure."""
    response = session.get(API + path, params=params or {}, timeout=TIMEOUT_S,
                           headers={"Authorization": f"Bearer {access_token()}", "Accept": "application/json"})
    if response.status_code == 401:
        raise NotSignedIn("Schwab rejected the sign-in: sign in again on Edge > Journal (Real trades)")
    if response.status_code != 200:
        raise SchwabError(f"Schwab {path} failed ({response.status_code}): {response.text[:200]}")
    return response.json()


# ------------------------------------------------------------------ endpoints used by the app


def option_chain(symbol: str, *, strike_count: int, days: int) -> dict[str, Any]:
    from datetime import date, timedelta

    today = date.today()
    return get("/marketdata/v1/chains", {
        "symbol": symbol.upper(), "contractType": "ALL", "strikeCount": int(strike_count),
        "includeUnderlyingQuote": "true", "fromDate": today.isoformat(),
        "toDate": (today + timedelta(days=int(days))).isoformat(),
    })


def account_hashes() -> list[str]:
    """Schwab wants an encrypted account id ("hashValue") in account URLs, not the account number."""
    return [a["hashValue"] for a in get("/trader/v1/accounts/accountNumbers") or [] if a.get("hashValue")]


def transactions(account_hash: str, start: str, end: str) -> list[dict[str, Any]]:
    """Trade transactions (fills) between two ISO timestamps, e.g. 2026-12-01T00:00:00.000Z."""
    found = get(f"/trader/v1/accounts/{quote(account_hash)}/transactions",
                {"startDate": start, "endDate": end, "types": "TRADE"})
    return found if isinstance(found, list) else []
