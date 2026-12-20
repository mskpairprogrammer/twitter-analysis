"""Read-only access to your YouTube account (liked videos, subscriptions) and channels' public feeds.

One-time setup (only you can do this; it is free):
  1. https://console.cloud.google.com : create a project, enable "YouTube Data API v3".
  2. APIs & Services > OAuth consent screen: External, add yourself as a test user.
  3. Credentials > Create credentials > OAuth client ID > Desktop app. Put its ID and secret in
     ``.env`` as ``YOUTUBE_CLIENT_ID`` and ``YOUTUBE_CLIENT_SECRET`` (or save the downloaded JSON as
     ``youtube_client_secret.json``, ``[youtube] client_secret_file``).
  4. YouTube for you > Sign in with Google (a browser window opens once per account; sign in again to
     add another account). Tokens are kept in ``youtube_tokens/``; it, ``.env`` and the JSON file are
     git-ignored.

The only scope asked for is ``youtube.readonly``: nothing is ever liked, posted or changed.
API quota: each page of 50 likes, subscriptions or video details costs 1 unit of the free 10,000 a
day. New uploads come from each channel's public RSS feed, which costs no quota.
"""

from __future__ import annotations

import json
import os
import re
import threading
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Callable, Iterator

import requests

from trade_ideas.core import settings

SCOPES = ["https://www.googleapis.com/auth/youtube.readonly"]
API = "https://www.googleapis.com/youtube/v3"
FEED = "https://www.youtube.com/feeds/videos.xml?channel_id={channel}"
_ATOM = {"a": "http://www.w3.org/2005/Atom", "yt": "http://www.youtube.com/xml/schemas/2015",
         "media": "http://search.yahoo.com/mrss/"}


class AlreadySignedIn(ValueError):
    """The account picked in the Google window is one that is already signed in."""


class NotSignedIn(RuntimeError):
    """No usable YouTube sign-in: the setup steps in this module's docstring are needed."""


def client_secret_file() -> Path:
    return settings.resolve_path(settings.youtube()["client_secret_file"])


def token_dir() -> Path:
    """One sign-in token per YouTube account, named after the account's channel."""
    return settings.resolve_path(settings.youtube()["token_dir"])


def clients() -> list[int]:
    """Numbers of the OAuth clients in .env: 1 is YOUTUBE_CLIENT_ID / _SECRET, 2 is YOUTUBE_CLIENT_ID_2 / _SECRET_2, ..."""
    return [n for n in range(1, 10) if client_config(n) is not None]


def client_config(number: int = 1) -> dict[str, Any] | None:
    """OAuth client `number` from .env, if both its ID and secret are set.

    Several clients (e.g. one Google Cloud project per Google account) are allowed; each sign-in
    token remembers its own client, so refreshing needs nothing from here."""
    suffix = "" if number == 1 else f"_{number}"
    client_id = os.getenv(f"YOUTUBE_CLIENT_ID{suffix}", "").strip()
    secret = os.getenv(f"YOUTUBE_CLIENT_SECRET{suffix}", "").strip()
    if not (client_id and secret):
        return None
    return {"installed": {
        "client_id": client_id, "client_secret": secret,
        "auth_uri": "https://accounts.google.com/o/oauth2/auth", "token_uri": "https://oauth2.googleapis.com/token",
        "redirect_uris": ["http://localhost"],
    }}


def has_client() -> bool:
    """An OAuth client is configured: in .env or as the JSON file."""
    return bool(clients()) or client_secret_file().exists()


def accounts() -> list[str]:
    """Names of the signed-in YouTube accounts."""
    folder = token_dir()
    return sorted(p.stem for p in folder.glob("*.json")) if folder.is_dir() else []


def signed_in() -> bool:
    return bool(accounts())


def _token_path(account: str) -> Path:
    return token_dir() / f"{account}.json"


def _my_channel(token: str) -> tuple[str, str]:
    """(channel id, title) of the signed-in account, or ("", "") if it has no channel."""
    try:
        response = requests.get(f"{API}/channels", params={"mine": "true", "part": "snippet"}, timeout=30,
                                headers={"Authorization": f"Bearer {token}"})
        items = response.json().get("items") or [] if response.ok else []
    except (requests.RequestException, ValueError):
        items = []
    return (items[0].get("id", ""), (items[0].get("snippet") or {}).get("title", "")) if items else ("", "")


def _account_name(title: str, taken: list[str]) -> str:
    """The account's channel name, made safe as a file name and unique among the signed-in accounts."""
    name = re.sub(r"[^A-Za-z0-9_-]+", "_", title).strip("_")[:40] or "account"
    base, number = name, 2
    while name in taken:
        name, number = f"{base}_{number}", number + 1
    return name


def sign_in(client: int = 1) -> str:
    """Sign in to one YouTube account in your browser (you pick which) with OAuth client `client`.

    Each account gets its own token, which refreshes itself; sign in again to add another account, or to
    replace a lapsed token (same channel name: the new token takes the old one's place). Returns the account's name."""
    from google_auth_oauthlib.flow import InstalledAppFlow

    config = client_config(client)
    secret = client_secret_file()
    if config is not None:
        flow = InstalledAppFlow.from_client_config(config, SCOPES)
    elif secret.exists():
        flow = InstalledAppFlow.from_client_secrets_file(str(secret), SCOPES)
    else:
        raise NotSignedIn("no OAuth client: set YOUTUBE_CLIENT_ID and YOUTUBE_CLIENT_SECRET in .env (see setup steps).")
    credentials = flow.run_local_server(port=0, open_browser=True, prompt="select_account consent")
    channel, title = _my_channel(credentials.token)
    lapsed = []  # accounts whose token no longer works (expired, revoked, or its OAuth client deleted)
    for existing in accounts():
        try:
            same = channel and _my_channel(_credentials(existing).token)[0] == channel
        except NotSignedIn:
            same = False
            lapsed.append(existing)
        if same:
            raise AlreadySignedIn(f"that is the account already added as {existing}: in the Google window, "
                                  "choose (or add) the other account")
    # Signing in again to a lapsed account keeps its name, so its stored likes stay with it (no "Msk_2").
    name = _account_name(title, [a for a in accounts() if a not in lapsed])
    token_dir().mkdir(parents=True, exist_ok=True)
    _token_path(name).write_text(credentials.to_json(), encoding="utf-8")
    return name


def sign_out(account: str) -> None:
    _token_path(account).unlink(missing_ok=True)


def _credentials(account: str):
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials

    path = _token_path(account)
    if not path.exists():
        raise NotSignedIn(f"not signed in to YouTube account {account}")
    credentials = Credentials.from_authorized_user_info(json.loads(path.read_text(encoding="utf-8")), SCOPES)
    if not credentials.valid:
        if not credentials.refresh_token:
            raise NotSignedIn(f"YouTube sign-in for {account} expired; sign in again")
        from google.auth.exceptions import TransportError

        try:
            _retrying(lambda: credentials.refresh(Request()), transient=(TransportError,))
        except TransportError:
            raise  # the network dropped, the sign-in is fine
        except Exception as error:  # noqa: BLE001 - revoked or expired refresh token
            raise NotSignedIn(f"YouTube sign-in for {account} no longer works ({error}); sign in again") from error
        path.write_text(credentials.to_json(), encoding="utf-8")
    return credentials


_RETRY_STATUS = {500, 502, 503, 504}
API_TRIES = 4


class _ServerBusy(Exception):
    """A 5xx from YouTube: worth another try."""


def _retrying(call: Callable[[], Any], *, tries: int | None = None, transient: tuple[type[BaseException], ...] = (),
              pause: Callable[[float], None] | None = None) -> Any:
    """Run `call`, retrying dropped connections (antivirus or Wi-Fi resetting HTTPS), timeouts and 5xx answers
    with a growing pause: one blip must not fail a whole sync."""
    import time

    tries = tries or API_TRIES
    errors = (requests.ConnectionError, requests.Timeout, _ServerBusy, *transient)
    for attempt in range(tries):
        try:
            return call()
        except errors:
            if attempt == tries - 1:
                raise
            (pause or time.sleep)(2.0 * (attempt + 1))
    raise AssertionError("unreachable")  # pragma: no cover


def api_get(endpoint: str, params: dict[str, Any], *, account: str) -> dict[str, Any]:
    """One authorized GET to the YouTube Data API as one of your accounts."""
    credentials = _credentials(account)

    def once() -> requests.Response:
        answer = requests.get(f"{API}/{endpoint}", params=params, timeout=30,
                              headers={"Authorization": f"Bearer {credentials.token}"})
        if answer.status_code in _RETRY_STATUS:
            raise _ServerBusy(f"YouTube API {endpoint}: {answer.status_code}")
        return answer

    try:
        response = _retrying(once)
    except _ServerBusy as error:
        raise RuntimeError(str(error)) from None
    if response.status_code == 401:
        raise NotSignedIn(f"YouTube rejected the sign-in for {account}; sign in again")
    if response.status_code >= 400:
        try:
            reason = response.json()["error"]["message"]
        except Exception:  # noqa: BLE001
            reason = response.text[:200]
        raise RuntimeError(f"YouTube API {endpoint}: {response.status_code} {reason}")
    return response.json()


def getter(account: str) -> Callable[[str, dict[str, Any]], dict[str, Any]]:
    """api_get bound to one account."""
    return lambda endpoint, params: api_get(endpoint, params, account=account)


def _pages(endpoint: str, params: dict[str, Any], max_pages: int,
           get: Callable[[str, dict[str, Any]], dict[str, Any]]) -> Iterator[list[dict[str, Any]]]:
    token = None
    for _ in range(max_pages):
        payload = get(endpoint, {**params, **({"pageToken": token} if token else {})})
        yield payload.get("items") or []
        token = payload.get("nextPageToken")
        if not token:
            return


def parse_duration(value: str | None) -> int | None:
    """ISO 8601 duration ("PT1H2M3S") in seconds."""
    match = re.fullmatch(r"P(?:(\d+)D)?T?(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?", value or "")
    if not match or not value:
        return None
    days, hours, minutes, seconds = (int(part or 0) for part in match.groups())
    return ((days * 24 + hours) * 60 + minutes) * 60 + seconds


def video_row(item: dict[str, Any]) -> dict[str, Any]:
    """A videos.list item as a yt_videos row."""
    snippet = item.get("snippet") or {}
    thumbs = snippet.get("thumbnails") or {}
    thumb = next((thumbs[k]["url"] for k in ("high", "medium", "default") if k in thumbs), None)
    return {
        "video_id": item["id"], "channel_id": snippet.get("channelId"), "channel_title": snippet.get("channelTitle") or "",
        "title": snippet.get("title") or "", "description": snippet.get("description") or "",
        "published_at": snippet.get("publishedAt"),
        "duration_s": parse_duration((item.get("contentDetails") or {}).get("duration")),
        "category_id": snippet.get("categoryId"), "tags": json.dumps(snippet.get("tags") or []),
        "thumbnail": thumb, "live": snippet.get("liveBroadcastContent") or "none",
    }


def liked_videos(max_pages: int, get: Callable[[str, dict[str, Any]], dict[str, Any]]
                 ) -> Iterator[list[dict[str, Any]]]:
    """Pages of your liked videos, newest like first."""
    for items in _pages("videos", {"myRating": "like", "part": "snippet,contentDetails", "maxResults": 50},
                        max_pages, get):
        yield [video_row(item) for item in items if item.get("id")]


def subscriptions(get: Callable[[str, dict[str, Any]], dict[str, Any]], max_pages: int = 40
                  ) -> list[tuple[str, str]]:
    """(channel id, title) of every channel you subscribe to."""
    out = []
    for items in _pages("subscriptions", {"mine": "true", "part": "snippet", "maxResults": 50}, max_pages, get):
        for item in items:
            snippet = item.get("snippet") or {}
            channel = (snippet.get("resourceId") or {}).get("channelId")
            if channel:
                out.append((channel, snippet.get("title") or ""))
    return out


def video_details(ids: list[str], get: Callable[[str, dict[str, Any]], dict[str, Any]]
                  ) -> list[dict[str, Any]]:
    """Full rows (duration, tags, category) for videos, 50 per quota unit."""
    rows = []
    for start in range(0, len(ids), 50):
        payload = get("videos", {"id": ",".join(ids[start:start + 50]), "part": "snippet,contentDetails",
                                 "maxResults": 50})
        rows += [video_row(item) for item in payload.get("items") or [] if item.get("id")]
    return rows


_FEEDS_LOCAL = threading.local()  # feeds are fetched from several threads; a Session isn't thread-safe
_FEEDS_SESSIONS: list[requests.Session] = []
_FEEDS_LOCK = threading.Lock()


def _feeds_session() -> requests.Session:
    """This thread's kept-alive connection for hundreds of feeds, not a new handshake each."""
    session = getattr(_FEEDS_LOCAL, "session", None)
    if session is None:
        session = _FEEDS_LOCAL.session = requests.Session()
        session.headers["User-Agent"] = "Mozilla/5.0"
        with _FEEDS_LOCK:
            _FEEDS_SESSIONS.append(session)
    return session


def close_feed_sessions() -> None:
    """Close all thread-local RSS feed sessions after a crawl pool finishes."""
    with _FEEDS_LOCK:
        sessions = list(_FEEDS_SESSIONS)
        _FEEDS_SESSIONS.clear()
    for session in sessions:
        try:
            session.close()
        except Exception:  # noqa: BLE001
            pass
    if hasattr(_FEEDS_LOCAL, "session"):
        delattr(_FEEDS_LOCAL, "session")


def _feed_text(url: str, *, tries: int = 3, pause: Callable[[float], None] | None = None) -> str:
    """GET a feed, retrying dropped connections (antivirus or YouTube cutting rapid HTTPS requests)."""
    import time

    for attempt in range(tries):
        try:
            response = _feeds_session().get(url, timeout=20)
            response.raise_for_status()
            return response.text
        except (requests.ConnectionError, requests.Timeout):
            if attempt == tries - 1:
                raise
            (pause or time.sleep)(2.0 * (attempt + 1))
    raise AssertionError("unreachable")  # pragma: no cover


def channel_feed(channel: str, fetch: Callable[[str], str] | None = None) -> list[dict[str, Any]]:
    """A channel's latest uploads (about 15) from its public RSS feed: no sign-in, no quota."""
    root = ET.fromstring((fetch or _feed_text)(FEED.format(channel=channel)))
    out = []
    for entry in root.findall("a:entry", _ATOM):
        video = entry.findtext("yt:videoId", namespaces=_ATOM)
        if not video:
            continue
        out.append({
            "video_id": video, "channel_id": entry.findtext("yt:channelId", namespaces=_ATOM) or channel,
            "title": entry.findtext("a:title", namespaces=_ATOM) or "",
            "published_at": entry.findtext("a:published", namespaces=_ATOM),
        })
    return out
