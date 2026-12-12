"""Read-only access to your YouTube account (liked videos, subscriptions) and channels' public feeds.

One-time setup (only you can do this; it is free):
  1. https://console.cloud.google.com : create a project, enable "YouTube Data API v3".
  2. APIs & Services > OAuth consent screen: External, add yourself as a test user.
  3. Credentials > Create credentials > OAuth client ID > Desktop app. Put its ID and secret in
     ``.env`` as ``YOUTUBE_CLIENT_ID`` and ``YOUTUBE_CLIENT_SECRET`` (or save the downloaded JSON as
     ``youtube_client_secret.json``, ``[youtube] client_secret_file``).
  4. YouTube for you > Sign in with Google (a browser window opens once). The token is kept in
     ``youtube_token.json``; it, ``.env`` and the JSON file are git-ignored.

The only scope asked for is ``youtube.readonly``: nothing is ever liked, posted or changed.
API quota: each page of 50 likes, subscriptions or video details costs 1 unit of the free 10,000 a
day. New uploads come from each channel's public RSS feed, which costs no quota.
"""

from __future__ import annotations

import json
import os
import re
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


class NotSignedIn(RuntimeError):
    """No usable YouTube sign-in: the setup steps in this module's docstring are needed."""


def client_secret_file() -> Path:
    return settings.resolve_path(settings.youtube()["client_secret_file"])


def token_file() -> Path:
    return settings.resolve_path(settings.youtube()["token_file"])


def client_config() -> dict[str, Any] | None:
    """The OAuth client from .env (YOUTUBE_CLIENT_ID / YOUTUBE_CLIENT_SECRET), if both are set."""
    client_id = os.getenv("YOUTUBE_CLIENT_ID", "").strip()
    secret = os.getenv("YOUTUBE_CLIENT_SECRET", "").strip()
    if not (client_id and secret):
        return None
    return {"installed": {
        "client_id": client_id, "client_secret": secret,
        "auth_uri": "https://accounts.google.com/o/oauth2/auth", "token_uri": "https://oauth2.googleapis.com/token",
        "redirect_uris": ["http://localhost"],
    }}


def has_client() -> bool:
    """An OAuth client is configured: in .env or as the JSON file."""
    return client_config() is not None or client_secret_file().exists()


def signed_in() -> bool:
    return token_file().exists()


def sign_in() -> None:
    """Run Google's sign-in in your browser once and keep the token (refreshes itself after that)."""
    from google_auth_oauthlib.flow import InstalledAppFlow

    config = client_config()
    secret = client_secret_file()
    if config is not None:
        flow = InstalledAppFlow.from_client_config(config, SCOPES)
    elif secret.exists():
        flow = InstalledAppFlow.from_client_secrets_file(str(secret), SCOPES)
    else:
        raise NotSignedIn("no OAuth client: set YOUTUBE_CLIENT_ID and YOUTUBE_CLIENT_SECRET in .env (see setup steps).")
    credentials = flow.run_local_server(port=0, open_browser=True, prompt="consent")
    token_file().write_text(credentials.to_json(), encoding="utf-8")


def sign_out() -> None:
    token_file().unlink(missing_ok=True)


def _credentials():
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials

    path = token_file()
    if not path.exists():
        raise NotSignedIn("not signed in to YouTube")
    credentials = Credentials.from_authorized_user_info(json.loads(path.read_text(encoding="utf-8")), SCOPES)
    if not credentials.valid:
        if not credentials.refresh_token:
            raise NotSignedIn("YouTube sign-in expired; sign in again")
        try:
            credentials.refresh(Request())
        except Exception as error:  # noqa: BLE001 - revoked or expired refresh token
            raise NotSignedIn(f"YouTube sign-in no longer works ({error}); sign in again") from error
        path.write_text(credentials.to_json(), encoding="utf-8")
    return credentials


def api_get(endpoint: str, params: dict[str, Any]) -> dict[str, Any]:
    """One authorized GET to the YouTube Data API."""
    credentials = _credentials()
    response = requests.get(f"{API}/{endpoint}", params=params, timeout=30,
                            headers={"Authorization": f"Bearer {credentials.token}"})
    if response.status_code == 401:
        raise NotSignedIn("YouTube rejected the sign-in; sign in again")
    if response.status_code >= 400:
        try:
            reason = response.json()["error"]["message"]
        except Exception:  # noqa: BLE001
            reason = response.text[:200]
        raise RuntimeError(f"YouTube API {endpoint}: {response.status_code} {reason}")
    return response.json()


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


def liked_videos(max_pages: int, get: Callable[[str, dict[str, Any]], dict[str, Any]] = api_get
                 ) -> Iterator[list[dict[str, Any]]]:
    """Pages of your liked videos, newest like first."""
    for items in _pages("videos", {"myRating": "like", "part": "snippet,contentDetails", "maxResults": 50},
                        max_pages, get):
        yield [video_row(item) for item in items if item.get("id")]


def subscriptions(max_pages: int = 40, get: Callable[[str, dict[str, Any]], dict[str, Any]] = api_get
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


def video_details(ids: list[str], get: Callable[[str, dict[str, Any]], dict[str, Any]] = api_get
                  ) -> list[dict[str, Any]]:
    """Full rows (duration, tags, category) for videos, 50 per quota unit."""
    rows = []
    for start in range(0, len(ids), 50):
        payload = get("videos", {"id": ",".join(ids[start:start + 50]), "part": "snippet,contentDetails",
                                 "maxResults": 50})
        rows += [video_row(item) for item in payload.get("items") or [] if item.get("id")]
    return rows


def channel_feed(channel: str, fetch: Callable[[str], str] | None = None) -> list[dict[str, Any]]:
    """A channel's latest uploads (about 15) from its public RSS feed: no sign-in, no quota."""
    if fetch is None:
        def fetch(url: str) -> str:
            response = requests.get(url, timeout=20, headers={"User-Agent": "Mozilla/5.0"})
            response.raise_for_status()
            return response.text
    root = ET.fromstring(fetch(FEED.format(channel=channel)))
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
