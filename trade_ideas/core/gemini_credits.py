"""Gemini prepaid credits: a link to the balance, and a warning once Google refuses calls because they ran out.

Google offers no way for an app to read a Gemini API prepaid balance: it is shown only on AI Studio's billing
page. What the app can see is the refusal: when the credits are used up, every Gemini call fails with
``402 RESOURCE_EXHAUSTED ... Your prepayment credits are depleted``. The pipeline and Refresh all report each
step here (``note``); a refused step saves when it happened (in the git-ignored local database), and the next
Gemini step that succeeds clears it. The Market brief shows the link, and the warning while it is set.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from trade_ideas.core import local_prefs
from trade_ideas.core import medallion

BILLING_URL = "https://aistudio.google.com/billing"
KEY = "gemini_credits_out"
# Steps that call Gemini when they run: the pipeline's, then Refresh all's.
GEMINI_STEPS = {"gemini", "brief", "digest", "taste_rerank", "yt_rerank", "consolidate"}


def is_out_of_credits(message: object) -> bool:
    """Whether an error is Google refusing a call because the prepaid credits are used up."""
    text = str(message or "").lower()
    return "prepayment credits are depleted" in text or ("402" in text and "resource_exhausted" in text)


def note(path: Path, step: str, status: str, detail: object = "") -> None:
    """Record one finished step: a refusal for lack of credits sets the warning, a Gemini step that worked clears it."""
    if not Path(path).exists():  # never create a database just to note a step
        return
    try:
        if status == "error" and is_out_of_credits(detail):
            local_prefs.put(path, KEY, json.dumps({"at": medallion.utc_now(), "step": step}))
        elif status == "ok" and step in GEMINI_STEPS and local_prefs.get(path, KEY):
            local_prefs.put(path, KEY, "")
    except Exception:  # noqa: BLE001 - a warning line must never fail a pipeline step
        pass


def out_of_credits(path: Path) -> dict[str, Any] | None:
    """``{"at": <UTC time>, "step": <step name>}`` while Google is refusing calls for lack of credits, else None."""
    raw = local_prefs.get(path, KEY)
    if not raw:
        return None
    try:
        found = json.loads(raw)
    except ValueError:
        return None
    return found if isinstance(found, dict) and found.get("at") else None
