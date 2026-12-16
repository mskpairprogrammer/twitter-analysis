"""Shared Stage-2 Gemini rerank pieces, used by YouTube for you (`yt_rerank`) and For you (`taste_rerank`).

Each page narrows its candidates locally (Stage 1), sends the best of them to Gemini in ONE structured call
(Stage 2) and caches the scores, so loading a page never waits on Gemini. This module holds what both use:
the response schema, the Gemini call, the 0-1 score and the blend into the Stage-1 score.
"""

from __future__ import annotations

from typing import Callable

from pydantic import BaseModel, Field

# The page score is mostly Gemini's once a candidate is scored; a "keep: false" verdict caps it here.
LLM_WEIGHT = 0.75
DEMOTED_CAP = 0.35
TRIES = 3  # attempts when Gemini is busy or rate-limited
RETRY_PAUSE_S = 10


class RerankItem(BaseModel):
    index: int
    score: int = Field(ge=0, le=100)
    keep: bool = True
    reason: str
    flags: list[str] = Field(default_factory=list)


class RerankResponse(BaseModel):
    items: list[RerankItem] = Field(default_factory=list)


Ask = Callable[[str, str], RerankResponse]


def ask_gemini(model: str, prompt: str, *, system_prompt: str) -> RerankResponse:
    """One structured Gemini call (JSON matching `RerankResponse`)."""
    from google import genai
    from google.genai import types

    import time

    from google.genai import errors

    client = genai.Client(http_options=types.HttpOptions(timeout=180_000))
    for attempt in range(TRIES):
        try:
            response = client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    response_mime_type="application/json",
                    response_schema=RerankResponse,
                    temperature=0.1,
                ),
            )
            break
        except errors.APIError as error:
            # Busy (503 "high demand", other 5xx) or rate-limited (429): usually fine a little later.
            busy = isinstance(error, errors.ServerError) or getattr(error, "code", None) == 429
            if not busy or attempt == TRIES - 1:
                raise
            time.sleep(RETRY_PAUSE_S * (attempt + 1))
    if not response.text:
        raise RuntimeError(f"gemini:{model}: returned no rerank scores")
    return RerankResponse.model_validate_json(response.text)


def by_index(response: RerankResponse, count: int) -> dict[int, RerankItem]:
    """Gemini's verdicts keyed by their 1-based candidate index; out-of-range and repeated indexes are dropped."""
    found: dict[int, RerankItem] = {}
    for entry in response.items:
        if 1 <= entry.index <= count and entry.index not in found:
            found[entry.index] = entry
    return found


def unit_score(entry: RerankItem) -> float:
    """Gemini's 0-100 score as the 0.01-0.99 number the cache stores."""
    return max(0.01, min(0.99, entry.score / 100.0))


def clean_flags(entry: RerankItem) -> list[str]:
    return [f.strip() for f in entry.flags if f and f.strip()]


def blend(stage1: float, llm_score: float, keep: bool) -> float:
    """The page score once Gemini has scored a candidate: 75% Gemini, 25% Stage 1; demoted ones stay at or below 35%."""
    blended = LLM_WEIGHT * llm_score + (1 - LLM_WEIGHT) * stage1
    if not keep:
        blended = min(blended, DEMOTED_CAP)
    return float(min(0.99, max(0.01, blended)))
