"""Settings loader: config.toml for defaults, environment variables / .env to override.

Secrets (API keys, ADMIN_PASSWORD) are read from the environment only and never
live in config.toml. Run `python settings.py [section]` to print the active config.
"""

from __future__ import annotations

import json
import os
import sys
import tomllib
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")  # does not override variables that are already set


def resolve_path(value: str | os.PathLike) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def _env(name: str) -> str:
    return os.getenv(name, "").strip()


CONFIG_PATH = resolve_path(_env("APP_CONFIG") or ROOT / "config.toml")
_cache: dict[str, Any] | None = None


def reload() -> dict[str, Any]:
    """Re-read config.toml (used at first access and by tests)."""
    global _cache
    try:
        with CONFIG_PATH.open("rb") as handle:
            _cache = tomllib.load(handle)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Config file not found: {CONFIG_PATH}") from exc
    return _cache


def config() -> dict[str, Any]:
    return _cache if _cache is not None else reload()


def get(path: str) -> Any:
    """Look up a dotted key such as 'llm.models.openai'."""
    node: Any = config()
    for part in path.split("."):
        if not isinstance(node, dict) or part not in node:
            raise KeyError(f"{CONFIG_PATH.name} is missing '{path}'")
        node = node[part]
    return node


def section(name: str) -> dict[str, Any]:
    value = get(name)
    if not isinstance(value, dict):
        raise KeyError(f"{CONFIG_PATH.name}: '{name}' must be a table")
    return value


# ----------------------------------------------------------------- common values


def llm_provider() -> str:
    return (_env("LLM_PROVIDER") or get("llm.provider")).strip().lower()


def default_model(provider: str) -> str:
    return get(f"llm.models.{provider}")


def gemini_chat_models() -> list[str]:
    """Configured Gemini models for the Combined scenario chat."""
    try:
        raw = get("llm.gemini_chat_models")
    except KeyError:
        raw = []
    models = [str(item).strip() for item in (raw if isinstance(raw, list) else []) if str(item).strip()]
    try:
        default = default_model("gemini")
    except KeyError:
        default = ""
    if default and default not in models:
        models.append(default)
    return models


def target_url() -> str:
    return _env("TARGET_URL") or get("scraper.target_url")


def database_path() -> Path:
    return resolve_path(_env("DB_PATH") or get("scraper.database"))


def profile_dir() -> Path:
    return resolve_path(get("scraper.profile_dir"))


def task_name() -> str:
    return _env("SCHEDULE_TASK_NAME") or get("schedule.task_name")


def market_timezone() -> str:
    return get("market.timezone")


def stocktwits() -> dict[str, Any]:
    """Stocktwits settings with defaults, so older config.toml files keep working."""
    defaults: dict[str, Any] = {
        "url": "https://mcp.stocktwits.com/mcp",
        "token_file": "stocktwits_oauth.json",
        "callback_port": 8765,
        "lookback_days": 7,
        "max_pages": 100,
        "time_budget_s": 90,
        "max_price_symbols": 5,
    }
    try:
        return {**defaults, **section("stocktwits")}
    except KeyError:
        return defaults


def edge() -> dict[str, Any]:
    """Price-validation / backtest settings with defaults, so older config.toml files keep working."""
    defaults: dict[str, Any] = {
        "bars_range": "1y",
        "stale_hours": 12,
        "max_symbols_per_refresh": 150,
        "request_timeout_s": 8,
        "horizons": [1, 3, 5, 20],
        "scorecard_horizon": 5,
        "min_calls": 5,
        "min_rr": 1.5,
        "near_entry_pct": 0.5,
        "tight_stop_atr": 0.5,
        "velocity_spike": 3.0,
    }
    try:
        return {**defaults, **section("edge")}
    except KeyError:
        return defaults


def display_timezone() -> str:
    try:
        return get("market.display_timezone")
    except KeyError:
        return "America/Chicago"


if __name__ == "__main__":
    data = config() if len(sys.argv) < 2 else section(sys.argv[1])
    if len(sys.argv) > 1 and sys.argv[1] == "schedule":
        data = {**data, "task_name": task_name()}  # include the SCHEDULE_TASK_NAME override
    print(json.dumps(data))
