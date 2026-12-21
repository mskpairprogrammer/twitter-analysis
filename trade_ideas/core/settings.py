"""Settings loader: config.toml for defaults, environment variables / .env to override.

Secrets (API keys, ADMIN_PASSWORD) are read from the environment only and never
live in config.toml. Run `python -m trade_ideas.core.settings [section]` to print the active config.
"""

from __future__ import annotations

import json
import os
import sys
import tomllib
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]  # project folder (trade_ideas/core/settings.py)
load_dotenv(ROOT / ".env")  # does not override variables that are already set

if not __package__ and str(ROOT) not in sys.path:  # run as a file (scripts\schedule_*.ps1): make the package importable
    sys.path.insert(0, str(ROOT))

from trade_ideas.core import env_crypto  # noqa: E402

env_crypto.decrypt_environ()  # .env values stored as dpapi:... (python -m trade_ideas.core.env_crypto) become plain here

try:  # Verify HTTPS with the Windows certificate store, like browsers do, instead of requests' own list:
    # antivirus that scans HTTPS (e.g. Norton Web/Mail Shield) re-signs sites with a root only Windows trusts.
    import truststore

    truststore.inject_into_ssl()
except ImportError:  # pragma: no cover - optional; without it requests uses certifi
    pass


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


def gemini_chat_default() -> str:
    """Model preselected in the Combined chat (listed first); empty means strongest available."""
    try:
        return str(get("llm.gemini_chat_default")).strip()
    except KeyError:
        return ""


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
        "browser_profile": "stocktwits_browser_profile",
        "auto_renew_login": True,
        "login_headless": True,
        "google_account": "",
        "lookback_days": 7,
        "max_pages": 100,
        "time_budget_s": 90,
        "max_price_symbols": 5,
        "auto_task_name": "StocktwitsAutoSync",
        "auto_interval_minutes": 30,
        "auto_review_days": 7,
        "web_fallback": True,
        "web_fallback_days": 30,
        "web_fallback_pages": 3,
    }
    try:
        return {**defaults, **section("stocktwits")}
    except KeyError:
        return defaults


SCHWAB_DEFAULTS: dict[str, Any] = {
    "enabled": True,
    "token_file": "schwab_tokens.json",
    "gex_symbols": ["NVDA", "SPY", "QQQ"],
    "gex_strikes": 80,
    "gex_days": 45,
    "import_days": 7,
    "vol_idea_symbols": 30,
}


def schwab() -> dict[str, Any]:
    """Schwab settings with defaults (`[schwab]` in config.toml)."""
    try:
        return {**SCHWAB_DEFAULTS, **section("schwab")}
    except KeyError:
        return dict(SCHWAB_DEFAULTS)


BRIEF_DEFAULTS: dict[str, Any] = {
    "enabled": True,
    "model": "",
    "interval_market_minutes": 60,
    "interval_minutes": 240,
    "app_schedule": True,
    "watchlist": "",
    "watchlist_pages": 2,
    "trending_limit": 25,
    "sentiment_symbols": 15,
    "stocktwits_budget_s": 200,
    "why_symbols": 8,
    "why_fetch": 20,
    "why_posts": 8,
    "theme_days": 60,
    "theme_min_corr": 0.6,
    "max_themes": 4,
    "mood_symbols": 10,
    "mood_days": 5,
    "mood_min_move": 8,
    "mood_min_price_pct": 2.0,
    "watchlist_symbols": 10,
    "trending_symbols": 10,
    "local_symbols": 8,
    "max_candidates": 22,
    "calls_days": 3,
}


def brief() -> dict[str, Any]:
    """Market brief settings with defaults (`[brief]` in config.toml)."""
    try:
        return {**BRIEF_DEFAULTS, **section("brief")}
    except KeyError:
        return dict(BRIEF_DEFAULTS)


DIGEST_DEFAULTS: dict[str, Any] = {
    "enabled": True,
    "model": "",
    "window_hours": 24,
    "max_window_hours": 72,
    "min_posts": 15,
    "max_posts": 150,
    "max_chars": 400,
    "max_groups": 8,
    "interval_market_minutes": 60,
    "interval_minutes": 240,
}


def digest() -> dict[str, Any]:
    """Feed summary settings with defaults (`[digest]` in config.toml)."""
    try:
        return {**DIGEST_DEFAULTS, **section("digest")}
    except KeyError:
        return dict(DIGEST_DEFAULTS)


ASSISTANT_DEFAULTS: dict[str, Any] = {
    "enabled": True,
    "model": "",
    "max_table_rows": 30,
    "max_page_chars": 60000,
    "max_source_chars": 40000,
    "panel_width": 420,
}


def assistant() -> dict[str, Any]:
    """Page assistant settings with defaults (`[assistant]` in config.toml)."""
    try:
        return {**ASSISTANT_DEFAULTS, **section("assistant")}
    except KeyError:
        return dict(ASSISTANT_DEFAULTS)


PIPELINE_DEFAULTS: dict[str, Any] = {
    "task_name": "TradeIdeasPipeline",
    "interval_minutes": 60,
    "market_hours_interval_minutes": 15,
    "x_max_posts": 100,
    "x_max_scrolls": 40,
    "x_min_interval_minutes": 120,
    "x_min_interval_market_minutes": 30,
    "x_visible_login_retry": True,
    "start_ollama": True,
    "gemini_x_limit": 10,
    "gemini_st_limit": 10,
    "gemini_combined_limit": 10,
    "gemini_tv_limit": 10,
    "tv_review_limit": 50,
    "step_timeout_minutes": 50,
}


def pipeline() -> dict[str, Any]:
    """Unattended end-to-end pipeline settings (auto_pipeline.py) with defaults."""
    try:
        return {**PIPELINE_DEFAULTS, **section("pipeline")}
    except KeyError:
        return dict(PIPELINE_DEFAULTS)


def edge() -> dict[str, Any]:
    """Price-validation / backtest settings with defaults, so older config.toml files keep working."""
    defaults: dict[str, Any] = {
        "bars_range": "1y",
        "stale_hours": 12,
        "max_symbols_per_refresh": 400,
        "download_workers": 12,
        "request_timeout_s": 6,
        "horizons": [1, 3, 5, 10, 20],
        "scorecard_horizon": 10,
        "min_calls": 5,
        "min_rr": 1.5,
        "near_entry_pct": 0.5,
        "tight_stop_atr": 0.5,
        "velocity_spike": 3.0,
        "benchmark": "SPY",
        "cluster_days": 5,
        "recent_fraction": 0.4,
        "plan_fill_bars": 3,
        "plan_hold_bars": 10,
        "odds_min_similar": 20,
        "intraday_interval": "5m",
        "intraday_stale_minutes": 30,
        "slippage_bps": 10,
        "shrinkage_calls": 20,
        "return_cap_pct": 15.0,
        "min_detail_score": 40,
        "oos_fraction": 0.3,
        "oos_min_calls": 20,
        "oos_min_se": 2.0,
        "max_feature_boost_pct": 1.0,
        "fresh_capture_hours": 0,
        "candidate_pool": 200,
        "expected_move_days": 10,
        "iv_target_days": 30,
        "rv_days": 20,
        "iv_rank_min_days": 60,
        "iv_rv_low": 0.9,
        "iv_rv_high": 1.3,
        "auto_journal_top": 3,
        "decided_days": 3,
        "momentum_days": 20,
        "momentum_strong_pct": 5.0,
        "stock_vol_low_pct": 2.0,
        "stock_vol_high_pct": 4.0,
        "attention_days": 5,
        "attention_baseline_days": 30,
        "attention_ratio": 3.0,
        "attention_min_mentions": 3,
        "attention_late_atr": 1.5,
        "trend_symbols": 8,
        "trend_budget_s": 90,
        "trend_recent_days": 5,
        "trend_base_days": 20,
        "trend_min_points": 10.0,
        "trend_watch_days": 5,
        "trend_watch_pct": 1.0,
    }
    try:
        merged = {**defaults, **section("edge")}
    except KeyError:
        merged = defaults
    # The scoring horizon must be measured, or author records and verdicts come back empty.
    horizon = int(merged["scorecard_horizon"])
    measured = [int(h) for h in merged["horizons"]]
    if horizon not in measured:
        merged["horizons"] = sorted(measured + [horizon])
    return merged


SAFETY_DEFAULTS: dict[str, Any] = {
    "min_price": 5.0,
    "min_dollar_volume": 5_000_000,
    "earnings_lookahead_days": 14,
    "hype_window_days": 3,
    "hype_new_author_days": 14,
    "hype_min_authors": 3,
    "earnings_backfill_days": 180,
    "earnings_backfill_per_run": 30,
}
RISK_DEFAULTS: dict[str, Any] = {
    "account_size": 25_000,
    "risk_per_trade_pct": 1.0,
    "atr_stop_multiple": 1.5,
    "max_open_positions": 8,
    "max_portfolio_risk_pct": 6.0,
    "correlation_threshold": 0.7,
    "correlation_top_n": 10,
}
ALERT_DEFAULTS: dict[str, Any] = {
    "enabled": True,
    "windows_toast": True,
    "min_rank": 10,
    "require_follow_author": True,
    "taste_min": 0,
    "confluence": True,
    "confluence_days": 3,
    "trades": True,  # alert when a journal trade reaches its entry, stop or target, or has earnings coming
}

STYLE_DEFAULTS: dict[str, Any] = {
    "enabled": True,
    "min_score": 70,     # "matches your style" from this score (0-100) up
    "alert": True,       # email/pop-up when an actionable setup matches your style
    "similar": 3,        # past ticker-days shown as evidence for a match
    "read_per_refresh": 30,   # new screenshots read per Refresh all / pipeline run (about 10 s each, local model)
    "retrain_hours": 20,      # the pipeline retrains the style model at most this often
    "core_symbols": 5,   # your most-screenshotted stocks join the daily options / gamma snapshot
    "alert_from": "09:00",   # style alerts only in this New York time window (pre-open and the first hour)
    "alert_until": "10:30",
}

MORNINGSTAR_DEFAULTS: dict[str, Any] = {
    "min_rating": 4,    # Setups' "Only Morningstar ≥ N★" filter
}

TASTE_DEFAULTS: dict[str, Any] = {
    "x_handle": "",
    "stocktwits_username": "",
    "stocktwits_max_pages": 40,
    "x_max_scrolls": 60,
    "collect_interval_minutes": 360,
    "embed_model": "nomic-embed-text",
    "use_embeddings": True,
    "auto_pull_embed_model": True,
    "vision_model": "qwen2.5vl:3b",
    "use_images": True,
    "max_images_per_run": 150,
    "max_negatives": 6000,
    "holdout_fraction": 0.25,
    "eval_top": 50,
    "min_likes": 20,
    "lookback_days": 1,
    "top_n": 30,
    "per_author": 6,
    "agree_threshold": 0.8,
    "tie_tier_pct": 0.5,
    "edge_min_calls": 30,
    "missed_scan": 600,
    "style_boost": 0.05,          # added to a post's score when it names a stock that matches your trading style
    "rerank": True,
    "rerank_model": "",
    "rerank_pool": 50,
}
REGIME_DEFAULTS: dict[str, Any] = {
    "index": "SPY",
    "volatility": "VIX",
    "trend_ma": 50,
    "slope_ma": 20,
    "slope_days": 5,
    "vix_calm": 15.0,
    "vix_stressed": 25.0,
    "vix_avg_days": 20,
    "vix_spike_pct": 20.0,
    "rates": "TNX",
    "rates_days": 20,
    "rates_move_bp": 30.0,
    "mute_min_calls": 20,
    "mute_min_se": 1.0,
    "hard_filter": False,
}

def _with_defaults(name: str, defaults: dict[str, Any]) -> dict[str, Any]:
    try:
        return {**defaults, **section(name)}
    except KeyError:
        return dict(defaults)


def safety() -> dict[str, Any]:
    """Penny-stock, liquidity, earnings and hype filters."""
    return _with_defaults("safety", SAFETY_DEFAULTS)


def risk() -> dict[str, Any]:
    """Position sizing and exposure limits."""
    return _with_defaults("risk", RISK_DEFAULTS)


USAGE_DEFAULTS: dict[str, Any] = {
    "enabled": True,
    "window_days": 30,
}


def usage() -> dict[str, Any]:
    """Feature usage tracking for the Usage page (`[usage]` in config.toml)."""
    return _with_defaults("usage", USAGE_DEFAULTS)


HEALTH_DEFAULTS: dict[str, Any] = {
    "enabled": True,
    "remind_hours": 24,
    "notify_recovered": True,
    "x_likes_stale_days": 3,
    "youtube_stale_hours": 24,
    "x_scrape_zero_runs": 3,
}


def health() -> dict[str, Any]:
    """Problem notifications after pipeline runs (`[health]` in config.toml)."""
    return _with_defaults("health", HEALTH_DEFAULTS)


def style() -> dict[str, Any]:
    """Your trading style model (trade_ideas/edge/style_model.py) on Setups and in alerts."""
    return _with_defaults("style", STYLE_DEFAULTS)


def morningstar() -> dict[str, Any]:
    """Morningstar ratings read from a Schwab screener export, shown on Setups."""
    return _with_defaults("morningstar", MORNINGSTAR_DEFAULTS)


TRADINGVIEW_MCP_DEFAULTS: dict[str, Any] = {
    "url": "https://mcp.tradingview.com/mcp",
    "token_file": "tradingview_oauth.json",
    "callback_port": 8766,
    "watchlist_name": "Trading app plan",
    "daily_limit": 50,
    "alert_resolution": "1",
    "alert_days": 30,
    "alert_push": True,
    "alert_email": False,
    "news_limit": 5,
}


def tradingview_mcp() -> dict[str, Any]:
    """TradingView MCP buttons (watchlist, alerts, rating and news): `[tradingview_mcp]` in config.toml. The
    followed-authors ideas reader has its own `[tradingview]` section (`tradingview()`)."""
    return _with_defaults("tradingview_mcp", TRADINGVIEW_MCP_DEFAULTS)


def alerts() -> dict[str, Any]:
    """When and how strong-setup alerts are sent."""
    return _with_defaults("alerts", ALERT_DEFAULTS)


YOUTUBE_DEFAULTS: dict[str, Any] = {
    "enabled": True,
    "client_secret_file": "youtube_client_secret.json",
    "token_dir": "youtube_tokens",
    "sync_interval_minutes": 360,
    "liked_max_pages": 20,
    "min_duration_seconds": 180,
    "markets_only": True,
    "lookback_days": 2,
    "top_n": 30,
    "per_channel": 3,
    "favorite_channels": [],
    "favorite_people": [],
    "speaker_aliases": {},
    "people_search": True,
    "people_search_days": 7,
    "max_negatives": 3000,
    "min_likes": 20,
    "holdout_fraction": 0.25,
    "eval_top": 50,
    "classify_per_run": 1000,
    "classify_days": 7,
    "feed_workers": 8,
    "summaries": True,
    "summary_model": "gemini-3.5-flash-lite",
    "summaries_per_day": 100,
    "summary_from_video": True,
    "summary_engine": "local",
    "summary_button_engine": "gemini",
    "summary_local_model": "qwen2.5:7b",
    "whisper_model": "large-v3-turbo",
    "summary_local_fallback": True,
    "local_summaries_per_run": 10,
    "video_summaries_per_day": 10,
    "summary_video_max_minutes": 90,
    "align_alerts": True,
    "align_hours": 48,
    "align_min_channels": 2,
    "align_agreement": 0.66,
    "sync_window": [],
    "liked_in_good_picks_days": 30,
    "favorites_share": 0.5,
    "favorite_boost": 0.10,
    "rerank": True,
    "rerank_model": "",
    "rerank_pool": 50,
    "markets_channels_only": True,
    "recheck_other_days": 14,
    "channel_classify_per_run": 150,
    "judge_model": "",
    "judge_selected": 15,
    "judge_skipped": 10,
    "judge_profile_likes": 25,
    "judge_profile_dismissed": 15,
}


APP_WINDOW_DEFAULTS: dict[str, Any] = {
    "chrome_profile": "last_used",
}


def app_window() -> dict[str, Any]:
    """Which browser profile the app window opens in (launch_app.py)."""
    return _with_defaults("app_window", APP_WINDOW_DEFAULTS)


def youtube() -> dict[str, Any]:
    """YouTube likes, subscriptions and the "YouTube for you" model."""
    return _with_defaults("youtube", YOUTUBE_DEFAULTS)


TRADINGVIEW_DEFAULTS: dict[str, Any] = {
    "enabled": True,
    "url": "https://www.tradingview.com/ideas/followed-authors/",
    "browser_profile": "tradingview_browser_profile",
    "max_pages": 3,
    "full_text": True,
    "headless": True,
    "min_interval_minutes": 120,
    "backfill_days": 30,
}


def tradingview() -> dict[str, Any]:
    return _with_defaults("tradingview", TRADINGVIEW_DEFAULTS)


def taste() -> dict[str, Any]:
    """Liked-post collection and the "For you" taste model."""
    return _with_defaults("taste", TASTE_DEFAULTS)


def regime() -> dict[str, Any]:
    """Market regime (index trend and volatility) used to tag calls and flag ideas."""
    return _with_defaults("regime", REGIME_DEFAULTS)

def display_timezone() -> str:
    try:
        return get("market.display_timezone")
    except KeyError:
        return "America/Chicago"


if __name__ == "__main__":
    data = config() if len(sys.argv) < 2 or sys.argv[1] == "pipeline" else section(sys.argv[1])
    if len(sys.argv) > 1 and sys.argv[1] == "pipeline":
        data = pipeline()
    if len(sys.argv) > 1 and sys.argv[1] == "schedule":
        data = {**data, "task_name": task_name()}  # include the SCHEDULE_TASK_NAME override
    print(json.dumps(data))
