---
name: manage-settings-and-schedule
description: Add or change configuration keys in config.toml and settings.py, update Windows Task Scheduler automation (scripts\schedule_task.ps1, admin_ops.py), or adjust the desktop app launcher (launch_app.py, scripts\install_shortcut.ps1). Use when adding a new setting, modifying scheduled scrape behavior, or editing launcher/shortcut scripts.
---

# Manage settings, scheduling, and desktop launch

Configuration follows strict precedence: **CLI flag > environment variable / `.env` > `config.toml`**.

## Adding or changing a setting

1. **Secrets vs. non-secrets**: put non-secret defaults in `config.toml` (committed). Keep API keys (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`), `ADMIN_PASSWORD`, `x_browser_profile/`, and `stocktwits_oauth.json` strictly out of `config.toml` and git.
2. **Read through `trade_ideas/core/settings.py`**: use `settings.get("section.key")` or add a typed helper in `trade_ideas/core/settings.py`. Use `_env("VAR")` so blank/whitespace-only environment variables fall back to `config.toml`, and `resolve_path()` for relative paths.
3. **PowerShell bridge**: `scripts\schedule_task.ps1` reads `[schedule]` defaults by running `python -m trade_ideas.core.settings schedule` (which injects `SCHEDULE_TASK_NAME`). Keep `trade_ideas/core/settings.py`'s JSON CLI output backwards compatible.
4. **Update config coverage**: add every new `config.toml` key to `test_shipped_config_defines_everything_the_code_reads` in `tests/test_settings.py` (and document it in `README.md`).

## Windows Task Scheduler (`scripts\schedule_task.ps1` & `trade_ideas/core/admin_ops.py`)

- Validate `TaskName` (`^[A-Za-z0-9_-]+$`), `MaxPosts` (`1..5000`), `MaxScrolls` (`0..2000`), and 24-hour `HH:MM` times in both `scripts\schedule_task.ps1` and `trade_ideas/core/admin_ops.py`.
- Always pass `--headless` or `--no-headless` explicitly in scheduled/ad-hoc commands so `config.toml` changes cannot silently flip background runs into visible windows.
- Scheduled tasks use `pythonw.exe` (no console flash) and `-LogonType Interactive` (required to decrypt the Chrome profile for the logged-in user).
- Always preview changes with `-DryRun` instead of mutating the live task:
  ```powershell
  .\scripts\schedule_task.ps1 -DryRun
  ```

## Desktop launcher (`launch_app.py` & `scripts\install_shortcut.ps1`)

- `launch_app.py` starts `streamlit run app.py` headless on `127.0.0.1:8501`, waits on `/_stcore/health`, opens Chrome/Edge in `--app` mode with an isolated profile (`logs/app_window_profile`), and stops only a server it started itself.
- Verify settings, admin ops, and launcher changes without touching live tasks or browsers:
  ```powershell
  .\.venv\Scripts\python.exe -m unittest tests.test_settings tests.test_admin tests.test_launcher
  ```
