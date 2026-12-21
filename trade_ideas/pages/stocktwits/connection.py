"""Connections page: Stocktwits, TradingView ideas (followed authors, in Chrome) and TradingView buttons (MCP), one tab
each, with their sign-ins and status."""

from __future__ import annotations

import streamlit as st

from trade_ideas.core import settings
from trade_ideas.stocktwits import stocktwits_browser
from trade_ideas.stocktwits import stocktwits_client


@st.cache_data(ttl=60, show_spinner=False)
def fetch_profile() -> dict:
    # Only checks: an expired sign-in shows a warning here instead of a hidden Chrome renewal blocking the page.
    return stocktwits_client.whoami(login=stocktwits_client.CHECK_ONLY)


ST_TAB, TV_IDEAS_TAB, TV_MCP_TAB, VIEW_KEY = ("Stocktwits", "TradingView ideas (Chrome)", "TradingView buttons (MCP)",
                                             "connections_view")


def main() -> None:
    from trade_ideas.ui import views

    st.title("🔌 Connections")
    st.caption("TradingView has two connections: **TradingView ideas (Chrome)** reads the ideas of the authors you "
               "follow into the Feed, and **TradingView buttons (MCP)** sends watchlists and alerts and reads rating "
               "and news when you press a button. Each has its own sign-in.")
    views.show({ST_TAB: stocktwits_section, TV_IDEAS_TAB: _tradingview_ideas, TV_MCP_TAB: _tradingview_buttons},
               key=VIEW_KEY)


def _tradingview_ideas() -> None:
    from trade_ideas.pages.tradingview import connection

    connection.section(settings.database_path())


def _tradingview_buttons() -> None:
    from trade_ideas.ui import tradingview_ui

    tradingview_ui.connection_section(settings.database_path())


def stocktwits_section() -> None:
    st.caption(
        "The app talks to Stocktwits through its MCP server. Sign-in uses OAuth with your Stocktwits "
        "account; no password or API key is stored."
    )
    cfg = settings.stocktwits()
    st.markdown(f"**Server:** `{cfg['url']}`")

    if stocktwits_client.is_connected():
        try:
            profile = fetch_profile()
        except stocktwits_client.StocktwitsError as error:
            st.warning(
                f"Saved sign-in no longer works: {error}. Click **Connect to Stocktwits** below to sign in again."
            )
        else:
            st.success(f"Connected as **@{profile.get('username')}**")
            columns = st.columns(2)
            columns[0].metric("Following", profile.get("following", "n/a"))
            columns[1].metric("Followers", profile.get("followers", "n/a"))
        if st.button("Disconnect", help="Delete the saved sign-in from this computer"):
            stocktwits_client.disconnect()
            fetch_profile.clear()
            st.rerun()
    else:
        st.info("Not connected yet.")

    st.markdown("#### Sign in")
    st.write(
        "A browser tab opens on this computer asking you to authorize the app. "
        "Approve it there and this page updates."
    )
    if st.button("Connect to Stocktwits", type="primary"):
        with st.spinner("Waiting for you to approve the sign-in in your browser (up to 5 minutes)…"):
            try:
                stocktwits_client.login()
            except stocktwits_client.StocktwitsError as error:
                st.error(str(error))
            else:
                fetch_profile.clear()
                st.rerun()
    st.caption(
        f"Tokens are saved to `{cfg['token_file']}` (git-ignored). The same sign-in is available from a terminal: "
        "`python -m trade_ideas.stocktwits.stocktwits_client login`."
    )
    saved_browser_section(cfg)
    automation_section(cfg)


def saved_browser_section(cfg: dict) -> None:
    st.markdown("#### 🔁 Automatic sign-in renewal")
    st.write(
        "Sign in once in a dedicated Chrome window. When the sign-in later expires, the app reopens that "
        "window (hidden) and clicks through Stocktwits' **Authorize** and Google's account chooser for you. "
        "It never types a password or answers a CAPTCHA or 2-step prompt: if Google asks for one, you'll be "
        "asked to sign in here again."
    )
    has_session = stocktwits_browser.has_session()
    if not cfg.get("auto_renew_login", True):
        st.info("Automatic renewal is off (`auto_renew_login = false` in config.toml).")
    elif has_session:
        st.success("Saved browser session found: expired sign-ins renew automatically.")
    else:
        st.info("No saved browser session yet.")
    if st.button("Sign in with saved browser", key="st_saved_browser",
                 help="Opens Chrome on its own profile; sign in with Google there, then approve"):
        with st.spinner("Finish the sign-in in the Chrome window that opened (up to 5 minutes)…"):
            try:
                stocktwits_client.login(saved_browser=True)
            except stocktwits_client.StocktwitsError as error:
                st.error(str(error))
            else:
                fetch_profile.clear()
                st.rerun()
    st.caption(
        f"Profile folder: `{cfg['browser_profile']}` (git-ignored, treat as sensitive). "
        "Terminal: `python -m trade_ideas.stocktwits.stocktwits_client login --browser`."
    )


def automation_section(cfg: dict) -> None:
    st.divider()
    st.markdown("#### ⏱️ Automatic runs")
    st.caption(
        "Stocktwits sync, classify and review now run as part of the single end-to-end pipeline "
        "(X + Stocktwits + Gemini ranking), scheduled on Settings > Automation. It renews an expired "
        "sign-in from the saved browser session above."
    )
    try:
        st.page_link("trade_ideas/pages/combined/automation_page.py", label="Open Automation", icon="⏱️")
    except Exception:  # noqa: BLE001 (running outside the multipage app)
        st.caption("Run `python -m trade_ideas.combined.auto_pipeline`.")


main()
