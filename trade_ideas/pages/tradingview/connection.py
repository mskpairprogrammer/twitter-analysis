"""Settings > Connections > TradingView ideas: sign in once in the reader's own Chrome window, check it, read now.

Laid out like the Stocktwits tab beside it: what the connection is for, its status, Sign in, then the saved
browser and automatic runs. This is the followed-authors ideas reader; the **TradingView buttons (MCP)** tab is the
separate sign-in for watchlists, alerts, rating and news.
"""

from __future__ import annotations

import streamlit as st

from trade_ideas.core import settings
from trade_ideas.tradingview import tv_connection, tv_scraper

FEED = "trade_ideas/pages/x/dashboard.py"


def _when(stamp: str | None) -> str:
    return tv_connection.when(stamp) or "never"


def _show(result: tv_connection.Result) -> None:
    st.session_state["tv_result"] = (result.ok, result.message)


def status_section(path) -> dict:
    info = tv_scraper.session(path)
    if not info["signed_in"]:
        st.info("Not connected yet.")
    elif info["expired"]:
        st.warning("The saved TradingView session has expired. Click **Sign in to TradingView** below to sign in again.")
    else:
        st.success("Connected" + (f" since {_when(info['login_at'])}" if info["login_at"] else "")
                   + (f" · last checked {_when(info['checked_at'])}" if info["checked_at"] else ""))
    last = tv_scraper.last_run(path)
    columns = st.columns(3)
    columns[0].metric("Last read", _when(last["started_at"]) if last else "never")
    columns[1].metric("New ideas then", last["ideas_new"] if last else "n/a")
    columns[2].metric("Result", (last["status"] if last else "n/a"))
    if last and last["status"] == "error" and last.get("error"):
        st.caption(f"Last error: {last['error']}")
    return info


def section(path) -> None:
    """The Connections page's **TradingView ideas** tab."""
    cfg = settings.tradingview()
    st.caption("Reads new ideas from the TradingView authors you follow into Feeds › Feed › TradingView. You sign in "
               "once, yourself, in the reader's own Chrome window; the app never sees or stores your password. (The "
               "**TradingView buttons (MCP)** tab is a separate sign-in, for watchlists, alerts, rating and news.)")
    st.markdown(f"**Page:** `{cfg['url']}`")
    if outcome := st.session_state.pop("tv_result", None):
        (st.success if outcome[0] else st.error)(outcome[1])
    info = status_section(path)
    if info["signed_in"]:
        left, right, out = st.columns(3)
        if left.button("Check sign-in", key="tv_check", help="Opens your followed-authors feed in a hidden window (~20 s)"):
            with st.spinner("Checking…"):
                _show(tv_connection.check())
            st.rerun()
        if right.button("Read new ideas now", key="tv_read", help="The same read the pipeline does"):
            with st.spinner("Reading new ideas from the authors you follow…"):
                _show(tv_connection.read_now())
            st.rerun()
        sure = out.checkbox("Delete the saved session", key="tv_sign_out_sure",
                            help="Tick to confirm, then Disconnect: removes the saved TradingView sign-in from this "
                                 "computer.")
        if out.button("Disconnect", key="tv_sign_out", disabled=not sure,
                      help="Delete the saved sign-in from this computer"):
            _show(tv_connection.sign_out())
            st.rerun()
        try:
            st.page_link(FEED, label="Open the TradingView feed", icon="📐", query_params={"feed_view": "TradingView"})
        except Exception:  # noqa: BLE001 - outside the app shell there is no page to link
            pass

    st.markdown("#### Sign in")
    st.write("Chrome opens in its own window on the reader's TradingView profile, the same way as Stocktwits' **Sign in "
             "with saved browser**. Sign in there (Google is fine); Chrome closes by itself once the sign-in is "
             "detected, and this page updates. Later reads use that same Chrome, hidden.")
    if st.button("Sign in to TradingView", key="tv_sign_in", type="primary"):
        with st.spinner("Finish the sign-in in the Chrome window that opened (up to 15 minutes)…"):
            _show(tv_connection.sign_in())
        st.rerun()
    st.caption(f"Profile folder: `{cfg['browser_profile']}` (git-ignored, treat as sensitive). Terminal: "
               "`python -m trade_ideas.tradingview.tv_scraper --login` · `--check`.")

    st.divider()
    st.markdown("#### ⏱️ Automatic runs")
    st.caption(f"The pipeline's TradingView step reads new ideas at most every {int(cfg['min_interval_minutes'])} min "
               "(`[tradingview]` in config.toml), scheduled on Settings > Automation. It is skipped until you have "
               "signed in above.")
    try:
        st.page_link("trade_ideas/pages/combined/automation_page.py", label="Open Automation", icon="⏱️")
    except Exception:  # noqa: BLE001 (running outside the multipage app)
        st.caption("Run `python -m trade_ideas.combined.auto_pipeline`.")


def main() -> None:
    if not st.session_state.get("_app_shell"):
        st.set_page_config(page_title="TradingView ideas connection", page_icon="📐", layout="wide")
    st.title("🔌 TradingView ideas")
    section(settings.database_path())


if __name__ == "__main__":
    main()
