"""Settings > TradingView connection: sign in once in the reader's own Chrome window, check it, read now."""

from __future__ import annotations

from datetime import datetime

import streamlit as st

from trade_ideas.core import analytics, settings
from trade_ideas.tradingview import tv_connection, tv_scraper


def _when(stamp: str | None) -> str:
    if not stamp:
        return "never"
    zone = analytics._zone(settings.display_timezone())
    return datetime.fromisoformat(stamp.replace("Z", "+00:00")).astimezone(zone).strftime("%b %d %I:%M %p")


def _show(result: tv_connection.Result) -> None:
    st.session_state["tv_result"] = (result.ok, result.message)


def status_section(path) -> dict:
    info = tv_scraper.session(path)
    if not info["signed_in"]:
        st.info("Not signed in yet. Sign in below; the pipeline's TradingView step starts reading after that.")
    elif info["expired"]:
        st.warning("The saved TradingView session has expired. Sign in again below.")
    else:
        st.success("Signed in" + (f" since {_when(info['login_at'])}" if info["login_at"] else "")
                   + (f" · last checked {_when(info['checked_at'])}" if info["checked_at"] else ""))
    last = tv_scraper.last_run(path)
    columns = st.columns(3)
    columns[0].metric("Last read", _when(last["started_at"]) if last else "never")
    columns[1].metric("New ideas then", last["ideas_new"] if last else "n/a")
    columns[2].metric("Result", (last["status"] if last else "n/a"))
    if last and last["status"] == "error" and last.get("error"):
        st.caption(f"Last error: {last['error']}")
    return info


def main() -> None:
    if not st.session_state.get("_app_shell"):
        st.set_page_config(page_title="TradingView connection", page_icon="📐", layout="wide")
    st.title("📐 TradingView connection")
    st.caption("Reads new ideas from the TradingView authors you follow. You sign in once, yourself, in the "
               "reader's own Chrome window; the app never sees or stores your password.")
    path = settings.database_path()
    cfg = settings.tradingview()
    if outcome := st.session_state.pop("tv_result", None):
        (st.success if outcome[0] else st.error)(outcome[1])
    info = status_section(path)

    st.markdown("#### Sign in")
    st.write("A TradingView tab opens in the browser you already use, like **Connect to Stocktwits**. Sign in "
             "there (if you already are, there's nothing to do); the app picks the sign-in up by itself and this "
             "page updates. Later reads run in the reader's own hidden Chrome with that sign-in.")
    if st.button("Sign in to TradingView", type="primary"):
        with st.spinner("Finish the sign-in in the TradingView tab that opened in your browser (up to 15 minutes)…"):
            _show(tv_connection.sign_in_in_browser())
        st.rerun()
    with st.expander("One-time setup: the browser extension"):
        from trade_ideas.tradingview import tv_browser_link

        st.markdown(
            "TradingView has no app sign-in like Stocktwits' OAuth, so a small extension hands the sign-in to the "
            "app. Install it once in Chrome, in the profile (window) you normally use: Sign in opens its tab there "
            "(`[tradingview] signin_browser`):\n\n"
            "1. Open `chrome://extensions` (Edge: `edge://extensions`) and turn on **Developer mode**.\n"
            "2. Click **Load unpacked** and choose this folder:\n\n"
            f"   `{tv_browser_link.extension_dir()}`\n\n"
            "It reads **tradingview.com cookies only**, sends them **only to this PC** (127.0.0.1), and only "
            "after you click **Sign in to TradingView** here.")

    st.markdown("#### Or sign in in a separate window")
    st.write("No extension needed: Chrome opens on the reader's own TradingView profile, the same way as "
             "Stocktwits' **Sign in with saved browser**, and closes once you're signed in.")
    if st.button("Sign in with a separate Chrome window"):
        with st.spinner("Finish the sign-in in the Chrome window that opened (up to 15 minutes)…"):
            _show(tv_connection.sign_in())
        st.rerun()

    if info["signed_in"]:
        left, right = st.columns(2)
        if left.button("Check sign-in", help="Opens your followed-authors feed in a hidden window (~20 s)"):
            with st.spinner("Checking…"):
                _show(tv_connection.check())
            st.rerun()
        if right.button("Read new ideas now", help="The same read the pipeline does"):
            with st.spinner("Reading new ideas from the authors you follow…"):
                _show(tv_connection.read_now())
            st.rerun()
        st.page_link("trade_ideas/pages/tradingview/ideas_page.py", label="Open TradingView ideas", icon="📐")

        st.markdown("#### Sign out")
        sure = st.checkbox("Yes, delete the saved TradingView session from this computer")
        if st.button("Sign out", disabled=not sure):
            _show(tv_connection.sign_out())
            st.rerun()

    st.caption(f"Profile folder: `{cfg['browser_profile']}` (git-ignored, treat as sensitive). The pipeline reads at "
               f"most every {int(cfg['min_interval_minutes'])} min (`[tradingview]` in config.toml). Terminal: "
               "`python -m trade_ideas.tradingview.tv_scraper --login` · `--check`.")


main()
