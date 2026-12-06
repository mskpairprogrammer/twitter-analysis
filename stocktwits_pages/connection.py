"""Stocktwits connection page: sign in with your Stocktwits account (OAuth) and check status."""

from __future__ import annotations

import streamlit as st

import settings
import stocktwits_client


@st.cache_data(ttl=60, show_spinner=False)
def fetch_profile() -> dict:
    return stocktwits_client.whoami()


def main() -> None:
    st.title("🔌 Stocktwits connection")
    st.caption(
        "The app talks to Stocktwits through its MCP server, so there is no browser automation. "
        "Sign-in uses OAuth with your Stocktwits account; no password or API key is stored."
    )
    cfg = settings.stocktwits()
    st.markdown(f"**Server:** `{cfg['url']}`")

    if stocktwits_client.is_connected():
        try:
            profile = fetch_profile()
        except stocktwits_client.StocktwitsError as error:
            st.warning(f"Saved sign-in no longer works: {error}")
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
        "`python stocktwits_client.py login`."
    )


main()
