// Sends your tradingview.com cookies to the Trading Tips app on this PC, only after the app asked for them:
// the app opens http://127.0.0.1:8766/connect?state=... in a tab, this worker remembers that one-time state,
// and once TradingView's session cookie exists it posts the cookies (with the state) back to 127.0.0.1:8766.
// Nothing is ever sent anywhere else, and nothing is sent unless the app is waiting for it.
const BASE = "http://127.0.0.1:8766";

async function pending() {
  return (await chrome.storage.session.get("state")).state || null;
}

async function sendCookies() {
  const state = await pending();
  if (!state) return;
  const cookies = await chrome.cookies.getAll({domain: "tradingview.com"});
  if (!cookies.some((c) => c.name === "sessionid")) return;  // not signed in yet: wait for the cookie
  try {
    const answer = await fetch(`${BASE}/cookies`, {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({state, cookies}),
    });
    if (answer.ok) await chrome.storage.session.remove("state");
  } catch (e) {
    // The app stopped waiting (closed or timed out): nothing to do.
  }
}

chrome.tabs.onUpdated.addListener(async (_tabId, info, tab) => {
  const url = info.url || tab.url || "";
  if (!url.startsWith(`${BASE}/connect`)) return;
  const state = new URL(url).searchParams.get("state");
  if (!state) return;
  await chrome.storage.session.set({state});
  fetch(`${BASE}/hello`, {method: "POST", body: state}).catch(() => {});
  sendCookies();
});

chrome.cookies.onChanged.addListener((change) => {
  if (!change.removed && change.cookie.name === "sessionid" && change.cookie.domain.endsWith("tradingview.com")) {
    sendCookies();
  }
});
