# AI Trading Research Platform: project overview

A personal, production-style AI system that turns noisy social-media trading chatter into ranked,
evidence-checked trade ideas, and learns a trader's personal style. It runs end to end on one Windows
PC, mixing local open-weight models with cloud LLMs.

**At a glance:** Python · ~42k lines in 140 modules (plus ~18k lines of tests) · ~950 automated tests · Streamlit UI (16 pages) ·
SQLite · Ollama (Qwen 2.5, Qwen2.5-VL, Whisper, nomic-embed-text) · Google Gemini · Model Context Protocol
(MCP) · OAuth · scheduled unattended pipeline with health alerts.

---

## The problem

Traders follow hundreds of accounts across X, Stocktwits and YouTube. Most posts are noise, and the rest
come with no track record. A trader can't tell which ideas are actionable *now*, which authors have
actually been right, or whether an idea fits how *they* trade.

## What the system does

1. **Collects** posts, videos and transcripts from X (browser automation), Stocktwits (MCP server, OAuth)
   and YouTube (Data API and RSS).
2. **Classifies** each item with a local LLM: is it a trade idea, which ticker, bullish or bearish.
3. **Scores authors** by pricing every past call against the market (point-in-time, no look-ahead), and
   ranks new ideas by measured evidence instead of popularity.
4. **Checks each idea live**: entry/target/stop state, reward:risk, earnings and other catalysts, safety
   flags, position size, and historical odds of similar plans.
5. **Personalizes**: recommenders trained on likes, and a style model trained on trading screenshots
   (below).
6. **Writes a daily market brief** with an LLM, and sends alerts (desktop, email) when something matches.

```mermaid
flowchart LR
    subgraph Sources
        X[X posts]:::src
        ST[Stocktwits via MCP]:::src
        YT[YouTube videos]:::src
        SS[Trading screenshots]:::src
    end
    subgraph Local models on the PC
        CL[Qwen 2.5 7B: classify posts]
        VL[Qwen2.5-VL 7B: read images]
        WH[Whisper: transcribe]
        EM[nomic-embed-text: embeddings]
    end
    subgraph Cloud LLM
        GM[Gemini: rank, rerank, brief]
    end
    DB[(SQLite)]
    X & ST --> CL --> DB
    YT --> WH --> DB
    SS --> VL --> DB
    DB --> EM --> REC[Personal recommenders]
    DB --> EV[Evidence: author scorecards, backtests, odds]
    REC & EV --> GM --> UI[Streamlit dashboard, alerts]
    classDef src fill:#eef,stroke:#88a
```

---

## Engineering highlights

### 1. Document AI on a local vision model
About 1,400 broker and chart screenshots are read by **Qwen2.5-VL 7B on a laptop GPU**, so account data never
leaves the machine. Two JSON-schema prompts turn order screens into structured fills (time, side,
open/close, symbol, price) and charts into structured descriptions (tool, studies, levels, annotations). The
job is resumable, records failures for retry, and saves each result as it's made. Fills are then paired into
trades with returns and holding times.

*Finding:* the 7B vision model read tables and text reliably but misjudged visual inference (it reversed an
order-flow divergence), so those fields were removed rather than training on noise.

### 2. A personal style model, evaluated honestly
A class-balanced logistic regression learns what screenshotted stocks looked like *before* the screenshot,
using 14 price features known at the open, against same-day comparison stocks.
- **Time-based holdout:** trained on older days, tested on the newest quarter. Never a random split, because
  that leaks the future in market data.
- **Shortcut caught:** the first result (AUC 0.95) was mostly a liquidity shortcut. Ablations showed it fall to
  0.74 without the volume feature, so comparison stocks were restricted to the same liquidity range.
- **Point-in-time features**, enforced by a unit test that puts a fake close in the data to check nothing
  leaks.
- **Interpretable output:** the weights read as a plain-English trading profile, and each live score shows the
  most similar past setups as evidence.

### 3. Recommenders from implicit feedback
"For you" (posts) and "YouTube for you" learn from likes: hashed text features plus local
embeddings, a logistic regression checked on held-back recent data, then an LLM rerank stage that demotes
hype and promotion.

### 4. LLM engineering and cost control
- **Model routing:** the cheapest model that passes a quality test for each task (local Qwen for bulk
  classification, Gemini Flash for summaries, a stronger model only for reranks shown in the UI).
- **Caching:** content-hash caches so unchanged inputs never trigger a new LLM call.
- **Throttled schedules:** when a prepaid budget ran out, usage was measured per feature from the database and
  the biggest consumer was moved to a cheaper model and a slower schedule.
- **Structured outputs** (JSON schemas, Pydantic validation) everywhere a model's answer feeds code.

### 5. Integration and reliability
- **MCP client with OAuth** for Stocktwits, including token refresh, re-authentication flows and clear error
  messages. Debugging a hang traced it to antivirus TLS interception on the machine, not the code.
- **One unattended pipeline** (Windows Task Scheduler): scrape → classify → review → rank → brief → alerts,
  with per-step timeouts, failure isolation (one broken step never stops the rest), health checks and
  deduplicated email alerts.
- **Point-in-time backtesting** of every author's calls and of the system's own suggestions, with period-by-period
  stability checks.
- **~950 automated tests**, including headless UI tests of nearly every page, run by GitHub Actions on every push.

---

## Privacy by design
Financial screenshots are processed only by local models. Results stay in a git-ignored local database, file
paths are passed at run time rather than stored in the public repo, and secrets are kept in `.env` (optionally
encrypted with Windows DPAPI).

## Known limitations
- Order-flow setups depend on live book data, which the system doesn't receive. The style model matches the
  *context* a setup appears in, not the trigger.
- Screenshotted trades skew to winners (selection bias); the broker's full trade history is the true record.
- The style model has about 230 positive examples, many from a few favorite tickers. It's useful for ranking,
  not proven for prediction.
