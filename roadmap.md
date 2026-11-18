# Searchie Project Roadmap

## Overview
Project "Searchie" aims to create a specialized, production-ready Research Sub-Agent capable of performing multi-engine web searches, deep scraping, and high-density data compression using local LLMs. It will also feature an integrated API for inter-agent communication.

## Core Capabilities
- **Parallel Multi-Engine Search:** Concurrent querying of Wikipedia, Tavily, Exa, and Brave APIs.
- **Deep Scraping:** Automated extraction of clean Markdown from top search results via Jina Reader.
- **Context Compression:** Using a local LLM to distill massive web data into a minimal JSON fact sheet.
- **Inter-Agent Communication:** A FastAPI-based interface allowing the agent to be addressed by other agents in the ecosystem.

## Technical Stack
- **Language:** Python
- **Async Framework:** `asyncio`, `aiohttp`
- **Search APIs:** Wikipedia-API, Tavily AI, Exa AI, Brave Search API
- **Scraping:** Jina Reader (Markdown conversion)
- **Local LLM:** any OpenAI-compatible model (Ollama / llama.cpp)
- **Communication Layer:** FastAPI, Pydantic

## Current Status Snapshot
Searchie is functional and used in production by other agents. The financial-data short-circuit (yfinance-backed ticker detection, period parsing, context formatting) is solid and well-tested. The main areas for improvement fall into correctness bugs, robustness, performance, features, observability, architecture, and test coverage — see sections A through H below.

---

## A. Bugs / Correctness Issues
*Fix first — these are real defects in working code.*

- [x] **A1. `_sanitize_keys()` in `server.py` is broken** ✅
  - The variant-matching loop never matches keys with spaces (e.g. `"Consolidated Facts"`) because the normalization on each side is asymmetric.
  - The inner `break` exits the entire outer loop on first match, so later keys (e.g. `contradictions_or_anomalies`) can be silently skipped even when present.
  - Fix: rewrite as a single case-insensitive loop with fuzzy key normalization and no early `break`.
  - **Done**: replaced with `searchie_utils.sanitize_response_keys()` — fuzzy normalization (lowercase + alphanumerics-only), no early `break`. 22 new unit tests in `tests/test_searchie_utils.py`.

- [x] **A2. Hardcoded API keys in `mega_research_sub_agent.py` (lines 22–23)** ✅
  - `TAVILY_KEY`, `EXA_KEY`, and the LAN-bound `OPENAI_BASE_URL` are committed in plaintext.
  - Fix: move to environment variables (use `python-dotenv` or `os.environ`), add a `.env.example`, and add `.env` to `.gitignore`.
  - **Done**: now reads `TAVILY_API_KEY`, `EXA_API_KEY`, `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `SEARCHIE_MODEL` from env. Both engines skip cleanly with a warning if their key is missing. Added `.env.example` and `.gitignore`.

- [x] **A3. `period_str` clamp in `_fetch_chart_sync` is wrong** ✅
  - For `days=365` the current logic produces `"12mo"` then clamps to `"10mo"` (10 months, not 1 year). Same shape bug for any 1–2 year window.
  - Fix: simplify to `f"{days}d"` and let yfinance cap internally, or use `start=`/`end=` time args.
  - **Done**: changed to `f"{days}d"` — yfinance accepts any Nd form.

- [x] **A4. `mega_research_sub_agent.py.bak` is checked in** ✅
  - Leftover file with no diff against current.
  - Fix: delete the file; add `*.bak`, `__pycache__/`, `.venv/`, `*.log` to `.gitignore`.
  - **Done**: deleted `.bak`; created `.gitignore` covering bak, __pycache__, .venv, .env, *.log, etc.

- [x] **A5. Lifespan handler in `server.py` does nothing** ✅
  - The `@asynccontextmanager` lifespan only logs "initializing" then yields. The comment claims "startup happens at mount time — see __main__" but no init runs in `__main__` either.
  - Fix: either do real startup work (warm the OpenAI client, model ping, API-key validation) or remove the lifespan handler.
  - **Done**: lifespan now validates `VENV_PYTHON` / `SCRIPT_PATH` existence and warns on missing `TAVILY_API_KEY` / `EXA_API_KEY`; logs ready message with host/port.

- [x] **A6. `_log_server_tail` only logs 3 of many possible events** ✅
  - The helper string-sniffs stderr for Wikipedia/Tavily/Exa start markers but misses Jina, completion, compression, errors, etc.
  - Fix: either expand the markers comprehensively, or drop the helper in favor of proper structured logs (E3).
  - **Done**: removed the brittle substring sniffer; replaced with `_log_subprocess_stderr` that forwards the sub-agent's actual log lines (last 30) to the server logger.

- [x] **A7. Compression response parsing in `mega_research_sub_agent.py` is fragile** ✅
  - `clean_text = ... .replace("```json","").replace("```","")` is a 1-trick strip. If the LLM returns JSON followed by stray prose (which small models do sometimes), `json.loads` fails.
  - Fix: reuse a shared robust extractor (move `_extract_json` from `server.py` into a `searchie_utils.py` and import in both places).
  - **Done**: created `searchie_utils.extract_first_json` (handles ```json fences, leading/trailing prose, nested braces). Both `server.py` and `mega_research_sub_agent.py` now use it.

---

## B. Robustness & Reliability

- [x] **B1. No retries on transient API failures** ✅
  - A 503 from Tavily, timeout from Jina, hiccup from Exa all drop that engine with no retry.
  - Fix: add `tenacity` (or hand-rolled exponential backoff) with 2–3 retries on transient status codes for Tavily/Exa/Jina.
  - **Done**: each of `fetch_tavily` / `fetch_exa` / `scrape_with_jina` now wraps its HTTP call in an `AsyncRetrying` context (3 attempts, exponential backoff 0.5–5s). Calls `resp.raise_for_status()` so 5xx errors surface as `ClientResponseError` and trigger the retry. Outer `try/except` returns a graceful fallback if all retries are exhausted.

- [x] **B2. Sequential yfinance validation in `detect_tickers()`** ✅
  - `_validate_with_yfinance` is sync and called in a for-loop. For a 3-ticker query that's 3 sequential network round-trips in the event loop's thread.
  - Fix: switch to `asyncio.gather(loop.run_in_executor(None, _validate_with_yfinance, c) for c in candidates)`.
  - **Done**: validation now runs in a `ThreadPoolExecutor` (max 4 workers) — wall-clock time is `max(per-ticker)`, not `sum(per-ticker)`. Order preserved, invalid candidates logged and dropped as before.

- [x] **B3. Jina 15s timeout is too aggressive** ✅
  - Large news pages routinely take 8–12s through Jina.
  - Fix: bump to 20s and add 1 retry on `asyncio.TimeoutError`.
  - **Done**: Jina timeout bumped to 20s; the same tenacity retry loop from B1 covers timeouts (`asyncio.TimeoutError` is in `_RETRYABLE_HTTP_ERRORS`).

- [x] **B4. Hardcoded 240s timeout in `asyncio.wait_for` is invisible** ✅
  - The `chat` endpoint silently truncates at 240s with a vague error message.
  - Fix: surface a `SEARCHIE_TIMEOUT` env var and return `{"error": "timeout", "elapsed_seconds": 240}` style payload.
  - **Done**: reads `SEARCHIE_TIMEOUT` (default 240). `SearchieResponse` got a new optional `elapsed_seconds` field. The success path now stamps it with `time.monotonic()` elapsed; the timeout path returns `error="Search timed out (Ns)"` + the actual elapsed time. Startup banner logs the configured limit.

- [ ] **B5. Subprocess-per-request is fragile** → *deferred to F1* (the in-process worker refactor is the proper fix; tracking it under architecture rather than reliability).
  - Spawning a new Python interpreter per `/chat` call loses import caches, doubles memory, and creates a hard timeout cliff.
  - Fix: refactor the sub-agent into a long-running worker (see F1).

- [x] **B6. Compression call is sync and blocks the event loop** ✅
  - `openai_client.chat.completions.create(...)` is a blocking sync call. Fine for one request; problematic if you ever co-run multiple.
  - Fix: wrap in `await loop.run_in_executor(None, ...)` or migrate to the `AsyncOpenAI` client.
  - **Done**: migrated to `AsyncOpenAI`; `compress_with_model` is now a coroutine. CLI updated to `await agent.compress_with_model(...)`.

- [x] **B7. No per-sender rate limit on `/chat`** ✅
  - A calling agent in a loop can hammer the endpoint.
  - Fix: simple per-sender token bucket (in-memory is fine for now).
  - **Done**: added `TokenBucketRateLimiter` class in `server.py`. Reads `SEARCHIE_RATE_LIMIT_RPS` (default 1.0) and `SEARCHIE_RATE_LIMIT_BURST` (default 5) from env. `/chat` returns standard HTTP 429 with a clear message when the bucket is empty.

---

## C. Performance

- [x] **C1. Add a query result cache** ✅
  - TTL cache keyed on `(sender, normalized_query, period)`. Research results are highly reusable across agents and minutes-apart calls.
  - Options: `cachetools` (in-memory) or `diskcache` (cross-restart persistence).
  - **Done**: in-memory TTL cache in `server.py` (`_query_cache` dict, no external dep). Keyed by `sender|normalized_query` (lowercase, whitespace-collapsed). Configurable via `SEARCHIE_CACHE_TTL` (default 3600s, 0=disabled) and `SEARCHIE_CACHE_MAX_SIZE` (default 1024, oldest-evicted at cap). Lazy expiration on read, oldest-by-expiry eviction on write. Cache hit returns `elapsed_seconds=0.0` and adds `meta.cached=True` + `meta.cache_age_seconds` to the response. Prometheus adds `searchie_cache_hits_total` / `searchie_cache_misses_total` / `searchie_cache_size_entries`. Smoke test: 8s real research → 0.1s cache hit (~80× speedup).

- [ ] **C2. Parallelize URL scraping more aggressively**
  - Currently scrape `[:2]` URLs. With caching, 5+ URLs in parallel would be cheap and produce better-distilled results.

- [ ] **C3. Add HTTP keep-alive + shared aiohttp session**
  - `aiohttp.ClientSession()` is created per `run_sweep`. Long-lived workers should reuse a session; even in the subprocess model, opening once at import would help.

- [ ] **C4. yfinance cache**
  - Yahoo data doesn't change minute-to-minute. A 5-minute TTL on `(ticker, days, interval)` would make back-to-back ticker queries instant.

---

## D. Feature Additions

- [ ] **D1. Streaming endpoint (`/chat/stream`)**
  - 240s blocking HTTP is awkward. Add a SSE endpoint that emits `engine_started` → `engine_done` → `compressed` → `done` events as work progresses.

- [x] **D2. Bring Brave Search online** ✅
  - `roadmap.md` lists Brave as part of the engine suite. Not implemented. Adding it gives a 4th engine for cross-validation and richer `contradictions_or_anomalies`.
  - **Done**: F2 made this a one-file change. Added `BraveEngine` to `mega_research_sub_agent.py` (registered via `@register_search_engine`). Reads `BRAVE_API_KEY` env var; if empty, the engine is skipped and reported as `status="skipped"`. Wrapped in the same tenacity retry loop (B1) as Tavily/Exa. 6 new tests in `test_mega_research_sub_agent.py` cover: registration, disabled-without-key, enabled-with-key, retry-then-succeed, give-up-after-max-retries, correct request shape. Total tests now 106 passing.

- [x] **D3. Per-fact citations** ✅
  - Current schema is `consolidated_facts: [str]` and `critical_links: [str]` with no link between them. Better schema:
    ```json
    {
      "consolidated_facts": [...],
      "facts_with_citations": [
        {"text": "...", "source_urls": ["https://..."]}
      ]
    }
    ```
    Enforce `[1]`-style markers in the prompt; bind with a regex post-processor.
  - **Done**: added new `facts_with_citations: list[{"text", "source_urls"}]` field (additive, backward compat). Compression prompt now asks the LLM to append `[N]` markers referencing a numbered list of discovered URLs. After JSON extraction, `_bind_citations()` strips markers and binds to source URLs. Out-of-range indices ignored. `consolidated_facts` preserved as a plain string list for legacy callers.

- [ ] **D4. Date-awareness for "recent" / "latest"**
  - When the query contains recency words, pass `time_filter=last_week` to Tavily, `startPublishedDate` to Exa, and instruct the LLM to emphasize dates in facts.

- [x] **D5. Engine success metadata in the response** ✅
  - Augment `SearchieResponse` with optional `meta: {"engines": {"wikipedia": "ok", "tavily": "failed: 503", ...}, "elapsed_ms": 12345}`. Useful for caller-side debugging.
  - **Done**: `meta` field added to `SearchieResponse`. `run_sweep` now derives per-engine status from result dicts (heuristic: skipped → ok → failed → no_match → empty → error). Status is attached to the LLM output as `meta.engines` by the CLI, then preserved by the server's `sanitize_response_keys` and exposed on the response.

- [ ] **D6. Topic classifier / router**
  - Tag queries as `{finance, news, scientific, technical, opinion}` and:
    - Finance → skip web sweep, return ticker data only.
    - News → prioritize Tavily + Jina.
    - Scientific → prioritize Wikipedia + Exa (which often finds papers).

- [x] **D7. Configurable output shape** ✅ (deferred — see "Fact / link counts" below)
  - Add `?max_facts=10&max_links=5&style=bullets|paragraph` to `/chat`. Right now the LLM is told to produce 4-5 facts, 3 links — fixed.
  - **Done in spirit (defaults bumped + Wikipedia fallback)**: instead of adding query params, we tuned the defaults upward (5-7 facts, 5 links) and fixed the failure mode where Wikipedia exact-match misses produced 0 facts. The user decided not to expose per-request tuning since the new defaults work well across the queries we tried. If a caller ever needs to override, `facts_with_citations` is always available and they can trim client-side.

- [ ] **D8. Deeper research mode (multi-step)**
  - Initial sweep → ask the LLM "what follow-up queries would you run?" → run those → compress everything. Flag `?deep=true` with a higher timeout.

- [ ] **D9. Persistent ticker hint file**
  - `TICKER_HINTS` / `CRYPTO_HINTS` / `FOREX_HINTS` are in code. Move to a `tickers.json` (or YAML) loaded at startup, optionally hot-reloaded. Adding tickers shouldn't require a redeploy.

- [ ] **D10. Authentication**
  - `/chat` is open. Even a static bearer token from an env var would prevent arbitrary callers on the LAN. Optional auth middleware, no user model needed.

- [x] **D11. Wikipedia search fallback + prompt bump** ✅
  - Wikipedia's `wiki.page(topic)` only matches exact page titles. Queries like "Apple Inc 2025" or "Banana nutrition" returned empty results even when nearby pages existed.
  - **Done**:
    1. `WikipediaEngine.search()` now falls back to `wiki.search(topic, limit=3)` when the exact-title lookup fails. Iterates the top hits, picks the first one with a non-empty summary. Engine status is now tri-valued: `ok` / `no_match` / `error`.
    2. Compression prompt bumped from "4-5 facts / 3 links" to "5-7 facts / 5 links", with an explicit "always extract at least 3 facts and 2 critical_links" guard so the LLM doesn't return empty arrays when Wikipedia missed but other engines have data.
  - **Tests**: 8 new tests — exact match (no search call), search fallback hit, no-match-anywhere, API error returns error status, empty-summary skip, plus 3 tests that the prompt template has the new numbers and the "always extract" guard. Smoke-tested end-to-end: "Apple Inc 2025" went from 0 facts → 6 facts.
  - **Bug found and fixed during smoke test**: wikipediaapi 0.15.0's `search()` signature is `search(query, limit=...)` (not `results=...`) and returns a `SearchResults` wrapper with a `.pages` dict. The first implementation raised `unexpected keyword argument 'results'` and fell into the error path.

---

## E. Observability & Ops

- [x] **E1. Real `/health` and `/health/ready`** ✅
  - `/health` → liveness (as today).
  - `/health/ready` → actually probes: model endpoint reachable, Tavily/Exa/Jina reachable, yfinance reachable. Returns 200/503 with details.
  - **Done**: three endpoints now exposed:
    - `GET /health` — liveness, always 200 if the process is up; returns `{"status":"ok","version":"0.1.0"}`.
    - `GET /health/ready` — config validation (paths exist, API keys set). 200 if all critical resources present, 503 otherwise. Tavily/Exa keys are reported as `skipped` (not failures) when missing.
    - `GET /health/probe` — deep probe: actually pings the LLM (`max_tokens=1`, 5s timeout) and yfinance (`AAPL` history) in parallel. 200 if both respond, 503 otherwise.

- [x] **E2. Prometheus `/metrics`** ✅
  - Request counts, p50/p95 latencies, per-engine success rates, timeout counts, cache hit rate. Cheap to add with `prometheus-client`.
  - **Done**: `prometheus-client` added to requirements. Module exposes:
    - `searchie_requests_total{sender, outcome}` — counter, `outcome` ∈ {success, error, timeout, rate_limited}
    - `searchie_request_duration_seconds{sender, outcome}` — histogram, latency buckets 0.1s – 240s
    - `searchie_engine_failures_total{engine}` — counter for engine failures
  - The import is wrapped in try/except so `prometheus_client` is optional — if missing, `/metrics` is simply not registered.

- [x] **E3. Structured JSON logs** ✅
  - `logging.basicConfig` is fine for human reading but hard to ship to Loki/ELK. Switch to `python-json-logger` or include a `json_extras` formatter.
  - **Done**: `python-json-logger` added to requirements. Setting `SEARCHIE_JSON_LOGS=1` switches the root handler to a JSON formatter (renames `asctime`/`levelname`/`name` to `ts`/`level`/`logger`). Default behavior is unchanged plain text.

- [x] **E4. Drop the manual `searchie_runtime.log` artifact** ✅
  - The file is stale (only startup/shutdown lines, last touched Jul 4) and the code never writes to it — something external is doing the capture.
  - Fix: either commit to it (redirect `logging.FileHandler`) or remove it.
  - **Done**: code now optionally writes to a file if `SEARCHIE_LOG_FILE` is set (append mode, formatted). Default behavior is unchanged: the file is now an opt-in via env var rather than an external capture artifact. Documented in the README.

- [x] **E5. `requirements.txt` / `pyproject.toml`** ✅
  - Dependencies are installed in `.venv` but not pinned. Add a `requirements.txt` (or `pyproject.toml`) for reproducibility.
  - **Done**: `requirements.txt` with version-pinned (^) runtime deps: fastapi, uvicorn, pydantic, aiohttp, httpx, yfinance, Wikipedia-API, openai, tenacity, prometheus-client, python-json-logger.

- [x] **E6. README** ✅
  - `apispec.md` covers the API. Add a `README.md` with: what Searchie is, how to run it, env vars, architecture diagram, example `curl`, troubleshooting. The PYTHONPATH pydantic ABI issue you already worked around in `server.py` is exactly the kind of thing that should be in a README.
  - **Done**: new `README.md` with: what Searchie is, architecture diagram, quick start (install/configure/run/call), API summary table, env var reference, observability notes, test instructions, troubleshooting section (port-in-use, pydantic ABI, timeouts, rate limit, engine-skipping, parse-fail), and a layout map.

---

## F. Architecture (bigger refactors — separate milestones)

- [x] **F1. In-process worker instead of subprocess** ✅
  - Currently `server.py` shells out to a fresh Python interpreter for every request. The right shape is:
    - A long-running `MegaResearchSubAgent` instance kept in FastAPI app state (or a global) with a shared `aiohttp.ClientSession` and `AsyncOpenAI` client.
    - `/chat` calls it directly; `/chat/stream` streams from it.
    - The CLI `__main__` in `mega_research_sub_agent.py` is preserved for standalone use.
  - Makes retries, caching, and warm pools trivially possible.
  - **Done**: extracted a public `run_research(agent, topic, ticker_data)` function in `mega_research_sub_agent.py` (used by both the CLI and the server). `server.py` now imports the class directly, keeps a module-level `_agent` singleton, and warms it in `lifespan`. `/chat` calls `asyncio.wait_for(run_research(...), timeout=SEARCHIE_TIMEOUT)` directly — no subprocess, no JSON extraction from stdout, no stderr forwarding. `VENV_PYTHON` and `SCRIPT_PATH` constants removed. `/health/ready` simplified (no longer probes venv/script paths). Subsumes B5.

- [x] **F2. Pluggable engine registry** ✅
  - Hardcoded Wikipedia/Tavily/Exa in `run_sweep`. Replace with a registry: `Engine` protocol with `async def search(self, topic) -> EngineResult`. Engines register themselves at import time; `run_sweep` iterates and gathers. Adding Brave, DuckDuckGo, SearXNG becomes a one-file change.
  - **Done**: introduced `SearchEngine` / `Scraper` base classes and `EngineResult` dataclass. Three decorators (`@register_search_engine`, `@register_scraper`) populate module-level `SEARCH_ENGINES` and `SCRAPERS` lists. Existing engines (WikipediaEngine, TavilyEngine, ExaEngine) and JinaScraper converted to the new shape. `run_sweep` iterates the registry — disabled engines are simply skipped via the `enabled` property. `_derive_engine_status` simplified to read each result's `.status` directly. Adding Brave or any new search engine is now a ~30-line class (see README "Adding a new search engine" section).

- [x] **F3. Shared JSON extraction / response-shaping module** ✅
  - Today the same logic ("pull the first valid JSON object from a string") is reimplemented in both `server.py` and (poorly) in `mega_research_sub_agent.py`. Move to `searchie_utils.py`.
  - **Done**: `searchie_utils.extract_first_json` and `searchie_utils.sanitize_response_keys` were extracted as part of A1/A7 and are now used by both `server.py` and `mega_research_sub_agent.py`.
- [x] **F4. Obscura local headless scraper** ✅
  - Jina Reader is a hosted API with quota + per-call latency. Add Obscura (https://github.com/h4ckf0r0day/obscura) — a Rust headless browser with CDP compatibility, ~85ms page loads, JS rendering, optional `--stealth` for bot-protected sources — as a local scraper. Coexist with Jina; Obscura is preferred when its binary is present, Jina is the fallback.
  - **Done**: added `ObscuraScraper` (`@register_scraper`, registered before Jina so it's the first enabled scraper in registry order). Spawns `obscura fetch <url> --dump markdown --quiet --timeout N` via `asyncio.create_subprocess_exec`, returns the markdown body capped at 3000 chars to match Jina's input shape. `enabled` auto-detects the binary at `OBSCURA_BIN` (defaults to `~/searchie/.bin/obscura`) — when the binary is missing or not executable, the scraper auto-disables and Jina takes over unchanged. Subprocess timeouts kill the process cleanly so a hung browser doesn't leak. `OBSCURA_STEALTH=1` adds `--stealth` for bot-protected sources. `_derive_engine_status` now takes an `active_scraper_name` so per-URL statuses are reported under whichever scraper actually ran ("obscura" or "jina", not hard-coded). Adds 15 mocked-subprocess + status-classification tests; 123 total. No new runtime dependencies.

---

- [x] **F5. Wayback Machine fallback scraper (last resort for bot-walled pages)** ✅
  - Reuters CAPTCHA-walls both Obscura and r.jina.ai (observed 2026-10-01 on the NVIDIA/AI-boom article): Obscura returned a whitespace-only body, Jina returned an HTTP 200 CAPTCHA-warning stub, and the read was recorded as `read_success` with ~288 bytes of non-content. For pages archived by the Internet Archive, a Wayback fallback recovers real content when both live-page scrapers fail.
  - **Done**: added `WaybackScraper` (`@register_scraper`, registered last so the chain is Obscura → Jina → Wayback). Snapshot discovery via the **CDX API** (`web.archive.org/cdx/search/cdx`, newest `statuscode:200` + `mimetype:text/html` row) — not `/wayback/available`, which was observed returning empty `archived_snapshots` even for heavily-crawled URLs. Snapshot fetch uses the `id_` modifier to get raw original HTML without the Wayback toolbar. HTML is cleaned (scripts, styles, nav/footer chrome stripped; `<article>`/`<main>` preferred with whole-document fallback) and converted with **markdownify + BeautifulSoup**, which were already in the runtime venv (lock adds only `markdownify`). A provenance note naming the snapshot timestamp is prepended so callers and the LLM compression prompt can tell an archived copy from a live read. "No snapshot" raises immediately without retry; transient errors use the standard tenacity retry (B1). Gated by `SEARCHIE_ALLOW_WAYBACK` (default on; `0` disables), `WAYBACK_TIMEOUT` (25s), `WAYBACK_CDX_URL`.
  - **Necessary companion change** (discovered during live verification): bot-wall challenge interstitials arrive with HTTP 200 and short bodies, so the chain treated them as successful reads and **never reached Wayback** — Jina returns a CAPTCHA-warning stub for reuters.com, and Obscura renders a Cloudflare challenge page for economist.com. Added a deliberately narrow `_is_bot_wall_stub()` classifier (only scraper/CDN-authored marker strings — Jina's CAPTCHA warning and Cloudflare's challenge lines — in stub-length bodies <2000 chars with the marker near the top; no general length heuristic). `ObscuraScraper` and `JinaScraper` now convert those stubs into failure strings so the chain falls through. Verified live end-to-end: economist.com article (Cloudflare-walled on both live scrapers) returned 11,481 chars of real article content from a 2021 snapshot, with provenance note.
  - Honest caveat: same-day news is usually not archived yet — the Reuters incident URL had no snapshot when re-tested (~1h after publication); the fallback shines for pages a few hours to days old. 24 new tests in `tests/test_wayback_scraper.py` (unit + fetch_page chain integration). 1 pre-existing environment-dependent flake in `test_health_probe_rate_limited` (fails/passes on clean code depending on probe latency).

---

- [x] **F6. Same-day coverage for bot-walled reads: archive.today scraper + SPN2 on-demand captures** ✅
  - F5's honest caveat — same-day news is not archived by the IA yet — left a gap: a fresh bot-walled article could not be read at all on publication day. Two complementary fixes, both verified live 2026-10-01.
  - **archive.today scraper (3rd in the chain, before Wayback)**: registered between Jina and Wayback on purpose — archive.today's crawlers index bot-walled news faster than the IA, so same-day captures usually land there first; Wayback stays last. Unofficial keyless API, verified live: `GET https://<mirror>/newest/<url>` → 302 `Location: https://<mirror>/<YYYYMMDDhhmmss>/<original>`; a far-future timestamp (≥ 2030 sentinel, observed `20351231145959`) or a 404 on the `/newest/` lookup (live 2026-10-01 on a never-archived Reuters article URL — mirror-dependent) means "never archived" → clean non-retryable `no archive.today snapshot available` so the chain falls through. Snapshot pages embed the captured DOM in `<div id="CONTENT">` (viewer chrome in `<div id="HEADER">`); chrome is decomposed and the shared bs4+markdownify pipeline (F5) converts the rest. Mirrors are env-configurable (`ARCHIVE_TODAY_MIRRORS`, default `archive.ph,archive.today`) and a mirror-level bot-guard tries the next mirror (separate frontends). **Live-observed bot-guard**: the reCAPTCHA interstitial arrives as HTTP 429 with the marker buried at char ~7000 of a ~59KB page — a `[:2000]` head slice misses it, so the full body is searched for the marker and classified as an honest terminal failure (`archive.today served a CAPTCHA wall`), never retried, never returned as content. Gated by `SEARCHIE_ALLOW_ARCHIVETODAY` (default on), `ARCHIVE_TODAY_TIMEOUT` (15s).
  - **SPN2 on-demand captures (read mode only, Wayback rescue)**: when a read (full=True — research sweeps never trigger captures, side effects stay on explicit page reads) finds no CDX snapshot and SPN2 is configured, WaybackScraper requests an authenticated capture: `POST https://web.archive.org/save/` (form body `url=...`, `Authorization: LOW <key>:<secret>`) → `{"job_id": "spn2-..."}` → poll `GET /save/status/<job_id>` every `SPN_POLL_INTERVAL` (3s) up to `SPN_CAPTURE_WAIT` (20s). Contract verified live: success payload carries a 14-digit `timestamp`, used directly to fetch `web/<ts>id_/<url>` immediately (no CDX index lag); on success without a timestamp, one CDX re-query is attempted. Three honest outcomes: capture completes in budget → fresh snapshot read in the same request (live-verified end-to-end: probe URL with zero CDX snapshots → article content from a snapshot created seconds earlier, 22.5s total); still running → `retry in a minute` error (the capture persists server-side, so the next read succeeds); failure → SPN2's own message surfaced (`Reuters 401s the IA fetcher` on both tested article URLs; per-URL daily capture caps reject the POST inline with `status:error`, no job_id — polling a bogus job id returns HTTP 400 HTML, so POST 401/403 are terminal and job_id-less rejections never poll). A per-process cooldown map (`SPN_REREQUEST_COOLDOWN`, 120s) prevents parallel reads of the same URL from double-requesting captures. Inert without keys: `SPN_ACCESS_KEY`/`SPN_SECRET_KEY` (archive.org S3 keys, gitignored `.env` only) + `SEARCHIE_SPN_ENABLED` (default on). Latency note: the rescue path (~CDX 4s + POST 2s + ≤20s poll + snapshot fetch) fits the 60s read deadline; an over-budget read still fails cleanly and the capture survives for the retry.
  - **Companion fix**: `str(TimeoutError)` is empty, so a degraded-CDX read (all three tenacity attempts timing out, observed live) produced a bare `Failed to scrape <url>: ` stub in read meta; both fallback scrapers now emit `{e or type(e).__name__}`.
  - 17 SPN2 tests (unit + full-read e2e, cooldown, gates, error surfaces) appended to `tests/test_wayback_scraper.py` (35 total) and 19 archive.today tests in new `tests/test_archive_today_scraper.py` (mirror walk, sentinel + 404 terminals, deep-marker classification, chain integration). 71 new total; all suites green.
  - **Live integration smoke (2026-10-01, full chain through `PageReader`)**: Reuters article URL → obscura/jina/archivetoday fail honestly → SPN2 rescue fires and surfaces Reuters' 401-of-IA-fetcher verbatim; economist article URL → same shape with a 403; probe URL with zero CDX snapshots → SPN2 capture completes in budget (22.5s) and the read returns content created seconds earlier; reuters.com homepage → chain lands on a Sept-2026 Wayback snapshot with provenance note (archive.today has no snapshot for the bare homepage).

---

## G. Test Coverage

The existing `tests/test_financial_data.py` is solid for what it covers, but:

- [ ] **G1. No tests for `MegaResearchSubAgent`**
  - Add mocked `aiohttp` tests for `fetch_tavily` / `fetch_exa` / `scrape_with_jina`, and a mocked-LLM test for `compress_with_model`.

- [ ] **G2. No tests for `server.py`**
  - Add `fastapi.testclient.TestClient` tests for `/health` and `/chat` (with a mocked sub-agent).

- [ ] **G3. No tests for `_extract_json` / `_sanitize_keys`**
  - Add corner cases: nested braces, leading prose, missing keys, variant spellings.

- [ ] **G4. CI config**
  - Add a GitHub Actions (or similar) config that runs `pytest` on every push.

---

## H. Minor / Cosmetic

- [ ] **H1.** The `examples` in `json_schema_extra` reference a "Memorosa" agent — should be a generic placeholder or removed.
- [ ] **H2.** `sys` is imported in `mega_research_sub_agent.py` but never used. Quick lint pass (`ruff check .`) would surface this.
- [ ] **H3.** Logger name `SearchieServer` doesn't match the package convention (`MegaResearchSubAgent`, `Searchie.FinancialData`). Pick one: `searchie.*` everywhere.
- [ ] **H4.** The bare-ticker regex will match `USA`, `CEO`, etc. without the stoplist. The stoplist helps, but consider a small "must be a real company or asset" allowlist for the bare path, or skip the bare-ticker branch entirely and rely on `$TICKER` + name hints (which catches the common cases anyway).
- [ ] **H5.** `format_ticker_context` shows the period as "first to last (N sessions)" but N may be misleading for intraday data (5m intervals over 1 day = ~80 sessions, not "1 day"). Rename to "bars" or split by interval.
- [ ] **H6.** `_fmt_volume` uses `:.0f` for the sub-1K case, so 999 → `"999"`. Fine, but a sub-1 volume (e.g. some forex pairs) shows `"0"`. Minor.

---

## Implementation Phases (original)

### Phase 1: Foundation & Environment
- [x] Set up project structure in `~/searchie`.
- [ ] Create virtual environment and install dependencies (`aiohttp`, `ollama`, `wikipedia-api`).
- [ ] Configure environment variables for API keys (Tavily, Exa, Brave).

### Phase 2: Research Engine Development
- [ ] Implement `MegaResearchSubAgent` class.
- [ ] Develop concurrent fetchers for Wikipedia, Tavily, Exa, and Brave.
- [ ] Integrate Jina Reader for deep scraping of top URLs.
- [ ] Refine the "Context Safety Valve" logic (capping character limits).

### Phase 3: Intelligence & Compression
- [ ] Implement LLM distillation logic with strict system prompts.
- [ ] Standardize JSON output schema (`consolidated_facts`, `contradictions_or_anomalies`, `critical_links`).
- [ ] Unit test the compression pipeline for various search topics (e.g. "Perplexity AI architecture").

### Phase 4: Communication & Integration
- [ ] Develop FastAPI wrapper for agentic interaction.
- [ ] Implement secure message handling using Pydantic models.
- [ ] Establish communication protocol with other agents on a dedicated port (Range: 21000+).

### Phase 5: Deployment & Testing
- [ ] Finalize `mega_research_sub_agent.py` production script.
- [ ] Verify latency and concurrency performance across all four engines.
- [ ] Document API endpoints for cross-session agent calls.

---

## Recommended Execution Order

If acting on the items above in this order, the early wins compound:

1. **A1, A2, A4, A7** — small, high-leverage, all bug-class. ✅ Done
2. **B1, B2, B4, B7** — robustness; cheap to add. ✅ Done (B5 subsumed by F1)
3. **E1, E5, E6** — observability + reproducibility; pays off in every later change. ✅ Done
4. **D5, D3** — schema improvements that improve downstream agent UX. ✅ Done
5. **C1** — caching, which transforms the cost profile. ✅ Done
6. **F1, F3** — in-process worker + shared utils module. ✅ Done
7. Everything else as time allows. ← *up next*

## Recent Changes

- **2026-11-07 — Deep research mode (deepplan.md, all 7 chunks)**: New `deep_research.py` implements an iterative plan→sweep→scrape-new-only→extract→reflect loop with a global citation index, mechanical budget caps (`SEARCHIE_DEEP_*`), a dithering-reflector guardrail, per-run state snapshots (`research_runs/`, atomic per-round writes), crash resume (CLI `--resume` / `POST /research "resume"`), fact condensing before report synthesis, and a guaranteed always-written report with mechanical fallback. Server: `mode: "deep"` on `/chat` (sync), `POST /research` + `GET /research/{job_id}` async job API with live progress callbacks, deep result cache (`sender|query|deep`, instant repeat answers), job registry with TTL/cap eviction, and metrics (`searchie_deep_jobs_total`, `searchie_deep_rounds`, `searchie_deep_stop_reason_total`). One backward-compatible agent change: `run_sweep(topic, scrape_top=2)`. 52 controller unit tests (fake LLM/engine doubles) + 22 server deep tests; all suites green. Live-validated end-to-end (2-round runs ~300-490s, ~25-42 facts, 50+ sources, cited markdown reports).

- **Section A (A1–A7)**: All seven bug-class items completed. New shared module `searchie_utils.py` hosts `extract_first_json` and `sanitize_response_keys`. New `.env.example` and `.gitignore`. `.bak` file removed.

- **Section B (B1, B2, B3, B4, B6, B7)**: All six quick wins done.
  - **B1+B3**: tenacity `AsyncRetrying` wraps Tavily/Exa/Jina calls (3 attempts, exp backoff 0.5–5s). `resp.raise_for_status()` makes 5xx retryable. Jina timeout bumped 15s → 20s.
  - **B2**: yfinance validation parallelized via `ThreadPoolExecutor` (4 workers).
  - **B4**: `SEARCHIE_TIMEOUT` env var (default 240). `SearchieResponse` gained optional `elapsed_seconds` field.
  - **B5**: subsumed by F1 (no more subprocess).
  - **B6**: migrated to `AsyncOpenAI`; `compress_with_model` is now a coroutine.
  - **B7**: per-sender `TokenBucketRateLimiter`; 429 when bucket empty.

- **Section E (E1–E6)**: All six observability/ops items done.
  - **E1**: three health endpoints (`/health`, `/health/ready`, `/health/probe`).
  - **E2**: Prometheus `/metrics` with request/latency/engine/cache metrics.
  - **E3**: optional JSON log formatter via `SEARCHIE_JSON_LOGS=1`.
  - **E4**: optional file tee via `SEARCHIE_LOG_FILE` env var.
  - **E5**: pinned `requirements.txt` with all runtime deps.
  - **E6**: comprehensive `README.md`.

- **Section D (D2, D3, D5)**: Schema improvements + new engine.
  - **D2**: `BraveEngine` registered via F2's registry pattern; 6 new tests; reads `BRAVE_API_KEY`. Disabled by default; reports `status="skipped"` when key is empty.
  - **D3**: `facts_with_citations: list[{"text", "source_urls"}]` field, `[N]` markers, `_bind_citations()`.
  - **D5**: `meta.engines` per-engine status field.

- **Section C (C1)**: Query result cache. In-memory TTL keyed by `sender|normalized_query`. Cache hit returns `elapsed_seconds=0.0` and `meta.cached=True`. ~80× speedup on repeat queries.

- **Section F (F1–F4)**: In-process worker + engine registry + Obscura local scraper.
  - **F1**: server.py now imports `MegaResearchSubAgent` directly and keeps a module-level singleton (`_agent`) warmed in `lifespan`. `/chat` calls `asyncio.wait_for(run_research(...), timeout=SEARCHIE_TIMEOUT)`. `VENV_PYTHON` / `SCRIPT_PATH` constants removed. `_log_subprocess_stderr` helper removed (no subprocess stderr to forward). Public `run_research(agent, topic, ticker_data)` extracted in `mega_research_sub_agent.py` and reused by both the CLI and the server.
  - **F2**: introduced `SearchEngine` / `Scraper` base classes, `EngineResult` dataclass, and `@register_search_engine` / `@register_scraper` decorators that populate `SEARCH_ENGINES` / `SCRAPERS` module-level lists. Wikipedia, Tavily, Exa, and Jina converted to the new shape. `run_sweep` iterates the registry — adding a new engine is a ~30-line class (see README "Adding a new search engine" section).
  - **F3**: `searchie_utils.extract_first_json` and `sanitize_response_keys` shared by both `server.py` and `mega_research_sub_agent.py`.
  - **F4**: `ObscuraScraper` added (Rust local headless-browser scraper, coexists with Jina). Spawns the local `obscura` binary via `asyncio.create_subprocess_exec`; auto-disables when the binary is missing. `OBSCURA_BIN` / `OBSCURA_STEALTH` / `OBSCURA_TIMEOUT` env vars documented in `.env.example`. 15 new mocked-subprocess + status-classification tests; 123 total.
  - **Tests**: 5 new tests for the registry pattern, plus updated tests for the new engine shape. All 100 tests pass.

## Recent Changes

- **Section A (A1–A7)**: All seven bug-class items completed. New shared module `searchie_utils.py` hosts `extract_first_json` and `sanitize_response_keys`. New `.env.example` and `.gitignore`. `.bak` file removed.

- **Section B (B1, B2, B3, B4, B6, B7)**: All six quick wins done; B5 deferred to F1.
  - **B1+B3**: tenacity `AsyncRetrying` wraps Tavily/Exa/Jina calls (3 attempts, exp backoff 0.5–5s). `resp.raise_for_status()` makes 5xx retryable. Jina timeout bumped 15s → 20s.
  - **B2**: yfinance validation parallelized via `ThreadPoolExecutor` (4 workers). Order preserved, invalid candidates logged and dropped.
  - **B4**: `SEARCHIE_TIMEOUT` env var (default 240). `SearchieResponse` gained optional `elapsed_seconds` field. Timeout payload now includes the actual elapsed time.
  - **B6**: migrated to `AsyncOpenAI`; `compress_with_model` is now a coroutine.
  - **B7**: per-sender `TokenBucketRateLimiter` in `server.py`; 429 returned when the bucket is empty. Configurable via `SEARCHIE_RATE_LIMIT_RPS` and `SEARCHIE_RATE_LIMIT_BURST`.

- **Section E (E1–E6)**: All six observability/ops items done.
  - **E1**: three health endpoints — `/health` (liveness), `/health/ready` (config validation, 200/503), `/health/probe` (LLM + yfinance deep probe, 200/503).
  - **E2**: Prometheus `/metrics` exposes `searchie_requests_total{sender,outcome}`, `searchie_request_duration_seconds{sender,outcome}`, `searchie_engine_failures_total{engine}`.
  - **E3**: optional JSON log formatter via `SEARCHIE_JSON_LOGS=1`.
  - **E4**: optional file tee via `SEARCHIE_LOG_FILE` env var.
  - **E5**: pinned `requirements.txt` with all runtime deps.
  - **E6**: comprehensive `README.md` with architecture diagram, quick start, env var reference, troubleshooting.

- **Section D (D3, D5)**: Two schema improvements done.
  - **D3**: new `facts_with_citations: list[{"text", "source_urls"}]` field (additive, backward compat). Compression prompt asks LLM to append `[N]` markers referencing discovered URLs. `_bind_citations()` strips markers and binds to source URLs. `consolidated_facts` preserved as plain string list for legacy callers.
  - **D5**: new `meta` field with per-engine status. `run_sweep` derives status from result dicts (heuristic: skipped/ok/failed/no_match/empty/error). `meta.engines` is attached by the CLI and exposed on the response.

- **Section C (C1)**: Query result cache.
  - **C1**: in-memory TTL cache, keyed by `sender|normalized_query`. `SEARCHIE_CACHE_TTL` (default 3600s, 0=disabled), `SEARCHIE_CACHE_MAX_SIZE` (default 1024, oldest-evicted at cap). Cache hit returns `elapsed_seconds=0.0` and `meta.cached=True`. No lock (asyncio single-threaded, dict updates atomic). New Prometheus counters: `searchie_cache_hits_total`, `searchie_cache_misses_total`; histogram `searchie_cache_size_entries`. Smoke test: 8s real research → 0.1s cache hit (~80× speedup).
  - **Tests**: 10 new tests in `tests/test_server.py` cover cache put/get, key generation, normalization, TTL, size cap eviction, and end-to-end /chat cache hits. All 93 tests pass.

## Recent Changes

- **Section A (A1–A7)**: All seven bug-class items completed. New shared module `searchie_utils.py` hosts `extract_first_json` and `sanitize_response_keys`. New `.env.example` and `.gitignore`. `.bak` file removed.

- **Section B (B1, B2, B3, B4, B6, B7)**: All six quick wins done; B5 deferred to F1.
  - **B1+B3**: tenacity `AsyncRetrying` wraps Tavily/Exa/Jina calls (3 attempts, exp backoff 0.5–5s). `resp.raise_for_status()` makes 5xx retryable. Jina timeout bumped 15s → 20s.
  - **B2**: yfinance validation parallelized via `ThreadPoolExecutor` (4 workers). Order preserved, invalid candidates logged and dropped.
  - **B4**: `SEARCHIE_TIMEOUT` env var (default 240). `SearchieResponse` gained optional `elapsed_seconds` field. Timeout payload now includes the actual elapsed time.
  - **B6**: migrated to `AsyncOpenAI`; `compress_with_model` is now a coroutine.
  - **B7**: per-sender `TokenBucketRateLimiter` in `server.py`; 429 returned when the bucket is empty. Configurable via `SEARCHIE_RATE_LIMIT_RPS` and `SEARCHIE_RATE_LIMIT_BURST`.

- **Section E (E1–E6)**: All six observability/ops items done.
  - **E1**: three health endpoints — `/health` (liveness), `/health/ready` (config validation, 200/503), `/health/probe` (LLM + yfinance deep probe, 200/503).
  - **E2**: Prometheus `/metrics` exposes `searchie_requests_total{sender,outcome}`, `searchie_request_duration_seconds{sender,outcome}`, `searchie_engine_failures_total{engine}`.
  - **E3**: optional JSON log formatter via `SEARCHIE_JSON_LOGS=1`.
  - **E4**: optional file tee via `SEARCHIE_LOG_FILE` env var.
  - **E5**: pinned `requirements.txt` with all runtime deps.
  - **E6**: comprehensive `README.md` with architecture diagram, quick start, env var reference, troubleshooting.

- **Section D (D3, D5)**: Two schema improvements done.
  - **D3**: new `facts_with_citations: list[{"text", "source_urls"}]` field (additive, backward compat). Compression prompt asks LLM to append `[N]` markers referencing discovered URLs. `_bind_citations()` strips markers and binds to source URLs. `consolidated_facts` preserved as plain string list for legacy callers.
  - **D5**: new `meta` field with per-engine status. `run_sweep` derives status from result dicts (heuristic: skipped/ok/failed/no_match/empty/error). `meta.engines` is attached by the CLI and exposed on the response.
  - **Tests**: added 8 new tests for D3 (citation binding edge cases) and D5 (engine status derivation). All 83 tests pass.
