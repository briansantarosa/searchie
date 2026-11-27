# Searchie 🦉

A specialized Research Sub-Agent that performs parallel multi-engine web search, deep scraping, and high-density data compression using a local LLM. Exposes a FastAPI endpoint for inter-agent communication.

Two research modes: the classic **single-shot sweep** (one query → one compressed payload) and **deep research** (`mode: "deep"` / `POST /research`) — an iterative plan/search/extract/reflect loop that keeps chasing gaps until its sources are exhausted or budget caps fire, then writes a full cited report. Design: [deepplan.md](deepplan.md).

## What it does

Given a research query, Searchie will:

1. **Run multiple search engines in parallel** — Wikipedia (background), Tavily (curated web), Exa (neural concept search).
2. **Deep-scrape the top URLs** via the PubMed/PMC official-API fast path (D5: EFetch citation XML for PMIDs, PMC OA full text for open-access PMCIDs), Obscura (local Rust headless browser, default), Jina Reader (hosted fallback), archive.today (fresh archived copies), or the Wayback Machine (archived copy, last resort). Returns clean markdown.
3. **Compress everything** with a local LLM (Qwen-class by default) into a small JSON payload:
   ```json
   {
     "consolidated_facts": ["5-7 dense sentences with dates, names, metrics"],
     "contradictions_or_anomalies": ["conflicting facts between engines, or []"],
     "critical_links": ["top 5 high-value source URLs"],
     "elapsed_seconds": 12.4
   }
   ```
4. **Return** the payload to the calling agent for ingestion or further planning.

There's also a fast-path for **financial queries** (e.g. "AAPL stock this month"): ticker detection runs first, yfinance pulls historical price data, and that context is fed into the LLM compression step.

For questions that deserve more than one pass, **deep research mode** (`mode: "deep"` or `POST /research`) wraps the same sub-agent in an iterative controller: plan gap-driven queries → sweep → scrape only NEW URLs → extract facts with a global citation index → reflect — repeating until the reflector judges the topic covered or a budget cap fires, then a full markdown report. See [Deep research mode](#deep-research-mode).

## Architecture

F1 collapsed the previous subprocess-per-request model into an in-process
worker. The server holds a singleton `MegaResearchSubAgent` that persists
across requests — persistent `AsyncOpenAI` client, persistent aiohttp
session, shared result cache.

```
┌──────────────────┐    POST /chat     ┌───────────────────────────────┐
│  Calling agent   │ ───────────────▶  │  server.py (FastAPI)          │
│  (Memorosa, etc) │                   │   - rate limit                │
└──────────────────┘   ◀───── JSON ─── │   - result cache (C1)         │
                                        │   - /health, /metrics, /chat  │
                                        └──────────────┬────────────────┘
                                                       │ in-process call
                                                       ▼
                          ┌─────────────────────────────────────┐
                          │ MegaResearchSubAgent (singleton)    │
                          │  - Wikipedia + Tavily + Exa         │
                          │  - PubMed/PMC API fast path (D5)    │
                          │  - Obscura | Jina deep scrape (F3)  │
                          │  - AsyncOpenAI → your LLM           │
                          │  - tenacity retries on 5xx/timeout  │
                          │  - per-fact citations (D3)          │
                          └─────────────────┬───────────────────┘
                                            │
                          ┌─────────────────┴──────────────────┐
                          │ financial_data.py (short-circuit)  │
                          │  - regex + name-hint ticker detect │
                          │  - parallelized yfinance fetch     │
                          │  - format context block            │
                          └────────────────────────────────────┘
```

Deep research mode (`mode: "deep"` / `POST /research`) wraps the same
sub-agent in an iterative controller (`deep_research.py`):

```
┌──────────────────── DeepResearchController: one round ──────────────┐
│ 1. LLM plans 2–4 gap-driven queries (never repeats an issued query) │
│ 2. Queries sweep IN PARALLEL (discovery only, scrape_top=0);        │
│    structured hits (title/snippet/published) flow to the controller │
│ 3. Scrape selection is consensus-ranked (D1.1): topic seeds first,  │
│    extractor-hop URLs, cross-query consensus, snippet-overlap,      │
│    forward engine rank — capped PER ROUND; bot-walled hosts with    │
│    2+ refusals are skipped; Wikipedia pages are never scraped       │
│    (their API text arrives free via hits); failed scrapes are       │
│    rescued by their engine snippet                                  │
│ 4. Incremental extractor (pages batched) → new facts w/ [N]         │
│    citations against the global source index; corroboration counted │
│ 5. Reflector: sufficient? (advisory — mechanical caps are backstop) │
└──────────────────────────┬──────────────────────────────────────────┘
          ↑ repeat until a stop condition fires ↓
   stop conditions: reflector sufficient · 2 factless rounds ·
   max_rounds · max_seconds · max_llm_calls · max_urls · no new queries
          ↓
   full markdown report (cited-only global-indexed source list + in-
   report appendix; hallucinated [N] markers stripped; zero-fact runs
   skip the writer) + state snapshot persisted to research_runs/
```

The CLI (`python mega_research_sub_agent.py --topic "..."`) is preserved
for standalone use; the same `run_research()` function is the public
entry point used by both the CLI and the server.

Shared utilities live in [`searchie_utils.py`](searchie_utils.py): robust
JSON extraction from LLM output, and case-insensitive key normalization
for the response schema.

## Quick start

### 1. Install

```bash
# Clone into a sibling dir of your other agents
cd ~/searchie

# Create venv and install deps
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

### 2. Configure

```bash
cp .env.example .env
# Edit .env and set:
#   TAVILY_API_KEY  — get from https://tavily.com
#   EXA_API_KEY     — get from https://exa.ai
#   OPENAI_BASE_URL — your vLLM / Ollama / OpenAI-compatible endpoint
#   OPENAI_API_KEY  — placeholder is fine for local vLLM
```

The LLM endpoint and model are **required configuration** — Searchie refuses
to start without them (no silent fallbacks since 2026-11-26; the old defaults
predated the current endpoint). Any OpenAI-compatible server works. If you
set `TAVILY_API_KEY` and/or `EXA_API_KEY`, those engines will be used;
otherwise they're skipped with a warning and the sweep continues with the
remaining engines.

### 3. Run

```bash
.venv/bin/python server.py
```

The server listens on `0.0.0.0:21000` by default. Override with `SEARCHIE_HOST` and `SEARCHIE_PORT` env vars.

### 4. Call it

```bash
curl -X POST http://localhost:21000/chat \
  -H "Content-Type: application/json" \
  -d '{"sender": "my-agent", "query": "recent developments in CRISPR gene therapy 2025"}'
```

For financial queries:

```bash
curl -X POST http://localhost:21000/chat \
  -H "Content-Type: application/json" \
  -d '{"sender": "my-agent", "query": "$AAPL price this month"}'
```

## API

See [`apispec.md`](apispec.md) for the full schema. Summary:

| Endpoint       | Method | Purpose                                                |
| -------------- | ------ | ------------------------------------------------------ |
| `/chat`        | POST   | Main research endpoint. Accepts `{sender, query, mode}`. A single http(s) URL query returns full page content (`mode: read`); other queries research (`mode: research`); `mode: deep` runs the iterative deep-research loop synchronously. |
| `/research`    | POST   | Start an **async deep-research job**; returns `{job_id}` immediately. Accepts `{sender, query, resume?, max_rounds?, max_urls?}` (budget overrides clamped to env ceilings). Repeat queries are served instantly from the deep result cache. |
| `/research/{job_id}` | GET | Poll a deep job: live progress while running, full report when done. |
| `/health`      | GET    | Liveness probe. Always 200 if the process is up.       |
| `/health/ready`| GET    | Readiness probe. Checks config (API keys, LLM URL).    |
| `/health/probe`| GET    | Deep probe. Pings LLM + yfinance. 200/503.             |
| `/metrics`     | GET    | Prometheus metrics (request counts, latencies, etc.). |

## Environment variables

| Variable                     | Default                                  | Description                                          |
| ---------------------------- | ---------------------------------------- | ---------------------------------------------------- |
| `SEARCHIE_MODEL`            | _(required)_                              | Model name to use for compression                   |
| `OPENAI_BASE_URL`            | _(required)_                          | OpenAI-compatible endpoint                          |
| `OPENAI_API_KEY`             | _(required; any string for local proxies)_ | API key for the endpoint                       |
| `OPENAI_API_KEY`             | `ollama`                                 | Placeholder is fine for local vLLM/llamacpp         |
| `SEARCHIE_OPENAI_TIMEOUT`    | `240`                                    | Per-attempt Qwen/OpenAI-compatible request timeout (seconds) |
| `TAVILY_API_KEY`             | *(empty)*                                | Tavily search API key. Engine skipped if empty.     |
| `EXA_API_KEY`                | *(empty)*                                | Exa neural search API key. Engine skipped if empty.  |
| `OBSCURA_BIN`                | `~/searchie/.bin/obscura`               | Path to local Obscura binary. Scraper auto-disables if missing/unexecutable. |
| `OBSCURA_STEALTH`            | `1`                                      | Set to `1` to pass `--stealth` to Obscura (anti-fingerprint + tracker blocking + clears Cloudflare basic challenge). |
| `OBSCURA_TIMEOUT`            | `20`                                     | Per-page navigation timeout in seconds.                |
| `SEARCHIE_HOST`             | `0.0.0.0`                                | Server bind address                                  |
| `SEARCHIE_PORT`             | `21000`                                  | Server bind port                                     |
| `SEARCHIE_RATE_LIMIT_RPS`   | `1.0`                                    | Per-sender sustained request rate (req/s)            |
| `SEARCHIE_RATE_LIMIT_BURST` | `5`                                      | Per-sender burst capacity                            |
| `SEARCHIE_TIMEOUT`          | `1200`                                   | Hard ceiling on the entire research workflow (seconds) |
| `SEARCHIE_DEEP_MAX_ROUNDS`  | `5`                                      | Deep mode: max research rounds per run |
| `SEARCHIE_DEEP_MAX_SECONDS` | `900`                                    | Deep mode: wall-clock budget per run (keep below `SEARCHIE_TIMEOUT`) |
| `SEARCHIE_DEEP_MAX_LLM_CALLS` | `40`                                   | Deep mode: max LLM calls per run (plan/extract/reflect/condense/report) |
| `SEARCHIE_DEEP_MAX_URLS`    | `30`                                     | Deep mode: max URLs deep-scraped per run |
| `SEARCHIE_DEEP_QUERIES_PER_ROUND` | `3`                                | Deep mode: queries the planner proposes per round |
| `SEARCHIE_DEEP_SCRAPES_PER_ROUND` | `8`                                | Deep mode: max URLs scraped per round (consensus-ranked) |
| `SEARCHIE_RAW_TEXT_MAX_BYTES` | `4194304`                              | Byte cap for GitHub/HF raw-text fast-path fetches |
| `SEARCHIE_PDF_MAX_BYTES`      | `10485760`                             | Byte cap for PDF downloads before local pdftotext extraction |
| `SEARCHIE_PUBMED_SCRAPER`     | `1`                                    | PubMed/PMC official-API fast path (EFetch citations, PMC OA full text); `0` disables |
| `SEARCHIE_PUBMED_MAX_BYTES`   | `2097152`                              | Byte cap per PubMed/PMC API response body |
| `SEARCHIE_DEEP_PERSIST`     | `1`                                      | Deep mode: persist run state to `research_runs/` after each round (0=off) |
| `SEARCHIE_DEEP_RUN_DIR`     | `<project>/research_runs`                | Deep mode: where run snapshots are written |
| `SEARCHIE_DEEP_JOB_TTL`     | `3600`                                   | Deep jobs: how long finished job records stay pollable (seconds) |
| `SEARCHIE_DEEP_JOB_MAX`     | `200`                                    | Deep jobs: max job records before oldest finished are evicted |
| `SEARCHIE_CACHE_TTL`        | `3600`                                   | TTL for the in-memory result cache (seconds, 0=off) |
| `SEARCHIE_CACHE_MAX_SIZE`   | `1024`                                   | Max entries in the result cache (oldest evicted)     |
| `SEARCHIE_SCRAPE_TOP`       | `3`                                      | URLs deep-scraped per single-shot sweep (Wikipedia excluded, engines interleaved) |
| `SEARCHIE_DEEP_CONCURRENCY` | `1`                                      | Dedicated deep-job admission slots (separate from /chat) |
| `SEARCHIE_DEEP_QUEUE_TIMEOUT` | `900`                                  | Seconds a queued deep job waits for a deep slot      |
| `SEARCHIE_READ_TIMEOUT`     | `60`                                     | Direct URL read deadline (seconds)                   |
| `SEARCHIE_READ_MAX_BYTES`   | `2097152`                                | Full-page output cap, enforced while streaming (bytes) |
| `SEARCHIE_READ_MAX_HTML_BYTES` | `8388608`                              | Byte budget for Obscura's raw HTML intermediate (before main-content cleaning) |
| `SEARCHIE_READ_CACHE_TTL`   | `300`                                    | Read cache TTL (seconds, 0=off)                      |
| `SEARCHIE_READ_CACHE_BYTES` | `16777216`                               | Read cache serialized-content budget (bytes)         |
| `SEARCHIE_READ_MAX_PENDING` | `32`                                     | Max distinct in-flight page reads                    |
| `SEARCHIE_READ_ALLOW_JINA`  | `1`                                      | Set `0` for local-only reads (Jina is hosted)        |
| `SEARCHIE_JSON_LOGS`        | `0`                                      | Set to `1` for JSON-formatted logs                   |

## Observability

- **Logs** go to stderr in plain text by default. Set `SEARCHIE_JSON_LOGS=1` for JSON output (Loki/ELK/Datadog friendly).
- **Metrics** at `/metrics` (Prometheus format). Exposed families:
  - `searchie_requests_total{sender, outcome}` — counts by outcome (success/error/timeout/rate_limited/cache_hit)
  - `searchie_request_duration_seconds{sender, outcome}` — latency histogram
  - `searchie_engine_failures_total{engine}` — engine failure counts (after retries)
  - `searchie_cache_hits_total{sender}` / `searchie_cache_misses_total{sender}` — cache effectiveness
  - `searchie_cache_size_entries` — current cache size (histogram)
- **Health** endpoints cover liveness, readiness (config), and deep probe (LLM + yfinance).
- **Result cache**: identical normalized queries within `SEARCHIE_CACHE_TTL` are served from memory instead of re-running the full sweep — the key is the query alone (2026-11-25: sender dropped, so different agents share cache entries and in-flight work). Cache hits return `elapsed_seconds=0.0` and `meta.cached=True` so callers can distinguish them. In our smoke tests this is an ~80× speedup (8s → 0.1s for the same query).

## Tests

```bash
# Run all tests
for f in tests/test_*.py; do
  .venv/bin/python "$f"
done

# Or one at a time
.venv/bin/python tests/test_searchie_utils.py
.venv/bin/python tests/test_financial_data.py
.venv/bin/python tests/test_mega_research_sub_agent.py
# Integration tests below hit the live LLM + Obscura + Wikipedia;
# skip them in CI by leaving OBSCURA_BIN unset.
.venv/bin/python tests/test_server.py
```

376 tests total across 8 files (unit tests run in well under 10s; the live
integration tests in `tests/test_server.py` hit the real LLM, Wikipedia and
Obscura and take a few minutes). The deep-research controller is fully
unit-tested with fake LLM/engine doubles (`tests/test_deep_research.py`).

## Troubleshooting

### "Address already in use" on port 21000
```bash
lsof -i :21000
kill <PID>
```
Or set `SEARCHIE_PORT=21099` to use a different port.

### "pydantic_core ABI mismatches" / `ModuleNotFoundError` at startup
The Hermes sandbox sometimes injects a Python 3.11 `site-packages` into the Searchie venv. The `__main__` block in `server.py` unsets `PYTHONPATH` before launching uvicorn to prevent this. If you launch via another mechanism (e.g. systemd, supervisord), make sure the env is clean:
```bash
unset PYTHONPATH
.venv/bin/python server.py
```

### "Search timed out (Ns)" response
The entire workflow exceeded `SEARCHIE_TIMEOUT` (default 1200s). Qwen compression calls have a separate per-attempt `SEARCHIE_OPENAI_TIMEOUT` (default 240s). Increase the relevant limit if needed:
```bash
SEARCHIE_TIMEOUT=1800 SEARCHIE_OPENAI_TIMEOUT=360 .venv/bin/python server.py
```
…or check whether the LLM endpoint is reachable. Hit `/health/probe` to verify.

### "Rate limit exceeded" (HTTP 429)
The sender's bucket is empty. Bump the limits:
```bash
SEARCHIE_RATE_LIMIT_RPS=5.0 SEARCHIE_RATE_LIMIT_BURST=20 .venv/bin/python server.py
```

### Tavily/Exa engines skipped (warning in logs)
Set the corresponding env var in your environment or `.env`:
```
TAVILY_API_KEY=tvly-...
EXA_API_KEY=...
```
The sweep continues with the remaining engines; you just lose that source's signal.

### "LLM output contained no parseable JSON object"
The local model returned something the parser couldn't handle. Check the `raw_fallback` field in the response for the raw text. If it's markdown-wrapped JSON with stray prose, this is a known issue with the current compression prompt — open a ticket.

## Layout

```
searchie/
├── server.py                       # FastAPI entry point (+ deep job endpoints)
├── mega_research_sub_agent.py      # CLI / library — research loop + engine registry
├── deep_research.py                # Deep-research controller (iterative loop + CLI)
├── deepplan.md                     # Deep-mode design doc + implementation chunks
├── financial_data.py               # yfinance + ticker detection
├── searchie_utils.py              # Shared: JSON extraction, key normalization
├── research_runs/                  # Deep-run state snapshots (gitignored)
├── requirements.txt                # Pinned dependencies
├── .env.example                    # Env var template (copy to .env)
├── .gitignore
├── roadmap.md                      # Internal roadmap + improvement plan
├── apispec.md                      # API contract (legacy)
├── tests/
│   ├── test_searchie_utils.py     # 25 tests
│   ├── test_financial_data.py      # 19 tests
│   ├── test_server.py              # 160 tests
│   ├── test_deep_research.py      # 52 tests
│   ├── test_mega_research_sub_agent.py  # 51 tests
│   ├── test_page_reader.py         # 15 tests
│   ├── test_archive_today_scraper.py    # 19 tests
│   └── test_wayback_scraper.py     # 35 tests
└── .venv/                          # Local Python venv (gitignored)
```

## Deep research mode

Single-shot sweeps compress everything into 5–7 facts. When a question needs
breadth and follow-up, deep research mode runs an **iterative loop** that
keeps searching as it learns:

1. **Plan** — the LLM sees a summary of what's already known (never the raw
   transcript) plus the list of already-issued queries, and proposes 2–4
   gap-driven queries.
2. **Sweep** — each query fans out to the engines (discovery only; scraping
   happens once, centrally).
3. **Scrape** — only NEW urls are scraped, capped per round and per run.
   Discovered-but-unscraped URLs pool across rounds; failures are never
   retried.
4. **Extract** — an incremental extractor pulls only facts *not already
   known*, each tied to the permanent global citation index. Repeat facts
   bump a corroboration count instead of duplicating.
5. **Reflect** — the LLM judges whether the topic is covered (advisory;
   mechanical budget caps are the real backstop). Its missing questions seed
   the next round's planning.

The loop stops on: reflector *sufficient*, 2 consecutive factless rounds,
no new queries, or any budget cap (`SEARCHIE_DEEP_MAX_ROUNDS`, `MAX_SECONDS`,
`MAX_LLM_CALLS`, `MAX_URLS`). Whatever stops it, a report is always written —
with a mechanical fallback report if even the report LLM call fails.

Integrity guarantees (D1.3): extraction may only cite the sources of the
pages it actually read; the report writer only sees cited sources; invented
`[N]` markers are stripped; a zero-fact run skips the report writer entirely
(nothing citable = no LLM-written prose); the report carries a global-indexed
`## Sources` appendix so every `[N]` resolves.

Source coverage (D2): arXiv abs/pdf/html variants collapse to one slot
(the full-text HTML form is fetched); GitHub/Hugging Face blob pages are
fetched as raw text (no browser chrome); PDFs are downloaded and extracted
locally with `pdftotext`; bot-walled pages contribute their search-engine
snippet as a clearly-marked excerpt instead of disappearing.

### Using it

Synchronous (blocking, bounded by `SEARCHIE_TIMEOUT`):

```bash
curl -s -X POST http://localhost:21000/chat \
  -H "Content-Type: application/json" \
  -d '{"sender":"my-agent","query":"solid-state battery commercialization 2026","mode":"deep"}'
```

Async (recommended — runs take minutes):

```bash
# Kick off a job
JOB=$(curl -s -X POST http://localhost:21000/research \
  -H "Content-Type: application/json" \
  -d '{"sender":"my-agent","query":"solid-state battery commercialization 2026"}' \
  | jq -r .job_id)

# Poll: live progress (round, facts, sources) then the full result
curl -s http://localhost:21000/research/$JOB | jq .status,.progress
```

CLI (standalone, no server):

```bash
.venv/bin/python deep_research.py --topic "..." --max-rounds 3
.venv/bin/python deep_research.py --topic "..." --resume research_runs/<run_id>.json
```

### Deep-mode response fields

Everything the classic response has, plus:

| Field              | Meaning                                                       |
|--------------------|---------------------------------------------------------------|
| `report_markdown`  | The full report; every claim cited `[N]`                      |
| `report_title`, `summary`, `open_gaps` | Report metadata                           |
| `sources`          | All source URLs; index i = citation `[i+1]` (programmatic — never LLM-generated) |
| `rounds_used`, `stop_reason` | Loop telemetry                                      |
| `consolidated_facts`, `contradictions_or_anomalies`, `critical_links` | Populated for backward compatibility with existing consumers |

The `GET /research/{job_id}` `result` is the same payload; while running,
`progress` carries a live snapshot (`round`, `facts`, `sources`,
`urls_scraped`, `llm_calls`, `elapsed_seconds`).

### Persistence, resume, caching

- Every run writes `research_runs/<run_id>.json` after each round. Server
  jobs use their `job_id` as `run_id`.
- `--resume <file>` (CLI) or `{"resume": "<run_id>"}` on `POST /research`
  continues a crashed run from its snapshot; resuming a finished run returns
  the stored report with zero new LLM/engine calls.
- Finished deep results land in the result cache under
  `query|deep` (non-default per-request budget overrides join the key), so
  repeating the same deep query is answered instantly (`meta.cached: true`).
- Job records poll for `SEARCHIE_DEEP_JOB_TTL` (1h default) after finishing.
  Job registry and result cache are in-memory: a server restart clears them,
  but the disk snapshots survive — `resume` is the recovery path.

## Search engines and scrapers

Searchie has two pluggable registries: **search engines** (URL discovery)
and **scrapers** (URL → markdown body for the LLM context block). The
F2/F3 design means a new backend is a one-file change in either registry.

### Search engines

The first is always on (no API key needed); the others are opt-in via
env vars. When an engine is disabled, it's skipped from the sweep and
reported as `status="skipped"` in the response's `meta.engines`.

| Engine    | Env var           | Auth header               | Sign-up |
|-----------|-------------------|---------------------------|---------|
| Wikipedia | (none — always on) | n/a                       | n/a |
| Tavily    | `TAVILY_API_KEY`  | `api_key` in JSON body    | https://tavily.com |
| Exa       | `EXA_API_KEY`     | `x-api-key` header        | https://exa.ai |
| Brave     | `BRAVE_API_KEY`   | `X-Subscription-Token`    | https://brave.com/search/api/ |

### Scrapers

The deep-scrape phase walks the enabled scrapers in registry order and
uses the first one that returns usable content (F3 fallback chain).
Obscura is registered before Jina; archive.today comes before Wayback
(its crawlers index bot-walled news faster than the IA, so same-day
captures land there first), and Wayback is last, so the chain is
**Obscura → Jina → archive.today → Wayback**. When the Obscura binary
isn't installed it auto-disables and Jina takes over (provided
`JINA_API_KEY` is set). The archived-copy scrapers only fire when the
live-page scrapers fail — e.g. bot-walled domains like Reuters that
CAPTCHA-gate Obscura and r.jina.ai alike.

| Scraper  | Env var (or path) | Auth          | Notes |
|----------|-------------------|---------------|-------|
| Obscura  | `OBSCURA_BIN`     | none (local)  | Rust headless browser. ~85ms page loads, JS rendered, optional `--stealth` for bot-protected sources. |
| Jina     | `JINA_API_KEY`    | API key in URL| Hosted markdown API. Used as fallback when Obscura is missing. |
| archive.today | `SEARCHIE_ALLOW_ARCHIVETODAY` | none | Unofficial `/newest/<url>` API on the archive.ph/archive.today mirrors. Fresher than the IA for news; its own bot-guard CAPTCHAs aggressively (IP-reputation dependent) and failures fall through honestly. |
| Wayback  | `SEARCHIE_ALLOW_WAYBACK` | none   | Internet Archive copy via the CDX API. Last resort; prepends a provenance note with the snapshot timestamp. **SPN2 rescue**: in read mode with S3 keys configured, a URL with no snapshot at all triggers an on-demand capture (see below). |

### SPN2 on-demand captures (read mode only)

When a *page read* reaches Wayback and the CDX API shows no snapshot at
all, Searchie can ask the Internet Archive to capture the page right now
([Save Page Now 2](https://archive.org/account/s3.php)). It needs free
archive.org S3 keys (`SPN_ACCESS_KEY`/`SPN_SECRET_KEY`); without keys the
rescue is inert. The capture is polled for up to `SPN_CAPTURE_WAIT`
seconds (default 20): if it completes, the fresh snapshot is read
immediately; if it is still running, the error message says to retry in
a minute — the capture persists server-side, so the second read
succeeds. Research sweeps never trigger captures (side effects belong to
explicit page reads only), and targets can refuse the IA fetcher (Reuters
401s it) — those failures surface SPN2's own message honestly.

Bot-wall challenge interstitials (Jina's CAPTCHA stub, Obscura's rendered
Cloudflare challenge page) are classified as failures, not content, so the
chain keeps falling through to the next scraper. The classifier matches only
known scraper/CDN-authored marker strings in short bodies — no general
content-length heuristics.

Install Obscura:

```bash
cd ~/searchie
mkdir -p .bin && cd .bin
curl -LO https://github.com/h4ckf0r0day/obscura/releases/latest/download/obscura-x86_64-linux.tar.gz
tar xzf obscura-x86_64-linux.tar.gz
./obscura fetch https://example.com --dump text --quiet   # smoke test
```

## Adding a new engine or scraper (F2/F3)

Both registries follow the same pattern. The base classes live in
`mega_research_sub_agent.py`:

```python
from mega_research_sub_agent import (
    SearchEngine, Scraper, EngineResult,
    register_search_engine, register_scraper,
)

# New search engine (URL discovery):
@register_search_engine
class MyEngine(SearchEngine):
    name = "myengine"
    @property
    def enabled(self):
        return bool(MY_KEY)
    async def search(self, session, topic):
        return EngineResult(name=self.name, urls=[...], raw_text="...", status="ok")

# New scraper (URL → markdown body):
@register_scraper
class MyScraper(Scraper):
    name = "myscraper"
    @property
    def enabled(self):
        return True
    async def scrape(self, session, url):
        # Return the page body on success, or a string starting with
        # "Failed to scrape" on failure so _derive_engine_status can
        # classify it. Capped at 3000 chars to match Jina/Obscura.
        return body[:3000]
```

That's it. The next `run_sweep` picks the new backend up automatically.
No changes to `server.py`, no changes to the LLM compression prompt, no
changes to the URL collection logic. The scraper that actually runs
is the **first enabled** one in registry order — Obscura before Jina
today, so Obscura is preferred when present.

## License

MIT — see [LICENSE](LICENSE).
