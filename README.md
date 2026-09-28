# Searchie 🦉

A specialized Research Sub-Agent that performs parallel multi-engine web search, deep scraping, and high-density data compression using a local LLM. Exposes a FastAPI endpoint for inter-agent communication.

## What it does

Given a research query, Searchie will:

1. **Run multiple search engines in parallel** — Wikipedia (background), Tavily (curated web), Exa (neural concept search).
2. **Deep-scrape the top URLs** via Obscura (local Rust headless browser, default) or Jina Reader (hosted markdown API, fallback). Returns clean markdown.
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

The LLM endpoint defaults to `http://localhost:8080/v1` (any OpenAI-compatible server). If you set `TAVILY_API_KEY` and/or `EXA_API_KEY`, those engines will be used; otherwise they're skipped with a warning and the sweep continues with the remaining engines.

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
| `/chat`        | POST   | Main research endpoint. Accepts `{sender, query, mode}`. A single http(s) URL query returns full page content (`mode: read`); other queries research (`mode: research`); force with `mode`. |
| `/health`      | GET    | Liveness probe. Always 200 if the process is up.       |
| `/health/ready`| GET    | Readiness probe. Checks config (API keys, LLM URL).    |
| `/health/probe`| GET    | Deep probe. Pings LLM + yfinance. 200/503.             |
| `/metrics`     | GET    | Prometheus metrics (request counts, latencies, etc.). |

## Environment variables

| Variable                     | Default                                  | Description                                          |
| ---------------------------- | ---------------------------------------- | ---------------------------------------------------- |
| `SEARCHIE_MODEL`            | `qwen3.6:27b-q6-mtp`                     | Model name to use for compression                   |
| `OPENAI_BASE_URL`            | `http://localhost:8080/v1`                | OpenAI-compatible endpoint                          |
| `OPENAI_API_KEY`             | `ollama`                                 | Placeholder is fine for local vLLM/llamacpp         |
| `TAVILY_API_KEY`             | *(empty)*                                | Tavily search API key. Engine skipped if empty.     |
| `EXA_API_KEY`                | *(empty)*                                | Exa neural search API key. Engine skipped if empty.  |
| `OBSCURA_BIN`                | `~/searchie/.bin/obscura`               | Path to local Obscura binary. Scraper auto-disables if missing/unexecutable. |
| `OBSCURA_STEALTH`            | `1`                                      | Set to `1` to pass `--stealth` to Obscura (anti-fingerprint + tracker blocking + clears Cloudflare basic challenge). |
| `OBSCURA_TIMEOUT`            | `20`                                     | Per-page navigation timeout in seconds.                |
| `SEARCHIE_HOST`             | `0.0.0.0`                                | Server bind address                                  |
| `SEARCHIE_PORT`             | `21000`                                  | Server bind port                                     |
| `SEARCHIE_RATE_LIMIT_RPS`   | `1.0`                                    | Per-sender sustained request rate (req/s)            |
| `SEARCHIE_RATE_LIMIT_BURST` | `5`                                      | Per-sender burst capacity                            |
| `SEARCHIE_TIMEOUT`          | `240`                                    | Hard ceiling on sub-agent call (seconds)             |
| `SEARCHIE_CACHE_TTL`        | `3600`                                   | TTL for the in-memory result cache (seconds, 0=off) |
| `SEARCHIE_CACHE_MAX_SIZE`   | `1024`                                   | Max entries in the result cache (oldest evicted)     |
| `SEARCHIE_READ_TIMEOUT`     | `60`                                     | Direct URL read deadline (seconds)                   |
| `SEARCHIE_READ_MAX_BYTES`   | `2097152`                                | Full-page output cap, enforced while streaming (bytes) |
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
- **Result cache**: identical `(sender, query)` pairs within `SEARCHIE_CACHE_TTL` are served from memory instead of re-running the full sweep. Cache hits return `elapsed_seconds=0.0` and `meta.cached=True` so callers can distinguish them. In our smoke tests this is an ~80× speedup (8s → 0.1s for the same query).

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

123 tests total, all run in <5s for the unit tests. The 5 integration tests in
`tests/test_server.py` (TestQueryCache + TestAgentSingleton) hit the live
`/chat` endpoint and require a reachable LLM + Wikipedia + Obscura binary;
they take ~4 minutes combined when run sequentially.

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
The sub-agent subprocess exceeded `SEARCHIE_TIMEOUT` (default 240s). Either increase the timeout:
```bash
SEARCHIE_TIMEOUT=600 .venv/bin/python server.py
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
├── server.py                       # FastAPI entry point
├── mega_research_sub_agent.py      # CLI / library — research loop + engine registry
├── financial_data.py               # yfinance + ticker detection
├── searchie_utils.py              # Shared: JSON extraction, key normalization
├── requirements.txt                # Pinned dependencies
├── .env.example                    # Env var template (copy to .env)
├── .gitignore
├── roadmap.md                      # Internal roadmap + improvement plan
├── apispec.md                      # API contract (legacy)
├── tests/
│   ├── test_searchie_utils.py     # 25 tests
│   ├── test_financial_data.py      # 19 tests
│   ├── test_server.py              # 28 tests
│   └── test_mega_research_sub_agent.py  # 34 tests
└── .venv/                          # Local Python venv (gitignored)
```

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

The deep-scrape phase uses the **first enabled scraper** in registry
order. Obscura is registered before Jina, so when the Obscura binary is
present Obscura runs and Jina is bypassed. When Obscura isn't installed
the scraper auto-disables and Jina takes over (provided
`JINA_API_KEY` is set; otherwise the sweep skips the deep-scrape phase
entirely).

| Scraper  | Env var (or path) | Auth          | Notes |
|----------|-------------------|---------------|-------|
| Obscura  | `OBSCURA_BIN`     | none (local)  | Rust headless browser. ~85ms page loads, JS rendered, optional `--stealth` for bot-protected sources. |
| Jina     | `JINA_API_KEY`    | API key in URL| Hosted markdown API. Used as fallback when Obscura is missing. |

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
