# How to use Searchie

Searchie is a FastAPI-based research sub-agent for parallel multi-engine web search and deep scraping.

**Base URL**
```
http://localhost:21000
```

## Health checks

```bash
curl http://localhost:21000/health
curl http://localhost:21000/health/ready
curl http://localhost:21000/health/queue
```

## Chat / research request

POST `/chat` with JSON:
```json
{
  "sender": "your-sender-name",
  "query": "your research question"
}
```

Example:
```bash
curl -s -X POST http://localhost:21000/chat \
  -H "Content-Type: application/json" \
  -d '{"sender":"test","query":"your research question here"}'
```

Response fields you care about:
* `consolidated_facts` – synthesized facts
* `facts_with_citations` – facts with source URLs
* `contradictions_or_anomalies`
* `critical_links`
* `elapsed_seconds`
* `meta.engines`

## Read a single URL (no search or LLM)

Send one absolute HTTP(S) URL as `query`; the default `mode: "auto"` detects it:

```bash
curl -s http://localhost:21000/chat \
  -H 'Content-Type: application/json' \
  -d '{"sender":"test","query":"https://example.com/"}'
```

Read `page.content` for the complete extracted Markdown and `mode` to
distinguish `read` from `research`.
Use `mode: "read"` to require a URL, or `mode: "research"` to research a URL instead.
Questions containing URLs still use research. Bearer authentication, if configured,
and per-sender rate limits apply to both modes.

Direct reads use the existing Obscura → Jina scraper chain, so JavaScript
rendering works and research shares the same tooling. Obscura's private-network
blocking stays enabled for its own redirects and page subrequests; Searchie
additionally strips any `OBSCURA_ALLOW_PRIVATE_NETWORK` or proxy environment
variables from the read subprocess. URL validation (public addresses, ports 80/443,
no credentials) still applies before launch. This is **not** an OS-level browser
sandbox, and the hosted Jina fallback does not provide Searchie's network checks.

Defaults: 60s overall read deadline; 2 MiB output cap enforced while streaming;
full-page subprocesses are killed with their process group on exit, cancellation,
or oversized output. Oversized pages fail explicitly rather than returning a
partial page. Set `SEARCHIE_READ_ALLOW_JINA=0` for local-only reads, since the
Jina fallback sends the URL to a third party; Obscura's JS rendering handles most
pages. `page.final_url`, `title`, and `http_status` are null: the scraper
interface does not report redirects or status.

Read cache is separate: 300s TTL, 16 MiB serialized-content budget, per-sender
keys preserving URL path/query case. Identical concurrent reads share work.
At most 32 distinct pending reads, sharing existing scraper concurrency but not
research admission. Configure with `SEARCHIE_READ_TIMEOUT`,
`SEARCHIE_READ_MAX_BYTES`, `SEARCHIE_READ_CACHE_TTL`,
`SEARCHIE_READ_CACHE_BYTES`, and `SEARCHIE_READ_MAX_PENDING`.

Consumer tool handlers accept `page.content`. Their downstream model
context limits still apply; this release does not provide chunked reads or stored
artifacts. Use the API directly when you need the complete large response.

## Tips for good queries

* Be specific and technical. Searchie fans out to multiple web engines and scrapes pages.
* One question per request.
* Use sender names ≤128 chars. Unknown senders are normalized to "unknown".
* Rate limit is per-sender ~1 rps burst 5. In-flight deduplication means identical concurrent queries share work.
* Result cache TTL is 3600s. Repeating the same normalized query within an hour returns cached result instantly.

## Environment / config

Config via env vars, defaults:
* `SEARCHIE_RESEARCH_CONCURRENCY=2`
* `SEARCHIE_RESEARCH_QUEUE_TIMEOUT=60`
* `SEARCHIE_RATE_LIMIT_RPS=1.0`
* `SEARCHIE_CACHE_TTL=3600`

Logs and metrics:
* Metrics at `http://localhost:21000/metrics`
* Service runs as FastAPI: `uvicorn server:app --host 0.0.0.0 --port 21000`

That’s it. POST to `/chat` with sender + query and read `consolidated_facts`.
