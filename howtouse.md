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

## Deep research (iterative report mode)

For questions that need more than one pass, two options:

**Async job (recommended):** POST `/research` returns a `job_id` immediately;
poll `GET /research/{job_id}` for live progress (round, facts, sources) and
the finished report.

```bash
JOB=$(curl -s -X POST http://localhost:21000/research \
  -H 'Content-Type: application/json' \
  -d '{"sender":"test","query":"your deep research question"}' | jq -r .job_id)

curl -s http://localhost:21000/research/$JOB | jq .status,.progress
```

**Synchronous:** add `"mode": "deep"` to a `/chat` request (blocks for
minutes, bounded by `SEARCHIE_TIMEOUT`).

The run plans gap-driven queries each round (never repeating), scrapes only
new URLs, extracts facts with a permanent `[N]` citation index, and stops
when the reflector judges the topic covered or a budget cap fires
(`SEARCHIE_DEEP_MAX_ROUNDS`, `MAX_SECONDS`, `MAX_LLM_CALLS`, `MAX_URLS`).
The response carries `report_markdown` (fully cited), `sources`,
`rounds_used`, `stop_reason` — plus the classic fields for compatibility.

Per-request budget overrides: add `"max_rounds": N` and/or `"max_urls": N`
(POST /research or /chat mode=deep) for a quick shallow-deep pass — clamped to
the server's env ceilings, and non-default overrides get their own cache key.
State snapshots land in `research_runs/<run_id>.json` after each round.
Repeat deep queries are answered instantly from the deep result cache.
Crashed runs resume with `--resume <file>` (CLI) or `{"resume": "<run_id>"}`
on `POST /research`.

## Read a single URL (no search or LLM)

Send one absolute HTTP(S) URL as `query`; the default `mode: "auto"` detects it:

```bash
curl -s http://localhost:21000/chat \
  -H 'Content-Type: application/json' \
  -d '{"sender":"test","query":"https://example.com/"}'
```

Read `page.content` for the complete extracted Markdown and `mode` to
distinguish `read` from `research`. GitHub/Hugging Face blob pages are
fetched as raw text and PDFs/arXiv pages are extracted locally with
`pdftotext` before the browser chain is spent on them. Obscura read-mode dumps the rendered
HTML and runs the shared main-content cleaner (nav/header/footer/script
stripped, `<article>`/`<main>` preferred), so the body is article markdown
rather than chrome-wrapped rendering — `meta.content_cleaned: true` marks
this. When main-content extraction is too thin relative to the page, the
scraper chain falls through to the next scraper instead of returning chrome.
Use `mode: "read"` to require a URL, or `mode: "research"` to research a URL instead.
Questions containing URLs still use research. Bearer authentication, if configured,
and per-sender rate limits apply to both modes.

Direct reads use the existing PubMed/PMC API fast path (PMIDs and PMCIDs),
then the Obscura → Jina → archive.today → Wayback
scraper chain, so JavaScript rendering works and research shares the same
tooling. The archived-copy scrapers run only when both live-page scrapers
fail, and prepend a provenance note naming the snapshot source and timestamp
to the returned content.
Obscura's private-network
blocking stays enabled for its own redirects and page subrequests; Searchie
additionally strips any `OBSCURA_ALLOW_PRIVATE_NETWORK` or proxy environment
variables from the read subprocess. URL validation (public addresses, ports 80/443,
no credentials) still applies before launch. This is **not** an OS-level browser
sandbox, and the hosted Jina fallback does not provide Searchie's network checks.

Defaults: 90s overall read deadline (the four-scraper fallback chain needs the room); 2 MiB cap on the cleaned output (8 MiB on Obscura's raw HTML intermediate) enforced while streaming;
full-page subprocesses are killed with their process group on exit, cancellation,
or oversized output. Oversized pages fail explicitly rather than returning a
partial page. Set `SEARCHIE_READ_ALLOW_JINA=0` for local-only reads, since the
Jina fallback sends the URL to a third party; Obscura's JS rendering handles most
pages. The Wayback fallback sends the URL to web.archive.org when enabled
(default; set `SEARCHIE_ALLOW_WAYBACK=0` to keep reads strictly live-source);
the archive.today fallback likewise sends the URL to archive.ph/archive.today
(`SEARCHIE_ALLOW_ARCHIVETODAY=0` to disable). In read mode, Wayback can also
request an on-demand SPN2 capture of never-archived URLs when archive.org S3
keys are configured (`SPN_ACCESS_KEY`/`SPN_SECRET_KEY`; set
`SEARCHIE_SPN_ENABLED=0` to disable the rescue entirely).
`page.final_url`, `title`, and `http_status` are null: the scraper
interface does not report redirects or status.

Read cache is separate: 300s TTL, 16 MiB serialized-content budget, keyed by
URL alone (agents share cache entries and concurrent identical reads share one
fetch), preserving URL path/query case. Identical concurrent reads share work.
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
* Result cache TTL is 3600s. Repeating the same normalized query within an hour returns cached result instantly — from ANY sender (the cache key is the query, not the sender).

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
