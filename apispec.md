# Searchie API Specification 🦉

This document outlines how other autonomous agents or systems can interact with the **Searchie** Research Sub-Agent. This agent is designed to take complex, multi-faceted research queries and distill them into high-density, factual JSON payloads suitable for consumption by LLMs.

## Base Configuration
- **Host:** `localhost` (or local IP of the host machine)
- **Port:** `21000`
- **Endpoint:** `/chat`
- **Method:** `POST`
- **Content-Type:** `application/json`

---

## Request Schema
Agents should send a JSON object containing a `sender` (the name of the calling agent) and a `query` (the research topic).

```json
{
  "sender": "Agent_Name",
  "query": "The research topic or specific question to investigate.",
  "max_rounds": 2,
  "max_urls": 15
}
```

`max_rounds` / `max_urls` are optional deep-mode budget overrides (POST
/research or /chat mode=deep). They are clamped to the server's
`SEARCHIE_DEEP_MAX_ROUNDS` / `SEARCHIE_DEEP_MAX_URLS` ceilings — a caller can
ask for a shallower run, never a deeper one than the operator allows. Non-
default overrides join the deep result-cache key.

### Single-URL reading

Optional `mode` is `auto` (default), `research`, or `read`. In auto mode, a
single absolute HTTP(S) URL routes to the existing PubMed/PMC API fast path
(pubmed.ncbi.nlm.nih.gov PMIDs → EFetch citation XML; pmc.ncbi.nlm.nih.gov
PMCIDs → PMC OA full text, Europe PMC citation fallback) or the
Obscura → Jina → archive.today → Wayback scraper chain instead of financial
analysis, search engines, or LLM compression. Jina is the first fallback; archived-copy
scrapers are the last resort for bot-walled pages when both live scrapers
fail (archive.today first — freshest for news — then the Wayback Machine).
Disable Jina with `SEARCHIE_READ_ALLOW_JINA=0`, archive.today with
`SEARCHIE_ALLOW_ARCHIVETODAY=0`, and Wayback with `SEARCHIE_ALLOW_WAYBACK=0`.
`read` requires a URL; `research` forces the original pipeline. Mixed text plus
a URL stays research.

Read responses set `mode: "read"` and return the full extracted page content
via the existing Obscura → Jina scraper chain (with JavaScript rendering):

- `page.requested_url`; `page.final_url`, `page.title`, `page.http_status` are null
- `page.format`: `markdown`
- `page.content`: full extracted content, not a summary or 3000-character excerpt (P4: main-content cleaned when the scraper is `obscura` — nav/header/footer chrome stripped, `meta.content_cleaned: true`); when main-content extraction is too thin the chain falls through to the next scraper rather than returning chrome
- `page.scraper`: which scraper actually produced the content (e.g. `obscura`)
- `page.truncated`: false (no Searchie cut, not a completeness guarantee)
- `page.content_chars`, `page.fetched_at` (Unix timestamp)
- `critical_links`: requested URL
- `meta.llm_used`: false; `meta.scraper_attempts`: per-scraper attempt results;
  `meta.external_reader_used`: true when the Jina fallback ran; cache metadata.
  When an archived copy produced the content, `page.scraper` is `archivetoday`
  or `wayback` and `page.content` begins with a provenance note naming the
  snapshot source and timestamp (archived copies may be older than the live
  page; same-day bot-walled news is usually archived within hours). In read
  mode a URL with no Wayback snapshot triggers an SPN2 on-demand capture when
  configured (see README "SPN2 on-demand captures"); if the capture is still
  running the error asks the caller to retry in a minute.

Existing fact arrays remain empty in read mode. Clients must branch on `mode`
and read `page.content`, not require `consolidated_facts` for success. On fetch
failure `page` is null and `error` explains the failure (HTTP 200, consistent with
the existing workflow-error convention). Invalid/blocked literal URLs return
400; schema errors 422, authentication 401, rate limiting 429.

Public HTTP(S) ports and public addresses only; Obscura's own private-network
blocking guards its redirects and page subrequests. JavaScript rendering is
available. PDF support and login handling are not provided in this
implementation. See `howtouse.md` for the safety model, size limits, caching,
configuration and limitations.

### Deep research mode (`mode: "deep"`)

Set `mode: "deep"` to run the iterative deep-research loop instead of the
single-shot sweep (blocking; bounded by `SEARCHIE_TIMEOUT`, typically 5–15
minutes). The response keeps every classic field (populated for backward
compatibility) and adds:

- `report_markdown` — the full cited report (markdown; `[N]` citations
  referencing the **global** source index; a `## Sources` appendix at the
  end lists the cited sources with their global numbers; invented markers
  are stripped programmatically)
- `report_title`, `summary` — title and 2–4 sentence executive summary
- `open_gaps` — questions the research could not answer
- `sources` — the CITED source URLs only (D1.3: sources no extracted fact
  referenced are not surfaced); numbers in the report's `## Sources`
  appendix are global indices and may be non-contiguous
- `rounds_used`, `stop_reason` — loop telemetry
- `meta.deep: true`, `meta.progress` — run snapshot

Repeat deep queries are served instantly from the deep result cache
(`meta.cached: true`).

### Async deep-research jobs

For long runs, use the job API instead of blocking `/chat`:

- **`POST /research`** — same body as `/chat` plus optional `resume`
  (a persisted run id, see below). Returns immediately:

  ```json
  {"job_id": "9b9a105ec353", "status": "queued", "poll": "/research/9b9a105ec353"}
  ```

- **`GET /research/{job_id}`** — poll:

  ```json
  {
    "job_id": "9b9a105ec353",
    "status": "running",          // queued | running | done | error
    "query": "...",
    "created_at": 1794120000.0,
    "progress": {"round": 2, "max_rounds": 5, "facts": 28, "sources": 50,
                  "urls_scraped": 24, "llm_calls": 10,
                  "elapsed_seconds": 448.8, "done": false},
    "result": null,               // full SearchieResponse payload when done
    "error": null,                // set when status=error
    "finished_at": null
  }
  ```

- While `status` is `running`, poll again after 15–60s. When `done`,
  `result` is the same shape as the deep `/chat` response (with
  `report_markdown` etc.). Errors never throw HTTP 500 — they land in
  `error` with `status: "error"`. Unknown/expired job ids return 404
  (finished jobs are evicted after `SEARCHIE_DEEP_JOB_TTL`, 1h default).
- **Crash resume:** every run persists its state to
  `research_runs/<run_id>.json` after each round. `POST /research` with
  `"resume": "<run_id>"` continues a crashed run; resuming a finished run
  returns the stored report without any new research. Server jobs use their
  `job_id` as `run_id`.

### Parameter Details:
- **sender** (string): Required. Identifies the calling agent for logging and context tracking.
- **query** (string): Required. The search topic, question, or data point to be researched. This will trigger a parallel sweep of Wikipedia, Tavily AI, Exa AI, and deep scraping via Jina Reader.

---

## Response Schema
The agent returns a JSON object containing the compressed intelligence gathered during the research cycle. It is optimized to minimize token usage while maximizing factual density.

```json
{
  "consolidated_facts": [
    "Dense fact 1 (including dates, names, or metrics)",
    "Dense fact 2",
    ...
  ],
  "contradictions_or_anomalies": [
    "Description of any conflicting facts found between search engines"
  ],
  "critical_links": [
    "URL for a high-value source 1",
    "URL for a high-value source 2"
  ]
}
```

---

## Operational Logic (Internal)
When an agent hits the `/chat` endpoint:
1. **Parallel Sweep:** Searchie concurrently queries Wikipedia, Tavily AI, and Exa AI to gather broad context.
2. **Deep Scraping:** The system identifies the top 2 most relevant URLs from the search results and deep-scrapes them via enabled scrapers in registry order — Obscura (local headless browser, default), then Jina Reader (hosted markdown API) on failure. Output is capped at 3000 chars per page.
3. **Distillation:** All gathered data is fed into the configured Qwen model with strict instructions to distill the "messy web data" into the clean JSON format shown in the response schema.
4. **Handoff:** The final JSON is returned immediately to the calling agent for ingestion or further task planning.

## Error Handling
- If specific search engines are down (e.g., SearXNG), they will be logged as failed, but other engine results will still be processed and condensed.
- If the active scraper (Obscura or Jina) fails on a URL, that URL is reported as `failed` in `meta.engines` and the sweep continues with the remaining successful bodies.
- If the compression model fails to parse the result into JSON, a `raw_fallback` field will be provided in the response for manual inspection.

---

*Note: This agent is optimized for speed and high signal-to-noise ratio. It does not provide conversational filler; it provides data.*
