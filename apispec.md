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
  "query": "The research topic or specific question to investigate."
}
```

### Single-URL reading

Optional `mode` is `auto` (default), `research`, or `read`. In auto mode, a
single absolute HTTP(S) URL routes to the existing Obscura → Jina scraper chain
instead of financial analysis, search engines, or LLM compression. Jina is the
fallback; disable it with `SEARCHIE_READ_ALLOW_JINA=0` for local-only reads.
`read` requires a URL; `research` forces the original pipeline. Mixed text plus
a URL stays research.

Read responses set `mode: "read"` and return the full extracted page content
via the existing Obscura → Jina scraper chain (with JavaScript rendering):

- `page.requested_url`; `page.final_url`, `page.title`, `page.http_status` are null
- `page.format`: `markdown`
- `page.content`: full extracted content, not a summary or 3000-character excerpt
- `page.scraper`: which scraper actually produced the content (e.g. `obscura`)
- `page.truncated`: false (no Searchie cut, not a completeness guarantee)
- `page.content_chars`, `page.fetched_at` (Unix timestamp)
- `critical_links`: requested URL
- `meta.llm_used`: false; `meta.scraper_attempts`: per-scraper attempt results;
  `meta.external_reader_used`: true when the Jina fallback ran; cache metadata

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
