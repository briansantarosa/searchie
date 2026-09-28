import os
import sys
import json
import re
import argparse
import asyncio
import aiohttp
import wikipediaapi
import logging
from dataclasses import dataclass, field
from typing import Optional, Protocol
from openai import AsyncOpenAI
from tenacity import (
    AsyncRetrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
    before_sleep_log,
)

# Configure logging at the top level to prevent NameError in main block
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger("MegaResearchSubAgent")

# Shared utilities (robust JSON extraction from LLM output)
import searchie_utils  # noqa: E402
from scraper_output import (
    bounded_process_output, public_browser_env, read_bounded, stop_process_group,
)

# --- Configuration & Setup ---
# All sensitive values come from environment variables. See .env.example.
# Defaults are non-secret placeholders so the script can still load when keys
# are missing — the affected engines will simply be skipped with a warning.
MODEL_NAME = os.environ.get("SEARCHIE_MODEL", "qwen3.6:27b-q6-mtp")
OPENAI_BASE_URL = os.environ.get("OPENAI_BASE_URL", "http://localhost:8080/v1")
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "ollama")  # vLLM/llamacpp proxy accepts any string
TAVILY_KEY = os.environ.get("TAVILY_API_KEY", "")
EXA_KEY = os.environ.get("EXA_API_KEY", "")

# F3: Obscura local headless-browser scraper. The binary is downloaded into
# ~/searchie/.bin/obscura (gitignored). The scraper auto-disables itself
# when the binary is missing or not executable, so Searchie keeps working
# in environments where Obscura hasn't been installed.
OBSCURA_BIN = os.environ.get("OBSCURA_BIN", os.path.expanduser("~/searchie/.bin/obscura"))
OBSCURA_STEALTH = os.environ.get("OBSCURA_STEALTH", "0").lower() in ("1", "true", "yes")
OBSCURA_TIMEOUT = int(os.environ.get("OBSCURA_TIMEOUT", "20"))


# --- Retry policy for external HTTP calls (B1) -------------------------------

# Transient failures worth retrying: connection errors, timeouts, and 5xx
# responses. 4xx responses (bad request, unauthorized) are not retried — they
# won't recover by trying again.
_RETRYABLE_HTTP_ERRORS = (
    aiohttp.ClientError,        # covers ClientConnectionError, ClientResponseError on 5xx, etc.
    asyncio.TimeoutError,
)

# Common kwargs for tenacity's @retry decorator and AsyncRetrying context.
def _retry_kwargs():
    return dict(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=0.5, min=0.5, max=5),
        retry=retry_if_exception_type(_RETRYABLE_HTTP_ERRORS),
        reraise=True,  # re-raise the original exception so the outer try/except can catch it
    )


# --- F2: pluggable engine registry -------------------------------------------
#
# Adding a new search engine (e.g. Brave) or scraper (e.g. Firecrawl) is now a
# one-file change: write a class that subclasses SearchEngine or Scraper,
# decorate it with @register_search_engine / @register_scraper, and it will
# be picked up by run_sweep automatically.


@dataclass
class EngineResult:
    """Standardized result from a SearchEngine.

    Attributes:
        name:        Engine name (e.g. "wikipedia", "tavily"). Set by the
                     engine itself.
        urls:        URLs the engine discovered. Combined across all
                     engines and fed to the scrapers.
        raw_text:    Free-form text blob for the LLM context block.
        status:      One of "ok" | "no_match" | "empty" | "failed" | "error"
                     | "skipped". The engine sets this itself so the
                     caller doesn't have to infer it.
    """
    name: str
    urls: list[str] = field(default_factory=list)
    raw_text: str = ""
    status: str = "ok"


class SearchEngine:
    """Base class for a search engine (Wikipedia, Tavily, Exa, Brave, ...).

    Subclasses must set `name` and implement `async search()`. Override
    `enabled` to return False when the engine should be skipped (e.g. when
    its API key is not set).
    """
    name: str = ""

    @property
    def enabled(self) -> bool:
        return True

    async def search(self, session: aiohttp.ClientSession, topic: str) -> EngineResult:
        raise NotImplementedError


class Scraper:
    """Base class for a URL scraper (Jina, Firecrawl, ...).

    Subclasses must set `name` and implement `async scrape()`. Returns
    the body text on success, or a string starting with "Failed to scrape"
    on failure (so the caller can distinguish errors from short bodies).
    """
    name: str = ""

    @property
    def enabled(self) -> bool:
        return True

    async def scrape(self, session: aiohttp.ClientSession, url: str) -> str:
        raise NotImplementedError


# Module-level registries. Engines append to these via the @register_*
# decorators below. run_sweep iterates them in registration order.
SEARCH_ENGINES: list[SearchEngine] = []
SCRAPERS: list[Scraper] = []


def register_search_engine(cls):
    """Class decorator: instantiate `cls` and append to SEARCH_ENGINES."""
    SEARCH_ENGINES.append(cls())
    return cls


def register_scraper(cls):
    """Class decorator: instantiate `cls` and append to SCRAPERS."""
    SCRAPERS.append(cls())
    return cls


# --- Engine implementations --------------------------------------------------


@register_search_engine
class WikipediaEngine(SearchEngine):
    """Background text from Wikipedia. Always enabled (no API key needed).

    Lookup order:
    1. Exact-title page lookup (fast path).
    2. Full-text search with `wiki.search(topic)`, returning the top hit.
       This catches queries like "Apple Inc 2025" or "Banana nutrition"
       where the page exists under a slightly different title.

    Status semantics:
    - "ok"       : exact match (or search returned a usable page)
    - "no_match" : neither exact nor search produced a usable page
    - "error"    : the Wikipedia API itself raised an exception
    """
    name = "wikipedia"

    async def search(self, session: aiohttp.ClientSession, topic: str) -> EngineResult:
        logger.info("[Sub-Agent] Querying Wikipedia API for topic: %s", topic)
        loop = asyncio.get_event_loop()
        def sync_wiki():
            try:
                wiki = wikipediaapi.Wikipedia(
                    user_agent="MegaResearchBot/1.0 (localuser@example.com)",
                    language="en"
                )
                # 1) Exact-title fast path
                page = wiki.page(topic)
                if page.exists():
                    logger.debug("[Sub-Agent] Wikipedia exact match: %s", page.fullurl)
                    return page.summary[:2000], page.fullurl, "ok"

                # 2) Search fallback — first hit with a usable summary.
                # wikipediaapi 0.15.x: signature is `search(query, limit=...)`
                # and returns a SearchResults wrapper with a `.pages` dict
                # mapping title -> WikipediaPage stub.
                search_results = wiki.search(topic, limit=3)
                for hit_title in list(search_results.pages.keys())[:3]:
                    hit_page = wiki.page(hit_title)
                    if hit_page.exists() and hit_page.summary:
                        logger.info(
                            "[Sub-Agent] Wikipedia search fallback for %r -> %s",
                            topic, hit_page.fullurl,
                        )
                        return hit_page.summary[:2000], hit_page.fullurl, "ok"

                logger.warning("[Sub-Agent] No Wikipedia match for: %s", topic)
                return "No Wikipedia match found.", "", "no_match"
            except Exception as e:
                logger.error("[Sub-Agent] Wikipedia error: %s", str(e))
                return f"Wikipedia error: {e}", "", "error"

        summary, url, status = await loop.run_in_executor(None, sync_wiki)
        return EngineResult(
            name=self.name,
            urls=[url] if url else [],
            raw_text=summary,
            status=status,
        )


@register_search_engine
class TavilyEngine(SearchEngine):
    """Tavily search. Wrapped in a tenacity retry loop (B1) for transient failures."""
    name = "tavily"

    @property
    def enabled(self) -> bool:
        return bool(TAVILY_KEY)

    async def search(self, session: aiohttp.ClientSession, topic: str) -> EngineResult:
        logger.info("[Sub-Agent] Querying Tavily AI for topic: %s", topic)
        url = "https://api.tavily.com/search"
        payload = {"api_key": TAVILY_KEY, "query": topic, "search_depth": "basic", "max_results": 3}

        async def _do_request() -> EngineResult:
            async with session.post(url, json=payload, timeout=10) as resp:
                resp.raise_for_status()
                data = await resp.json()
                results = data.get("results", [])
                urls = [r["url"] for r in results if "url" in r]
                logger.debug("[Sub-Agent] Tavily returned %d URLs", len(urls))
                return EngineResult(
                    name=self.name,
                    urls=urls,
                    raw_text=str(results),
                    status="ok" if urls else "empty",
                )

        try:
            async for attempt in AsyncRetrying(
                **_retry_kwargs(),
                before_sleep=before_sleep_log(logger, logging.WARNING),
            ):
                with attempt:
                    return await _do_request()
        except Exception as e:
            logger.error("[Sub-Agent] Tavily failed after retries: %s", e)
            return EngineResult(name=self.name, urls=[], raw_text=f"Tavily failed: {e}", status="failed")


@register_search_engine
class ExaEngine(SearchEngine):
    """Exa neural search. Wrapped in a tenacity retry loop (B1)."""
    name = "exa"

    @property
    def enabled(self) -> bool:
        return bool(EXA_KEY)

    async def search(self, session: aiohttp.ClientSession, topic: str) -> EngineResult:
        logger.info("[Sub-Agent] Querying Exa AI for topic: %s", topic)
        url = "https://api.exa.ai/search"
        headers = {"x-api-key": EXA_KEY, "Content-Type": "application/json"}
        payload = {
            "query": topic,
            "type": "auto",
            "num_results": 5,
            "contents": {"highlights": True},
        }

        async def _do_request() -> EngineResult:
            async with session.post(url, json=payload, headers=headers, timeout=10) as resp:
                resp.raise_for_status()
                data = await resp.json()
                results = data.get("results", [])
                urls = [r["url"] for r in results if "url" in r]
                logger.debug("[Sub-Agent] Exa returned %d URLs", len(urls))
                return EngineResult(
                    name=self.name,
                    urls=urls,
                    raw_text=str(results),
                    status="ok" if urls else "empty",
                )

        try:
            async for attempt in AsyncRetrying(
                **_retry_kwargs(),
                before_sleep=before_sleep_log(logger, logging.WARNING),
            ):
                with attempt:
                    return await _do_request()
        except Exception as e:
            logger.error("[Sub-Agent] Exa failed after retries: %s", e)
            return EngineResult(name=self.name, urls=[], raw_text=f"Exa failed: {e}", status="failed")


# F3: Obscura registers BEFORE Jina so `active_scrapers[0]` picks the local
# fast path when both are enabled. If Obscura's binary is missing it reports
# enabled=False and Jina is used unchanged.
@register_scraper
class ObscuraScraper(Scraper):
    """Local headless-browser scraper using Obscura (Rust, CDP-compatible).

    https://github.com/h4ckf0r0day/obscura

    Faster than Jina (~85ms page loads vs 1-3s), runs locally so no API
    quota, and renders JavaScript. The binary lives at `OBSCURA_BIN`
    (defaults to `~/searchie/.bin/obscura`); the scraper auto-disables
    itself when the binary is missing or not executable.

    Output is markdown via `--dump markdown` to match Jina's input shape,
    so the LLM compression prompt and downstream code don't need to know
    which scraper ran. Research output is capped at 3000 chars; full=True
    returns bounded, unabridged Markdown for direct page reads.

    Failure handling: a non-zero exit code or subprocess timeout returns
    a body starting with "Failed to scrape" (matching the JinaScraper
    convention) so `_derive_engine_status` can classify it as `failed`.
    """
    name = "obscura"

    @property
    def enabled(self) -> bool:
        if not OBSCURA_BIN:
            return False
        return os.path.isfile(OBSCURA_BIN) and os.access(OBSCURA_BIN, os.X_OK)

    async def scrape(self, session: aiohttp.ClientSession, url: str, *,
                     full: bool = False, max_bytes: int = 2097152) -> str:
        logger.info("[Sub-Agent] Deep scraping via Obscura: %s", url)
        cmd = [
            OBSCURA_BIN, "fetch", url,
            "--dump", "markdown",
            "--quiet",
            "--timeout", str(OBSCURA_TIMEOUT),
        ]
        if OBSCURA_STEALTH:
            cmd.append("--stealth")

        # asyncio.wait_for ceiling = Obscura's internal timeout + a 5s buffer
        # for process startup + stdout drain. Exceeding this kills the
        # subprocess so we don't leak a hanging browser.
        hard_ceiling = OBSCURA_TIMEOUT + 5

        async def _do_scrape() -> str:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                **({"start_new_session": True, "env": public_browser_env()} if full else {}),
            )
            try:
                stdout, stderr = await asyncio.wait_for(
                    bounded_process_output(proc, max_bytes) if full else proc.communicate(),
                    timeout=hard_ceiling,
                )
            except asyncio.TimeoutError:
                if not full:
                    proc.kill()
                    await proc.wait()
                # Re-raise with a descriptive message: the bare TimeoutError
                # from wait_for has str() == "", which surfaced in logs as
                # "Failed to scrape ... via Obscura: " with nothing after the
                # colon, making these 25s failures undebuggable.
                raise asyncio.TimeoutError(
                    f"Obscura did not exit within {hard_ceiling}s for {url}"
                )
            finally:
                if full:
                    await stop_process_group(proc)

            if proc.returncode != 0:
                err = stderr.decode("utf-8", errors="replace").strip() or f"exit {proc.returncode}"
                raise RuntimeError(err)

            body = stdout.decode("utf-8", errors="replace")
            logger.debug("[Sub-Agent] Obscura scraped %d chars from %s", len(body), url)
            return body if full else body[:3000]  # Research keeps its excerpt budget.

        try:
            return await _do_scrape()
        except Exception as e:
            logger.error("[Sub-Agent] Failed to scrape %s via Obscura: %s", url, e)
            return f"Failed to scrape {url}: {e}"


@register_scraper
class JinaScraper(Scraper):
    """Jina Reader API: turns a URL into clean markdown.

    Timeout 20s (B3) + tenacity retry on transient failures (B1).
    """
    name = "jina"

    async def scrape(self, session: aiohttp.ClientSession, url: str, *,
                     full: bool = False, max_bytes: int = 2097152) -> str:
        logger.info("[Sub-Agent] Deep scraping via Jina Reader: %s", url)
        jina_url = f"https://r.jina.ai/{url}"
        headers = {"X-Return-Format": "markdown"}
        if full:
            headers["Accept-Encoding"] = "identity"

        async def _do_scrape() -> str:
            async with session.get(
                jina_url, headers=headers, timeout=20,
                **({"allow_redirects": False, "auto_decompress": False} if full else {}),
            ) as resp:
                resp.raise_for_status()
                if full:
                    if resp.status != 200:
                        raise ValueError(f"Jina returned HTTP {resp.status}")
                    if resp.headers.get("Content-Encoding", "identity").lower() != "identity":
                        raise ValueError("Jina ignored uncompressed transfer request")
                    text = (await read_bounded(resp.content, max_bytes)).decode("utf-8", errors="replace")
                else:
                    text = await resp.text()
                logger.debug("[Sub-Agent] Scraped %d characters from %s", len(text), url)
                return text if full else text[:3000]

        try:
            async for attempt in AsyncRetrying(
                **_retry_kwargs(),
                before_sleep=before_sleep_log(logger, logging.WARNING),
            ):
                with attempt:
                    return await _do_scrape()
        except Exception as e:
            logger.error("[Sub-Agent] Failed to scrape %s after retries: %s", url, e)
            return f"Failed to scrape {url}: {e}"


# --- Phase 3: HTTP client configuration ------------------------------------
# Connection pool settings for the persistent aiohttp session.
# These values balance throughput against resource usage.
SEARCHIE_HTTP_TOTAL_LIMIT = int(os.environ.get("SEARCHIE_HTTP_TOTAL_LIMIT", "32"))
SEARCHIE_HTTP_PER_HOST_LIMIT = int(os.environ.get("SEARCHIE_HTTP_PER_HOST_LIMIT", "8"))
SEARCHIE_HTTP_TIMEOUT = aiohttp.ClientTimeout(
    total=int(os.environ.get("SEARCHIE_HTTP_TIMEOUT", "30")),
    connect=int(os.environ.get("SEARCHIE_HTTP_CONNECT_TIMEOUT", "10")),
)

# --- Phase 5: Scraper concurrency control ----------------------------------
# Limits how many URLs can be scraped concurrently.
# Default is 2 (matching the current behavior of scraping 2 URLs).
# Set to 1 to scrape URLs sequentially (useful when Obscura is resource-heavy).
SEARCHIE_SCRAPER_CONCURRENCY = int(os.environ.get("SEARCHIE_SCRAPER_CONCURRENCY", "2"))

# Phase 5: Process-wide scraper semaphore
_scraper_semaphore: Optional[asyncio.Semaphore] = None


def get_scraper_semaphore() -> Optional[asyncio.Semaphore]:
    """Return the scraper semaphore, creating it lazily.

    Returns None if SEARCHIE_SCRAPER_CONCURRENCY is 0 (disabled).
    """
    global _scraper_semaphore
    if SEARCHIE_SCRAPER_CONCURRENCY <= 0:
        return None
    if _scraper_semaphore is None:
        _scraper_semaphore = asyncio.Semaphore(SEARCHIE_SCRAPER_CONCURRENCY)
    return _scraper_semaphore


async def _acquire_scraper_slot() -> bool:
    """Try to acquire a scraper slot.

    Returns True if acquired, False if timed out (shouldn't happen with
    no timeout, but kept for consistency).
    """
    sem = get_scraper_semaphore()
    if sem is None:
        return True
    try:
        await asyncio.wait_for(sem.acquire(), timeout=30)
        return True
    except asyncio.TimeoutError:
        return False


def _release_scraper_slot() -> None:
    """Release a scraper slot if admission control is enabled."""
    sem = get_scraper_semaphore()
    if sem is not None:
        sem.release()


async def _scrape_with_fallback(
    session: aiohttp.ClientSession,
    url: str,
    scrapers: list,
) -> str:
    """Scrape a URL, trying each enabled scraper until one returns content.

    Each attempt is bounded by the scraper semaphore. Empty bodies and
    "Failed to scrape..." results count as failures so the next scraper
    gets a chance (e.g. Obscura times out -> Jina rescues the page).
    Returns the first usable body, the last failure message, or a generic
    failure string.
    """
    last_err: Optional[str] = None
    for scraper in scrapers:
        acquired = await _acquire_scraper_slot()
        if not acquired:
            last_err = f"Failed to scrape {url}: scraper slot timeout"
            break
        try:
            body = await scraper.scrape(session, url)
        finally:
            _release_scraper_slot()
        # Empty body = exit-0 page that rendered no markdown: useless to the
        # LLM, so treat it as a failure and try the next scraper.
        if body and not body.startswith("Failed to scrape"):
            logger.debug("[Sub-Agent] Scraped %s via %s", url, scraper.name)
            return body
        last_err = body
    if last_err:
        return last_err
    return f"Failed to scrape {url}: no scrapers available"

# AsyncOpenAI/httpx connection pool settings
SEARCHIE_OPENAI_POOL_SIZE = int(os.environ.get("SEARCHIE_OPENAI_POOL_SIZE", "20"))
SEARCHIE_OPENAI_TIMEOUT = float(os.environ.get("SEARCHIE_OPENAI_TIMEOUT", "120.0"))


class MegaResearchSubAgent:
    def __init__(self, model_name: str = MODEL_NAME):
        self.model_name = model_name
        # B6: use AsyncOpenAI so the LLM call doesn't block the event loop.
        # Phase 3: Configure the underlying HTTPX client explicitly to avoid
        # accidental one-connection bottlenecks.
        import httpx
        self._http_client = httpx.AsyncClient(
            base_url=OPENAI_BASE_URL,
            timeout=SEARCHIE_OPENAI_TIMEOUT,
            limits=httpx.Limits(
                max_connections=SEARCHIE_OPENAI_POOL_SIZE,
                max_keepalive_connections=SEARCHIE_OPENAI_POOL_SIZE // 2,
            ),
        )
        self.openai_client = AsyncOpenAI(
            api_key=OPENAI_API_KEY,
            base_url=OPENAI_BASE_URL,
            http_client=self._http_client,
        )
        # Phase 3: Persistent aiohttp session, created lazily on first use.
        self._aiohttp_session: Optional[aiohttp.ClientSession] = None

    async def _get_aiohttp_session(self) -> aiohttp.ClientSession:
        """Return the persistent aiohttp session, creating it lazily.

        The session is created with a connection pool that limits total
        connections and per-host connections.
        """
        if self._aiohttp_session is None or self._aiohttp_session.closed:
            connector = aiohttp.TCPConnector(
                limit=SEARCHIE_HTTP_TOTAL_LIMIT,
                limit_per_host=SEARCHIE_HTTP_PER_HOST_LIMIT,
                ttl_dns_cache=300,
                use_dns_cache=True,
            )
            self._aiohttp_session = aiohttp.ClientSession(
                connector=connector,
                timeout=SEARCHIE_HTTP_TIMEOUT,
            )
            logger.info(
                "[Sub-Agent] Created persistent aiohttp session "
                "(total_limit=%d, per_host_limit=%d)",
                SEARCHIE_HTTP_TOTAL_LIMIT, SEARCHIE_HTTP_PER_HOST_LIMIT,
            )
        return self._aiohttp_session

    async def close(self) -> None:
        """Close all persistent HTTP clients.

        Should be called during application shutdown.
        """
        if self._aiohttp_session is not None and not self._aiohttp_session.closed:
            await self._aiohttp_session.close()
            logger.info("[Sub-Agent] Closed persistent aiohttp session")
        if self._http_client is not None:
            await self._http_client.aclose()
            logger.info("[Sub-Agent] Closed AsyncOpenAI/httpx client")

    async def run_sweep(self, topic: str) -> tuple[str, dict, list[str]]:
        """Coordinates the parallel search, URL extraction, deep scraping, and compilation.

        Uses the F2 engine registry: iterates `SEARCH_ENGINES` for the
        parallel search phase and `SCRAPERS` for the deep-scrape phase.
        Adding a new engine or scraper is a one-file change — see the
        class docstrings on SearchEngine and Scraper.

        Returns:
            (consolidated_payload, engine_status, discovered_urls)
            - consolidated_payload: the multi-engine text dump for the LLM
            - engine_status: per-engine status, e.g.
                {"wikipedia": "ok", "tavily": "skipped", "exa": "failed",
                 "jina": ["ok", "failed"]}
            - discovered_urls: deduplicated URLs the sweep found
        """
        logger.info("[Sub-Agent] Starting full sweep for topic: %s", topic)
        # Phase 3: Use the persistent session instead of creating one per request
        session = await self._get_aiohttp_session()
        # ---- Step 1: run all enabled search engines in parallel ----
        active_engines = [e for e in SEARCH_ENGINES if e.enabled]
        if active_engines:
            engine_results = await asyncio.gather(
                *[e.search(session, topic) for e in active_engines],
                return_exceptions=True,
            )
            # Convert exceptions to a failed EngineResult so the
            # sweep continues even if one engine blows up unexpectedly.
            normalised: dict[str, EngineResult] = {}
            for eng, res in zip(active_engines, engine_results):
                # Match BaseException, not just Exception: asyncio.gather with
                # return_exceptions=True stores a CancelledError() instance for
                # any cancelled child, and CancelledError is a BaseException in
                # Python 3.12. Treating it as a failed engine is safer than
                # letting it crash later (AttributeError on .urls).
                if isinstance(res, BaseException):
                    logger.error(
                        "[Sub-Agent] %s raised an exception: %s",
                        eng.name, res,
                    )
                    normalised[eng.name] = EngineResult(
                        name=eng.name, urls=[], raw_text="", status="failed",
                    )
                else:
                    normalised[eng.name] = res
        else:
            logger.warning("[Sub-Agent] No enabled search engines; running with empty sweep")
            normalised = {}

        # Report disabled engines even when other engines are enabled.
        for eng in SEARCH_ENGINES:
            if eng.name not in normalised:
                normalised[eng.name] = EngineResult(
                    name=eng.name, urls=[], raw_text="", status="skipped",
                )

        # ---- Step 2: collect unique URLs in encounter order ----
        seen: set[str] = set()
        discovered_urls: list[str] = []
        for res in normalised.values():
            for url in res.urls:
                if url and url not in seen:
                    seen.add(url)
                    discovered_urls.append(url)
        logger.info(
            "[Sub-Agent] Total unique URLs discovered: %d", len(discovered_urls),
        )

        # ---- Step 3: deep-scrape top URLs with all enabled scrapers ----
        target_urls_to_scrape = discovered_urls[:2]
        logger.info(
            "[Sub-Agent] Selecting %d target URLs for deep scraping.",
            len(target_urls_to_scrape),
        )
        active_scrapers = [s for s in SCRAPERS if s.enabled]
        scraped_pages: list[str] = []
        # F3: remember which scraper actually ran so _derive_engine_status
        # can attach the per-URL statuses to the right name (obscura or jina,
        # not hard-coded to "jina" anymore).
        active_scraper_name: Optional[str] = None
        if target_urls_to_scrape and active_scrapers:
            # Fallback chain: try each enabled scraper in registration order
            # (Obscura first, Jina second) until one returns usable content.
            # Previously only active_scrapers[0] was used, so a single scraper
            # failure (e.g. an Obscura hard-ceiling timeout) silently lost the
            # page content.
            active_scraper_name = active_scrapers[0].name
            # Phase 5: Bound scraper concurrency using the scraper semaphore.
            # This limits how many URLs can be scraped simultaneously,
            # protecting CPU and memory when Obscura is running.
            async def _bounded_scrape(url: str) -> str:
                return await _scrape_with_fallback(session, url, active_scrapers)

            scrape_tasks = [
                _bounded_scrape(url) for url in target_urls_to_scrape
            ]
            scraped_pages = list(await asyncio.gather(*scrape_tasks))

        # ---- Step 4: build consolidated context payload ----
        consolidated_payload = f"=== BROAD SEARCH FINDINGS FOR: {topic} ===\n"
        for res in normalised.values():
            if res.raw_text:
                consolidated_payload += f"{res.name.upper()}:\n{res.raw_text}\n\n"
        consolidated_payload += "=== FULL DEEP-SCRAPED PAGE MARKDOWN ===\n"
        for url, body in zip(target_urls_to_scrape, scraped_pages):
            consolidated_payload += f"\nSOURCE URL: {url}\nCONTENT:\n{body}\n---"

        # D5: Build per-engine status for the response's `meta.engines`.
        engine_status = _derive_engine_status(normalised, scraped_pages, active_scraper_name)
        logger.info("[Sub-Agent] Engine status: %s", engine_status)

        logger.info(
            "[Sub-Agent] Sweep completed. Payload size: %d characters",
            len(consolidated_payload),
        )
        return consolidated_payload, engine_status, discovered_urls

    async def compress_with_model(
        self,
        raw_sweep_data: str,
        topic: str,
        ticker_context: str = "",
        discovered_urls: Optional[list[str]] = None,
    ) -> dict:
        """Feeds the massive payload into the configured Qwen backend to distill it into a clean, tiny dict.

        Async (B6) so the LLM call doesn't block the event loop. If ticker_context
        is provided (from financial_data.py), it is prepended to the sweep data so
        the LLM can weave price action and ticker stats into its facts.

        D3: if `discovered_urls` is provided, the prompt asks the LLM to add
        `[N]` markers to facts, and the post-processor binds them to the
        corresponding URLs. The result gains a `facts_with_citations` field.
        """
        logger.info("[Sub-Agent] Sweep finished. Commencing compression phase via %s for topic: %s", self.model_name, topic)

        system_instruction = (
            "You are a Data Compression Sub-Agent. Your task is to swallow thousands of words "
            "of messy web data and spit out a minimal, token-efficient JSON string containing only pure facts. "
            "Strip all conversational intros, fluff, filler, and explanations. Output raw JSON only. "
            "If structured ticker/price data is present, incorporate the numbers verbatim and point critical_links at Yahoo Finance quote pages."
        )

        # Prepend ticker context if provided
        full_payload = raw_sweep_data
        if ticker_context:
            full_payload = f"{ticker_context}\n\n=== WEB RESEARCH SWEEP ===\n{raw_sweep_data}"
            logger.info("[Sub-Agent] Ticker context prepended (%d chars)", len(ticker_context))

        # D3: when we have discovered URLs, ask the LLM to add [N] markers
        # that we can post-process into per-fact citations.
        citation_block = ""
        if discovered_urls:
            url_index_lines = "\n".join(
                f"  [{i+1}] {url}" for i, url in enumerate(discovered_urls[:10])
            )
            citation_block = (
                "\nCITATIONS:\n"
                "When stating a fact that comes from one of the URLs below, append\n"
                "a `[N]` marker (where N is the index below) at the end of the\n"
                "sentence. Example: \"Apple hit $200 in June 2025 [1].\"\n"
                "Numbered sources:\n"
                f"{url_index_lines}\n"
            )

        compression_prompt = (
            f"Analyze the gathered multi-source web intelligence data concerning: '{topic}'.\n\n"
            f"RAW SWEEP DATA:\n{full_payload}\n\n"
            f"{citation_block}\n"
            "CRITICAL INSTRUCTIONS:\n"
            "Compress this data into a valid JSON object matching this structure exactly:\n"
            "{\n"
            "  \"consolidated_facts\": [\"list of 5-7 dense sentences packed with dates, names, or metrics\"],\n"
            "  \"contradictions_or_anomalies\": [\"any conflicting facts found between engines, or empty list\"],\n"
            "  \"critical_links\": [\"list of the top 5 high-value source URLs found\"]\n"
            "}\n"
            "You must always extract at least 3 facts and at least 2 critical_links\n"
            "from the sweep data above. Empty arrays are only acceptable when every\n"
            "search engine returned nothing usable — never because Wikipedia alone\n"
            "missed an exact title match. Pull from Tavily / Exa / Jina\n"
            "scrapes too. The reader is relying on this summary to be substantive.\n"
            "Do not wrap your answer in markdown backticks. Output raw text only."
        )

        try:
            logger.debug("[Sub-Agent] Sending payload to LLM (size: %d chars)", len(full_payload))
            response = await self.openai_client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": system_instruction},
                    {"role": "user", "content": "/no_think\n" + compression_prompt},
                ],
                temperature=0.1,
                extra_body={
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )

            raw_text = response.choices[0].message.content or ""
            logger.info("[Sub-Agent] LLM response received (%d chars).", len(raw_text))

            # Use the shared robust extractor — handles ```json fences,
            # leading/trailing prose, and other LLM output quirks.
            extracted = searchie_utils.extract_first_json(raw_text)
            if extracted is not None:
                # D3: bind [N] markers in facts to discovered URLs.
                if discovered_urls:
                    enriched = _bind_citations(
                        extracted.get("consolidated_facts", []),
                        discovered_urls,
                    )
                    if enriched:
                        extracted["facts_with_citations"] = enriched
                # Normalize any variant-spelled keys into the canonical schema.
                return searchie_utils.sanitize_response_keys(extracted)

            # Nothing parseable; surface the raw text in the fallback field.
            return {
                "error": "LLM output contained no parseable JSON object",
                "raw_fallback": raw_text[:3000],
            }
        except Exception as e:
            error_msg = f"Qwen compression/parsing failed: {str(e)}"
            logger.error("%s", error_msg)
            # Attempt to capture the last known response for debugging if it exists
            fallback = locals().get('response', {}).get('choices', [{}])[0].get('message', {}).get('content', 'No response available')
            return {"error": error_msg, "raw_fallback": fallback}


# --- CLI Entry Point ---


# --- F1: public research entry point ----------------------------------------
# Used by both the CLI (__main__ below) and the in-process server (server.py).
# Returns the full result dict with engine status attached.


async def run_research(agent: "MegaResearchSubAgent", topic: str, ticker_data: str = "") -> dict:
    """Run a complete research cycle: sweep + compress + attach engine status.

    Args:
        agent: a MegaResearchSubAgent instance.
        topic: the research topic / query.
        ticker_data: optional pre-formatted ticker context block from
            financial_data.py (empty string if no tickers detected).

    Returns:
        A dict matching the SearchieResponse shape. On success, includes:
          - consolidated_facts, contradictions_or_anomalies, critical_links
          - facts_with_citations (if the LLM added [N] markers)
          - meta.engines (per-engine status)
        On failure, includes:
          - error, raw_fallback
    """
    sweep_result = await agent.run_sweep(topic)
    # Defensive guard: run_sweep always returns a 3-tuple, but a None return
    # (seen once historically, e.g. via task cancellation) must not crash the
    # whole request with "cannot unpack non-iterable NoneType object".
    if sweep_result is None:
        logger.error("[Sub-Agent] run_sweep returned None for topic: %s", topic)
        return {
            "error": "Research sweep returned no data (internal error); please retry.",
            "raw_fallback": "",
        }
    payload, engine_status, discovered_urls = sweep_result
    final_json = await agent.compress_with_model(
        payload, topic, ticker_context=ticker_data,
        discovered_urls=discovered_urls,
    )
    # D5: Attach engine status to the response payload. The server
    # surfaces this as `meta.engines` for caller-side debugging.
    if isinstance(final_json, dict) and "error" not in final_json:
        final_json.setdefault("meta", {})["engines"] = engine_status
        # D6: When the sweep + compress produced no usable facts, set an
        # informative error instead of leaving `error` unset. The bridge
        # would otherwise surface this as the unhelpful "Error was: None",
        # which makes downstream agents keep re-querying. A clear message
        # lets them stop and report that nothing was found.
        if not final_json.get("consolidated_facts"):
            final_json["error"] = (
                "No search results were found for this query. The search "
                "engines (Wikipedia, Tavily, Exa) returned no usable "
                f"information (engine status: {engine_status}). This is not a "
                "transient error \u2014 try a different or more specific query."
            )
    return final_json


# --- D3: citation binding ----------------------------------------------------

# Matches [N], [N], [M, K] — comma-separated integers inside square brackets.
_CITATION_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")

# Matches a leading "- " or "* " bullet, with optional whitespace.
_BULLET_RE = re.compile(r"^[\s]*[-*]\s*")


def _bind_citations(facts: list, urls: list[str]) -> list[dict]:
    """Bind [N] markers in each fact to the corresponding URL from `urls`.

    Returns a list of {"text": str, "source_urls": list[str]} dicts, one
    per fact. The text in the returned dict has the citation markers
    stripped (so the caller can render the text without them). If a fact
    has no markers, source_urls is empty for that fact.
    """
    if not facts or not urls:
        return []
    enriched: list[dict] = []
    for raw in facts:
        if not isinstance(raw, str):
            continue
        # Find all marker groups
        seen_indices: list[int] = []
        for match in _CITATION_RE.finditer(raw):
            for idx_str in match.group(1).split(","):
                idx_str = idx_str.strip()
                if idx_str.isdigit():
                    n = int(idx_str)
                    if 1 <= n <= len(urls) and n not in seen_indices:
                        seen_indices.append(n)
        # Strip the markers from the text and any leading bullet
        clean_text = _BULLET_RE.sub("", _CITATION_RE.sub("", raw)).strip()
        source_urls = [urls[n - 1] for n in seen_indices]
        enriched.append({"text": clean_text, "source_urls": source_urls})
    return enriched


def _derive_engine_status(
    engine_results: dict[str, EngineResult],
    scraped_pages: list[str],
    active_scraper_name: Optional[str] = None,
) -> dict:
    """Reduce per-engine EngineResults into a flat status dict.

    Each search engine contributes a single string status. The active
    scraper (whichever ran — Obscura or Jina, depending on registry
    order and which is enabled) contributes a list of per-URL statuses.
    """
    status: dict = {}
    for name, res in engine_results.items():
        status[name] = res.status
    # F3: report per-URL statuses under the name of whichever scraper
    # actually ran (was hard-coded to "jina" before Obscura was added).
    # Always set the key when a scraper was active, even if no URLs were
    # scraped (matches the pre-F3 "jina": [] behavior).
    if active_scraper_name:
        scraper_statuses: list[str] = []
        for body in scraped_pages:
            if body.startswith("Failed to scrape"):
                scraper_statuses.append("failed")
            else:
                scraper_statuses.append("ok")
        status[active_scraper_name] = scraper_statuses
    return status


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--topic", type=str, required=True, help="The topic to research")
    parser.add_argument("--ticker-data", type=str, default="", help="Optional ticker context block from financial_data.py")
    parser.add_argument("--debug", action="store_true", default=False, help="Enable debug logging")
    args = parser.parse_args()

    if args.debug:
        # Lift BOTH the named agent logger and the root logger to DEBUG.
        # Using basicConfig() here would be a no-op (handlers already exist),
        # so we set levels directly on the existing loggers instead.
        logger.setLevel(logging.DEBUG)
        logging.getLogger().setLevel(logging.DEBUG)   # root logger
        print("Debug mode enabled.")

    async def run_research_cli():
        agent = MegaResearchSubAgent()
        try:
            final_json = await run_research(agent, args.topic, args.ticker_data)
            print("\n" + "="*50)
            print("COMPRESSED SUB-AGENT PAYLOAD:")
            print("="*50)
            print(json.dumps(final_json, indent=2))
        except Exception as e:
            logger.critical("[Main] Fatal error in research loop: %s", str(e), exc_info=True)

    asyncio.run(run_research_cli())
