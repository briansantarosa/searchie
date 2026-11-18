import os
import sys
import json
import re
import argparse
import asyncio
import time
from pathlib import Path
from urllib.parse import quote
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

# Load .env (if present) so standalone CLI runs pick up the same config as
# the server. Real environment variables always win: no override.
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent / ".env")
except ImportError:  # pragma: no cover
    pass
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

# Wayback Machine last-resort scraper. Runs after Obscura and Jina in the
# SCRAPERS chain, so it only fires for pages both live-page scrapers could
# not read (bot-walled domains like Reuters). Disable entirely with
# SEARCHIE_ALLOW_WAYBACK=0. CDX timeout is generous because web.archive.org
# can be slow under load.
WAYBACK_ENABLED = os.environ.get("SEARCHIE_ALLOW_WAYBACK", "1").lower() in ("1", "true", "yes")
WAYBACK_TIMEOUT = int(os.environ.get("WAYBACK_TIMEOUT", "25"))
WAYBACK_CDX_URL = os.environ.get(
    "WAYBACK_CDX_URL", "https://web.archive.org/cdx/search/cdx",
)

# SPN2 (Save Page Now 2): on-demand Wayback captures, read mode only. When a
# page read reaches Wayback and the CDX API shows no snapshot at all, an
# authenticated SPN2 request asks web.archive.org to capture the page now;
# Searchie polls the job briefly and reads the fresh snapshot if it completes
# in time. If the capture is still running (or was requested moments ago by
# another read), the failure message tells the caller to retry: the capture
# persists server-side, so the next read finds it. Needs archive.org S3 keys
# (https://archive.org/account/s3.php); without keys the rescue is inert.
# Side-effect budget belongs to explicit page reads only: research sweeps
# (full=False) never trigger captures.
SPN_ENABLED = os.environ.get("SEARCHIE_SPN_ENABLED", "1").lower() in ("1", "true", "yes")
SPN_ACCESS_KEY = os.environ.get("SPN_ACCESS_KEY", "")
SPN_SECRET_KEY = os.environ.get("SPN_SECRET_KEY", "")
SPN_CAPTURE_WAIT = max(0, float(os.environ.get("SPN_CAPTURE_WAIT", "20")))
SPN_POLL_INTERVAL = max(0.1, float(os.environ.get("SPN_POLL_INTERVAL", "3")))
SPN_SAVE_URL = os.environ.get("SPN_SAVE_URL", "https://web.archive.org/save")
SPN_STATUS_URL = os.environ.get("SPN_STATUS_URL", "https://web.archive.org/save/status")
SPN_REREQUEST_COOLDOWN = max(0, float(os.environ.get("SPN_REREQUEST_COOLDOWN", "120")))

# URLs recently sent to SPN2 in this process (url -> monotonic time of the
# request), so parallel reads of the same page don't double-request captures.
# archive.org dedupes server-side too; this just avoids noisy rejections.
_SPN_RECENT: dict[str, float] = {}

# F6: archive.today fallback scraper (registered before Wayback — its crawlers
# index bot-walled news faster than the IA, so same-day captures usually land
# here first). Unofficial API, no key needed: GET /newest/<url> 302-redirects
# to /<YYYYMMDDhhmmss>/<url>; a far-future timestamp means "never archived".
ARCHIVETODAY_ENABLED = os.environ.get("SEARCHIE_ALLOW_ARCHIVETODAY", "1").lower() in ("1", "true", "yes")
ARCHIVETODAY_TIMEOUT = int(os.environ.get("ARCHIVE_TODAY_TIMEOUT", "15"))
ARCHIVETODAY_MIRRORS = [
    m.strip().rstrip("/")
    for m in os.environ.get("ARCHIVE_TODAY_MIRRORS", "archive.ph,archive.today").split(",")
    if m.strip()
]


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
            if _is_bot_wall_stub(body):
                # Obscura rendered the wall's challenge page, not the target
                # (e.g. Cloudflare interstitial). Raise so the scraper chain
                # falls through; not a transient error, so no retry.
                raise ValueError("bot-wall challenge page served instead of content")
            logger.debug("[Sub-Agent] Obscura scraped %d chars from %s", len(body), url)
            return body if full else body[:3000]  # Research keeps its excerpt budget.

        try:
            return await _do_scrape()
        except Exception as e:
            logger.error("[Sub-Agent] Failed to scrape %s via Obscura: %s", url, e)
            return f"Failed to scrape {url}: {e}"


# Bot-walls wrap targets in a short "page" whose body is the challenge
# interstitial itself, served with HTTP 200 — so scrapers "succeed" without
# reading anything (observed 2026-10-01: Jina's CAPTCHA stub for reuters.com,
# Obscura's Cloudflare challenge page for economist.com). Classify these stubs
# as the failures they are so the scraper chain continues to the next fallback
# (e.g. Wayback) instead of returning blocked interstitials as a successful
# read. Deliberately narrow: only these scraper/CDN-authored marker strings,
# only in stub-length bodies — not a general content-length heuristic. Real
# pages are longer than the stub cap, so a marker quoted in passing is not
# misclassified.
_BOT_WALL_MARKERS = (
    # Jina's own wrapper for CAPTCHA-walled targets.
    "Warning: This page maybe requiring CAPTCHA",
    # archive.today's reCAPTCHA interstitial (often served as HTTP 429).
    "Please complete the security check to access",
    # Cloudflare challenge interstitials (title/body/footer lines).
    "Performing security verification",
    "Verification successful. Waiting for",
    "Attention Required! | Cloudflare",
    "Checking your browser before accessing",
    "Enable JavaScript and cookies to continue",
    "Performance & Security by Cloudflare",
    "Performance and Security by Cloudflare",
)

# Challenge interstitials are tiny; real articles are not. The marker must
# also appear near the top of the body.
_BOT_WALL_STUB_MAX_CHARS = 2000
_BOT_WALL_MARKER_WINDOW = 800


def _is_bot_wall_stub(body: str) -> bool:
    """True when a body looks like a bot-wall challenge stub, not real content."""
    return (
        len(body) < _BOT_WALL_STUB_MAX_CHARS
        and any(marker in body[:_BOT_WALL_MARKER_WINDOW] for marker in _BOT_WALL_MARKERS)
    )


@register_scraper
class JinaScraper(Scraper):
    """Jina Reader API: turns a URL into clean markdown.

    Timeout 20s (B3) + tenacity retry on transient failures (B1).

    When the target bot-walls Jina itself, Jina returns HTTP 200 with a short
    CAPTCHA-warning stub instead of the page. That stub is detected and
    converted into a failure so the chain can fall through (e.g. to the
    Wayback scraper) and callers get an honest error instead of a
    content-free "successful" read.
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
                if _is_bot_wall_stub(text):
                    # Not a transient error (no retry): Jina itself was
                    # bot-walled. Message names the mechanism so the read
                    # chain's failure string is honest in the response meta.
                    raise ValueError("target served a CAPTCHA wall (Jina blocked)")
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


def _wayback_html_to_markdown(html: str) -> str:
    """Clean archived HTML and convert it to markdown.

    Wayback serves the original page's HTML (with the `id_` modifier the
    Wayback toolbar is absent, but the original site's own boilerplate is
    not). Strip script/style/nav chrome, prefer <article>/<main> when
    present, and convert with markdownify (bs4 + markdownify are already
    installed in the runtime venv). Falls back to the whole document if
    article selection yields nothing usable.
    """
    from bs4 import BeautifulSoup
    from markdownify import markdownify

    soup = BeautifulSoup(html, "html.parser")
    for tag in soup.find_all([
        "script", "style", "noscript", "template", "iframe", "form",
        "nav", "header", "footer", "aside", "svg",
    ]):
        tag.decompose()

    candidates = [s for s in (soup.find("article"), soup.find("main")) if s]
    for candidate in candidates:
        text = markdownify(str(candidate), strip=["img"]).strip()
        if len(text) >= 200:  # article/main exists and has real content
            return _collapse_blank_lines(text)

    text = markdownify(str(soup), strip=["img"]).strip()
    return _collapse_blank_lines(text)


def _collapse_blank_lines(text: str) -> str:
    """Collapse 3+ consecutive newlines left by HTML->markdown conversion."""
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _archivetoday_html_to_markdown(html: str) -> str:
    """Extract the captured page from an archive.today snapshot viewer.

    The viewer's own chrome (Saved-from form, snapshot history, share/
    download links) lives in <div id="HEADER">; the captured DOM is embedded
    in <div id="CONTENT">. Strip the chrome, then reuse the Wayback cleaning
    pipeline (scripts/styles/nav/footer stripped, <article>/<main> preferred,
    whole-document fallback).
    """
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "html.parser")
    for tag in soup.select("div#HEADER"):
        tag.decompose()
    return _wayback_html_to_markdown(str(soup))


# archive.today's /newest/ endpoint redirects unarchived URLs to a far-future
# placeholder timestamp (observed: 20351231145959) instead of 404-ing.
_ARCHIVETODAY_NO_SNAPSHOT_TS = "20300000000000"


class _ArchiveTodayGuard(ValueError):
    """Mirror-level bot-guard/unexpected response: try the next mirror."""


@register_scraper
class ArchiveTodayScraper(Scraper):
    """archive.today fallback scraper: fresher archived copies than Wayback.

    Registered BEFORE WaybackScraper on purpose: archive.today's crawlers
    index bot-walled news sites faster than the Internet Archive, so same-day
    captures usually land here first. When this scraper fails (its own
    bot-guard, no snapshot, mirror down) the chain falls through to
    Wayback/SPN2 unchanged.

    Unofficial API, no key needed:
      GET https://<mirror>/newest/<url>
        -> 302 Location: https://<mirror>/<YYYYMMDDhhmmss>/<original>
        -> far-future timestamp (>= 2030 sentinel) = "never archived"

    Known limitation: archive.today bot-guards hard (reCAPTCHA interstitial,
    often with HTTP 429; IP-reputation dependent, observed live 2026-10-01).
    The guard page is classified and reported as an honest failure — never
    as content — so the chain falls through instead of returning a
    successful-looking read.
    """
    name = "archivetoday"

    def __init__(self):
        # A browser-like UA: the plain aiohttp default gets challenged more
        # aggressively by archive.today's guards.
        self.headers = {
            "User-Agent": ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                           "(KHTML, like Gecko) Chrome/126.0 Safari/537.36"),
        }

    @property
    def enabled(self) -> bool:
        return ARCHIVETODAY_ENABLED and bool(ARCHIVETODAY_MIRRORS)

    async def scrape(self, session: aiohttp.ClientSession, url: str, *,
                     full: bool = False, max_bytes: int = 2097152) -> str:
        logger.info("[Sub-Agent] Deep scraping via archive.today: %s", url)

        async def _do_scrape() -> str:
            snapshot_url, timestamp = await self._newest_snapshot(session, url)
            async with session.get(
                snapshot_url, headers=self.headers, timeout=ARCHIVETODAY_TIMEOUT,
                allow_redirects=False,
            ) as resp:
                if resp.status in (403, 429):
                    # Read the guard page and classify it rather than emitting
                    # a bare HTTP error: a bot-wall is not transient, so this
                    # must be a terminal failure, not a retried blip. The
                    # reCAPTCHA interstitial embeds its text deep inside ~60KB
                    # of inline styles (marker observed at char ~7000, live
                    # 2026-10-01), so search the full body, not a head slice.
                    guard = await resp.text()
                    if ("Please complete the security check to access" in guard
                            or _is_bot_wall_stub(guard)):
                        raise ValueError("archive.today served a CAPTCHA wall")
                    raise ValueError(
                        f"archive.today refused the fetch (HTTP {resp.status})")
                resp.raise_for_status()
                if full:
                    html = (await read_bounded(resp.content, max_bytes)).decode(
                        "utf-8", errors="replace",
                    )
                else:
                    html = await resp.text()
            body = _archivetoday_html_to_markdown(html)
            if not body:
                raise ValueError("extracted empty content from snapshot")
            provenance = (
                f"> Note: retrieved from archive.today (snapshot "
                f"{WaybackScraper._fmt_timestamp(timestamp)}); the live page "
                f"could not be read.\n\n"
            )
            body = provenance + body
            return body if full else body[:3000]

        try:
            async for attempt in AsyncRetrying(
                **_retry_kwargs(),
                before_sleep=before_sleep_log(logger, logging.WARNING),
            ):
                with attempt:
                    return await _do_scrape()
        except Exception as e:
            logger.error("[Sub-Agent] Failed to scrape %s via archive.today: %s", url, e)
            # str(TimeoutError) is empty; name the type so the failure string
            # (surfaced in read meta) is never a bare suffix-less stub.
            return f"Failed to scrape {url}: {e or type(e).__name__}"

    async def _newest_snapshot(self, session: aiohttp.ClientSession,
                               url: str) -> tuple[str, str]:
        """Return (snapshot_url, timestamp) of the newest archive.today capture.

        Walks the configured mirrors. A bot-guard response raises
        _ArchiveTodayGuard so the next mirror gets a chance (mirrors are
        separate frontends; a guard on one does not imply the others).
        Raises ValueError("no archive.today snapshot available") when the
        /newest/ redirect carries the far-future sentinel timestamp — a
        clean, non-retryable result, not a transient error.
        """
        last_guard: Optional[ValueError] = None
        for mirror in ARCHIVETODAY_MIRRORS:
            newest_url = f"https://{mirror}/newest/{url}"
            try:
                async with session.get(
                    newest_url, headers=self.headers, timeout=ARCHIVETODAY_TIMEOUT,
                    allow_redirects=False,
                ) as resp:
                    if resp.status == 404:
                        # Some mirrors 404 /newest/ for never-archived URLs
                        # (live 2026-10-01) instead of redirecting to the
                        # 2035 sentinel — same "no snapshot" semantics.
                        raise ValueError("no archive.today snapshot available")
                    if resp.status in (403, 429):
                        # Drain the guard page so the pooled connection stays
                        # reusable, then try the next mirror (separate
                        # frontends: a guard on one does not imply the others).
                        await resp.read()
                        raise _ArchiveTodayGuard(
                            f"archive.today ({mirror}) served a CAPTCHA wall "
                            f"(HTTP {resp.status})")
                    resp.raise_for_status()
                    location = str(resp.headers.get("Location") or "")
            except _ArchiveTodayGuard as exc:
                last_guard = exc
                logger.warning("[Sub-Agent] %s; trying next mirror", exc)
                continue
            match = re.match(r"^https?://[^/]+/(\d{14})/", location)
            if not match:
                raise _ArchiveTodayGuard(
                    f"archive.today ({mirror}) unexpected /newest/ redirect: "
                    f"{location[:120] or 'none'}")
            timestamp = match.group(1)
            if timestamp >= _ARCHIVETODAY_NO_SNAPSHOT_TS:
                # Far-future placeholder: the URL has never been archived.
                raise ValueError("no archive.today snapshot available")
            # The redirect target IS the snapshot page on the same mirror.
            return location, timestamp
        raise last_guard or ValueError("no archive.today mirrors configured")


@register_scraper
class WaybackScraper(Scraper):
    """Internet Archive Wayback Machine: last-resort scraper for bot-walled pages.

    Runs last in the SCRAPERS chain (Obscura -> Jina -> archive.today ->
    Wayback), so it only fires when the live-page scrapers and archive.today
    all fail — e.g. Reuters CAPTCHA-walling Obscura and r.jina.ai on
    2026-10-01 while the article was readable from an archived copy.

    SPN2 rescue (read mode only): when the CDX API shows no snapshot at all
    and SPN2 is configured (S3 keys + SEARCHIE_SPN_ENABLED), an on-demand
    capture is requested and polled briefly. If it completes within the
    budget the fresh snapshot is read immediately; if it is still running
    the failure message asks the caller to retry — the capture persists
    server-side, so the next read succeeds. Research sweeps (full=False)
    never trigger captures: side effects stay on explicit page reads.

    Discovery uses the CDX API, not /wayback/available: the availability
    endpoint was observed returning empty archived_snapshots even for
    heavily-crawled URLs (flaky under load). The newest 200/text/html
    capture is fetched with the `id_` modifier, which returns the raw
    original HTML without the Wayback toolbar/banner.

    Snapshot staleness is disclosed up front: a provenance line naming the
    capture timestamp is prepended to the content, so callers (and the LLM
    compression prompt) can tell an archived copy from a live read.

    Failure handling follows the "Failed to scrape {url}: ..." convention so
    _derive_engine_status and the page-reader fallback chain work unchanged.
    """
    name = "wayback"

    @property
    def enabled(self) -> bool:
        return WAYBACK_ENABLED

    async def scrape(self, session: aiohttp.ClientSession, url: str, *,
                     full: bool = False, max_bytes: int = 2097152) -> str:
        logger.info("[Sub-Agent] Deep scraping via Wayback Machine: %s", url)

        async def _do_scrape() -> str:
            timestamp, original = await self._latest_snapshot(session, url, full=full)
            snapshot_url = f"https://web.archive.org/web/{timestamp}id_/{original}"
            async with session.get(snapshot_url, timeout=WAYBACK_TIMEOUT) as resp:
                resp.raise_for_status()
                if full:
                    html = (await read_bounded(resp.content, max_bytes)).decode(
                        "utf-8", errors="replace",
                    )
                else:
                    html = await resp.text()
            # aiohttp auto-decompresses gzip by default; do NOT set an
            # Accept-Encoding header manually or the body arrives encoded.
            body = _wayback_html_to_markdown(html)
            if not body:
                raise ValueError("extracted empty content from snapshot")
            provenance = (
                f"> Note: retrieved from the Internet Archive Wayback Machine "
                f"(snapshot {self._fmt_timestamp(timestamp)}); the live page "
                f"could not be read.\n\n"
            )
            body = provenance + body
            return body if full else body[:3000]

        try:
            async for attempt in AsyncRetrying(
                **_retry_kwargs(),
                before_sleep=before_sleep_log(logger, logging.WARNING),
            ):
                with attempt:
                    return await _do_scrape()
        except Exception as e:
            logger.error("[Sub-Agent] Failed to scrape %s via Wayback: %s", url, e)
            # str(TimeoutError) is empty; name the type so the failure string
            # (surfaced in read meta) is never a bare suffix-less stub.
            return f"Failed to scrape {url}: {e or type(e).__name__}"

    @property
    def spn_ready(self) -> bool:
        """SPN2 rescue available: enabled by env AND both S3 keys present."""
        return SPN_ENABLED and bool(SPN_ACCESS_KEY) and bool(SPN_SECRET_KEY)

    async def _latest_snapshot(self, session: aiohttp.ClientSession,
                               url: str, *, full: bool = False) -> tuple[str, str]:
        """Return (timestamp, original_url) of the newest 200/text/html capture.

        Raises ValueError("no Wayback snapshot available") when the CDX query
        yields no usable snapshot — a clean "no snapshot" result, not a
        transient error, so callers can surface an honest message instead of
        retrying. In read mode (full=True) with SPN2 configured, that case
        first triggers an on-demand capture (see _spn2_rescue): the exception
        only propagates when the capture cannot be used within this read.
        """
        try:
            return await self._cdx_latest(session, url)
        except ValueError:
            if full and self.spn_ready:
                return await self._spn2_rescue(session, url)
            raise

    async def _cdx_latest(self, session: aiohttp.ClientSession,
                          url: str) -> tuple[str, str]:
        """Newest usable capture via the CDX API; ValueError when none."""
        # Percent-encode the whole target URL: CDX matchType is exact by
        # default, and unencoded '&' in the target would otherwise truncate
        # the CDX query for URLs that carry query parameters.
        cdx_url = (
            f"{WAYBACK_CDX_URL}?url={quote(url, safe='')}&output=json&limit=-1"
            f"&filter=statuscode:200&filter=mimetype:text/html"
        )
        async with session.get(cdx_url, timeout=15) as resp:
            resp.raise_for_status()
            rows = await resp.json(content_type=None)
        # rows[0] is the header ["urlkey", "timestamp", ...]; data follows.
        data = [r for r in (rows or [])[1:] if len(r) >= 3 and r[1]]
        if not data:
            raise ValueError("no Wayback snapshot available")
        return str(data[-1][1]), str(data[-1][2])

    async def _spn2_rescue(self, session: aiohttp.ClientSession,
                           url: str) -> tuple[str, str]:
        """Ask SPN2 to capture `url` now; return the fresh snapshot.

        Authenticated POST (LOW <accesskey>:<secret> S3 header), then a
        bounded poll of the job status. Three outcomes:
          - success within SPN_CAPTURE_WAIT: the payload carries the capture
            timestamp, so the caller can fetch the snapshot immediately
            (no CDX index lag involved);
          - still running: ValueError asking the caller to retry — the
            capture persists server-side, so the next read finds it;
          - failure: ValueError carrying SPN2's own message (targets can
            refuse the IA fetcher too — Reuters 401s it; archive.org also
            caps captures per URL per day).
        A per-process cooldown map prevents parallel reads of the same URL
        from double-requesting captures (archive.org dedupes server-side
        as well).
        """
        now = time.monotonic()
        last = _SPN_RECENT.get(url, 0.0)
        if now - last < SPN_REREQUEST_COOLDOWN:
            raise ValueError(
                "no Wayback snapshot available; SPN2 capture was just "
                "requested \u2014 retry in a minute")
        # Keep the cooldown map from growing without bound.
        for stale in [k for k, t in _SPN_RECENT.items() if now - t >= SPN_REREQUEST_COOLDOWN]:
            _SPN_RECENT.pop(stale, None)
        headers = {
            "Accept": "application/json",
            "Authorization": f"LOW {SPN_ACCESS_KEY}:{SPN_SECRET_KEY}",
        }
        async with session.post(SPN_SAVE_URL, headers=headers,
                                data={"url": url}, timeout=15) as resp:
            if resp.status in (401, 403):
                # Bad/insufficient keys: not transient, don't burn retries.
                raise ValueError(
                    "SPN2 rejected the capture request: unauthorized "
                    "(check SPN_ACCESS_KEY/SPN_SECRET_KEY)")
            resp.raise_for_status()
            payload = await resp.json(content_type=None)
        job_id = (payload or {}).get("job_id")
        if not job_id:
            # Verified live: SPN2 rejects inline with status:error and a
            # message (e.g. per-URL daily capture cap) and no job_id.
            message = (payload or {}).get("message") or f"HTTP {resp.status}"
            raise ValueError(f"SPN2 rejected the capture request: {message}")
        _SPN_RECENT[url] = now
        loop = asyncio.get_running_loop()
        deadline = loop.time() + SPN_CAPTURE_WAIT
        while True:
            status = await self._spn2_status(session, job_id, headers)
            state = (status or {}).get("status")
            if state == "success":
                timestamp = str((status or {}).get("timestamp") or "")
                if timestamp.isdigit() and len(timestamp) == 14:
                    return timestamp, url
                # Success without a usable timestamp: try one CDX re-query
                # (the capture may not be indexed yet).
                try:
                    return await self._cdx_latest(session, url)
                except ValueError:
                    raise ValueError(
                        "no Wayback snapshot available; SPN2 capture "
                        "succeeded but is not queryable yet \u2014 retry in a minute")
            if state == "error":
                raise ValueError(
                    f"SPN2 capture failed: "
                    f"{(status or {}).get('message') or 'unknown error'}")
            if loop.time() >= deadline:
                raise ValueError(
                    "no Wayback snapshot available; SPN2 capture is still "
                    "running \u2014 retry in a minute")
            await asyncio.sleep(min(SPN_POLL_INTERVAL,
                                    max(0.0, deadline - loop.time())))

    async def _spn2_status(self, session: aiohttp.ClientSession, job_id: str,
                           headers: dict) -> dict:
        """Poll one SPN2 job. 4xx responses are terminal (bad/unknown job)."""
        async with session.get(f"{SPN_STATUS_URL}/{job_id}", headers=headers,
                               timeout=10) as resp:
            if resp.status >= 400:
                raise ValueError(f"SPN2 status check failed: HTTP {resp.status}")
            return await resp.json(content_type=None)

    @staticmethod
    def _fmt_timestamp(timestamp: str) -> str:
        """Render a CDX timestamp (YYYYMMDDhhmmss) as a readable UTC stamp."""
        ts = timestamp.ljust(14, "0")
        try:
            return (f"{ts[0:4]}-{ts[4:6]}-{ts[6:8]} "
                    f"{ts[8:10]}:{ts[10:12]}:{ts[12:14]} UTC")
        except (ValueError, IndexError):
            return timestamp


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
# QwenCPU may need several minutes to prefill large research payloads.
SEARCHIE_OPENAI_TIMEOUT = float(os.environ.get("SEARCHIE_OPENAI_TIMEOUT", "240.0"))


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

    async def run_sweep(self, topic: str, scrape_top: int = 2) -> tuple[str, dict, list[str]]:
        """Coordinates the parallel search, URL extraction, deep scraping, and compilation.

        scrape_top: how many discovered URLs to deep-scrape into the payload
        (default 2, the historical behavior). Pass 0 to get URL discovery
        only — used by the deep-research controller (deep_research.py),
        which scrapes its own URL selection across rounds instead.
        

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
        target_urls_to_scrape = discovered_urls[:max(0, scrape_top)]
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
