"""Direct URL routing, validation and caching over the existing scraper registry.

Obscura renders locally first; Jina is the hosted fallback; archive.today and
the Wayback Machine provide archived copies (with an SPN2 on-demand capture
rescue in read mode) for bot-walled pages. No search or LLM.
The browser's own network guards protect its redirects/subrequests, not the
initial DNS preflight alone. This is not an OS-level browser sandbox.
"""
import asyncio
from collections import OrderedDict
import copy
import ipaddress
import os
import socket
import time
from urllib.parse import urlsplit

import aiohttp
from aiohttp.abc import AbstractResolver
from yarl import URL

from mega_research_sub_agent import SCRAPERS, _acquire_scraper_slot, _release_scraper_slot

MAX_BYTES = max(1, int(os.getenv("SEARCHIE_READ_MAX_BYTES", "2097152")))
# P4 (2026-11-25): byte budget for the RAW rendered-HTML intermediate from
# Obscura read-mode dumps. HTML is larger than the cleaned markdown it
# becomes, so this is deliberately looser than MAX_BYTES (which still caps
# the CLEANED content and every other scraper's output). A page whose HTML
# exceeds this fails explicitly — no partial page, unchanged doctrine.
MAX_HTML_BYTES = max(MAX_BYTES, int(os.getenv("SEARCHIE_READ_MAX_HTML_BYTES", str(8 * 1024 * 1024))))
# 90s (P1.4 companion, 2026-11-25): the fallback chain is up to four
# scrapers deep (Obscura → Jina → archive.today retries → Wayback/CDX), and
# a fully bot-walled page consumed the whole 60s deadline mid-Wayback. 90s
# leaves the last resort room to finish while staying well under caller
# tool timeouts.
TIMEOUT = max(1, float(os.getenv("SEARCHIE_READ_TIMEOUT", "90")))
CACHE_TTL = max(0, float(os.getenv("SEARCHIE_READ_CACHE_TTL", "300")))
CACHE_BYTES = max(0, int(os.getenv("SEARCHIE_READ_CACHE_BYTES", "16777216")))
MAX_PENDING = max(1, int(os.getenv("SEARCHIE_READ_MAX_PENDING", "32")))
ALLOW_JINA = os.getenv("SEARCHIE_READ_ALLOW_JINA", "1").lower() in ("1", "true", "yes")


class PageReadError(ValueError):
    """A safe, user-facing extraction failure."""


def check_address(address: str) -> None:
    ip = ipaddress.ip_address(address)
    if not ip.is_global or ip.is_multicast or ip.is_unspecified:
        raise PageReadError("Only public internet addresses may be read")
    if isinstance(ip, ipaddress.IPv6Address) and (
        ip.ipv4_mapped or ip.sixtofour or ip.teredo
        or ip in ipaddress.ip_network("64:ff9b::/96")
        or ip in ipaddress.ip_network("64:ff9b:1::/48")
    ):
        raise PageReadError("Embedded IPv4 addresses are not supported")


def validate_url(raw: str) -> str:
    if not raw or any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in raw):
        raise PageReadError("Supply one HTTP(S) URL without whitespace")
    if "\\" in raw:
        raise PageReadError("Backslashes are not allowed in URLs")
    try:
        parsed = urlsplit(raw)
        if parsed.scheme.lower() not in ("http", "https") or not parsed.hostname:
            raise PageReadError("Supply one absolute HTTP(S) URL")
        if parsed.username is not None or parsed.password is not None:
            raise PageReadError("Credentials in URLs are not allowed")
        if parsed.port not in (None, 80, 443):
            raise PageReadError("Only HTTP(S) ports 80 and 443 are supported")
        host = parsed.hostname
        if "%" in host:
            raise PageReadError("Encoded or scoped host addresses are not supported")
        if host.rstrip(".").lower() == "localhost" or host.lower().endswith(".localhost"):
            raise PageReadError("Only public internet addresses may be read")
        try:
            ipaddress.ip_address(host)
        except ValueError:
            pass
        else:
            check_address(host)
        return str(URL(raw).with_fragment(None))
    except PageReadError:
        raise
    except (ValueError, UnicodeError) as exc:
        raise PageReadError("Invalid HTTP(S) URL") from exc


def resolve_mode(query: str, mode: str) -> str:
    if mode == "read":
        validate_url(query)
        return "read"
    if mode == "auto" and query.lower().startswith(("http://", "https://")) and not any(c.isspace() for c in query):
        validate_url(query)
        return "read"
    return "research"


class PublicResolver(AbstractResolver):
    def __init__(self):
        self.delegate = aiohttp.resolver.ThreadedResolver()

    async def resolve(self, host, port=0, family=socket.AF_INET):
        addresses = await self.delegate.resolve(host, port, family)
        if not addresses:
            raise PageReadError("Host has no usable addresses")
        for address in addresses:
            check_address(address["host"])
        return addresses

    async def close(self):
        await self.delegate.close()


async def fetch_page(raw_url: str) -> dict:
    requested_url = validate_url(raw_url)
    resolver = PublicResolver()
    try:
        target = URL(requested_url)
        await resolver.resolve(target.host, target.port, socket.AF_UNSPEC)
        # This connector protects the connection to Jina. Origin redirects and
        # subresources there are fetched remotely, under Jina's security policy.
        connector = aiohttp.TCPConnector(resolver=resolver, use_dns_cache=False, limit=1)
        async with aiohttp.ClientSession(
            connector=connector, trust_env=False, cookie_jar=aiohttp.DummyCookieJar(),
            timeout=aiohttp.ClientTimeout(total=TIMEOUT, connect=10),
        ) as session:
            attempts = []
            for scraper in SCRAPERS:
                if not scraper.enabled or (scraper.name == "jina" and not ALLOW_JINA):
                    continue
                try:
                    # P4: Obscura's read-mode output is cleaned main-content
                    # markdown (its raw HTML intermediate gets the looser
                    # MAX_HTML_BYTES budget); Jina is already a readability
                    # extractor server-side. The rawfile/pdf fast-path
                    # scrapers (D2.2) also carry large intermediates. MAX_BYTES
                    # still caps every
                    # scraper's RETURNED body.
                    scraper_max = MAX_HTML_BYTES if scraper.name in ("obscura", "rawfile", "pdf") else MAX_BYTES
                    body = await scraper.scrape(session, requested_url, full=True, max_bytes=scraper_max)
                    if not body or not body.strip() or body.startswith("Failed to scrape"):
                        raise PageReadError(body or "Empty scraper output")
                    if len(body.encode("utf-8")) > MAX_BYTES:
                        raise PageReadError(f"Scraper output exceeds {MAX_BYTES} byte limit; no partial page returned")
                except Exception as exc:
                    attempts.append({"scraper": scraper.name, "status": "failed", "error": str(exc)[:500]})
                    continue
                attempts.append({"scraper": scraper.name, "status": "ok"})
                # P4: honesty flag — obscura read bodies are main-content
                # extractions, not verbatim chrome-wrapped rendering (same
                # provenance discipline as the archived-copy provenance note).
                cleaned = scraper.name == "obscura"
                return {
                    "mode": "read",
                    "page": {"requested_url": requested_url, "final_url": None,
                             "title": None, "http_status": None, "format": "markdown",
                             "content": body, "scraper": scraper.name, "truncated": False,
                             "content_chars": len(body), "fetched_at": time.time()},
                    "critical_links": [requested_url],
                    "meta": {"llm_used": False, "cached": False, "scraper_attempts": attempts,
                             "external_reader_used": scraper.name == "jina",
                             "content_cleaned": cleaned},
                }
            raise PageReadError("; ".join(f"{a['scraper']}: {a['error']}" for a in attempts)
                                or "No enabled page scrapers available")
    finally:
        await resolver.close()


class PageReader:
    """Byte-budget cache, deduplication and admission separate from research.

    Shared tasks own a deadline; a caller disconnect never cancels another caller.
    Cache entries are copied so response metadata cannot mutate stored results.
    """
    def __init__(self):
        self.cache = OrderedDict()
        self.cache_size = 0
        self.tasks = {}

    def _evict(self, key):
        _, _, size = self.cache.pop(key)
        self.cache_size -= size

    async def _run(self, key, url):
        async with asyncio.timeout(TIMEOUT):
            acquired = await _acquire_scraper_slot()
            if not acquired:
                raise PageReadError("Page reader is busy; retry later")
            try:
                result = await fetch_page(url)
            finally:
                _release_scraper_slot()
            import json
            size = len(json.dumps(result, ensure_ascii=False).encode("utf-8"))
            if CACHE_TTL and size <= CACHE_BYTES:
                while self.cache and self.cache_size + size > CACHE_BYTES:
                    self._evict(next(iter(self.cache)))
                self.cache[key] = (time.monotonic(), result, size)
                self.cache_size += size
            return result

    async def read(self, url: str) -> dict:
        # P2.2 (2026-11-25): the cache/dedup key is the URL alone — a page is
        # the same page no matter which agent asked, so concurrent reads from
        # different senders share one fetch and repeat reads hit cache.
        # Rate limiting and metrics remain per-sender upstream in server.py.
        key = validate_url(url)
        now = time.monotonic()
        for old_key, (created, _, _) in list(self.cache.items()):
            if now - created >= CACHE_TTL:
                self._evict(old_key)
        if key in self.cache:
            created, result, _ = self.cache[key]
            self.cache.move_to_end(key)
            result = copy.deepcopy(result)
            result["meta"].update(cached=True, cache_age_seconds=round(now - created, 2))
            return result
        task = self.tasks.get(key)
        if task is None:
            if len(self.tasks) >= MAX_PENDING:
                raise PageReadError("Page reader queue is full; retry later")
            task = asyncio.create_task(self._run(key, url))
            self.tasks[key] = task
            def done(future):
                self.tasks.pop(key, None)
                if not future.cancelled():
                    future.exception()
            task.add_done_callback(done)
        return copy.deepcopy(await asyncio.shield(task))

    async def close(self):
        tasks = list(self.tasks.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self.tasks.clear()
        self.cache.clear()
        self.cache_size = 0
