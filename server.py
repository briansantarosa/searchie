# -*- coding: utf-8 -*-
"""Searchie FastAPI server — in-process research sub-agent (F1)."""

import asyncio
import hashlib
import logging
import os
import socket
import sys
import time
import uuid
from contextlib import asynccontextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Optional, Literal

# server.py and mega_research_sub_agent.py live side by side, so the
# import below works without any sys.path manipulation as long as you
# run from the searchie root.
SEARCHIE_DIR = Path(__file__).resolve().parent

# Load .env (if present) BEFORE any module that reads os.environ at import
# time (financial_data, mega_research_sub_agent, page_reader). Real
# environment variables always win: load_dotenv() never overrides them.
try:
    from dotenv import load_dotenv
    load_dotenv(SEARCHIE_DIR / ".env")
except ImportError:  # pragma: no cover
    pass

# Financial data helper (yfinance-backed ticker detection + chart fetch)
import financial_data  # noqa: E402

# Shared utilities (JSON extraction, key normalization)
import searchie_utils  # noqa: E402
import page_reader  # noqa: E402

_page_reader = page_reader.PageReader()

# F1: the research sub-agent runs in-process. This replaces the previous
# subprocess-per-request model and gives us a long-lived agent with a
# persistent aiohttp session, AsyncOpenAI client, and (in C1) the
# cross-request result cache.
from mega_research_sub_agent import MegaResearchSubAgent, run_research  # noqa: E402
import mega_research_sub_agent  # noqa: E402  (module ref: stage-hook wiring)
from deep_research import DeepResearchController, deep_config, DEEP_RUN_DIR  # noqa: E402

# Prometheus metrics (E2). Imported lazily so that the prometheus_client
# dependency is optional — if it's missing, /metrics simply doesn't get
# registered and the rest of the server works fine.
try:
    from prometheus_client import (
        CONTENT_TYPE_LATEST,
        Counter,
        Gauge,
        Histogram,
        generate_latest,
    )
    _PROMETHEUS_AVAILABLE = True
except ImportError:  # pragma: no cover
    _PROMETHEUS_AVAILABLE = False

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

# E3: If SEARCHIE_JSON_LOGS=1 is set, replace the root handler with a
# JSON formatter so logs are easy to ship to Loki / ELK / Datadog.
if os.environ.get("SEARCHIE_JSON_LOGS", "").lower() in ("1", "true", "yes"):
    try:
        from pythonjsonlogger import jsonlogger
        handler = logging.StreamHandler()
        handler.setFormatter(jsonlogger.JsonFormatter(
            "%(asctime)s %(levelname)s %(name)s %(message)s",
            rename_fields={"asctime": "ts", "levelname": "level", "name": "logger"},
        ))
        root = logging.getLogger()
        # Replace any existing handlers (basicConfig may have added one).
        for h in list(root.handlers):
            root.removeHandler(h)
        root.addHandler(handler)
        root.setLevel(logging.INFO)
    except ImportError:
        # python-json-logger is in requirements.txt but if it's missing for
        # any reason, fall back to plain text.
        pass

# E4: If SEARCHIE_LOG_FILE is set, also tee logs to that file. Useful for
# ops who want a durable log alongside the stderr stream. The file is
# opened in append mode; the directory must already exist.
_log_file = os.environ.get("SEARCHIE_LOG_FILE")
if _log_file:
    try:
        _file_handler = logging.FileHandler(_log_file, mode="a", encoding="utf-8")
        _file_handler.setFormatter(logging.Formatter(
            "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        ))
        logging.getLogger().addHandler(_file_handler)
    except Exception as _e:
        # Don't crash the server over a log file; warn and continue.
        logging.getLogger("SearchieServer").warning(
            "[STARTUP] Could not open SEARCHIE_LOG_FILE=%s: %s", _log_file, _e,
        )

try:
    from fastapi import FastAPI, HTTPException, Request
    from pydantic import BaseModel, ConfigDict, Field
except ImportError:
    # Fallback imports with defaults for type checking / inspection tools (e.g. Claude Code IDE)
    class _MissingClass:
        def __init__(self, *a, **k): pass
        @staticmethod
        def Field(*a, **k): return None  # pragma: no cover
    
    FastAPI = _MissingClass
    HTTPException = _MissingClass


# --- Pydantic models ----------------------------------------------------------


class ChatRequest(BaseModel):
    """Payload from another agent."""

    # P2.4 (2026-11-25): pydantic v2 ConfigDict — class Config is deprecated
    # and warned on every doomed-spawn startup (see the 375MB log incident).
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "sender": "Memorosa",
                "query": "recent developments in CRISPR gene therapy 2025",
            }
        }
    )

    sender: str = Field(description="Name/ID of the calling agent for logging")
    query: str = Field(..., min_length=1, max_length=2048, description="Research question or a single HTTP(S) URL")
    mode: Literal["auto", "research", "read", "deep"] = "auto"
    resume: Optional[str] = Field(
        default=None,
        description="(POST /research only) resume a persisted deep run by run_id",
    )
    # P3.2 (2026-11-25): per-request deep budget overrides. Effective on
    # POST /research and /chat mode=deep; clamped to the server's env
    # ceilings (SEARCHIE_DEEP_MAX_ROUNDS / _MAX_URLS), never above them.
    max_rounds: Optional[int] = Field(
        default=None, ge=1, le=1000,
        description="(deep mode) override the round budget, clamped to the server ceiling",
    )
    max_urls: Optional[int] = Field(
        default=None, ge=1, le=100000,
        description="(deep mode) override the URL-scrape budget, clamped to the server ceiling",
    )


class PageContent(BaseModel):
    requested_url: str
    final_url: Optional[str] = None
    title: Optional[str] = None
    format: Literal["markdown", "text"]
    content: str
    scraper: str
    http_status: Optional[int] = None
    truncated: bool
    content_chars: int
    fetched_at: float


class SearchieResponse(BaseModel):
    """Compressed research result."""

    mode: Literal["research", "read"] = "research"
    page: Optional[PageContent] = None

    # Normal path
    consolidated_facts: list[str] = Field(
        default=[], description="4-5 dense sentences with dates, names, metrics"
    )
    contradictions_or_anomalies: list[str] = Field(default=[])
    critical_links: list[str] = Field(default=[])

    # Error / fallback path
    error: Optional[str] = Field(default=None)
    raw_fallback: Optional[str] = Field(default=None)
    elapsed_seconds: Optional[float] = Field(
        default=None,
        description="Wall-clock time the research took. Set on timeouts so callers can diagnose.",
    )

    # D5: Per-engine success metadata. Keyed by engine name; values are
    # strings like "ok" / "skipped" / "failed" / "no_match" / "empty".
    # For jina (which scrapes N URLs), the value is a list of per-URL statuses.
    meta: Optional[dict] = Field(
        default=None,
        description="Run metadata: per-engine status, timing, etc.",
    )

    # D3: Same facts as consolidated_facts, but with explicit source URL bindings.
    # facts_with_citations is the richer form; consolidated_facts is preserved
    # for backward compatibility.
    facts_with_citations: Optional[list[dict]] = Field(
        default=None,
        description="Same as consolidated_facts, with [N] markers bound to source URLs.",
    )

    # --- Deep research mode (mode: "deep", deepplan.md Chunk 4) ----------------
    # A deep run is iterative (plan -> sweep -> scrape -> extract -> reflect
    # over multiple rounds) and ends with a full cited report. The classic
    # fields above stay populated for backward compatibility:
    # consolidated_facts carries the fact texts, contradictions_or_anomalies
    # the accumulated contradictions, critical_links the top 5 sources.
    report_title: Optional[str] = Field(default=None, description="Deep mode: report title")
    summary: Optional[str] = Field(default=None, description="Deep mode: executive summary")
    report_markdown: Optional[str] = Field(default=None, description="Deep mode: full markdown report with [N] citations")
    open_gaps: Optional[list[str]] = Field(default=None, description="Deep mode: questions the research could not answer")
    sources: Optional[list[str]] = Field(default=None, description="Deep mode: every source URL, index i = citation [i+1]")
    rounds_used: Optional[int] = Field(default=None, description="Deep mode: research rounds executed")
    stop_reason: Optional[str] = Field(default=None, description="Deep mode: why the loop stopped (sufficient / budget cap)")


class DeepJobCreated(BaseModel):
    """Response to POST /research (async deep-research job)."""
    job_id: str = Field(description="Opaque job id; poll GET /research/{job_id}")
    status: str = "queued"
    poll: str = Field(description="Relative URL to poll for status/result")


class DeepJobStatus(BaseModel):
    """Response to GET /research/{job_id}."""

    # P2.4 (2026-11-25): pydantic v2 ConfigDict (class Config deprecated).
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "consolidated_facts": [
                    "CRISPR gene therapy made a breakthrough in treating sickle cell disease using ExaGenesis's experimental drug...",
                ],
                "contradictions_or_anomalies": [],
                "critical_links": ["https://www.nature.com/articles/..."],
                "meta": {"engines": {"wikipedia": "ok", "tavily": "ok", "exa": "ok", "jina": ["ok"]}},
            }
        }
    )

    job_id: str
    status: Literal["queued", "running", "done", "error"]
    query: str
    created_at: float = Field(description="unix seconds when the job was accepted")
    progress: Optional[dict] = Field(default=None, description="Live progress snapshot while running (round, facts, sources, ...)")
    result: Optional[dict] = Field(default=None, description="Full SearchieResponse payload once status=done")
    error: Optional[str] = Field(default=None, description="Error message once status=error")
    finished_at: Optional[float] = Field(default=None, description="unix seconds when the job finished (done or error)")


# --- Server lifecycle ---------------------------------------------------------

_searchie_running: bool = False
_searchie_task: Optional[asyncio.Task] = None
logger = logging.getLogger("SearchieServer")


# --- Phase 7: Sender normalization for metrics --------------------------------
# To prevent unbounded cardinality in Prometheus labels, we normalize
# sender strings to a small set of expected values.
# If the sender doesn't match any known pattern, we use "unknown".
_KNOWN_SENDERS = frozenset({
    "fastai_bridge",
    "sagent_bridge",
    "memorosa",
    "searchie",
    "test-sender",
})


def _normalize_sender_for_metrics(sender: str) -> str:
    """Normalize a sender string for use in Prometheus labels.

    This prevents unbounded cardinality from arbitrary sender strings.
    """
    # Try exact match first
    if sender in _KNOWN_SENDERS:
        return sender
    # Try case-insensitive match
    sender_lower = sender.lower()
    if sender_lower in _KNOWN_SENDERS:
        return sender_lower
    # Check if it contains a known sender name
    for known in _KNOWN_SENDERS:
        if known in sender_lower:
            return known
    # Default to "unknown" for unrecognized senders
    return "unknown"


# --- Per-sender rate limit (B7) ----------------------------------------------

class TokenBucketRateLimiter:
    """In-memory per-key token bucket. Not shared across processes.

    Each `key` (typically the calling agent's `sender` string) gets a bucket
    with `capacity` tokens, refilled at `rate` tokens/second. `acquire()` is
    non-blocking: it returns False instead of waiting when the bucket is empty.

    Phase 7: Includes max bucket count, idle expiration, and periodic cleanup
    to prevent unbounded memory growth from arbitrary sender strings.
    """

    def __init__(self, rate: float, capacity: int, max_buckets: int = 1000, idle_timeout: float = 3600.0):
        if rate <= 0:
            raise ValueError("rate must be > 0")
        if capacity <= 0:
            raise ValueError("capacity must be > 0")
        self.rate = rate
        self.capacity = capacity
        self.max_buckets = max_buckets
        self.idle_timeout = idle_timeout
        # key -> [tokens, last_refill_monotonic]
        self._buckets: dict[str, list[float]] = {}
        self._lock = asyncio.Lock()

    async def acquire(self, key: str) -> bool:
        """Try to consume one token. Returns True if successful, False if rate-limited."""
        async with self._lock:
            now = asyncio.get_event_loop().time()
            bucket = self._buckets.get(key)
            if bucket is None:
                # Phase 7: Evict idle buckets if we're at the max
                if len(self._buckets) >= self.max_buckets:
                    self._evict_idle(now)
                bucket = [float(self.capacity), now]
                self._buckets[key] = bucket
            tokens, last = bucket
            # Refill based on elapsed time
            elapsed = max(0.0, now - last)
            tokens = min(float(self.capacity), tokens + elapsed * self.rate)
            if tokens >= 1.0:
                bucket[0] = tokens - 1.0
                bucket[1] = now
                return True
            bucket[0] = tokens
            bucket[1] = now
            return False

    def _evict_idle(self, now: float) -> None:
        """Remove buckets that haven't been used recently."""
        expired = [k for k, (_, last) in self._buckets.items() if now - last > self.idle_timeout]
        for k in expired:
            self._buckets.pop(k, None)
        # If still at max, evict the oldest bucket
        if len(self._buckets) >= self.max_buckets:
            oldest_key = min(self._buckets.items(), key=lambda kv: kv[1][1])[0]
            self._buckets.pop(oldest_key, None)

    async def cleanup(self) -> int:
        """Remove idle buckets. Returns the number of buckets removed."""
        async with self._lock:
            now = asyncio.get_event_loop().time()
            before = len(self._buckets)
            self._evict_idle(now)
            return before - len(self._buckets)

    def size(self) -> int:
        """Return the current number of buckets."""
        return len(self._buckets)


# Initialize from env. Defaults: 1 req/s sustained, burst of 5.
SEARCHIE_RATE_LIMIT_RPS = float(os.environ.get("SEARCHIE_RATE_LIMIT_RPS", "1.0"))
SEARCHIE_RATE_LIMIT_BURST = int(os.environ.get("SEARCHIE_RATE_LIMIT_BURST", "5"))
SEARCHIE_TIMEOUT = int(os.environ.get("SEARCHIE_TIMEOUT", "1200"))
# Phase 7: Rate limiter memory bounds
SEARCHIE_RATE_LIMIT_MAX_BUCKETS = int(os.environ.get("SEARCHIE_RATE_LIMIT_MAX_BUCKETS", "1000"))
SEARCHIE_RATE_LIMIT_IDLE_TIMEOUT = float(os.environ.get("SEARCHIE_RATE_LIMIT_IDLE_TIMEOUT", "3600"))

_rate_limiter = TokenBucketRateLimiter(
    rate=SEARCHIE_RATE_LIMIT_RPS,
    capacity=SEARCHIE_RATE_LIMIT_BURST,
    max_buckets=SEARCHIE_RATE_LIMIT_MAX_BUCKETS,
    idle_timeout=SEARCHIE_RATE_LIMIT_IDLE_TIMEOUT,
)

# --- Research admission control (Phase 1) ----------------------------------
# A process-wide semaphore that limits how many full research workflows can
# run concurrently. This protects external APIs, scrapers, CPU, memory, and
# subprocesses from being overwhelmed by a burst of requests.
# Default is 2, which means at most 2 full research sweeps run at once.
# Set to 0 to disable (no limit).
SEARCHIE_RESEARCH_CONCURRENCY = int(os.environ.get("SEARCHIE_RESEARCH_CONCURRENCY", "2"))
SEARCHIE_RESEARCH_QUEUE_TIMEOUT = int(os.environ.get("SEARCHIE_RESEARCH_QUEUE_TIMEOUT", "60"))

# Semaphore is created lazily in lifespan/startup so it binds to the correct
# event loop. We store it as a module-level variable.
_research_semaphore: Optional[asyncio.Semaphore] = None


def get_research_semaphore() -> Optional[asyncio.Semaphore]:
    """Return the research semaphore, creating it lazily.

    Returns None if SEARCHIE_RESEARCH_CONCURRENCY is 0 (disabled).
    """
    global _research_semaphore
    if SEARCHIE_RESEARCH_CONCURRENCY <= 0:
        return None
    if _research_semaphore is None:
        _research_semaphore = asyncio.Semaphore(SEARCHIE_RESEARCH_CONCURRENCY)
    return _research_semaphore


async def _acquire_research_slot() -> bool:
    """Try to acquire a research slot within the queue timeout.

    Returns True if acquired, False if timed out waiting.
    """
    sem = get_research_semaphore()
    if sem is None:
        # Admission control is disabled
        return True
    try:
        await asyncio.wait_for(sem.acquire(), timeout=SEARCHIE_RESEARCH_QUEUE_TIMEOUT)
        return True
    except asyncio.TimeoutError:
        return False


def _release_research_slot() -> None:
    """Release a research slot if admission control is enabled."""
    sem = get_research_semaphore()
    if sem is not None:
        sem.release()


# --- P2.1: dedicated deep-research admission (2026-11-25) ---------------------
# Deep runs hold a slot for 5-15 minutes; sharing /chat's research semaphore
# meant two concurrent deep jobs starved interactive sweeps until the queue
# timeout fired. Deep jobs get their own (default 1-slot) lane instead.
SEARCHIE_DEEP_CONCURRENCY = int(os.environ.get("SEARCHIE_DEEP_CONCURRENCY", "1"))
SEARCHIE_DEEP_QUEUE_TIMEOUT = int(os.environ.get("SEARCHIE_DEEP_QUEUE_TIMEOUT", "900"))

_deep_semaphore: Optional[asyncio.Semaphore] = None


def get_deep_semaphore() -> Optional[asyncio.Semaphore]:
    """Return the deep-research semaphore, creating it lazily (0 disables)."""
    global _deep_semaphore
    if SEARCHIE_DEEP_CONCURRENCY <= 0:
        return None
    if _deep_semaphore is None:
        _deep_semaphore = asyncio.Semaphore(SEARCHIE_DEEP_CONCURRENCY)
    return _deep_semaphore


async def _acquire_deep_slot() -> bool:
    """Acquire a deep-research slot within the deep queue timeout."""
    sem = get_deep_semaphore()
    if sem is None:
        return True
    try:
        await asyncio.wait_for(sem.acquire(), timeout=SEARCHIE_DEEP_QUEUE_TIMEOUT)
        return True
    except asyncio.TimeoutError:
        return False


def _release_deep_slot() -> None:
    sem = get_deep_semaphore()
    if sem is not None:
        sem.release()


# --- P2.4: workflow stage telemetry (for /health/queue) -----------------------
# Tracks the current phase (admitted / sweep:engines / sweep:scrape / compress
# / deep:roundN) of each active research workflow. Keys are truncated SHA-1
# hashes of the cache key — /health/queue must not expose prompts.
_active_stages: dict[str, dict] = {}
_stage_key_ctx: ContextVar[Optional[str]] = ContextVar("searchie_stage_key", default=None)


def _stage_hook(stage: str) -> None:
    """Installed as mega_research_sub_agent.STAGE_HOOK; phase boundaries."""
    key = _stage_key_ctx.get()
    if not key:
        return
    entry = _active_stages.get(key)
    if entry is not None:
        entry["stage"] = stage
        entry["stage_since"] = time.time()


# Wire the hook into the research module.
mega_research_sub_agent.STAGE_HOOK = _stage_hook


def _stage_key_for(research_key: str) -> str:
    """Hash a cache key into a short, prompt-free stage id."""
    return hashlib.sha1(research_key.encode()).hexdigest()[:10]


# --- In-flight task registry (Phase 2) -------------------------------------
# Maps research keys to asyncio.Tasks so that identical simultaneous queries
# share a single research workflow instead of each running independently.
# This prevents duplicate work when multiple callers ask the same question.

_inflight_tasks: dict[str, asyncio.Task] = {}
_inflight_task_owners: dict[str, set] = {}  # key -> set of caller identifiers


async def _get_or_create_inflight_task(
    key: str, caller_id: str, coro_factory
) -> tuple[asyncio.Task, bool]:
    """Get an existing in-flight task for `key`, or create a new one.

    Args:
        key: The research cache key (sender|normalized_query).
        caller_id: A unique identifier for the caller (e.g. request id).
        coro_factory: A callable that returns a new coroutine for the research.

    Returns:
        A tuple of (task, is_new) where is_new is True if a new task was created.
    """
    # Check if there's already a task running for this key
    existing_task = _inflight_tasks.get(key)
    if existing_task is not None and not existing_task.done():
        # Register this caller as an owner of the shared task
        owners = _inflight_task_owners.setdefault(key, set())
        owners.add(caller_id)
        return existing_task, False

    # Create a new task
    task = asyncio.create_task(coro_factory())
    _inflight_tasks[key] = task
    _inflight_task_owners[key] = {caller_id}

    # Ensure cleanup when the task completes
    def _cleanup(fut: asyncio.Task):
        _inflight_tasks.pop(key, None)
        _inflight_task_owners.pop(key, None)

    task.add_done_callback(_cleanup)
    return task, True


def _remove_inflight_owner(key: str, caller_id: str) -> None:
    """Remove a caller from the owner set of an in-flight task.

    If no owners remain, the task is cancelled.
    """
    owners = _inflight_task_owners.get(key)
    if owners is not None:
        owners.discard(caller_id)
        if not owners:
            task = _inflight_tasks.get(key)
            if task is not None and not task.done():
                task.cancel()


# --- Query result cache (C1) -----------------------------------------------

# In-memory TTL cache for /chat results. Keyed by (sender, normalized_query).
# Research results are highly reusable across agents and minutes-apart calls
# so even a short TTL dramatically reduces the load on the LLM and search APIs.
#
# For now this is in-process only; a multi-process deployment would need a
# shared cache (Redis, memcached) — see C1 in the roadmap for follow-ups.

SEARCHIE_CACHE_TTL = int(os.environ.get("SEARCHIE_CACHE_TTL", "3600"))        # 1 hour
SEARCHIE_CACHE_MAX_SIZE = int(os.environ.get("SEARCHIE_CACHE_MAX_SIZE", "1024"))

# key -> (expires_at_monotonic, response_payload_dict)
# No lock: FastAPI runs in a single asyncio loop, and dict updates are atomic
# at the bytecode level. An earlier asyncio.Lock version caused issues because
# the lock binds to the first loop that uses it, and tests/callers can be
# in different loops.
_query_cache: dict[str, tuple[float, dict]] = {}


def _cache_is_enabled() -> bool:
    """Dynamic check so tests can toggle the cache by setting TTL=0 at runtime."""
    return SEARCHIE_CACHE_TTL > 0


def _normalize_query_for_cache(query: str) -> str:
    """Normalize a query for cache-key purposes: lowercase, collapse whitespace."""
    return " ".join(query.lower().split())


def _make_cache_key(query: str) -> str:
    """Cache/dedup key for a research query.

    P2.2 (2026-11-25): the sender was dropped from the key — web facts don't
    depend on who asked, so a query researched for one agent is a cache hit
    (and a shareable in-flight task) for another. Per-sender concerns — rate
    limiting and metrics — still use the sender directly.
    """
    return _normalize_query_for_cache(query)


def _deep_cache_key(query: str, max_rounds: Optional[int] = None,
                    max_urls: Optional[int] = None) -> str:
    """Deep result-cache key (P3.2). Non-default budget overrides join the
    key so a quick 2-round pass never serves (or shadows) a full-depth run."""
    key = f"{_make_cache_key(query)}|deep"
    if max_rounds is not None or max_urls is not None:
        key += f"|r{max_rounds or ''}u{max_urls or ''}"
    return key


def _deep_config_for(body: "ChatRequest") -> dict:
    """Deep budget config with per-request overrides clamped to env ceilings (P3.2)."""
    cfg = deep_config()
    if body.max_rounds is not None:
        cfg["max_rounds"] = max(1, min(int(body.max_rounds), cfg["max_rounds"]))
    if body.max_urls is not None:
        cfg["max_urls"] = max(1, min(int(body.max_urls), cfg["max_urls"]))
    return cfg


async def _cache_get(key: str):
    """Return (payload, age_seconds) on hit, None on miss/expired/disabled."""
    if not _cache_is_enabled():
        return None
    entry = _query_cache.get(key)
    if entry is None:
        return None
    expires_at, value = entry
    now = time.monotonic()
    if now >= expires_at:
        _query_cache.pop(key, None)
        return None
    remaining = expires_at - now
    age_seconds = SEARCHIE_CACHE_TTL - remaining
    return value, age_seconds


async def _cache_put(key: str, value: dict) -> None:
    """Store a value with the configured TTL; evicts expired/oldest at cap."""
    if not _cache_is_enabled():
        return
    # Cap enforcement: first try to evict expired, then oldest.
    if len(_query_cache) >= SEARCHIE_CACHE_MAX_SIZE:
        now = time.monotonic()
        expired_keys = [k for k, (exp, _) in _query_cache.items() if exp <= now]
        for k in expired_keys:
            _query_cache.pop(k, None)
        if len(_query_cache) >= SEARCHIE_CACHE_MAX_SIZE:
            oldest_key = min(_query_cache.items(), key=lambda kv: kv[1][0])[0]
            _query_cache.pop(oldest_key, None)
    _query_cache[key] = (time.monotonic() + SEARCHIE_CACHE_TTL, value)


async def _cache_clear() -> int:
    """Drop all entries. Returns the number of entries removed. Useful for tests."""
    n = len(_query_cache)
    _query_cache.clear()
    return n


async def _cache_size() -> int:
    """Number of entries currently in the cache (including expired-but-not-yet-evicted)."""
    return len(_query_cache)


# Phase 7: Periodic cache cleanup
SEARCHIE_CACHE_CLEANUP_INTERVAL = int(os.environ.get("SEARCHIE_CACHE_CLEANUP_INTERVAL", "300"))  # 5 minutes
_last_cache_cleanup = 0.0


async def _cache_periodic_cleanup() -> int:
    """Remove expired entries from the cache. Called periodically.

    Returns the number of entries removed.
    """
    global _last_cache_cleanup
    now = time.monotonic()
    if now - _last_cache_cleanup < SEARCHIE_CACHE_CLEANUP_INTERVAL:
        return 0
    _last_cache_cleanup = now
    if not _cache_is_enabled():
        return 0
    expired_keys = [k for k, (exp, _) in _query_cache.items() if exp <= now]
    for k in expired_keys:
        _query_cache.pop(k, None)
    return len(expired_keys)


# --- F1: long-lived sub-agent (module-level singleton) ----------------------

# The agent is created lazily on first use and then reused for the lifetime
# of the server process. This gives us:
#   - a persistent AsyncOpenAI client (no per-request reconnect)
#   - a shared result cache that survives across requests (C1)
#   - a single set of module-level env-var reads at import time
#
# Note: MegaResearchSubAgent.__init__ is sync (it just builds the OpenAI
# client), so the lazy init doesn't need to be async.

_agent: Optional[MegaResearchSubAgent] = None


def get_agent() -> MegaResearchSubAgent:
    """Return the singleton sub-agent, creating it on first call."""
    global _agent
    if _agent is None:
        logger.info("[STARTUP] Initializing MegaResearchSubAgent (in-process)")
        _agent = MegaResearchSubAgent()
        logger.info("[STARTUP] MegaResearchSubAgent ready (model=%s)", _agent.model_name)
    return _agent


# --- Phase 1 metrics -------------------------------------------------------
if _PROMETHEUS_AVAILABLE:
    RESEARCH_ACTIVE = Gauge(
        "searchie_research_active",
        "Number of currently active research workflows.",
    )
    RESEARCH_QUEUE_WAIT = Histogram(
        "searchie_research_queue_wait_seconds",
        "Time spent waiting to acquire a research slot.",
        buckets=(0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0, 30.0, 60.0, 120.0),
    )
    RESEARCH_QUEUE_DEPTH = Gauge(
        "searchie_research_queue_depth",
        "Number of requests currently waiting for a research slot.",
    )

# --- Phase 2 metrics -------------------------------------------------------
if _PROMETHEUS_AVAILABLE:
    INFLIGHT_DEDUP_HITS = Counter(
        "searchie_inflight_dedup_hits_total",
        "Number of requests that were deduplicated via the in-flight task registry.",
        labelnames=("sender",),
    )
    INFLIGHT_TASKS_CREATED = Counter(
        "searchie_inflight_tasks_created_total",
        "Number of new in-flight research tasks created.",
    )
    INFLIGHT_SHARED_CANCEL = Counter(
        "searchie_inflight_shared_cancellations_total",
        "Number of times a shared in-flight task was cancelled.",
    )
    # Deep research jobs (deepplan.md Chunk 5). Note: per-job round counts
    # live in the searchie_deep_rounds histogram (a plain _total counter
    # would be meaningless summed across runs).
    DEEP_JOBS = Counter(
        "searchie_deep_jobs_total",
        "Deep-research jobs by outcome.",
        labelnames=("sender", "outcome"),  # outcome: success | error | queue_timeout | cancelled
    )
    DEEP_ACTIVE = Gauge(
        "searchie_deep_active",
        "Number of currently active deep-research jobs.",
    )
    DEEP_ROUNDS = Histogram(
        "searchie_deep_rounds",
        "Rounds used per completed deep-research job.",
        buckets=(1, 2, 3, 5, 8, 10, 15, 20),
    )
    DEEP_STOP_REASONS = Counter(
        "searchie_deep_stop_reason_total",
        "Why deep-research loops stopped (normalized reason).",
        labelnames=("reason",),
    )

# --- FastAPI app --------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI):
    """FastAPI lifespan: run real startup checks, then yield to serve traffic."""
    host = os.environ.get("SEARCHIE_HOST", "0.0.0.0")
    port = int(os.environ.get("SEARCHIE_PORT", "21000"))
    logger.info("[STARTUP] Searchie API initializing on %s:%d", host, port)

    # Warn (don't fail) if search API keys are missing.
    if not os.environ.get("TAVILY_API_KEY"):
        logger.warning(
            "[STARTUP] TAVILY_API_KEY is not set; the Tavily engine will be skipped"
        )
    if not os.environ.get("EXA_API_KEY"):
        logger.warning(
            "[STARTUP] EXA_API_KEY is not set; the Exa engine will be skipped"
        )
    # F1: warm the in-process agent at startup so the first request is fast
    # and any config issues surface immediately.
    get_agent()

    logger.info("[STARTUP] Searchie API ready")
    logger.info(
        "[STARTUP] Rate limit: %.2f req/s, burst %d; sub-agent timeout: %d s",
        SEARCHIE_RATE_LIMIT_RPS, SEARCHIE_RATE_LIMIT_BURST, SEARCHIE_TIMEOUT,
    )
    if _cache_is_enabled():
        logger.info(
            "[STARTUP] Result cache: TTL %d s, max %d entries",
            SEARCHIE_CACHE_TTL, SEARCHIE_CACHE_MAX_SIZE,
        )
    else:
        logger.info("[STARTUP] Result cache: disabled (SEARCHIE_CACHE_TTL=%d)", SEARCHIE_CACHE_TTL)

    if _PROMETHEUS_AVAILABLE:
        logger.info(
            "[STARTUP] Research concurrency: %d (queue timeout %ds)",
            SEARCHIE_RESEARCH_CONCURRENCY, SEARCHIE_RESEARCH_QUEUE_TIMEOUT,
        )

    yield

    await _page_reader.close()

    # Phase 3: Close persistent HTTP clients during shutdown
    if _agent is not None:
        try:
            await _agent.close()
        except Exception as e:
            logger.warning("[SHUTDOWN] Error closing agent HTTP clients: %s", e)
    # Phase 3: Close the reusable probe client
    global _probe_client
    if _probe_client is not None:
        try:
            await _probe_client.close()
        except Exception as e:
            logger.warning("[SHUTDOWN] Error closing probe client: %s", e)
        _probe_client = None

    logger.info("[SHUTDOWN] Searchie API server shutting down")


# --- Phase 3: Reusable probe client ------------------------------------------
_probe_client = None

# --- Phase 8: Health probe rate limiting ------------------------------------
# Prevents frequent health probes from consuming LLM inference slots.
SEARCHIE_HEALTH_PROBE_RATE_LIMIT = float(os.environ.get("SEARCHIE_HEALTH_PROBE_RATE_LIMIT", "1.0"))  # 1 probe per second
SEARCHIE_HEALTH_PROBE_RATE_BURST = int(os.environ.get("SEARCHIE_HEALTH_PROBE_RATE_BURST", "3"))  # burst of 3
_health_probe_limiter = TokenBucketRateLimiter(
    rate=SEARCHIE_HEALTH_PROBE_RATE_LIMIT,
    capacity=SEARCHIE_HEALTH_PROBE_RATE_BURST,
)

# Track last successful probe time for metrics
_last_successful_probe: float = 0.0

# --- Phase 9: API authentication ---------------------------------------------
# Optional bearer token authentication for the /chat endpoint.
# If SEARCHIE_API_TOKEN is set, requests must include
# "Authorization: Bearer <token>" header.
SEARCHIE_API_TOKEN = os.environ.get("SEARCHIE_API_TOKEN")

# Maximum sender string length to prevent abuse
SEARCHIE_SENDER_MAX_LENGTH = int(os.environ.get("SEARCHIE_SENDER_MAX_LENGTH", "128"))


# --- FastAPI app --------------------------------------------------------------

app = FastAPI(
    title="Searchie",
    version="0.1.0",
    description=(
        "Research Sub-Agent: parallel multi-engine web search → deep scraping → "
        "compressed JSON for downstream agents."
    ),
    lifespan=lifespan,
)


# --- Health endpoints (E1) ---------------------------------------------------


@app.get("/health", tags=["health"])
async def health():
    """Liveness probe — fast API-only heartbeat.

    Returns 200 as long as the process is up. Use this for k8s liveness
    probes / load balancer health checks.
    """
    return {"status": "ok", "version": "0.1.0"}


@app.get("/health/queue", tags=["health"])
async def health_queue():
    """Safe queue summary — exposes internal queue depths without sensitive data.

    Returns counts of active/in-flight operations. Does NOT expose prompts,
    API keys, or raw queries.
    """
    # Count active research tasks
    active_research = len([t for t in _inflight_tasks.values() if not t.done()])
    # Count active scrapers (approximate)
    active_scrapers = 0  # Would need to track this in the scraper code
    # P2.4: active single-URL reads (dedup queue depth of the page reader)
    active_reads = len(_page_reader.tasks)
    # P2.4: workflow stage telemetry — current phase + elapsed per active
    # workflow. Keys are SHA-1 prefixes; prompts/queries are never exposed.
    now_ts = time.time()
    active_stages = [
        {
            "id": key,
            "sender": entry.get("sender"),
            "stage": entry.get("stage"),
            "stage_seconds": round(now_ts - entry.get("stage_since", now_ts), 1),
            "elapsed_seconds": round(now_ts - entry.get("since", now_ts), 1),
        }
        for key, entry in list(_active_stages.items())
    ]
    # Cache size
    cache_entries = await _cache_size() if _cache_is_enabled() else 0
    # Rate limiter bucket count
    rate_limiter_buckets = _rate_limiter.size()

    body = {
        "active_research_tasks": active_research,
        "active_deep_jobs": len([j for j in _deep_jobs.values() if j["status"] in ("queued", "running")]),
        "active_reads": active_reads,
        "active_stages": active_stages,
        "cache_entries": cache_entries,
        "rate_limiter_buckets": rate_limiter_buckets,
        "research_concurrency": SEARCHIE_RESEARCH_CONCURRENCY,
        "research_queue_timeout": SEARCHIE_RESEARCH_QUEUE_TIMEOUT,
        "deep_concurrency": SEARCHIE_DEEP_CONCURRENCY,
        "deep_queue_timeout": SEARCHIE_DEEP_QUEUE_TIMEOUT,
        "cache_ttl": SEARCHIE_CACHE_TTL if _cache_is_enabled() else 0,
        "cache_max_size": SEARCHIE_CACHE_MAX_SIZE,
    }
    return body


@app.get("/health/ready", tags=["health"])
async def health_ready():
    """Readiness probe — validates that all required config is present.

    Checks (F1: the in-process model means we no longer probe the venv
    Python or the sub-agent script path — those would only have caught
    subprocess-related config errors):
      - TAVILY_API_KEY is set (warning if not — engine will be skipped)
      - EXA_API_KEY is set (warning if not — engine will be skipped)
      - LLM endpoint is configured

    Returns 200 if the server can accept traffic, 503 if a critical resource
    is missing. Use this for k8s readiness probes.

    For a deep probe that actually pings the LLM and search APIs, see
    /health/probe.
    """
    checks: dict[str, dict] = {}

    # API keys (non-fatal: search engines will skip with a warning)
    checks["tavily_api_key"] = (
        {"status": "ok"} if os.environ.get("TAVILY_API_KEY")
        else {"status": "skipped", "reason": "TAVILY_API_KEY not set; engine will be skipped"}
    )
    checks["exa_api_key"] = (
        {"status": "ok"} if os.environ.get("EXA_API_KEY")
        else {"status": "skipped", "reason": "EXA_API_KEY not set; engine will be skipped"}
    )
    checks["llm_endpoint"] = (
        # D-cleanup (2026-11-26): reuse the agent module's REQUIRED config
        # constants — the old duplicate os.environ.get() read here carried its
        # own stale fallback (localhost:8080 / qwen3.6) that could drift from
        # what the agent actually uses.
        {"status": "ok", "url": mega_research_sub_agent.OPENAI_BASE_URL}
    )

    body = {
        "status": "ready",
        "checks": checks,
    }
    return body


@app.get("/health/probe", tags=["health"])
async def health_probe(request: Request):
    """Deep readiness probe — actually pings the LLM and yfinance.

    Phase 8: Rate-limited to prevent frequent probes from consuming
    LLM inference slots. Uses a reusable probe client.
    """
    # Phase 8: Rate limit health probes
    if not await _health_probe_limiter.acquire("health_probe"):
        raise HTTPException(
            status_code=429,
            detail="Health probe rate limited. Try again later.",
        )
    from openai import AsyncOpenAI

    # D-cleanup (2026-11-26): probe the EXACT config the research agent uses
    # (required env constants from the mega module) — no private fallbacks.
    base_url = mega_research_sub_agent.OPENAI_BASE_URL
    api_key = mega_research_sub_agent.OPENAI_API_KEY
    model = mega_research_sub_agent.MODEL_NAME
    # Phase 8: Optional authentication for health probes
    probe_token = os.environ.get("SEARCHIE_HEALTH_PROBE_TOKEN")
    if probe_token:
        # Check for bearer token in Authorization header
        auth_header = request.headers.get("Authorization", "")
        if not auth_header.startswith("Bearer ") or auth_header[7:] != probe_token:
            raise HTTPException(status_code=401, detail="Unauthorized")

    async def check_llm():
        t0 = time.monotonic()
        try:
            # Phase 3: Reuse the dedicated probe client
            global _probe_client
            if _probe_client is None:
                import httpx
                _probe_client = AsyncOpenAI(
                    api_key=api_key,
                    base_url=base_url,
                    http_client=httpx.AsyncClient(
                        timeout=5,
                        limits=httpx.Limits(max_connections=2, max_keepalive_connections=1),
                    ),
                )
            await _probe_client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": "ping"}],
                max_tokens=1,
            )
            return {"status": "ok", "latency_ms": int((time.monotonic() - t0) * 1000)}
        except Exception as e:
            return {"status": "failed", "error": str(e)[:200]}

    async def check_yfinance():
        t0 = time.monotonic()
        try:
            import yfinance as yf
            loop = asyncio.get_event_loop()

            def _probe():
                h = yf.Ticker("AAPL").history(period="5d", raise_errors=False)
                return h is not None and len(h) > 0

            ok = await loop.run_in_executor(None, _probe)
            if ok:
                return {"status": "ok", "latency_ms": int((time.monotonic() - t0) * 1000)}
            return {"status": "failed", "error": "no history returned"}
        except Exception as e:
            return {"status": "failed", "error": str(e)[:200]}

    llm_result, yf_result = await asyncio.gather(check_llm(), check_yfinance())
    overall_ok = llm_result["status"] == "ok" and yf_result["status"] == "ok"

    # Phase 8: Track last successful probe time
    global _last_successful_probe
    if overall_ok:
        _last_successful_probe = time.monotonic()

    body = {
        "status": "ready" if overall_ok else "not_ready",
        "checks": {
            "llm": llm_result,
            "yfinance": yf_result,
        },
        "last_successful_probe_seconds_ago": round(time.monotonic() - _last_successful_probe, 1) if _last_successful_probe else None,
    }
    if not overall_ok:
        raise HTTPException(status_code=503, detail=body)
    return body





def _deep_research_response(result: dict, elapsed: float) -> SearchieResponse:
    """Map a DeepResearchController.run() result into a SearchieResponse.

    The classic fields stay populated for backward compatibility with
    existing consumers: consolidated_facts carries the fact texts,
    contradictions_or_anomalies the accumulated contradictions, and
    critical_links the top 5 sources. The full report lives in the new
    deep-mode fields.
    """
    report = result.get("report") or {}
    state = result.get("state") or {}
    facts = [str(f.get("text", "")).strip() for f in state.get("facts", []) if f.get("text")]
    sources = [str(s) for s in (report.get("sources") or [])]
    return SearchieResponse(
        mode="research",
        consolidated_facts=facts,
        contradictions_or_anomalies=[str(c) for c in state.get("contradictions", [])],
        critical_links=sources[:5],
        report_title=report.get("title"),
        summary=report.get("summary"),
        report_markdown=report.get("report_markdown"),
        open_gaps=report.get("open_gaps") or [],
        sources=sources,
        rounds_used=result.get("rounds_used"),
        stop_reason=result.get("stop_reason"),
        elapsed_seconds=round(elapsed, 2),
        meta={
            "deep": True,
            "progress": result.get("progress"),
            "engine_calls": state.get("engine_calls", {}),
        },
    )


# --- Chunk 5: async deep-research job registry (POST /research) ----------------

SEARCHIE_DEEP_JOB_TTL = int(os.environ.get("SEARCHIE_DEEP_JOB_TTL", "3600"))  # keep finished jobs 1h
SEARCHIE_DEEP_JOB_MAX = int(os.environ.get("SEARCHIE_DEEP_JOB_MAX", "200"))
SEARCHIE_DEEP_JOBS_CLEANUP_INTERVAL = int(os.environ.get("SEARCHIE_DEEP_JOBS_CLEANUP_INTERVAL", "300"))

# In-memory job registry. Jobs are plain-data snapshots (no controller/agent
# references) so finished jobs garbage-collect cleanly.
_deep_jobs: dict[str, dict] = {}
_last_deep_jobs_cleanup = 0.0


def _create_deep_job(sender: str, query: str) -> str:
    job_id = uuid.uuid4().hex[:12]
    _deep_jobs[job_id] = {
        "job_id": job_id,
        "sender": sender,
        "query": query,
        "status": "queued",
        "created_at": time.time(),
        "progress": None,
        "result": None,
        "error": None,
        "finished_at": None,
    }
    return job_id


def _normalize_stop_reason(stop_reason: Optional[str]) -> str:
    """Collapse a free-form stop_reason into a bounded metrics label."""
    s = (stop_reason or "").lower()
    if "sufficient" in s:
        return "sufficient"
    if "max_rounds" in s:
        return "max_rounds"
    if "max_seconds" in s:
        return "max_seconds"
    if "max_llm_calls" in s:
        return "max_llm_calls"
    if "max_urls" in s:
        return "max_urls"
    if "without new facts" in s:
        return "no_new_facts"
    if "no new queries" in s:
        return "no_new_queries"
    return "other"


async def _deep_jobs_cleanup() -> int:
    """Evict finished jobs past TTL and cap the registry (interval-gated).

    Running/queued jobs are never evicted. Returns number removed.
    Called lazily from the GET endpoint, mirroring the cache-cleanup pattern.
    """
    global _last_deep_jobs_cleanup
    now = time.time()  # wall clock: finished_at is recorded with time.time()
    if now - _last_deep_jobs_cleanup < SEARCHIE_DEEP_JOBS_CLEANUP_INTERVAL:
        return 0
    _last_deep_jobs_cleanup = now
    removed = 0
    finished = [j for j in _deep_jobs.values() if j["finished_at"] is not None]
    for j in finished:
        if now - j["finished_at"] > SEARCHIE_DEEP_JOB_TTL:
            _deep_jobs.pop(j["job_id"], None)
            removed += 1
    # Cap enforcement: evict oldest finished jobs first.
    finished = [j for j in _deep_jobs.values() if j["finished_at"] is not None]
    overflow = len(_deep_jobs) - SEARCHIE_DEEP_JOB_MAX
    if overflow > 0:
        for j in sorted(finished, key=lambda x: x["finished_at"])[:overflow]:
            _deep_jobs.pop(j["job_id"], None)
            removed += 1
    return removed


async def _deep_job_worker(job_id: str, sender: str, query: str,
                           resume_path: Optional[str] = None,
                           config: Optional[dict] = None,
                           cache_key: Optional[str] = None) -> None:
    """Background worker for one deep-research job.

    Acquires a deep slot (P2.1: the dedicated deep lane, so deep jobs can't
    starve /chat research), runs the controller, and stores plain-data
    snapshots into the job record. Never raises: every failure path lands in
    job["error"].
    """
    job = _deep_jobs.get(job_id)
    if job is None:
        return
    # P2.4: stage telemetry — hashed key, visible in /health/queue.
    stage_key = _stage_key_for(f"deep-job:{job_id}")
    _stage_key_ctx.set(stage_key)
    now_wall = time.time()
    _active_stages.setdefault(stage_key, {
        "sender": _normalize_sender_for_metrics(sender),
        "stage": "deep:queued",
        "since": now_wall,
        "stage_since": now_wall,
    })
    slot_acquired = False
    t0 = time.monotonic()
    try:
        acquired = await _acquire_deep_slot()
        slot_acquired = bool(acquired)
        if not acquired:
            logger.warning("[%s] Deep job %s: deep queue timeout", sender, job_id)
            job.update(status="error", error=f"Research queue timeout ({SEARCHIE_DEEP_QUEUE_TIMEOUT}s)",
                       finished_at=time.time())
            if _PROMETHEUS_AVAILABLE:
                DEEP_JOBS.labels(sender=_normalize_sender_for_metrics(sender), outcome="queue_timeout").inc()
            return
        if _PROMETHEUS_AVAILABLE:
            DEEP_ACTIVE.inc()
        job["status"] = "running"
        run_cfg = config or deep_config()
        logger.info("[%s] Deep job %s: starting (%d rounds max)", sender, job_id, run_cfg["max_rounds"])
        agent = get_agent()
        if resume_path:
            logger.info("[%s] Deep job %s: resuming from %s", sender, job_id, resume_path)
            controller = DeepResearchController.from_saved(agent, resume_path, config=run_cfg)
        else:
            controller = DeepResearchController(agent, query, config=run_cfg, run_id=job_id)

        def _on_progress(progress: dict) -> None:
            job["progress"] = progress
            # P2.4: reflect the round in the stage table.
            entry = _active_stages.get(stage_key)
            if entry is not None and isinstance(progress, dict) and progress.get("round"):
                entry["stage"] = f"deep:round{progress.get('round')}"
                entry["stage_since"] = time.time()

        controller.progress_callback = _on_progress
        result = await controller.run()
        elapsed = time.monotonic() - t0
        resp = _deep_research_response(result, elapsed)
        job["result"] = resp.model_dump()
        job["status"] = "done"
        job["finished_at"] = time.time()
        # Chunk 6: deep results land in the result cache, so a repeat deep
        # query (via POST /research or /chat mode=deep) is served instantly.
        try:
            await _cache_put(
                cache_key or _deep_cache_key(query),
                resp.model_dump(exclude={"elapsed_seconds"}),
            )
            if _PROMETHEUS_AVAILABLE:
                CACHE_SIZE.observe(await _cache_size())
        except Exception as e:
            logger.warning("[%s] Deep job %s: failed to cache result: %s", sender, job_id, e)
        logger.info(
            "[%s] Deep job %s done: %s (%.1fs)",
            sender, job_id, result.get("stop_reason"), elapsed,
        )
        if _PROMETHEUS_AVAILABLE:
            DEEP_JOBS.labels(sender=_normalize_sender_for_metrics(sender), outcome="success").inc()
            DEEP_ROUNDS.observe(result.get("rounds_used") or 0)
            DEEP_STOP_REASONS.labels(reason=_normalize_stop_reason(result.get("stop_reason"))).inc()
    except asyncio.CancelledError:
        # Server shutdown (or task cancellation) — record, don't re-raise:
        # this is a fire-and-forget worker and the event loop is going away.
        job.update(status="error", error="cancelled (server shutdown)", finished_at=time.time())
        if _PROMETHEUS_AVAILABLE:
            DEEP_JOBS.labels(sender=_normalize_sender_for_metrics(sender), outcome="cancelled").inc()
        logger.warning("[%s] Deep job %s cancelled", sender, job_id)
    except Exception as exc:  # noqa: BLE001 — every failure must land in the job record
        logger.exception("[ERROR] Deep job %s failed for [%s]: %s", job_id, sender, exc)
        job.update(status="error", error=f"{type(exc).__name__}: {exc}", finished_at=time.time())
        if _PROMETHEUS_AVAILABLE:
            DEEP_JOBS.labels(sender=_normalize_sender_for_metrics(sender), outcome="error").inc()
    finally:
        _active_stages.pop(stage_key, None)
        if slot_acquired:
            _release_deep_slot()
            if _PROMETHEUS_AVAILABLE:
                DEEP_ACTIVE.dec()


@app.post(
    "/chat",
    response_model=SearchieResponse,
    summary="Research endpoint for agents",
    description=(
        "Accepts a sender ID and query string. A single HTTP(S) URL returns "
        "full extracted page content without search or LLM compression. Other "
        "queries run multi-engine research. Override with mode=read or research."
    ),
)

async def chat(request: Request, chat_request: ChatRequest) -> SearchieResponse:
    # Phase 9: Optional API token authentication
    if SEARCHIE_API_TOKEN:
        auth_header = request.headers.get("Authorization", "")
        if not auth_header.startswith("Bearer ") or auth_header[7:] != SEARCHIE_API_TOKEN:
            if _PROMETHEUS_AVAILABLE:
                REQUEST_COUNT.labels(sender="unauthorized", outcome="unauthorized").inc()
            raise HTTPException(
                status_code=401,
                detail="Unauthorized: valid API token required",
            )

    # Phase 9: Validate sender length
    if len(chat_request.sender) > SEARCHIE_SENDER_MAX_LENGTH:
        raise HTTPException(
            status_code=400,
            detail=f"Sender too long (max {SEARCHIE_SENDER_MAX_LENGTH} characters)",
        )

    sender = chat_request.sender
    query = chat_request.query.strip()

    # Per-sender rate limit (B7). Returns standard HTTP 429 when exceeded.
    if not await _rate_limiter.acquire(sender):
        logger.warning("[%s] Rate limit exceeded; rejecting request", sender)
        if _PROMETHEUS_AVAILABLE:
            REQUEST_COUNT.labels(sender=_normalize_sender_for_metrics(sender), outcome="rate_limited").inc()
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit exceeded for sender '{sender}'. "
                   f"Limit: {SEARCHIE_RATE_LIMIT_RPS} req/s, burst {SEARCHIE_RATE_LIMIT_BURST}.",
        )

    if not query:
        raise HTTPException(status_code=400, detail="Query must not be blank")
    # Deep research mode (deepplan.md Chunk 4): always research-shaped — a
    # deep run never degrades to single-URL reads. resolve_mode passes
    # unknown modes through as "research", so URL detection never kicks in.
    deep_mode = chat_request.mode == "deep"
    try:
        mode = page_reader.resolve_mode(query, chat_request.mode)
    except page_reader.PageReadError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if mode == "read":
        started = time.monotonic()
        try:
            result = await _page_reader.read(query)
            response = SearchieResponse(**searchie_utils.sanitize_response_keys(result))
        except (page_reader.PageReadError, asyncio.TimeoutError) as exc:
            response = SearchieResponse(mode="read", error=str(exc) or "Page read timed out")
        except Exception:
            logger.exception("Page read failed for sender %s", _normalize_sender_for_metrics(sender))
            response = SearchieResponse(mode="read", error="Page could not be retrieved")
        response.elapsed_seconds = round(time.monotonic() - started, 2)
        if _PROMETHEUS_AVAILABLE:
            outcome = "read_error" if response.error else "read_success"
            label = _normalize_sender_for_metrics(sender)
            REQUEST_COUNT.labels(sender=label, outcome=outcome).inc()
            REQUEST_LATENCY.labels(sender=label, outcome=outcome).observe(response.elapsed_seconds)
        return response

    logger.info("[%s] Received research request (%d chars): %s", sender, len(query), query[:120])

    # C1: Check the result cache before spawning the sub-agent. A hit returns
    # the previous response in microseconds instead of seconds/minutes.
    # P2.2: keys are query-based (cross-sender sharing); P3.2: deep keys
    # carry non-default budget overrides.
    if deep_mode:
        cache_key = _deep_cache_key(query, chat_request.max_rounds, chat_request.max_urls)
    else:
        cache_key = _make_cache_key(query)
    cache_hit = await _cache_get(cache_key)
    if cache_hit is not None:
        cached_payload, age = cache_hit
        logger.info("[%s] Cache HIT (age %.1fs) for query", sender, age)
        if _PROMETHEUS_AVAILABLE:
            CACHE_HITS.labels(sender=_normalize_sender_for_metrics(sender)).inc()
            REQUEST_COUNT.labels(sender=_normalize_sender_for_metrics(sender), outcome="cache_hit").inc()
            CACHE_SIZE.observe(await _cache_size())
        # Rebuild the response from the cached payload; stamp elapsed=0 and
        # add cache metadata so callers can tell.
        response_obj = SearchieResponse(**searchie_utils.sanitize_response_keys(cached_payload))
        response_obj.elapsed_seconds = 0.0
        meta = response_obj.meta or {}
        meta["cached"] = True
        meta["cache_age_seconds"] = round(age, 2)
        response_obj.meta = meta
        return response_obj
    if _PROMETHEUS_AVAILABLE and _cache_is_enabled():
        CACHE_MISSES.labels(sender=_normalize_sender_for_metrics(sender)).inc()

    # --- Phase 1: Research admission control ----------------------------------
    # Acquire a slot before starting the full workflow. This limits how many
    # concurrent research sweeps can run, protecting external APIs, scrapers,
    # CPU, memory, and subprocesses. P2.1: deep runs use their own lane —
    # they hold a slot for minutes and must not starve interactive /chat.
    # Cache hits (handled above) do NOT consume a slot.
    research_acquired = False
    queue_wait_start = time.monotonic()
    try:
        if deep_mode:
            research_acquired = await _acquire_deep_slot()
            admission_timeout = SEARCHIE_DEEP_QUEUE_TIMEOUT
        else:
            research_acquired = await _acquire_research_slot()
            admission_timeout = SEARCHIE_RESEARCH_QUEUE_TIMEOUT
        if not research_acquired:
            logger.warning(
                "[%s] %s admission timeout after %ds; rejecting request",
                sender, "Deep research" if deep_mode else "Research", admission_timeout,
            )
            if _PROMETHEUS_AVAILABLE:
                REQUEST_COUNT.labels(sender=_normalize_sender_for_metrics(sender), outcome="research_admission_timeout").inc()
            return SearchieResponse(
                error=f"{'Deep research' if deep_mode else 'Research'} queue timeout ({admission_timeout}s). Server is busy; please retry.",
                elapsed_seconds=round(time.monotonic() - queue_wait_start, 2),
            )
        queue_wait = time.monotonic() - queue_wait_start
        if _PROMETHEUS_AVAILABLE:
            RESEARCH_QUEUE_WAIT.observe(queue_wait)
            if deep_mode:
                DEEP_ACTIVE.inc()
            else:
                RESEARCH_ACTIVE.inc()
            logger.info("[%s] Acquired %s slot (queue wait %.1fs)", sender, "deep" if deep_mode else "research", queue_wait)
    except Exception as e:
        logger.error("[%s] Error acquiring research slot: %s", sender, e)
        if _PROMETHEUS_AVAILABLE:
            REQUEST_COUNT.labels(sender=_normalize_sender_for_metrics(sender), outcome="error").inc()
        return SearchieResponse(error=f"Research admission error: {e}")

    t0 = time.monotonic()

    # P2.4: register this workflow in the stage-telemetry table so
    # /health/queue can show what's running (hashed key, never the query).
    stage_key = _stage_key_for(cache_key)
    _stage_key_ctx.set(stage_key)
    now_wall = time.time()
    _active_stages.setdefault(stage_key, {
        "sender": _normalize_sender_for_metrics(sender),
        "stage": "deep:queued" if deep_mode else "admitted",
        "since": now_wall,
        "stage_since": now_wall,
    })

    # --- Phase 2: In-flight task deduplication --------------------------------
    # If an identical query is already being researched, await the shared task
    # instead of starting a new research workflow. This prevents duplicate work
    # when multiple callers ask the same question simultaneously.
    # The research key uses sender|normalized_query to match the cache key.
    # However, for cross-agent sharing, we also check without the sender prefix.
    # For now, we use the full key (sender|query) for deduplication.
    research_key = cache_key  # Already computed as sender|normalized_query
    caller_id = f"{sender}:{query[:50]}"  # Simple caller identifier

    async def _run_research_workflow():
        """The full research workflow: financial analysis + sub-agent research.

        Phase 6: This function does NOT have its own timeout. The outer
        asyncio.wait_for in the caller handles the overall timeout. This
        prevents double-timeout issues and ensures proper cancellation
        propagation.
        """
        # --- Deep research path (deepplan.md Chunk 4) ----------------------------
        # mode == "deep" bypasses the financial short-circuit and the
        # single-shot run_research; the controller iterates internally and
        # enforces its own SEARCHIE_DEEP_* budgets. The outer asyncio.wait_for
        # (SEARCHIE_TIMEOUT) still bounds the whole thing, so the deep
        # wall-clock budget must stay below it.
        if deep_mode:
            cfg = _deep_config_for(chat_request)
            if cfg["max_seconds"] >= SEARCHIE_TIMEOUT:
                logger.warning(
                    "[%s] Deep budget %.0fs >= server timeout %.0fs; the outer "
                    "timeout will kill the run first",
                    sender, cfg["max_seconds"], SEARCHIE_TIMEOUT,
                )
            agent = get_agent()
            controller = DeepResearchController(agent, query, config=cfg)
            logger.info("[%s] Starting DEEP research (%d rounds max)", sender, cfg["max_rounds"])
            result = await controller.run()
            logger.info(
                "[%s] Deep research done: %s",
                sender, result.get("stop_reason"),
            )
            return result, None

        # --- Financial-data short-circuit -----------------------------------------
        # If the query mentions a stock/crypto/forex ticker, fetch Yahoo Finance chart
        # data via financial_data.py and pass it as --ticker-data to the sub-agent.
        ticker_data_arg = ""
        fin_result = None
        try:
            fin_result = await financial_data.analyze_query(query)
            if fin_result is not None:
                ticker_data_arg = fin_result["context_block"]
                logger.info(
                    "[%s] Financial data path: %d ticker(s) %s (partial=%s)",
                    sender, len(fin_result["tickers"]), fin_result["tickers"], fin_result["partial"],
                )
            else:
                logger.info("[%s] No tickers detected; running full research sweep", sender)
        except Exception as e:
            # Never let financial detection break the research path
            logger.warning("[%s] Financial detection failed, falling through: %s", sender, e)

        # F1: in-process research call. No more subprocess invocation — the
        # singleton agent handles the full sweep + compress cycle.
        # Phase 6: No inner timeout here — the outer asyncio.wait_for handles it.
        agent = get_agent()
        result = await run_research(agent, query, ticker_data_arg)

        # If we have Yahoo Finance chart data, ensure those links are in critical_links
        if fin_result and fin_result.get("charts"):
            yahoo_links = [c["yahoo_url"] for c in fin_result["charts"].values()]
            existing_links = result.get("critical_links", []) or []
            seen: set[str] = set()
            merged = []
            for url in yahoo_links + list(existing_links):
                if url and url not in seen:
                    seen.add(url)
                    merged.append(url)
            result["critical_links"] = merged
            logger.info("[%s] Merged %d Yahoo link(s) into critical_links", sender, len(yahoo_links))

        return result, fin_result

    # Check for existing in-flight task
    existing_task = _inflight_tasks.get(research_key)
    if existing_task is not None and not existing_task.done():
        # An identical query is already being researched; await the shared task
        logger.info("[%s] Deduplicating request: awaiting shared in-flight task", sender)
        if _PROMETHEUS_AVAILABLE:
            INFLIGHT_DEDUP_HITS.labels(sender=_normalize_sender_for_metrics(sender)).inc()
            _inflight_task_owners.setdefault(research_key, set()).add(caller_id)
        try:
            # Phase 6: Add a timeout for awaiting the shared task.
            # If the shared task takes too long, we return a timeout error
            # without cancelling the shared task for other callers.
            # We use asyncio.shield to prevent the task from being cancelled
            # when the timeout fires — the task continues running for other callers.
            result, fin_result = await asyncio.wait_for(
                asyncio.shield(existing_task), timeout=SEARCHIE_TIMEOUT
            )
            # Build response from shared result
            if deep_mode:
                response_obj = _deep_research_response(result, time.monotonic() - t0)
            else:
                response_obj = SearchieResponse(
                    **searchie_utils.sanitize_response_keys(result)
                )
            response_obj.elapsed_seconds = round(time.monotonic() - t0, 2)
            if _PROMETHEUS_AVAILABLE:
                REQUEST_COUNT.labels(sender=_normalize_sender_for_metrics(sender), outcome="success").inc()
            # Cache the result
            try:
                cache_payload = response_obj.model_dump(exclude={"elapsed_seconds"})
                await _cache_put(cache_key, cache_payload)
                if _PROMETHEUS_AVAILABLE:
                    CACHE_SIZE.observe(await _cache_size())
            except Exception as e:
                logger.warning("[%s] Failed to write to cache: %s", sender, e)
            return response_obj
        except asyncio.TimeoutError:
            # Phase 6: The shared task took too long. Don't cancel it —
            # other callers may still be waiting on it.
            logger.warning("[%s] Shared in-flight task timed out", sender)
            if _PROMETHEUS_AVAILABLE:
                REQUEST_COUNT.labels(sender=_normalize_sender_for_metrics(sender), outcome="timeout").inc()
                INFLIGHT_SHARED_CANCEL.inc()
            return SearchieResponse(
                error=f"Search timed out ({SEARCHIE_TIMEOUT}s)",
                elapsed_seconds=round(time.monotonic() - t0, 2),
            )
        except asyncio.CancelledError:
            # The shared task was cancelled (e.g., by the creator timing out
            # and being the last owner). This is different from a timeout.
            logger.warning("[%s] Shared in-flight task was cancelled", sender)
            if _PROMETHEUS_AVAILABLE:
                REQUEST_COUNT.labels(sender=_normalize_sender_for_metrics(sender), outcome="error").inc()
            return SearchieResponse(error="Shared research task was cancelled")
        except Exception as exc:
            logger.exception("[ERROR] Shared research task failed for [%s]: %s", sender, exc)
            if _PROMETHEUS_AVAILABLE:
                REQUEST_COUNT.labels(sender=_normalize_sender_for_metrics(sender), outcome="error").inc()
            return SearchieResponse(error=f"Shared research error: {exc}")
        finally:
            # Phase 6: Remove this caller from the owner set.
            # If no owners remain, the task will be cancelled by _remove_inflight_owner.
            _remove_inflight_owner(research_key, caller_id)
            # P2.4: drop the stage-telemetry entry for this workflow.
            _active_stages.pop(stage_key, None)
            # Release the appropriate slot (P2.1: deep runs use the deep lane).
            if research_acquired:
                if deep_mode:
                    _release_deep_slot()
                else:
                    _release_research_slot()
                if _PROMETHEUS_AVAILABLE:
                    if deep_mode:
                        DEEP_ACTIVE.dec()
                    else:
                        RESEARCH_ACTIVE.dec()
            logger.info("[%s] Released research slot (dedup path)", sender)

    # No existing task; create a new one
    task, is_new = await _get_or_create_inflight_task(
        research_key, caller_id, _run_research_workflow
    )
    if is_new:
        logger.info("[%s] Created new in-flight research task", sender)
        if _PROMETHEUS_AVAILABLE:
            INFLIGHT_TASKS_CREATED.inc()

    # Await the research task and handle results/errors
    # Phase 6: Use asyncio.shield to prevent the task from being cancelled
    # when the timeout fires. The task will continue running and can be
    # picked up by other callers via the in-flight task registry.
    try:
        result, fin_result = await asyncio.wait_for(
            asyncio.shield(task),
            timeout=SEARCHIE_TIMEOUT,
        )
        elapsed = time.monotonic() - t0

        if not isinstance(result, dict):
            raise ValueError(f"sub-agent returned non-dict: {type(result).__name__}")

        # The sub-agent may have returned an error dict; surface it cleanly.
        if result.get("error"):
            logger.warning(
                "[%s] sub-agent returned error: %s",
                sender, result.get("error"),
            )
            if _PROMETHEUS_AVAILABLE:
                REQUEST_COUNT.labels(sender=_normalize_sender_for_metrics(sender), outcome="error").inc()
            return SearchieResponse(
                error=result["error"],
                raw_fallback=result.get("raw_fallback", "")[:3000] or None,
                elapsed_seconds=round(elapsed, 2),
            )

        if deep_mode:
            response_obj = _deep_research_response(result, elapsed)
            logger.info(
                "[COMPLETED] Deep research for [%s]: %d rounds, %d facts, %d sources in %.1fs (%s)",
                sender, response_obj.rounds_used or 0,
                len(response_obj.consolidated_facts),
                len(response_obj.sources or []), elapsed,
                response_obj.stop_reason,
            )
        else:
            response_obj = SearchieResponse(
                **searchie_utils.sanitize_response_keys(result)
            )
            logger.info(
                "[COMPLETED] Searchie returned %d facts, %d links for [%s] in %.1fs",
                len(response_obj.consolidated_facts),
                len(response_obj.critical_links), sender, elapsed,
            )
        response_obj.elapsed_seconds = round(elapsed, 2)
        if _PROMETHEUS_AVAILABLE:
            REQUEST_COUNT.labels(sender=_normalize_sender_for_metrics(sender), outcome="success").inc()
            REQUEST_LATENCY.labels(sender=_normalize_sender_for_metrics(sender), outcome="success").observe(elapsed)
        # C1: store the response in the result cache for future hits.
        # Exclude elapsed_seconds from the cache (it's per-call).
        try:
            cache_payload = response_obj.model_dump(exclude={"elapsed_seconds"})
            await _cache_put(cache_key, cache_payload)
            if _PROMETHEUS_AVAILABLE:
                CACHE_SIZE.observe(await _cache_size())
        except Exception as e:
            logger.warning("[%s] Failed to write to cache: %s", sender, e)
        return response_obj

    except asyncio.TimeoutError:
        elapsed = time.monotonic() - t0
        logger.error(
            "[TIMEOUT] Searchie research exceeded %d s for [%s] (actual: %.1fs)",
            SEARCHIE_TIMEOUT, sender, elapsed,
        )
        if _PROMETHEUS_AVAILABLE:
            REQUEST_COUNT.labels(sender=_normalize_sender_for_metrics(sender), outcome="timeout").inc()
            REQUEST_LATENCY.labels(sender=_normalize_sender_for_metrics(sender), outcome="timeout").observe(elapsed)
            INFLIGHT_SHARED_CANCEL.inc()
        # Phase 6: Do NOT cancel the shared task if other callers are still waiting.
        # The task will be cleaned up when it completes or when the last owner
        # removes themselves. We just remove this caller from the owner set.
        # The task itself will continue running for other callers.
        _remove_inflight_owner(research_key, caller_id)
        return SearchieResponse(
            error=f"Search timed out ({SEARCHIE_TIMEOUT}s)",
            elapsed_seconds=round(elapsed, 2),
        )
    except asyncio.CancelledError:
        logger.warning("[%s] Research task was cancelled", sender)
        if _PROMETHEUS_AVAILABLE:
            REQUEST_COUNT.labels(sender=_normalize_sender_for_metrics(sender), outcome="error").inc()
        return SearchieResponse(error="Research task was cancelled")
    except Exception as exc:
        logger.exception("[ERROR] Unexpected Searchie exception for [%s]: %s", sender, exc)
        if _PROMETHEUS_AVAILABLE:
            REQUEST_COUNT.labels(sender=_normalize_sender_for_metrics(sender), outcome="error").inc()
        return SearchieResponse(error=f"Unexpected error: {exc}")
    finally:
        # Phase 1: Always release the slot, regardless of success/error/timeout.
        # P2.4: drop the stage-telemetry entry.
        _active_stages.pop(stage_key, None)
        if research_acquired:
            if deep_mode:
                _release_deep_slot()
            else:
                _release_research_slot()
            if _PROMETHEUS_AVAILABLE:
                if deep_mode:
                    DEEP_ACTIVE.dec()
                else:
                    RESEARCH_ACTIVE.dec()
            logger.info("[%s] Released research slot", sender)


# --- Chunk 5: async deep-research endpoints (deepplan.md) ---------------------


@app.post(
    "/research",
    response_model=DeepJobCreated,
    summary="Start an async deep-research job",
    description=(
        "Kick off a deep research run (iterative plan/search/extract/reflect "
        "loop ending in a full cited report). Returns a job_id immediately; "
        "poll GET /research/{job_id} for progress and the final report."
    ),
)
async def create_research_job(request: Request, body: ChatRequest) -> DeepJobCreated:
    # Same auth / sender / rate-limit gates as /chat.
    if SEARCHIE_API_TOKEN:
        auth_header = request.headers.get("Authorization", "")
        if not auth_header.startswith("Bearer ") or auth_header[7:] != SEARCHIE_API_TOKEN:
            if _PROMETHEUS_AVAILABLE:
                REQUEST_COUNT.labels(sender="unauthorized", outcome="unauthorized").inc()
            raise HTTPException(status_code=401, detail="Unauthorized: valid API token required")
    if len(body.sender) > SEARCHIE_SENDER_MAX_LENGTH:
        raise HTTPException(status_code=400, detail=f"Sender too long (max {SEARCHIE_SENDER_MAX_LENGTH} characters)")
    sender = body.sender
    if not await _rate_limiter.acquire(sender):
        logger.warning("[%s] Rate limit exceeded on POST /research", sender)
        if _PROMETHEUS_AVAILABLE:
            REQUEST_COUNT.labels(sender=_normalize_sender_for_metrics(sender), outcome="rate_limited").inc()
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit exceeded for sender '{sender}'. "
                   f"Limit: {SEARCHIE_RATE_LIMIT_RPS} req/s, burst {SEARCHIE_RATE_LIMIT_BURST}.",
        )
    query = body.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query must not be blank")

    # Chunk 6: optional resume of a persisted run snapshot. The run_id is
    # validated against path traversal and resolved inside DEEP_RUN_DIR only.
    resume_path: Optional[str] = None
    if body.resume:
        run_id = body.resume.strip()
        if not run_id or "/" in run_id or "\\" in run_id or ".." in run_id:
            raise HTTPException(status_code=400, detail="Invalid resume id")
        candidate = DEEP_RUN_DIR / f"{run_id}.json"
        if not candidate.is_file():
            raise HTTPException(
                status_code=400,
                detail=f"No persisted run snapshot for run_id '{run_id}'",
            )
        resume_path = str(candidate)

    # Chunk 6: cache retrieval — a repeat deep query is answered instantly.
    # The worker stores deep results under the query|deep cache key (P3.2:
    # non-default budget overrides join the key).
    deep_cache_key = _deep_cache_key(query, body.max_rounds, body.max_urls)
    cached = await _cache_get(deep_cache_key) if resume_path is None else None
    job_id = _create_deep_job(sender, query)
    if cached is not None:
        cached_payload, age = cached
        resp = SearchieResponse(**searchie_utils.sanitize_response_keys(cached_payload))
        resp.elapsed_seconds = 0.0
        meta = resp.meta or {}
        meta["cached"] = True
        meta["cache_age_seconds"] = round(age, 2)
        resp.meta = meta
        job = _deep_jobs[job_id]
        job.update(
            status="done",
            result=resp.model_dump(),
            finished_at=time.time(),
            progress=(meta.get("progress") if isinstance(meta, dict) else None),
        )
        logger.info("[%s] Deep job %s: cache HIT (age %.1fs) — instant result", sender, job_id, age)
        if _PROMETHEUS_AVAILABLE:
            CACHE_HITS.labels(sender=_normalize_sender_for_metrics(sender)).inc()
            DEEP_JOBS.labels(sender=_normalize_sender_for_metrics(sender), outcome="cache_hit").inc()
        return DeepJobCreated(job_id=job_id, status="done", poll=f"/research/{job_id}")

    asyncio.create_task(_deep_job_worker(
        job_id, sender, query, resume_path,
        config=_deep_config_for(body), cache_key=deep_cache_key,
    ))
    logger.info("[%s] Deep research job created: %s (%d chars)", sender, job_id, len(query))
    if _PROMETHEUS_AVAILABLE:
        REQUEST_COUNT.labels(sender=_normalize_sender_for_metrics(sender), outcome="deep_job_created").inc()
    return DeepJobCreated(job_id=job_id, status="queued", poll=f"/research/{job_id}")


@app.get(
    "/research/{job_id}",
    response_model=DeepJobStatus,
    summary="Poll a deep-research job",
    description=(
        "Returns the job status, a live progress snapshot while running, and "
        "the full SearchieResponse payload (report included) once done. "
        "Unknown job ids 404; finished jobs are kept for "
        "SEARCHIE_DEEP_JOB_TTL seconds (default 3600) before eviction."
    ),
)
async def get_research_job(job_id: str) -> DeepJobStatus:
    await _deep_jobs_cleanup()
    job = _deep_jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Unknown job id '{job_id}' (expired or never existed)")
    return DeepJobStatus(
        job_id=job["job_id"],
        status=job["status"],
        query=job["query"],
        created_at=job["created_at"],
        progress=job["progress"],
        result=job["result"],
        error=job["error"],
        finished_at=job["finished_at"],
    )


# --- Helpers ------------------------------------------------------------------


# --- Prometheus metrics (E2) -------------------------------------------------
# Module-level so they survive across requests and are importable by tests.

if _PROMETHEUS_AVAILABLE:
    REQUEST_COUNT = Counter(
        "searchie_requests_total",
        "Total /chat requests received.",
        labelnames=("sender", "outcome"),  # outcome: success | error | timeout | rate_limited
    )
    REQUEST_LATENCY = Histogram(
        "searchie_request_duration_seconds",
        "End-to-end /chat request duration in seconds.",
        labelnames=("sender", "outcome"),
        buckets=(0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0, 120.0, 240.0, 600.0),
    )
    ENGINE_FAILURES = Counter(
        "searchie_engine_failures_total",
        "Number of times a sub-agent engine reported a failure (after retries).",
        labelnames=("engine",),  # engine: wikipedia | tavily | exa | jina
    )
    CACHE_HITS = Counter(
        "searchie_cache_hits_total",
        "Number of /chat requests served from the result cache.",
        labelnames=("sender",),
    )
    CACHE_MISSES = Counter(
        "searchie_cache_misses_total",
        "Number of /chat requests that missed the result cache.",
        labelnames=("sender",),
    )
    CACHE_SIZE = Histogram(
        "searchie_cache_size_entries",
        "Number of entries in the result cache after each operation.",
        buckets=(1, 10, 50, 100, 250, 500, 1000, 2500, 5000),
    )

# --- Phase 4: Financial metrics --------------------------------------------
if _PROMETHEUS_AVAILABLE:
    FINANCIAL_DETECTION_DURATION = Histogram(
        "searchie_financial_detection_duration_seconds",
        "Time spent detecting tickers in a query.",
        buckets=(0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0),
    )
    FINANCIAL_VALIDATION_COUNT = Counter(
        "searchie_financial_validation_total",
        "Number of ticker validations performed.",
    )
    FINANCIAL_CHART_FETCH_DURATION = Histogram(
        "searchie_financial_chart_fetch_duration_seconds",
        "Time spent fetching chart data for a ticker.",
        buckets=(0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0),
    )
    FINANCIAL_QUEUE_DEPTH = Gauge(
        "searchie_financial_queue_depth",
        "Number of financial operations currently in progress.",
    )
    FINANCIAL_CACHE_HITS = Counter(
        "searchie_financial_cache_hits_total",
        "Number of financial data lookups served from cache.",
    )
    FINANCIAL_CACHE_MISSES = Counter(
        "searchie_financial_cache_misses_total",
        "Number of financial data lookups that missed the cache.",
    )
    FINANCIAL_FAILURES = Counter(
        "searchie_financial_failures_total",
        "Number of financial data fetch failures.",
    )

# --- Phase 5: Scraper metrics ----------------------------------------------
if _PROMETHEUS_AVAILABLE:
    SCRAPER_SUBPROCESS_COUNT = Counter(
        "searchie_scraper_subprocess_total",
        "Total number of scraper subprocess invocations.",
        labelnames=("scraper",),  # scraper: obscura | jina
    )
    SCRAPER_TIMEOUT_COUNT = Counter(
        "searchie_scraper_timeouts_total",
        "Number of scraper timeouts.",
        labelnames=("scraper",),
    )
    SCRAPER_ACTIVE = Gauge(
        "searchie_scraper_active",
        "Number of URLs currently being scraped.",
    )
    SCRAPER_DURATION = Histogram(
        "searchie_scraper_duration_seconds",
        "Time spent scraping a single URL.",
        labelnames=("scraper",),
        buckets=(0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0, 60.0),
    )

# --- Phase 10: Compression metrics ------------------------------------------
if _PROMETHEUS_AVAILABLE:
    COMPRESSION_ACTIVE = Gauge(
        "searchie_compression_active",
        "Number of currently active LLM compression calls.",
    )
    COMPRESSION_DURATION = Histogram(
        "searchie_compression_duration_seconds",
        "Time spent in LLM compression calls.",
        buckets=(0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0, 120.0, 240.0, 600.0),
    )
    COMPRESSION_FAILURES = Counter(
        "searchie_compression_failures_total",
        "Number of LLM compression failures.",
    )
    COMPRESSION_RETRIES = Counter(
        "searchie_compression_retries_total",
        "Number of LLM compression retries.",
    )

# --- Phase 10: External engine metrics ----------------------------------------
if _PROMETHEUS_AVAILABLE:
    ENGINE_DURATION = Histogram(
        "searchie_engine_duration_seconds",
        "Time spent in each search engine.",
        labelnames=("engine",),
        buckets=(0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0),
    )
    ENGINE_REQUEST_COUNT = Counter(
        "searchie_engine_requests_total",
        "Number of requests to each search engine.",
        labelnames=("engine",),
    )
    ENGINE_RETRY_COUNT = Counter(
        "searchie_engine_retries_total",
        "Number of retries for each search engine.",
        labelnames=("engine",),
    )
    ENGINE_RATE_LIMIT_COUNT = Counter(
        "searchie_engine_rate_limits_total",
        "Number of rate-limit responses from each search engine.",
        labelnames=("engine",),
    )


# --- Prometheus /metrics endpoint (E2) --------------------------------------

if _PROMETHEUS_AVAILABLE:
    @app.get("/metrics", tags=["observability"])
    async def metrics():
        """Prometheus metrics endpoint.

        Exposes:
          - searchie_requests_total{sender, outcome}
          - searchie_request_duration_seconds{sender, outcome}
          - searchie_engine_failures_total{engine}
        """
        from fastapi.responses import Response
        return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

    def record_engine_failure(engine: str) -> None:
        """Increment the failure counter for a sub-agent engine.

        Call from server code (or importable for tests) when an engine
        in the sub-agent reports a failure.
        """
        ENGINE_FAILURES.labels(engine=engine).inc()


# --- Main ---------------------------------------------------------------------


class _HealthAccessLogFilter(logging.Filter):
    """P2.4: drop 200 GET /health access lines — liveness probes spammed the
    nohup log (hundreds of thousands of lines between real events)."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            return '"GET /health HTTP/1.1" 200' not in record.getMessage()
        except Exception:  # noqa: BLE001 — a broken log record must still log
            return True


def _port_busy(host: str, port: int) -> bool:
    """True when something already accepts connections on host:port (P2.4).

    The Sagent reaper respawned Searchie into a bind-failure loop ~10,000
    times while the external nohup instance held the port — each doomed spawn
    ran full FastAPI startup before ERRORing. Fail fast with one line.
    """
    probe_host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(1.0)
        return s.connect_ex((probe_host, port)) == 0


if __name__ == "__main__":
    import uvicorn
    # CRITICAL: Unset PYTHONPATH to prevent the Hermes sandbox from injecting
    # hermes-agent's Python 3.11 site-packages into this Python 3.12 venv,
    # which causes pydantic_core ABI mismatches (ModuleNotFoundError).
    orig_env = os.environ.copy()
    orig_env.pop("PYTHONPATH", None)
    host = os.environ.get("SEARCHIE_HOST", "0.0.0.0")
    port = int(os.environ.get("SEARCHIE_PORT", "21000"))
    # P2.4: fail fast when another instance owns the port. Re-check once to
    # tolerate a just-killed predecessor still releasing the socket.
    if _port_busy(host, port):
        time.sleep(2)
        if _port_busy(host, port):
            logger.error(
                "[STARTUP] Port %d already in use — another Searchie instance "
                "is serving. Exiting instead of logging a doomed bind loop.", port,
            )
            sys.exit(0)
    # P2.4: quiet the liveness-probe access spam (health endpoint only).
    logging.getLogger("uvicorn.access").addFilter(_HealthAccessLogFilter())
    logger.info("[STARTUP] Searchie API listening on %s:%d …", host, port)
    # fork-safety (2026-11-27): run on stdlib asyncio, NOT uvloop. uvloop's
    # UVProcess child path calls PyOS_AfterFork_Child() between fork and
    # exec, which finalizes other threads' C state in the fork child —
    # observed 2026-11-26 22:07 onward as SIGSEGV (exit -11) on EVERY
    # Obscura/pdftotext spawn once yfinance had parked thread-local Curl
    # handles on the financial executor threads. stdlib asyncio's
    # _posixsubprocess child goes straight to execve with no C finalizers.
    # Belt-and-suspenders with _close_thread_local_curl() in financial_data.
    uvicorn.run(app, host=host, port=port, log_level="info", loop="asyncio")
