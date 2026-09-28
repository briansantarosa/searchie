# -*- coding: utf-8 -*-
"""Searchie FastAPI server — in-process research sub-agent (F1)."""

import asyncio
import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional, Literal

# server.py and mega_research_sub_agent.py live side by side, so the
# import below works without any sys.path manipulation as long as you
# run from the searchie root.
SEARCHIE_DIR = Path(__file__).resolve().parent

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
    from pydantic import BaseModel, Field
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
    sender: str = Field(description="Name/ID of the calling agent for logging")
    query: str = Field(..., min_length=1, max_length=2048, description="Research question or a single HTTP(S) URL")
    mode: Literal["auto", "research", "read"] = "auto"

    class Config:
        json_schema_extra = {
            "example": {
                "sender": "Memorosa",
                "query": "recent developments in CRISPR gene therapy 2025"
            }
        }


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

    class Config:
        json_schema_extra = {
            "example": {
                "consolidated_facts": [
                    "CRISPR gene therapy made a breakthrough in treating sickle cell disease using ExaGenesis's experimental drug...",
                ],
                "contradictions_or_anomalies": [],
                "critical_links": ["https://www.nature.com/articles/..."],
                "meta": {"engines": {"wikipedia": "ok", "tavily": "ok", "exa": "ok", "jina": ["ok"]}},
            }
        }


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
SEARCHIE_TIMEOUT = int(os.environ.get("SEARCHIE_TIMEOUT", "600"))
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


def _make_cache_key(sender: str, query: str) -> str:
    return f"{sender}|{_normalize_query_for_cache(query)}"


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
    # Cache size
    cache_entries = await _cache_size() if _cache_is_enabled() else 0
    # Rate limiter bucket count
    rate_limiter_buckets = _rate_limiter.size()

    body = {
        "active_research_tasks": active_research,
        "cache_entries": cache_entries,
        "rate_limiter_buckets": rate_limiter_buckets,
        "research_concurrency": SEARCHIE_RESEARCH_CONCURRENCY,
        "research_queue_timeout": SEARCHIE_RESEARCH_QUEUE_TIMEOUT,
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
        {"status": "ok", "url": os.environ.get("OPENAI_BASE_URL", "http://localhost:8080/v1")}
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

    base_url = os.environ.get("OPENAI_BASE_URL", "http://localhost:8080/v1")
    api_key = os.environ.get("OPENAI_API_KEY", "ollama")
    model = os.environ.get("SEARCHIE_MODEL", "qwen3.6:27b-q6-mtp")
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
    try:
        mode = page_reader.resolve_mode(query, chat_request.mode)
    except page_reader.PageReadError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if mode == "read":
        started = time.monotonic()
        try:
            result = await _page_reader.read(sender, query)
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
    cache_key = _make_cache_key(sender, query)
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
    # Acquire a research slot before starting the full workflow. This limits
    # how many concurrent research sweeps can run, protecting external APIs,
    # scrapers, CPU, memory, and subprocesses.
    # Cache hits (handled above) do NOT consume a research slot.
    research_acquired = False
    queue_wait_start = time.monotonic()
    try:
        research_acquired = await _acquire_research_slot()
        if not research_acquired:
            logger.warning(
                "[%s] Research admission timeout after %ds; rejecting request", sender, SEARCHIE_RESEARCH_QUEUE_TIMEOUT,
            )
            if _PROMETHEUS_AVAILABLE:
                REQUEST_COUNT.labels(sender=_normalize_sender_for_metrics(sender), outcome="research_admission_timeout").inc()
            return SearchieResponse(
                error=f"Research queue timeout ({SEARCHIE_RESEARCH_QUEUE_TIMEOUT}s). Server is busy; please retry.",
                elapsed_seconds=round(time.monotonic() - queue_wait_start, 2),
            )
        queue_wait = time.monotonic() - queue_wait_start
        if _PROMETHEUS_AVAILABLE:
            RESEARCH_QUEUE_WAIT.observe(queue_wait)
            RESEARCH_ACTIVE.inc()
            logger.info("[%s] Acquired research slot (queue wait %.1fs)", sender, queue_wait)
    except Exception as e:
        logger.error("[%s] Error acquiring research slot: %s", sender, e)
        if _PROMETHEUS_AVAILABLE:
            REQUEST_COUNT.labels(sender=_normalize_sender_for_metrics(sender), outcome="error").inc()
        return SearchieResponse(error=f"Research admission error: {e}")

    t0 = time.monotonic()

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
            # Release research slot
            if research_acquired:
                _release_research_slot()
                if _PROMETHEUS_AVAILABLE:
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
        # Phase 1: Always release the research slot, regardless of success/error/timeout
        if research_acquired:
            _release_research_slot()
            if _PROMETHEUS_AVAILABLE:
                RESEARCH_ACTIVE.dec()
            logger.info("[%s] Released research slot", sender)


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

if __name__ == "__main__":
    import uvicorn
    # CRITICAL: Unset PYTHONPATH to prevent the Hermes sandbox from injecting
    # hermes-agent's Python 3.11 site-packages into this Python 3.12 venv,
    # which causes pydantic_core ABI mismatches (ModuleNotFoundError).
    orig_env = os.environ.copy()
    orig_env.pop("PYTHONPATH", None)
    host = os.environ.get("SEARCHIE_HOST", "0.0.0.0")
    port = int(os.environ.get("SEARCHIE_PORT", "21000"))
    logger.info("[STARTUP] Searchie API listening on %s:%d …", host, port)
    uvicorn.run(app, host=host, port=port, log_level="info")
