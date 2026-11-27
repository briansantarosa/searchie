"""
Financial data detection, period parsing, and Yahoo Finance (via yfinance) fetching.

This module is imported by server.py to detect stock/crypto/forex queries,
fetch historical price data via yfinance, and format it as a context block
to feed the LLM compression step in mega_research_sub_agent.py.
"""

import asyncio
import logging
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Optional

import yfinance as yf

logger = logging.getLogger("Searchie.FinancialData")

# --- Phase 4: Financial concurrency control --------------------------------
# A process-wide semaphore and executor to bound yfinance calls.
# These prevent the event loop from being blocked by too many concurrent
# blocking yfinance calls, and prevent resource exhaustion.

SEARCHIE_FINANCIAL_CONCURRENCY = int(os.environ.get("SEARCHIE_FINANCIAL_CONCURRENCY", "4"))

# Process-wide semaphore for financial operations
_financial_semaphore: Optional[asyncio.Semaphore] = None

# Process-wide thread pool executor for yfinance calls
# Created lazily to ensure it binds to the correct event loop
_financial_executor: Optional[ThreadPoolExecutor] = None


def get_financial_semaphore() -> Optional[asyncio.Semaphore]:
    """Return the financial semaphore, creating it lazily.

    Returns None if SEARCHIE_FINANCIAL_CONCURRENCY is 0 (disabled).
    """
    global _financial_semaphore
    if SEARCHIE_FINANCIAL_CONCURRENCY <= 0:
        return None
    if _financial_semaphore is None:
        _financial_semaphore = asyncio.Semaphore(SEARCHIE_FINANCIAL_CONCURRENCY)
    return _financial_semaphore


def get_financial_executor() -> ThreadPoolExecutor:
    """Return the process-wide thread pool executor for yfinance calls.

    The executor is created lazily and reused across all financial operations.
    """
    global _financial_executor
    if _financial_executor is None:
        _financial_executor = ThreadPoolExecutor(
            max_workers=SEARCHIE_FINANCIAL_CONCURRENCY,
            thread_name_prefix="yfinance",
        )
    return _financial_executor


# --- Phase 4: Financial result cache ---------------------------------------
# Short TTL cache for ticker + period + interval lookups.
# Uses short freshness windows for current/intraday data and longer
# windows for historical summaries.

SEARCHIE_FINANCIAL_CACHE_TTL_INTRADAY = int(os.environ.get(
    "SEARCHIE_FINANCIAL_CACHE_TTL_INTRADAY", "60"
))  # 1 minute for current/intraday data
SEARCHIE_FINANCIAL_CACHE_TTL_HISTORICAL = int(os.environ.get(
    "SEARCHIE_FINANCIAL_CACHE_TTL_HISTORICAL", "300"
))  # 5 minutes for historical data
SEARCHIE_FINANCIAL_CACHE_MAX_SIZE = int(os.environ.get(
    "SEARCHIE_FINANCIAL_CACHE_MAX_SIZE", "256"
))

# key -> (expires_at_monotonic, value)
_financial_cache: dict[str, tuple[float, dict]] = {}


def _financial_cache_key(tickers: list[str], period: tuple[int, str, str]) -> str:
    """Generate a cache key for financial data lookups."""
    days, interval, label = period
    return f"{','.join(sorted(tickers))}|{days}|{interval}|{label}"


def _financial_cache_get(key: str) -> Optional[dict]:
    """Return cached value on hit, None on miss/expired."""
    entry = _financial_cache.get(key)
    if entry is None:
        return None
    expires_at, value = entry
    if time.monotonic() >= expires_at:
        _financial_cache.pop(key, None)
        return None
    return value


def _financial_cache_put(key: str, value: dict, ttl: int) -> None:
    """Store a value with the given TTL."""
    # Cap enforcement
    if len(_financial_cache) >= SEARCHIE_FINANCIAL_CACHE_MAX_SIZE:
        now = time.monotonic()
        expired_keys = [k for k, (exp, _) in _financial_cache.items() if exp <= now]
        for k in expired_keys:
            _financial_cache.pop(k, None)
        if len(_financial_cache) >= SEARCHIE_FINANCIAL_CACHE_MAX_SIZE:
            oldest_key = min(_financial_cache.items(), key=lambda kv: kv[1][0])[0]
            _financial_cache.pop(oldest_key, None)
    _financial_cache[key] = (time.monotonic() + ttl, value)


def _financial_cache_clear() -> int:
    """Drop all entries. Returns the number of entries removed."""
    n = len(_financial_cache)
    _financial_cache.clear()
    return n

def _financial_cache_size() -> int:
    """Number of entries currently in the cache."""
    return len(_financial_cache)


def _is_intraday_query(period: tuple[int, str, str]) -> bool:
    """Check if a period represents an intraday/current query."""
    days, interval, _label = period
    # Intraday intervals are 1m, 2m, 5m, 15m, 30m, 60m, 90m
    return interval in ("1m", "2m", "5m", "15m", "30m", "60m", "90m") or days <= 1


async def _run_in_financial_executor(func, *args):
    """Run a blocking function in the financial thread pool executor.

    This ensures that yfinance calls don't block the FastAPI event loop.
    """
    loop = asyncio.get_event_loop()
    executor = get_financial_executor()
    return await loop.run_in_executor(executor, func, *args)


def _close_thread_local_curl() -> None:
    """Join curl_cffi's async-DNS zombie threads on the owning worker thread.

    fork-safety (2026-11-27): yfinance's shared curl_cffi Session is created
    with use_thread_local_curl=True (curl_cffi default), so each executor
    thread parks a native Curl handle in threading.local(). Every handle owns
    an async DNS-resolver thread that exits ~2s (CURL_MOOC_TICKS/idle) after
    its last lookup and parks its pthread_t on libcurl's zombie_list, to be
    joined by the NEXT request or curl_easy_cleanup on that same thread.
    Financial worker threads idle for minutes/hours between tasks, so those
    zombies linger in thread-locals. If the process then forks a subprocess
    (Obscura/pdftotext spawns), uvloop's child-side PyOS_AfterFork_Child()
    tears down the other threads' thread-locals IN THE FORK CHILD and
    finalizes the stale Curl handle there — pthread_join()ing a thread whose
    stack is long unmapped -> SIGSEGV before exec. From 2026-11-26 22:07
    (first financial-path activation) every subprocess spawn from the server
    died with exit -11 until this was diagnosed.

    Closing the per-thread handle here is idempotent (curl.close() guards on
    self._curl) and the Session.curl property lazily recreates a fresh handle
    on next use in the same thread — zombies are joined while the owning
    thread and its stacks are alive and mapped, leaving nothing dangerous
    for a fork child to finalize.
    """
    try:
        from yfinance.data import YfData  # process-wide singleton (SingletonMeta)
        sess = getattr(YfData(), "_session", None)
        loc = getattr(sess, "_local", None)  # absent unless use_thread_local_curl
        curl = getattr(loc, "curl", None) if loc is not None else None
        if curl is not None:
            curl.close()
            loc.curl = None
    except Exception as e:  # cleanup must never break the financial task
        logger.debug("[Financial] thread-local curl cleanup skipped: %s", e)


# --- Name -> Ticker hints (top ~50 common assets) ---------------------------

# Stocks
TICKER_HINTS: dict[str, str] = {
    # Mega-cap US tech
    "apple": "AAPL",
    "microsoft": "MSFT",
    "google": "GOOGL",
    "alphabet": "GOOGL",
    "amazon": "AMZN",
    "meta": "META",
    "facebook": "META",
    "tesla": "TSLA",
    "nvidia": "NVDA",
    "netflix": "NFLX",
    # Other large caps
    "berkshire hathaway": "BRK-B",
    "berkshire": "BRK-B",
    "jpmorgan": "JPM",
    "jp morgan": "JPM",
    "visa": "V",
    "walmart": "WMT",
    "disney": "DIS",
    "coca cola": "KO",
    "coca-cola": "KO",
    "exxon": "XOM",
    "exxonmobil": "XOM",
    "johnson & johnson": "JNJ",
    "johnson and johnson": "JNJ",
    "j&j": "JNJ",
    # Popular ETFs
    "s&p 500": "SPY",
    "s&p": "SPY",
    "spy": "SPY",
    "nasdaq 100": "QQQ",
    "nasdaq": "QQQ",
    "qqq": "QQQ",
    "voo": "VOO",
    "vti": "VTI",
    "iwm": "IWM",
    "arkk": "ARKK",
}

# Crypto: use Yahoo's BASE-USD format
CRYPTO_HINTS: dict[str, str] = {
    "bitcoin": "BTC-USD",
    "btc": "BTC-USD",
    "ethereum": "ETH-USD",
    "eth": "ETH-USD",
    "solana": "SOL-USD",
    "sol": "SOL-USD",
    "dogecoin": "DOGE-USD",
    "doge": "DOGE-USD",
    "xrp": "XRP-USD",
    "ripple": "XRP-USD",
    "cardano": "ADA-USD",
    "ada": "ADA-USD",
    "polkadot": "DOT-USD",
    "dot": "DOT-USD",
    "litecoin": "LTC-USD",
    "ltc": "LTC-USD",
}

# Forex: Yahoo uses TICKER=X format (concatenated pair)
FOREX_HINTS: dict[str, str] = {
    "euro dollar": "EURUSD=X",
    "euro usd": "EURUSD=X",
    "eur/usd": "EURUSD=X",
    "eurusd": "EURUSD=X",
    "pound dollar": "GBPUSD=X",
    "pound usd": "GBPUSD=X",
    "gbp/usd": "GBPUSD=X",
    "gbpusd": "GBPUSD=X",
    "dollar yen": "USDJPY=X",
    "usd/jpy": "USDJPY=X",
    "usdjpy": "USDJPY=X",
    "dollar franc": "USDCHF=X",
    "usd/chf": "USDCHF=X",
    "usdchf": "USDCHF=X",
    "aussie dollar": "AUDUSD=X",
    "aud/usd": "AUDUSD=X",
    "audusd": "AUDUSD=X",
}

# Merge all hints; crypto and forex take precedence over plain stocks for ambiguous words
ALL_HINTS: dict[str, str] = {**TICKER_HINTS, **CRYPTO_HINTS, **FOREX_HINTS}


# --- Ticker pattern detection ------------------------------------------------

# $TICKER notation: $AAPL, $BTC-USD, $EURUSD=X
DOLLAR_TICKER = re.compile(r"\$([A-Z][A-Z0-9.\-]{0,9}(?:=[A-Z])?)")

# P1.1 (2026-11-25): explicit pair syntax typed without the $ prefix —
# BTC-USD, ETH-USD, EURUSD=X. Unambiguous asset references, so they fire
# unconditionally (no signal words needed), like $TICKER notation.
EXPLICIT_PAIR = re.compile(r"\b([A-Z][A-Z0-9]{1,9}-USD|[A-Z]{3,6}=X)\b")

# Bare uppercase tokens 1-5 chars (e.g. AAPL, SPY, BRK) but only valid-looking.
# Allows dashes for tickers like BRK-B, BTC-USD, and =X suffix for forex like EURUSD=X.
BARE_TICKER = re.compile(r"\b([A-Z][A-Z0-9.\-]{0,9}(?:=[A-Z])?)\b")

# Stoplist: common uppercase words that aren't tickers
TICKER_STOPLIST: set[str] = {
    "I", "A", "AI", "USA", "CIA", "FBI", "NSA", "IRS", "IPO", "ETF", "API",
    "GDP", "CPI", "CEO", "CFO", "CTO", "COO", "HR", "IT", "PR", "QA", "UI",
    "USD", "EUR", "GBP", "JPY", "CHF", "AUD", "CAD", "CNY",  # these are currencies, not tickers by themselves
    "THE", "AND", "FOR", "NOT", "BUT", "YOU", "WAS", "ARE", "ALL",
    "CA",  # US state / Canada abbreviation, e.g. "2x6 price Lowe's Rohnert Park CA"
    "CAN", "HAD", "HAS", "HAVE", "WILL", "ONE", "TWO",
    "OK", "FYI", "TLDR", "TL;DR", "ASAP", "IMO", "IMHO",
    "PDF", "URL", "URI", "JSON", "YAML", "HTML", "CSS", "SQL",
    "ML", "DL", "RL", "NLP", "LLM",
    "YTD", "ATH", "ATL", "EOD", "AH", "PM", "EDT", "EST", "PST", "PDT", "GMT", "UTC",
}

# Tickers reachable by typing them directly (hint values). A bare uppercase
# token that IS a known ticker (AAPL, TSLA, ...) counts as explicit intent
# like $TICKER notation; random uppercase words still need a signal word.
_KNOWN_HINT_TICKERS: frozenset[str] = frozenset(
    v for v in ALL_HINTS.values() if len(v) >= 2
)

# Finance-intent words. Deliberately tightened (P1.1, 2026-11-25): generic
# time words (today/year/month) and comparison words (vs/compare) no longer
# count on their own — they appeared in ordinary research queries ("latest
# frontier LLMs ... Google ... 2026") and hijacked the sweep with ticker
# data (live: 704 chars of GOOGL stock bars injected into an AI-news query,
# finance.yahoo.com planted at critical_links[0]). Full crypto names count
# as intent themselves: naming bitcoin IS a finance query.
# Change condition: if a legitimate financial query class is missed, add a
# specific term — do not reintroduce bare time/comparison words.
FINANCE_SIGNAL_WORDS = re.compile(
    r"\b(stock|stocks|ticker|tickers|price|prices|share price|share prices|shares outstanding|"
    r"quote|quotes|chart|charts|candlestick|market cap|market capitalization|"
    r"portfolio|holdings|dividend|dividends|earnings|valuation|investing|"
    r"invest|investment|investor|trading|traded|crypto|cryptocurrency|forex|"
    r"bullish|bearish|etf|ipo|ytd|year-to-date|intraday|price target|"
    r"price targets|all-time high|support level|resistance|"
    r"bitcoin|ethereum|solana|dogecoin|cardano|polkadot|litecoin|ripple|"
    r"stablecoin|altcoin|s&p|nasdaq|dow jones|ftse)\b",
    re.IGNORECASE,
)

# Word-boundary hint matchers (P1.1, 2026-11-25). Raw substring matching made
# short crypto hints match inside ordinary words — "solution"/"method" hit
# "sol", "metadata" hit "eth", "adapt" hit "ada", "canada" hit "ada" — and
# those false candidates pass yfinance validation because they ARE real
# tickers. Longest-first ordering preserves the "AI must not steal AIG"
# precedence from the original scan.
_HINT_PATTERNS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"\b" + re.escape(hint) + r"\b"), ticker)
    for hint, ticker in sorted(ALL_HINTS.items(), key=lambda kv: -len(kv[0]))
]


def _validate_with_yfinance(ticker: str) -> bool:
    """
    Check if yfinance considers this ticker valid by attempting a tiny history fetch.
    Runs synchronously in the caller's thread (yfinance is blocking).
    """
    try:
        tk = yf.Ticker(ticker)
        # 5-day, daily interval is the cheapest valid call that proves existence
        h = tk.history(period="5d", raise_errors=False)
        return h is not None and len(h) > 0
    except Exception as e:
        logger.debug("validate('%s') failed: %s", ticker, e)
        return False
    finally:
        # fork-safety (2026-11-27): join curl_cffi DNS zombies on THIS thread
        # before returning — see _close_thread_local_curl().
        _close_thread_local_curl()


async def validate_tickers_async(tickers: list[str]) -> list[str]:
    """Validate a list of tickers in parallel using the financial executor.

    Phase 4: This replaces the synchronous ThreadPoolExecutor creation in
    detect_tickers() with a shared, bounded executor.
    """
    if not tickers:
        return []

    def _validate(c: str) -> tuple[str, bool]:
        return c, _validate_with_yfinance(c)

    loop = asyncio.get_event_loop()
    executor = get_financial_executor()
    # Run all validations in parallel, bounded by the executor's max_workers
    results = await asyncio.gather(
        *[loop.run_in_executor(executor, _validate, t) for t in tickers],
        return_exceptions=True,
    )

    validated: list[str] = []
    for ticker, res in zip(tickers, results):
        if isinstance(res, Exception):
            logger.warning("[Financial] Validation error for '%s': %s", ticker, res)
            continue
        if res[1]:  # res is (ticker, bool)
            validated.append(ticker)
        else:
            logger.info("[Financial] Ticker candidate '%s' failed validation, dropping", ticker)

    return validated


def detect_tickers(query: str) -> list[str]:
    """Scan a query for stock/crypto/forex tickers.

    Detection tiers (P1.1, 2026-11-25):
      1. Unconditional explicit syntax: $TICKER notation, explicit pair
         syntax (BTC-USD, EURUSD=X), and bare uppercase tokens that are
         known hint tickers (AAPL, TSLA — length >= 2).
      2. Signal-gated: name hints ("google" -> GOOGL, "bitcoin" -> BTC-USD)
         matched with word boundaries, and unknown bare uppercase tokens —
         both require FINANCE_SIGNAL_WORDS intent. Mentioning "Google" in
         an AI-news query must not fetch GOOGL bars.

    Returns a deduplicated, order-preserved list of tickers (NOT validated).
    Validation is done separately in validate_tickers_async() to allow
    proper async handling.

    Empty list means: not a financial query (or no valid tickers found).
    """
    candidates: list[str] = []

    # 1) Explicit syntax — unconditional.
    for m in DOLLAR_TICKER.finditer(query):
        candidates.append(m.group(1).upper())
    for m in EXPLICIT_PAIR.finditer(query):
        tok = m.group(1).upper()
        if tok not in candidates:
            candidates.append(tok)

    # 1b) Bare tokens that are themselves known tickers — explicit intent.
    for m in BARE_TICKER.finditer(query):
        tok = m.group(1)
        if tok in _KNOWN_HINT_TICKERS and tok not in candidates:
            candidates.append(tok)

    # 2) Signal-gated paths.
    has_signal = bool(FINANCE_SIGNAL_WORDS.search(query))
    if has_signal:
        # Name hints — word-boundary match (longest first).
        q_lower = query.lower()
        for pattern, ticker in _HINT_PATTERNS:
            if ticker in candidates:
                continue
            if pattern.search(q_lower):
                candidates.append(ticker)

        # Bare uppercase tokens — stoplist-filtered.
        for m in BARE_TICKER.finditer(query):
            tok = m.group(1)
            if tok in TICKER_STOPLIST or tok in candidates:
                continue
            candidates.append(tok)

    # 3) Deduplicate while preserving order.
    seen: set[str] = set()
    unique: list[str] = []
    for cand in candidates:
        if cand not in seen:
            seen.add(cand)
            unique.append(cand)

    return unique


# --- Time-range detection ----------------------------------------------------

# Each entry: (regex, days_back, interval, label)
# Order matters — first match wins.
PERIOD_PATTERNS: list[tuple[re.Pattern, int, str, str]] = [
    (re.compile(r"\b(today|right now|currently|current price|live)\b", re.I), 1, "5m", "1 day intraday"),
    (re.compile(r"\byesterday\b", re.I), 2, "5m", "2 days (incl. yesterday)"),
    (re.compile(r"\b(this week|past 7 days?|last 7 days?|past week|last week)\b", re.I), 7, "1d", "7 days"),
    (re.compile(r"\b(past (\d+) days?|last (\d+) days?)\b", re.I), None, "1d", None),  # dynamic
    (re.compile(r"\b(this month|past 30 days?|last 30 days?|past month|last month)\b", re.I), 30, "1d", "30 days"),
    (re.compile(r"\b(past 3 months?|last 3 months?|past quarter|last quarter|this quarter)\b", re.I), 90, "1d", "90 days"),
    (re.compile(r"\b(ytd|year to date|this year)\b", re.I), None, "1d", "YTD"),  # dynamic
    (re.compile(r"\b(past 6 months?|last 6 months?)\b", re.I), 180, "1d", "180 days"),
    (re.compile(r"\b(past (\d+) months?|last (\d+) months?)\b", re.I), None, "1d", None),  # dynamic
    (re.compile(r"\b(past year|last year|1 year|12 months|past 12 months)\b", re.I), 365, "1d", "1 year"),
    (re.compile(r"\b(past (\d+) years?|last (\d+) years?|(\d+)-year)\b", re.I), None, "1wk", None),  # dynamic
]

DEFAULT_PERIOD = (30, "1d", "30 days")


def parse_period(query: str) -> tuple[int, str, str]:
    """
    Return (days_back, interval, label) for the Yahoo fetch.

    days_back is approximate; we compute period1/period2 from end=now.
    """
    for pattern, days, interval, label in PERIOD_PATTERNS:
        m = pattern.search(query)
        if not m:
            continue
        if days is None and label is None:
            # Dynamic patterns: extract the N
            for g in m.groups():
                if g and g.isdigit():
                    n = int(g)
                    if "month" in pattern.pattern:
                        return (n * 30, interval, f"{n} months (~{n*30} days)")
                    if "year" in pattern.pattern:
                        return (n * 365, interval, f"{n} years (~{n*365} days)")
                    # bare "past N days"
                    return (n, interval, f"{n} days")
            continue
        if days is None and label == "YTD":
            # Days since Jan 1 of current year
            now = datetime.now(timezone.utc)
            jan1 = datetime(now.year, 1, 1, tzinfo=timezone.utc)
            ytd_days = (now - jan1).days + 1
            return (ytd_days, interval, f"YTD ({ytd_days} days)")
        return (days, interval, label)
    return DEFAULT_PERIOD


# --- Chart fetch -------------------------------------------------------------

def _fetch_chart_sync(ticker: str, days: int, interval: str) -> Optional[dict]:
    """
    Synchronous yfinance fetch. Returns a small dict with key stats, or None on failure.

    Designed to be run in asyncio's default thread executor.
    """
    try:
        tk = yf.Ticker(ticker)
        # yfinance accepts period strings like "30d", "365d", "730d", etc.
        # (the old code branched on "mo"/"y" suffixes with a 10-unit clamp,
        # which silently truncated 1–2 year queries to 10 months — bug fix A3)
        period_str = f"{days}d"
        # yfinance has a max lookback for fine intervals; clamp if needed
        if interval in ("1m", "2m", "5m", "15m", "30m", "60m", "90m") and days > 60:
            # Switch to daily for long ranges
            interval = "1d"

        hist = tk.history(period=period_str, interval=interval, raise_errors=False)
        if hist is None or hist.empty:
            logger.warning("[Financial] yfinance returned no history for %s", ticker)
            return None

        # Get name/currency/exchange from .info (may fail; fall back gracefully)
        info: dict = {}
        try:
            info = tk.info or {}
        except Exception:
            info = {}

        closes = hist["Close"].tolist()
        highs = hist["High"].tolist()
        lows = hist["Low"].tolist()
        opens = hist["Open"].tolist()
        volumes = hist["Volume"].tolist()
        dates = [d.strftime("%Y-%m-%d") for d in hist.index]

        first_close = closes[0]
        last_close = closes[-1]
        period_change = last_close - first_close
        period_change_pct = (period_change / first_close * 100.0) if first_close else 0.0
        period_high = max(highs)
        period_low = min(lows)
        high_idx = highs.index(period_high)
        low_idx = lows.index(period_low)
        high_date = dates[high_idx]
        low_date = dates[low_idx]
        avg_volume = sum(volumes) / len(volumes) if volumes else 0

        # Most volatile day = max(high - low) / open
        ranges = [(h - l) / o if o else 0 for h, l, o in zip(highs, lows, opens)]
        most_vol_idx = ranges.index(max(ranges)) if ranges else 0

        # Last 5 sessions for the LLM to quote
        last_n = 5
        recent = []
        for i in range(max(0, len(dates) - last_n), len(dates)):
            recent.append({
                "date": dates[i],
                "open": opens[i],
                "high": highs[i],
                "low": lows[i],
                "close": closes[i],
                "volume": volumes[i],
            })

        return {
            "ticker": ticker,
            "name": info.get("shortName") or info.get("longName") or ticker,
            "currency": info.get("currency", "USD"),
            "exchange": info.get("exchange", info.get("fullExchangeName", "")),
            "quote_type": info.get("quoteType", "EQUITY"),
            "period_label": f"{dates[0]} to {dates[-1]} ({len(dates)} sessions)",
            "current_price": last_close,
            "first_close": first_close,
            "period_change": period_change,
            "period_change_pct": period_change_pct,
            "period_high": period_high,
            "period_high_date": high_date,
            "period_low": period_low,
            "period_low_date": low_date,
            "avg_volume": avg_volume,
            "most_volatile_date": dates[most_vol_idx],
            "most_volatile_pct": ranges[most_vol_idx] * 100.0 if ranges else 0.0,
            "recent_sessions": recent,
            "yahoo_url": f"https://finance.yahoo.com/quote/{ticker}",
        }
    except Exception as e:
        logger.error("[Financial] _fetch_chart_sync(%s) failed: %s", ticker, e)
        return None
    finally:
        # fork-safety (2026-11-27): join curl_cffi DNS zombies on THIS thread
        # before returning — see _close_thread_local_curl().
        _close_thread_local_curl()


async def fetch_charts_parallel(
    tickers: list[str], period: tuple[int, str, str]
) -> dict[str, dict]:
    """Fetch chart data for all tickers in parallel using the financial executor.

    Phase 4: Uses the shared, bounded financial executor instead of the
    default executor, ensuring consistent resource usage.
    """
    days, interval, _label = period
    loop = asyncio.get_event_loop()
    executor = get_financial_executor()
    tasks = [
        loop.run_in_executor(executor, _fetch_chart_sync, ticker, days, interval)
        for ticker in tickers
    ]
    results = await asyncio.gather(*tasks, return_exceptions=True)
    out: dict[str, dict] = {}
    for ticker, res in zip(tickers, results):
        if isinstance(res, Exception):
            logger.error("[Financial] fetch failed for %s: %s", ticker, res)
            continue
        if res is not None:
            out[ticker] = res
    return out


# --- Formatting --------------------------------------------------------------

def _fmt_volume(v: float) -> str:
    if v >= 1_000_000_000:
        return f"{v / 1_000_000_000:.2f}B"
    if v >= 1_000_000:
        return f"{v / 1_000_000:.2f}M"
    if v >= 1_000:
        return f"{v / 1_000:.2f}K"
    return f"{v:.0f}"


def _fmt_price(p: float, currency: str) -> str:
    sym = {"USD": "$", "EUR": "€", "GBP": "£", "JPY": "¥"}.get(currency, "")
    return f"{sym}{p:,.2f}"


def _fmt_change(delta: float, pct: float) -> str:
    sign = "+" if delta >= 0 else ""
    return f"{sign}{pct:.2f}%"


def format_ticker_context(charts: dict[str, dict]) -> str:
    """
    Build the markdown block injected into the LLM compression prompt.
    One block per ticker. Multiple blocks concatenated.
    """
    if not charts:
        return ""
    blocks: list[str] = []
    for ticker, c in charts.items():
        price = _fmt_price(c["current_price"], c["currency"])
        change = _fmt_change(c["period_change"], c["period_change_pct"])
        delta_p = _fmt_price(abs(c["period_change"]), c["currency"])
        high_p = _fmt_price(c["period_high"], c["currency"])
        low_p = _fmt_price(c["period_low"], c["currency"])
        vol = _fmt_volume(c["avg_volume"])
        exchange = f" ({c['exchange']})" if c["exchange"] else ""

        block = (
            f"=== TICKER DATA: {ticker} — {c['name']} ===\n"
            f"Period: {c['period_label']}\n"
            f"Current price: {price} {c['currency']}{exchange}\n"
            f"Period change: {delta_p} ({change})\n"
            f"Period high: {high_p} on {c['period_high_date']}\n"
            f"Period low: {low_p} on {c['period_low_date']}\n"
            f"Average daily volume: {vol}\n"
            f"Most volatile day: {c['most_volatile_date']} ({c['most_volatile_pct']:.2f}% intraday range)\n"
            f"Last {len(c['recent_sessions'])} sessions:\n"
        )
        for s in c["recent_sessions"]:
            block += (
                f"  {s['date']}  O={_fmt_price(s['open'], c['currency'])}  "
                f"H={_fmt_price(s['high'], c['currency'])}  "
                f"L={_fmt_price(s['low'], c['currency'])}  "
                f"C={_fmt_price(s['close'], c['currency'])}  "
                f"V={_fmt_volume(s['volume'])}\n"
            )
        block += f"Source: {c['yahoo_url']}\n"
        blocks.append(block)
    return "\n".join(blocks)


# --- Public entry point for server.py ---------------------------------------

async def analyze_query(query: str) -> Optional[dict]:
    """Top-level entry: detect tickers, validate, fetch charts, return a payload.

    Phase 4: This function is now fully async — all blocking yfinance calls
    are run in the shared financial executor, not on the event loop.

    Returns None if no tickers detected (caller should fall through to plain search).
    Returns a dict like:
        {
            "tickers": ["AAPL", "TSLA"],
            "context_block": "=== TICKER DATA: AAPL ===\n...",
            "charts": { ... }  # raw chart data, for the response's critical_links
        }
    on success. On partial failure (some tickers valid, some not), still returns
    the partial data with a "partial": True flag.
    """
    # Step 1: Pure detection (no I/O, safe on event loop)
    candidates = detect_tickers(query)
    if not candidates:
        return None

    # Step 2: Validate candidates in the financial executor
    validated = await validate_tickers_async(candidates)
    if not validated:
        return None

    # Step 3: Fetch charts in the financial executor
    period = parse_period(query)
    logger.info(
        "[Financial] Validated %d ticker(s): %s; period=%s",
        len(validated), validated, period,
    )

    # Phase 4: Check financial cache before fetching
    cache_key = _financial_cache_key(validated, period)
    cached = _financial_cache_get(cache_key)
    if cached is not None:
        logger.info("[Financial] Cache HIT for %s", cache_key)
        return cached

    charts = await fetch_charts_parallel(validated, period)

    # Phase 4: Cache the result with appropriate TTL
    ttl = SEARCHIE_FINANCIAL_CACHE_TTL_INTRADAY if _is_intraday_query(period) else SEARCHIE_FINANCIAL_CACHE_TTL_HISTORICAL
    _financial_cache_put(cache_key, {
        "tickers": list(charts.keys()) if charts else validated,
        "context_block": format_ticker_context(charts) if charts else (
            f"NOTE: User asked about tickers {validated} but Yahoo Finance data "
            f"could not be retrieved. Please search for recent news and price "
            f"information about these tickers via web search."
        ),
        "charts": charts,
        "partial": not charts,
    }, ttl)

    if not charts:
        # Tickers detected but all fetches failed — fall through to web search
        # but tell the sub-agent that the user wanted stock data.
        return {
            "tickers": validated,
            "context_block": (
                f"NOTE: User asked about tickers {validated} but Yahoo Finance data "
                f"could not be retrieved. Please search for recent news and price "
                f"information about these tickers via web search."
            ),
            "charts": {},
            "partial": True,
        }

    # Return the cached result (which we just populated)
    return _financial_cache_get(cache_key) or {
        "tickers": list(charts.keys()) if charts else validated,
        "context_block": format_ticker_context(charts) if charts else "",
        "charts": charts,
        "partial": not charts,
    }
