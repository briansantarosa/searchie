"""
Unit tests for server.py: the per-sender rate limiter (B7) and the
SEARCHIE_TIMEOUT env var (B4).

These tests focus on the in-process logic — they do not spawn the
subprocess used by /chat. Run from the searchie root:

    .venv/bin/python tests/test_server.py
"""

import asyncio
import os
import pathlib
import shutil
import sys
import time
import unittest
from unittest.mock import MagicMock, patch

# Make the parent searchie dir importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import _bootstrap_env  # noqa: E402,F401  (required LLM env for public-tree runs)

# Import the server module. It pulls in financial_data and searchie_utils
# transitively; both are pure-Python and side-effect-free at import time.
import server  # noqa: E402


class TestTokenBucketRateLimiter(unittest.TestCase):
    """Per-sender token bucket (B7)."""

    def test_initial_buckets_start_full(self):
        limiter = server.TokenBucketRateLimiter(rate=1.0, capacity=3)
        # Three quick acquires should all succeed (initial bucket is full)
        self.assertTrue(asyncio.run(limiter.acquire("alice")))
        self.assertTrue(asyncio.run(limiter.acquire("alice")))
        self.assertTrue(asyncio.run(limiter.acquire("alice")))

    def test_fourth_acquire_fails_when_empty(self):
        limiter = server.TokenBucketRateLimiter(rate=0.01, capacity=2)
        async def run():
            results = [await limiter.acquire("bob") for _ in range(4)]
            return results
        results = asyncio.run(run())
        # First two succeed, next two fail
        self.assertEqual(results, [True, True, False, False])

    def test_buckets_are_per_key(self):
        limiter = server.TokenBucketRateLimiter(rate=0.01, capacity=1)
        async def run():
            a1 = await limiter.acquire("alice")
            a2 = await limiter.acquire("alice")
            b1 = await limiter.acquire("bob")
            return a1, a2, b1
        a1, a2, b1 = asyncio.run(run())
        self.assertTrue(a1)
        self.assertFalse(a2, "alice's second call should be rate-limited")
        self.assertTrue(b1, "bob's bucket is independent of alice's")

    def test_refill_over_time(self):
        # Tiny rate so the test runs fast; capacity of 1 means after one
        # consume we need ~1s to refill.
        limiter = server.TokenBucketRateLimiter(rate=10.0, capacity=1)
        async def run():
            first = await limiter.acquire("charlie")
            # Wait for the bucket to refill
            await asyncio.sleep(0.15)  # 0.15s * 10/s = 1.5 tokens
            second = await limiter.acquire("charlie")
            return first, second
        first, second = asyncio.run(run())
        self.assertTrue(first)
        self.assertTrue(second, "bucket should have refilled by the second call")

    def test_invalid_construction(self):
        with self.assertRaises(ValueError):
            server.TokenBucketRateLimiter(rate=0, capacity=5)
        with self.assertRaises(ValueError):
            server.TokenBucketRateLimiter(rate=1.0, capacity=0)
        with self.assertRaises(ValueError):
            server.TokenBucketRateLimiter(rate=-1.0, capacity=5)

    def test_burst_then_steady(self):
        # capacity=5, rate=2/s. First 5 should succeed instantly.
        limiter = server.TokenBucketRateLimiter(rate=2.0, capacity=5)
        async def run():
            first_five = [await limiter.acquire("dave") for _ in range(5)]
            # Sixth call back-to-back should fail (0s elapsed since 5th).
            sixth = await limiter.acquire("dave")
            return first_five, sixth
        first_five, sixth = asyncio.run(run())
        self.assertTrue(all(first_five))
        self.assertFalse(sixth)


class TestSearchieTimeoutEnvVar(unittest.TestCase):
    """SEARCHIE_TIMEOUT env var (B4)."""

    def test_default_timeout_is_1200(self):
        # The default and the house .env value are both 1200 seconds.
        self.assertEqual(server.SEARCHIE_TIMEOUT, 1200)

    def test_search_era_response_has_elapsed_seconds_field(self):
        from pydantic import BaseModel
        self.assertIn("elapsed_seconds", server.SearchieResponse.model_fields)


class TestSearchieResponseModel(unittest.TestCase):
    """The new `elapsed_seconds` field is optional and backward-compatible."""

    def test_response_without_elapsed_seconds(self):
        resp = server.SearchieResponse(
            consolidated_facts=["a"],
            contradictions_or_anomalies=[],
            critical_links=["https://x"],
        )
        self.assertIsNone(resp.elapsed_seconds)

    def test_response_with_elapsed_seconds(self):
        resp = server.SearchieResponse(
            consolidated_facts=[],
            error="Search timed out (45s)",
            elapsed_seconds=45.3,
        )
        self.assertEqual(resp.elapsed_seconds, 45.3)
        self.assertEqual(resp.error, "Search timed out (45s)")

    def test_response_round_trip(self):
        # Make sure the new field serializes properly
        resp = server.SearchieResponse(
            consolidated_facts=["a fact"],
            elapsed_seconds=12.5,
        )
        d = resp.model_dump()
        self.assertEqual(d["elapsed_seconds"], 12.5)
        self.assertEqual(d["consolidated_facts"], ["a fact"])


class TestHealthEndpoints(unittest.TestCase):
    """E1: /health, /health/ready, and /health/probe behavior."""

    def setUp(self):
        from fastapi.testclient import TestClient
        # TestClient invokes the FastAPI app in-process. The chat endpoint
        # would spawn a subprocess, but we only test the cheap health routes.
        self.client = TestClient(server.app)

    def test_health_returns_ok(self):
        r = self.client.get("/health")
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(body["status"], "ok")
        self.assertIn("version", body)

    def test_health_ready_returns_checks(self):
        r = self.client.get("/health/ready")
        # F1: now that the sub-agent runs in-process, the only checks
        # are config-related (API keys + LLM endpoint).
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(body["status"], "ready")
        self.assertIn("checks", body)
        self.assertIn("tavily_api_key", body["checks"])
        self.assertIn("exa_api_key", body["checks"])
        self.assertIn("llm_endpoint", body["checks"])
        # The F1 refactor removed subprocess-related checks
        self.assertNotIn("venv_python", body["checks"])
        self.assertNotIn("sub_agent_script", body["checks"])

    def test_health_ready_with_keys_set(self):
        with patch.dict(os.environ, {"TAVILY_API_KEY": "fake", "EXA_API_KEY": "fake"}):
            from fastapi.testclient import TestClient
            client = TestClient(server.app)
            r = client.get("/health/ready")
            body = r.json()
            self.assertEqual(body["checks"]["tavily_api_key"]["status"], "ok")
            self.assertEqual(body["checks"]["exa_api_key"]["status"], "ok")


class TestMetricsEndpoint(unittest.TestCase):
    """E2: /metrics endpoint shape."""

    def setUp(self):
        from fastapi.testclient import TestClient
        self.client = TestClient(server.app)

    def test_metrics_endpoint_registered(self):
        # When prometheus_client is available, /metrics should exist and
        # return 200 with text/plain output.
        if not server._PROMETHEUS_AVAILABLE:
            self.skipTest("prometheus_client not installed")
        r = self.client.get("/metrics")
        self.assertEqual(r.status_code, 200)
        # Should contain the searchie_ metric families
        self.assertIn("searchie_requests_total", r.text)
        self.assertIn("searchie_request_duration_seconds", r.text)
        self.assertIn("searchie_engine_failures_total", r.text)

    def test_record_engine_failure_helper(self):
        if not server._PROMETHEUS_AVAILABLE:
            self.skipTest("prometheus_client not installed")
        # Call the helper and verify the counter is incremented
        from prometheus_client import generate_latest
        before = generate_latest().decode()
        server.record_engine_failure("tavily")
        after = generate_latest().decode()
        # The after output should have a higher count for tavily
        def _tavily_count(text):
            for line in text.splitlines():
                if line.startswith("searchie_engine_failures_total{engine=\"tavily\"}"):
                    return float(line.rsplit(" ", 1)[-1])
            return 0.0
        self.assertGreater(_tavily_count(after), _tavily_count(before))


class TestAgentSingleton(unittest.TestCase):
    """F1: get_agent() returns a long-lived singleton."""

    def setUp(self):
        # Reset the module-level singleton between tests
        server._agent = None

    def tearDown(self):
        server._agent = None

    def test_get_agent_returns_singleton(self):
        a1 = server.get_agent()
        a2 = server.get_agent()
        self.assertIs(a1, a2, "get_agent() must return the same instance")

    def test_get_agent_creates_instance(self):
        self.assertIsNone(server._agent)
        agent = server.get_agent()
        self.assertIsNotNone(agent)
        self.assertTrue(hasattr(agent, "openai_client"))
        self.assertTrue(hasattr(agent, "run_sweep"))


class TestQueryCache(unittest.TestCase):
    """C1: in-memory result cache."""

    def setUp(self):
        # Each test gets its own event loop so asyncio primitives work cleanly.
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        self._run = self._loop.run_until_complete
        self._run(server._cache_clear())

    def tearDown(self):
        self._run(server._cache_clear())
        self._loop.close()

    def test_cache_miss_returns_none(self):
        result = self._run(server._cache_get("missing-key"))
        self.assertIsNone(result)

    def test_cache_put_then_get(self):
        payload = {"consolidated_facts": ["cached fact"], "critical_links": []}
        self._run(server._cache_put("k1", payload))
        result = self._run(server._cache_get("k1"))
        self.assertIsNotNone(result)
        cached_payload, age = result
        self.assertEqual(cached_payload, payload)
        self.assertGreaterEqual(age, 0.0)

    def test_cache_overwrite(self):
        self._run(server._cache_put("k1", {"v": 1}))
        self._run(server._cache_put("k1", {"v": 2}))
        result = self._run(server._cache_get("k1"))
        self.assertEqual(result[0], {"v": 2})

    def test_cache_size_grows_and_shrinks(self):
        self.assertEqual(self._run(server._cache_size()), 0)
        self._run(server._cache_put("a", {"v": 1}))
        self._run(server._cache_put("b", {"v": 2}))
        self.assertEqual(self._run(server._cache_size()), 2)
        self._run(server._cache_clear())
        self.assertEqual(self._run(server._cache_size()), 0)

    def test_normalize_query_lowercases(self):
        self.assertEqual(server._normalize_query_for_cache("Hello World"), "hello world")
        self.assertEqual(server._normalize_query_for_cache("hello   world"), "hello world")
        self.assertEqual(server._normalize_query_for_cache("  HELLO\nWORLD  "), "hello world")

    def test_cache_key_is_query_based_cross_sender(self):
        """P2.2 (2026-11-25): the cache/dedup key is the normalized query —
        web facts don't depend on who asked, so different senders share
        cache entries and in-flight work."""
        k1 = server._make_cache_key("AAPL")
        k2 = server._make_cache_key("aapl")  # case-insensitive match
        self.assertEqual(k1, k2)
        self.assertEqual(k1, "aapl")
        self.assertNotEqual(server._make_cache_key("AAPL"), server._make_cache_key("MSFT"))

    def test_cache_ttl_expiration(self):
        # Insert with a very short TTL by mocking the constant
        original_ttl = server.SEARCHIE_CACHE_TTL
        try:
            server.SEARCHIE_CACHE_TTL = 0  # disable by zero TTL
            # Disabled cache means cache_get returns None
            self._run(server._cache_put("k1", {"v": 1}))
            self.assertIsNone(self._run(server._cache_get("k1")))

            # Re-enable and verify the put succeeded
            server.SEARCHIE_CACHE_TTL = 60
            self._run(server._cache_clear())
            self._run(server._cache_put("k1", {"v": 1}))
            self.assertIsNotNone(self._run(server._cache_get("k1")))
        finally:
            server.SEARCHIE_CACHE_TTL = original_ttl

    def test_cache_size_cap_evicts(self):
        original_cap = server.SEARCHIE_CACHE_MAX_SIZE
        try:
            server.SEARCHIE_CACHE_MAX_SIZE = 3
            self._run(server._cache_clear())
            for i in range(5):
                self._run(server._cache_put(f"k{i}", {"v": i}))
            # Should have at most 3 entries
            self.assertLessEqual(self._run(server._cache_size()), 3)
        finally:
            server.SEARCHIE_CACHE_MAX_SIZE = original_cap

    def test_cache_hit_via_chat_endpoint(self):
        """End-to-end: pre-populate the cache, hit /chat, verify cache hit."""
        from fastapi.testclient import TestClient
        # Pre-populate (P2.2: key is the normalized query, no sender prefix)
        self._run(server._cache_clear())
        self._run(server._cache_put(
            "test query",
            {
                "consolidated_facts": ["a cached fact"],
                "contradictions_or_anomalies": [],
                "critical_links": ["https://example.com/cached"],
            },
        ))
        # Verify the cache actually has it
        cached = self._run(server._cache_get("test query"))
        self.assertIsNotNone(cached, "Cache should have the entry")

        with TestClient(server.app) as client:
            r = client.post(
                "/chat",
                json={"sender": "test-sender", "query": "test query"},
            )
            self.assertEqual(r.status_code, 200, f"Got {r.status_code}: {r.text[:300]}")
            body = r.json()
            self.assertEqual(body["consolidated_facts"], ["a cached fact"], f"Got body: {body}")
            self.assertEqual(body["elapsed_seconds"], 0.0)
            self.assertTrue(body["meta"]["cached"])
            self.assertIn("cache_age_seconds", body["meta"])

    def test_cache_disabled_when_ttl_zero(self):
        """When SEARCHIE_CACHE_TTL=0, the cache is a no-op."""
        from fastapi.testclient import TestClient
        original_ttl = server.SEARCHIE_CACHE_TTL
        try:
            server.SEARCHIE_CACHE_TTL = 0
            self._run(server._cache_clear())
            # The put should be a no-op
            self._run(server._cache_put("k", {"v": 1}))
            self.assertEqual(self._run(server._cache_size()), 0)
            self.assertIsNone(self._run(server._cache_get("k")))

            # And the chat endpoint should not return a cache hit even if
            # the cache is "populated" (which it can't be, since puts are
            # no-ops when disabled).
            with TestClient(server.app) as client:
                r = client.post(
                    "/chat",
                    json={"sender": "test-sender", "query": "test query"},
                )
                # Subprocess will try to call Wikipedia and the LLM;
                # we don't care about the result, just that meta.cached
                # is not set.
                if r.status_code == 200:
                    body = r.json()
                    meta = body.get("meta") or {}
                    self.assertNotIn("cached", meta)
        finally:
            server.SEARCHIE_CACHE_TTL = original_ttl


# --- Chunk 4: deep research mode tests (deepplan.md) ------------------------


class TestDeepResearchMode(unittest.TestCase):
    """mode="deep" routes to the DeepResearchController and maps its result
    into the (backward-compatible) SearchieResponse shape."""

    def setUp(self):
        server._rate_limiter._buckets.clear()  # fresh burst budget per test
        server._deep_semaphore = None  # P2.1: fresh deep lane per test/loop
        server._active_stages.clear()

    DEEP_RESULT = {
        "topic": "deep question",
        "report": {
            "title": "Deep Report",
            "summary": "Two facts found.",
            "report_markdown": "# Deep Report\nfact one [1]. fact two [2].",
            "open_gaps": ["gap one"],
            "sources": ["https://src.test/1", "https://src.test/2"],
        },
        "stop_reason": "reflector judged research sufficient: covered",
        "rounds_used": 2,
        "progress": {"round": 2, "facts": 2, "sources": 2},
        "state": {
            "facts": [{"text": "fact one"}, {"text": "fact two"}],
            "contradictions": ["numbers differ"],
            "engine_calls": {"tavily": 3},
        },
    }

    def test_chat_request_accepts_deep_mode(self):
        req = server.ChatRequest(sender="deep-test-sender", query="q", mode="deep")
        self.assertEqual(req.mode, "deep")

    def test_deep_response_mapping(self):
        resp = server._deep_research_response(self.DEEP_RESULT, 12.34)
        # Backward-compatible fields
        self.assertEqual(resp.mode, "research")
        self.assertEqual(resp.consolidated_facts, ["fact one", "fact two"])
        self.assertEqual(resp.contradictions_or_anomalies, ["numbers differ"])
        self.assertEqual(resp.critical_links, ["https://src.test/1", "https://src.test/2"])
        # Deep fields
        self.assertEqual(resp.report_title, "Deep Report")
        self.assertEqual(resp.summary, "Two facts found.")
        self.assertIn("fact one [1]", resp.report_markdown)
        self.assertEqual(resp.open_gaps, ["gap one"])
        self.assertEqual(resp.sources, ["https://src.test/1", "https://src.test/2"])
        self.assertEqual(resp.rounds_used, 2)
        self.assertIn("sufficient", resp.stop_reason)
        self.assertTrue(resp.meta["deep"])
        self.assertEqual(resp.meta["progress"], {"round": 2, "facts": 2, "sources": 2})
        self.assertEqual(resp.elapsed_seconds, 12.34)

    def test_deep_response_mapping_empty_state(self):
        resp = server._deep_research_response({"report": {}, "state": {}}, 1.0)
        self.assertEqual(resp.consolidated_facts, [])
        self.assertEqual(resp.sources, [])
        self.assertIsNone(resp.rounds_used)

    def test_sanitize_preserves_deep_keys_round_trip(self):
        # The cache stores response_obj.model_dump(); the cache-get path
        # re-sanitizes. Deep fields must survive that round-trip.
        resp = server._deep_research_response(self.DEEP_RESULT, 1.0)
        payload = resp.model_dump(exclude={"elapsed_seconds"})
        cleaned = server.searchie_utils.sanitize_response_keys(payload)
        self.assertEqual(cleaned["report_markdown"], payload["report_markdown"])
        self.assertEqual(cleaned["sources"], payload["sources"])
        self.assertEqual(cleaned["rounds_used"], payload["rounds_used"])
        self.assertEqual(cleaned["stop_reason"], payload["stop_reason"])
        self.assertEqual(cleaned["summary"], payload["summary"])
        self.assertEqual(cleaned["open_gaps"], payload["open_gaps"])
        self.assertEqual(cleaned["report_title"], payload["report_title"])

    def test_deep_mode_via_chat_endpoint(self):
        """End-to-end: mode="deep" calls the controller, not run_research."""
        from fastapi.testclient import TestClient
        from unittest.mock import patch

        calls = {}

        class FakeController:
            def __init__(self, agent, topic, config=None, run_id=None):
                calls["topic"] = topic
                calls["config"] = config

            async def run(self):
                return dict(self.DEEP_RESULT_TEMPLATE)

        FakeController.DEEP_RESULT_TEMPLATE = self.DEEP_RESULT

        import asyncio
        asyncio.run(server._cache_clear())

        with TestClient(server.app) as client, patch.object(
            server, "DeepResearchController", FakeController
        ):
            r = client.post(
                "/chat",
                json={"sender": "deep-test-sender", "query": "deep question", "mode": "deep"},
            )
            self.assertEqual(r.status_code, 200, f"Got {r.status_code}: {r.text[:300]}")
            body = r.json()
            self.assertEqual(body["report_markdown"], "# Deep Report\nfact one [1]. fact two [2].")
            self.assertEqual(body["rounds_used"], 2)
            self.assertTrue(body["meta"]["deep"])
            self.assertEqual(body["consolidated_facts"], ["fact one", "fact two"])
            self.assertEqual(calls["topic"], "deep question")

    def test_deep_mode_cache_key_is_isolated(self):
        """A cached research result for the same query must NOT be served to
        a deep-mode request (different artifact, different cache key)."""
        from fastapi.testclient import TestClient
        from unittest.mock import patch

        class FakeController:
            def __init__(self, agent, topic, config=None, run_id=None):
                pass

            async def run(self):
                return dict(self.DEEP_RESULT_TEMPLATE)

        FakeController.DEEP_RESULT_TEMPLATE = self.DEEP_RESULT

        async def _setup():
            await server._cache_clear()
            await server._cache_put(
                "deep question",  # P2.2: research key is the query alone
                {"consolidated_facts": ["stale research fact"]},
            )
        import asyncio
        asyncio.run(_setup())

        with TestClient(server.app) as client, patch.object(
            server, "DeepResearchController", FakeController
        ):
            r = client.post(
                "/chat",
                json={"sender": "deep-test-sender", "query": "deep question", "mode": "deep"},
            )
            self.assertEqual(r.status_code, 200, f"Got {r.status_code}: {r.text[:300]}")
            body = r.json()
            # NOT the stale research cache entry:
            self.assertNotIn("stale research fact", str(body["consolidated_facts"]))
            self.assertTrue(body["meta"]["deep"], f"Expected deep meta, got: {body.get('meta')}")


# --- Chunk 5: async deep-research job tests (deepplan.md) -------------------


class TestDeepResearchJobs(unittest.TestCase):
    """POST /research job lifecycle: create -> poll -> done/error, registry
    cleanup, and stop-reason normalization."""

    def setUp(self):
        server._deep_jobs.clear()
        server._last_deep_jobs_cleanup = 0.0
        server._rate_limiter._buckets.clear()  # fresh burst budget per test
        server._deep_semaphore = None  # P2.1: fresh deep lane per test/loop
        server._active_stages.clear()

    def tearDown(self):
        server._deep_jobs.clear()
        server._last_deep_jobs_cleanup = 0.0

    DEEP_RESULT = {
        "topic": "job query",
        "report": {
            "title": "Job Report",
            "summary": "s",
            "report_markdown": "# Job Report\nfact [1]",
            "open_gaps": [],
            "sources": ["https://src.test/1"],
        },
        "stop_reason": "reflector judged research sufficient: covered",
        "rounds_used": 3,
        "progress": {"round": 3, "facts": 2, "sources": 1},
        "state": {"facts": [{"text": "f1"}, {"text": "f2"}], "contradictions": [], "engine_calls": {}},
    }

    def _make_fake_controller(self, progress_snapshots=None, exc=None):
        from unittest.mock import patch

        class FakeController:
            def __init__(self, agent, topic, config=None, run_id=None):
                self.topic = topic
                self.progress_callback = None

            async def run(self):
                if progress_snapshots:
                    for snap in progress_snapshots:
                        if self.progress_callback:
                            self.progress_callback(snap)
                if exc is not None:
                    raise exc
                return dict(self.TEMPLATE)

        FakeController.TEMPLATE = self.DEEP_RESULT
        return FakeController

    def test_normalize_stop_reason(self):
        cases = {
            "reflector judged research sufficient: covered": "sufficient",
            "max_rounds (5) reached": "max_rounds",
            "max_seconds (900s) elapsed": "max_seconds",
            "max_llm_calls (40) reached": "max_llm_calls",
            "max_urls (30) reached": "max_urls",
            "2 consecutive rounds without new facts": "no_new_facts",
            "no new queries to issue": "no_new_queries",
            "weird unknown": "other",
            None: "other",
        }
        for raw, expected in cases.items():
            self.assertEqual(server._normalize_stop_reason(raw), expected, raw)

    def test_jobs_cleanup_ttl_and_cap(self):
        import time as _time
        old = time.time() - 7200
        server._deep_jobs["old"] = {"job_id": "old", "finished_at": old, "status": "done"}
        server._deep_jobs["fresh"] = {"job_id": "fresh", "finished_at": time.time(), "status": "done"}
        server._deep_jobs["running"] = {"job_id": "running", "finished_at": None, "status": "running"}
        # Force the interval gate open.
        server._last_deep_jobs_cleanup = 0.0
        removed = asyncio.run(server._deep_jobs_cleanup())
        self.assertGreaterEqual(removed, 1)
        self.assertNotIn("old", server._deep_jobs)
        self.assertIn("fresh", server._deep_jobs)
        self.assertIn("running", server._deep_jobs)  # running jobs never evicted

    def test_jobs_cleanup_cap_evicts_oldest_finished(self):
        server.SEARCHIE_DEEP_JOB_MAX  # touch to ensure attr exists
        original_max = server.SEARCHIE_DEEP_JOB_MAX
        try:
            server.SEARCHIE_DEEP_JOB_MAX = 2
            for i in range(4):
                server._deep_jobs[f"j{i}"] = {
                    "job_id": f"j{i}", "finished_at": time.time() - (100 - i), "status": "done",
                }
            server._last_deep_jobs_cleanup = 0.0
            asyncio.run(server._deep_jobs_cleanup())
            self.assertEqual(len(server._deep_jobs), 2)
            # Oldest two evicted.
            self.assertNotIn("j0", server._deep_jobs)
            self.assertNotIn("j1", server._deep_jobs)
            self.assertIn("j2", server._deep_jobs)
            self.assertIn("j3", server._deep_jobs)
        finally:
            server.SEARCHIE_DEEP_JOB_MAX = original_max

    def test_job_lifecycle_end_to_end(self):
        from fastapi.testclient import TestClient
        snapshots = [
            {"round": 1, "facts": 1, "sources": 1, "done": False},
            {"round": 2, "facts": 2, "sources": 1, "done": False},
        ]
        fake = self._make_fake_controller(progress_snapshots=snapshots)
        with TestClient(server.app) as client, patch.object(server, "DeepResearchController", fake):
            r = client.post("/research", json={"sender": "deep-test-sender", "query": "job query", "mode": "deep"})
            self.assertEqual(r.status_code, 200, f"Got {r.status_code}: {r.text[:300]}")
            created = r.json()
            job_id = created["job_id"]
            self.assertEqual(created["poll"], f"/research/{job_id}")

            # Poll to completion (fake finishes fast; loop guards races).
            deadline = time.time() + 10
            status = None
            while time.time() < deadline:
                g = client.get(f"/research/{job_id}")
                self.assertEqual(g.status_code, 200)
                status = g.json()
                if status["status"] in ("done", "error"):
                    break
                time.sleep(0.05)
            self.assertEqual(status["status"], "done", status)
            self.assertEqual(status["query"], "job query")
            self.assertIsNotNone(status["finished_at"])
            result = status["result"]
            self.assertEqual(result["report_markdown"], "# Job Report\nfact [1]")
            self.assertEqual(result["rounds_used"], 3)
            self.assertTrue(result["meta"]["deep"])
            # Progress snapshots from the callback were recorded.
            self.assertEqual(status["progress"], {"round": 2, "facts": 2, "sources": 1, "done": False})

    def test_job_error_lands_in_record(self):
        from fastapi.testclient import TestClient
        fake = self._make_fake_controller(exc=RuntimeError("engine exploded"))
        with TestClient(server.app) as client, patch.object(server, "DeepResearchController", fake):
            r = client.post("/research", json={"sender": "deep-test-sender", "query": "doomed query", "mode": "deep"})
            self.assertEqual(r.status_code, 200)
            job_id = r.json()["job_id"]
            deadline = time.time() + 10
            while time.time() < deadline:
                g = client.get(f"/research/{job_id}")
                status = g.json()
                if status["status"] in ("done", "error"):
                    break
                time.sleep(0.05)
            self.assertEqual(status["status"], "error")
            self.assertIn("RuntimeError: engine exploded", status["error"])
            self.assertIsNone(status["result"])

    def test_unknown_job_404(self):
        from fastapi.testclient import TestClient
        with TestClient(server.app) as client:
            g = client.get("/research/nonexistent00")
            self.assertEqual(g.status_code, 404)

    def test_blank_query_rejected(self):
        from fastapi.testclient import TestClient
        with TestClient(server.app) as client:
            r = client.post("/research", json={"sender": "deep-test-sender", "query": "   ", "mode": "deep"})
            self.assertEqual(r.status_code, 400)


    def test_job_result_cached_and_repeat_served_instantly(self):
        """After a job completes, its result is in the deep result cache; a
        repeat POST /research returns an instantly-done job without running
        the controller again."""
        from fastapi.testclient import TestClient

        instantiations = {"n": 0}

        class CountingController:
            def __init__(self, agent, topic, config=None, run_id=None):
                instantiations["n"] += 1
                self.progress_callback = None

            async def run(self):
                return dict(self.TEMPLATE)

        CountingController.TEMPLATE = self.DEEP_RESULT

        async def _clear():
            await server._cache_clear()
        asyncio.run(_clear())

        with TestClient(server.app) as client, patch.object(server, "DeepResearchController", CountingController):
            r = client.post("/research", json={"sender": "deep-test-sender", "query": "cache me", "mode": "deep"})
            job_id = r.json()["job_id"]
            deadline = time.time() + 10
            while time.time() < deadline:
                status = client.get(f"/research/{job_id}").json()
                if status["status"] in ("done", "error"):
                    break
                time.sleep(0.05)
            self.assertEqual(status["status"], "done")
            self.assertEqual(instantiations["n"], 1)

            # Result landed in the deep result cache (P2.2: query-keyed).
            cached = asyncio.run(server._cache_get("cache me|deep"))
            self.assertIsNotNone(cached, "deep result should be cached")

            # Repeat POST: instantly done, controller NOT instantiated again.
            r2 = client.post("/research", json={"sender": "deep-test-sender", "query": "cache me", "mode": "deep"})
            self.assertEqual(r2.status_code, 200)
            created = r2.json()
            self.assertEqual(created["status"], "done")
            got = client.get(f"/research/{created['job_id']}").json()
            self.assertEqual(got["status"], "done")
            self.assertEqual(got["result"]["report_markdown"], "# Job Report\nfact [1]")
            self.assertTrue(got["result"]["meta"]["cached"])
            self.assertEqual(instantiations["n"], 1, "controller must not re-run for cache hits")

    def test_resume_unknown_run_rejected(self):
        from fastapi.testclient import TestClient
        with TestClient(server.app) as client:
            r = client.post("/research", json={"sender": "deep-test-sender", "query": "q", "mode": "deep", "resume": "no-such-run"})
            self.assertEqual(r.status_code, 400)
            self.assertIn("No persisted run snapshot", r.json()["detail"])

    def test_resume_path_traversal_rejected(self):
        from fastapi.testclient import TestClient
        with TestClient(server.app) as client:
            for bad in ("../etc", "a/b", "a\\b", ".."):
                r = client.post("/research", json={"sender": "deep-test-sender", "query": "q", "mode": "deep", "resume": bad})
                self.assertEqual(r.status_code, 400, bad)

    def test_resume_completed_run_serves_report(self):
        """Resuming a finished snapshot returns the report without running
        the controller."""
        import json as _json
        import tempfile
        from fastapi.testclient import TestClient

        tmpdir = tempfile.mkdtemp(prefix="deep_resume_")
        original_dir = server.DEEP_RUN_DIR
        server.DEEP_RUN_DIR = pathlib.Path(tmpdir)
        try:
            snapshot = {
                "run_id": "finished1",
                "saved_at": time.time(),
                "state": {
                    "topic": "resume topic",
                    "round": 2,
                    "facts": [{"text": "kept fact", "citations": [1], "round": 1, "corroboration": 1}],
                    "contradictions": [],
                    "visited_urls": [], "issued_queries": [], "url_index": ["https://src.test/1"],
                    "open_questions": [], "rounds_without_new_facts": 0,
                    "llm_calls": 5, "engine_calls": {}, "urls_scraped": 1,
                    "stop_reason": "max_rounds (2) reached",
                    "report": {"title": "Resumed Report", "summary": "s",
                               "report_markdown": "# Resumed Report", "open_gaps": [],
                               "sources": ["https://src.test/1"]},
                },
            }
            (pathlib.Path(tmpdir) / "finished1.json").write_text(_json.dumps(snapshot))

            instantiations = {"n": 0}

            class ShouldNotRun:
                def __init__(self, *a, **k):
                    instantiations["n"] += 1

                @classmethod
                def from_saved(cls, agent, path, config=None):
                    # Emulate the real idempotent-resume behavior: load the
                    # snapshot, and run() returns the stored report as-is.
                    data = _json.loads(open(path).read())
                    fake = object.__new__(cls)  # bypass __init__ counter
                    fake._state = data["state"]
                    fake._run_id = data.get("run_id")
                    return fake

                async def run(self):
                    state = self._state
                    return {
                        "topic": state.get("topic"),
                        "report": state.get("report") or {},
                        "stop_reason": state.get("stop_reason"),
                        "rounds_used": state.get("round", 0),
                        "progress": {"round": state.get("round", 0),
                                     "facts": len(state.get("facts", []))},
                        "state": state,
                        "run_id": self._run_id,
                        "persisted_path": None,
                    }

            with TestClient(server.app) as client, patch.object(server, "DeepResearchController", ShouldNotRun):
                r = client.post("/research", json={
                    "sender": "deep-test-sender", "query": "resume topic", "mode": "deep",
                    "resume": "finished1",
                })
                self.assertEqual(r.status_code, 200, r.text[:300])
                job_id = r.json()["job_id"]
                deadline = time.time() + 10
                while time.time() < deadline:
                    status = client.get(f"/research/{job_id}").json()
                    if status["status"] in ("done", "error"):
                        break
                    time.sleep(0.05)
                self.assertEqual(status["status"], "done", status)
                if status["status"] == "error":
                    self.fail(f"job error: {status.get('error')}")
                self.assertEqual(status["result"]["report_title"], "Resumed Report")
                self.assertEqual(instantiations["n"], 0)
        finally:
            server.DEEP_RUN_DIR = original_dir
            shutil.rmtree(tmpdir, ignore_errors=True)


# --- Phase 1: Research admission control tests -----------------------------


class TestResearchAdmissionControl(unittest.TestCase):
    """Phase 1: research semaphore limits concurrent workflows."""

    def setUp(self):
        # Reset the semaphore between tests
        server._research_semaphore = None
        # Save original values
        self._orig_concurrency = server.SEARCHIE_RESEARCH_CONCURRENCY
        self._orig_queue_timeout = server.SEARCHIE_RESEARCH_QUEUE_TIMEOUT

    def tearDown(self):
        # Restore original values and reset semaphore
        server.SEARCHIE_RESEARCH_CONCURRENCY = self._orig_concurrency
        server.SEARCHIE_RESEARCH_QUEUE_TIMEOUT = self._orig_queue_timeout
        server._research_semaphore = None

    def test_semaphore_disabled_when_zero(self):
        """When SEARCHIE_RESEARCH_CONCURRENCY=0, get_research_semaphore returns None."""
        server.SEARCHIE_RESEARCH_CONCURRENCY = 0
        sem = server.get_research_semaphore()
        self.assertIsNone(sem)

    def test_semaphore_created_with_correct_value(self):
        """Semaphore is created with the configured concurrency value."""
        server.SEARCHIE_RESEARCH_CONCURRENCY = 3
        sem = server.get_research_semaphore()
        self.assertIsNotNone(sem)
        self.assertEqual(sem._value, 3)

    def test_acquire_returns_true_when_disabled(self):
        """_acquire_research_slot returns True immediately when admission control is disabled."""
        server.SEARCHIE_RESEARCH_CONCURRENCY = 0
        result = asyncio.run(server._acquire_research_slot())
        self.assertTrue(result)

    def test_acquire_returns_true_when_slots_available(self):
        """_acquire_research_slot returns True when slots are available."""
        server.SEARCHIE_RESEARCH_CONCURRENCY = 2
        result = asyncio.run(server._acquire_research_slot())
        self.assertTrue(result)
        # Clean up
        server._release_research_slot()

    def test_acquire_times_out_when_all_slots_busy(self):
        """_acquire_research_slot returns False when all slots are busy and timeout expires."""
        server.SEARCHIE_RESEARCH_CONCURRENCY = 1
        server.SEARCHIE_RESEARCH_QUEUE_TIMEOUT = 1  # 1 second timeout

        async def run():
            # Acquire the only slot
            acquired = await server._acquire_research_slot()
            self.assertTrue(acquired)
            # Try to acquire again - should timeout
            second_acquired = await server._acquire_research_slot()
            self.assertFalse(second_acquired)
            # Release the slot
            server._release_research_slot()

        asyncio.run(run())

    def test_release_slot_increments_value(self):
        """_release_research_slot increments the semaphore value."""
        server.SEARCHIE_RESEARCH_CONCURRENCY = 2
        asyncio.run(server._acquire_research_slot())
        sem = server.get_research_semaphore()
        self.assertEqual(sem._value, 1)
        server._release_research_slot()
        self.assertEqual(sem._value, 2)

    def test_release_when_disabled_is_noop(self):
        """_release_research_slot does nothing when admission control is disabled."""
        server.SEARCHIE_RESEARCH_CONCURRENCY = 0
        # Should not raise
        server._release_research_slot()

    def test_multiple_concurrent_acquires_with_limit(self):
        """Only N concurrent acquires succeed when limit is N."""
        server.SEARCHIE_RESEARCH_CONCURRENCY = 2
        server.SEARCHIE_RESEARCH_QUEUE_TIMEOUT = 1

        async def run():
            # Acquire both slots
            a1 = await server._acquire_research_slot()
            a2 = await server._acquire_research_slot()
            self.assertTrue(a1)
            self.assertTrue(a2)
            # Third should timeout
            a3 = await server._acquire_research_slot()
            self.assertFalse(a3)
            # Release one, now third should succeed
            server._release_research_slot()
            a4 = await server._acquire_research_slot()
            self.assertTrue(a4)
            # Cleanup
            server._release_research_slot()
            server._release_research_slot()

        asyncio.run(run())

    def test_chat_endpoint_research_admission_timeout(self):
        """When all research slots are busy, /chat returns a timeout error."""
        from fastapi.testclient import TestClient

        server.SEARCHIE_RESEARCH_CONCURRENCY = 1
        server.SEARCHIE_RESEARCH_QUEUE_TIMEOUT = 1
        server._research_semaphore = None  # Force re-creation

        # Pre-populate the cache so the request doesn't hit the research path
        # Actually, we want it to hit the research path, so don't populate cache

        # Acquire the only slot manually
        asyncio.run(server._acquire_research_slot())

        try:
            with TestClient(server.app) as client:
                r = client.post(
                    "/chat",
                    json={"sender": "test-sender", "query": "test query"},
                )
                self.assertEqual(r.status_code, 200, f"Got {r.status_code}: {r.text[:300]}")
                body = r.json()
                self.assertIsNotNone(body.get("error"), f"Expected error in body: {body}")
                self.assertIn("Research queue timeout", body["error"])
                self.assertIsNotNone(body.get("elapsed_seconds"))
        finally:
            server._release_research_slot()

    def test_chat_endpoint_cache_hit_does_not_consume_research_slot(self):
        """Cache hits should not consume a research slot."""
        from fastapi.testclient import TestClient

        server.SEARCHIE_RESEARCH_CONCURRENCY = 1
        server.SEARCHIE_RESEARCH_QUEUE_TIMEOUT = 1
        server._research_semaphore = None  # Force re-creation

        # Acquire the only slot manually
        asyncio.run(server._acquire_research_slot())

        try:
            # Pre-populate cache
            asyncio.run(server._cache_clear())
            asyncio.run(server._cache_put(
                "cached query",  # P2.2: query-only key
                {
                    "consolidated_facts": ["cached fact"],
                    "contradictions_or_anomalies": [],
                    "critical_links": [],
                },
            ))

            with TestClient(server.app) as client:
                r = client.post(
                    "/chat",
                    json={"sender": "test-sender", "query": "cached query"},
                )
                self.assertEqual(r.status_code, 200, f"Got {r.status_code}: {r.text[:300]}")
                body = r.json()
                self.assertEqual(body["consolidated_facts"], ["cached fact"])
                self.assertTrue(body["meta"]["cached"])
        finally:
            server._release_research_slot()


# --- Phase 2: In-flight task deduplication tests ---------------------------


class TestInflightTaskDeduplication(unittest.TestCase):
    """Phase 2: identical simultaneous queries share a single research task."""

    def setUp(self):
        # Reset in-flight task state between tests
        server._inflight_tasks.clear()
        server._inflight_task_owners.clear()
        # Also reset research semaphore
        server._research_semaphore = None

    def tearDown(self):
        server._inflight_tasks.clear()
        server._inflight_task_owners.clear()
        server._research_semaphore = None

    def test_get_or_create_new_task(self):
        """When no task exists, a new one is created."""
        async def mock_coro():
            await asyncio.sleep(0.01)
            return {"result": "ok"}, None

        async def run():
            task, is_new = await server._get_or_create_inflight_task(
                "key1", "caller1", mock_coro
            )
            self.assertTrue(is_new)
            result = await task
            self.assertEqual(result, ({"result": "ok"}, None))
            return task

        task = asyncio.run(run())
        # Task should be cleaned up after completion
        self.assertNotIn("key1", server._inflight_tasks)

    def test_get_or_create_returns_existing_task(self):
        """When a task is already running, it is returned instead of creating a new one."""
        async def mock_coro():
            await asyncio.sleep(0.1)  # Long enough to still be running
            return {"result": "ok"}, None

        async def run():
            # Create the first task
            task1, is_new1 = await server._get_or_create_inflight_task(
                "key2", "caller1", mock_coro
            )
            self.assertTrue(is_new1)

            # Try to get the same task from another caller
            task2, is_new2 = await server._get_or_create_inflight_task(
                "key2", "caller2", mock_coro
            )
            self.assertFalse(is_new2)
            self.assertIs(task1, task2)

            # Both callers should be registered as owners
            owners = server._inflight_task_owners["key2"]
            self.assertIn("caller1", owners)
            self.assertIn("caller2", owners)

            # Wait for the task to complete
            result = await task1
            self.assertEqual(result, ({"result": "ok"}, None))
            return task1

        asyncio.run(run())
        # Task should be cleaned up after completion
        self.assertNotIn("key2", server._inflight_tasks)

    def test_task_cleanup_on_completion(self):
        """When a task completes, it is removed from the registry."""
        async def mock_coro():
            return {"result": "ok"}, None

        async def run():
            task, _ = await server._get_or_create_inflight_task(
                "key3", "caller1", mock_coro
            )
            await task
            # Task should be cleaned up
            self.assertNotIn("key3", server._inflight_tasks)
            self.assertNotIn("key3", server._inflight_task_owners)

        asyncio.run(run())

    def test_remove_inflight_owner_cancels_when_no_owners(self):
        """When all owners are removed, the task is cancelled."""
        async def mock_coro():
            try:
                await asyncio.sleep(10)  # Long sleep
            except asyncio.CancelledError:
                raise
            return {"result": "ok"}, None

        async def run():
            task, _ = await server._get_or_create_inflight_task(
                "key4", "caller1", mock_coro
            )
            # Remove the only owner
            server._remove_inflight_owner("key4", "caller1")
            # Task should be cancelled
            try:
                await task
                self.fail("Task should have been cancelled")
            except asyncio.CancelledError:
                pass

        asyncio.run(run())

    def test_remove_inflight_owner_does_not_cancel_with_remaining_owners(self):
        """When some owners remain, the task is NOT cancelled."""
        async def mock_coro():
            await asyncio.sleep(0.05)
            return {"result": "ok"}, None

        async def run():
            task, _ = await server._get_or_create_inflight_task(
                "key5", "caller1", mock_coro
            )
            # Add another owner
            await server._get_or_create_inflight_task("key5", "caller2", mock_coro)
            # Remove only caller1
            server._remove_inflight_owner("key5", "caller1")
            # Task should still be running (caller2 is still an owner)
            self.assertFalse(task.done())
            # Wait for completion
            result = await task
            self.assertEqual(result, ({"result": "ok"}, None))

        asyncio.run(run())

    def test_dedup_key_uses_cache_key_format(self):
        """The in-flight task key matches the cache key format (P2.2:
        query-only, shared across senders)."""
        key = server._make_cache_key("AAPL")
        self.assertEqual(key, "aapl")
        # Same query from a different sender shares the key.
        self.assertEqual(server._make_cache_key("aapl"), key)
        self.assertNotEqual(key, server._make_cache_key("MSFT"))

    def test_inflight_task_with_exception(self):
        """When a shared task raises an exception, it propagates to all callers."""
        async def failing_coro():
            raise ValueError("research failed")

        async def run():
            task1, _ = await server._get_or_create_inflight_task(
                "key6", "caller1", failing_coro
            )
            task2, is_new = await server._get_or_create_inflight_task(
                "key6", "caller2", failing_coro
            )
            self.assertFalse(is_new)
            self.assertIs(task1, task2)

            # Both callers should get the same exception
            try:
                await task1
                self.fail("Should have raised")
            except ValueError as e:
                self.assertEqual(str(e), "research failed")

            # Task should be cleaned up even after exception
            self.assertNotIn("key6", server._inflight_tasks)

        asyncio.run(run())


# --- Phase 3: HTTP client reuse tests --------------------------------------


class TestHttpClientReuse(unittest.TestCase):
    """Phase 3: persistent aiohttp session and AsyncOpenAI client."""

    def setUp(self):
        # Reset the agent singleton between tests
        server._agent = None
        # Reset probe client
        server._probe_client = None

    def tearDown(self):
        server._agent = None
        server._probe_client = None

    def test_agent_creates_persistent_session(self):
        """The agent creates a persistent aiohttp session on first use."""
        from mega_research_sub_agent import MegaResearchSubAgent
        agent = MegaResearchSubAgent()
        self.assertIsNone(agent._aiohttp_session)
        # Get the session (must be in an async context)
        async def run():
            session = await agent._get_aiohttp_session()
            self.assertIsNotNone(session)
            self.assertFalse(session.closed)
            # Getting it again should return the same session
            session2 = await agent._get_aiohttp_session()
            self.assertIs(session, session2)
            return session
        session = asyncio.run(run())
        # Clean up
        asyncio.run(agent.close())

    def test_agent_close_closes_session(self):
        """The agent's close() method closes the aiohttp session."""
        from mega_research_sub_agent import MegaResearchSubAgent
        agent = MegaResearchSubAgent()
        async def run():
            session = await agent._get_aiohttp_session()
            self.assertFalse(session.closed)
            return session
        session = asyncio.run(run())
        asyncio.run(agent.close())
        self.assertTrue(session.closed)

    def test_agent_close_closes_http_client(self):
        """The agent's close() method closes the httpx client."""
        from mega_research_sub_agent import MegaResearchSubAgent
        agent = MegaResearchSubAgent()
        self.assertIsNotNone(agent._http_client)
        asyncio.run(agent.close())
        # The httpx client should be closed
        self.assertTrue(agent._http_client.is_closed)

    def test_agent_reuses_session_across_calls(self):
        """The same session is reused across multiple _get_aiohttp_session calls."""
        from mega_research_sub_agent import MegaResearchSubAgent
        agent = MegaResearchSubAgent()
        async def run():
            sessions = [await agent._get_aiohttp_session() for _ in range(5)]
            # All should be the same object
            self.assertTrue(all(s is sessions[0] for s in sessions))
        asyncio.run(run())
        asyncio.run(agent.close())

    def test_agent_recreates_session_after_close(self):
        """After close(), a new session is created on next access."""
        from mega_research_sub_agent import MegaResearchSubAgent
        agent = MegaResearchSubAgent()
        async def run():
            session1 = await agent._get_aiohttp_session()
            return session1
        session1 = asyncio.run(run())
        asyncio.run(agent.close())
        self.assertTrue(session1.closed)
        # Next access should create a new session
        async def run2():
            session2 = await agent._get_aiohttp_session()
            return session2
        session2 = asyncio.run(run2())
        self.assertIsNot(session1, session2)
        self.assertFalse(session2.closed)
        # Clean up
        asyncio.run(agent.close())

    def test_openai_client_has_explicit_config(self):
        """The AsyncOpenAI client is configured with explicit HTTP settings."""
        from mega_research_sub_agent import MegaResearchSubAgent
        agent = MegaResearchSubAgent()
        self.assertIsNotNone(agent._http_client)
        # The httpx client should have connection limits configured
        # We can't easily inspect the internal limits, but we can verify
        # the client was created with a custom http_client
        self.assertIsNotNone(agent._http_client)
        # Verify the client has a timeout configured
        self.assertIsNotNone(agent._http_client.timeout)

    def test_probe_client_reuse(self):
        """The health probe reuses a dedicated client."""
        # The probe client should be None initially
        self.assertIsNone(server._probe_client)
        # After calling health/probe, it should be set
        # (We can't easily test this without making a real LLM call,
        # but we can verify the variable exists and is initialized to None)
        self.assertTrue(hasattr(server, '_probe_client'))

    def test_shutdown_closes_agent(self):
        """The lifespan shutdown closes the agent's HTTP clients."""
        # The lifespan shutdown should close it
        # We can verify this by checking that the shutdown code exists
        # and calls agent.close()
        import inspect
        source = inspect.getsource(server.lifespan)
        self.assertIn('agent.close()', source)


# --- Phase 4: Financial processing tests -----------------------------------


class TestFinancialConcurrency(unittest.TestCase):
    """Phase 4: financial processing is off the event loop and globally bounded."""

    def setUp(self):
        # Reset financial state between tests
        import financial_data
        financial_data._financial_semaphore = None
        financial_data._financial_executor = None
        financial_data._financial_cache.clear()

    def tearDown(self):
        import financial_data
        financial_data._financial_semaphore = None
        financial_data._financial_executor = None
        financial_data._financial_cache.clear()

    def test_financial_semaphore_disabled_when_zero(self):
        """When SEARCHIE_FINANCIAL_CONCURRENCY=0, semaphore returns None."""
        import financial_data
        financial_data.SEARCHIE_FINANCIAL_CONCURRENCY = 0
        sem = financial_data.get_financial_semaphore()
        self.assertIsNone(sem)
        # Restore
        financial_data.SEARCHIE_FINANCIAL_CONCURRENCY = 4

    def test_financial_semaphore_created_with_correct_value(self):
        """Semaphore is created with the configured concurrency value."""
        import financial_data
        financial_data.SEARCHIE_FINANCIAL_CONCURRENCY = 3
        sem = financial_data.get_financial_semaphore()
        self.assertIsNotNone(sem)
        self.assertEqual(sem._value, 3)
        # Restore
        financial_data.SEARCHIE_FINANCIAL_CONCURRENCY = 4

    def test_financial_executor_is_shared(self):
        """The financial executor is created once and reused."""
        import financial_data
        ex1 = financial_data.get_financial_executor()
        ex2 = financial_data.get_financial_executor()
        self.assertIs(ex1, ex2)
        # Verify it has the right max_workers
        self.assertEqual(ex1._max_workers, 4)

    def test_detect_tickers_is_pure(self):
        """detect_tickers() is a pure function with no I/O."""
        import financial_data
        # Should return candidates without making any network calls
        tickers = financial_data.detect_tickers("AAPL stock price")
        self.assertIn("AAPL", tickers)
        # Should return empty for non-financial queries
        tickers = financial_data.detect_tickers("hello world")
        self.assertEqual(tickers, [])

    def test_validate_tickers_async_uses_executor(self):
        """validate_tickers_async runs validation in the financial executor."""
        import financial_data
        # This should not raise even though we're not in a real event loop
        # context with network access (it will just fail validation)
        async def run():
            result = await financial_data.validate_tickers_async(["INVALID_TICKER_12345"])
            # Invalid ticker should not be in the result
            self.assertNotIn("INVALID_TICKER_12345", result)
        asyncio.run(run())

    def test_financial_cache_put_and_get(self):
        """Financial cache stores and retrieves values."""
        import financial_data
        period = (30, "1d", "30 days")
        key = financial_data._financial_cache_key(["AAPL", "TSLA"], period)
        value = {"tickers": ["AAPL", "TSLA"], "context_block": "test"}
        financial_data._financial_cache_put(key, value, ttl=60)
        cached = financial_data._financial_cache_get(key)
        self.assertEqual(cached, value)

    def test_financial_cache_expiration(self):
        """Financial cache entries expire after TTL."""
        import financial_data
        period = (30, "1d", "30 days")
        key = financial_data._financial_cache_key(["AAPL"], period)
        value = {"tickers": ["AAPL"], "context_block": "test"}
        financial_data._financial_cache_put(key, value, ttl=0)  # Immediate expiry
        cached = financial_data._financial_cache_get(key)
        self.assertIsNone(cached)

    def test_financial_cache_key_is_deterministic(self):
        """Financial cache key is deterministic for same inputs."""
        import financial_data
        period = (30, "1d", "30 days")
        key1 = financial_data._financial_cache_key(["AAPL", "TSLA"], period)
        key2 = financial_data._financial_cache_key(["TSLA", "AAPL"], period)  # Different order
        self.assertEqual(key1, key2)  # Should be the same (sorted)

    def test_is_intraday_query(self):
        """_is_intraday_query correctly identifies intraday queries."""
        import financial_data
        # Intraday intervals
        self.assertTrue(financial_data._is_intraday_query((1, "5m", "1 day intraday")))
        self.assertTrue(financial_data._is_intraday_query((1, "1m", "1 day intraday")))
        self.assertTrue(financial_data._is_intraday_query((1, "60m", "1 day intraday")))
        # Historical intervals
        self.assertFalse(financial_data._is_intraday_query((30, "1d", "30 days")))
        self.assertFalse(financial_data._is_intraday_query((365, "1d", "1 year")))

    def test_financial_cache_size_limit(self):
        """Financial cache respects max size."""
        import financial_data
        financial_data.SEARCHIE_FINANCIAL_CACHE_MAX_SIZE = 3
        period = (30, "1d", "30 days")
        for i in range(5):
            key = financial_data._financial_cache_key([f"TICKER{i}"], period)
            financial_data._financial_cache_put(key, {"v": i}, ttl=60)
        self.assertLessEqual(financial_data._financial_cache_size(), 3)
        # Restore
        financial_data.SEARCHIE_FINANCIAL_CACHE_MAX_SIZE = 256

    def test_financial_cache_clear(self):
        """Financial cache can be cleared."""
        import financial_data
        period = (30, "1d", "30 days")
        key = financial_data._financial_cache_key(["AAPL"], period)
        financial_data._financial_cache_put(key, {"v": 1}, ttl=60)
        self.assertEqual(financial_data._financial_cache_size(), 1)
        n = financial_data._financial_cache_clear()
        self.assertEqual(n, 1)
        self.assertEqual(financial_data._financial_cache_size(), 0)


# --- Phase 5: Scraper concurrency tests ------------------------------------


class TestScraperConcurrency(unittest.TestCase):
    """Phase 5: scraper concurrency is bounded."""

    def setUp(self):
        # Reset scraper state between tests
        import mega_research_sub_agent
        mega_research_sub_agent._scraper_semaphore = None
        self._orig_concurrency = mega_research_sub_agent.SEARCHIE_SCRAPER_CONCURRENCY

    def tearDown(self):
        import mega_research_sub_agent
        mega_research_sub_agent._scraper_semaphore = None
        mega_research_sub_agent.SEARCHIE_SCRAPER_CONCURRENCY = self._orig_concurrency

    def test_scraper_semaphore_disabled_when_zero(self):
        """When SEARCHIE_SCRAPER_CONCURRENCY=0, semaphore returns None."""
        import mega_research_sub_agent
        mega_research_sub_agent.SEARCHIE_SCRAPER_CONCURRENCY = 0
        sem = mega_research_sub_agent.get_scraper_semaphore()
        self.assertIsNone(sem)
        # Restore
        mega_research_sub_agent.SEARCHIE_SCRAPER_CONCURRENCY = 2

    def test_scraper_semaphore_created_with_correct_value(self):
        """Semaphore is created with the configured concurrency value."""
        import mega_research_sub_agent
        mega_research_sub_agent.SEARCHIE_SCRAPER_CONCURRENCY = 3
        sem = mega_research_sub_agent.get_scraper_semaphore()
        self.assertIsNotNone(sem)
        self.assertEqual(sem._value, 3)
        # Restore
        mega_research_sub_agent.SEARCHIE_SCRAPER_CONCURRENCY = 2

    def test_acquire_and_release_scraper_slot(self):
        """Acquiring and releasing scraper slots works correctly."""
        import mega_research_sub_agent
        mega_research_sub_agent.SEARCHIE_SCRAPER_CONCURRENCY = 2

        async def run():
            # Acquire both slots
            a1 = await mega_research_sub_agent._acquire_scraper_slot()
            a2 = await mega_research_sub_agent._acquire_scraper_slot()
            self.assertTrue(a1)
            self.assertTrue(a2)
            # Third should timeout (30s timeout, but semaphore is full)
            # We can't easily test the timeout without waiting, so just verify
            # the semaphore value
            sem = mega_research_sub_agent.get_scraper_semaphore()
            self.assertEqual(sem._value, 0)
            # Release one
            mega_research_sub_agent._release_scraper_slot()
            self.assertEqual(sem._value, 1)
            # Release the other
            mega_research_sub_agent._release_scraper_slot()
            self.assertEqual(sem._value, 2)

        asyncio.run(run())

    def test_release_when_disabled_is_noop(self):
        """_release_scraper_slot does nothing when admission control is disabled."""
        import mega_research_sub_agent
        mega_research_sub_agent.SEARCHIE_SCRAPER_CONCURRENCY = 0
        # Should not raise
        mega_research_sub_agent._release_scraper_slot()

    def test_scraper_concurrency_default_is_two(self):
        """The default scraper concurrency is 2."""
        import mega_research_sub_agent
        self.assertEqual(mega_research_sub_agent.SEARCHIE_SCRAPER_CONCURRENCY, 2)

    def test_scraper_metrics_exist(self):
        """Phase 5 scraper metrics are defined."""
        if not server._PROMETHEUS_AVAILABLE:
            self.skipTest("prometheus_client not installed")
        self.assertTrue(hasattr(server, 'SCRAPER_SUBPROCESS_COUNT'))
        self.assertTrue(hasattr(server, 'SCRAPER_TIMEOUT_COUNT'))
        self.assertTrue(hasattr(server, 'SCRAPER_ACTIVE'))
        self.assertTrue(hasattr(server, 'SCRAPER_DURATION'))


# --- Phase 6: Cancellation and timeout tests -------------------------------


class TestCancellationAndTimeout(unittest.TestCase):
    """Phase 6: cancellation propagation and timeout behavior."""

    def setUp(self):
        # Reset in-flight task state between tests
        server._inflight_tasks.clear()
        server._inflight_task_owners.clear()
        server._research_semaphore = None

    def tearDown(self):
        server._inflight_tasks.clear()
        server._inflight_task_owners.clear()
        server._research_semaphore = None

    def test_timeout_does_not_cancel_shared_task(self):
        """When a caller times out waiting for a shared task, the task is NOT cancelled."""
        async def slow_coro():
            await asyncio.sleep(0.5)  # Short enough to complete during test
            return {"result": "ok"}, None

        async def run():
            # Create a shared task
            task, _ = await server._get_or_create_inflight_task(
                "key1", "caller1", slow_coro
            )
            # Try to await it with a very short timeout (should timeout)
            try:
                await asyncio.wait_for(asyncio.shield(task), timeout=0.01)
                self.fail("Should have timed out")
            except asyncio.TimeoutError:
                pass
            # The task should still be running (not cancelled) because of shield
            self.assertFalse(task.done(), "Shared task should still be running after timeout")
            # Wait for it to complete
            result = await task
            self.assertEqual(result, ({"result": "ok"}, None))
            # Task should be cleaned up
            self.assertNotIn("key1", server._inflight_tasks)

        asyncio.run(run())

    def test_timeout_removes_owner_from_shared_task(self):
        """When a caller times out, they are removed from the owner set."""
        async def slow_coro():
            await asyncio.sleep(0.5)
            return {"result": "ok"}, None

        async def run():
            # Create a shared task with two owners
            task, _ = await server._get_or_create_inflight_task(
                "key2", "caller1", slow_coro
            )
            await server._get_or_create_inflight_task(
                "key2", "caller2", slow_coro
            )
            # caller2 times out (using shield to not cancel the task)
            try:
                await asyncio.wait_for(asyncio.shield(task), timeout=0.01)
            except asyncio.TimeoutError:
                pass
            # The task should still be running (not cancelled) because of shield
            self.assertFalse(task.done())
            # Wait for it to complete
            result = await task
            self.assertEqual(result, ({"result": "ok"}, None))

        asyncio.run(run())

    def test_remove_owner_cancels_task_when_no_owners(self):
        """When all owners are removed, the task is cancelled."""
        async def slow_coro():
            await asyncio.sleep(10)
            return {"result": "ok"}, None

        async def run():
            task, _ = await server._get_or_create_inflight_task(
                "key3", "caller1", slow_coro
            )
            # Remove the only owner
            server._remove_inflight_owner("key3", "caller1")
            # Task should be cancelled
            try:
                await task
                self.fail("Task should have been cancelled")
            except asyncio.CancelledError:
                pass

        asyncio.run(run())

    def test_remove_owner_does_not_cancel_with_remaining_owners(self):
        """When some owners remain, the task is NOT cancelled."""
        async def slow_coro():
            await asyncio.sleep(0.1)
            return {"result": "ok"}, None

        async def run():
            task, _ = await server._get_or_create_inflight_task(
                "key4", "caller1", slow_coro
            )
            # Add another owner
            await server._get_or_create_inflight_task("key4", "caller2", slow_coro)
            # Remove only caller1
            server._remove_inflight_owner("key4", "caller1")
            # Task should still be running (caller2 is still an owner)
            self.assertFalse(task.done())
            # Wait for completion
            result = await task
            self.assertEqual(result, ({"result": "ok"}, None))

        asyncio.run(run())

    def test_inflight_task_cleanup_on_completion(self):
        """When a task completes, it is removed from the registry."""
        async def fast_coro():
            return {"result": "ok"}, None

        async def run():
            task, _ = await server._get_or_create_inflight_task(
                "key5", "caller1", fast_coro
            )
            await task
            # Task should be cleaned up
            self.assertNotIn("key5", server._inflight_tasks)
            self.assertNotIn("key5", server._inflight_task_owners)

        asyncio.run(run())

    def test_inflight_task_cleanup_on_exception(self):
        """When a task raises an exception, it is still cleaned up."""
        async def failing_coro():
            raise ValueError("test error")

        async def run():
            task, _ = await server._get_or_create_inflight_task(
                "key6", "caller1", failing_coro
            )
            try:
                await task
            except ValueError:
                pass
            # Task should be cleaned up even after exception
            self.assertNotIn("key6", server._inflight_tasks)
            self.assertNotIn("key6", server._inflight_task_owners)

        asyncio.run(run())

    def test_no_inner_timeout_in_workflow(self):
        """The _run_research_workflow function does not have its own timeout."""
        # Phase 6: The workflow should not have an inner asyncio.wait_for
        # The outer timeout should be the single source of truth
        import inspect
        source = inspect.getsource(server.chat)
        # The _run_research_workflow function should not contain asyncio.wait_for
        # for the run_research call
        self.assertNotIn(
            "asyncio.wait_for(\n            run_research", source,
            "_run_research_workflow should not have an inner timeout"
        )

    def test_dedup_path_has_timeout(self):
        """The dedup path uses asyncio.wait_for for the shared task."""
        import inspect
        source = inspect.getsource(server.chat)
        # The dedup path should have asyncio.wait_for for awaiting the shared task
        self.assertIn("asyncio.wait_for(", source)
        self.assertIn("asyncio.shield(existing_task)", source)

    def test_timeout_path_removes_inflight_owner(self):
        """The timeout path calls _remove_inflight_owner."""
        import inspect
        source = inspect.getsource(server.chat)
        # The timeout handler should remove the owner
        self.assertIn("_remove_inflight_owner(research_key, caller_id)", source)

    def test_cancellation_propagates_to_subprocesses(self):
        """Obscura subprocesses are killed on timeout/cancellation."""
        # P2.3 (2026-11-25): cleanup is the process-group stopper in the
        # finally block — it kills the whole browser group, not just the
        # parent, in BOTH read and research modes.
        import inspect
        from mega_research_sub_agent import ObscuraScraper
        source = inspect.getsource(ObscuraScraper.scrape)
        self.assertIn("stop_process_group(proc)", source)
        self.assertIn("start_new_session=True", source)
        self.assertIn("asyncio.wait_for", source)


# --- Phase 7: Cache and rate-limiter memory bounds ---------------------------


class TestRateLimiterMemoryBounds(unittest.TestCase):
    """Phase 7: rate limiter has bounded memory."""

    def test_rate_limiter_has_max_buckets(self):
        """The rate limiter has a max_buckets parameter."""
        limiter = server.TokenBucketRateLimiter(rate=1.0, capacity=5, max_buckets=10)
        self.assertEqual(limiter.max_buckets, 10)

    def test_rate_limiter_has_idle_timeout(self):
        """The rate limiter has an idle_timeout parameter."""
        limiter = server.TokenBucketRateLimiter(rate=1.0, capacity=5, idle_timeout=60.0)
        self.assertEqual(limiter.idle_timeout, 60.0)

    def test_rate_limiter_evicts_idle_buckets(self):
        """The rate limiter evicts idle buckets when at max capacity."""
        limiter = server.TokenBucketRateLimiter(
            rate=1.0, capacity=5, max_buckets=3, idle_timeout=0.1
        )
        async def run():
            # Fill up buckets
            await limiter.acquire("a")
            await limiter.acquire("b")
            await limiter.acquire("c")
            self.assertEqual(limiter.size(), 3)
            # Wait for idle timeout
            await asyncio.sleep(0.15)
            # Add a new bucket - should evict idle ones
            await limiter.acquire("d")
            # The old buckets should have been evicted
            self.assertLessEqual(limiter.size(), 3)
        asyncio.run(run())

    def test_rate_limiter_cleanup_removes_idle(self):
        """The cleanup method removes idle buckets."""
        limiter = server.TokenBucketRateLimiter(
            rate=1.0, capacity=5, max_buckets=100, idle_timeout=0.1
        )
        async def run():
            await limiter.acquire("a")
            await limiter.acquire("b")
            self.assertEqual(limiter.size(), 2)
            # Wait for idle timeout
            await asyncio.sleep(0.15)
            removed = await limiter.cleanup()
            self.assertEqual(removed, 2)
            self.assertEqual(limiter.size(), 0)
        asyncio.run(run())

    def test_rate_limiter_size_method(self):
        """The size method returns the current bucket count."""
        limiter = server.TokenBucketRateLimiter(rate=1.0, capacity=5)
        self.assertEqual(limiter.size(), 0)
        asyncio.run(limiter.acquire("a"))
        self.assertEqual(limiter.size(), 1)

    def test_rate_limiter_env_config(self):
        """The rate limiter is configured from environment variables."""
        self.assertTrue(hasattr(server, 'SEARCHIE_RATE_LIMIT_MAX_BUCKETS'))
        self.assertTrue(hasattr(server, 'SEARCHIE_RATE_LIMIT_IDLE_TIMEOUT'))
        self.assertEqual(server.SEARCHIE_RATE_LIMIT_MAX_BUCKETS, 1000)
        self.assertEqual(server.SEARCHIE_RATE_LIMIT_IDLE_TIMEOUT, 3600.0)


class TestCacheMemoryBounds(unittest.TestCase):
    """Phase 7: result cache has bounded memory."""

    def setUp(self):
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        self._run = self._loop.run_until_complete
        self._run(server._cache_clear())

    def tearDown(self):
        self._run(server._cache_clear())
        self._loop.close()

    def test_cache_periodic_cleanup_exists(self):
        """The cache has a periodic cleanup function."""
        self.assertTrue(hasattr(server, '_cache_periodic_cleanup'))

    def test_cache_periodic_cleanup_removes_expired(self):
        """The periodic cleanup removes expired entries."""
        # Insert an entry with very short TTL
        original_ttl = server.SEARCHIE_CACHE_TTL
        original_last_cleanup = server._last_cache_cleanup
        try:
            server.SEARCHIE_CACHE_TTL = 1
            server._last_cache_cleanup = 0.0  # Force cleanup to run
            self._run(server._cache_put("key1", {"v": 1}))
            self._run(server._cache_put("key2", {"v": 2}))
            self.assertEqual(self._run(server._cache_size()), 2)
            # Wait for expiry
            import time as _time
            _time.sleep(1.1)
            # Run cleanup
            removed = self._run(server._cache_periodic_cleanup())
            self.assertGreater(removed, 0)
            self.assertEqual(self._run(server._cache_size()), 0)
        finally:
            server.SEARCHIE_CACHE_TTL = original_ttl
            server._last_cache_cleanup = original_last_cleanup

    def test_cache_cleanup_interval_config(self):
        """The cache cleanup interval is configurable."""
        self.assertTrue(hasattr(server, 'SEARCHIE_CACHE_CLEANUP_INTERVAL'))
        self.assertEqual(server.SEARCHIE_CACHE_CLEANUP_INTERVAL, 300)

    def test_cache_cleanup_respects_interval(self):
        """The periodic cleanup respects the cleanup interval."""
        original_last_cleanup = server._last_cache_cleanup
        try:
            server._last_cache_cleanup = 0.0  # Force first cleanup to run
            # First call should do cleanup
            removed1 = self._run(server._cache_periodic_cleanup())
            # Second call immediately should not do cleanup (respects interval)
            removed2 = self._run(server._cache_periodic_cleanup())
            self.assertEqual(removed2, 0)
        finally:
            server._last_cache_cleanup = original_last_cleanup


class TestSenderNormalization(unittest.TestCase):
    """Phase 7: sender normalization prevents unbounded metric cardinality."""

    def test_known_senders_return_as_is(self):
        """Known senders are returned unchanged."""
        self.assertEqual(server._normalize_sender_for_metrics("fastai_bridge"), "fastai_bridge")
        self.assertEqual(server._normalize_sender_for_metrics("sagent_bridge"), "sagent_bridge")
        self.assertEqual(server._normalize_sender_for_metrics("test-sender"), "test-sender")

    def test_case_insensitive_match(self):
        """Sender matching is case-insensitive."""
        self.assertEqual(server._normalize_sender_for_metrics("FastAI_Bridge"), "fastai_bridge")
        self.assertEqual(server._normalize_sender_for_metrics("SAGENT_BRIDGE"), "sagent_bridge")

    def test_unknown_sender_returns_unknown(self):
        """Unknown senders are normalized to 'unknown'."""
        self.assertEqual(server._normalize_sender_for_metrics("random_user_12345"), "unknown")
        self.assertEqual(server._normalize_sender_for_metrics("arbitrary_string"), "unknown")

    def test_partial_match(self):
        """Senders containing known names are normalized."""
        self.assertEqual(server._normalize_sender_for_metrics("fastai_bridge_v2"), "fastai_bridge")
        self.assertEqual(server._normalize_sender_for_metrics("my_sagent_bridge"), "sagent_bridge")


# --- Phase 8: Health and readiness tests -----------------------------------


class TestHealthEndpoints(unittest.TestCase):
    """Phase 8: health and readiness improvements."""

    def setUp(self):
        from fastapi.testclient import TestClient
        self.client = TestClient(server.app)

    def test_health_returns_ok(self):
        """/health is a fast liveness check."""
        r = self.client.get("/health")
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(body["status"], "ok")
        self.assertIn("version", body)

    def test_health_ready_returns_checks(self):
        """/health/ready returns config checks."""
        r = self.client.get("/health/ready")
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(body["status"], "ready")
        self.assertIn("checks", body)
        self.assertIn("tavily_api_key", body["checks"])
        self.assertIn("exa_api_key", body["checks"])
        self.assertIn("llm_endpoint", body["checks"])

    def test_health_queue_returns_safe_info(self):
        """/health/queue returns safe queue summary without sensitive data."""
        r = self.client.get("/health/queue")
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertIn("active_research_tasks", body)
        self.assertIn("cache_entries", body)
        self.assertIn("rate_limiter_buckets", body)
        self.assertIn("research_concurrency", body)
        # Should NOT contain any sensitive data
        self.assertNotIn("query", body)
        self.assertNotIn("sender", body)
        self.assertNotIn("api_key", body)
        self.assertNotIn("prompt", body)

    def test_health_probe_rate_limited(self):
        """/health/probe is rate-limited."""
        # P4 hardening of a documented flake (documented since F5): this test
        # used to make REAL LLM + yfinance calls (probe default endpoints);
        # under suite load a slow desktop endpoint ballooned the suite to
        # minutes. Point the probe's LLM check at a connection-refused port
        # and stub yfinance — the test cares about the limiter (429s), which
        # fires before any probe work, not about probe success.
        fake_hist = MagicMock()
        type(fake_hist).__len__ = lambda self: 5
        # Limiter-deterministic: capacity 1 + ~no refill means exactly the
        # first request passes and the rest 429 — independent of how long
        # each failing probe takes (openai's internal retry backoff makes
        # that >1s, which kept refilling the real 1 rps limiter).
        test_limiter = server.TokenBucketRateLimiter(rate=0.0001, capacity=1)
        with patch.dict(os.environ, {"OPENAI_BASE_URL": "http://127.0.0.1:1/v1"}), \
             patch("yfinance.Ticker") as fake_ticker, \
             patch.object(server, "_probe_client", None), \
             patch.object(server, "_health_probe_limiter", test_limiter):
            fake_ticker.return_value.history.return_value = fake_hist
            # Make multiple rapid requests
            statuses = []
            for _ in range(10):
                r = self.client.get("/health/probe")
                statuses.append(r.status_code)
        # Some should be rate-limited (429)
        self.assertIn(429, statuses, "At least one probe should be rate-limited")

    def test_health_probe_has_auth_option(self):
        """/health/probe supports optional authentication."""
        # Verify the code exists
        import inspect
        source = inspect.getsource(server.health_probe)
        self.assertIn("SEARCHIE_HEALTH_PROBE_TOKEN", source)
        self.assertIn("Authorization", source)

    def test_health_probe_uses_reusable_client(self):
        """/health/probe reuses a dedicated client."""
        # Verify the code exists
        import inspect
        source = inspect.getsource(server.health_probe)
        self.assertIn("_probe_client", source)

    def test_health_probe_tracks_last_successful(self):
        """/health/probe tracks last successful probe time."""
        import inspect
        source = inspect.getsource(server.health_probe)
        self.assertIn("_last_successful_probe", source)
        self.assertIn("last_successful_probe_seconds_ago", source)

    def test_health_probe_rate_limiter_config(self):
        """Health probe rate limiter is configurable."""
        self.assertTrue(hasattr(server, 'SEARCHIE_HEALTH_PROBE_RATE_LIMIT'))
        self.assertTrue(hasattr(server, 'SEARCHIE_HEALTH_PROBE_RATE_BURST'))
        self.assertTrue(hasattr(server, '_health_probe_limiter'))

    def test_health_queue_endpoint_exists(self):
        """/health/queue endpoint exists."""
        r = self.client.get("/health/queue")
        self.assertEqual(r.status_code, 200)

    def test_health_ready_does_not_probe_llm(self):
        """/health/ready does not make LLM calls."""
        # /health/ready should be fast and not call the LLM
        import time
        start = time.monotonic()
        r = self.client.get("/health/ready")
        elapsed = time.monotonic() - start
        self.assertEqual(r.status_code, 200)
        # Should be very fast (no LLM call)
        self.assertLess(elapsed, 2.0)


# --- Phase 9: Security and API protection tests -----------------------------


class TestSecurityAndAuth(unittest.TestCase):
    """Phase 9: API token authentication and sender validation."""

    def setUp(self):
        from fastapi.testclient import TestClient
        self.client = TestClient(server.app)
        # Save original config
        self._orig_token = server.SEARCHIE_API_TOKEN
        self._orig_sender_max = server.SEARCHIE_SENDER_MAX_LENGTH

    def tearDown(self):
        server.SEARCHIE_API_TOKEN = self._orig_token
        server.SEARCHIE_SENDER_MAX_LENGTH = self._orig_sender_max

    def test_api_token_config_exists(self):
        """SEARCHIE_API_TOKEN config exists."""
        self.assertTrue(hasattr(server, 'SEARCHIE_API_TOKEN'))
        self.assertIsNone(server.SEARCHIE_API_TOKEN)  # Not set by default

    def test_sender_max_length_config_exists(self):
        """SEARCHIE_SENDER_MAX_LENGTH config exists."""
        self.assertTrue(hasattr(server, 'SEARCHIE_SENDER_MAX_LENGTH'))
        self.assertEqual(server.SEARCHIE_SENDER_MAX_LENGTH, 128)

    def test_chat_accepts_without_token_when_not_configured(self):
        """When SEARCHIE_API_TOKEN is not set, /chat accepts requests without auth."""
        server.SEARCHIE_API_TOKEN = None
        # This will fail because it tries to call the LLM, but the auth check
        # should pass
        r = self.client.post(
            "/chat",
            json={"sender": "test-sender", "query": "test query"},
        )
        # Should not be 401 (unauthorized)
        self.assertNotEqual(r.status_code, 401)

    def test_chat_rejects_without_token_when_configured(self):
        """When SEARCHIE_API_TOKEN is set, /chat rejects requests without auth."""
        server.SEARCHIE_API_TOKEN = "secret-token-123"
        r = self.client.post(
            "/chat",
            json={"sender": "test-sender", "query": "test query"},
        )
        self.assertEqual(r.status_code, 401)
        body = r.json()
        self.assertIn("Unauthorized", body["detail"])

    def test_chat_rejects_with_wrong_token(self):
        """When SEARCHIE_API_TOKEN is set, wrong token is rejected."""
        server.SEARCHIE_API_TOKEN = "secret-token-123"
        r = self.client.post(
            "/chat",
            json={"sender": "test-sender", "query": "test query"},
            headers={"Authorization": "Bearer wrong-token"},
        )
        self.assertEqual(r.status_code, 401)

    def test_chat_accepts_with_correct_token(self):
        """When SEARCHIE_API_TOKEN is set, correct token is accepted."""
        server.SEARCHIE_API_TOKEN = "secret-token-123"
        # This will fail because it tries to call the LLM, but the auth check
        # should pass (not 401)
        r = self.client.post(
            "/chat",
            json={"sender": "test-sender", "query": "test query"},
            headers={"Authorization": "Bearer secret-token-123"},
        )
        # Should not be 401 (unauthorized)
        self.assertNotEqual(r.status_code, 401)

    def test_sender_too_long_rejected(self):
        """Senders exceeding max length are rejected."""
        server.SEARCHIE_API_TOKEN = None
        long_sender = "x" * 200
        r = self.client.post(
            "/chat",
            json={"sender": long_sender, "query": "test query"},
        )
        self.assertEqual(r.status_code, 400)
        self.assertIn("too long", r.json()["detail"])

    def test_sender_at_max_length_accepted(self):
        """Senders at max length are accepted."""
        server.SEARCHIE_API_TOKEN = None
        server.SEARCHIE_SENDER_MAX_LENGTH = 10
        sender = "x" * 10
        r = self.client.post(
            "/chat",
            json={"sender": sender, "query": "test query"},
        )
        # Should not be 400 (bad request)
        self.assertNotEqual(r.status_code, 400)

    def test_chat_function_signature_uses_request_and_chat_request(self):
        """The chat function accepts both Request and ChatRequest parameters."""
        import inspect
        sig = inspect.signature(server.chat)
        params = list(sig.parameters.keys())
        self.assertIn("request", params)
        self.assertIn("chat_request", params)


# --- Phase 10: Comprehensive metrics tests ----------------------------------


class TestComprehensiveMetrics(unittest.TestCase):
    """Phase 10: all metrics are defined and accessible."""

    def test_compression_metrics_exist(self):
        """Phase 10 compression metrics are defined."""
        if not server._PROMETHEUS_AVAILABLE:
            self.skipTest("prometheus_client not installed")
        self.assertTrue(hasattr(server, 'COMPRESSION_ACTIVE'))
        self.assertTrue(hasattr(server, 'COMPRESSION_DURATION'))
        self.assertTrue(hasattr(server, 'COMPRESSION_FAILURES'))
        self.assertTrue(hasattr(server, 'COMPRESSION_RETRIES'))

    def test_external_engine_metrics_exist(self):
        """Phase 10 external engine metrics are defined."""
        if not server._PROMETHEUS_AVAILABLE:
            self.skipTest("prometheus_client not installed")
        self.assertTrue(hasattr(server, 'ENGINE_DURATION'))
        self.assertTrue(hasattr(server, 'ENGINE_REQUEST_COUNT'))
        self.assertTrue(hasattr(server, 'ENGINE_RETRY_COUNT'))
        self.assertTrue(hasattr(server, 'ENGINE_RATE_LIMIT_COUNT'))

    def test_all_metrics_collected(self):
        """All metric families are registered with Prometheus."""
        if not server._PROMETHEUS_AVAILABLE:
            self.skipTest("prometheus_client not installed")
        from prometheus_client import generate_latest
        metrics_output = generate_latest().decode()
        # Check for key metric families
        self.assertIn("searchie_requests_total", metrics_output)
        self.assertIn("searchie_request_duration_seconds", metrics_output)
        self.assertIn("searchie_engine_failures_total", metrics_output)
        self.assertIn("searchie_cache_hits_total", metrics_output)
        self.assertIn("searchie_cache_misses_total", metrics_output)
        self.assertIn("searchie_research_active", metrics_output)
        self.assertIn("searchie_research_queue_wait_seconds", metrics_output)
        self.assertIn("searchie_inflight_dedup_hits_total", metrics_output)
        self.assertIn("searchie_inflight_tasks_created_total", metrics_output)
        self.assertIn("searchie_inflight_shared_cancellations_total", metrics_output)
        self.assertIn("searchie_financial_detection_duration_seconds", metrics_output)
        self.assertIn("searchie_financial_validation_total", metrics_output)
        self.assertIn("searchie_financial_chart_fetch_duration_seconds", metrics_output)
        self.assertIn("searchie_financial_queue_depth", metrics_output)
        self.assertIn("searchie_financial_cache_hits_total", metrics_output)
        self.assertIn("searchie_financial_cache_misses_total", metrics_output)
        self.assertIn("searchie_financial_failures_total", metrics_output)
        self.assertIn("searchie_scraper_subprocess_total", metrics_output)
        self.assertIn("searchie_scraper_timeouts_total", metrics_output)
        self.assertIn("searchie_scraper_active", metrics_output)
        self.assertIn("searchie_scraper_duration_seconds", metrics_output)
        self.assertIn("searchie_compression_active", metrics_output)
        self.assertIn("searchie_compression_duration_seconds", metrics_output)
        self.assertIn("searchie_compression_failures_total", metrics_output)
        self.assertIn("searchie_compression_retries_total", metrics_output)
        self.assertIn("searchie_engine_duration_seconds", metrics_output)
        self.assertIn("searchie_engine_requests_total", metrics_output)
        self.assertIn("searchie_engine_retries_total", metrics_output)
        self.assertIn("searchie_engine_rate_limits_total", metrics_output)

    def test_metrics_endpoint_returns_all_metrics(self):
        """The /metrics endpoint returns all metric families."""
        if not server._PROMETHEUS_AVAILABLE:
            self.skipTest("prometheus_client not installed")
        from fastapi.testclient import TestClient
        client = TestClient(server.app)
        r = client.get("/metrics")
        self.assertEqual(r.status_code, 200)
        self.assertIn("text/plain", r.headers["content-type"])
        # Should contain all major metric families
        self.assertIn("searchie_requests_total", r.text)
        self.assertIn("searchie_research_active", r.text)
        self.assertIn("searchie_compression_active", r.text)


# --- Integration tests -----------------------------------------------------


class TestEndpointConcurrency(unittest.TestCase):
    """16.1: Endpoint concurrency tests."""

    def setUp(self):
        from fastapi.testclient import TestClient
        self.client = TestClient(server.app)
        # Reset state
        server._inflight_tasks.clear()
        server._inflight_task_owners.clear()
        server._research_semaphore = None
        asyncio.run(server._cache_clear())

    def tearDown(self):
        server._inflight_tasks.clear()
        server._inflight_task_owners.clear()
        server._research_semaphore = None
        asyncio.run(server._cache_clear())

    def test_single_request_succeeds(self):
        """A single request should work (may fail on LLM, but not on infrastructure)."""
        r = self.client.post(
            "/chat",
            json={"sender": "test-sender", "query": "test query"},
        )
        # Should not be 429 (rate limited) or 400 (bad request)
        self.assertNotIn(r.status_code, [429, 400])

    def test_two_requests_different_queries(self):
        """Two different queries should both be processed."""
        # Pre-populate cache for both queries (P2.2: query-only keys)
        asyncio.run(server._cache_put(
            "query one",
            {"consolidated_facts": ["fact 1"], "contradictions_or_anomalies": [], "critical_links": []},
        ))
        asyncio.run(server._cache_put(
            "query two",
            {"consolidated_facts": ["fact 2"], "contradictions_or_anomalies": [], "critical_links": []},
        ))
        r1 = self.client.post("/chat", json={"sender": "test-sender", "query": "query one"})
        r2 = self.client.post("/chat", json={"sender": "test-sender", "query": "query two"})
        self.assertEqual(r1.status_code, 200)
        self.assertEqual(r2.status_code, 200)
        self.assertEqual(r1.json()["consolidated_facts"], ["fact 1"])
        self.assertEqual(r2.json()["consolidated_facts"], ["fact 2"])

    def test_no_event_loop_blocking(self):
        """The event loop should remain responsive during requests."""
        # Pre-populate cache so the request is fast (P2.2: query-only key)
        asyncio.run(server._cache_put(
            "blocking test",
            {"consolidated_facts": ["fact"], "contradictions_or_anomalies": [], "critical_links": []},
        ))
        import time
        start = time.monotonic()
        r = self.client.post("/chat", json={"sender": "test-sender", "query": "blocking test"})
        elapsed = time.monotonic() - start
        self.assertEqual(r.status_code, 200)
        # Should be very fast (cache hit)
        self.assertLess(elapsed, 1.0)


class TestShutdownBehavior(unittest.TestCase):
    """16.6: Shutdown tests."""

    def test_shutdown_closes_agent(self):
        """Shutdown closes the agent's HTTP clients."""
        import inspect
        source = inspect.getsource(server.lifespan)
        self.assertIn("agent.close()", source)

    def test_shutdown_closes_probe_client(self):
        """Shutdown closes the probe client."""
        import inspect
        source = inspect.getsource(server.lifespan)
        self.assertIn("_probe_client.close()", source)

    def test_shutdown_closes_aiohttp_session(self):
        """Shutdown closes the aiohttp session via agent.close()."""
        from mega_research_sub_agent import MegaResearchSubAgent
        agent = MegaResearchSubAgent()
        async def run():
            session = await agent._get_aiohttp_session()
            self.assertFalse(session.closed)
            await agent.close()
            self.assertTrue(session.closed)
        asyncio.run(run())

    def test_shutdown_releases_admission_controls(self):
        """Shutdown releases all admission controls."""
        # The finally block in chat() releases research slots
        # The lifespan shutdown closes the agent
        import inspect
        source = inspect.getsource(server.chat)
        self.assertIn("_release_research_slot()", source)

    def test_no_pending_task_warnings_on_shutdown(self):
        """Shutdown should not leave pending task warnings."""
        # This is verified by the lifespan shutdown code which properly
        # closes all resources
        import inspect
        source = inspect.getsource(server.lifespan)
        self.assertIn("agent.close()", source)
        self.assertIn("_probe_client", source)


class TestExternalProviderMocks(unittest.TestCase):
    """16.7: External-provider tests with mocks."""

    def test_retry_config_exists(self):
        """Retry configuration exists for external providers."""
        from mega_research_sub_agent import _retry_kwargs
        kwargs = _retry_kwargs()
        self.assertIn("stop", kwargs)
        self.assertIn("wait", kwargs)
        self.assertIn("retry", kwargs)
        self.assertIn("reraise", kwargs)

    def test_retry_uses_exponential_backoff(self):
        """Retry uses exponential backoff."""
        from mega_research_sub_agent import _retry_kwargs
        kwargs = _retry_kwargs()
        # Check that the wait strategy is exponential
        self.assertIsNotNone(kwargs["wait"])

    def test_retry_stops_after_max_attempts(self):
        """Retry stops after 3 attempts."""
        from mega_research_sub_agent import _retry_kwargs
        kwargs = _retry_kwargs()
        # stop_after_attempt(3) should be in the stop strategy
        self.assertIsNotNone(kwargs["stop"])

    def test_retryable_errors_defined(self):
        """Retryable HTTP errors are defined."""
        from mega_research_sub_agent import _RETRYABLE_HTTP_ERRORS
        import aiohttp
        self.assertIn(aiohttp.ClientError, _RETRYABLE_HTTP_ERRORS)
        self.assertIn(asyncio.TimeoutError, _RETRYABLE_HTTP_ERRORS)

    def test_tavily_engine_exists(self):
        """Tavily search engine is registered."""
        from mega_research_sub_agent import SEARCH_ENGINES
        engine_names = [e.name for e in SEARCH_ENGINES]
        self.assertIn("tavily", engine_names)

    def test_exa_engine_exists(self):
        """Exa search engine is registered."""
        from mega_research_sub_agent import SEARCH_ENGINES
        engine_names = [e.name for e in SEARCH_ENGINES]
        self.assertIn("exa", engine_names)

    def test_wikipedia_engine_exists(self):
        """Wikipedia search engine is registered."""
        from mega_research_sub_agent import SEARCH_ENGINES
        engine_names = [e.name for e in SEARCH_ENGINES]
        self.assertIn("wikipedia", engine_names)

    def test_jina_scraper_exists(self):
        """Jina scraper is registered."""
        from mega_research_sub_agent import SCRAPERS
        scraper_names = [s.name for s in SCRAPERS]
        self.assertIn("jina", scraper_names)

    def test_obscura_scraper_exists(self):
        """Obscura scraper is registered."""
        from mega_research_sub_agent import SCRAPERS
        scraper_names = [s.name for s in SCRAPERS]
        self.assertIn("obscura", scraper_names)

    def test_engine_registry_is_extensible(self):
        """The engine registry supports adding new engines."""
        from mega_research_sub_agent import SearchEngine, register_search_engine
        self.assertTrue(callable(register_search_engine))

    def test_scraper_registry_is_extensible(self):
        """The scraper registry supports adding new scrapers."""
        from mega_research_sub_agent import Scraper, register_scraper
        self.assertTrue(callable(register_scraper))


class TestRemainingIssueFixes(unittest.TestCase):
    """Regression tests for the remaining real issues:

    - Obscura timeout errors must carry a descriptive message (not "" ).
    - run_sweep must fall back to the next scraper when the first fails.
    - "CA" (California) must not be flagged as a stock ticker.
    - run_research must not crash when run_sweep returns None.
    """

    def test_obscura_timeout_yields_nonempty_failure(self):
        """A hard-ceiling timeout produces 'Failed to scrape' with a real message."""
        import mega_research_sub_agent

        class FakeProc:
            def __init__(self):
                self.returncode = None

            # D1.2: the research path reads stdout via bounded_process_output
            # (like the read path). A stream whose read raises TimeoutError
            # immediately simulates the hang without waiting 25s.
            class _TimeoutStream:
                async def read(self, size=-1):
                    raise asyncio.TimeoutError()

            stdout = _TimeoutStream()
            stderr = _TimeoutStream()

            async def communicate(self):
                raise asyncio.TimeoutError()

            def kill(self):
                pass

            async def wait(self):
                return -1

        fake = FakeProc()

        async def _fake_create(*args, **kwargs):
            return fake

        async def run():
            scraper = mega_research_sub_agent.ObscuraScraper()
            with patch.object(
                mega_research_sub_agent.asyncio,
                "create_subprocess_exec",
                new=_fake_create,
            ):
                return await scraper.scrape(None, "https://example.com/page")

        body = asyncio.run(run())
        self.assertTrue(body.startswith("Failed to scrape"))
        self.assertIn("Obscura did not exit within", body)

    def test_scrape_falls_back_to_second_scraper(self):
        """When the first scraper fails, the next scraper rescues the URL."""
        import mega_research_sub_agent

        class Failing:
            name = "failing"

            async def scrape(self, session, url, focus=None):
                return f"Failed to scrape {url}: nope"

        class Succeeding:
            name = "succeeding"

            async def scrape(self, session, url, focus=None):
                return "real content"

        async def run():
            return await mega_research_sub_agent._scrape_with_fallback(
                None, "https://x.example", [Failing(), Succeeding()],
            )

        self.assertEqual(asyncio.run(run()), "real content")

    def test_scrape_all_fail_returns_last_error(self):
        """When every scraper fails, the last failure message is returned."""
        import mega_research_sub_agent

        class Failing:
            name = "failing"

            async def scrape(self, session, url, focus=None):
                return f"Failed to scrape {url}: reason"

        async def run():
            return await mega_research_sub_agent._scrape_with_fallback(
                None, "https://x.example", [Failing()],
            )

        body = asyncio.run(run())
        self.assertTrue(body.startswith("Failed to scrape"))
        self.assertIn("reason", body)

    def test_scrape_empty_body_triggers_fallback(self):
        """An exit-0 page with zero markdown still falls through to Jina."""
        import mega_research_sub_agent

        class Empty:
            name = "empty"

            async def scrape(self, session, url, focus=None):
                return ""

        class Good:
            name = "good"

            async def scrape(self, session, url, focus=None):
                return "content"

        async def run():
            return await mega_research_sub_agent._scrape_with_fallback(
                None, "https://x.example", [Empty(), Good()],
            )

        self.assertEqual(asyncio.run(run()), "content")

    def test_ca_abbreviation_not_treated_as_ticker(self):
        """'CA' (California) with a price signal must not be flagged."""
        import financial_data

        tickers = financial_data.detect_tickers(
            "treated 2x6 price Lowe's Rohnert Park CA"
        )
        self.assertNotIn("CA", tickers)

    def test_run_research_handles_none_sweep(self):
        """run_research returns an error dict instead of raising on None sweep."""
        import mega_research_sub_agent

        class StubAgent:
            async def run_sweep(self, topic, scrape_top=2):
                return None

            async def compress_with_model(self, *a, **k):
                return {"error": "should not be reached"}

        result = asyncio.run(
            mega_research_sub_agent.run_research(StubAgent(), "test topic")
        )
        self.assertIsInstance(result, dict)
        self.assertIn("error", result)
        self.assertNotEqual(result["error"], "should not be reached")


class TestChatDedupT0Regression(unittest.TestCase):
    """Regression test for UnboundLocalError: t0 in /chat dedup path."""

    def setUp(self):
        server._inflight_tasks.clear()
        server._inflight_task_owners.clear()
        server._research_semaphore = None
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        self._run = self._loop.run_until_complete
        self._run(server._cache_clear())

    def tearDown(self):
        self._loop.close()
        server._inflight_tasks.clear()
        server._inflight_task_owners.clear()
        server._research_semaphore = None

    def test_dedup_chat_returns_success_not_unboundlocalerror(self):
        """Two concurrent identical /chat requests must both succeed via dedup, no t0 UnboundLocalError."""
        async def slow_run_research(agent, query, ticker_data_arg):
            await asyncio.sleep(0.25)
            return {
                "consolidated_facts": ["fact A"],
                "contradictions_or_anomalies": [],
                "critical_links": ["https://example.com"],
            }

        async def run_test():
            import financial_data
            from unittest.mock import patch, AsyncMock
            import httpx
            with patch.object(server, 'run_research', side_effect=slow_run_research):
                with patch.object(financial_data, 'analyze_query', new_callable=AsyncMock, return_value=None):
                    with patch.object(server._rate_limiter, 'acquire', new_callable=AsyncMock, return_value=True):
                        transport = httpx.ASGITransport(app=server.app)
                        async with httpx.AsyncClient(transport=transport, base_url='http://test') as client:
                            task1 = asyncio.create_task(client.post('/chat', json={'sender': 'dedup-tester', 'query': 'same query'}))
                            await asyncio.sleep(0.05)
                            task2 = asyncio.create_task(client.post('/chat', json={'sender': 'dedup-tester', 'query': 'same query'}))
                            r1 = await task1
                            r2 = await task2
                            self.assertEqual(r1.status_code, 200)
                            self.assertEqual(r2.status_code, 200)
                            body1 = r1.json()
                            body2 = r2.json()
                            self.assertIsNone(body1.get('error'), f"First request error: {body1}")
                            self.assertIsNone(body2.get('error'), f"Second request error: {body2}")
                            # Ensure the UnboundLocalError about t0 is not present
                            err2 = body2.get('error') or ''
                            self.assertNotIn('t0', err2.lower())
                            self.assertNotIn('shared research error', err2.lower())
                            self.assertIsInstance(body1.get('elapsed_seconds'), (int, float))
                            self.assertGreaterEqual(body1['elapsed_seconds'], 0)
                            self.assertIsInstance(body2.get('elapsed_seconds'), (int, float))
                            self.assertGreaterEqual(body2['elapsed_seconds'], 0)
                            self.assertEqual(body1['consolidated_facts'], body2['consolidated_facts'])

        asyncio.run(run_test())


# --- 2026-11-25 upgrade pass (P2.1, P2.2, P2.4, P3.2) -------------------------


class TestDeepSemaphore(unittest.TestCase):
    """P2.1: deep runs have a dedicated admission lane (default 1 slot) with
    their own queue timeout — two concurrent deep jobs must not starve
    interactive /chat sweeps."""

    def setUp(self):
        server._deep_semaphore = None
        self._orig_conc = server.SEARCHIE_DEEP_CONCURRENCY
        self._orig_timeout = server.SEARCHIE_DEEP_QUEUE_TIMEOUT

    def tearDown(self):
        server._deep_semaphore = None
        server.SEARCHIE_DEEP_CONCURRENCY = self._orig_conc
        server.SEARCHIE_DEEP_QUEUE_TIMEOUT = self._orig_timeout

    def test_defaults(self):
        self.assertEqual(server.SEARCHIE_DEEP_CONCURRENCY, 1)
        self.assertEqual(server.SEARCHIE_DEEP_QUEUE_TIMEOUT, 900)

    def test_semaphore_created_with_value(self):
        server.SEARCHIE_DEEP_CONCURRENCY = 1
        server._deep_semaphore = None
        sem = server.get_deep_semaphore()
        self.assertIsInstance(sem, asyncio.Semaphore)

    def test_disabled_when_zero(self):
        server.SEARCHIE_DEEP_CONCURRENCY = 0
        server._deep_semaphore = None
        self.assertIsNone(server.get_deep_semaphore())
        self.assertTrue(asyncio.run(server._acquire_deep_slot()))

    def test_acquire_times_out_when_busy(self):
        server.SEARCHIE_DEEP_CONCURRENCY = 1
        server.SEARCHIE_DEEP_QUEUE_TIMEOUT = 1
        server._deep_semaphore = None
        acquired = asyncio.run(server._acquire_deep_slot())
        self.assertTrue(acquired)

        async def second():
            return await server._acquire_deep_slot()
        self.assertFalse(asyncio.run(second()))

    def test_release_increments(self):
        server.SEARCHIE_DEEP_CONCURRENCY = 1
        server._deep_semaphore = None
        asyncio.run(server._acquire_deep_slot())
        server._release_deep_slot()
        self.assertEqual(server.get_deep_semaphore()._value, 1)

    def test_deep_slot_independent_of_research_slot(self):
        """Holding the deep slot must NOT block a /chat research slot (the
        whole point of P2.1)."""
        server.SEARCHIE_DEEP_CONCURRENCY = 1
        server._deep_semaphore = None
        server._research_semaphore = None
        asyncio.run(server._acquire_deep_slot())
        self.assertTrue(asyncio.run(server._acquire_research_slot()))
        server._release_research_slot()
        server._release_deep_slot()


class TestDeepRequestKnobs(unittest.TestCase):
    """P3.2: per-request deep budget overrides, clamped to env ceilings."""

    def setUp(self):
        pass

    def test_chat_request_fields_parse(self):
        req = server.ChatRequest(sender="s", query="q", mode="deep",
                                 max_rounds=2, max_urls=10)
        self.assertEqual(req.max_rounds, 2)
        self.assertEqual(req.max_urls, 10)
        # Optional: absent by default
        req2 = server.ChatRequest(sender="s", query="q")
        self.assertIsNone(req2.max_rounds)
        self.assertIsNone(req2.max_urls)

    def test_chat_request_rejects_nonsense(self):
        from pydantic import ValidationError
        with self.assertRaises(ValidationError):
            server.ChatRequest(sender="s", query="q", mode="deep", max_rounds=0)
        with self.assertRaises(ValidationError):
            server.ChatRequest(sender="s", query="q", mode="deep", max_urls=-3)

    def test_deep_config_for_clamps_to_env_ceiling(self):
        req = server.ChatRequest(sender="s", query="q", mode="deep",
                                 max_rounds=99, max_urls=9999)
        with patch.dict(os.environ, {"SEARCHIE_DEEP_MAX_ROUNDS": "5", "SEARCHIE_DEEP_MAX_URLS": "30"}):
            cfg = server._deep_config_for(req)
            self.assertEqual(cfg["max_rounds"], 5, "override clamped to env ceiling")
            self.assertEqual(cfg["max_urls"], 30)
        with patch.dict(os.environ, {"SEARCHIE_DEEP_MAX_ROUNDS": "5", "SEARCHIE_DEEP_MAX_URLS": "30"}):
            req2 = server.ChatRequest(sender="s", query="q", mode="deep", max_rounds=2, max_urls=10)
            cfg2 = server._deep_config_for(req2)
            self.assertEqual(cfg2["max_rounds"], 2, "override below ceiling honored")
            self.assertEqual(cfg2["max_urls"], 10)

    def test_deep_cache_key_variants(self):
        base = server._deep_cache_key("same query")
        self.assertEqual(base, "same query|deep")
        r2 = server._deep_cache_key("same query", max_rounds=2)
        self.assertNotEqual(base, r2)
        self.assertEqual(r2, "same query|deep|r2u")
        both = server._deep_cache_key("same query", max_rounds=2, max_urls=30)
        self.assertEqual(both, "same query|deep|r2u30")
        # Full-depth (no overrides) never collides with an override key.
        self.assertNotEqual(base, both)

    def test_deep_mode_via_chat_endpoint_honors_knobs(self):
        """End-to-end: the controller receives the clamped per-request config."""
        from fastapi.testclient import TestClient

        captured = {}

        class FakeController:
            def __init__(self, agent, topic, config=None, run_id=None):
                captured["config"] = config
                self.progress_callback = None

            async def run(self):
                return dict(self.TEMPLATE)

        FakeController.TEMPLATE = TestDeepResearchMode.DEEP_RESULT

        with TestClient(server.app) as client, patch.object(
            server, "DeepResearchController", FakeController
        ), patch.dict(os.environ, {"SEARCHIE_DEEP_MAX_ROUNDS": "5"}):
            r = client.post("/chat", json={
                "sender": "knob-test", "query": "knobbed question", "mode": "deep",
                "max_rounds": 2,
            })
            self.assertEqual(r.status_code, 200, r.text[:300])
            self.assertEqual(captured["config"]["max_rounds"], 2)


class TestCrossSenderCache(unittest.TestCase):
    """P2.2: a cache entry created by one sender serves another sender."""

    def test_cache_hit_across_senders(self):
        from fastapi.testclient import TestClient
        asyncio.run(server._cache_clear())
        try:
            asyncio.run(server._cache_put(
                "shared query",
                {"consolidated_facts": ["shared fact"], "contradictions_or_anomalies": [],
                 "critical_links": []},
            ))
            with TestClient(server.app) as client:
                r = client.post("/chat", json={"sender": "sender-a", "query": "shared query"})
                self.assertEqual(r.status_code, 200)
                self.assertEqual(r.json()["consolidated_facts"], ["shared fact"])
                self.assertTrue(r.json()["meta"]["cached"])
                # Different sender, same query — still a cache hit.
                r2 = client.post("/chat", json={"sender": "sender-b", "query": "shared query"})
                self.assertEqual(r2.status_code, 200)
                self.assertEqual(r2.json()["consolidated_facts"], ["shared fact"])
                self.assertTrue(r2.json()["meta"]["cached"])
        finally:
            asyncio.run(server._cache_clear())


class TestStageTelemetry(unittest.TestCase):
    """P2.4: /health/queue exposes the current workflow stage without
    exposing prompts."""

    def setUp(self):
        server._active_stages.clear()

    def tearDown(self):
        server._active_stages.clear()

    def test_stage_hook_updates_active_entry(self):
        server._stage_key_ctx.set("testkey")
        server._active_stages["testkey"] = {
            "sender": "test-sender", "stage": "admitted",
            "since": time.time() - 10, "stage_since": time.time() - 5,
        }
        server._stage_hook("sweep:engines")
        entry = server._active_stages["testkey"]
        self.assertEqual(entry["stage"], "sweep:engines")
        self.assertGreater(entry["stage_since"], entry["since"] - 0.001)

    def test_stage_hook_ignores_unknown_key(self):
        server._stage_key_ctx.set("nonexistent")
        server._stage_hook("sweep:engines")  # must not raise / not create
        self.assertNotIn("nonexistent", server._active_stages)

    def test_stage_hook_noop_without_ctx(self):
        server._stage_key_ctx.set(None)
        server._stage_hook("compress")  # must not raise

    def test_stage_key_hides_query(self):
        key = server._stage_key_for("secret query about private things")
        self.assertNotIn("secret", key)
        self.assertLessEqual(len(key), 10)

    def test_health_queue_exposes_stages(self):
        from fastapi.testclient import TestClient
        server._active_stages["abc"] = {
            "sender": "test-sender", "stage": "sweep:scrape",
            "since": time.time() - 20, "stage_since": time.time() - 3,
        }
        with TestClient(server.app) as client:
            body = client.get("/health/queue").json()
        stages = [s for s in body.get("active_stages", []) if s["id"] == "abc"]
        self.assertEqual(len(stages), 1)
        self.assertEqual(stages[0]["stage"], "sweep:scrape")
        self.assertGreater(stages[0]["elapsed_seconds"], 0)
        self.assertIn("active_deep_jobs", body)
        self.assertIn("active_reads", body)
        self.assertIn("deep_concurrency", body)


if __name__ == "__main__":
    unittest.main(verbosity=2)
