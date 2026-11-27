"""
Unit tests for mega_research_sub_agent.py: retry policy, async LLM migration,
and graceful engine skipping. No live HTTP calls are made — we mock aiohttp
and the OpenAI client.

Run from the searchie root:

    .venv/bin/python tests/test_mega_research_sub_agent.py
"""

import asyncio
import inspect
import os
import sys
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp

# Make the parent searchie dir importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import _bootstrap_env  # noqa: E402,F401  (required LLM env for public-tree runs)

import mega_research_sub_agent as m  # noqa: E402


class TestEnvVarConfig(unittest.TestCase):
    """A2 follow-up: verify env-var loading."""

    @staticmethod
    def _reload_without_env():
        """Reload the module with the house .env suppressed AND the env vars
        cleared: with required-config (2026-11-26) this must RAISE — no code
        fallbacks remain. dotenv loads ~/searchie/.env at import (config
        home), so a plain import sees production values (e.g.
        SEARCHIE_MODEL=bonsai2-27b) instead of test stand-ins.
        """
        import importlib
        saved = {k: os.environ.pop(k, None)
                 for k in ("SEARCHIE_MODEL", "OPENAI_BASE_URL", "OPENAI_API_KEY")}
        try:
            with patch("dotenv.load_dotenv", lambda *a, **k: False):
                importlib.reload(m)
        finally:
            for k, v in saved.items():
                if v is not None:
                    os.environ[k] = v

    @staticmethod
    def _reload_missing(var: str):
        """Reload with ONLY `var` cleared (bootstrap stand-ins keep the other
        two present, dotenv suppressed) — asserts that exact var is required."""
        import importlib
        saved = os.environ.pop(var, None)
        try:
            with patch("dotenv.load_dotenv", lambda *a, **k: False):
                importlib.reload(m)
        finally:
            if saved is not None:
                os.environ[var] = saved

    @classmethod
    def tearDownClass(cls):
        # Restore the module to its dotenv-loaded state for later tests.
        import importlib
        importlib.reload(m)

    def test_missing_model_raises(self):
        with self.assertRaises(RuntimeError) as ctx:
            self._reload_missing("SEARCHIE_MODEL")
        self.assertIn("SEARCHIE_MODEL", str(ctx.exception))

    def test_missing_base_url_raises(self):
        with self.assertRaises(RuntimeError) as ctx:
            self._reload_missing("OPENAI_BASE_URL")
        self.assertIn("OPENAI_BASE_URL", str(ctx.exception))

    def test_missing_api_key_raises(self):
        with self.assertRaises(RuntimeError) as ctx:
            self._reload_missing("OPENAI_API_KEY")
        self.assertIn("OPENAI_API_KEY", str(ctx.exception))

    def test_all_three_missing_raises(self):
        with self.assertRaises(RuntimeError):
            self._reload_without_env()

    def test_tavily_key_mirrors_env(self):
        # The key binding reads os.environ at import, after .env is loaded by
        # python-dotenv. Assert the binding (not emptiness) so this test
        # passes both with and without a .env file present.
        self.assertEqual(m.TAVILY_KEY, os.environ.get("TAVILY_API_KEY", ""))

    def test_exa_key_mirrors_env(self):
        self.assertEqual(m.EXA_KEY, os.environ.get("EXA_API_KEY", ""))


class TestAgentInit(unittest.TestCase):
    """B6: AsyncOpenAI migration."""

    def test_uses_async_openai_client(self):
        from openai import AsyncOpenAI
        agent = m.MegaResearchSubAgent()
        self.assertIsInstance(agent.openai_client, AsyncOpenAI)

    def test_compress_with_model_is_async(self):
        agent = m.MegaResearchSubAgent()
        self.assertTrue(inspect.iscoroutinefunction(agent.compress_with_model))


class TestEngineSkipping(unittest.TestCase):
    """Engines skip cleanly with empty keys (A2 follow-up)."""

    def _run(self, coro):
        return asyncio.new_event_loop().run_until_complete(coro)

    def test_tavily_skipped_without_key(self):
        # F2: with the registry, disabled engines are simply not invoked.
        # Verify TavilyEngine reports enabled=False when TAVILY_KEY is empty.
        from mega_research_sub_agent import TavilyEngine
        engine = TavilyEngine()
        with patch.object(m, "TAVILY_KEY", ""):
            self.assertFalse(engine.enabled)

    def test_exa_skipped_without_key(self):
        from mega_research_sub_agent import ExaEngine
        engine = ExaEngine()
        with patch.object(m, "EXA_KEY", ""):
            self.assertFalse(engine.enabled)


class TestJinaTimeout(unittest.TestCase):
    """B3: Jina timeout should be 20s, not 15s."""

    def test_jina_timeout_is_20_seconds(self):
        # We can't easily intercept the aiohttp timeout kwarg, so we inspect
        # the source. The JinaScraper.scrape() inner _do_scrape uses timeout=20.
        import inspect
        from mega_research_sub_agent import JinaScraper
        source = inspect.getsource(JinaScraper.scrape)
        self.assertIn("timeout=20", source)
        self.assertNotIn("timeout=15", source)


class TestRetryPolicy(unittest.TestCase):
    """B1: tenacity retry policy is wired up to Tavily/Exa/Jina."""

    def test_retry_policy_kwargs(self):
        from tenacity import (
            stop_after_attempt,
            wait_exponential,
            retry_if_exception_type,
        )
        kwargs = m._retry_kwargs()
        self.assertIsInstance(kwargs["stop"], stop_after_attempt)
        self.assertIsInstance(kwargs["wait"], wait_exponential)
        self.assertIsInstance(kwargs["retry"], retry_if_exception_type)
        self.assertTrue(kwargs["reraise"])

    def test_retryable_errors_include_client_error_and_timeout(self):
        import aiohttp
        self.assertIn(aiohttp.ClientError, m._RETRYABLE_HTTP_ERRORS)
        self.assertIn(asyncio.TimeoutError, m._RETRYABLE_HTTP_ERRORS)


class TestRetryBehavior(unittest.TestCase):
    """B1: end-to-end retry on transient failures using a fake aiohttp session."""

    def _run(self, coro):
        return asyncio.new_event_loop().run_until_complete(coro)

    def test_tavily_retries_on_503_then_succeeds(self):
        # Build a fake response object that simulates a 503
        fake_resp_503 = MagicMock()
        fake_resp_503.status = 503
        fake_resp_503.raise_for_status.side_effect = aiohttp.ClientResponseError(
            request_info=MagicMock(), history=(), status=503, message="Service Unavailable"
        )

        # ...then a 200
        fake_resp_200 = MagicMock()
        fake_resp_200.status = 200
        fake_resp_200.raise_for_status.return_value = None
        fake_resp_200.json = AsyncMock(return_value={
            "results": [{"url": "https://example.com/a"}, {"url": "https://example.com/b"}]
        })

        # Fake session that returns the 503 once, then 200
        # NOTE: session.post() is a regular function (not async) that returns
        # an async context manager. The 'async with' then awaits __aenter__.
        call_count = {"n": 0}
        def fake_post(*args, **kwargs):
            call_count["n"] += 1
            if call_count["n"] == 1:
                resp = fake_resp_503
            else:
                resp = fake_resp_200
            return _AsyncContextManager(resp)

        fake_session = MagicMock()
        fake_session.post = fake_post

        async def go():
            # F2: instantiate the engine directly and call .search()
            from mega_research_sub_agent import TavilyEngine
            with patch.object(m, "TAVILY_KEY", "fake-key"):
                engine = TavilyEngine()
                return await engine.search(fake_session, "test")

        result = self._run(go())
        self.assertEqual(call_count["n"], 2, "should have retried once after 503")
        self.assertEqual(result.urls, ["https://example.com/a", "https://example.com/b"])
        self.assertEqual(result.status, "ok")

    def test_tavily_gives_up_after_max_retries(self):
        # Always-503 fake response
        fake_resp = MagicMock()
        fake_resp.status = 503
        fake_resp.raise_for_status.side_effect = aiohttp.ClientResponseError(
            request_info=MagicMock(), history=(), status=503, message="Service Unavailable"
        )

        def fake_post(*args, **kwargs):
            return _AsyncContextManager(fake_resp)

        fake_session = MagicMock()
        fake_session.post = fake_post

        async def go():
            from mega_research_sub_agent import TavilyEngine
            with patch.object(m, "TAVILY_KEY", "fake-key"):
                engine = TavilyEngine()
                return await engine.search(fake_session, "test")

        result = self._run(go())
        # After 3 attempts, the outer except should kick in and return the fallback
        self.assertEqual(result.status, "failed")
        self.assertEqual(result.urls, [])
        self.assertIn("failed", result.raw_text.lower())


class _AsyncContextManager:
    """Tiny helper: makes a MagicMock usable as `async with`."""

    def __init__(self, value):
        self._value = value

    async def __aenter__(self):
        return self._value

    async def __aexit__(self, exc_type, exc, tb):
        return None


# --- LLM compression test (B6: async) --------------------------------------


class TestCompressWithModelAsync(unittest.TestCase):
    """B6: compress_with_model is async and uses the AsyncOpenAI client."""

    def test_returns_sanitized_dict_on_valid_json(self):
        # Mock the AsyncOpenAI client to return a clean JSON response
        agent = m.MegaResearchSubAgent()
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = (
            '```json\n'
            '{"consolidated_facts": ["AAPL hit $200 in 2025"], '
            '"contradictions_or_anomalies": [], '
            '"critical_links": ["https://finance.yahoo.com/quote/AAPL"]}\n'
            '```'
        )
        agent.openai_client = MagicMock()
        agent.openai_client.chat.completions.create = AsyncMock(return_value=mock_response)

        result = self._run(agent.compress_with_model("raw", "topic"))
        self.assertEqual(result["consolidated_facts"], ["AAPL hit $200 in 2025"])
        self.assertEqual(result["critical_links"], ["https://finance.yahoo.com/quote/AAPL"])

    def test_returns_error_dict_on_garbage(self):
        agent = m.MegaResearchSubAgent()
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "I'm sorry, I can't help with that."
        agent.openai_client = MagicMock()
        agent.openai_client.chat.completions.create = AsyncMock(return_value=mock_response)

        result = self._run(agent.compress_with_model("raw", "topic"))
        self.assertIn("error", result)
        self.assertIn("raw_fallback", result)

    def _run(self, coro):
        return asyncio.new_event_loop().run_until_complete(coro)


# --- run_sweep integration (mocks everything) ------------------------------


class TestRequiredEnv(unittest.TestCase):
    """2026-11-26: LLM config is required env — no code fallbacks."""

    def test_required_env_returns_stripped_value(self):
        with patch.dict(os.environ, {"SEARCHIE_TEST_VAR": "  value  "}):
            self.assertEqual(m._required_env("SEARCHIE_TEST_VAR"), "value")

    def test_required_env_missing_raises_with_guidance(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(RuntimeError) as ctx:
                m._required_env("SEARCHIE_MODEL")
            self.assertIn("SEARCHIE_MODEL", str(ctx.exception))
            self.assertIn(".env", str(ctx.exception))

    def test_required_env_empty_string_counts_as_missing(self):
        with patch.dict(os.environ, {"SEARCHIE_MODEL": "   "}):
            with self.assertRaises(RuntimeError):
                m._required_env("SEARCHIE_MODEL")

    def test_module_constants_are_env_sourced(self):
        # The agent + probe share these constants (no duplicate env reads).
        import inspect
        src = inspect.getsource(m)
        self.assertIn('_required_env("SEARCHIE_MODEL")', src)
        self.assertNotIn('os.environ.get("SEARCHIE_MODEL"', src)
        self.assertNotIn('"qwen3.6:27b-q6-mtp")', src)


class TestRunSweep(unittest.TestCase):
    """run_sweep should run all engines concurrently and assemble the payload."""

    def test_run_sweep_handles_empty_results(self):
        agent = m.MegaResearchSubAgent()
        # Patch the module-level keys to "" for this test: a .env file with
        # real keys must not turn this hermetic test into live Tavily/Exa
        # API calls. Wikipedia still works (no key needed), Tavily/Exa skip.
        with patch.object(m, "TAVILY_KEY", ""), patch.object(m, "EXA_KEY", ""):
            async def go():
                return await agent.run_sweep("Test")
            result = self._run(go())
        # run_sweep now returns a 4-tuple: (payload, engine_status,
        # discovered_urls, engine_hits) — D2.1 added the structured hits.
        payload, engine_status, discovered_urls, engine_hits = result
        # The payload should still be a string with the standard header
        self.assertIn("=== BROAD SEARCH FINDINGS FOR: Test ===", payload)
        # F2: the engine label is now the engine name in uppercase (e.g. "WIKIPEDIA:")
        self.assertIn("WIKIPEDIA:", payload)
        # engine_status reports the skipped engines (F2: disabled engines
        # don't appear in the payload but are surfaced in engine_status)
        self.assertEqual(engine_status["tavily"], "skipped")
        self.assertEqual(engine_status["exa"], "skipped")
        self.assertEqual(engine_status["wikipedia"], "ok")
        # F2: Wikipedia now contributes its page URL too (it always could
        # have, but the old code only union'd Tavily+Exa). At minimum
        # we expect the Wikipedia page URL here.
        self.assertIn("https://en.wikipedia.org/wiki/Test", discovered_urls)
        # D2.1: Wikipedia's summary rides in a structured hit.
        self.assertTrue(any(h["engine"] == "wikipedia" for h in engine_hits))

    def test_derive_engine_status_basic(self):
        # F2: status is read from each EngineResult's `.status` field directly.
        # F4: per-URL scraper statuses are now reported under the active
        # scraper's name (was hard-coded to "jina" before Obscura was added).
        engine_results = {
            "wikipedia": m.EngineResult(name="wikipedia", urls=["https://en.wikipedia.org/wiki/Apple"], raw_text="...", status="ok"),
            "tavily":    m.EngineResult(name="tavily", urls=["https://example.com/a"], raw_text="[]", status="ok"),
            "exa":       m.EngineResult(name="exa", urls=[], raw_text="skipped", status="skipped"),
        }
        scraped = ["First 3000 chars of apple page..."]
        status = m._derive_engine_status(engine_results, scraped, active_scraper_name="jina")
        self.assertEqual(status["wikipedia"], "ok")
        self.assertEqual(status["tavily"], "ok")
        self.assertEqual(status["exa"], "skipped")
        self.assertEqual(status["jina"], ["ok"])

    def test_bind_citations_single(self):
        urls = ["https://a.com", "https://b.com"]
        result = m._bind_citations(["AAPL hit $200 in June 2025 [1]."], urls)
        self.assertEqual(len(result), 1)
        # P1.6: no stranded space before the period.
        self.assertEqual(result[0]["text"], "AAPL hit $200 in June 2025.")
        self.assertEqual(result[0]["source_urls"], ["https://a.com"])

    def test_bind_citations_multi(self):
        urls = ["https://a.com", "https://b.com", "https://c.com"]
        result = m._bind_citations(
            ["A rose 2% [1, 3]."],
            urls,
        )
        self.assertEqual(result[0]["text"], "A rose 2%.")
        self.assertEqual(result[0]["source_urls"], ["https://a.com", "https://c.com"])

    def test_bind_citations_multi_markers_no_space(self):
        # P1.6 live regression: "respectively [6][7][9]." must not leave " ."
        urls = ["https://a.com", "https://b.com", "https://c.com"]
        result = m._bind_citations(["Released on the 17th, respectively [1][2][3]."], urls)
        self.assertEqual(result[0]["text"], "Released on the 17th, respectively.")
        self.assertEqual(result[0]["source_urls"], urls)

    def test_bind_citations_no_markers(self):
        urls = ["https://a.com"]
        result = m._bind_citations(["A plain fact with no markers."], urls)
        self.assertEqual(result[0]["text"], "A plain fact with no markers.")
        self.assertEqual(result[0]["source_urls"], [])

    def test_bind_citations_strips_bullets(self):
        urls = ["https://a.com"]
        result = m._bind_citations(["- A fact [1]"], urls)
        self.assertEqual(result[0]["text"], "A fact")
        self.assertEqual(result[0]["source_urls"], ["https://a.com"])

    def test_bind_citations_out_of_range_ignored(self):
        urls = ["https://a.com"]
        result = m._bind_citations(["Fact [99]"], urls)
        self.assertEqual(result[0]["source_urls"], [])

    def _run(self, coro):
        return asyncio.new_event_loop().run_until_complete(coro)


class TestEngineRegistry(unittest.TestCase):
    """F2: pluggable engine registry."""

    def test_default_engines_registered(self):
        # F4: Obscura registers before Jina so it's the preferred scraper.
        # F6: archive.today registers before Wayback — its crawlers index
        # bot-walled news faster than the IA, so same-day captures land there
        # first; Wayback stays last with the SPN2 on-demand capture rescue.
        self.assertEqual(
            [e.name for e in m.SEARCH_ENGINES],
            ["wikipedia", "tavily", "exa"],
        )
        # D2.2 (2026-11-25): the raw-text/PDF fast-path scrapers register
        # BEFORE Obscura — they cost ~0ms for URLs outside their format and
        # win the chain for github/hf blobs and PDFs. D5 (2026-11-27): the
        # PubMed/PMC official-API fast-path likewise.
        self.assertEqual(
            [s.name for s in m.SCRAPERS],
            ["rawfile", "pdf", "pubmed", "obscura", "jina", "archivetoday", "wayback"],
        )

    def test_register_search_engine_decorator(self):
        # A test-only engine that registers itself
        @m.register_search_engine
        class FakeEngine(m.SearchEngine):
            name = "fake-search"
            async def search(self, session, topic):
                return m.EngineResult(name=self.name, urls=["https://x"], raw_text="fake", status="ok")
        # Should be in the registry now
        names = [e.name for e in m.SEARCH_ENGINES]
        self.assertIn("fake-search", names)
        # Clean up so this test is idempotent across runs
        m.SEARCH_ENGINES[:] = [e for e in m.SEARCH_ENGINES if e.name != "fake-search"]

    def test_register_scraper_decorator(self):
        @m.register_scraper
        class FakeScraper(m.Scraper):
            name = "fake-scrape"
            async def scrape(self, session, url):
                return "fake body"
        names = [s.name for s in m.SCRAPERS]
        self.assertIn("fake-scrape", names)
        # Clean up
        m.SCRAPERS[:] = [s for s in m.SCRAPERS if s.name != "fake-scrape"]

    def test_engine_result_dataclass(self):
        # Quick sanity check on the dataclass
        r = m.EngineResult(name="x", urls=["a", "b"], raw_text="hi", status="ok")
        self.assertEqual(r.name, "x")
        self.assertEqual(r.urls, ["a", "b"])
        self.assertEqual(r.raw_text, "hi")
        self.assertEqual(r.status, "ok")
        # Defaults
        r2 = m.EngineResult(name="y")
        self.assertEqual(r2.urls, [])
        self.assertEqual(r2.raw_text, "")
        self.assertEqual(r2.status, "ok")

    def test_disabled_engine_not_in_sweep(self):
        # Toggling enabled=False at runtime should keep the engine out of sweeps
        from mega_research_sub_agent import TavilyEngine
        with patch.object(m, "TAVILY_KEY", ""):
            active = [e for e in m.SEARCH_ENGINES if e.enabled]
            self.assertNotIn("tavily", [e.name for e in active])




class TestWikipediaSearchFallback(unittest.TestCase):
    """Wikipedia search fallback: when an exact title match fails, the
    engine should fall back to a full-text search and use the top hit.
    """

    def _run(self, coro):
        return asyncio.new_event_loop().run_until_complete(coro)

    def test_wikipedia_exact_match_works(self):
        from mega_research_sub_agent import WikipediaEngine

        # Fake a wikipediaapi.Wikipedia() instance
        fake_page = MagicMock()
        fake_page.exists.return_value = True
        fake_page.title = "Apple Inc."
        fake_page.summary = "Apple Inc. is an American multinational technology company."
        fake_page.fullurl = "https://en.wikipedia.org/wiki/Apple_Inc."

        fake_wiki = MagicMock()
        fake_wiki.page.return_value = fake_page
        # search() should NOT be called if exact match works
        empty_search = MagicMock()
        empty_search.pages = {}
        fake_wiki.search.return_value = empty_search

        fake_session = MagicMock()

        with patch.object(m.wikipediaapi, "Wikipedia", return_value=fake_wiki):
            engine = WikipediaEngine()
            result = self._run(engine.search(fake_session, "Apple Inc."))

        self.assertEqual(result.status, "ok")
        self.assertEqual(result.urls, ["https://en.wikipedia.org/wiki/Apple_Inc."])
        # D2.1: the summary now rides in a structured hit (raw_text is empty
        # so the payload renders via the hits block).
        self.assertEqual(result.raw_text, "")
        self.assertEqual(len(result.hits), 1)
        self.assertIn("Apple Inc", result.hits[0]["snippet"])
        self.assertEqual(result.hits[0]["url"], "https://en.wikipedia.org/wiki/Apple_Inc.")
        self.assertEqual(result.hits[0]["title"], "Apple Inc.")
        fake_wiki.search.assert_not_called()

    def test_wikipedia_search_fallback_used(self):
        from mega_research_sub_agent import WikipediaEngine

        # Exact match fails
        no_match_page = MagicMock()
        no_match_page.exists.return_value = False

        # Search hit succeeds
        hit_page = MagicMock()
        hit_page.exists.return_value = True
        hit_page.title = "Apple Inc."
        hit_page.summary = "Apple Inc. is a technology company founded in 1976."
        hit_page.fullurl = "https://en.wikipedia.org/wiki/Apple_Inc."

        # wiki.page() should return no_match first, then hit_page on second call
        fake_wiki = MagicMock()
        fake_wiki.page.side_effect = [no_match_page, hit_page]

        # Fake search result with one good hit
        hit_stub = MagicMock()
        hit_stub.title = "Apple Inc."
        good_search = MagicMock()
        good_search.pages = {"Apple Inc.": hit_stub}
        fake_wiki.search.return_value = good_search

        fake_session = MagicMock()

        with patch.object(m.wikipediaapi, "Wikipedia", return_value=fake_wiki):
            engine = WikipediaEngine()
            result = self._run(engine.search(fake_session, "Apple Inc 2025"))

        # Search was called and we got the hit
        fake_wiki.search.assert_called_once_with("Apple Inc 2025", limit=3)
        self.assertEqual(result.status, "ok")
        self.assertEqual(result.urls, ["https://en.wikipedia.org/wiki/Apple_Inc."])
        self.assertIn("technology company", result.hits[0]["snippet"])

    def test_wikipedia_no_match_anywhere(self):
        from mega_research_sub_agent import WikipediaEngine

        no_match_page = MagicMock()
        no_match_page.exists.return_value = False
        fake_wiki = MagicMock()
        fake_wiki.page.return_value = no_match_page
        empty_search = MagicMock()
        empty_search.pages = {}
        fake_wiki.search.return_value = empty_search

        fake_session = MagicMock()

        with patch.object(m.wikipediaapi, "Wikipedia", return_value=fake_wiki):
            engine = WikipediaEngine()
            result = self._run(engine.search(fake_session, "Xyzzy Foobar 9999"))

        self.assertEqual(result.status, "no_match")
        self.assertEqual(result.urls, [])

    def test_wikipedia_api_error_returns_error_status(self):
        from mega_research_sub_agent import WikipediaEngine

        fake_wiki = MagicMock()
        fake_wiki.page.side_effect = RuntimeError("network down")
        fake_session = MagicMock()

        with patch.object(m.wikipediaapi, "Wikipedia", return_value=fake_wiki):
            engine = WikipediaEngine()
            result = self._run(engine.search(fake_session, "anything"))

        self.assertEqual(result.status, "error")
        self.assertEqual(result.urls, [])

    def test_wikipedia_search_skips_empty_summary_hits(self):
        """If the top search hit has an empty summary (rare but possible),
        the engine should keep trying the next hit instead of returning blank.
        """
        from mega_research_sub_agent import WikipediaEngine

        no_match_page = MagicMock()
        no_match_page.exists.return_value = False

        # First hit: page exists but has no summary text
        empty_hit = MagicMock()
        empty_hit.exists.return_value = True
        empty_hit.summary = ""

        # Second hit: good
        good_hit = MagicMock()
        good_hit.exists.return_value = True
        good_hit.summary = "Photosynthesis is the process used by plants."
        good_hit.fullurl = "https://en.wikipedia.org/wiki/Photosynthesis"

        fake_wiki = MagicMock()
        fake_wiki.page.side_effect = [no_match_page, empty_hit, good_hit]

        # Search returns both hits
        first_stub = MagicMock()
        first_stub.title = "First (disambiguation)"
        second_stub = MagicMock()
        second_stub.title = "Photosynthesis"
        search_result = MagicMock()
        search_result.pages = {
            "First (disambiguation)": first_stub,
            "Photosynthesis": second_stub,
        }
        fake_wiki.search.return_value = search_result

        fake_session = MagicMock()

        with patch.object(m.wikipediaapi, "Wikipedia", return_value=fake_wiki):
            engine = WikipediaEngine()
            result = self._run(engine.search(fake_session, "Photosynthesis"))

        self.assertEqual(result.status, "ok")
        self.assertEqual(result.urls, ["https://en.wikipedia.org/wiki/Photosynthesis"])


class TestCompressionPromptBump(unittest.TestCase):
    """Verify the compression prompt is bumped to 5-7 facts / 5 links and
    includes the 'must extract something' instruction.
    """

    def test_prompt_asks_for_5_to_7_facts(self):
        # Read the source of compress_with_model to find the prompt template
        import inspect
        from mega_research_sub_agent import MegaResearchSubAgent
        source = inspect.getsource(MegaResearchSubAgent.compress_with_model)
        self.assertIn("5-7 dense sentences", source)
        self.assertNotIn("4-5 dense sentences", source)

    def test_prompt_asks_for_top_5_links(self):
        import inspect
        from mega_research_sub_agent import MegaResearchSubAgent
        source = inspect.getsource(MegaResearchSubAgent.compress_with_model)
        self.assertIn("top 5 high-value source URLs", source)
        self.assertNotIn("top 3 high-value source URLs", source)

    def test_prompt_includes_must_extract_instruction(self):
        import inspect
        from mega_research_sub_agent import MegaResearchSubAgent
        source = inspect.getsource(MegaResearchSubAgent.compress_with_model)
        # The "always extract at least 3 facts" guard
        self.assertIn("at least 3 facts", source)
        self.assertIn("at least 2 critical_links", source)


class TestObscuraScraper(unittest.TestCase):
    """F4: ObscuraScraper subprocess-based scraper.

    Mocks `asyncio.create_subprocess_exec` so tests run without a real
    Obscura binary or network. Tests cover enabled detection, success /
    failure / timeout paths, output truncation, the --stealth flag, and
    registry order (Obscura must come before Jina so it's preferred).
    """

    def _run(self, coro):
        return asyncio.new_event_loop().run_until_complete(coro)

    # --- Enabled detection -------------------------------------------------

    def test_enabled_false_when_bin_empty(self):
        from mega_research_sub_agent import ObscuraScraper
        with patch.object(m, "OBSCURA_BIN", ""):
            self.assertFalse(ObscuraScraper().enabled)

    def test_enabled_false_when_file_missing(self):
        from mega_research_sub_agent import ObscuraScraper
        # A path that definitely doesn't exist
        with patch.object(m, "OBSCURA_BIN", "/nonexistent/obscura"):
            self.assertFalse(ObscuraScraper().enabled)

    def test_enabled_true_when_binary_exists_and_executable(self, tmp_binary=None):
        """Write a temp file, chmod +x, verify enabled=True."""
        import os
        import stat
        import tempfile
        from mega_research_sub_agent import ObscuraScraper
        with tempfile.NamedTemporaryFile(delete=False) as tf:
            tf.write(b"#!/bin/sh\necho fake obscura\n")
            tmp_path = tf.name
        try:
            os.chmod(tmp_path, os.stat(tmp_path).st_mode | stat.S_IXUSR)
            with patch.object(m, "OBSCURA_BIN", tmp_path):
                self.assertTrue(ObscuraScraper().enabled)
        finally:
            os.unlink(tmp_path)

    def test_enabled_false_when_file_not_executable(self):
        """A non-executable file at OBSCURA_BIN should disable the scraper."""
        import os
        import stat
        import tempfile
        from mega_research_sub_agent import ObscuraScraper
        with tempfile.NamedTemporaryFile(delete=False) as tf:
            tf.write(b"not executable")
            tmp_path = tf.name
        try:
            # Make sure it's not executable (NamedTemporaryFile may not set x bit, but be explicit)
            os.chmod(tmp_path, stat.S_IRUSR | stat.S_IWUSR)
            with patch.object(m, "OBSCURA_BIN", tmp_path):
                self.assertFalse(ObscuraScraper().enabled)
        finally:
            os.unlink(tmp_path)

    # --- Scrape behaviour (mocked subprocess) ------------------------------

    def _mock_subprocess(self, returncode, stdout=b"", stderr=b""):
        """Build an AsyncMock for asyncio.create_subprocess_exec.

        Returns a process object whose .communicate() coroutine returns
        (stdout, stderr), whose .returncode is `returncode`, and whose
        stdout/stderr are bounded-read streams (P4: the full/read path reads
        via bounded_process_output, which awaits .read()).
        """
        proc = MagicMock()
        proc.returncode = returncode
        proc.communicate = AsyncMock(return_value=(stdout, stderr))
        proc.kill = MagicMock()
        proc.wait = AsyncMock(return_value=None)

        class _Stream:
            def __init__(self, data):
                self._data = data

            async def read(self, size=-1):
                out = self._data if size in (-1, None) else self._data[:size]
                self._data = b"" if size in (-1, None) else self._data[len(out):]
                return out

        proc.stdout = _Stream(stdout)
        proc.stderr = _Stream(stderr)
        return proc

    def test_scrape_research_cleans_html(self):
        """D1.2 (2026-11-25): ALL modes dump rendered HTML and clean it —
        research excerpts start at the article, not at .gov banners or
        GitHub UI chrome (the old raw `--dump markdown` [:3000] slice)."""
        from mega_research_sub_agent import ObscuraScraper
        html = (
            b"<html><body><nav><a href='/x'>navlink</a></nav>"
            b"<article><h2>Real Article</h2>" + b"<p>Paragraph of real article content.</p>" * 12 + b"</article>"
            b"</body></html>"
        )
        proc = self._mock_subprocess(0, stdout=html)
        with patch.object(m, "OBSCURA_BIN", "/fake/obscura"), \
             patch.object(m, "OBSCURA_STEALTH", False), \
             patch.object(m, "OBSCURA_TIMEOUT", 20), \
             patch("asyncio.create_subprocess_exec", AsyncMock(return_value=proc)) as exec_mock:
            engine = ObscuraScraper()
            result = self._run(engine.scrape(None, "https://example.com"))

        self.assertIn("Real Article", result)
        self.assertNotIn("navlink", result)
        # Verify the CLI was called with the right args
        args, kwargs = exec_mock.call_args
        self.assertEqual(args[0], "/fake/obscura")
        self.assertEqual(args[1], "fetch")
        self.assertEqual(args[2], "https://example.com")
        self.assertIn("--dump", args)
        self.assertEqual(args[args.index("--dump") + 1], "html")  # all modes
        self.assertIn("--quiet", args)
        self.assertNotIn("--stealth", args)  # default is False

    def test_read_mode_dumps_html_and_cleans(self):
        """P4 (2026-11-25): full/read mode dumps rendered HTML and runs the
        shared main-content cleaner — chrome stripped, article body kept,
        no whole-document fallback (thin extraction raises so the chain
        falls through)."""
        from mega_research_sub_agent import ObscuraScraper
        html = (
            b"<html><head><title>T</title><style>.x{}</style></head><body>"
            b"<nav><a href='/1'>nav1</a> <a href='/2'>nav2</a></nav>"
            b"<article><h2>Real Article</h2>" + b"<p>Paragraph of real article content. </p>" * 20 + b"</article>"
            b"<footer>footer stuff</footer></body></html>"
        )
        proc = self._mock_subprocess(0, stdout=html)
        with patch.object(m, "OBSCURA_BIN", "/fake/obscura"), \
             patch.object(m, "OBSCURA_STEALTH", False), \
             patch.object(m, "OBSCURA_TIMEOUT", 20), \
             patch("asyncio.create_subprocess_exec", AsyncMock(return_value=proc)) as exec_mock:
            result = self._run(m.ObscuraScraper().scrape(None, "https://example.com/post", full=True))

        args, _ = exec_mock.call_args
        self.assertEqual(args[args.index("--dump") + 1], "html")
        self.assertIn("Real Article", result)
        self.assertNotIn("nav1", result)
        self.assertNotIn("footer stuff", result)

    def test_read_mode_thin_extraction_raises(self):
        """P4: a page whose article extraction yields chrome residue must
        FAIL (chain falls through), not return the residue."""
        from mega_research_sub_agent import ObscuraScraper
        html = b"<html><body><article></article><p>tiny</p></body></html>"
        proc = self._mock_subprocess(0, stdout=html)
        with patch.object(m, "OBSCURA_BIN", "/fake/obscura"), \
             patch.object(m, "OBSCURA_STEALTH", False), \
             patch.object(m, "OBSCURA_TIMEOUT", 20), \
             patch("asyncio.create_subprocess_exec", AsyncMock(return_value=proc)):
            result = self._run(m.ObscuraScraper().scrape(None, "https://example.com/x", full=True))
        self.assertTrue(result.startswith("Failed to scrape"), result[:120])

    def test_research_excerpt_bounds_long_bodies(self):
        """D1.2: long cleaned bodies are excerpted to head + scored windows
        (~8K budget, aligned with the extractor's max_page_chars) — bigger
        than the old blind 3000-char slice, and focused rather than positional
        (no focus -> plain front slice)."""
        from mega_research_sub_agent import ObscuraScraper
        long_body = b"<html><body>" + b"<p>lorem filler content here</p>" * 600 + b"</body></html>"
        proc = self._mock_subprocess(0, stdout=long_body)
        with patch.object(m, "OBSCURA_BIN", "/fake/obscura"), \
             patch.object(m, "OBSCURA_STEALTH", False), \
             patch.object(m, "OBSCURA_TIMEOUT", 20), \
             patch("asyncio.create_subprocess_exec", AsyncMock(return_value=proc)):
            engine = ObscuraScraper()
            result = self._run(engine.scrape(None, "https://example.com"))

        self.assertLessEqual(len(result), 8100)
        self.assertGreater(len(result), 3000)

    def test_scrape_returns_failed_prefix_on_nonzero_exit(self):
        from mega_research_sub_agent import ObscuraScraper
        proc = self._mock_subprocess(1, stdout=b"", stderr=b"Error: Network error: foo")
        with patch.object(m, "OBSCURA_BIN", "/fake/obscura"), \
             patch.object(m, "OBSCURA_STEALTH", False), \
             patch.object(m, "OBSCURA_TIMEOUT", 20), \
             patch("asyncio.create_subprocess_exec", AsyncMock(return_value=proc)):
            engine = ObscuraScraper()
            result = self._run(engine.scrape(None, "https://example.com"))

        self.assertTrue(result.startswith("Failed to scrape"))
        self.assertIn("Network error", result)

    def test_scrape_returns_failed_prefix_on_subprocess_timeout(self):
        from mega_research_sub_agent import ObscuraScraper
        proc = MagicMock()
        proc.communicate = AsyncMock(side_effect=asyncio.TimeoutError())
        proc.kill = MagicMock()
        proc.wait = AsyncMock(return_value=None)
        with patch.object(m, "OBSCURA_BIN", "/fake/obscura"), \
             patch.object(m, "OBSCURA_STEALTH", False), \
             patch.object(m, "OBSCURA_TIMEOUT", 5), \
             patch.object(m, "stop_process_group", AsyncMock()) as stop_mock, \
             patch("asyncio.create_subprocess_exec", AsyncMock(return_value=proc)) as exec_mock:
            engine = ObscuraScraper()
            result = self._run(engine.scrape(None, "https://example.com"))

        self.assertTrue(result.startswith("Failed to scrape"))
        # P2.3: cleanup goes through the process-group stopper (kills the
        # whole browser group), not a bare parent kill.
        stop_mock.assert_awaited()
        # P2.3: research-mode launches must also use a fresh process group.
        _, kwargs = exec_mock.call_args
        self.assertTrue(kwargs.get("start_new_session"))
        self.assertIn("env", kwargs)

    def test_scrape_includes_stealth_flag_when_enabled(self):
        from mega_research_sub_agent import ObscuraScraper
        proc = self._mock_subprocess(0, stdout=b"ok")
        with patch.object(m, "OBSCURA_BIN", "/fake/obscura"), \
             patch.object(m, "OBSCURA_STEALTH", True), \
             patch.object(m, "OBSCURA_TIMEOUT", 20), \
             patch("asyncio.create_subprocess_exec", AsyncMock(return_value=proc)) as exec_mock:
            engine = ObscuraScraper()
            self._run(engine.scrape(None, "https://example.com"))

        args, _ = exec_mock.call_args
        self.assertIn("--stealth", args)


class TestScraperRegistryOrder(unittest.TestCase):
    """F4: Obscura must register before Jina so `active_scrapers[0]` picks
    the local fast path. If a future refactor reorders these, Obscura
    silently stops running and the test fails loudly."""

    def test_obscura_registers_before_jina(self):
        from mega_research_sub_agent import SCRAPERS
        names = [s.name for s in SCRAPERS]
        if "obscura" in names and "jina" in names:
            self.assertLess(
                names.index("obscura"), names.index("jina"),
                f"Expected obscura before jina in SCRAPERS, got {names}",
            )


class TestDeriveEngineStatusActiveScraper(unittest.TestCase):
    """F4: _derive_engine_status now takes an active_scraper_name so per-URL
    statuses are reported under whichever scraper actually ran. Previously
    hard-coded to 'jina'."""

    def test_status_uses_active_scraper_name(self):
        from mega_research_sub_agent import _derive_engine_status, EngineResult
        results = {"wikipedia": EngineResult(name="wikipedia", status="ok")}
        # Two "ok" bodies scraped by Obscura
        statuses = _derive_engine_status(
            results, scraped_pages=["body1", "body2"], active_scraper_name="obscura",
        )
        self.assertIn("obscura", statuses)
        self.assertEqual(statuses["obscura"], ["ok", "ok"])
        self.assertNotIn("jina", statuses)

    def test_status_reports_failed_for_failed_scrape(self):
        from mega_research_sub_agent import _derive_engine_status, EngineResult
        results = {"wikipedia": EngineResult(name="wikipedia", status="ok")}
        statuses = _derive_engine_status(
            results,
            scraped_pages=["body1", "Failed to scrape https://x: timeout"],
            active_scraper_name="obscura",
        )
        self.assertEqual(statuses["obscura"], ["ok", "failed"])

    def test_status_still_works_with_jina_name_for_back_compat(self):
        from mega_research_sub_agent import _derive_engine_status, EngineResult
        results = {"wikipedia": EngineResult(name="wikipedia", status="ok")}
        statuses = _derive_engine_status(
            results, scraped_pages=["body1"], active_scraper_name="jina",
        )
        self.assertEqual(statuses["jina"], ["ok"])

    def test_status_empty_list_when_scraper_active_but_no_urls(self):
        """Preserves the pre-F3 'jina: []' behavior when a scraper is active
        but no URLs were discovered."""
        from mega_research_sub_agent import _derive_engine_status, EngineResult
        results = {"wikipedia": EngineResult(name="wikipedia", status="no_match")}
        statuses = _derive_engine_status(
            results, scraped_pages=[], active_scraper_name="obscura",
        )
        self.assertEqual(statuses.get("obscura"), [])

    def test_status_omits_scraper_key_when_none_active(self):
        from mega_research_sub_agent import _derive_engine_status, EngineResult
        results = {"wikipedia": EngineResult(name="wikipedia", status="ok")}
        statuses = _derive_engine_status(results, scraped_pages=["x"], active_scraper_name=None)
        self.assertNotIn("jina", statuses)
        self.assertNotIn("obscura", statuses)


class TestSelectScrapeTargets(unittest.TestCase):
    """P1.2 (2026-11-25): scrape-target selection — skip Wikipedia (its text
    already came via the MediaWiki API), interleave the rest across engines,
    keep every selected URL inside scrape_top.
    """

    WIKI = "https://en.wikipedia.org/wiki/Qwen"
    TAV = ["https://t.example/1", "https://t.example/2", "https://t.example/3"]
    EXA = ["https://e.example/1", "https://e.example/2", "https://e.example/3"]

    def test_wikipedia_skipped_and_engines_interleaved(self):
        targets = m._select_scrape_targets([[self.WIKI], self.TAV, self.EXA], 3)
        self.assertEqual(targets, ["https://t.example/1", "https://e.example/1", "https://t.example/2"])

    def test_wikipedia_only_discovery_selects_nothing(self):
        self.assertEqual(m._select_scrape_targets([[self.WIKI]], 3), [])

    def test_zero_budget(self):
        self.assertEqual(m._select_scrape_targets([self.TAV, self.EXA], 0), [])

    def test_cap_respected(self):
        targets = m._select_scrape_targets([self.TAV, self.EXA], 2)
        self.assertEqual(len(targets), 2)
        self.assertEqual(targets[0], "https://t.example/1")
        self.assertEqual(targets[1], "https://e.example/1")

    def test_short_engine_lists(self):
        # One engine with a single URL, another with many: round-robin.
        targets = m._select_scrape_targets([["https://x/1"], self.EXA], 3)
        self.assertEqual(targets, ["https://x/1", "https://e.example/1", "https://e.example/2"])

    def test_is_wikipedia_url(self):
        self.assertTrue(m._is_wikipedia_url("https://en.wikipedia.org/wiki/Qwen"))
        self.assertTrue(m._is_wikipedia_url("https://wikipedia.org/"))
        self.assertFalse(m._is_wikipedia_url("https://notwikipedia.org/wiki/Qwen"))
        self.assertFalse(m._is_wikipedia_url("https://en.wikipedia.org.evil.com/wiki/Qwen"))


class TestNavDumpClassifier(unittest.TestCase):
    """P1.4 (2026-11-25): markdown nav-dump detection."""

    @staticmethod
    def _nav_body(n_links=60):
        return "\n".join(f"- [{2026 - i}](/{2026 - i}/)" for i in range(n_links)) + "\n"

    @staticmethod
    def _article_body(words=600):
        prose = " ".join(f"word{i}" for i in range(words))
        return f"# Article\n\n{prose}.\n\nSee [the docs](https://example.com/docs) for more.\n"

    def test_nav_dump_detected(self):
        # Shape modeled on the live 2026-11-25 case: 971 chars of sidebar
        # year-archive links, zero article body.
        self.assertTrue(m._looks_like_nav_dump(self._nav_body()))

    def test_article_not_flagged(self):
        self.assertFalse(m._looks_like_nav_dump(self._article_body()))

    def test_short_bodies_skipped(self):
        self.assertFalse(m._looks_like_nav_dump("- [a](/a)\n" * 5))  # below min chars

    def test_very_long_bodies_skipped(self):
        # Above the max-size bound: prose-dominated long pages are never
        # classified, whatever their link density.
        body = ("- [link](/link)\n" * 1200) + ("prose " * 5000)
        self.assertGreater(len(body), m._NAV_DUMP_MAX_CHARS)
        self.assertFalse(m._looks_like_nav_dump(body))

    def test_few_links_not_flagged(self):
        body = "# Page\n\n" + "\n".join(f"- [item{i}](/i{i})" for i in range(5))
        self.assertFalse(m._looks_like_nav_dump(body))

    def test_link_heavy_but_prose_rich_not_flagged(self):
        # A real page with many inline links but substantial prose.
        prose = "Sentence with real content. " * 200
        links = "\n".join(f"- [ref{i}](/r{i})" for i in range(10))
        self.assertFalse(m._looks_like_nav_dump(prose + links))


class TestRecencyDetection(unittest.TestCase):
    """P3.1/D4: recency words map to lookback windows + engine filters."""

    def test_recency_windows(self):
        self.assertEqual(m._recency_days("breaking news about GPUs"), 7)
        self.assertEqual(m._recency_days("just released benchmarks"), 7)
        self.assertEqual(m._recency_days("latest frontier LLMs"), 90)
        self.assertEqual(m._recency_days("recent developments in CRISPR"), 90)
        self.assertEqual(m._recency_days("this week in AI"), 14)
        self.assertEqual(m._recency_days("models of 2026"), 365)
        self.assertIsNone(m._recency_days("history of the steam engine"))

    def test_tavily_time_range_mapping(self):
        self.assertEqual(m._tavily_time_range(1), "day")
        self.assertEqual(m._tavily_time_range(7), "week")
        self.assertEqual(m._tavily_time_range(30), "month")
        self.assertEqual(m._tavily_time_range(365), "year")

    def test_tavily_payload_includes_time_range(self):
        # Inspect the engine source: the time_range param is set from topic
        # recency (network-free check).
        import inspect
        source = inspect.getsource(m.TavilyEngine.search)
        self.assertIn("time_range", source)
        self.assertIn("_recency_days", source)

    def test_exa_payload_includes_start_published_date(self):
        import inspect
        source = inspect.getsource(m.ExaEngine.search)
        self.assertIn("startPublishedDate", source)


class TestCleanHitAndPayload(unittest.TestCase):
    """P1.3: structured hits + clean payload rendering."""

    def test_clean_hit_tavily_shape(self):
        hit = m._clean_hit({"title": "A  Model", "url": "https://x/1",
                            "content": "snippet text here", "published_date": "2026-11-17"})
        self.assertEqual(hit, {"title": "A Model", "url": "https://x/1",
                               "snippet": "snippet text here", "published": "2026-11-17"})

    def test_clean_hit_exa_highlights(self):
        hit = m._clean_hit({"title": "T", "url": "https://x/2",
                            "highlights": ["first highlight", "second highlight", "third"],
                            "publishedDate": "2026-11-18"})
        self.assertIn("first highlight", hit["snippet"])
        self.assertIn("second highlight", hit["snippet"])
        self.assertNotIn("third", hit["snippet"])
        self.assertEqual(hit["published"], "2026-11-18")

    def test_clean_hit_snippet_capped(self):
        hit = m._clean_hit({"title": "T", "url": "https://x/3", "content": "x" * 1000})
        self.assertEqual(len(hit["snippet"]), 400)

    def test_format_engine_hits_with_indices(self):
        res = m.EngineResult(name="tavily", hits=[
            {"title": "First", "url": "https://a", "snippet": "snip", "published": "2026-11-16"},
            {"title": "Second", "url": "https://b", "snippet": "", "published": ""},
        ])
        block = m._format_engine_hits(res, {"https://a": 1, "https://b": 2})
        self.assertIn("TAVILY:", block)
        self.assertIn("- [1] First \u2014 https://a (published: 2026-11-16)", block)
        self.assertIn("  snip", block)
        self.assertIn("- [2] Second \u2014 https://b", block)

    def test_format_engine_hits_unindexed_url_no_marker(self):
        res = m.EngineResult(name="exa", hits=[{"title": "T", "url": "https://unknown", "snippet": "", "published": ""}])
        block = m._format_engine_hits(res, {})
        self.assertIn("- T \u2014 https://unknown", block)
        self.assertNotIn("[", block)


class TestStageHook(unittest.TestCase):
    """P2.4: the stage hook fires at phase boundaries and never breaks research."""

    def test_notify_stage_with_broken_hook_is_silent(self):
        def boom(stage):
            raise RuntimeError("telemetry down")
        old = m.STAGE_HOOK
        m.STAGE_HOOK = boom
        try:
            m._notify_stage("sweep:engines")  # must not raise
        finally:
            m.STAGE_HOOK = old

    def test_notify_stage_calls_hook(self):
        seen = []
        old = m.STAGE_HOOK
        m.STAGE_HOOK = seen.append
        try:
            m._notify_stage("compress")
        finally:
            m.STAGE_HOOK = old
        self.assertEqual(seen, ["compress"])


# --- D2.2: canonicalization + fast-path scrapers (2026-11-25) ----------------


class TestCanonicalizeUrl(unittest.TestCase):
    def test_arxiv_variants_collapse(self):
        base = "https://arxiv.org/abs/2509.13765"
        self.assertEqual(m._canonicalize_url(base), base)
        self.assertEqual(m._canonicalize_url("https://arxiv.org/pdf/2509.13765"), base)
        self.assertEqual(m._canonicalize_url("https://arxiv.org/html/2509.13765v1"), base)
        self.assertEqual(m._canonicalize_url("http://arxiv.org/abs/2509.13765v2/"), base)

    def test_tracking_params_and_fragments_stripped(self):
        c = m._canonicalize_url("https://example.com/post?a=1&utm_source=x&utm_campaign=y#top")
        self.assertEqual(c, "https://example.com/post?a=1")

    def test_host_and_github_owner_repo_lowercased(self):
        self.assertEqual(m._canonicalize_url("https://GitHub.com/WeiboAI/VibeThinker"),
                         "https://github.com/weiboai/vibethinker/")
        # blob paths keep their case (ref/paths are case-sensitive)
        c = m._canonicalize_url("https://GitHub.com/WeiboAI/VibeThinker/blob/main/README.md")
        self.assertEqual(c, "https://github.com/weiboai/vibethinker/blob/main/README.md")

    def test_garbage_passthrough(self):
        self.assertEqual(m._canonicalize_url("not a url"), "not a url")
        self.assertEqual(m._canonicalize_url(""), "")


class TestRawTextRewriteAndScraper(unittest.TestCase):
    def test_rewrite_shapes(self):
        self.assertEqual(
            m._raw_text_rewrite("https://github.com/WeiboAI/VibeThinker/blob/main/README.md"),
            "https://raw.githubusercontent.com/WeiboAI/VibeThinker/main/README.md",
        )
        self.assertEqual(
            m._raw_text_rewrite("https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json"),
            "https://huggingface.co/Qwen/Qwen3.8-27B/raw/main/config.json",
        )
        self.assertIsNone(m._raw_text_rewrite("https://github.com/WeiboAI/VibeThinker"))
        self.assertIsNone(m._raw_text_rewrite("https://example.com/blob/main/x"))

    def _fake_get(self, data: bytes, status: int = 200, ctype: str = "text/plain"):
        resp = MagicMock()
        resp.status = status
        resp.headers = {"Content-Type": ctype}
        resp.raise_for_status.return_value = None

        class _Stream:
            def __init__(self, data):
                self._data = data

            async def read(self, size=-1):
                if size in (-1, None):
                    out, self._data = self._data, b""
                else:
                    out, self._data = self._data[:size], self._data[size:]
                return out
        resp.content = _Stream(data)
        return _AsyncContextManager(resp)

    def _run(self, coro):
        return asyncio.new_event_loop().run_until_complete(coro)

    def test_rawfile_success(self):
        session = MagicMock()
        session.get = lambda *a, **k: self._fake_get(b"# README\n\nRaw file content here\n")
        result = self._run(m.RawFileScraper().scrape(
            session, "https://github.com/o/r/blob/main/README.md"))
        self.assertIn("Raw file content", result)

    def test_rawfile_rejects_html_error_page(self):
        session = MagicMock()
        session.get = lambda *a, **k: self._fake_get(b"<html><body>error</body></html>")
        result = self._run(m.RawFileScraper().scrape(
            session, "https://github.com/o/r/blob/main/README.md"))
        self.assertTrue(result.startswith("Failed to scrape"))

    def test_rawfile_fast_noop_for_other_urls(self):
        result = self._run(m.RawFileScraper().scrape(MagicMock(), "https://example.com/post"))
        self.assertTrue(result.startswith("Failed to scrape"))
        self.assertIn("raw-text URL", result)


class TestPdfScraper(unittest.TestCase):
    def _run(self, coro):
        return asyncio.new_event_loop().run_until_complete(coro)

    def test_enabled_when_pdftotext_present(self):
        with patch.object(m, "PDF_TEXT_BIN", "/usr/bin/pdftotext"):
            self.assertTrue(m.PdfScraper().enabled)
        with patch.object(m, "PDF_TEXT_BIN", None):
            self.assertFalse(m.PdfScraper().enabled)

    def test_fast_noop_for_plain_urls(self):
        result = self._run(m.PdfScraper().scrape(MagicMock(), "https://example.com/post"))
        self.assertTrue(result.startswith("Failed to scrape"))
        self.assertIn("not a PDF", result)

    def test_arxiv_html_path(self):
        html = ("<html><body><article><h2>Paper Title</h2>"
                + "<p>" + ("real paper prose " * 40) + "</p></article></body></html>").encode()
        resp = MagicMock()
        resp.status = 200
        resp.headers = {"Content-Type": "text/html; charset=utf-8"}
        resp.raise_for_status.return_value = None

        class _Stream:
            def __init__(self, data):
                self._data = data

            async def read(self, size=-1):
                if size in (-1, None):
                    out, self._data = self._data, b""
                else:
                    out, self._data = self._data[:size], self._data[size:]
                return out
        resp.content = _Stream(html)
        session = MagicMock()
        fetched = []
        session.get = lambda u, *a, **k: (fetched.append(u), _AsyncContextManager(resp))[1]
        result = self._run(m.PdfScraper().scrape(session, "https://arxiv.org/abs/2509.13765"))
        self.assertIn("Paper Title", result)
        self.assertIn("real paper prose", result)
        # the html variant, not the abs page, was fetched
        self.assertEqual(fetched, ["https://arxiv.org/html/2509.13765"])

    def test_pdf_binary_path_via_pdftotext(self):
        pdf_bytes = b"%PDF-1.4 fake pdf bytes"
        resp = MagicMock()
        resp.status = 200
        resp.headers = {"Content-Type": "application/pdf"}
        resp.raise_for_status.return_value = None

        class _Stream:
            def __init__(self, data):
                self._data = data

            async def read(self, size=-1):
                if size in (-1, None):
                    out, self._data = self._data, b""
                else:
                    out, self._data = self._data[:size], self._data[size:]
                return out
        resp.content = _Stream(pdf_bytes)
        session = MagicMock()
        session.get = lambda *a, **k: _AsyncContextManager(resp)

        proc = MagicMock()
        proc.returncode = 0
        proc.communicate = AsyncMock(return_value=(b"Extracted paper text with enough content here", b""))
        proc.kill = MagicMock()
        proc.wait = AsyncMock(return_value=None)
        with patch.object(m, "PDF_TEXT_BIN", "/usr/bin/pdftotext"), \
             patch("asyncio.create_subprocess_exec", AsyncMock(return_value=proc)) as exec_mock:
            result = self._run(m.PdfScraper().scrape(session, "https://example.com/paper.pdf"))
        self.assertIn("Extracted paper text", result)
        args = exec_mock.call_args[0]
        self.assertEqual(args[0], "/usr/bin/pdftotext")
        self.assertEqual(list(args[1:3]), ["-", "-"])


class TestPubMedScraper(unittest.TestCase):
    """D5 (2026-11-27): official-API fast-path for PubMed/PMC URLs."""

    EFETCH_XML = b"""<?xml version="1.0"?>
    <PubmedArticleSet>
      <PubmedArticle>
        <MedlineCitation><PMID Version="1">42160071</PMID>
          <Article>
            <Journal><Title>JAMA psychiatry</Title><ISOAbbreviation>JAMA Psychiatry</ISOAbbreviation>
              <JournalIssue><PubDate><Year>2026</Year><Month>Jul</Month></PubDate></JournalIssue>
            </Journal>
            <ArticleTitle>Military sexual trauma in the United States &amp; veterans</ArticleTitle>
            <Abstract><AbstractText Label="Importance">Prevalence is high.</AbstractText>
              <AbstractText>Plain continuation text.</AbstractText></Abstract>
            <AuthorList>
              <Author><LastName>Monteith</LastName><Initials>LL</Initials></Author>
              <Author><LastName>Kittel</LastName><Initials>JA</Initials></Author>
              <Author><CollectiveName>VA MST Study Group</CollectiveName></Author>
            </AuthorList>
          </Article>
        </MedlineCitation>
        <PubmedData><ArticleIdList>
            <ArticleId IdType="pubmed">42160071</ArticleId>
            <ArticleId IdType="doi">10.1001/jamapsychiatry.2026.1203</ArticleId>
          </ArticleIdList></PubmedData>
      </PubmedArticle>
    </PubmedArticleSet>"""

    BIOC_XML = b"""<?xml version="1.0" encoding="UTF-8"?>
    <collection><source>BioC-API</source>
      <document><id>10175204</id>
        <passage><infon key="section_type">TITLE</infon><text>Military Sexual Trauma Among Women Veterans</text></passage>
        <passage><infon key="section_type">ABSTRACT</infon><text>Background cohort of veterans.</text></passage>
        <passage><infon key="section_type">INTRO</infon><text>Introduction paragraph with enough words to pass the minimum length threshold for usability checks in this suite.</text></passage>
        <passage><infon key="section_type">RESULTS</infon><text>Results paragraph reporting prevalence estimates and odds ratios for the cohort.</text></passage>
      </document>
    </collection>"""

    def _run(self, coro):
        return asyncio.new_event_loop().run_until_complete(coro)

    def _session_returning(self, payload_by_marker):
        """session.get(url) -> HTTP 200 whose body is chosen by URL substring."""
        session = MagicMock()

        def get(url, *a, **k):
            for marker, payload in payload_by_marker.items():
                if marker in url:
                    resp = MagicMock()
                    resp.status = 200
                    resp.raise_for_status.return_value = None

                    class _Stream:
                        def __init__(self, data):
                            self._data = data

                        async def read(self, size=-1):
                            out, self._data = self._data, b""
                            return out

                    resp.content = _Stream(payload)
                    return _AsyncContextManager(resp)
            raise AssertionError(f"unexpected URL fetched: {url}")

        session.get = get
        return session

    def test_fast_noop_for_other_urls(self):
        result = self._run(m.PubMedScraper().scrape(MagicMock(), "https://example.com/post"))
        self.assertTrue(result.startswith("Failed to scrape"))
        self.assertIn("not a PubMed/PMC URL", result)

    def test_pmid_url_via_efetch(self):
        session = self._session_returning({"efetch.fcgi": self.EFETCH_XML})
        result = self._run(m.PubMedScraper().scrape(
            session, "https://pubmed.ncbi.nlm.nih.gov/42160071/"))
        self.assertIn("# Military sexual trauma in the United States & veterans", result)
        self.assertIn("Monteith LL, Kittel JA, VA MST Study Group", result)
        self.assertIn("**Journal:** JAMA psychiatry · 2026", result)
        self.assertIn("**Importance:** Prevalence is high.", result)
        self.assertIn("Plain continuation text.", result)
        self.assertIn("doi.org/10.1001/jamapsychiatry.2026.1203", result)

    def test_pmc_oa_full_text(self):
        session = self._session_returning({"pmcoa.cgi": self.BIOC_XML})
        result = self._run(m.PubMedScraper().scrape(
            session, "https://pmc.ncbi.nlm.nih.gov/articles/PMC10175204/"))
        self.assertIn("# Military Sexual Trauma Among Women Veterans", result)
        self.assertIn("## Results", result)
        self.assertIn("prevalence estimates", result)

    def test_legacy_ncbi_pmc_url_matches(self):
        session = self._session_returning({"pmcoa.cgi": self.BIOC_XML})
        result = self._run(m.PubMedScraper().scrape(
            session, "https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10175204/"))
        self.assertIn("# Military Sexual Trauma", result)

    def test_pmc_not_oa_falls_back_to_europepmc(self):
        epmc = (b'{"resultList":{"result":[{"title":"Military Sexual Trauma Among Women Veterans",'
                b'"authorString":"Monteith LL, Kittel JA","pubYear":"2022",'
                b'"journalInfo":{"journal":{"title":"J Interpers Violence"}},'
                b'"pmid":"36695157","abstractText":"Cohort of <i>veterans</i> studied."}]}}')
        session = self._session_returning({
            "pmcoa.cgi": b"[Error] : No result can be found.",
            "europepmc": epmc,
        })
        result = self._run(m.PubMedScraper().scrape(
            session, "https://pmc.ncbi.nlm.nih.gov/articles/PMC9907123/"))
        self.assertIn("# Military Sexual Trauma Among Women Veterans", result)
        self.assertIn("Monteith LL, Kittel JA", result)
        self.assertIn("Cohort of veterans studied.", result)  # XML tags stripped
        self.assertIn("**PMID:** 36695157", result)

    def test_pmc_no_record_anywhere(self):
        session = self._session_returning({
            "pmcoa.cgi": b"[Error] : No result can be found.",
            "europepmc": b'{"resultList":{"result":[]}}',
        })
        result = self._run(m.PubMedScraper().scrape(
            session, "https://pmc.ncbi.nlm.nih.gov/articles/PMC99999999/"))
        self.assertTrue(result.startswith("Failed to scrape"))
        self.assertIn("no Europe PMC record", result)

    def test_efetch_http_error(self):
        session = MagicMock()
        resp = MagicMock()
        resp.raise_for_status.side_effect = Exception("HTTP 500")
        session.get = lambda *a, **k: _AsyncContextManager(resp)
        result = self._run(m.PubMedScraper().scrape(
            session, "https://pubmed.ncbi.nlm.nih.gov/42160071/"))
        self.assertTrue(result.startswith("Failed to scrape"))


class TestFocusExcerpt(unittest.TestCase):
    def test_short_body_passthrough(self):
        self.assertEqual(m._focused_excerpt("x" * 5000, "some focus"), "x" * 5000)

    def test_focus_window_picked_from_tail(self):
        body = ("filler words " * 600) + "\n\n" + ("KVCACHE special numbers 42 " * 300)
        focus = "q8_0 KVCACHE quantization"
        out = m._focused_excerpt(body, focus)
        self.assertLess(len(out), len(body))
        self.assertIn("KVCACHE special numbers", out)  # the scored window won

    def test_no_focus_front_slice(self):
        body = "x" * 20000
        self.assertEqual(m._focused_excerpt(body, None), "x" * 8000)


class TestWikipediaOperatorSkip(unittest.TestCase):
    def test_operator_queries_skipped(self):
        from mega_research_sub_agent import WikipediaEngine, _query_is_operator_search
        self.assertTrue(_query_is_operator_search("site:reddit.com LLM benchmarks"))
        self.assertTrue(_query_is_operator_search('"a" OR "b" comparison'))
        self.assertTrue(_query_is_operator_search(" ".join(["word"] * 13)))
        self.assertFalse(_query_is_operator_search("sodium-ion battery commercialization"))

    def test_engine_skips_operator_query(self):
        from mega_research_sub_agent import WikipediaEngine
        result = self._run(WikipediaEngine().search(MagicMock(), "site:news.ycombinator.com LLM skepticism"))
        self.assertEqual(result.status, "skipped")
        self.assertEqual(result.urls, [])

    def _run(self, coro):
        return asyncio.new_event_loop().run_until_complete(coro)

    def test_tavily_max_results_is_5(self):
        # D3.2: basic search costs 1 credit at any max_results — take 5.
        import inspect
        source = inspect.getsource(m.TavilyEngine.search)
        self.assertIn('"max_results": 5', source)


class TestRunSweepCanonicalDedup(unittest.TestCase):
    def test_arxiv_variants_single_slot(self):
        agent = m.MegaResearchSubAgent()
        results = {
            "tavily": m.EngineResult(
                name="tavily", status="ok",
                urls=["https://arxiv.org/pdf/2509.13765"],
                hits=[{"title": "A", "url": "https://arxiv.org/pdf/2509.13765", "snippet": "s", "published": ""}],
            ),
            "exa": m.EngineResult(
                name="exa", status="ok",
                urls=["https://arxiv.org/html/2509.13765v1"],
                hits=[{"title": "B", "url": "https://arxiv.org/html/2509.13765v1", "snippet": "t", "published": ""}],
            ),
        }
        engines = []
        for name, res in results.items():
            eng = MagicMock()
            eng.name = name
            eng.enabled = True
            eng.search = AsyncMock(return_value=res)
            engines.append(eng)
        with patch.object(m, "SEARCH_ENGINES", engines), patch.object(m, "SCRAPERS", []):
            async def go():
                return await agent.run_sweep("topic")
            payload, engine_status, discovered, hits = self._run(go())
        # 2 engine hits, 1 canonical paper
        self.assertEqual(discovered, ["https://arxiv.org/abs/2509.13765"])
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["url"], "https://arxiv.org/abs/2509.13765")

    def _run(self, coro):
        return asyncio.new_event_loop().run_until_complete(coro)


if __name__ == "__main__":
    unittest.main(verbosity=2)
