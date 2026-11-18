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

import mega_research_sub_agent as m  # noqa: E402


class TestEnvVarConfig(unittest.TestCase):
    """A2 follow-up: verify env-var loading."""

    def test_default_model_name(self):
        self.assertEqual(m.MODEL_NAME, "qwen3.6:27b-q6-mtp")

    def test_default_base_url(self):
        # 2026-09-29: default restored to the LAN ollama box. A prior
        # "publish-grade scrub" briefly set this to localhost:8080, which is
        # crowdsec on this machine, not an LLM server.
        self.assertEqual(m.OPENAI_BASE_URL, "http://localhost:8080/v1")

    def test_default_api_key_placeholder(self):
        self.assertEqual(m.OPENAI_API_KEY, "ollama")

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
        # run_sweep now returns a 3-tuple: (payload, engine_status, discovered_urls)
        payload, engine_status, discovered_urls = result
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
        self.assertEqual(result[0]["text"], "AAPL hit $200 in June 2025 .")
        self.assertEqual(result[0]["source_urls"], ["https://a.com"])

    def test_bind_citations_multi(self):
        urls = ["https://a.com", "https://b.com", "https://c.com"]
        result = m._bind_citations(
            ["A rose 2% [1, 3]."],
            urls,
        )
        self.assertEqual(result[0]["text"], "A rose 2% .")
        self.assertEqual(result[0]["source_urls"], ["https://a.com", "https://c.com"])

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
        self.assertEqual(
            [s.name for s in m.SCRAPERS],
            ["obscura", "jina", "archivetoday", "wayback"],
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
        self.assertIn("Apple Inc", result.raw_text)
        fake_wiki.search.assert_not_called()

    def test_wikipedia_search_fallback_used(self):
        from mega_research_sub_agent import WikipediaEngine

        # Exact match fails
        no_match_page = MagicMock()
        no_match_page.exists.return_value = False

        # Search hit succeeds
        hit_page = MagicMock()
        hit_page.exists.return_value = True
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
        self.assertIn("technology company", result.raw_text)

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

        Returns a function that, when called, returns a process object
        whose .communicate() coroutine returns (stdout, stderr) and whose
        .returncode is `returncode`.
        """
        proc = MagicMock()
        proc.returncode = returncode
        proc.communicate = AsyncMock(return_value=(stdout, stderr))
        proc.kill = MagicMock()
        proc.wait = AsyncMock(return_value=None)
        return proc

    def test_scrape_returns_markdown_body_on_success(self):
        from mega_research_sub_agent import ObscuraScraper
        body = b"# Hello\n\nSome **markdown** content."
        proc = self._mock_subprocess(0, stdout=body)
        with patch.object(m, "OBSCURA_BIN", "/fake/obscura"), \
             patch.object(m, "OBSCURA_STEALTH", False), \
             patch.object(m, "OBSCURA_TIMEOUT", 20), \
             patch("asyncio.create_subprocess_exec", AsyncMock(return_value=proc)) as exec_mock:
            engine = ObscuraScraper()
            result = self._run(engine.scrape(None, "https://example.com"))

        self.assertEqual(result, body.decode("utf-8"))
        # Verify the CLI was called with the right args
        args, kwargs = exec_mock.call_args
        self.assertEqual(args[0], "/fake/obscura")
        self.assertEqual(args[1], "fetch")
        self.assertEqual(args[2], "https://example.com")
        self.assertIn("--dump", args)
        self.assertIn("markdown", args)
        self.assertIn("--quiet", args)
        self.assertNotIn("--stealth", args)  # default is False

    def test_scrape_caps_output_at_3000_chars(self):
        """Long bodies should be truncated to match JinaScraper's 3000-char cap."""
        from mega_research_sub_agent import ObscuraScraper
        long_body = b"x" * 5000
        proc = self._mock_subprocess(0, stdout=long_body)
        with patch.object(m, "OBSCURA_BIN", "/fake/obscura"), \
             patch.object(m, "OBSCURA_STEALTH", False), \
             patch.object(m, "OBSCURA_TIMEOUT", 20), \
             patch("asyncio.create_subprocess_exec", AsyncMock(return_value=proc)):
            engine = ObscuraScraper()
            result = self._run(engine.scrape(None, "https://example.com"))

        self.assertEqual(len(result), 3000)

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
             patch("asyncio.create_subprocess_exec", AsyncMock(return_value=proc)) as exec_mock:
            engine = ObscuraScraper()
            result = self._run(engine.scrape(None, "https://example.com"))

        self.assertTrue(result.startswith("Failed to scrape"))
        # Subprocess must be killed on timeout so we don't leak a hanging browser
        proc.kill.assert_called()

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


if __name__ == "__main__":
    unittest.main(verbosity=2)
