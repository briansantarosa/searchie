"""Offline regression tests for single-URL reads."""
import ast
import os
import asyncio
from contextlib import ExitStack
from pathlib import Path
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import httpx

# Make the parent searchie dir importable (same bootstrap as the other
# test modules — needed when running `python tests/test_page_reader.py`
# directly from the searchie root).
import sys as _sys
_sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import _bootstrap_env  # noqa: E402,F401  (required LLM env for public-tree runs)

import page_reader as pr
import server
import searchie_utils
import mega_research_sub_agent as mega
from scraper_output import read_bounded, ScraperOutputTooLarge, public_browser_env


URL = "https://example.com/Article?Token=AbC"
CONTENT = "# Heading\n\n" + "Long article paragraph.\n\n" * 250 + "END_OF_PAGE_MARKER"


def result(url=URL):
    return {"mode": "read", "page": {
        "requested_url": url, "final_url": url, "title": "Heading",
        "format": "markdown", "content": CONTENT, "scraper": "obscura",
        "http_status": 200, "truncated": False, "content_chars": len(CONTENT),
        "fetched_at": 1234.0,
    }, "critical_links": [url], "meta": {"llm_used": False, "cached": False}}


class Stream:
    def __init__(self, chunks):
        self.chunks = chunks

    async def read(self, size):
        return self.chunks.pop(0) if self.chunks else b""


class ValidationTests(unittest.TestCase):
    def test_modes_and_url_case(self):
        self.assertEqual(pr.resolve_mode(URL, "auto"), "read")
        self.assertEqual(pr.resolve_mode(URL, "research"), "research")
        self.assertEqual(pr.resolve_mode("Explain " + URL, "auto"), "research")
        self.assertEqual(pr.resolve_mode(URL + " explain", "auto"), "research")
        self.assertEqual(pr.validate_url(URL), URL)
        self.assertEqual(pr.validate_url(URL + "#heading"), URL)
        self.assertNotEqual(pr.validate_url(URL), pr.validate_url(URL.lower()))

    def test_reject_unsupported_and_private_urls(self):
        for url in ("file:///etc/hosts", "ftp://example.com/a", "https://u:p@example.com",
                    "http://localhost/", "http://127.0.0.1/", "http://10.0.0.1/",
                    "http://169.254.169.254/", "http://[::1]/", "http://[ff02::1]/",
                    "http://[::ffff:127.0.0.1]/", "http://[64:ff9b::7f00:1]/",
                    "https://example.com:9999/", "https://example.com/a b", "not a url",
                    "https://example.com/\n", "https://example.com\\@localhost"):
            with self.subTest(url=url), self.assertRaises(pr.PageReadError):
                pr.validate_url(url)

    def test_browser_environment_preserves_network_guards(self):
        with patch.dict(pr.os.environ, {"OBSCURA_ALLOW_PRIVATE_NETWORK": "1", "https_proxy": "unsafe", "HTTP_PROXY": "unsafe"}):
            env = public_browser_env()
            self.assertNotIn("OBSCURA_ALLOW_PRIVATE_NETWORK", env)
            self.assertNotIn("https_proxy", env)
            self.assertNotIn("HTTP_PROXY", env)

    def test_schema_and_sanitizer_keep_page(self):
        response = server.SearchieResponse(**searchie_utils.sanitize_response_keys(result()))
        self.assertEqual(response.page.content, CONTENT)
        self.assertEqual(response.model_dump()["mode"], "read")

    def test_clients_handle_page_without_facts(self):
        # Execute the actual read branch against consumer integrations.
        # House-specific: set SEARCHIE_CONSUMER_FILES (comma-separated paths)
        # to run this against your own client code; skipped otherwise.
        targets = [p for p in os.environ.get("SEARCHIE_CONSUMER_FILES", "").split(",") if p.strip()]
        if not targets:
            self.skipTest("SEARCHIE_CONSUMER_FILES not set (house-specific integration check)")
        for file in targets:
            path = Path(file)
            if not path.exists():
                continue
            tree = ast.parse(path.read_text())
            branches = [node for node in ast.walk(tree) if isinstance(node, ast.If)
                        and ast.unparse(node.test) == "payload.get('mode') == 'read'"]
            self.assertEqual(len(branches), 1)
            fn = ast.parse("def render(payload, query):\n    pass").body[0]
            fn.body = [branches[0]]
            module = ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[]))
            ns = {}
            exec(compile(module, file, "exec"), ns)
            self.assertIn("END_OF_PAGE_MARKER", ns["render"](result(), URL))
            self.assertIn("failed", ns["render"]({"mode": "read", "error": "blocked"}, URL))


class AsyncTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.reader = pr.PageReader()

    async def asyncTearDown(self):
        await self.reader.close()

    async def test_stream_limit_no_partial_success(self):
        self.assertEqual(await read_bounded(Stream([b"123", b"456"]), 10), b"123456")
        with self.assertRaises(ScraperOutputTooLarge):
            await read_bounded(Stream([b"123456", b"123456"]), 10)

    async def test_dns_checked_at_connector_resolution(self):
        resolver = pr.PublicResolver()
        with patch.object(resolver.delegate, "resolve", AsyncMock(return_value=[{"host": "93.184.216.34"}])):
            addresses = await resolver.resolve("example.com", 443)
            self.assertEqual(addresses[0]["host"], "93.184.216.34")
        # Reject the entire answer if any DNS result is private (including mixed answers).
        with patch.object(resolver.delegate, "resolve", AsyncMock(return_value=[
            {"host": "93.184.216.34"}, {"host": "10.0.0.5"}
        ])):
            with self.assertRaises(pr.PageReadError):
                await resolver.resolve("example.com", 443)
        await resolver.close()

    async def test_existing_registry_full_output_and_fallback(self):
        first = MagicMock(name="obscura")
        first.name, first.enabled = "obscura", True
        first.scrape = AsyncMock(return_value=CONTENT)
        second = MagicMock(name="jina")
        second.name, second.enabled = "jina", True
        second.scrape = AsyncMock(return_value=CONTENT)
        with patch.object(pr, "SCRAPERS", [first, second]), \
             patch.object(pr.PublicResolver, "resolve", AsyncMock(return_value=[{"host": "93.184.216.34"}])):
            r = await pr.fetch_page(URL)
            self.assertEqual(r["page"]["content"], CONTENT)
            self.assertEqual(r["page"]["scraper"], "obscura")
            self.assertIsNone(r["page"]["final_url"])
            self.assertIsNone(r["page"]["http_status"])
            self.assertTrue(first.scrape.call_args.kwargs["full"])
            second.scrape.assert_not_called()
            for failure in ("", "  ", "Failed to scrape example: timeout"):
                first.scrape.return_value = failure
                r = await pr.fetch_page(URL)
                self.assertEqual(r["page"]["scraper"], "jina")
                self.assertEqual(r["page"]["content"], CONTENT)
                self.assertTrue(r["meta"]["external_reader_used"])
                self.assertEqual([a["status"] for a in r["meta"]["scraper_attempts"]], ["failed", "ok"])
            second.scrape.reset_mock()
            with patch.object(pr, "ALLOW_JINA", False):
                with self.assertRaises(pr.PageReadError):
                    await pr.fetch_page(URL)
                second.scrape.assert_not_called()
            second.scrape.return_value = "Failed to scrape too"
            with self.assertRaises(pr.PageReadError):
                await pr.fetch_page(URL)

    async def test_obscura_full_subprocess_success_limit_and_cancel(self):
        import sys
        # Use an actual harmless child process to verify pipe draining and cleanup.
        async def launch(*args, **kwargs):
            return await original(sys.executable, "-c", "print('x' * 4000 + 'ENDMARKER')", **kwargs)
        original = asyncio.create_subprocess_exec
        with patch.object(mega.asyncio, "create_subprocess_exec", side_effect=launch):
            text = await mega.ObscuraScraper().scrape(None, URL, full=True)
            # P4: the cleaned output normalizes trailing whitespace, so the
            # byte-fidelity assertion drops the print()'s newline. ENDMARKER
            # intact = no truncation (the actual guarantee).
            self.assertTrue(text.endswith("ENDMARKER"))
            text = await mega.ObscuraScraper().scrape(None, URL, full=True, max_bytes=100)
            self.assertTrue(text.startswith("Failed to scrape"))
            self.assertIn("byte limit", text)
        children = []
        started = asyncio.Event()
        async def launch_slow(*args, **kwargs):
            proc = await original(sys.executable, "-c", "import time; time.sleep(30)", **kwargs)
            children.append(proc)
            started.set()
            return proc
        with patch.object(mega.asyncio, "create_subprocess_exec", side_effect=launch_slow):
            task = asyncio.create_task(mega.ObscuraScraper().scrape(None, URL, full=True))
            await started.wait()
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assertIsNotNone(children[0].returncode)

    async def test_jina_full_and_research_excerpt(self):
        response = MagicMock()
        response.status, response.headers = 200, {}
        response.content = Stream([CONTENT.encode()])
        response.text = AsyncMock(return_value=CONTENT)
        response.__aenter__ = AsyncMock(return_value=response)
        response.__aexit__ = AsyncMock(return_value=False)
        session = MagicMock()
        session.get.return_value = response
        scraper = mega.JinaScraper()
        full = await scraper.scrape(session, URL, full=True)
        self.assertEqual(full, CONTENT)
        self.assertFalse(session.get.call_args.kwargs["allow_redirects"])
        # D1.2: research excerpts are head+windows (~8K); this fixture is
        # ~6.8K chars, so it passes through whole instead of the old [:3000].
        self.assertEqual(await scraper.scrape(session, URL), CONTENT)
        response.content = Stream([CONTENT.encode()])
        limited = await scraper.scrape(session, URL, full=True, max_bytes=100)
        self.assertTrue(limited.startswith("Failed to scrape"))

    async def test_dedup_cache_case_and_byte_budget(self):
        async def fetch(url):
            # The fetch must receive the full validated URL — P2.2 regression
            # guard (key[1] once passed a bare character here).
            self.assertTrue(str(url).startswith("https://"), f"fetch got bad url: {url!r}")
            await asyncio.sleep(0.02)
            return result(url)
        with patch.object(pr, "fetch_page", AsyncMock(side_effect=fetch)) as mock, \
             patch.object(pr, "_acquire_scraper_slot", AsyncMock(return_value=True)), \
             patch.object(pr, "_release_scraper_slot"):
            a, b = await asyncio.gather(self.reader.read(URL), self.reader.read(URL))
            self.assertEqual(mock.await_count, 1)
            self.assertEqual(a["page"]["content"], b["page"]["content"])
            a["page"]["content"] = "mutated"
            c = await self.reader.read(URL)
            self.assertEqual(c["page"]["content"], CONTENT)
            self.assertTrue(c["meta"]["cached"])
            await self.reader.read(URL.lower())
            self.assertEqual(mock.await_count, 2)
            with patch.object(pr, "CACHE_BYTES", 1):
                await self.reader.read(URL + "x")
                self.assertNotIn((URL + "x"), self.reader.cache)
            with patch.object(pr, "CACHE_TTL", 0):
                await self.reader.read(URL)
                self.assertFalse(self.reader.cache)

    async def test_caller_cancel_preserves_shared_work(self):
        started, finish = asyncio.Event(), asyncio.Event()
        async def fetch(url):
            started.set()
            await finish.wait()
            return result(url)
        with patch.object(pr, "fetch_page", AsyncMock(side_effect=fetch)), \
             patch.object(pr, "_acquire_scraper_slot", AsyncMock(return_value=True)), \
             patch.object(pr, "_release_scraper_slot") as release:
            first = asyncio.create_task(self.reader.read(URL))
            await started.wait()
            second = asyncio.create_task(self.reader.read(URL))
            await asyncio.sleep(0)
            first.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await first
            finish.set()
            self.assertEqual((await second)["page"]["content"], CONTENT)
            release.assert_called_once()

    async def test_deadline_releases_slot_and_does_not_cache_errors(self):
        async def slow(url):
            await asyncio.sleep(10)
        with patch.object(pr, "TIMEOUT", 0.01), \
             patch.object(pr, "fetch_page", AsyncMock(side_effect=slow)), \
             patch.object(pr, "_acquire_scraper_slot", AsyncMock(return_value=True)), \
             patch.object(pr, "_release_scraper_slot") as release:
            with self.assertRaises(TimeoutError):
                await self.reader.read(URL)
            release.assert_called_once()
            self.assertFalse(self.reader.cache)
            self.assertFalse(self.reader.tasks)

    async def test_queue_cap_and_shutdown(self):
        started = asyncio.Event()
        async def slow(url):
            started.set()
            await asyncio.sleep(10)
        with patch.object(pr, "MAX_PENDING", 1), \
             patch.object(pr, "fetch_page", AsyncMock(side_effect=slow)), \
             patch.object(pr, "_acquire_scraper_slot", AsyncMock(return_value=True)), \
             patch.object(pr, "_release_scraper_slot") as release:
            first = asyncio.create_task(self.reader.read(URL))
            await started.wait()
            with self.assertRaises(pr.PageReadError):
                await self.reader.read(URL + "different")
            await self.reader.close()
            with self.assertRaises(asyncio.CancelledError):
                await first
            release.assert_called_once()
            self.assertFalse(self.reader.tasks)

    async def test_endpoint_bypasses_research_and_retains_body_on_cache_dedup(self):
        with ExitStack() as stack:
            stack.enter_context(patch.object(server, "_page_reader", self.reader))
            stack.enter_context(patch.object(server, "SEARCHIE_API_TOKEN", None))
            stack.enter_context(patch.object(server._rate_limiter, "acquire", AsyncMock(return_value=True)))
            stack.enter_context(patch.object(pr, "_acquire_scraper_slot", AsyncMock(return_value=True)))
            stack.enter_context(patch.object(pr, "_release_scraper_slot"))
            fetch = stack.enter_context(patch.object(pr, "fetch_page", AsyncMock(return_value=result())))
            research = stack.enter_context(patch.object(server, "run_research", AsyncMock()))
            finance = stack.enter_context(patch.object(server.financial_data, "analyze_query", AsyncMock()))
            agent = stack.enter_context(patch.object(server, "get_agent"))
            transport = httpx.ASGITransport(app=server.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                responses = await asyncio.gather(*[
                    client.post("/chat", json={"sender": "agent", "query": URL}) for _ in range(2)
                ])
                responses.append(await client.post("/chat", json={"sender": "agent", "query": URL}))
                for response in responses:
                    self.assertEqual(response.status_code, 200)
                    self.assertEqual(response.json()["page"]["content"], CONTENT)
                    self.assertFalse(response.json()["meta"]["llm_used"])
                self.assertTrue(responses[-1].json()["meta"]["cached"])
                self.assertEqual(fetch.await_count, 1)
                research.assert_not_called()
                finance.assert_not_called()
                agent.assert_not_called()
                for query in ("http://127.0.0.1", "  "):
                    response = await client.post("/chat", json={"sender": "agent", "query": query})
                    self.assertEqual(response.status_code, 400)
                response = await client.post("/chat", json={"sender": "agent", "query": "not a url", "mode": "read"})
                self.assertEqual(response.status_code, 400)
                with patch.object(server, "SEARCHIE_API_TOKEN", "secret"):
                    response = await client.post("/chat", json={"sender": "agent", "query": URL})
                    self.assertEqual(response.status_code, 401)
                with patch.object(server._rate_limiter, "acquire", AsyncMock(return_value=False)):
                    response = await client.post("/chat", json={"sender": "agent", "query": URL})
                    self.assertEqual(response.status_code, 429)


if __name__ == "__main__":
    unittest.main(verbosity=2)
