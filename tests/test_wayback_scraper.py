"""Tests for the Wayback Machine last-resort scraper (WaybackScraper)."""
import asyncio
import os
import sys
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp

# Make the parent searchie dir importable (same bootstrap as the other
# test modules — needed when running `python tests/test_wayback_scraper.py`
# directly from the searchie root).
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import _bootstrap_env  # noqa: E402,F401  (required LLM env for public-tree runs)

import mega_research_sub_agent as m


class _AsyncContextManager:
    def __init__(self, resp):
        self.resp = resp

    async def __aenter__(self):
        return self.resp

    async def __aexit__(self, *args):
        return False


CDX_ROWS = [
    ["urlkey", "timestamp", "original", "mimetype", "statuscode", "digest", "length"],
    ["com,example)/", "20261001010941", "https://example.com/", "text/html", "200",
     "DIGEST1", "1159"],
    ["com,example)/", "20261001021441", "https://example.com/", "text/html", "200",
     "DIGEST2", "1155"],
    ["com,example)/", "20261001031841", "https://example.com/", "text/html", "200",
     "DIGEST3", "1153"],
]

SNAPSHOT_HTML = (
    "<html><head><style>.x{}</style><script>bad()</script></head><body>"
    "<nav>Site nav</nav>"
    "<article><h1>Wall Street Reality Check</h1>"
    "<p>" + "Nvidia financing paragraph. " * 30 + "</p></article>"
    "<footer>(c) Example</footer></body></html>"
)


def _cdx_response(rows):
    resp = MagicMock()
    resp.status = 200
    resp.raise_for_status.return_value = None
    resp.json = AsyncMock(return_value=rows)
    return resp


def _json_response(payload, status=200):
    resp = MagicMock()
    resp.status = status
    resp.raise_for_status.return_value = None
    resp.json = AsyncMock(return_value=payload)
    return resp


def _html_response(html=SNAPSHOT_HTML):
    resp = MagicMock()
    resp.status = 200
    resp.raise_for_status.return_value = None
    resp.text = AsyncMock(return_value=html)
    # read_bounded (full mode) reads in <=64KB chunks until EOF; a plain
    # AsyncMock(return_value=...) would return the body forever and trip the
    # byte limit, so serve the real chunk sequence then b"".
    encoded = html.encode("utf-8")
    chunks = [encoded[i:i + 65536] for i in range(0, len(encoded), 65536)] or [b""]
    resp.content = MagicMock()
    resp.content.read = AsyncMock(side_effect=chunks + [b""])
    return resp


class _Recorder:
    """Fake session recording every request URL."""

    def __init__(self, responses, repeat_last=False):
        # responses: list of responses served in request order. With
        # repeat_last=True the final response is served repeatedly (SPN2
        # pending polls run until a deadline instead of a fixed count).
        self.responses = list(responses)
        self.urls = []
        self.posts = []
        self.repeat_last = repeat_last

    def _next(self):
        if not self.responses:
            raise AssertionError("no more canned responses")
        if len(self.responses) == 1 and self.repeat_last:
            return self.responses[0]
        return self.responses.pop(0)

    def get(self, url, **kwargs):
        self.urls.append(url)
        return _AsyncContextManager(self._next())

    def post(self, url, **kwargs):
        self.urls.append(url)
        self.posts.append((url, kwargs))
        return _AsyncContextManager(self._next())


class TestHtmlToMarkdown(unittest.TestCase):
    def test_strips_chrome_and_prefers_article(self):
        md = m._wayback_html_to_markdown(SNAPSHOT_HTML)
        self.assertIn("Wall Street Reality Check", md)
        self.assertIn("Nvidia financing paragraph.", md)
        self.assertNotIn("Site nav", md)
        self.assertNotIn("bad()", md)
        self.assertNotIn("(c) Example", md)
        self.assertNotIn("<h1>", md)  # actually markdown, not raw HTML

    def test_falls_back_to_whole_document_when_no_article(self):
        html = "<html><body><p>Just a short body line.</p></body></html>"
        md = m._wayback_html_to_markdown(html)
        self.assertIn("Just a short body line.", md)

    def test_collapses_blank_lines(self):
        self.assertEqual(m._collapse_blank_lines("a\n\n\n\n\nb"), "a\n\nb")

    def test_article_too_short_falls_back_to_body(self):
        # <article> present but under the 200-char content threshold: the
        # conversion should use the whole document instead.
        html = ("<html><body><article>tiny</article>"
                "<p>" + "filler sentence. " * 60 + "</p></body></html>")
        md = m._wayback_html_to_markdown(html)
        self.assertIn("tiny", md)
        self.assertIn("filler sentence.", md)


class TestTimestampFormat(unittest.TestCase):
    def test_full_timestamp(self):
        self.assertEqual(
            m.WaybackScraper._fmt_timestamp("20261001031841"),
            "2026-10-01 03:18:41 UTC",
        )

    def test_partial_timestamp_padded(self):
        self.assertEqual(
            m.WaybackScraper._fmt_timestamp("20261001"),
            "2026-10-01 00:00:00 UTC",
        )


class TestLatestSnapshot(unittest.IsolatedAsyncioTestCase):
    async def test_returns_newest_row(self):
        session = _Recorder([_cdx_response(CDX_ROWS)])
        ts, original = await m.WaybackScraper()._latest_snapshot(session, "https://example.com/")
        self.assertEqual(ts, "20261001031841")  # newest, not first
        self.assertEqual(original, "https://example.com/")
        # Target URL must be percent-encoded in the CDX query.
        cdx_url = session.urls[0]
        self.assertTrue(cdx_url.startswith(m.WAYBACK_CDX_URL))
        self.assertIn("url=https%3A%2F%2Fexample.com%2F", cdx_url)
        self.assertIn("filter=statuscode:200", cdx_url)
        self.assertIn("filter=mimetype:text/html", cdx_url)

    async def test_encodes_query_params_in_target_url(self):
        session = _Recorder([_cdx_response(CDX_ROWS)])
        target = "https://example.com/a?x=1&y=2"
        await m.WaybackScraper()._latest_snapshot(session, target)
        self.assertIn(
            "url=" + "https%3A%2F%2Fexample.com%2Fa%3Fx%3D1%26y%3D2",
            session.urls[0],
        )

    async def test_no_snapshot_raises_value_error(self):
        session = _Recorder([_cdx_response([])])
        with self.assertRaises(ValueError):
            await m.WaybackScraper()._latest_snapshot(session, "https://example.com/")
        # Header-only response is also "no snapshot".
        session = _Recorder([_cdx_response(CDX_ROWS[:1])])
        with self.assertRaises(ValueError):
            await m.WaybackScraper()._latest_snapshot(session, "https://example.com/")


class TestScrape(unittest.IsolatedAsyncioTestCase):
    def _run(self, coro):
        return asyncio.new_event_loop().run_until_complete(coro)

    def test_enabled_by_default_and_env_toggle(self):
        self.assertTrue(m.WaybackScraper().enabled)
        with patch.object(m, "WAYBACK_ENABLED", False):
            self.assertFalse(m.WaybackScraper().enabled)

    async def test_happy_path_prepends_provenance(self):
        session = _Recorder([_cdx_response(CDX_ROWS), _html_response()])
        body = await m.WaybackScraper().scrape(session, "https://example.com/")
        # Second request is the snapshot fetch with the id_ modifier (no toolbar).
        self.assertTrue(
            session.urls[1].startswith(
                "https://web.archive.org/web/20261001031841id_/https://example.com/"
            ),
            session.urls[1],
        )
        self.assertIn("Internet Archive Wayback Machine", body)
        self.assertIn("snapshot 2026-10-01 03:18:41 UTC", body)
        self.assertIn("Wall Street Reality Check", body)

    async def test_research_mode_excerpts_long_bodies(self):
        long_html = ("<html><body><article><p>" + "word " * 4000 + "</p>"
                     "</article></body></html>")
        session = _Recorder([_cdx_response(CDX_ROWS), _html_response(long_html)])
        body = await m.WaybackScraper().scrape(session, "https://example.com/")
        # D1.2: research excerpts are head + focus-scored windows (~8K, aligned
        # with the extractor budget) — no focus given, so a plain front slice.
        self.assertLessEqual(len(body), 8100)

    async def test_no_snapshot_returns_failure_string_without_retry(self):
        session = _Recorder([_cdx_response([])])
        body = await m.WaybackScraper().scrape(session, "https://example.com/")
        self.assertEqual(
            body, "Failed to scrape https://example.com/: no Wayback snapshot available",
        )
        self.assertEqual(len(session.urls), 1, "no snapshot must not be retried")

    async def test_transient_error_is_retried_then_fails(self):
        resp_500 = MagicMock()
        resp_500.status = 500
        resp_500.raise_for_status.side_effect = aiohttp.ClientResponseError(
            request_info=MagicMock(), history=(), status=500, message="boom"
        )
        session = _Recorder([resp_500, resp_500, resp_500])
        body = await m.WaybackScraper().scrape(session, "https://example.com/")
        self.assertTrue(body.startswith("Failed to scrape https://example.com/:"))
        self.assertEqual(len(session.urls), 3, "transient CDX failure should use all retry attempts")


JINA_CAPTCHA_STUB = (
    "Title: reuters.com\n\n"
    "URL Source: https://www.reuters.com/legal/transactional/nvidias-bet/\n\n"
    "Warning: This page maybe requiring CAPTCHA, please make sure you are "
    "authorized to access this page.\n\nMarkdown Content:\n\n"
)


OBS_CLOUDFLARE_STUB = (
    "![](/favicon.ico)\n# www.economist.com\n\n"
    "## Performing security verification\n\n"
    "This website uses a security service to protect against malicious bots.\n\n"
    "## Verification successful. Waiting for www.economist.com to respond\n\n"
    "Ray ID: `a43c9046fe154b39`\nPerformance and Security by "
    "[Cloudflare](https://www.cloudflare.com)\n"
)


class TestCaptchaStub(unittest.TestCase):
    def test_observed_reuters_stub_detected(self):
        self.assertTrue(m._is_bot_wall_stub(JINA_CAPTCHA_STUB))

    def test_observed_economist_cloudflare_stub_detected(self):
        self.assertTrue(m._is_bot_wall_stub(OBS_CLOUDFLARE_STUB))

    def test_long_page_containing_marker_is_not_a_stub(self):
        # A real page that merely mentions the marker in passing, or a long
        # body, must NOT be classified as a stub.
        long_body = "Real article. " * 500 + m._BOT_WALL_MARKERS[0]
        self.assertFalse(m._is_bot_wall_stub(long_body))

    def test_marker_deep_in_long_body_not_a_stub(self):
        # Marker inside the first 800 chars but body exceeds the stub cap.
        body = m._BOT_WALL_MARKERS[3] + "\n" + "Real article. " * 500
        self.assertFalse(m._is_bot_wall_stub(body))

    def test_short_page_without_marker_is_not_a_stub(self):
        self.assertFalse(m._is_bot_wall_stub("Title: example.com\n\nShort body."))

    async def test_jina_scraper_fails_on_stub_not_retries(self):
        session = _Recorder([_html_response(JINA_CAPTCHA_STUB)])
        body = await m.JinaScraper().scrape(session, "https://www.reuters.com/x")
        self.assertEqual(
            body,
            "Failed to scrape https://www.reuters.com/x: "
            "target served a CAPTCHA wall (Jina blocked)",
        )
        self.assertEqual(len(session.urls), 1, "stub must not be retried")

    async def test_obscura_scraper_fails_on_cloudflare_stub(self):
        with patch.object(m, "OBSCURA_BIN", "/bin/cat"), \
             patch.object(m, "OBSCURA_STEALTH", False), \
             patch("mega_research_sub_agent.asyncio.create_subprocess_exec") as fake_exec:
            proc = MagicMock()
            proc.returncode = 0
            proc.communicate = AsyncMock(return_value=(OBS_CLOUDFLARE_STUB.encode(), b""))
            fake_exec.return_value = proc
            body = await m.ObscuraScraper().scrape(MagicMock(), "https://www.economist.com/x")
        self.assertIn("Failed to scrape", body)
        self.assertIn("bot-wall challenge page", body)


class TestChainIntegration(unittest.IsolatedAsyncioTestCase):
    """page_reader.fetch_page should reach Wayback when obscura+jina fail."""

    async def test_fetch_page_falls_back_to_wayback(self):
        import page_reader as pr

        obscura = MagicMock()
        obscura.name = "obscura"
        obscura.enabled = True
        obscura.scrape = AsyncMock(return_value="Failed to scrape u: timed out")
        jina = MagicMock()
        jina.name = "jina"
        jina.enabled = True
        jina.scrape = AsyncMock(return_value="Failed to scrape u: captcha")
        wayback = MagicMock()
        wayback.name = "wayback"
        wayback.enabled = True
        wayback.scrape = AsyncMock(return_value="# Article\n\nReal content. " * 10)

        with patch.object(pr, "SCRAPERS", [obscura, jina, wayback]), \
             patch.object(pr, "validate_url", side_effect=lambda u: u):
            result = await pr.fetch_page("https://example.com/article")

        self.assertEqual(result["page"]["scraper"], "wayback")
        self.assertIn("Real content.", result["page"]["content"])
        statuses = {a["scraper"]: a["status"] for a in result["meta"]["scraper_attempts"]}
        self.assertEqual(statuses, {"obscura": "failed", "jina": "failed", "wayback": "ok"})
        obscura.scrape.assert_awaited_once()
        jina.scrape.assert_awaited_once()

    async def test_fetch_page_reuters_incident_path(self):
        """The exact 2026-10-01 Reuters path: obscura whitespace, jina returns
        its CAPTCHA stub with HTTP 200 — chain must fall through to wayback."""
        import page_reader as pr

        obscura = MagicMock()
        obscura.name = "obscura"
        obscura.enabled = True
        obscura.scrape = AsyncMock(return_value="\n")
        jina = MagicMock()
        jina.name = "jina"
        jina.enabled = True
        # JinaScraper itself classifies the stub as failure (covered by
        # TestCaptchaStub); the mock reflects that post-change contract.
        jina.scrape = AsyncMock(
            return_value="Failed to scrape https://www.reuters.com/article: "
                         "target served a CAPTCHA wall (Jina blocked)",
        )
        wayback = MagicMock()
        wayback.name = "wayback"
        wayback.enabled = True
        wayback.scrape = AsyncMock(
            return_value="# Archived article\n\nReal wall-street content. " * 10,
        )

        with patch.object(pr, "SCRAPERS", [obscura, jina, wayback]), \
             patch.object(pr, "validate_url", side_effect=lambda u: u):
            result = await pr.fetch_page("https://www.reuters.com/article")

        self.assertEqual(result["page"]["scraper"], "wayback")
        statuses = {a["scraper"]: a["status"] for a in result["meta"]["scraper_attempts"]}
        self.assertEqual(statuses, {"obscura": "failed", "jina": "failed", "wayback": "ok"})

    async def test_fetch_page_all_scrapers_fail(self):
        import page_reader as pr

        fail = MagicMock()
        fail.name = "wayback"
        fail.enabled = True
        fail.scrape = AsyncMock(return_value="Failed to scrape u: no Wayback snapshot available")

        with patch.object(pr, "SCRAPERS", [fail]), \
             patch.object(pr, "validate_url", side_effect=lambda u: u):
            with self.assertRaises(pr.PageReadError) as ctx:
                await pr.fetch_page("https://example.com/article")
        self.assertIn("no Wayback snapshot available", str(ctx.exception))


class TestSpn2Rescue(unittest.IsolatedAsyncioTestCase):
    """SPN2 on-demand capture: read mode only, keys required, retry pattern."""

    def setUp(self):
        m._SPN_RECENT.clear()
        self._patchers = [
            patch.object(m, "SPN_POLL_INTERVAL", 0.01),
            patch.object(m, "SPN_ACCESS_KEY", "test-access-key"),
            patch.object(m, "SPN_SECRET_KEY", "test-secret-key"),
            patch.object(m, "SPN_ENABLED", True),
        ]
        for p in self._patchers:
            p.start()
            self.addCleanup(p.stop)

    def _empty_cdx(self):
        return _cdx_response(CDX_ROWS[:1])

    async def test_research_mode_never_triggers_spn(self):
        session = _Recorder([self._empty_cdx()])
        with self.assertRaises(ValueError) as ctx:
            await m.WaybackScraper()._latest_snapshot(session, "https://example.com/")
        self.assertEqual(str(ctx.exception), "no Wayback snapshot available")
        self.assertEqual(session.posts, [], "research sweeps must not request captures")

    async def test_missing_keys_disables_rescue_in_read_mode(self):
        with patch.object(m, "SPN_ACCESS_KEY", ""):
            session = _Recorder([self._empty_cdx()])
            with self.assertRaises(ValueError) as ctx:
                await m.WaybackScraper()._latest_snapshot(
                    session, "https://example.com/", full=True)
        self.assertEqual(str(ctx.exception), "no Wayback snapshot available")
        self.assertEqual(session.posts, [])

    async def test_env_gate_disables_rescue(self):
        with patch.object(m, "SPN_ENABLED", False):
            session = _Recorder([self._empty_cdx()])
            with self.assertRaises(ValueError):
                await m.WaybackScraper()._latest_snapshot(
                    session, "https://example.com/", full=True)
        self.assertEqual(session.posts, [])

    async def test_spn_success_returns_fresh_snapshot(self):
        session = _Recorder([
            self._empty_cdx(),
            _json_response({"url": "https://example.com/",
                            "job_id": "spn2-abc123"}),
            _json_response({"status": "pending", "job_id": "spn2-abc123"}),
            _json_response({"status": "success", "job_id": "spn2-abc123",
                            "timestamp": "20261001162529", "http_status": 200}),
        ])
        ts, original = await m.WaybackScraper()._latest_snapshot(
            session, "https://example.com/", full=True)
        self.assertEqual(ts, "20261001162529")
        self.assertEqual(original, "https://example.com/")
        post_url, post_kwargs = session.posts[0]
        self.assertEqual(post_url, m.SPN_SAVE_URL)
        self.assertEqual(post_kwargs["data"], {"url": "https://example.com/"})
        self.assertTrue(post_kwargs["headers"]["Authorization"].startswith("LOW test-access-key:"))
        self.assertIn("save/status/spn2-abc123", session.urls[-1])

    async def test_spn_error_status_surfaces_message(self):
        session = _Recorder([
            self._empty_cdx(),
            _json_response({"url": "https://example.com/", "job_id": "spn2-err"}),
            _json_response({"status": "error", "job_id": "spn2-err",
                            "message": "The target server requires "
                                       "authentication (HTTP status=401)"}),
        ])
        with self.assertRaises(ValueError) as ctx:
            await m.WaybackScraper()._latest_snapshot(
                session, "https://example.com/", full=True)
        self.assertIn("SPN2 capture failed:", str(ctx.exception))
        self.assertIn("HTTP status=401", str(ctx.exception))

    async def test_spn_pending_times_out_with_retry_hint(self):
        with patch.object(m, "SPN_CAPTURE_WAIT", 0.2):
            session = _Recorder([
                self._empty_cdx(),
                _json_response({"url": "https://example.com/", "job_id": "spn2-slow"}),
                _json_response({"status": "pending", "job_id": "spn2-slow"}),
            ], repeat_last=True)
            with self.assertRaises(ValueError) as ctx:
                await m.WaybackScraper()._latest_snapshot(
                    session, "https://example.com/", full=True)
        self.assertIn("still running", str(ctx.exception))
        self.assertIn("retry in a minute", str(ctx.exception))

    async def test_spn_rejected_inline_without_job_id(self):
        # Verified live: per-URL daily capture caps reject the POST itself
        # with status:error + message and NO job_id.
        session = _Recorder([
            self._empty_cdx(),
            _json_response({"status": "error",
                            "status_ext": "error:too-many-daily-captures",
                            "message": "This URL has been already captured "
                                       "5 times today"}),
        ])
        with self.assertRaises(ValueError) as ctx:
            await m.WaybackScraper()._latest_snapshot(
                session, "https://example.com/", full=True)
        self.assertIn("SPN2 rejected the capture request", str(ctx.exception))
        self.assertIn("5 times today", str(ctx.exception))
        self.assertEqual(len(session.urls), 2, "no job -> no status polling")

    async def test_spn_unauthorized_post_is_terminal(self):
        resp_401 = MagicMock()
        resp_401.status = 401
        resp_401.raise_for_status.return_value = None
        resp_401.json = AsyncMock(return_value={})
        session = _Recorder([self._empty_cdx(), resp_401])
        with self.assertRaises(ValueError) as ctx:
            await m.WaybackScraper()._latest_snapshot(
                session, "https://example.com/", full=True)
        self.assertIn("unauthorized", str(ctx.exception))

    async def test_spn_success_without_timestamp_falls_back_to_cdx(self):
        session = _Recorder([
            self._empty_cdx(),
            _json_response({"url": "https://example.com/", "job_id": "spn2-nots"}),
            _json_response({"status": "success", "job_id": "spn2-nots"}),
            _cdx_response(CDX_ROWS),
        ])
        ts, _ = await m.WaybackScraper()._latest_snapshot(
            session, "https://example.com/", full=True)
        self.assertEqual(ts, "20261001031841", "CDX fallback returns newest row")

    async def test_spn_cooldown_prevents_double_request(self):
        with patch.object(m, "SPN_CAPTURE_WAIT", 0.2):
            first = _Recorder([
                self._empty_cdx(),
                _json_response({"url": "https://example.com/", "job_id": "spn2-slow"}),
                _json_response({"status": "pending", "job_id": "spn2-slow"}),
            ], repeat_last=True)
            with self.assertRaises(ValueError):
                await m.WaybackScraper()._latest_snapshot(
                    first, "https://example.com/", full=True)
            self.assertEqual(len(first.posts), 1)
            second = _Recorder([self._empty_cdx()])
            with self.assertRaises(ValueError) as ctx:
                await m.WaybackScraper()._latest_snapshot(
                    second, "https://example.com/", full=True)
        self.assertIn("was just requested", str(ctx.exception))
        self.assertEqual(second.posts, [], "cooldown must suppress a second POST")

    async def test_full_read_spn_rescue_end_to_end(self):
        """scrape(full=True): CDX empty -> SPN capture -> fresh snapshot read."""
        session = _Recorder([
            self._empty_cdx(),
            _json_response({"url": "https://example.com/", "job_id": "spn2-e2e"}),
            _json_response({"status": "pending", "job_id": "spn2-e2e"}),
            _json_response({"status": "success", "job_id": "spn2-e2e",
                            "timestamp": "20261001162529"}),
            _html_response(),
        ])
        body = await m.WaybackScraper().scrape(session, "https://example.com/", full=True)
        self.assertIn("Internet Archive Wayback Machine", body)
        self.assertIn("snapshot 2026-10-01 16:25:29 UTC", body)
        self.assertIn("Wall Street Reality Check", body)
        self.assertTrue(session.urls[2].startswith(m.SPN_STATUS_URL))


class TestCleanHtmlToMarkdownP4(unittest.TestCase):
    """P4 (2026-11-25): the shared cleaner's text-share rule and the
    thin-fallback split between the archived-copy path (fallback) and live
    read-mode Obscura (raise, chain falls through)."""

    def _page(self, article_html: str, chrome_paragraphs: int = 30) -> str:
        chrome = "".join(
            f"<p>Chrome filler sentence number {i} with some words.</p>"
            for i in range(chrome_paragraphs)
        )
        return (
            "<html><head><title>T</title></head><body>"
            f"<nav><a href='/1'>Home</a> <a href='/2'>Archive</a></nav>"
            f"{chrome}"
            f"<article>{article_html}</article>"
            "<footer>(c) Example</footer></body></html>"
        )

    def test_article_body_rich_enough_is_extracted(self):
        html = self._page("<h2>Real</h2>" + "<p>Real article content sentence. </p>" * 40)
        md = m._clean_html_to_markdown(html, thin_fallback_to_document=False)
        self.assertIn("Real article content sentence.", md)
        self.assertNotIn("Chrome filler", md)
        self.assertNotIn("(c) Example", md)

    def test_article_thin_relative_to_chrome_falls_back(self):
        # A 2-sentence "article" on a chrome-heavy page: its text share is
        # way below min_text_share, so the cleaner must NOT adopt it.
        html = self._page("<p>Two thin sentences only.</p>", chrome_paragraphs=40)
        md = m._clean_html_to_markdown(html, thin_fallback_to_document=True)
        # Archive path: whole-document fallback (content preserved).
        self.assertIn("Two thin sentences only.", md)
        self.assertIn("Chrome filler", md)
        # Live path: same input RAISES (chain falls through to next scraper).
        with self.assertRaises(ValueError):
            m._clean_html_to_markdown(html, thin_fallback_to_document=False)

    def test_article_absent_live_path_raises_when_residue_thin(self):
        # No <article>/<main> at all: whole-document conversion is the only
        # option; when even that is under 200 chars, the live path raises.
        html = "<html><body><p>tiny</p></body></html>"
        with self.assertRaises(ValueError):
            m._clean_html_to_markdown(html, thin_fallback_to_document=False)

    def test_article_dominant_share_adopted_even_if_not_huge(self):
        # Small page, but the article IS the page (well above 15% share):
        # adopted without hesitation.
        html = self._page("<p>" + "Dominant article text. " * 30 + "</p>", chrome_paragraphs=2)
        md = m._clean_html_to_markdown(html, thin_fallback_to_document=False)
        self.assertIn("Dominant article text.", md)
        self.assertNotIn("Chrome filler", md)


if __name__ == "__main__":
    unittest.main()
