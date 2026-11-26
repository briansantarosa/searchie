"""Tests for the archive.today fallback scraper (ArchiveTodayScraper)."""
import asyncio
import os
import sys
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp

# Make the parent searchie dir importable (same bootstrap as the other
# test modules — needed when running `python tests/test_archive_today_scraper.py`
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


def _redirect_response(location, status=302):
    resp = MagicMock()
    resp.status = status
    resp.raise_for_status.return_value = None
    resp.headers = {"Location": location}
    resp.text = AsyncMock(return_value="")
    return resp


def _html_response(html, status=200):
    resp = MagicMock()
    resp.status = status
    resp.raise_for_status.return_value = None
    resp.text = AsyncMock(return_value=html)
    # _newest_snapshot drains guard pages with resp.read(); read_bounded
    # (full mode) reads in <=64KB chunks until EOF — a plain
    # AsyncMock(return_value=...) would return the body forever and trip the
    # byte limit, so serve the real chunk sequence then b"".
    encoded = html.encode("utf-8")
    chunks = [encoded[i:i + 65536] for i in range(0, len(encoded), 65536)] or [b""]
    resp.read = AsyncMock(return_value=encoded)
    resp.content = MagicMock()
    resp.content.read = AsyncMock(side_effect=chunks + [b""])
    return resp


def _guard_response(html, status=429):
    resp = _html_response(html, status=status)
    return resp


AT_SNAPSHOT_HTML = (
    "<html><head><meta charset='utf-8'><script>adtracker()</script></head><body>"
    '<div id="HEADER"><table><tr><td>Saved from</td>'
    '<td><form action="/search/"><input name="q" value="https://www.reuters.com/x">'
    "</form></td></tr></table>All snapshots from host example.com</div>"
    '<div id="CONTENT"><div class="html1"><div class="html">'
    "<article><h1>Market rout deepens</h1>"
    "<p>" + "Reuters reported that markets slid. " * 40 + "</p></article>"
    "</div></div></div>"
    "</body></html>"
)

AT_CAPTCHA_HTML = (
    "<!DOCTYPE html><html><head><title>archive.ph</title></head><body>"
    "One more step Please complete the security check to access</body></html>"
)

REAL_LOCATION = "https://archive.ph/20260614032124/https://www.reuters.com/markets/"
SENTINEL_LOCATION = "https://archive.ph/20351231145959/http://example.com/"


class _Recorder:
    """Fake session recording every request URL."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.urls = []

    def get(self, url, **kwargs):
        self.urls.append(url)
        return _AsyncContextManager(self.responses.pop(0))


class TestHtmlExtraction(unittest.TestCase):
    def test_strips_viewer_chrome_and_keeps_captured_content(self):
        md = m._archivetoday_html_to_markdown(AT_SNAPSHOT_HTML)
        self.assertIn("Market rout deepens", md)
        self.assertIn("Reuters reported that markets slid.", md)
        self.assertNotIn("Saved from", md)
        self.assertNotIn("All snapshots from host", md)
        self.assertNotIn("adtracker()", md)
        self.assertNotIn("<h1>", md)  # converted, not raw HTML

    def test_falls_back_to_content_without_article(self):
        html = ('<html><body><div id="HEADER">toolbar</div>'
                '<div id="CONTENT"><div class="html"><p>Plain captured text.</p>'
                "</div></div></body></html>")
        md = m._archivetoday_html_to_markdown(html)
        self.assertIn("Plain captured text.", md)
        self.assertNotIn("toolbar", md)


class TestNewestSnapshot(unittest.IsolatedAsyncioTestCase):
    async def test_real_timestamp_redirect_is_parsed(self):
        session = _Recorder([_redirect_response(REAL_LOCATION)])
        snapshot_url, ts = await m.ArchiveTodayScraper()._newest_snapshot(
            session, "https://www.reuters.com/markets/")
        self.assertEqual(snapshot_url, REAL_LOCATION)
        self.assertEqual(ts, "20260614032124")
        # no_redirects on the /newest/ lookup: the 302 must be read, not followed
        self.assertTrue(session.urls[0].startswith("https://archive.ph/newest/"))

    async def test_sentinel_timestamp_means_never_archived(self):
        # Observed live: unarchived URLs redirect to the far-future
        # placeholder instead of 404-ing.
        session = _Recorder([_redirect_response(SENTINEL_LOCATION)])
        with self.assertRaises(ValueError) as ctx:
            await m.ArchiveTodayScraper()._newest_snapshot(
                session, "https://example.com/")
        self.assertEqual(str(ctx.exception), "no archive.today snapshot available")
        self.assertEqual(len(session.urls), 1, "terminal: no snapshot page fetch, no mirror walk")

    async def test_404_newest_means_never_archived(self):
        # Observed live 2026-10-01 on a never-archived Reuters article URL:
        # some mirrors 404 /newest/ instead of using the 2035 sentinel.
        # Must be terminal ("no snapshot"), not a retried HTTP error.
        resp_404 = MagicMock()
        resp_404.status = 404
        resp_404.headers = {}
        resp_404.raise_for_status.side_effect = aiohttp.ClientResponseError(
            request_info=MagicMock(), history=(), status=404, message="Not Found"
        )
        resp_404.read = AsyncMock(return_value=b"")
        resp_404.text = AsyncMock(return_value="")
        session = _Recorder([resp_404])
        with self.assertRaises(ValueError) as ctx:
            await m.ArchiveTodayScraper()._newest_snapshot(
                session, "https://www.reuters.com/legal/transactional/nvidias-bet/")
        self.assertEqual(str(ctx.exception), "no archive.today snapshot available")
        self.assertEqual(len(session.urls), 1, "terminal: must not be retried")

    async def test_guard_on_first_mirror_falls_through_to_second(self):
        session = _Recorder([
            _guard_response(AT_CAPTCHA_HTML, status=429),
            _redirect_response(REAL_LOCATION),
        ])
        with patch.object(m, "ARCHIVETODAY_MIRRORS", ["archive.ph", "archive.today"]):
            snapshot_url, ts = await m.ArchiveTodayScraper()._newest_snapshot(
                session, "https://www.reuters.com/markets/")
        self.assertEqual(ts, "20260614032124")
        self.assertIn("archive.today/newest/", session.urls[1])

    async def test_guard_on_all_mirrors_raises_captcha_error(self):
        session = _Recorder([
            _guard_response(AT_CAPTCHA_HTML, status=429),
            _guard_response(AT_CAPTCHA_HTML, status=429),
        ])
        with patch.object(m, "ARCHIVETODAY_MIRRORS", ["archive.ph", "archive.today"]):
            with self.assertRaises(ValueError) as ctx:
                await m.ArchiveTodayScraper()._newest_snapshot(
                    session, "https://www.reuters.com/markets/")
        self.assertIn("CAPTCHA wall", str(ctx.exception))

    async def test_unexpected_redirect_raises_guard(self):
        session = _Recorder([_redirect_response("https://archive.ph/somewhere/else")])
        with self.assertRaises(ValueError) as ctx:
            await m.ArchiveTodayScraper()._newest_snapshot(
                session, "https://example.com/")
        self.assertIn("unexpected /newest/ redirect", str(ctx.exception))

    async def test_plain_5xx_raises_client_error(self):
        resp_500 = MagicMock()
        resp_500.status = 500
        resp_500.raise_for_status.side_effect = aiohttp.ClientResponseError(
            request_info=MagicMock(), history=(), status=500, message="boom"
        )
        resp_500.headers = {}
        resp_500.text = AsyncMock(return_value="")
        session = _Recorder([resp_500])
        with self.assertRaises(aiohttp.ClientResponseError):
            await m.ArchiveTodayScraper()._newest_snapshot(
                session, "https://example.com/")


class TestScrape(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self._patcher = patch.object(m, "ARCHIVETODAY_MIRRORS", ["archive.ph"])
        self._patcher.start()
        self.addCleanup(self._patcher.stop)

    async def test_happy_path_prepends_provenance(self):
        session = _Recorder([_redirect_response(REAL_LOCATION), _html_response(AT_SNAPSHOT_HTML)])
        body = await m.ArchiveTodayScraper().scrape(session, "https://www.reuters.com/markets/")
        self.assertTrue(session.urls[1].startswith(
            "https://archive.ph/20260614032124/https://www.reuters.com/markets/"),
            session.urls[1])
        self.assertIn("retrieved from archive.today", body)
        self.assertIn("snapshot 2026-06-14 03:21:24 UTC", body)
        self.assertIn("Market rout deepens", body)

    async def test_research_mode_excerpts_long_bodies(self):
        long_html = ('<html><body><div id="CONTENT"><article><p>' + "word " * 4000 +
                     "</p></article></div></body></html>")
        session = _Recorder([_redirect_response(REAL_LOCATION), _html_response(long_html)])
        body = await m.ArchiveTodayScraper().scrape(session, "https://example.com/")
        # D1.2: research excerpts are head + focus-scored windows (~8K);
        # no focus given, so a plain front slice.
        self.assertLessEqual(len(body), 8100)

    async def test_full_mode_returns_whole_content(self):
        long_html = ('<html><body><div id="CONTENT"><article><p>' + "word " * 4000 +
                     "</p></article></div></body></html>")
        session = _Recorder([_redirect_response(REAL_LOCATION), _html_response(long_html)])
        body = await m.ArchiveTodayScraper().scrape(session, "https://example.com/", full=True)
        self.assertGreater(len(body), 6000)

    async def test_captcha_snapshot_page_is_honest_failure_without_retry(self):
        session = _Recorder([
            _redirect_response(REAL_LOCATION),
            _guard_response(AT_CAPTCHA_HTML, status=429),
        ])
        body = await m.ArchiveTodayScraper().scrape(session, "https://www.reuters.com/markets/")
        self.assertEqual(
            body,
            "Failed to scrape https://www.reuters.com/markets/: "
            "archive.today served a CAPTCHA wall",
        )
        self.assertEqual(len(session.urls), 2, "bot-wall must not be retried")

    async def test_deep_marker_captcha_page_is_classified(self):
        # Live-observed 2026-10-01: the real reCAPTCHA interstitial is ~59KB,
        # with the marker buried at char ~7000 behind inline styles. A head
        # slice ([:2000]) misses it and would misreport a plain HTTP refusal.
        deep = "<html><head><style>" + "a{b:c};" * 1000 + "</style></head><body>" \
               "One more step Please complete the security check to access" \
               "</body></html>"
        self.assertGreater(deep.find("Please complete the security check"), 2000)
        session = _Recorder([
            _redirect_response(REAL_LOCATION),
            _guard_response(deep, status=429),
        ])
        body = await m.ArchiveTodayScraper().scrape(session, "https://www.reuters.com/markets/")
        self.assertIn("archive.today served a CAPTCHA wall", body)

    async def test_no_snapshot_returns_failure_string_without_retry(self):
        session = _Recorder([_redirect_response(SENTINEL_LOCATION)])
        body = await m.ArchiveTodayScraper().scrape(session, "https://example.com/")
        self.assertEqual(
            body,
            "Failed to scrape https://example.com/: no archive.today snapshot available",
        )
        self.assertEqual(len(session.urls), 1)

    async def test_guard_on_mirror_walks_fallback_mirror(self):
        session = _Recorder([
            _guard_response(AT_CAPTCHA_HTML, status=429),
            _redirect_response(REAL_LOCATION),
            _html_response(AT_SNAPSHOT_HTML),
        ])
        with patch.object(m, "ARCHIVETODAY_MIRRORS", ["archive.ph", "archive.today"]):
            body = await m.ArchiveTodayScraper().scrape(session, "https://www.reuters.com/markets/")
        self.assertIn("Market rout deepens", body)
        self.assertEqual(len(session.urls), 3)

    async def test_enabled_respects_env_and_mirror_list(self):
        self.assertTrue(m.ArchiveTodayScraper().enabled)
        with patch.object(m, "ARCHIVETODAY_ENABLED", False):
            self.assertFalse(m.ArchiveTodayScraper().enabled)
        with patch.object(m, "ARCHIVETODAY_MIRRORS", []):
            self.assertFalse(m.ArchiveTodayScraper().enabled)


class TestChainIntegration(unittest.IsolatedAsyncioTestCase):
    """page_reader.fetch_page: archivetoday sits between jina and wayback."""

    def _scraper_mock(self, name, result):
        s = MagicMock()
        s.name = name
        s.enabled = True
        s.scrape = AsyncMock(return_value=result)
        return s

    async def test_fetch_page_prefers_fresher_archivetoday_copy(self):
        import page_reader as pr

        obscura = self._scraper_mock("obscura", "Failed to scrape u: timed out")
        jina = self._scraper_mock("jina", "Failed to scrape u: captcha")
        archivetoday = self._scraper_mock("archivetoday", "# Archived\n\nFresh same-day content. " * 10)
        wayback = self._scraper_mock("wayback", "# Archived\n\nOlder wayback content. " * 10)

        with patch.object(pr, "SCRAPERS", [obscura, jina, archivetoday, wayback]), \
             patch.object(pr, "validate_url", side_effect=lambda u: u):
            result = await pr.fetch_page("https://www.reuters.com/article")

        self.assertEqual(result["page"]["scraper"], "archivetoday")
        self.assertIn("Fresh same-day content.", result["page"]["content"])
        statuses = {a["scraper"]: a["status"] for a in result["meta"]["scraper_attempts"]}
        self.assertEqual(statuses, {"obscura": "failed", "jina": "failed",
                                    "archivetoday": "ok"})
        wayback.scrape.assert_not_awaited()

    async def test_fetch_page_falls_through_to_wayback(self):
        import page_reader as pr

        obscura = self._scraper_mock("obscura", "Failed to scrape u: timed out")
        jina = self._scraper_mock("jina", "Failed to scrape u: captcha")
        archivetoday = self._scraper_mock(
            "archivetoday",
            "Failed to scrape u: archive.today served a CAPTCHA wall")
        wayback = self._scraper_mock("wayback", "# Archived\n\nReal content. " * 10)

        with patch.object(pr, "SCRAPERS", [obscura, jina, archivetoday, wayback]), \
             patch.object(pr, "validate_url", side_effect=lambda u: u):
            result = await pr.fetch_page("https://www.reuters.com/article")

        self.assertEqual(result["page"]["scraper"], "wayback")
        self.assertIn("archive.today served a CAPTCHA wall",
                      str(result["meta"]["scraper_attempts"]))


if __name__ == "__main__":
    unittest.main()
