"""
Unit tests for financial_data.py: ticker detection and period parsing only.

The fetch_charts_parallel and analyze_query functions hit the live Yahoo
Finance API (via yfinance) and require network access. They are exercised
by integration tests against the running server, not here.

Run: cd <repo root> && .venv/bin/python -m pytest tests/ -v
     (or: .venv/bin/python tests/test_financial_data.py)
"""

import os
import sys
import unittest

# Make the parent searchie dir importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import financial_data as fd  # noqa: E402


class TestTickerDetection(unittest.TestCase):
    """Pure-Python detector tests — no network calls."""

    def test_dollar_notation(self):
        # Force-detect path: $TICKER is always extracted (no validation in this test path
        # because we only check that the regex finds it; validation would hit network)
        self.assertIn("AAPL", fd.DOLLAR_TICKER.findall("$AAPL price"))
        self.assertIn("BTC-USD", fd.DOLLAR_TICKER.findall("$BTC-USD chart"))
        self.assertIn("EURUSD=X", fd.DOLLAR_TICKER.findall("what about $EURUSD=X"))

    def test_name_hints(self):
        # Use the hint dictionary directly (no validation)
        # Each tuple: (lowercase hint key, expected ticker value)
        for key, expected_value in [
            ("apple", "AAPL"),
            ("microsoft", "MSFT"),
            ("bitcoin", "BTC-USD"),
            ("ethereum", "ETH-USD"),
            ("tesla", "TSLA"),
            ("s&p 500", "SPY"),
            ("s&p", "SPY"),
            ("euro dollar", "EURUSD=X"),
            ("eur/usd", "EURUSD=X"),
        ]:
            self.assertIn(key, fd.ALL_HINTS, f"missing hint key for {key!r}")
            self.assertEqual(fd.ALL_HINTS[key], expected_value, f"wrong ticker for {key!r}")

    def test_finance_signal_words(self):
        # The signal-word regex is the gate for bare-ticker detection
        for word in ["stock", "ticker", "price", "stocks", "share", "shares", "trading",
                     "compare", "vs", "chart", "today", "yesterday", "month", "year", "YTD"]:
            self.assertRegex(word, fd.FINANCE_SIGNAL_WORDS, f"signal word missing: {word}")

    def test_bare_ticker_regex(self):
        # Without a finance signal word, we shouldn't expect bare tickers to be detected
        # via the full detect_tickers path (validation would be the next step).
        # Here we just verify the regex finds them in the right place.
        result = fd.BARE_TICKER.findall("compare AAPL and MSFT this year")
        self.assertIn("AAPL", result)
        self.assertIn("MSFT", result)

    def test_bare_ticker_with_dashes(self):
        # BRK-B, BTC-USD, EURUSD=X should be captured as single tokens
        for q, expected in [
            ("BRK-B stock", "BRK-B"),
            ("BTC-USD chart", "BTC-USD"),
            ("EURUSD=X price", "EURUSD=X"),
        ]:
            result = fd.BARE_TICKER.findall(q)
            self.assertIn(expected, result, f"failed to extract {expected} from {q!r}")

    def test_stoplist(self):
        # Common false positives
        for word in ["USA", "CIA", "FBI", "CEO", "YTD", "USD", "IPO", "ETF"]:
            self.assertIn(word, fd.TICKER_STOPLIST)


class TestPeriodParsing(unittest.TestCase):
    """Period parser tests — pure Python, no network."""

    def test_today(self):
        days, interval, label = fd.parse_period("SPY stock today")
        self.assertEqual(days, 1)
        self.assertEqual(interval, "5m")
        self.assertIn("intraday", label)

    def test_yesterday(self):
        days, interval, _ = fd.parse_period("AAPL stock yesterday")
        self.assertEqual(days, 2)
        self.assertEqual(interval, "5m")

    def test_last_7_days(self):
        for q in ["AAPL stock last 7 days", "AAPL stock past week", "AAPL stock this week"]:
            days, interval, label = fd.parse_period(q)
            self.assertEqual(days, 7, f"failed for {q!r}")
            self.assertEqual(interval, "1d")

    def test_last_30_days(self):
        for q in ["AAPL stock last 30 days", "AAPL stock this month", "AAPL stock past month"]:
            days, interval, _ = fd.parse_period(q)
            self.assertEqual(days, 30, f"failed for {q!r}")
            self.assertEqual(interval, "1d")

    def test_last_3_months(self):
        days, interval, _ = fd.parse_period("AAPL stock last 3 months")
        self.assertEqual(days, 90)
        self.assertEqual(interval, "1d")

    def test_ytd(self):
        days, interval, label = fd.parse_period("AAPL stock YTD")
        # YTD is dynamic (days since Jan 1); just check it's reasonable
        from datetime import datetime, timezone
        now = datetime.now(timezone.utc)
        expected_min = (now - datetime(now.year, 1, 1, tzinfo=timezone.utc)).days
        self.assertGreaterEqual(days, expected_min - 1)
        self.assertLessEqual(days, expected_min + 1)
        self.assertIn("YTD", label)

    def test_past_2_years(self):
        days, interval, label = fd.parse_period("AAPL stock past 2 years")
        self.assertEqual(days, 730)
        self.assertEqual(interval, "1wk")
        self.assertIn("2 years", label)

    def test_default(self):
        # No time word → 30 day default
        days, interval, label = fd.parse_period("AAPL stock")
        self.assertEqual(days, 30)
        self.assertEqual(interval, "1d")
        self.assertIn("30 days", label)


class TestFormatting(unittest.TestCase):
    """Test the price/volume/change formatters — pure Python."""

    def test_fmt_volume(self):
        self.assertEqual(fd._fmt_volume(1_500), "1.50K")
        self.assertEqual(fd._fmt_volume(2_500_000), "2.50M")
        self.assertEqual(fd._fmt_volume(3_700_000_000), "3.70B")

    def test_fmt_price(self):
        self.assertEqual(fd._fmt_price(189.84, "USD"), "$189.84")
        self.assertEqual(fd._fmt_price(99.99, "EUR"), "€99.99")
        self.assertEqual(fd._fmt_price(1000.0, "GBP"), "£1,000.00")
        self.assertEqual(fd._fmt_price(50.0, "JPY"), "¥50.00")
        # Unknown currency: no symbol
        self.assertEqual(fd._fmt_price(50.0, "XYZ"), "50.00")

    def test_fmt_change(self):
        self.assertEqual(fd._fmt_change(3.85, 2.07), "+2.07%")
        self.assertEqual(fd._fmt_change(-1.50, -0.75), "-0.75%")
        self.assertEqual(fd._fmt_change(0.0, 0.0), "+0.00%")


class TestFormatTickerContext(unittest.TestCase):
    """Test that the context block is well-formed given a fake chart dict."""

    def test_single_chart(self):
        fake_chart = {
            "AAPL": {
                "ticker": "AAPL",
                "name": "Apple Inc.",
                "currency": "USD",
                "exchange": "NMS",
                "period_label": "2026-06-01 to 2026-07-01 (22 sessions)",
                "current_price": 189.84,
                "first_close": 185.99,
                "period_change": 3.85,
                "period_change_pct": 2.07,
                "period_high": 192.50,
                "period_high_date": "2026-06-15",
                "period_low": 181.20,
                "period_low_date": "2026-06-08",
                "avg_volume": 52_300_000,
                "most_volatile_date": "2026-06-12",
                "most_volatile_pct": 2.3,
                "recent_sessions": [
                    {"date": "2026-06-25", "open": 187.40, "high": 188.95, "low": 186.80, "close": 188.20, "volume": 48_100_000},
                ],
                "yahoo_url": "https://finance.yahoo.com/quote/AAPL",
            }
        }
        block = fd.format_ticker_context(fake_chart)
        self.assertIn("=== TICKER DATA: AAPL — Apple Inc. ===", block)
        self.assertIn("$189.84 USD (NMS)", block)
        self.assertIn("$3.85 (+2.07%)", block)
        self.assertIn("Period high: $192.50 on 2026-06-15", block)
        self.assertIn("52.30M", block)
        self.assertIn("https://finance.yahoo.com/quote/AAPL", block)

    def test_empty_charts(self):
        self.assertEqual(fd.format_ticker_context({}), "")


if __name__ == "__main__":
    unittest.main(verbosity=2)
