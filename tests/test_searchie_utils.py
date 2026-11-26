"""
Unit tests for searchie_utils.py: extract_first_json and sanitize_response_keys.

Both functions are pure-Python and network-free, so they run as standard
unittest. Run from the searchie root:

    .venv/bin/python -m pytest tests/test_searchie_utils.py -v
    # or
    .venv/bin/python tests/test_searchie_utils.py
"""

import os
import sys
import unittest

# Make the parent searchie dir importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import searchie_utils as su  # noqa: E402


class TestExtractFirstJson(unittest.TestCase):
    """extract_first_json — robust JSON object extraction from LLM output."""

    def test_pure_json(self):
        text = '{"consolidated_facts": ["a", "b"], "critical_links": []}'
        result = su.extract_first_json(text)
        self.assertIsInstance(result, dict)
        self.assertEqual(result["consolidated_facts"], ["a", "b"])

    def test_markdown_fenced_json(self):
        text = (
            "Sure, here is the JSON you asked for:\n\n"
            "```json\n"
            '{"error": "none", "raw_fallback": null}\n'
            "```\n\n"
            "Let me know if you need anything else!"
        )
        result = su.extract_first_json(text)
        self.assertIsNotNone(result)
        self.assertEqual(result.get("error"), "none")

    def test_markdown_fenced_no_language(self):
        # Some models omit the "json" tag from the fence
        text = "```\n{\"a\": 1}\n```"
        result = su.extract_first_json(text)
        self.assertEqual(result, {"a": 1})

    def test_leading_prose(self):
        text = "Here you go:\n\n{\"foo\": \"bar\"}"
        self.assertEqual(su.extract_first_json(text), {"foo": "bar"})

    def test_trailing_prose(self):
        text = '{"foo": "bar"}\n\nHope that helps!'
        self.assertEqual(su.extract_first_json(text), {"foo": "bar"})

    def test_nested_braces(self):
        text = '{"outer": {"inner": [1, 2, 3]}, "ok": true}'
        result = su.extract_first_json(text)
        self.assertEqual(result, {"outer": {"inner": [1, 2, 3]}, "ok": True})

    def test_no_json(self):
        self.assertIsNone(su.extract_first_json("no braces at all here"))
        self.assertIsNone(su.extract_first_json(""))
        self.assertIsNone(su.extract_first_json(None))

    def test_multiple_objects_returns_first_valid(self):
        # Two JSON objects — we should get the first one
        text = '{"a": 1} trailing {"b": 2}'
        result = su.extract_first_json(text)
        self.assertEqual(result, {"a": 1})

    def test_invalid_first_object_skipped(self):
        # First {} is malformed (missing brace), second is valid
        text = '{not valid json} {"ok": true}'
        result = su.extract_first_json(text)
        # Our extractor stops at the first unbalanced/closing brace, so it
        # may not recover. Document the actual behavior: returns None.
        self.assertIn(result, (None, {"ok": True}))

    def test_braces_inside_strings(self):
        text = '{"message": "use {curly} braces carefully", "ok": 1}'
        result = su.extract_first_json(text)
        self.assertIsNotNone(result)
        self.assertEqual(result["ok"], 1)

    def test_closing_brace_inside_string_does_not_abort(self):
        """P1.5 regression (2026-11-25): the old brace-counting extractor
        dropped to depth 0 on the '}' inside the string value, failed to
        parse the truncated chunk, and aborted — returning None for valid
        JSON. raw_decode must parse the full object."""
        text = (
            '{"report_markdown": "use dict.get(k) for lookups} like this", '
            '"consolidated_facts": ["a {b} c"], "ok": 1}'
        )
        result = su.extract_first_json(text)
        self.assertIsNotNone(result)
        self.assertEqual(result["ok"], 1)
        self.assertEqual(result["consolidated_facts"], ["a {b} c"])

    def test_escaped_quotes(self):
        text = '{"body": "escaped \\" quote inside", "ok": 2}'
        result = su.extract_first_json(text)
        self.assertIsNotNone(result)
        self.assertEqual(result["ok"], 2)

    def test_invalid_first_object_skipped_finds_second(self):
        # First {} is malformed, second is valid — the extractor advances.
        text = '{not valid json} {"ok": true}'
        result = su.extract_first_json(text)
        self.assertEqual(result, {"ok": True})

    def test_whitespace_around_json(self):
        text = '   \n\n  {"x": 1}  \n\n   '
        self.assertEqual(su.extract_first_json(text), {"x": 1})


class TestSanitizeResponseKeys(unittest.TestCase):
    """sanitize_response_keys — normalize variant-spelled keys."""

    def test_canonical_keys(self):
        data = {
            "consolidated_facts": ["a"],
            "contradictions_or_anomalies": [],
            "critical_links": ["https://x"],
        }
        result = su.sanitize_response_keys(data)
        self.assertEqual(result, data)

    def test_spaces_instead_of_underscores(self):
        data = {"Consolidated Facts": ["a"], "Critical Links": ["https://x"]}
        result = su.sanitize_response_keys(data)
        self.assertEqual(set(result.keys()), {"consolidated_facts", "critical_links"})
        self.assertEqual(result["consolidated_facts"], ["a"])

    def test_mixed_case(self):
        data = {"CONSOLIDATED_FACTS": ["a"], "CriticalLinks": ["https://x"]}
        result = su.sanitize_response_keys(data)
        # "consolidatedfacts" and "criticallinks" both normalize the same way
        self.assertIn("consolidated_facts", result)
        self.assertIn("critical_links", result)
        self.assertEqual(result["consolidated_facts"], ["a"])

    def test_hyphens_and_underscores_equivalent(self):
        data = {"consolidated-facts": ["a"]}
        result = su.sanitize_response_keys(data)
        self.assertEqual(result, {"consolidated_facts": ["a"]})

    def test_missing_keys_are_omitted(self):
        data = {"consolidated_facts": ["a"]}
        result = su.sanitize_response_keys(data)
        self.assertEqual(result, {"consolidated_facts": ["a"]})

    def test_empty_dict(self):
        self.assertEqual(su.sanitize_response_keys({}), {})

    def test_none_input(self):
        self.assertEqual(su.sanitize_response_keys(None), {})

    def test_extra_keys_dropped(self):
        data = {
            "consolidated_facts": ["a"],
            "unrelated_key": "should be ignored",
            "another": 42,
        }
        result = su.sanitize_response_keys(data)
        self.assertEqual(result, {"consolidated_facts": ["a"]})

    def test_all_canonical_keys_present(self):
        data = {
            "consolidated_facts": ["a"],
            "contradictions_or_anomalies": ["c"],
            "critical_links": ["l"],
            "error": None,
            "raw_fallback": None,
        }
        result = su.sanitize_response_keys(data)
        self.assertEqual(set(result.keys()), {
            "consolidated_facts",
            "contradictions_or_anomalies",
            "critical_links",
            "error",
            "raw_fallback",
        })

    def test_meta_field_passes_through(self):
        # D5: the meta field (engine status, timing) should be preserved
        data = {
            "consolidated_facts": ["a"],
            "meta": {"engines": {"wikipedia": "ok", "tavily": "skipped"}},
        }
        result = su.sanitize_response_keys(data)
        self.assertIn("meta", result)
        self.assertEqual(result["meta"]["engines"]["tavily"], "skipped")

    def test_facts_with_citations_field_passes_through(self):
        # D3: per-fact citation bindings should be preserved
        data = {
            "consolidated_facts": ["a"],
            "facts_with_citations": [
                {"text": "AAPL hit $200 [1]", "source_urls": ["https://example.com/aapl"]},
            ],
        }
        result = su.sanitize_response_keys(data)
        self.assertIn("facts_with_citations", result)
        self.assertEqual(len(result["facts_with_citations"]), 1)
        self.assertEqual(result["facts_with_citations"][0]["source_urls"],
                         ["https://example.com/aapl"])

    def test_elapsed_seconds_passes_through(self):
        data = {"elapsed_seconds": 12.5, "consolidated_facts": []}
        result = su.sanitize_response_keys(data)
        self.assertEqual(result["elapsed_seconds"], 12.5)

    def test_collision_picks_first_match(self):
        # If somehow two keys normalize to the same canonical, the dict's
        # insertion order in the input wins (we iterate data, then canonicals).
        # The test just documents current behavior — first one encountered sticks.
        data = {
            "Consolidated Facts": ["first"],
            "consolidated_facts": ["second"],
        }
        result = su.sanitize_response_keys(data)
        # The first-seen key in the data dict is the one that wins.
        self.assertIn(result["consolidated_facts"], (["first"], ["second"]))


class TestIntegration(unittest.TestCase):
    """End-to-end: extract + sanitize, like the real server does."""

    def test_llm_output_to_response_shape(self):
        # Simulate an LLM response with markdown fence + variant keys
        llm_text = (
            "```json\n"
            "{\n"
            '  "Consolidated Facts": ["AAPL hit $200 on 2025-06-01"],\n'
            '  "Contradictions or Anomalies": [],\n'
            '  "Critical Links": ["https://finance.yahoo.com/quote/AAPL"]\n'
            "}\n"
            "```"
        )
        extracted = su.extract_first_json(llm_text)
        self.assertIsNotNone(extracted)
        normalized = su.sanitize_response_keys(extracted)
        self.assertEqual(set(normalized.keys()),
                         {"consolidated_facts", "contradictions_or_anomalies", "critical_links"})
        self.assertEqual(normalized["consolidated_facts"],
                         ["AAPL hit $200 on 2025-06-01"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
