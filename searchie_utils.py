# -*- coding: utf-8 -*-
"""Shared utilities used by both server.py and mega_research_sub_agent.py.

Currently:
- extract_first_json: robust JSON object extraction from LLM output.
- sanitize_response_keys: normalize variant-spelled keys into the canonical
  SearchieResponse shape.
"""

import json
import logging
import re
from typing import Optional

logger = logging.getLogger("Searchie.Utils")


# --- JSON extraction ---------------------------------------------------------


def extract_first_json(text: str) -> Optional[dict]:
    """Pull the first valid JSON object from a string.

    Designed for LLM output that may include:
      - leading/trailing prose ("Here is the JSON: {...} Hope this helps.")
      - markdown code fences ("```json\\n{...}\\n```")
      - explanatory text after the JSON
      - multiple JSON objects (returns the first valid one)

    Returns the parsed dict, or None if no valid top-level JSON object is found.
    """
    if not text:
        return None
    brace_depth = 0
    start = i = text.find("{")
    while i < len(text):
        ch = text[i]
        if ch == "{":
            if brace_depth == 0:
                start = i
            brace_depth += 1
        elif ch == "}":
            brace_depth -= 1
            if brace_depth == 0:
                chunk = text[start : i + 1]
                try:
                    obj = json.loads(chunk)
                    if isinstance(obj, dict):
                        return obj
                except (json.JSONDecodeError, UnicodeDecodeError):
                    pass
                # Stop at the first top-level {} that isn't valid JSON —
                # trying later braces rarely helps and risks infinite loops
                # on pathological input.
                break
        i += 1
    return None


# --- Key normalization -------------------------------------------------------

# Canonical key names that SearchieResponse accepts.
# NOTE: `meta` and `facts_with_citations` are newer additions (D5, D3) and
# are matched case-insensitively. Other unknown keys are dropped.
_CANONICAL_KEYS = (
    "mode",
    "page",
    "consolidated_facts",
    "contradictions_or_anomalies",
    "critical_links",
    "error",
    "raw_fallback",
    "elapsed_seconds",
    "meta",
    "facts_with_citations",
    # Deep research mode fields (deepplan.md Chunk 4). Kept in the canonical
    # set so deep results survive the cache store/get sanitize round-trip.
    "report_title",
    "summary",
    "report_markdown",
    "open_gaps",
    "sources",
    "rounds_used",
    "stop_reason",
)

# Pre-compile the normalizer: lowercase, alphanumeric only.
_NORMALIZE_RE = re.compile(r"[^a-z0-9]+")


def _normalize_key(key: str) -> str:
    """Reduce a key to a stable comparison form: lowercase, alphanumerics only.

    Examples:
        "Consolidated Facts"      -> "consolidatedfacts"
        "consolidated_facts"      -> "consolidatedfacts"
        "Consolidated-FACTS"      -> "consolidatedfacts"
        "contradiction_or_anomaly"-> "contradictionoranomaly"
    """
    return _NORMALIZE_RE.sub("", key.lower())


def sanitize_response_keys(data: dict) -> dict:
    """Normalise variant-spelled keys into the canonical SearchieResponse shape.

    Accepts any of:
        - canonical names ("consolidated_facts")
        - human-friendly variants ("Consolidated Facts", "consolidatedFacts")
        - case-insensitive matching
        - underscores / spaces / hyphens / mixed case all collapse to the same
          canonical key

    Unknown keys in `data` are dropped silently. Missing canonical keys are
    omitted from the result.
    """
    if not data:
        return {}

    # Build a one-pass lookup: normalized form -> original key
    norm_to_orig: dict[str, str] = {}
    for k in data:
        norm_to_orig[_normalize_key(k)] = k

    cleaned: dict = {}
    for canon in _CANONICAL_KEYS:
        target = _normalize_key(canon)
        orig = norm_to_orig.get(target)
        if orig is not None:
            cleaned[canon] = data[orig]
    return cleaned
