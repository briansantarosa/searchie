"""Test-environment bootstrap: Searchie's LLM config is REQUIRED env now.

The mega module fails fast at import when SEARCHIE_MODEL / OPENAI_BASE_URL /
OPENAI_API_KEY are unset (no code fallbacks since 2026-11-26). The private
tree's .env supplies them via dotenv; the public tree has no .env, so test
runs must provide harmless stand-ins. Import this module BEFORE anything
that transitively imports mega_research_sub_agent.

setdefault: real env (and the private .env) always wins.
"""

import os

os.environ.setdefault("SEARCHIE_MODEL", "test-model")
os.environ.setdefault("OPENAI_BASE_URL", "http://127.0.0.1:9/v1")  # nothing listens there
os.environ.setdefault("OPENAI_API_KEY", "test-key")
