"""
Unit tests for deep_research.py (deepplan.md Chunks 1–2).

No live HTTP or LLM calls: the sweep/scrape hooks are faked, and the four
LLM phase methods (_generate_queries, _extract_new_facts, _reflect,
_write_report) are replaced with scripted fakes on the controller instance.
The real prompt implementations (Chunk 3) plug into the same seams.

Run from the searchie root:

    .venv/bin/python tests/test_deep_research.py
"""

import asyncio
import json
import os
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import _bootstrap_env  # noqa: E402,F401  (required LLM env for public-tree runs)

import deep_research  # noqa: E402
from deep_research import (  # noqa: E402
    DeepResearchController,
    ResearchFact,
    ResearchState,
    deep_config,
)


def setUpModule():
    # Sandbox persistence for the whole module: tests that don't opt out of
    # persisting must never write into the project's real research_runs dir.
    deep_research.DEEP_RUN_DIR = Path(tempfile.mkdtemp(prefix="deep_runs_unit_"))


def tearDownModule():
    shutil.rmtree(deep_research.DEEP_RUN_DIR, ignore_errors=True)


# --- Fakes ---------------------------------------------------------------------


class FakeAgent:
    """Stands in for MegaResearchSubAgent at the two hooks the controller uses."""

    model_name = "fake-model"

    def __init__(self, urls_for_query):
        # urls_for_query: callable(query) -> list[str]
        self.urls_for_query = urls_for_query
        self.swept_queries: list[str] = []
        self.scrape_top_values: list[int] = []

    async def run_sweep(self, topic, scrape_top=2):
        self.swept_queries.append(topic)
        self.scrape_top_values.append(scrape_top)
        engine_status = {"wikipedia": "ok", "tavily": "ok", "exa": "skipped"}
        return "payload unused", engine_status, list(self.urls_for_query(topic))

    async def _get_aiohttp_session(self):
        return None  # fakes never touch the network


class ScriptedController(DeepResearchController):
    """Controller with the four LLM phases replaced by scripted fakes."""

    def __init__(self, agent, topic, *, queries, extracts, reflections, report, config=None):
        # Loop-mechanics fakes have nothing real to persist; opt in explicitly.
        super().__init__(agent, topic, config=config, persist=False)
        # queries: callable(round_number) -> list[str]
        # extracts: callable(pages) -> dict   (may inspect pages)
        # reflections: callable(round_number) -> dict
        self._fake_queries = queries
        self._fake_extracts = extracts
        self._fake_reflections = reflections
        self._fake_report = report
        self.scraped_batches: list[list[str]] = []

    async def _generate_queries(self):
        return list(self._fake_queries(self.state.round))

    async def _extract_new_facts(self, pages, valid_indices=None):
        res = self._fake_extracts(pages)
        if asyncio.iscoroutine(res):
            res = await res
        return res

    async def _reflect(self):
        return self._fake_reflections(self.state.round)

    async def _write_report(self):
        return self._fake_report()

    async def _scrape(self, urls):
        self.scraped_batches.append(list(urls))
        # Every requested URL "succeeds" unless the test script says otherwise.
        return [(u, f"BODY OF {u}") for u in urls]


def make_controller(*, queries, extracts, reflections, report, config=None, urls_for_query=None):
    if urls_for_query is None:
        urls_for_query = lambda q: [f"https://src.test/{q.replace(' ', '-')}-{i}" for i in range(2)]
    agent = FakeAgent(urls_for_query)
    return ScriptedController(
        agent, "test topic",
        queries=queries, extracts=extracts, reflections=reflections, report=report,
        config=config or deep_config(),
    )


# A diligent-but-never-satisfied reflector: insufficient every round, but
# always with a NEW missing question (so the dithering guardrail doesn't fire
# and mechanical caps are what stop the loop).
NEVER_SUFFICIENT = lambda r: {"sufficient": False, "missing": [f"always more {r}"]}


# --- Chunk 1: state ------------------------------------------------------------


class TestStateRoundTrip(unittest.TestCase):
    def test_to_from_json_round_trip(self):
        s = ResearchState(topic="t")
        s.round = 2
        s.facts = [ResearchFact(text="a fact", citations=[1], round=1, corroboration=3)]
        s.contradictions = ["c1"]
        s.visited_urls = {"https://a", "https://b"}
        s.issued_queries = {"q one", "q two"}
        s.url_index = ["https://a", "https://b", "https://c"]
        s.open_questions = ["q?"]
        s.engine_calls = {"tavily": 2}
        s.urls_scraped = 2
        s.stop_reason = "max_rounds (5) reached"
        s2 = ResearchState.from_json(s.to_json())
        self.assertEqual(s2, s)

    def test_from_json_defaults(self):
        s = ResearchState.from_json({"topic": "t"})
        self.assertEqual(s.round, 0)
        self.assertEqual(s.facts, [])
        self.assertEqual(s.stop_reason, None)

    def test_state_summary_bounds_and_marks(self):
        s = ResearchState(topic="t")
        s.facts = [ResearchFact(text="fact one", citations=[1], round=1, corroboration=2)]
        text = s.state_summary()
        self.assertIn("fact one [1] (x2)", text)
        self.assertIn("TOPIC: t", text)

    def test_source_list_numbering(self):
        s = ResearchState(topic="t")
        s.url_index = ["u1", "u2"]
        self.assertEqual(s.source_list(), "  [1] u1\n  [2] u2")


class TestControllerHelpers(unittest.TestCase):
    def setUp(self):
        self.c = make_controller(
            queries=lambda r: [], extracts=lambda p: {},
            reflections=NEVER_SUFFICIENT, report=lambda: {},
        )

    def test_register_urls_dedups_and_preserves_index_slots(self):
        self.assertEqual(
            self.c._register_urls(["https://a", "https://b"]),
            ["https://a", "https://b"],
        )
        # Re-discovery adds nothing; index slots are never reassigned.
        self.assertEqual(self.c._register_urls(["https://a", "https://c"]), ["https://c"])
        self.assertEqual(self.c.state.url_index, ["https://a", "https://b", "https://c"])

    def test_register_urls_ignores_empty(self):
        self.assertEqual(self.c._register_urls(["", "  ", None]), [])

    def test_mark_queries_issued_normalizes(self):
        # Returned queries are whitespace-normalized; dedup is case-insensitive.
        self.assertEqual(self.c._mark_queries_issued(["Apple  Stock"]), ["Apple Stock"])
        self.assertEqual(self.c._mark_queries_issued(["apple stock", "fresh"]), ["fresh"])

    def test_budget_conditions_fire(self):
        c = self.c
        self.assertIsNone(c._budget_exceeded())
        c.state.round = c.config["max_rounds"]
        self.assertIn("max_rounds", c._budget_exceeded())
        c.state.round = 0
        c.state.rounds_without_new_facts = 2
        self.assertIn("without new facts", c._budget_exceeded())
        c.state.rounds_without_new_facts = 0
        c.state.urls_scraped = c.config["max_urls"]
        self.assertIn("max_urls", c._budget_exceeded())
        c.state.urls_scraped = 0
        c.state.llm_calls = c.config["max_llm_calls"]
        self.assertIn("max_llm_calls", c._budget_exceeded())

    def test_config_env_override(self):
        os.environ["SEARCHIE_DEEP_MAX_ROUNDS"] = "9"
        try:
            self.assertEqual(deep_config()["max_rounds"], 9)
        finally:
            del os.environ["SEARCHIE_DEEP_MAX_ROUNDS"]
        self.assertEqual(deep_config()["max_rounds"], 5)

    def test_config_bad_env_falls_back(self):
        os.environ["SEARCHIE_DEEP_MAX_ROUNDS"] = "banana"
        try:
            self.assertEqual(deep_config()["max_rounds"], 5)
        finally:
            del os.environ["SEARCHIE_DEEP_MAX_ROUNDS"]


# --- Chunk 2: the loop ---------------------------------------------------------


class TestLoopTermination(unittest.IsolatedAsyncioTestCase):
    async def test_reflector_sufficient_stops_after_first_round(self):
        c = make_controller(
            queries=lambda r: ["query one"],
            extracts=lambda p: {"new_facts": [{"text": "f1", "citations": [1]}]},
            reflections=lambda r: {"sufficient": True, "confidence": 0.9, "reason": "enough"},
            report=lambda: {"title": "T", "report_markdown": "# T"},
        )
        result = await c.run()
        self.assertEqual(result["rounds_used"], 1)
        self.assertIn("sufficient", result["stop_reason"])
        self.assertEqual(result["report"]["title"], "T")
        self.assertEqual(len(c.state.facts), 1)

    async def test_max_rounds_stop_and_report_still_written(self):
        c = make_controller(
            queries=lambda r: [f"query {r + 1}"],
            extracts=lambda p: {"new_facts": [{"text": f"fact from round {c_round}", "citations": []}]},
            reflections=NEVER_SUFFICIENT,
            report=lambda: {"title": "final"},
            config={**deep_config(), "max_rounds": 3},
        )
        # Bind the round number at extraction time (closure over loop var workaround).
        def extracts(pages):
            return {"new_facts": [{"text": f"fact r{c.state.round}", "citations": []}]}
        c._fake_extracts = extracts

        result = await c.run()
        self.assertEqual(result["rounds_used"], 3)
        self.assertIn("max_rounds", result["stop_reason"])
        # Guarantee: report written even on budget exhaustion.
        self.assertEqual(result["report"], {"title": "final"})
        self.assertEqual(c.state.report, {"title": "final"})

    async def test_no_new_queries_stops_loop(self):
        # Round 1 issues "same query"; round 2's generator returns only the
        # duplicate — nothing fresh to issue, loop stops.
        responses = {0: ["same query"], 1: ["same query"]}
        c = make_controller(
            queries=lambda r: responses[r],
            extracts=lambda p: {"new_facts": [{"text": "f", "citations": []}]},
            reflections=NEVER_SUFFICIENT,
            report=lambda: {"ok": True},
        )
        result = await c.run()
        self.assertEqual(result["rounds_used"], 1)
        self.assertEqual(result["stop_reason"], "no new queries to issue")

    async def test_consecutive_factless_rounds_stop(self):
        c = make_controller(
            queries=lambda r: [f"q{r + 1}"],
            extracts=lambda p: {"new_facts": []},  # nothing ever found
            reflections=NEVER_SUFFICIENT,
            report=lambda: {"empty": True},
        )
        result = await c.run()
        self.assertEqual(result["rounds_used"], 2)
        self.assertIn("without new facts", result["stop_reason"])

    async def test_dithering_reflector_stops_before_budget_burn(self):
        # D1.4: the standalone dithering stop is GONE (it was unreachable once
        # productive rounds reset the counter, and it stopped run 8974fc08b83f
        # at round 2 of 5 while facts were flowing). A reflector that repeats
        # the same old question with NO new facts is caught by the mechanical
        # "2 consecutive rounds without new facts" stop instead.
        c = make_controller(
            queries=lambda r: [f"q{r + 1}"],
            extracts=lambda p: {"new_facts": []},
            reflections=lambda r: {"sufficient": False, "missing": ["same old question"]},
            report=lambda: {},
            config={**deep_config(), "max_rounds": 10},
        )
        result = await c.run()
        self.assertIn("without new facts", result["stop_reason"])
        self.assertLessEqual(result["rounds_used"], 3)

    async def test_dithering_never_fires_while_facts_flow(self):
        # D1.4 correction: a reflector that repeats the SAME old question but
        # whose rounds keep extracting new facts is NOT a stall — the loop
        # is making progress. Runs to max_rounds instead of stopping early
        # (live: run 8974fc08b83f used to die at round 2 of 5 this way).
        # Unique facts per round (a repeated fact would make the round count
        # as factless via dedup — corroboration, not progress).
        extract_n = {"n": 0}

        def _unique_extract(pages):
            extract_n["n"] += 1
            return {"new_facts": [{"text": f"fact {extract_n['n']}", "citations": []}]}

        c = make_controller(
            queries=lambda r: [f"q{r + 1}"],
            extracts=_unique_extract,
            reflections=lambda r: {"sufficient": False, "missing": ["same old question"]},
            report=lambda: {},
            config={**deep_config(), "max_rounds": 3},
        )
        result = await c.run()
        self.assertEqual(result["rounds_used"], 3)
        self.assertIn("max_rounds", result["stop_reason"])
        self.assertEqual(c.state.consecutive_insufficient, 0)

    async def test_dithering_guardrail_allows_new_questions(self):
        # Same as above but the reflector produces a NEW question each round:
        # the guardrail must NOT fire; the loop runs to max_rounds.
        c = make_controller(
            queries=lambda r: [f"q{r + 1}"],
            extracts=lambda p: {"new_facts": [{"text": f"fact {len(p)}", "citations": []}]},
            reflections=NEVER_SUFFICIENT,
            report=lambda: {},
            config={**deep_config(), "max_rounds": 3},
        )
        result = await c.run()
        self.assertEqual(result["rounds_used"], 3)
        self.assertIn("max_rounds", result["stop_reason"])

    async def test_max_urls_budget_stops_scraping(self):
        c = make_controller(
            queries=lambda r: [f"q{r + 1}"],
            extracts=lambda p: {"new_facts": [{"text": f"f{p}", "citations": []}]},
            reflections=NEVER_SUFFICIENT,
            report=lambda: {"x": 1},
            config={**deep_config(), "max_urls": 2, "scrapes_per_round": 4},
            urls_for_query=lambda q: [f"https://src.test/{q}-a", f"https://src.test/{q}-b"],
        )
        result = await c.run()
        self.assertIn("max_urls", result["stop_reason"])
        self.assertLessEqual(c.state.urls_scraped, 2)
        total_scraped = sum(len(b) for b in c.scraped_batches)
        self.assertEqual(total_scraped, 2)

    async def test_exception_from_phase_propagates(self):
        c = make_controller(
            queries=lambda r: ["q"],
            extracts=lambda p: {"new_facts": []},
            reflections=NEVER_SUFFICIENT,
            report=lambda: {},
        )
        async def boom(pages):
            raise RuntimeError("extractor exploded")
        c._fake_extracts = boom
        with self.assertRaises(RuntimeError):
            await c.run()


class TestLoopMechanics(unittest.IsolatedAsyncioTestCase):
    async def test_dedup_urls_scraped_once_and_visited_marked(self):
        # Both queries in round 1 discover the same two URLs.
        c = make_controller(
            queries=lambda r: ["q1", "q2"],
            extracts=lambda p: {"new_facts": [{"text": "f", "citations": []}]},
            reflections=NEVER_SUFFICIENT,
            report=lambda: {},
            urls_for_query=lambda q: ["https://shared.test/one", "https://shared.test/two"],
        )
        result = await c.run()
        # Round 1 scrapes both URLs once (forward rank order — D1.1 replaced
        # the rank-inverting reversed() slice); round 2's generator re-issues
        # the same queries, dedup catches them and the loop stops — no
        # re-scrape.
        self.assertEqual(result["rounds_used"], 1)
        self.assertEqual(result["stop_reason"], "no new queries to issue")
        self.assertEqual(c.scraped_batches[0], ["https://shared.test/one", "https://shared.test/two"])
        self.assertEqual(c.state.urls_scraped, 2)
        self.assertEqual(c.state.visited_urls, {"https://shared.test/one", "https://shared.test/two"})

    async def test_scrapes_per_round_cap_spreads_over_rounds(self):
        c = make_controller(
            queries=lambda r: [f"q{r + 1}"],
            extracts=lambda p: {"new_facts": [{"text": f"f{p}", "citations": []}]},
            reflections=NEVER_SUFFICIENT,
            report=lambda: {},
            config={**deep_config(), "scrapes_per_round": 2, "max_rounds": 10, "max_urls": 10},
            urls_for_query=lambda q: [f"https://src.test/{i}" for i in range(5)],
        )
        result = await c.run()
        # D1.1: selection is FORWARD engine-rank order (the old reversed()
        # slice scraped rank 4→3 first, skipping Tavily #1-#3 + Exa #1 in
        # every historical run). Round 1 scrapes the top 2 of the 5
        # discovered; round 2 picks up the next 2. Rounds 3+ have nothing
        # left to scrape → two factless rounds → mechanical stop (which
        # fires before the generator runs out of fresh queries).
        self.assertEqual(c.scraped_batches[0], ["https://src.test/0", "https://src.test/1"])
        self.assertEqual(c.scraped_batches[1], ["https://src.test/2", "https://src.test/3"])
        self.assertEqual(len(result["state"]["url_index"]), 5)
        self.assertIn("without new facts", result["stop_reason"])

    async def test_engine_calls_counted_skipping_disabled(self):
        c = make_controller(
            queries=lambda r: ["q1", "q2"],
            extracts=lambda p: {"new_facts": [{"text": "f", "citations": []}]},
            reflections=lambda r: {"sufficient": True},
            report=lambda: {},
        )
        await c.run()
        # FakeAgent marks exa as "skipped" — only attempted engines count.
        self.assertEqual(c.state.engine_calls, {"wikipedia": 2, "tavily": 2})

    async def test_sweep_called_with_scrape_top_zero(self):
        c = make_controller(
            queries=lambda r: ["q1"],
            extracts=lambda p: {"new_facts": []},
            reflections=lambda r: {"sufficient": True},
            report=lambda: {},
        )
        await c.run()
        self.assertEqual(c.agent.scrape_top_values, [0])

    async def test_corroboration_bumps_on_repeat_facts(self):
        extracts_seen = []

        def extracts(pages):
            extracts_seen.append(pages)
            return {"new_facts": [{"text": "Apple hit $200", "citations": [1]}]}

        c = make_controller(
            queries=lambda r: [f"q{r + 1}"],
            extracts=extracts,
            reflections=NEVER_SUFFICIENT,
            report=lambda: {},
            config={**deep_config(), "max_rounds": 2},
        )
        await c.run()
        self.assertEqual(len(c.state.facts), 1)
        self.assertEqual(c.state.facts[0].corroboration, 2)

    async def test_hallucinated_citations_dropped(self):
        c = make_controller(
            queries=lambda r: ["q"],
            extracts=lambda p: {"new_facts": [
                {"text": "good", "citations": [1]},
                {"text": "bad", "citations": [99]},
            ]},
            reflections=lambda r: {"sufficient": True},
            report=lambda: {},
        )
        await c.run()
        by_text = {f.text: f for f in c.state.facts}
        self.assertEqual(by_text["good"].citations, [1])
        self.assertEqual(by_text["bad"].citations, [])

    async def test_contradictions_dedup(self):
        c = make_controller(
            queries=lambda r: ["q"],
            extracts=lambda p: {"contradictions": ["numbers differ", "Numbers  Differ"]},
            reflections=NEVER_SUFFICIENT,
            report=lambda: {},
            config={**deep_config(), "max_rounds": 2},
        )
        await c.run()
        self.assertEqual(c.state.contradictions, ["numbers differ"])

    async def test_reflector_open_questions_seed_next_round(self):
        # Reflection is keyed by the round that just completed (post-increment).
        reflections = {
            1: {"sufficient": False, "missing": ["who funded it?"]},
            2: {"sufficient": True},
        }
        c = make_controller(
            queries=lambda r: [f"q{r + 1}"],
            extracts=lambda p: {"new_facts": [{"text": "fact " + str(len(p)), "citations": []}]},
            reflections=lambda r: reflections[r],
            report=lambda: {},
        )
        await c.run()
        self.assertEqual(c.state.open_questions, ["who funded it?"])

    async def test_failed_scrapes_not_retried_next_round(self):
        # Scrape "fails" (returns nothing) for the dead URL; the agent
        # re-discovers it every round, but it must never be scraped again.
        attempts = []

        class FlakyController(ScriptedController):
            async def _scrape(self, urls):
                attempts.append(list(urls))
                return [(u, f"BODY {u}") for u in urls if "dead" not in u]

        call_no = iter(range(1000))
        c = FlakyController(
            FakeAgent(lambda q: ["https://x.test/alive", "https://x.test/dead"]),
            "test topic",
            queries=lambda r: [f"q{r + 1}"],
            extracts=lambda p: {"new_facts": [{"text": f"fact {next(call_no)}", "citations": []}]},
            reflections=NEVER_SUFFICIENT,
            report=lambda: {},
            config={**deep_config(), "max_rounds": 5},
        )
        result = await c.run()
        # Round 1 scraped both (dead failed); every later round has nothing
        # new to scrape, so the loop dies on the factless-rounds stop.
        self.assertEqual(sorted(attempts[0]), ["https://x.test/alive", "https://x.test/dead"])
        self.assertEqual(len(attempts), 1)
        self.assertIn("without new facts", result["stop_reason"])

    async def test_progress_snapshot(self):
        c = make_controller(
            queries=lambda r: ["q"],
            extracts=lambda p: {"new_facts": [{"text": "f", "citations": [1]}]},
            reflections=lambda r: {"sufficient": True},
            report=lambda: {"t": 1},
        )
        result = await c.run()
        self.assertTrue(result["progress"]["done"])
        self.assertEqual(result["progress"]["facts"], 1)
        self.assertEqual(result["progress"]["sources"], 2)


# --- Chunk 3: LLM plumbing + prompt behavior (mocked client) --------------------


class FakeLLMAgent:
    """Fake agent whose openai_client is a scripted async mock."""

    def __init__(self, responder):
        # responder(user_content, system_content) -> str (LLM output) or Exception
        self.model_name = "fake-model"
        self.calls: list[dict] = []
        self._responder = responder

        async def create(**kwargs):
            self.calls.append(kwargs)
            r = self._responder(kwargs["messages"][1]["content"], kwargs["messages"][0]["content"])
            if isinstance(r, Exception):
                raise r
            msg = type("Msg", (), {"content": r})()
            choice = type("Choice", (), {"message": msg})()
            return type("Resp", (), {"choices": [choice]})()

        self.openai_client = _MockClient(create)

    async def _get_aiohttp_session(self):
        return None


class _MockClient:
    """Minimal stand-in for AsyncOpenAI: client.chat.completions.create(**kw)."""

    def __init__(self, create):
        self.chat = type("Chat", (), {})()
        self.chat.completions = type("Completions", (), {})()
        self.chat.completions.create = create


class TestLLMPlumbing(unittest.IsolatedAsyncioTestCase):
    def make(self, responder, **config):
        agent = FakeLLMAgent(responder)
        cfg = deep_config()
        cfg.update(config)
        return DeepResearchController(agent, "test topic", config=cfg)

    async def test_llm_json_parses_fenced_and_prose_wrapped_json(self):
        c = self.make(lambda u, s: 'Sure! ```json\n{"queries": ["a"]}\n``` hope that helps')
        out = await c._llm_json("sys", "user")
        self.assertEqual(out, {"queries": ["a"]})
        self.assertEqual(c.state.llm_calls, 1)

    async def test_llm_json_unparseable_returns_none(self):
        c = self.make(lambda u, s: "I cannot produce JSON today, sorry.")
        self.assertIsNone(await c._llm_json("sys", "user"))
        self.assertEqual(c.state.llm_calls, 1)  # still counted

    async def test_llm_json_exception_retries_once_then_none(self):
        c = self.make(lambda u, s: RuntimeError("boom"))
        self.assertIsNone(await c._llm_json("sys", "user"))
        self.assertEqual(len(c.agent.calls), 2)  # one retry
        self.assertEqual(c.state.llm_calls, 1)   # budget counts the logical call

    async def test_llm_budget_refuses_without_calling(self):
        c = self.make(lambda u, s: "{}", max_llm_calls=1)
        c.state.llm_calls = 1
        self.assertIsNone(await c._llm_json("sys", "user"))
        self.assertEqual(len(c.agent.calls), 0)

    async def test_llm_call_conventions_match_agent(self):
        c = self.make(lambda u, s: "{}")
        await c._llm_json("sys", "user")
        kwargs = c.agent.calls[0]
        self.assertEqual(kwargs["model"], "fake-model")
        self.assertEqual(kwargs["temperature"], 0.1)
        self.assertTrue(kwargs["messages"][1]["content"].startswith("/no_think\n"))
        self.assertEqual(kwargs["extra_body"], {"chat_template_kwargs": {"enable_thinking": False}})


class TestPromptPhases(unittest.IsolatedAsyncioTestCase):
    def make(self, responder, **config):
        agent = FakeLLMAgent(responder)
        cfg = deep_config()
        cfg.update(config)
        return DeepResearchController(agent, "test topic", config=cfg)

    async def test_generate_queries_round0_fallback_to_topic(self):
        c = self.make(lambda u, s: "no json here")
        self.assertEqual(await c._generate_queries(), ["test topic"])

    async def test_generate_queries_empty_after_round0(self):
        c = self.make(lambda u, s: "no json here")
        c.state.round = 2
        self.assertEqual(await c._generate_queries(), [])

    async def test_generate_queries_caps_at_queries_per_round(self):
        c = self.make(lambda u, s: '{"queries": ["a","b","c","d","e"], "rationale": "r"}',
                      queries_per_round=2)
        self.assertEqual(await c._generate_queries(), ["a", "b"])

    async def test_generate_queries_prompt_lists_issued_queries(self):
        c = self.make(lambda u, s: '{"queries": ["x"]}')
        c.state.issued_queries = {"old one"}
        await c._generate_queries()
        user = c.agent.calls[0]["messages"][1]["content"]
        self.assertIn("- old one", user)
        self.assertIn("never repeat", user.lower())

    async def test_extract_new_facts_returns_empty_on_failure(self):
        c = self.make(lambda u, s: "garbage")
        c.state.url_index = ["https://a"]
        out = await c._extract_new_facts([("https://a", "body text")])
        self.assertEqual(out, {})

    async def test_extract_new_facts_prompt_has_sources_and_pages(self):
        c = self.make(lambda u, s: "{}")
        c.state.url_index = ["https://a"]
        await c._extract_new_facts([("https://a", "PAGE BODY")])
        user = c.agent.calls[0]["messages"][1]["content"]
        self.assertIn("  [1] https://a", user)
        self.assertIn("PAGE BODY", user)
        self.assertIn("do not repeat", user.lower())

    async def test_reflect_defaults_insufficient_on_failure(self):
        c = self.make(lambda u, s: "garbage")
        out = await c._reflect()
        self.assertEqual(out["sufficient"], False)
        self.assertEqual(out["reason"], "reflector unavailable")

    async def test_write_report_scopes_sources_to_cited_facts(self):
        # D1.3: the SOURCES block / out['sources'] list ONLY sources that an
        # extracted fact referenced, and the report's invented markers are
        # stripped (live: the writer cited unscraped URLs by slug).
        c = self.make(lambda u, s: '{"title": "T", "summary": "s", "report_markdown": "# T\\nbody [1] and [5].", "open_gaps": []}')
        c.state.url_index = ["https://a", "https://b"]
        c.state.facts = [ResearchFact(text="a fact", citations=[1], round=1)]
        out = await c._write_report()
        self.assertEqual(out["sources"], ["https://a"])  # [b] never cited by a fact
        self.assertIn("[1]", out["report_markdown"])
        self.assertNotIn("[5]", out["report_markdown"])
        self.assertIn("body [1] and.", out["report_markdown"])  # invented [5] stripped, space collapsed
        self.assertEqual(out["title"], "T")
        user = c.agent.calls[0]["messages"][1]["content"]
        self.assertIn("  [1] https://a", user)
        self.assertNotIn("https://b", user)  # unscraped source hidden from the writer

    async def test_write_report_zero_facts_skips_llm(self):
        # D1.3: zero facts → NO report LLM call at all (a report written from
        # model weights is a hallucination; live: run 8f181af09c75).
        c = self.make(lambda u, s: '{"title": "HALLUCINATED", "summary": "s", "report_markdown": "# H", "open_gaps": []}')
        c.state.url_index = ["https://a", "https://b"]
        out = await c._write_report()
        self.assertEqual(len(c.agent.calls), 0)  # writer never invoked
        self.assertNotEqual(out.get("title"), "HALLUCINATED")
        self.assertEqual(out["sources"], [])
        self.assertIn("No facts were extracted", out["report_markdown"])

    async def test_write_report_fallback_on_garbage(self):
        c = self.make(lambda u, s: "not json")
        c.state.url_index = ["https://a"]
        c.state.facts = [ResearchFact(text="a fact", citations=[1], round=1)]
        out = await c._write_report()
        self.assertIn("a fact [1]", out["report_markdown"])
        self.assertEqual(out["sources"], ["https://a"])
        self.assertIn("failed", out["summary"].lower())

    async def test_full_loop_with_mock_llm_end_to_end(self):
        # A complete run with a scripted LLM that plans, extracts, and
        # eventually reports — proves the Chunk 3 wiring through the
        # Chunk 2 loop. Extraction is batched per round (D1.1).
        counts = {"plan": 0, "extract": 0, "reflect": 0}

        def responder(user, system):
            if "propose exactly" in user:
                counts["plan"] += 1
                if counts["plan"] == 1:
                    return '{"queries": ["crispr trials 2025", "crispr fda approval"], "rationale": "seed"}'
                return '{"queries": ["crispr pricing"], "rationale": "gap"}'
            if "NEW PAGE CONTENT" in user:
                counts["extract"] += 1
                if counts["extract"] == 1:
                    return '{"new_facts": [{"text": "Trial X succeeded", "citations": [1]}], "contradictions": [], "new_urls_worth_visiting": []}'
                return '{"new_facts": [], "contradictions": [], "new_urls_worth_visiting": []}'
            if "JUDGE" in user:
                counts["reflect"] += 1
                if counts["reflect"] == 1:
                    return '{"sufficient": false, "confidence": 0.5, "missing": ["pricing"], "reason": "need pricing"}'
                return '{"sufficient": true, "confidence": 0.9, "missing": [], "reason": "covered"}'
            # report
            return '{"title": "CRISPR Report", "summary": "One fact.", "report_markdown": "# CRISPR\\nTrial X succeeded [1]. Costs $2M [2].", "open_gaps": ["long-term safety"]}'

        agent = FakeLLMAgent(responder)
        swept = []

        async def run_sweep(topic, scrape_top=2):
            swept.append(topic)
            self.assertEqual(scrape_top, 0)
            return "payload", {"wikipedia": "ok", "exa": "skipped"}, [f"https://src.test/{topic.replace(' ', '-')}"]

        agent.run_sweep = run_sweep

        async def fake_scrape(urls):
            return [(u, f"BODY of {u}") for u in urls]

        cfg = deep_config()
        cfg["max_rounds"] = 4
        c = DeepResearchController(agent, "crispr advances", config=cfg)
        c._scrape = fake_scrape
        result = await c.run()

        self.assertEqual(result["rounds_used"], 2)
        self.assertIn("sufficient", result["stop_reason"])
        self.assertEqual(len(c.state.facts), 1)
        # Round-1 reflector's missing question seeded state; round-2's
        # sufficient verdict did not overwrite it (merge only on insufficient).
        self.assertEqual(c.state.open_questions, ["pricing"])
        self.assertIn("[1]", result["report"]["report_markdown"])
        # D1.3: the writer cited [2] (a URL no fact referenced) — stripped.
        self.assertNotIn("[2]", result["report"]["report_markdown"])
        # D1.3: sources are cited-only (the other two URLs were discovered
        # but no extracted fact referenced them).
        self.assertEqual(result["report"]["sources"], ["https://src.test/crispr-trials-2025"])
        # The planner followed the reflector's gap into round 2. Sweeps are
        # per query: 2 queries in round 1 + 1 in round 2 = 3.
        self.assertEqual(len(swept), 3)
        self.assertIn("crispr pricing", swept)


# --- Chunk 6: persistence, resume, abort, condense ------------------------------


class TestPersistenceAndResume(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix="deep_runs_")
        self.run_dir = Path(self.tmpdir)

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _make(self, responder, *, run_id="testrun", persist=True, **config):
        agent = FakeLLMAgent(responder)
        cfg = deep_config()
        cfg.update(config)
        c = DeepResearchController(agent, "persist topic", config=cfg,
                                   run_id=run_id, persist=persist)
        # Redirect persistence into the temp dir.
        original = deep_research.DEEP_RUN_DIR
        deep_research.DEEP_RUN_DIR = self.run_dir
        self.addCleanup(setattr, deep_research, "DEEP_RUN_DIR", original)
        # Fake sweep/scrape so no network.
        swept = []

        async def run_sweep(topic, scrape_top=2):
            swept.append(topic)
            return "payload", {"wikipedia": "ok"}, [f"https://src.test/{topic.replace(' ', '-')}"]

        agent.run_sweep = run_sweep

        async def fake_scrape(urls):
            c._scraped_urls = getattr(c, "_scraped_urls", []) + list(urls)
            return [(u, f"BODY {u}") for u in urls]

        c._scrape = fake_scrape
        c._swept = swept
        return c

    async def test_persist_after_each_round_and_report(self):
        counts = {"plan": 0, "extract": 0, "reflect": 0}

        def responder(user, system):
            if "propose exactly" in user:
                counts["plan"] += 1
                return '{"queries": ["q' + str(counts["plan"]) + '"], "rationale": "r"}'
            if "NEW PAGE CONTENT" in user:
                counts["extract"] += 1
                return '{"new_facts": [{"text": "fact ' + str(counts["extract"]) + '", "citations": []}], "contradictions": []}'
            if "JUDGE" in user:
                counts["reflect"] += 1
                if counts["reflect"] == 1:
                    return '{"sufficient": false, "missing": ["more"], "reason": "r"}'
                return '{"sufficient": true, "confidence": 0.9, "missing": [], "reason": "r"}'
            return '{"title": "T", "summary": "s", "report_markdown": "# T", "open_gaps": []}'

        c = self._make(responder, config={**deep_config(), "max_rounds": 2})
        result = await c.run()
        self.assertIsNotNone(c.persisted_path)
        path = Path(c.persisted_path)
        self.assertTrue(path.exists())
        data = json.loads(path.read_text())
        self.assertEqual(data["run_id"], "testrun")
        self.assertEqual(data["state"]["round"], 2)
        self.assertIsNotNone(data["state"]["report"])
        self.assertEqual(result["run_id"], "testrun")
        self.assertEqual(result["persisted_path"], str(path))

    async def test_persist_disabled_writes_nothing(self):
        c = self._make(lambda u, s: '{"queries": [], "rationale": ""}', persist=False)
        await c.run()
        self.assertIsNone(c.persisted_path)
        self.assertEqual(list(self.run_dir.glob("*.json")), [])

    async def test_resume_completed_run_is_idempotent(self):
        # First run to completion, then resume: no new LLM calls, same report.
        def responder(user, system):
            if "propose exactly" in user:
                return '{"queries": ["q"], "rationale": "r"}'
            if "NEW PAGE CONTENT" in user:
                return '{"new_facts": [{"text": "f", "citations": []}], "contradictions": []}'
            if "JUDGE" in user:
                return '{"sufficient": true, "confidence": 1, "missing": [], "reason": "r"}'
            return '{"title": "Final", "summary": "s", "report_markdown": "# Final", "open_gaps": []}'

        c = self._make(responder, run_id="resume-me")
        first = await c.run()
        calls_before = len(c.agent.calls)

        c2 = DeepResearchController.from_saved(c.agent, c.persisted_path)
        c2._scrape = c._scrape
        # Redirect persistence for the resumed controller too.
        original = deep_research.DEEP_RUN_DIR
        deep_research.DEEP_RUN_DIR = self.run_dir
        self.addCleanup(setattr, deep_research, "DEEP_RUN_DIR", original)
        second = await c2.run()
        self.assertEqual(second["report"]["title"], "Final")
        self.assertEqual(len(c.agent.calls), calls_before)  # zero new LLM calls
        self.assertEqual(first["report"], second["report"])

    async def test_resume_midrun_continues_state(self):
        # Simulate a crash after 1 round: craft a snapshot manually, resume
        # with a fresh config, verify the state carries over (no re-issue of
        # the old query, facts preserved).
        snap = {
            "run_id": "crashed",
            "saved_at": time.time(),
            "state": {
                "topic": "persist topic",
                "round": 1,
                "facts": [{"text": "surviving fact", "citations": [1], "round": 1, "corroboration": 1}],
                "contradictions": [],
                "visited_urls": ["https://src.test/old"],
                "issued_queries": ["old query"],
                "url_index": ["https://src.test/old"],
                "open_questions": [],
                "rounds_without_new_facts": 0,
                "llm_calls": 3,
                "engine_calls": {"tavily": 2},
                "urls_scraped": 1,
            },
        }
        path = self.run_dir / "crashed.json"
        path.write_text(json.dumps(snap))

        def responder(user, system):
            if "propose exactly" in user:
                return '{"queries": ["old query", "fresh query"], "rationale": "r"}'
            if "NEW PAGE CONTENT" in user:
                return '{"new_facts": [{"text": "new fact", "citations": []}], "contradictions": []}'
            if "JUDGE" in user:
                return '{"sufficient": true, "confidence": 1, "missing": [], "reason": "r"}'
            return '{"title": "R", "summary": "s", "report_markdown": "# R", "open_gaps": []}'

        c = self._make(responder, config={**deep_config(), "max_rounds": 2})
        c2 = DeepResearchController.from_saved(c.agent, path, config=c.config)
        c2._scrape = c._scrape
        original = deep_research.DEEP_RUN_DIR
        deep_research.DEEP_RUN_DIR = self.run_dir
        self.addCleanup(setattr, deep_research, "DEEP_RUN_DIR", original)
        result = await c2.run()
        # Surviving fact kept; round continued from 1; the already-issued
        # query was deduped (only the fresh query swept).
        texts = [f.text for f in c2.state.facts]
        self.assertIn("surviving fact", texts)
        self.assertEqual(c2.state.round, 2)
        self.assertIn("old query", c2.state.issued_queries)
        # The fakes record through the shared closures on `c`.
        self.assertEqual(c._swept, ["fresh query"])
        self.assertEqual(c._scraped_urls, ["https://src.test/fresh-query"])


class TestLLMBudgetAbort(unittest.IsolatedAsyncioTestCase):
    async def test_midround_llm_exhaustion_stops_sweeping(self):
        # D1.1: sweeps + extraction are batched per ROUND now, so budget
        # exhaustion fires between rounds (plan=1 + one batched extract=2).
        # Round 1 completes all its sweeps; round 2's sweeps never run.
        swept = []

        class FakeAgent2(FakeAgent):
            async def run_sweep(self, topic, scrape_top=2):
                swept.append(topic)
                return "payload", {"wikipedia": "ok"}, [f"https://src.test/{topic}"], []

        agent = FakeAgent2(lambda q: [f"https://src.test/{q}"])
        calls = {"n": 0}

        async def create(**kwargs):
            calls["n"] += 1
            user = kwargs["messages"][1]["content"]
            if "propose exactly" in user:
                return type("R", (), {"choices": [type("C", (), {"message": type("M", (), {"content": '{"queries": ["a", "b", "c"]}'})()})()]})()
            return type("R", (), {"choices": [type("C", (), {"message": type("M", (), {"content": '{"new_facts": [{"text": "f", "citations": []}]}'})()})()]})()

        agent.openai_client = _MockClient(create)
        cfg = deep_config()
        cfg.update({"max_llm_calls": 2, "max_rounds": 5})
        c = DeepResearchController(agent, "abort topic", config=cfg)

        async def fake_scrape(urls):
            return [(u, "BODY") for u in urls]

        c._scrape = fake_scrape
        result = await c.run()
        # Plan (1) + the round's batched extract (2) = budget gone; round 2
        # never sweeps. (Old per-query extraction burned the budget after the
        # FIRST query's sweep — the round now spends it as one batch.)
        self.assertEqual(swept, ["a", "b", "c"])
        self.assertEqual(c.state.round, 1)
        self.assertIn("max_llm_calls", result["stop_reason"])
        self.assertIsNotNone(result["report"])  # still reported


class TestFactCondensing(unittest.IsolatedAsyncioTestCase):
    def make(self, responder):
        agent = FakeLLMAgent(responder)
        return DeepResearchController(agent, "condense topic", config=deep_config())

    async def test_condense_returns_llm_facts(self):
        c = self.make(lambda u, s: '{"facts": ["merged one", "merged two"]}')
        c.state.facts = [ResearchFact(text=f"fact {i}", round=1) for i in range(45)]
        out = await c._condense_facts()
        self.assertEqual(out, ["merged one", "merged two"])

    async def test_condense_failure_returns_none(self):
        c = self.make(lambda u, s: "garbage")
        c.state.facts = [ResearchFact(text=f"fact {i}", round=1) for i in range(45)]
        self.assertIsNone(await c._condense_facts())

    async def test_write_report_condenses_when_oversized(self):
        prompts = {}

        def responder(user, system):
            if "merge duplicates" in user:
                prompts["condense"] = user
                return '{"facts": ["condensed fact A", "condensed fact B"]}'
            if "report_markdown" in user:
                prompts["report"] = user
                return '{"title": "T", "summary": "s", "report_markdown": "# T uses condensed fact A", "open_gaps": []}'
            return "{}"

        c = self.make(responder)
        c.state.facts = [ResearchFact(text=f"fact {i}", round=1) for i in range(41)]
        out = await c._write_report()
        self.assertIsNotNone(prompts.get("condense"))
        # The REPORT prompt (not the condense prompt) carries the condensed facts.
        self.assertIn("condensed fact A", prompts["report"])
        self.assertIn("merged from 41 raw facts", prompts["report"])
        self.assertEqual(out["title"], "T")

    async def test_write_report_falls_back_to_truncation_when_condense_fails(self):
        def responder(user, system):
            if "merge duplicates" in user:
                return "no json"
            if "report_markdown" in user:
                return '{"title": "T", "summary": "s", "report_markdown": "# T", "open_gaps": []}'
            return "{}"

        c = self.make(responder)
        c.state.facts = [ResearchFact(text=f"unique fact {i}", round=1) for i in range(41)]
        out = await c._write_report()
        self.assertEqual(out["title"], "T")  # fell through to truncated summary


# --- D1/D2/D3 (2026-11-25): selection scoring, rescue, seeds, batching --------


class HitAgent:
    """Fake agent returning structured hits per query (4-tuple run_sweep)."""

    model_name = "fake-model"

    def __init__(self, hits_for_query):
        self.hits_for_query = hits_for_query
        self.swept: list[str] = []

    async def run_sweep(self, topic, scrape_top=2):
        self.swept.append(topic)
        hits = list(self.hits_for_query(topic))
        urls = [h["url"] for h in hits]
        return "payload", {"wikipedia": "ok", "tavily": "ok"}, urls, hits

    async def _get_aiohttp_session(self):
        return None


class _FactCounter:
    """Unique-fact extractor closure (repeat facts would count as factless)."""

    def __init__(self, script=None):
        self.n = 0
        self.pages_seen: list[list[tuple[str, str]]] = []
        self.script = script or {}

    def __call__(self, pages):
        self.pages_seen.append(list(pages))
        self.n += 1
        if callable(self.script):
            return self.script(self.n, pages)
        return self.script.get(self.n, {"new_facts": [{"text": f"fact {self.n}", "citations": []}]})


class _FailSomeScrapes(ScriptedController):
    """ScriptedController whose scrape fails a configured URL set."""

    def __init__(self, agent, topic, *, fail_urls=(), **kw):
        super().__init__(
            agent, topic,
            queries=kw.get("queries", lambda r: [f"q{r + 1}"]),
            extracts=kw.get("extracts"),
            reflections=kw.get("reflections", NEVER_SUFFICIENT),
            report=kw.get("report", lambda: {}),
            config=kw.get("config"),
        )
        self.fail_urls = set(fail_urls)

    async def _scrape(self, urls):
        self.scraped_batches.append(list(urls))
        return [(u, f"BODY {u}") for u in urls if u not in self.fail_urls]


def _hit(url, snippet="", title="", engine="tavily", published=""):
    return {"title": title or f"T of {url}", "url": url, "snippet": snippet, "published": published, "engine": engine}


class TestD1ScrapeSelection(unittest.IsolatedAsyncioTestCase):
    async def test_consensus_beats_tail_rank(self):
        # D1.1: u1/u2 are found by BOTH queries (consensus 2) and rank #0/#1;
        # u3/u4 only by one query each. Old reversed()-slice order scraped
        # the TAIL (u4, u3) — skipping the engines' top hits.
        hits = {
            "alpha query": [_hit("https://s.test/1"), _hit("https://s.test/2"), _hit("https://s.test/3")],
            "other query": [_hit("https://s.test/2"), _hit("https://s.test/1"), _hit("https://s.test/4")],
        }
        extracts = _FactCounter()
        c = _FailSomeScrapes(
            HitAgent(lambda q: hits[q]), "sel topic",
            queries=lambda r: ["alpha query", "other query"],
            extracts=extracts,
            config={**deep_config(), "scrapes_per_round": 2, "max_rounds": 1},
        )
        await c.run()
        self.assertEqual(c.scraped_batches[0], ["https://s.test/1", "https://s.test/2"])

    async def test_scrapes_per_round_is_per_round(self):
        # 3 candidates, cap 2 → exactly 2 scrapes for the WHOLE round
        # (the old per-query cap would have fired twice = 4).
        hits = {q: [_hit("https://p.test/1"), _hit("https://p.test/2"), _hit("https://p.test/3")] for q in ("q one", "q two")}
        extracts = _FactCounter()
        c = _FailSomeScrapes(
            HitAgent(lambda q: hits[q]), "cap topic",
            queries=lambda r: ["q one", "q two"],
            extracts=extracts,
            config={**deep_config(), "scrapes_per_round": 2, "max_rounds": 1},
        )
        await c.run()
        self.assertEqual(len(c.scraped_batches[0]), 2)

    async def test_wikipedia_summary_contributed_without_scrape(self):
        wiki_hit = _hit("https://en.wikipedia.org/wiki/Test", snippet="x" * 120, engine="wikipedia", title="Test")
        hits = {"q one": [wiki_hit]}
        extracts = _FactCounter()
        c = _FailSomeScrapes(
            HitAgent(lambda q: hits[q]), "wiki topic",
            queries=lambda r: ["q one"], extracts=extracts,
            config={**deep_config(), "max_rounds": 1},
        )
        await c.run()
        # Not scraped...
        self.assertEqual(c.scraped_batches, [])
        # ...but its API summary reached extraction as a marked page.
        self.assertEqual(len(extracts.pages_seen[0]), 1)
        url, body = extracts.pages_seen[0][0]
        self.assertEqual(url, "https://en.wikipedia.org/wiki/Test")
        self.assertIn("WIKIPEDIA API SUMMARY", body)

    async def test_snippet_rescue_for_failed_scrape(self):
        long_snippet = "The trial randomized 412 patients and reported an en bloc rate of 92 percent. " * 2
        hits = {"q one": [_hit("https://nejm.test/rct", snippet=long_snippet, title="NEJM RCT"), _hit("https://ok.test/1")]}
        extracts = _FactCounter()
        c = _FailSomeScrapes(
            HitAgent(lambda q: hits[q]), "rescue topic",
            queries=lambda r: ["q one"], extracts=extracts,
            fail_urls={"https://nejm.test/rct"},
            config={**deep_config(), "max_rounds": 1},
        )
        await c.run()
        rescued = [(u, b) for pages in extracts.pages_seen for u, b in pages if u == "https://nejm.test/rct"]
        self.assertEqual(len(rescued), 1)
        self.assertIn("SEARCH ENGINE INDEXED EXCERPT", rescued[0][1])
        self.assertIn("en bloc rate of 92", rescued[0][1])

    async def test_extractor_batches_split_at_six(self):
        hits = {"q one": [_hit(f"https://b.test/{i}") for i in range(7)]}
        extracts = _FactCounter()
        c = _FailSomeScrapes(
            HitAgent(lambda q: hits[q]), "batch topic",
            queries=lambda r: ["q one"], extracts=extracts,
            config={**deep_config(), "max_rounds": 1},
        )
        await c.run()
        self.assertEqual(len(extracts.pages_seen), 2)  # 7 pages → batches of 6 + 1
        self.assertEqual([len(b) for b in extracts.pages_seen], [6, 1])


class TestD1CitationIntegrity(unittest.IsolatedAsyncioTestCase):
    async def test_inline_markers_parsed_and_stripped(self):
        c = make_controller(
            queries=lambda r: ["q"],
            extracts=lambda p: {"new_facts": [
                {"text": "Benchmarks improved in 2026 [2]", "citations": [1]},
            ]},
            reflections=lambda r: {"sufficient": True},
            report=lambda: {},
            urls_for_query=lambda q: ["https://s.test/1", "https://s.test/2"],
        )
        await c.run()
        f = c.state.facts[0]
        self.assertEqual(f.text, "Benchmarks improved in 2026")  # marker stripped
        self.assertEqual(f.citations, [1, 2])  # array + inline union

    async def test_batch_scoped_citations_enforced(self):
        # A fact citing an index OUTSIDE its extraction batch is stripped
        # even though the index exists globally (it may never have been read).
        c = make_controller(
            queries=lambda r: ["q"],
            extracts=lambda p: {"new_facts": [{"text": "claims something [9]", "citations": []}]},
            reflections=lambda r: {"sufficient": True},
            report=lambda: {},
            urls_for_query=lambda q: ["https://s.test/1"],
        )
        c.state.url_index = [f"https://s.test/{i}" for i in range(1, 10)]  # [9] exists globally
        await c.run()
        self.assertEqual(c.state.facts[0].citations, [])

    async def test_corroborations_field_bumps_and_unions(self):
        extracts_by_round = {
            0: {"new_facts": [{"text": "Model X scored 90 on AIME", "citations": [1]}]},
            1: {"corroborations": [{"known_fact": "Model X scored 90 on AIME", "citations": [2]}]},
        }
        c = make_controller(
            queries=lambda r: [f"q{r + 1}"],
            extracts=lambda p: extracts_by_round[c.state.round - 1],
            reflections=NEVER_SUFFICIENT,
            report=lambda: {},
            config={**deep_config(), "max_rounds": 2},
            urls_for_query=lambda q: [f"https://s.test/{q.replace(' ', '-')}"],
        )
        await c.run()
        self.assertEqual(len(c.state.facts), 1)
        self.assertEqual(c.state.facts[0].corroboration, 2)
        self.assertEqual(c.state.facts[0].citations, [1, 2])


class TestD2HostMemoryAndSeeds(unittest.IsolatedAsyncioTestCase):
    def test_note_scrape_failure_counts_botwalls_only(self):
        agent = HitAgent(lambda q: [])
        c = DeepResearchController(agent, "mem topic", config=deep_config(), persist=False)
        c._note_scrape_failure("https://bad.test/1", "Failed to scrape https://bad.test/1: bot-wall challenge page served instead of content")
        c._note_scrape_failure("https://bad.test/2", "Failed to scrape https://bad.test/2: 403, message='Forbidden'")
        c._note_scrape_failure("https://bad.test/3", "Failed to scrape https://bad.test/3: Obscura did not exit within 25s")
        c._note_scrape_failure("https://bad.test/4", "Failed to scrape https://bad.test/4: no Wayback snapshot available")
        self.assertEqual(c.state.host_fail_counts, {"bad.test": 2})  # timeout + no-snapshot don't count

    def test_selection_skips_botwalled_hosts(self):
        agent = HitAgent(lambda q: [])
        c = DeepResearchController(agent, "skip topic", config=deep_config(), persist=False)
        c.state.url_index = ["https://bad.test/1", "https://bad.test/2", "https://good.test/1"]
        c.state.host_fail_counts = {"bad.test": 2}
        selected = c._select_scrape_pool([[]], {}, limit=10)
        self.assertEqual(selected, ["https://good.test/1"])

    def test_selection_skips_wikipedia_urls(self):
        agent = HitAgent(lambda q: [])
        c = DeepResearchController(agent, "wiki-skip topic", config=deep_config(), persist=False)
        c.state.url_index = ["https://en.wikipedia.org/wiki/X", "https://s.test/1"]
        selected = c._select_scrape_pool([[]], {}, limit=10)
        self.assertEqual(selected, ["https://s.test/1"])

    def test_seed_urls_from_topic(self):
        from deep_research import _seed_urls_from_topic
        seeds = _seed_urls_from_topic(
            "Read https://en.wikipedia.org/wiki/Python_(programming_language) and arxiv 2509.13765, also https://github.com/WeiboAI/VibeThinker."
        )
        self.assertEqual(seeds, [
            "https://en.wikipedia.org/wiki/Python_(programming_language)",
            "https://github.com/weiboai/vibethinker/",  # URLs in text order...
            "https://arxiv.org/abs/2509.13765",          # ...then bare arXiv ids
        ])

    async def test_topic_seeds_registered_and_prioritized(self):
        # The topic names an explicit URL: it must be registered before round 1
        # and win selection over engine tail hits.
        agent = HitAgent(lambda q: [_hit("https://noise.test/1"), _hit("https://noise.test/2")])
        extracts = _FactCounter()
        c = _FailSomeScrapes(
            agent, "research https://target.test/paper for me",
            queries=lambda r: ["q one"], extracts=extracts,
            config={**deep_config(), "scrapes_per_round": 1, "max_rounds": 1},
        )
        await c.run()
        self.assertEqual(c.scraped_batches[0], ["https://target.test/paper"])
        self.assertIn("https://target.test/paper", c.state.seed_urls)

    async def test_hop_urls_flagged_and_prioritized(self):
        # Round 1: extractor flags a primary-source URL found inside a page.
        # Round 2: that hop URL wins the next scrape slot over fresh tail hits.
        script = {
            1: {"new_facts": [{"text": "fact one", "citations": [1]}],
                "new_urls_worth_visiting": ["https://primary.test/upstream-pr"]},
        }
        extracts = _FactCounter(script=script)
        round2_hits = [_hit("https://fresh.test/1"), _hit("https://fresh.test/2")]
        hits = {"q one": [_hit("https://blog.test/1")], "q two": round2_hits}
        c = _FailSomeScrapes(
            HitAgent(lambda q: hits.get(q, [])), "hop topic",
            queries=lambda r: ["q one", "q two"][r - 1:] or ["q two"],
            extracts=extracts,
            config={**deep_config(), "scrapes_per_round": 1, "max_rounds": 2},
        )
        await c.run()
        self.assertIn("https://primary.test/upstream-pr", c.state.hop_urls)
        self.assertEqual(c.scraped_batches[1], ["https://primary.test/upstream-pr"])


class TestD3StateSerialization(unittest.IsolatedAsyncioTestCase):
    async def test_new_fields_round_trip(self):
        s = ResearchState(topic="t")
        s.host_fail_counts = {"bad.test": 2}
        s.seed_urls = {"https://a"}
        s.hop_urls = {"https://b"}
        s2 = ResearchState.from_json(s.to_json())
        self.assertEqual(s2, s)

    async def test_old_snapshot_without_new_fields_loads(self):
        s = ResearchState.from_json({"topic": "t", "round": 1})
        self.assertEqual(s.host_fail_counts, {})
        self.assertEqual(s.seed_urls, set())
        self.assertEqual(s.hop_urls, set())


if __name__ == "__main__":
    unittest.main(verbosity=2)
