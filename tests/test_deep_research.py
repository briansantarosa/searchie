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

    async def _extract_new_facts(self, pages):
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
        # A dithering reflector: insufficient every round but never a NEW
        # question — must stop after 2 consecutive insufficient verdicts,
        # well before max_rounds.
        c = make_controller(
            queries=lambda r: [f"q{r + 1}"],
            extracts=lambda p: {"new_facts": [{"text": f"fact {len(p)}", "citations": []}]},
            reflections=lambda r: {"sufficient": False, "missing": ["same old question"]},
            report=lambda: {},
            config={**deep_config(), "max_rounds": 10},
        )
        result = await c.run()
        self.assertEqual(result["rounds_used"], 2)
        self.assertIn("dithering", result["stop_reason"])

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
        # Round 1 scrapes both URLs once; round 2's generator re-issues the
        # same queries, dedup catches them and the loop stops — no re-scrape.
        self.assertEqual(result["rounds_used"], 1)
        self.assertEqual(result["stop_reason"], "no new queries to issue")
        self.assertEqual(c.scraped_batches[0], ["https://shared.test/two", "https://shared.test/one"])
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
        # Round 1 scrapes the 2 newest of the 5 discovered; round 2 picks up
        # the next 2 from the unscraped pool (newest first). Rounds 3+ have
        # nothing left to scrape → two factless rounds → mechanical stop
        # (which fires before the generator runs out of fresh queries).
        self.assertEqual(c.scraped_batches[0], ["https://src.test/4", "https://src.test/3"])
        self.assertEqual(c.scraped_batches[1], ["https://src.test/2", "https://src.test/1"])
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

    async def test_write_report_appends_programmatic_sources(self):
        c = self.make(lambda u, s: '{"title": "T", "summary": "s", "report_markdown": "# T\\nbody [1]", "open_gaps": []}')
        c.state.url_index = ["https://a", "https://b"]
        out = await c._write_report()
        self.assertEqual(out["sources"], ["https://a", "https://b"])
        self.assertEqual(out["title"], "T")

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
        # Chunk 2 loop. The responder routes by prompt content (not call
        # order) because extraction runs once per query in a round.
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
                if counts["extract"] == 2:
                    return '{"new_facts": [], "contradictions": [], "new_urls_worth_visiting": []}'
                return '{"new_facts": [{"text": "Costs $2M per treatment", "citations": [2]}], "contradictions": [], "new_urls_worth_visiting": []}'
            if "JUDGE" in user:
                counts["reflect"] += 1
                if counts["reflect"] == 1:
                    return '{"sufficient": false, "confidence": 0.5, "missing": ["pricing"], "reason": "need pricing"}'
                return '{"sufficient": true, "confidence": 0.9, "missing": [], "reason": "covered"}'
            # report
            return '{"title": "CRISPR Report", "summary": "Two facts.", "report_markdown": "# CRISPR\\nTrial X succeeded [1]. Costs $2M [2].", "open_gaps": ["long-term safety"]}'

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
        self.assertEqual(len(c.state.facts), 2)
        # Round-1 reflector's missing question seeded state; round-2's
        # sufficient verdict did not overwrite it (merge only on insufficient).
        self.assertEqual(c.state.open_questions, ["pricing"])
        self.assertIn("[1]", result["report"]["report_markdown"])
        # 2 URLs in round 1 + the round-2 pricing URL = 3 indexed sources.
        self.assertEqual(len(result["report"]["sources"]), 3)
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
        # max_llm_calls=2: round-0 plan (1) + round-1 extract (2) exhaust the
        # budget; the second query in the round must NOT be swept.
        swept = []

        class FakeAgent2(FakeAgent):
            async def run_sweep(self, topic, scrape_top=2):
                swept.append(topic)
                return "payload", {"wikipedia": "ok"}, [f"https://src.test/{topic}"]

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
        # Plan (1) + first extract (2) = budget gone; queries b and c never swept.
        self.assertEqual(swept, ["a"])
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


if __name__ == "__main__":
    unittest.main(verbosity=2)
