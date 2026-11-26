# -*- coding: utf-8 -*-
"""Deep research mode for Searchie (deepplan.md Chunks 1–6).

Iterative research loop: query generation → sweep → scrape-new-only →
incremental fact extraction → reflection → repeat until exhausted or a
budget cap fires → final cited report.

Chunk 1: ResearchState dataclass + dedup/budget helpers.
Chunk 2: the run() loop with injectable sweep/scrape hooks, fact merging,
and mechanical stop conditions (testable end-to-end with fake LLM phases).
Chunk 3: real prompts behind the phase methods, `_llm_json` choke point, and CLI.

Design rules (see deepplan.md):
- State, not transcript: the LLM never sees the whole conversation, only a
  short state summary plus the new pages of the current round.
- Mechanical stop conditions are the backstop; the reflector's judgment is
  advisory only.
- Every URL ever discovered gets a permanent [N] index across the whole run
  (global citation index, extends the D3 `_bind_citations` machinery).
"""

import asyncio
import json
import logging
import os
import re
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlsplit

import mega_research_sub_agent as _mrsa
import searchie_utils

logger = logging.getLogger("Searchie.Deep")

# --- Configuration (SEARCHIE_DEEP_* budget knobs) ----------------------------
# Defaults are conservative: a deep run is easily 10–30x a normal query in
# engine calls, so the caps are the safety valve. See deepplan.md risks.

DEFAULT_MAX_ROUNDS = 5
DEFAULT_MAX_SECONDS = 900.0
DEFAULT_MAX_LLM_CALLS = 40
DEFAULT_MAX_URLS = 30
DEFAULT_QUERIES_PER_ROUND = 3
# D1.1 (2026-11-25): the scrape cap is PER ROUND (it used to be per query —
# 4 × 3 queries = 12 blind scrapes/round burning 40% of max_urls on tail
# hits). 8 consensus-ranked scrapes per round replaces 12 rank-inverted ones.
DEFAULT_SCRAPES_PER_ROUND = 8

# D1.3: pages per extractor call — batches bigger than this split into a
# second sequential call (the LLM budget bounds the total).
_EXTRACT_BATCH_PAGES = 6


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, "").strip() or default)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, "").strip() or default)
    except ValueError:
        return default


def _utc_date_line() -> str:
    """P3.1/D4 (2026-11-25): ground deep-run prompts in today's date.

    Temporal planning ("what's missing about the LATEST releases") and
    contradiction checks against older sources need the current date, which
    a 27B-class local model cannot reliably know. Prepend to every deep
    prompt's user block.
    """
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    return (
        f"CURRENT DATE: {today} (UTC). Prefer recent, dated facts; state "
        "dates explicitly when known.\n\n"
    )


# --- D2.2/D3.1 helpers (2026-11-25) -------------------------------------------

_URL_TOKEN_RE = re.compile(r"https?://[^\s<>\"',;]+")
_ARXIV_ID_RE = re.compile(r"\barxiv[:\s]+(\d{4}\.\d{4,5})(?:v\d+)?", re.I)


def _host_of(url: str) -> str:
    """Lowercased hostname of a URL ("" on parse failure)."""
    try:
        return (urlsplit(url).hostname or "").lower()
    except ValueError:
        return ""


def _seed_urls_from_topic(topic: str) -> list[str]:
    """Explicit URLs and arXiv ids named in the topic (D3.1, 2026-11-25).

    Deep prompts routinely name their targets ("arXiv 2606.16140",
    a pasted GitHub repo, or a full URL) — parse them out and register as
    priority seeds so round 1 reads the named sources instead of hoping a
    search engine surfaces them.
    """
    seeds: list[str] = []
    for raw in _URL_TOKEN_RE.findall(topic or ""):
        url = raw.rstrip(".,;:!?")
        # Balance trailing parens (wiki-style titles: Python_(programming_language))
        while url.endswith(")") and url.count("(") < url.count(")"):
            url = url[:-1]
        canonical = _mrsa._canonicalize_url(url)
        if canonical.startswith(("http://", "https://")):
            seeds.append(canonical)
    for aid in _ARXIV_ID_RE.findall(topic or ""):
        seeds.append(f"https://arxiv.org/abs/{aid}")
    return list(dict.fromkeys(seeds))


def deep_config() -> dict:
    """Budget configuration, resolved from SEARCHIE_DEEP_* env vars."""
    return {
        "max_rounds": max(1, _env_int("SEARCHIE_DEEP_MAX_ROUNDS", DEFAULT_MAX_ROUNDS)),
        "max_seconds": max(1.0, _env_float("SEARCHIE_DEEP_MAX_SECONDS", DEFAULT_MAX_SECONDS)),
        "max_llm_calls": max(1, _env_int("SEARCHIE_DEEP_MAX_LLM_CALLS", DEFAULT_MAX_LLM_CALLS)),
        "max_urls": max(1, _env_int("SEARCHIE_DEEP_MAX_URLS", DEFAULT_MAX_URLS)),
        "queries_per_round": max(1, _env_int("SEARCHIE_DEEP_QUERIES_PER_ROUND", DEFAULT_QUERIES_PER_ROUND)),
        "scrapes_per_round": max(1, _env_int("SEARCHIE_DEEP_SCRAPES_PER_ROUND", DEFAULT_SCRAPES_PER_ROUND)),
    }


# --- Chunk 6: run persistence (research_runs/) --------------------------------

DEEP_PERSIST_ENABLED = os.environ.get("SEARCHIE_DEEP_PERSIST", "1").lower() in ("1", "true", "yes")
DEEP_RUN_DIR = Path(os.environ.get(
    "SEARCHIE_DEEP_RUN_DIR",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "research_runs"),
))


def _persist_state(run_id: str, state: "ResearchState", run_dir: Path = DEEP_RUN_DIR) -> Optional[str]:
    """Atomically write a run snapshot; returns the path or None on failure.

    Persistence is best-effort: a full disk or read-only dir must never kill
    a research run. Atomic via tmp-file + rename so a crash mid-write leaves
    the previous snapshot intact.
    """
    try:
        run_dir.mkdir(parents=True, exist_ok=True)
        path = run_dir / f"{run_id}.json"
        tmp = path.with_suffix(".json.tmp")
        payload = {
            "run_id": run_id,
            "saved_at": time.time(),
            "state": state.to_json(),
        }
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)
        return str(path)
    except Exception as e:  # noqa: BLE001 — persistence must never break a run
        logger.warning("[Deep] Failed to persist run state: %s", e)
        return None


# --- Research state -----------------------------------------------------------


@dataclass
class ResearchFact:
    """One extracted fact with its global citation index.

    `corroboration` counts how many independent extraction passes produced
    (or repeated) this fact — a cheap confidence signal across rounds.
    """

    text: str
    citations: list[int] = field(default_factory=list)  # indices into state.url_index
    round: int = 0
    corroboration: int = 1


@dataclass
class ResearchState:
    """Everything one deep run knows, in a serializable object.

    This is the round-to-round memory. The LLM sees summaries derived from
    it, never the full transcript — see deepplan.md design decision 1.
    """

    topic: str
    round: int = 0
    facts: list[ResearchFact] = field(default_factory=list)
    contradictions: list[str] = field(default_factory=list)
    # Dedup sets. Serialized as sorted lists (JSON has no sets).
    visited_urls: set[str] = field(default_factory=set)
    issued_queries: set[str] = field(default_factory=set)
    # Global citation index: url_index[i] is source [i+1].
    url_index: list[str] = field(default_factory=list)
    open_questions: list[str] = field(default_factory=list)
    # Consecutive rounds that produced no new unique facts (stop-condition input).
    rounds_without_new_facts: int = 0
    # D2.1 (2026-11-25): bot-wall host memory — after 2 refused fetches on one
    # host, later rounds stop spending scrape slots on it (snippets still rescue).
    host_fail_counts: dict[str, int] = field(default_factory=dict)
    # D3.1: explicit URLs / arXiv ids named in the topic (priority seeds).
    seed_urls: set[str] = field(default_factory=set)
    # D3.3: extractor-flagged "worth visiting" URLs (priority next round).
    hop_urls: set[str] = field(default_factory=set)
    # Run bookkeeping.
    started_at: float = field(default_factory=time.time)
    llm_calls: int = 0
    engine_calls: dict[str, int] = field(default_factory=dict)  # per-engine politeness budget
    urls_scraped: int = 0
    stop_reason: Optional[str] = None
    report: Optional[dict] = None  # final report-writer output (Chunk 3)
    # Reflector guardrail state (Chunk 6): consecutive insufficient verdicts.
    consecutive_insufficient: int = 0

    # -- serialization --------------------------------------------------------

    def to_json(self) -> dict:
        return {
            "topic": self.topic,
            "round": self.round,
            "facts": [
                {
                    "text": f.text,
                    "citations": list(f.citations),
                    "round": f.round,
                    "corroboration": f.corroboration,
                }
                for f in self.facts
            ],
            "contradictions": list(self.contradictions),
            "visited_urls": sorted(self.visited_urls),
            "issued_queries": sorted(self.issued_queries),
            "url_index": list(self.url_index),
            "open_questions": list(self.open_questions),
            "rounds_without_new_facts": self.rounds_without_new_facts,
            "host_fail_counts": dict(self.host_fail_counts),
            "seed_urls": sorted(self.seed_urls),
            "hop_urls": sorted(self.hop_urls),
            "started_at": self.started_at,
            "llm_calls": self.llm_calls,
            "engine_calls": dict(self.engine_calls),
            "urls_scraped": self.urls_scraped,
            "stop_reason": self.stop_reason,
            "report": self.report,
            "consecutive_insufficient": self.consecutive_insufficient,
        }

    @classmethod
    def from_json(cls, data: dict) -> "ResearchState":
        state = cls(topic=data["topic"])
        state.round = int(data.get("round", 0))
        state.facts = [
            ResearchFact(
                text=f["text"],
                citations=list(f.get("citations", [])),
                round=int(f.get("round", 0)),
                corroboration=int(f.get("corroboration", 1)),
            )
            for f in data.get("facts", [])
        ]
        state.contradictions = list(data.get("contradictions", []))
        state.visited_urls = set(data.get("visited_urls", []))
        state.issued_queries = set(data.get("issued_queries", []))
        state.url_index = list(data.get("url_index", []))
        state.open_questions = list(data.get("open_questions", []))
        state.rounds_without_new_facts = int(data.get("rounds_without_new_facts", 0))
        state.host_fail_counts = dict(data.get("host_fail_counts", {}))
        state.seed_urls = set(data.get("seed_urls", []))
        state.hop_urls = set(data.get("hop_urls", []))
        state.started_at = float(data.get("started_at", time.time()))
        state.llm_calls = int(data.get("llm_calls", 0))
        state.engine_calls = dict(data.get("engine_calls", {}))
        state.urls_scraped = int(data.get("urls_scraped", 0))
        state.stop_reason = data.get("stop_reason")
        state.report = data.get("report")
        state.consecutive_insufficient = int(data.get("consecutive_insufficient", 0))
        return state

    def to_file(self, path) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_json(), fh, indent=2, ensure_ascii=False)

    @classmethod
    def from_file(cls, path) -> "ResearchState":
        with open(path, "r", encoding="utf-8") as fh:
            return cls.from_json(json.load(fh))

    # -- derived views (what the LLM actually gets to see) --------------------

    def state_summary(self, max_facts: int = 40) -> str:
        """Short textual summary of accumulated knowledge for LLM prompts.

        Capped so the prompt stays bounded even after many rounds; the
        report writer (Chunk 6) handles the oversized-facts case separately.
        """
        lines = [f"TOPIC: {self.topic}", f"ROUND: {self.round} complete"]
        if self.facts:
            lines.append("KNOWN FACTS (with source indices):")
            for f in self.facts[:max_facts]:
                cites = ",".join(str(c) for c in f.citations)
                suffix = f" [{cites}]" if cites else ""
                x = f" (x{f.corroboration})" if f.corroboration > 1 else ""
                lines.append(f"- {f.text}{suffix}{x}")
            if len(self.facts) > max_facts:
                lines.append(f"- ... {len(self.facts) - max_facts} more facts omitted")
        if self.contradictions:
            lines.append("CONTRADICTIONS SO FAR:")
            lines.extend(f"- {c}" for c in self.contradictions[:10])
        if self.open_questions:
            lines.append("OPEN QUESTIONS:")
            lines.extend(f"- {q}" for q in self.open_questions[:10])
        lines.append(f"QUERIES ALREADY ISSUED: {len(self.issued_queries)}")
        lines.append(f"URLS ALREADY VISITED: {len(self.visited_urls)}")
        return "\n".join(lines)

    def source_list(self) -> str:
        """Numbered global source list for citation prompts and the report."""
        return "\n".join(f"  [{i + 1}] {url}" for i, url in enumerate(self.url_index))


# --- Controller ---------------------------------------------------------------


class DeepResearchController:
    """Drives the iterative deep-research loop over a MegaResearchSubAgent.

    Chunk 1: constructor, budget config, dedup/registration helpers, and
    the run() orchestration skeleton with stubbed phase methods. Chunks 2–3
    fill in the loop mechanics and the LLM prompts.
    """

    def __init__(self, agent: Any, topic: str, *, config: Optional[dict] = None,
                 progress_callback: Optional[Any] = None,
                 run_id: Optional[str] = None, persist: Optional[bool] = None):
        self.agent = agent  # MegaResearchSubAgent instance
        self.topic = topic.strip()
        self.config = config or deep_config()
        self.state = ResearchState(topic=self.topic)
        # Optional callable(progress_dict) invoked after each round (and once
        # after the report) — used by the server's job endpoint for polling.
        # Callback failures are swallowed: observability must never kill a run.
        self.progress_callback = progress_callback
        # Chunk 6: run persistence. run_id names the research_runs/<id>.json
        # snapshot; persist defaults to the SEARCHIE_DEEP_PERSIST setting.
        self.run_id = run_id or f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
        self.persist = DEEP_PERSIST_ENABLED if persist is None else persist
        self.persisted_path: Optional[str] = None
        # D1.1: focus strings for excerpt scoring (set per round); D2.1:
        # Wikipedia URLs whose API summary was already contributed to
        # extraction this run (controller-lifetime, not serialized).
        self._round_queries: list[str] = []
        self._contributed_wiki: set[str] = set()
        # D3.1: explicit URLs / arXiv ids named in the topic are research
        # targets, not decorations — register them as priority seeds so
        # round 1 reads the named sources instead of hoping a search engine
        # surfaces them.
        self.state.seed_urls = set()
        for u in _seed_urls_from_topic(self.topic):
            if self._register_urls([u]):
                self.state.seed_urls.add(u)

    @classmethod
    def from_saved(cls, agent: Any, path, *, config: Optional[dict] = None,
                   progress_callback: Optional[Any] = None) -> "DeepResearchController":
        """Build a controller from a persisted run snapshot (crash resume).

        The restored state carries round number, facts, issued queries, and
        visited URLs, so run() continues where the snapshot left off. If the
        snapshot already contains a finished report, run() returns it as-is
        (resume is idempotent).
        """
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        state = ResearchState.from_json(data["state"])
        obj = cls(
            agent, state.topic,
            config=config, progress_callback=progress_callback,
            run_id=data.get("run_id"),
        )
        obj.state = state
        obj.persisted_path = str(path)
        # Snapshots taken before D3.1 carry no seed set — re-derive from the
        # topic so a resumed run still prioritizes its named sources.
        for u in _seed_urls_from_topic(state.topic):
            if u not in state.url_index:
                state.url_index.append(u)
                state.seed_urls.add(u)
        return obj

    def _persist(self) -> None:
        if not self.persist:
            return
        path = _persist_state(self.run_id, self.state, DEEP_RUN_DIR)
        if path:
            self.persisted_path = path

    # -- orchestration ---------------------------------------------------------

    async def run(self) -> dict:
        """Run the full deep-research loop; returns the final result dict.

        Guarantee (deepplan.md design decision 2): whatever happens —
        budget exhaustion, a stuck reflector, engine failures — the run
        always ends by producing a report from whatever state exists.
        Exceptions from the phase methods propagate (the caller owns
        cancellation/timeout policy); a budget stop is *not* an exception,
        it sets stop_reason and falls through to the report.
        """
        logger.info("[Deep] Starting deep research on: %s (config: %s, run_id: %s)", self.topic, self.config, self.run_id)
        # Resume of a completed run: the report already exists — return it
        # as-is instead of re-researching (resume is idempotent).
        if self.state.report is not None:
            logger.info("[Deep] Run %s already has a finished report; returning it without new research", self.run_id)
            return self._result()
        while True:
            stop = self._budget_exceeded()
            if stop:
                self.state.stop_reason = stop
                logger.info("[Deep] Stop: %s", stop)
                break

            queries = await self._generate_queries()
            fresh = self._mark_queries_issued(queries)
            if not fresh:
                self.state.stop_reason = "no new queries to issue"
                logger.info("[Deep] Stop: query generator produced nothing new")
                break
            logger.info("[Deep] Round %d queries: %s", self.state.round + 1, fresh)

            await self._run_round(fresh)
            self._persist()
            self._emit_progress()

            # Mechanical caps may have fired mid-round (e.g. max_urls) —
            # check before spending another LLM call on reflection.
            stop = self._budget_exceeded()
            if stop:
                self.state.stop_reason = stop
                logger.info("[Deep] Stop after round %d: %s", self.state.round, stop)
                break

            reflection = await self._reflect()
            if reflection.get("sufficient"):
                self.state.stop_reason = (
                    "reflector judged research sufficient"
                    + (f": {reflection.get('reason', '')}" if reflection.get("reason") else "")
                )
                logger.info("[Deep] Stop: %s", self.state.stop_reason)
                break
            # Reflector's verdict is advisory; its open questions seed the
            # next round's query generation.
            missing = [str(q) for q in (reflection.get("missing") or []) if str(q).strip()]
            prev_missing = {q.strip().lower() for q in self.state.open_questions}
            has_new_missing = any(q.strip().lower() not in prev_missing for q in missing)
            if missing:
                self.state.open_questions = missing[:10]
            # D1.4 (2026-11-25) — the old dithering guardrail is GONE. It
            # counted every insufficient verdict and never reset, so it
            # stopped run 8974fc08b83f at round 2 of 5 while that round had
            # just extracted 13 brand-new facts. The stall it really caught —
            # repeated verdicts with nothing new to chase — is exactly the
            # "2 consecutive rounds without new facts" mechanical stop, which
            # keys on productivity rather than reflector mood and fires first
            # anyway. The reflector stays advisory; mechanical caps are the
            # backstop. The counter is kept (reset on productive rounds) for
            # state observability.
            productive = self.state.rounds_without_new_facts == 0
            if productive:
                self.state.consecutive_insufficient = 0
            elif not has_new_missing:
                self.state.consecutive_insufficient += 1

        # Exhaustion is best-effort, never a crash: whatever state exists,
        # produce the report from it.
        report = await self._write_report()
        self.state.report = report
        self._persist()
        self._emit_progress()
        return self._result()

    def _emit_progress(self) -> None:
        """Push a progress snapshot to the callback (swallowing callback errors)."""
        if self.progress_callback is None:
            return
        try:
            self.progress_callback(self.progress())
        except Exception as e:  # noqa: BLE001 — never let observability kill a run
            logger.warning("[Deep] progress callback failed: %s", e)

    def _result(self) -> dict:
        """Final response shape for the CLI (Chunk 3) and server (Chunk 4+)."""
        return {
            "topic": self.topic,
            "report": self.state.report or {},
            "stop_reason": self.state.stop_reason,
            "rounds_used": self.state.round,
            "progress": self.progress(),
            "state": self.state.to_json(),
            "run_id": self.run_id,
            "persisted_path": self.persisted_path,
        }

    async def _run_round(self, queries: list[str]) -> None:
        """One round: parallel sweeps, consensus-ranked scrape selection,
        focused extraction.

        D1.1 (2026-11-25): the queries sweep IN PARALLEL (they were serial —
        3 queries × ~20s each ≈ 60s of dead time per round), the discovered
        pool is ranked once for the whole round (the old per-query selection
        walked `reversed(url_index)`, inverting engine rank every query and
        skipping Tavily #1–#3 + Exa #1 in every historical run), and
        `scrapes_per_round` is a per-ROUND cap (it used to fire per query,
        3× over). Extraction is batched across the round's pages.

        URLs discovered but not scraped (budget) stay in the citation index
        and can be selected in a later round. Every scrape attempt marks the
        URL visited — failures are not retried round after round (but their
        engine snippets may still be extracted, D2.1).
        """
        self.state.round += 1
        self._round_queries = list(queries)
        round_new_facts = 0
        pages: list[tuple[str, str]] = []
        rescue_pages: list[tuple[str, str]] = []

        if self.state.llm_calls >= self.config["max_llm_calls"]:
            # Chunk 6: abort-and-report — once the LLM budget is gone, further
            # sweeps would burn engine quota for content we cannot extract.
            logger.warning("[Deep] Round %d: LLM budget exhausted before sweeps; aborting round (will report)", self.state.round)
        else:
            # D1.1: parallel sweeps across the round's fresh queries.
            sweep_results = await asyncio.gather(*[self._sweep(q) for q in queries])
            per_query_urls: list[list[str]] = []
            hits_by_url: dict[str, dict] = {}
            for urls, _engine_status, hits in sweep_results:
                per_query_urls.append(urls)
                self._register_urls(urls)
                for h in hits:
                    u = str(h.get("url") or "")
                    if not u:
                        continue
                    prev = hits_by_url.get(u)
                    if prev is None or len(str(h.get("snippet") or "")) > len(str(prev.get("snippet") or "")):
                        hits_by_url[u] = h

            # Scrape selection: consensus-ranked over the whole round's
            # discoveries plus the unscraped pool from earlier rounds.
            budget_left = self.config["max_urls"] - self.state.urls_scraped
            limit = max(0, min(self.config["scrapes_per_round"], budget_left))
            selected = self._select_scrape_pool(per_query_urls, hits_by_url, limit)
            if not selected:
                logger.info("[Deep] Round %d: nothing new to scrape", self.state.round)
            else:
                logger.info(
                    "[Deep] Round %d: scraping %d URLs (consensus-ranked from %d candidates)",
                    self.state.round, len(selected), len(self.state.url_index),
                )
                self.state.visited_urls.update(selected)
                pages = await self._scrape(selected)
                self.state.urls_scraped += len(selected)
                got = {u for u, _ in pages}
                # D2.1: snippet rescue — a selected URL that failed all
                # scrapers (bot-walled NEJM/Elsevier/Reuters) still contributes
                # its engine-indexed excerpt to extraction instead of
                # disappearing from the run.
                for u in (u for u in selected if u not in got):
                    h = hits_by_url.get(u)
                    if not h:
                        continue
                    snippet = " ".join(str(h.get("snippet") or "").split())
                    if len(snippet) < 80:
                        continue
                    rescue_pages.append((
                        u,
                        "[SEARCH ENGINE INDEXED EXCERPT — the full page could not be read "
                        "(bot-walled or unreachable). Extract cautiously; the excerpt may "
                        "be truncated or paraphrased by the search engine.]\n"
                        f"TITLE: {str(h.get('title') or '')}\n"
                        f"PUBLISHED: {str(h.get('published') or '')}\n"
                        f"EXCERPT: {snippet}",
                    ))

            # D2.1: Wikipedia summaries already arrived via the engine hits —
            # feed them to extraction WITHOUT spending a scrape slot (their
            # clean MediaWiki text is the whole point of the API engine).
            wiki_pages: list[tuple[str, str]] = []
            for u, h in hits_by_url.items():
                if h.get("engine") != "wikipedia":
                    continue
                if u in self.state.visited_urls or u in self._contributed_wiki:
                    continue
                snippet = " ".join(str(h.get("snippet") or "").split())
                if len(snippet) < 80:
                    continue
                self._contributed_wiki.add(u)
                wiki_pages.append((
                    u,
                    "[WIKIPEDIA API SUMMARY — clean MediaWiki text; the page itself was "
                    "not scraped.]\n"
                    f"TITLE: {str(h.get('title') or '')}\n"
                    f"SUMMARY: {snippet}",
                ))
                if len(wiki_pages) >= 2:
                    break

            all_pages = wiki_pages + pages + rescue_pages
            if all_pages:
                # D1.1: one extraction per round's pages when small; bigger
                # rounds split into sequential batches (LLM budget bounds it).
                for i in range(0, len(all_pages), _EXTRACT_BATCH_PAGES):
                    batch = all_pages[i : i + _EXTRACT_BATCH_PAGES]
                    valid = [
                        self.state.url_index.index(u) + 1
                        for u, _ in batch
                        if u in self.state.url_index
                    ]
                    extract = await self._extract_new_facts(batch, valid_indices=valid)
                    round_new_facts += self._merge_extracted(extract, valid_indices=valid)

        if round_new_facts > 0:
            self.state.rounds_without_new_facts = 0
        else:
            self.state.rounds_without_new_facts += 1
        logger.info(
            "[Deep] Round %d done: %d new facts, %d total, %d sources",
            self.state.round, round_new_facts, len(self.state.facts), len(self.state.url_index),
        )

    # -- agent hooks (inject fakes in tests; real impls hit the agent) --------

    async def _sweep(self, query: str) -> tuple[list[str], dict, list[dict]]:
        """URL discovery for one query: engines only, no scraping.

        Returns (discovered_urls, engine_status, engine_hits). Also counts one
        call per engine that was actually attempted (not skipped) for the
        politeness budget.

        D2.1 (2026-11-25): the structured hits flow through so scrape
        selection can score candidates and failed scrapes can be rescued by
        their snippets. Tolerates 3-tuple returns from older agent fakes
        (tests) — hits come back empty then.
        """
        result = await self.agent.run_sweep(query, scrape_top=0)
        if result is None:  # cancellation guard (mirrors run_research)
            return [], {}, []
        if len(result) >= 4:
            _payload, engine_status, urls, hits = result[0], result[1], result[2], result[3]
        else:
            _payload, engine_status, urls = result
            hits = []
        for name, status in engine_status.items():
            if status != "skipped":
                self._count_engine_call(name)
        return list(urls), engine_status, list(hits)

    async def _scrape(self, urls: list[str]) -> list[tuple[str, str]]:
        """Scrape URLs through the agent's fallback chain; returns usable (url, body) pairs.

        Failed scrapes are dropped here (the caller has already marked the
        URLs visited, so failures are not retried in later rounds). D2.1:
        bot-wall-ish failures feed the per-run host memory, so later rounds
        stop spending slots on hosts that refuse us.
        """
        if not urls:
            return []
        focus_parts = [self.topic, *self._round_queries, *self.state.open_questions[:3]]
        focus = "\n".join(p for p in focus_parts if p)
        session = await self.agent._get_aiohttp_session()
        bodies = await asyncio.gather(
            *[_mrsa._scrape_with_fallback(session, u, _mrsa.SCRAPERS, focus=focus) for u in urls]
        )
        pages: list[tuple[str, str]] = []
        for url, body in zip(urls, bodies):
            if body and not body.startswith("Failed to scrape"):
                pages.append((url, body))
            else:
                self._note_scrape_failure(url, body or "no scrapers available")
        return pages

    def _note_scrape_failure(self, url: str, error: str) -> None:
        """D2.1: count bot-wall-ish scrape failures per host.

        A host that refused us twice (NEJM/Elsevier/Reuters-class bot-walls)
        gets skipped by future selection — those 55s four-scraper failure
        chains per URL never pay off again this run. The engine snippets for
        that host's URLs still reach extraction via snippet rescue.
        """
        if not _mrsa._BOTWALLISH_RE.search(error or ""):
            return
        host = _host_of(url)
        if host:
            self.state.host_fail_counts[host] = self.state.host_fail_counts.get(host, 0) + 1
            logger.info("[Deep] Bot-wall-ish failure on %s (%d this run)", host, self.state.host_fail_counts[host])

    def _select_scrape_pool(self, per_query_urls: list[list[str]],
                            hits_by_url: dict[str, dict], limit: int) -> list[str]:
        """Consensus-ranked scrape selection for one round (D1.1, 2026-11-25).

        Replaces the old `reversed(url_index)` slice, which inverted engine
        rank every query: every historical run skipped Tavily #1–#3 + Exa #1
        (the official model cards, the upstream PRs, the NEJM RCT) and
        scraped only each engine's tail. Ranking, highest first:

        - seed URLs parsed from the topic (explicit targets, D3.1)
        - hop URLs the extractor flagged worth visiting (D3.3)
        - cross-query consensus (discovered by more fresh queries)
        - keyword overlap between the hit's title+snippet and the focus
        - engine rank within its query (forward — engines rank by relevance)

        Wikipedia URLs are skipped (their API text arrives via hits); hosts
        with >=2 bot-walled failures this run are skipped (D2.1). Ties break
        toward earlier registration (higher engine rank).
        """
        if limit <= 0:
            return []
        state = self.state
        focus_text = "\n".join(
            [self.topic, *self._round_queries, *state.open_questions[:5]]
        )
        tokens = _mrsa._focus_tokens(focus_text)
        consensus: dict[str, int] = {}
        rank: dict[str, int] = {}
        for lst in per_query_urls:
            for i, u in enumerate(dict.fromkeys(lst)):
                consensus[u] = consensus.get(u, 0) + 1
                rank[u] = min(rank.get(u, 10**9), i)

        def _snippet_overlap(url: str) -> int:
            h = hits_by_url.get(url)
            if not h:
                return 0
            text = f"{h.get('title') or ''} {h.get('snippet') or ''}"
            return len(tokens & _mrsa._focus_tokens(text))

        scored: list[tuple[float, int, str]] = []
        for pos, url in enumerate(state.url_index):
            if url in state.visited_urls:
                continue
            if _mrsa._is_wikipedia_url(url):
                continue
            if state.host_fail_counts.get(_host_of(url), 0) >= 2:
                continue
            score = (
                1000 * (url in state.seed_urls)
                + 500 * (url in state.hop_urls)
                + 100 * consensus.get(url, 0)
                + 50 * _snippet_overlap(url)
                + max(0, 20 - min(rank.get(url, 20), 20))
            )
            scored.append((-score, pos, url))
        scored.sort()
        return [u for _, _, u in scored[:limit]]

    # -- extraction merge (mechanics; the extractor prompt is Chunk 3) ----------

    def _merge_extracted(self, extract: Optional[dict],
                         valid_indices: Optional[list[int]] = None) -> int:
        """Merge an extractor output into state; returns count of NEW unique facts.

        Repeat facts bump corroboration instead of duplicating. Citations
        outside the allowed range are dropped (hallucinated indices):
        - valid_indices given (deep flow): only this extraction batch's
          global indices are citable — a fact may not cite a source it never
          read (live bug: the report writer cited unscraped URLs).
        - valid_indices None (direct callers): the whole index is citable
          (the old behavior, kept for compatibility).

        D1.3: inline [N] markers in fact text are parsed and unioned with the
        citations array; markers are stripped from the stored text.
        D1.4: `corroborations` ({known_fact, citations}) bump corroboration
        and union citations on existing facts instead of being unreachable
        (the old dedup made repeat-confirmation a contradiction with the
        extractor's "do not repeat" instruction).
        D3.3: new_urls_worth_visiting are registered AND flagged as hop URLs
        (priority next round).
        """
        if not extract or not isinstance(extract, dict):
            return 0
        if valid_indices is None:
            valid_set = set(range(1, len(self.state.url_index) + 1))
        else:
            valid_set = {c for c in valid_indices if isinstance(c, int) and 1 <= c <= len(self.state.url_index)}
        seen_norm = {" ".join(f.text.split()).lower(): i for i, f in enumerate(self.state.facts)}
        new_count = 0
        for item in extract.get("new_facts") or []:
            if isinstance(item, str):  # tolerate plain-string facts
                item = {"text": item}
            text = " ".join(str(item.get("text", "")).split())
            if not text:
                continue
            # D1.3: inline [N] markers + the citations array, unioned.
            inline: list[int] = []
            for m in _mrsa._CITATION_RE.finditer(text):
                for n in m.group(1).split(","):
                    n = n.strip()
                    if n.isdigit():
                        inline.append(int(n))
            text = _mrsa._SPACE_BEFORE_PUNCT_RE.sub(r"\1", _mrsa._CITATION_RE.sub("", text)).strip()
            if not text:
                continue
            cites = sorted({c for c in list(item.get("citations") or []) + inline
                            if isinstance(c, int) and c in valid_set})
            key = text.lower()
            if key in seen_norm:
                self.state.facts[seen_norm[key]].corroboration += 1
                continue
            seen_norm[key] = len(self.state.facts)
            self.state.facts.append(
                ResearchFact(text=text, citations=cites, round=self.state.round)
            )
            new_count += 1
        # D1.4: corroboration records — independent sources confirming a
        # known fact append their citation and bump the count.
        for item in extract.get("corroborations") or []:
            if isinstance(item, str):
                item = {"known_fact": item}
            known = " ".join(str(item.get("known_fact") or item.get("fact") or item.get("text") or "").split())
            if not known:
                continue
            idx = seen_norm.get(known.lower())
            if idx is None:
                continue  # not an already-known fact — extractor misused the field
            cites = [c for c in (item.get("citations") or []) if isinstance(c, int) and c in valid_set]
            fact = self.state.facts[idx]
            fact.corroboration += 1
            for c in cites:
                if c not in fact.citations:
                    fact.citations.append(c)
        for c in extract.get("contradictions") or []:
            c = " ".join(str(c).split())
            if c and c.lower() not in {x.lower() for x in self.state.contradictions}:
                self.state.contradictions.append(c)
        # D3.3: extractor may flag URLs worth reading next round — register
        # them AND give them hop priority (skip homepages and non-http).
        hop_count = 0
        for u in extract.get("new_urls_worth_visiting") or []:
            if hop_count >= 5:
                break
            u = _mrsa._canonicalize_url(str(u or "").strip())
            if not u.startswith(("http://", "https://")) or not _host_of(u):
                continue
            if not (urlsplit(u).path or "").strip("/"):
                continue  # homepage — not a research target
            if self._register_urls([u]):
                self.state.hop_urls.add(u)
                hop_count += 1
        return new_count

    # -- LLM phase methods ------------------------------------------------------

    async def _generate_queries(self) -> list[str]:
        """Ask the LLM for the next batch of gap-driven queries.

        Round-0 fallback: if the LLM fails or returns nothing usable before
        any research exists, issue the topic itself — the sweep needs at
        least one seed query.
        """
        issued = sorted(self.state.issued_queries)
        issued_block = "\n".join(f"- {q}" for q in issued[-40:]) if issued else "(none yet)"
        n = self.config["queries_per_round"]
        system = (
            "You are a Research Query Planner for an iterative web-research system. "
            "You receive what is already known about a topic and must propose the "
            "next web-search queries that close the biggest remaining gaps. "
            "Output raw JSON only — no prose, no markdown fences."
        )
        user = (
            _utc_date_line()
            + f"TOPIC: {self.topic}\n\n"
            f"WHAT IS ALREADY KNOWN:\n{self.state.state_summary()}\n\n"
            f"QUERIES ALREADY ISSUED (never repeat these):\n{issued_block}\n\n"
            f"TASK: propose exactly {n} distinct web-search queries for the next round.\n"
            "Rules:\n"
            "- Each query targets a specific gap in what is known, or tries to\n"
            "  resolve a listed contradiction, or follows up an open question.\n"
            "- Never repeat an already-issued query (rephrase at most if a\n"
            "  genuinely new angle needs the same keyword).\n"
            "- Be specific: include names, dates, versions, or domains where useful.\n"
            "- Keep queries crisp, 5-10 words, one gap each. Avoid long boolean\n"
            "  OR chains and site: operators — they degrade neural search; use\n"
            "  quotes only for exact names that must match verbatim.\n"
            'Output JSON exactly: {"queries": ["...", ...], "rationale": "one sentence"}\n'
            "Output raw text only."
        )
        out = await self._llm_json(system, user, what="query-plan")
        if not out:
            if self.state.round == 0:
                logger.warning("[Deep] Query planning failed on round 0; falling back to the topic itself")
                return [self.topic]
            return []
        queries = [str(q).strip() for q in (out.get("queries") or []) if str(q).strip()]
        return queries[:n]

    async def _extract_new_facts(self, pages: list[tuple[str, str]],
                                 valid_indices: Optional[list[int]] = None) -> dict:
        """Incremental extractor: new pages in, new facts out.

        valid_indices (D1.3): the global citation indices of THIS batch's
        pages — the extractor is told to cite only these, and
        _merge_extracted enforces it. None (direct callers) falls back to the
        full index. Snippet-rescue and Wikipedia-summary pages carry an
        explicit provenance banner so the extractor knows they are excerpts,
        not full pages.

        The prompt only sees the state summary (not the full transcript) and
        this round's page bodies (capped per page). Output is merged by
        _merge_extracted, which validates citations and dedups.
        """
        max_page_chars = 8000
        pages_block = "\n\n".join(
            f"URL: {url}\nCONTENT:\n{body[:max_page_chars]}"
            for url, body in pages
        )
        if valid_indices is None:
            sources_block = self.state.source_list()
        else:
            sources_block = "\n".join(
                f"  [{i}] {self.state.url_index[i - 1]}"
                for i in sorted(set(valid_indices))
                if 1 <= i <= len(self.state.url_index)
            ) or "  (none)"
        system = (
            "You are a Data Extraction Sub-Agent for an iterative research system. "
            "You receive what is already known and the raw text of newly fetched pages. "
            "Extract only facts that are NOT already known, each tied to its source. "
            "Output raw JSON only — no prose, no markdown fences."
        )
        user = (
            _utc_date_line()
            + f"TOPIC: {self.topic}\n\n"
            f"WHAT IS ALREADY KNOWN (do not repeat these facts):\n{self.state.state_summary()}\n\n"
            f"SOURCES (cite ONLY with [N] indices from this list):\n{sources_block}\n\n"
            f"NEW PAGE CONTENT THIS ROUND:\n{pages_block}\n\n"
            "CRITICAL INSTRUCTIONS:\n"
            "- Extract only NEW substantive facts (dates, names, numbers, claims,\n"
            "  events) that are not in WHAT IS ALREADY KNOWN.\n"
            "- Each fact carries its [N] citation indices matching the SOURCES list\n"
            "  above (as the citations array). Never cite an index outside it.\n"
            "- corroborations: when a page REPEATS a fact already in WHAT IS\n"
            "  ALREADY KNOWN, report it as {\"known_fact\": \"<copy the known fact\"\n"
            "  verbatim from WHAT IS ALREADY KNOWN>, \"citations\": [N]} — this\n"
            "  records independent confirmation without duplicating the fact.\n"
            "- If two sources conflict, record it in contradictions.\n"
            "- List any URL mentioned in the pages that looks worth reading in a\n"
            "  later round in new_urls_worth_visiting.\n"
            "- If the pages contain nothing new, return empty lists — do not invent.\n"
            'Output JSON exactly: {"new_facts": [{"text": "...", "citations": [N]}], '
            '"corroborations": [{"known_fact": "...", "citations": [N]}], '
            '"contradictions": ["..."], "new_urls_worth_visiting": ["https://..."]}\n'
            "Output raw text only."
        )
        out = await self._llm_json(system, user, what="extract")
        return out or {}

    async def _reflect(self) -> dict:
        """Advisory sufficiency judgment; mechanical caps are the real backstop."""
        cfg = self.config
        system = (
            "You are a Research Reflector. You judge whether enough has been "
            "learned about a topic to write a comprehensive, well-sourced report, "
            "or whether further searching would materially improve it. "
            "Output raw JSON only — no prose, no markdown fences."
        )
        user = (
            _utc_date_line()
            + f"TOPIC: {self.topic}\n\n"
            f"RESEARCH STATE:\n{self.state.state_summary()}\n\n"
            f"BUDGET CONTEXT: round {self.state.round} of {cfg['max_rounds']}; "
            f"{max(0, cfg['max_urls'] - self.state.urls_scraped)} URL-scrape budget left.\n\n"
            "JUDGE: is the accumulated knowledge sufficient for a comprehensive report?\n"
            "- Be demanding: sufficient=true only when the topic's key questions\n"
            "  have sourced answers and more searching would mostly repeat.\n"
            "- If not sufficient, list the specific missing questions.\n"
            'Output JSON exactly: {"sufficient": true/false, "confidence": 0.0-1.0, '
            '"missing": ["..."], "reason": "one sentence"}\n'
            "Output raw text only."
        )
        out = await self._llm_json(system, user, what="reflect")
        if not out:
            # Reflector failure: default to insufficient (loop continues until
            # a mechanical cap fires — the safe direction).
            return {"sufficient": False, "confidence": 0.0, "missing": [], "reason": "reflector unavailable"}
        return out

    REPORT_FACT_THRESHOLD = 40  # beyond this, condense before writing

    async def _condense_facts(self) -> Optional[list[str]]:
        """Condense an oversized fact list before report writing (Chunk 6).

        D1.3: input lines carry their [N] citation suffixes (the old version
        dropped f.citations entirely — 47 structured citations vanished
        before the report writer ever saw them, live run c2cb14203801) and
        the condenser is told to keep them.

        Returns a condensed list of dense sentences, or None on failure (the
        report writer then falls back to the truncated state summary).
        """
        lines = []
        for f in self.state.facts:
            cites = ",".join(str(c) for c in f.citations)
            lines.append(f"- {f.text}{f' [{cites}]' if cites else ''}")
        facts_block = "\n".join(lines)
        system = (
            "You are a Research Fact Condenser. You merge redundant research facts "
            "into a shorter list of dense, self-contained sentences without losing "
            "distinct information. Output raw JSON only — no prose, no fences."
        )
        user = (
            f"TOPIC: {self.topic}\n\n"
            f"FACTS ({len(self.state.facts)} total, merge duplicates and near-duplicates):\n"
            f"{facts_block[:24000]}\n\n"
            "CRITICAL INSTRUCTIONS:\n"
            "- Produce at most 40 condensed facts; keep every distinct date, name,\n"
            "  and metric. Do not drop unique information; only merge redundancy.\n"
            "- Keep the [N] citation markers exactly where present — they are the\n"
            "  only link between facts and sources.\n"
            'Output JSON exactly: {"facts": ["...", ...]}\n'
            "Output raw text only."
        )
        out = await self._llm_json(system, user, what="condense")
        if not out:
            return None
        facts = [str(f).strip() for f in (out.get("facts") or []) if str(f).strip()]
        return facts[:40] or None

    async def _write_report(self) -> dict:
        """Final synthesis: full markdown report from accumulated state.

        D1.3 (2026-11-25) citation integrity:
        - A zero-fact run skips the report LLM call entirely — the model
          weights know nothing about the research; a report written from them
          is a hallucination (live: run 8f181af09c75, 0 facts, 38 URLs in the
          SOURCES block → a full clinical report citing URLs it never read).
        - The SOURCES block lists ONLY sources referenced by an extracted
          fact, so the writer cannot see — and cannot cite — unscraped URLs.
        - The report's [N] markers are post-filtered against the cited set:
          anything else (slug-guessed [1], tensor-dimension [256]) is stripped.
        """
        if not self.state.facts:
            logger.warning(
                "[Deep] Zero facts extracted; skipping the report writer (nothing citable)"
            )
            return self._fallback_report()
        # Chunk 6: context safety — an oversized fact list would blow the
        # report prompt; condense first (falls back to truncation on failure).
        if len(self.state.facts) > self.REPORT_FACT_THRESHOLD:
            logger.info("[Deep] %d facts exceed the report threshold; condensing first", len(self.state.facts))
            condensed = await self._condense_facts()
            if condensed:
                facts_block = (
                    "CONDENSED FACTS (merged from "
                    f"{len(self.state.facts)} raw facts):\n" + "\n".join(f"- {f}" for f in condensed)
                )
            else:
                facts_block = self.state.state_summary(max_facts=40) + "\n(...older facts truncated)"
        else:
            facts_block = self.state.state_summary(max_facts=60)
        # Cited set: every [N] marker actually present in the facts the
        # writer will see (global indices — non-contiguous numbering is fine).
        cited = sorted({
            int(n)
            for m in _mrsa._CITATION_RE.finditer(facts_block)
            for n in m.group(1).split(",")
            if n.strip().isdigit() and 1 <= int(n) <= len(self.state.url_index)
        })
        sources_block = "\n".join(
            f"  [{i}] {self.state.url_index[i - 1]}" for i in cited
        ) or "  (none — facts carried no citation markers)"
        system = (
            "You are a Research Report Writer. You write a final, comprehensive, "
            "well-structured markdown report strictly from the provided research "
            "facts. Never invent facts; never cite a source not in the list. "
            "Output raw JSON only — no prose, no markdown fences."
        )
        user = (
            _utc_date_line()
            + f"TOPIC: {self.topic}\n\n"
            f"RESEARCH STATE (all accumulated facts):\n{facts_block}\n\n"
            f"SOURCES (every [N] citation must match this list):\n{sources_block}\n\n"
            "CRITICAL INSTRUCTIONS:\n"
            "- Write report_markdown as a full markdown report: an opening\n"
            "  paragraph, ## sections organizing the findings, and every claim\n"
            "  cited with [N] matching the SOURCES list.\n"
            "- Include a ## Contradictions section if contradictions exist.\n"
            "- summary: a 2-4 sentence executive summary.\n"
            "- open_gaps: questions the research could not answer.\n"
            "- Do not pad; if facts are sparse, say so plainly.\n"
            'Output JSON exactly: {"title": "...", "summary": "...", '
            '"report_markdown": "...", "open_gaps": ["..."]}\n'
            "Output raw text only."
        )
        out = await self._llm_json(system, user, what="report")
        if not out or not str(out.get("report_markdown", "")).strip():
            logger.warning("[Deep] Report writer failed or produced no markdown; using state-derived fallback report")
            return self._fallback_report()
        # Post-filter: strip any [N] the writer invented (not in the cited set).
        keep = set(cited)
        md = _mrsa._CITATION_RE.sub(
            lambda m: m.group(0)
            if all(int(x.strip()) in keep for x in m.group(1).split(","))
            else "",
            str(out["report_markdown"]),
        )
        md = _mrsa._SPACE_BEFORE_PUNCT_RE.sub(r"\1", md)
        # The markdown cites GLOBAL indices ([8], [16], [25]...) while the
        # API's `sources` field is a plain list — append the global-indexed
        # source list to the report so the numbering is self-contained.
        if cited:
            md += "\n\n## Sources\n" + "\n".join(
                f"  [{i}] {self.state.url_index[i - 1]}" for i in cited
            )
        out["report_markdown"] = md
        # Programmatic source list — the cited sources only (never trust the
        # LLM with URLs; never surface URLs no fact referenced).
        out["sources"] = [self.state.url_index[i - 1] for i in cited]
        return out

    def _fallback_report(self) -> dict:
        """Report built purely from state — used when the report LLM call fails
        or when zero facts were extracted (D1.3: no LLM report from nothing)."""
        lines = [
            f"# Research Report: {self.topic}",
            "",
        ]
        if not self.state.facts:
            lines.append(
                "_(No verifiable facts could be extracted from the accessible "
                "sources during this run — many sources were bot-walled or "
                "unreadable. No report is written; the source discovery list is "
                "below for manual follow-up.)_"
            )
        else:
            lines.append(
                "_(Report writer LLM call failed; this is a mechanical digest of the "
                "accumulated research state.)_"
            )
        lines.append("")
        lines.append("## Findings")
        if self.state.facts:
            for f in self.state.facts:
                cites = ",".join(str(c) for c in f.citations)
                suffix = f" [{cites}]" if cites else ""
                lines.append(f"- {f.text}{suffix}")
        else:
            lines.append("_No facts were extracted during the run._")
        if self.state.contradictions:
            lines.extend(["", "## Contradictions"])
            lines.extend(f"- {c}" for c in self.state.contradictions)
        lines.extend(["", "## Open Gaps"])
        if self.state.open_questions:
            lines.extend(f"- {q}" for q in self.state.open_questions)
        else:
            lines.append("_No explicitly tracked open questions._")
        lines.extend(["", "## Sources Discovered"])
        lines.extend(f"  [{i + 1}] {url}" for i, url in enumerate(self.state.url_index))
        cited = sorted({
            c for f in self.state.facts for c in f.citations
            if 1 <= c <= len(self.state.url_index)
        })
        return {
            "title": f"Research Report: {self.topic}",
            "summary": (
                "Mechanical digest generated after the report-writer LLM call failed."
                if self.state.facts
                else "No facts could be extracted from accessible sources; no report written."
            ),
            "report_markdown": "\n".join(lines),
            "open_gaps": list(self.state.open_questions),
            "sources": [self.state.url_index[i - 1] for i in cited],
        }

    # -- LLM plumbing ------------------------------------------------------------

    async def _llm_json(self, system: str, user: str, *, what: str = "") -> Optional[dict]:
        """Single choke point for every LLM call in a deep run.

        - Enforces the max_llm_calls budget (returns None when exhausted).
        - Bumps state.llm_calls before the call so a hang still counts.
        - Mirrors compress_with_model's calling conventions: /no_think prefix,
          temperature 0.1, thinking disabled via chat_template_kwargs.
        - Extracts the first JSON object robustly; returns None on failure so
          callers can fall back gracefully.
        """
        if self.state.llm_calls >= self.config["max_llm_calls"]:
            logger.warning("[Deep] LLM call budget exhausted; refusing %s call", what)
            return None
        self.state.llm_calls += 1
        label = f"{what or 'llm'} call #{self.state.llm_calls}"
        for attempt in range(2):  # one retry on transient failure
            try:
                response = await self.agent.openai_client.chat.completions.create(
                    model=self.agent.model_name,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": "/no_think\n" + user},
                    ],
                    temperature=0.1,
                    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
                )
                raw_text = response.choices[0].message.content or ""
                extracted = searchie_utils.extract_first_json(raw_text)
                if extracted is not None:
                    return extracted
                logger.warning(
                    "[Deep] %s returned no parseable JSON (raw: %.300r)", label, raw_text,
                )
                return None  # deterministic garbage: retrying the same prompt rarely helps
            except Exception as e:  # noqa: BLE001 — network/LLM flakiness gets one retry
                logger.warning("[Deep] %s attempt %d failed: %s", label, attempt + 1, e)
                if attempt == 1:
                    return None
        return None  # unreachable

    # -- registration / dedup helpers --------------------------------------------

    def _register_urls(self, urls: list[str]) -> list[str]:
        """Add URLs to the global citation index; return the ones that are new.

        New URLs get appended to url_index (permanent [N] slots, never
        reassigned); already-known URLs are ignored. D2.2: incoming URLs are
        canonicalized first so arXiv/GitHub/tracking-param variants collapse.
        """
        new_urls: list[str] = []
        for url in urls:
            url = _mrsa._canonicalize_url((url or "").strip())
            if not url or url in self.state.visited_urls or url in self.state.url_index:
                continue
            self.state.url_index.append(url)
            new_urls.append(url)
        return new_urls

    def _mark_queries_issued(self, queries: list[str]) -> list[str]:
        """Record queries as issued; return only those not issued before.

        Normalization is lowercase + whitespace-collapsed, matching the
        spirit of server.py's cache-key normalization.
        """
        fresh: list[str] = []
        for q in queries:
            q = " ".join((q or "").split()).strip()
            if not q:
                continue
            key = q.lower()
            if key in self.state.issued_queries:
                continue
            self.state.issued_queries.add(key)
            fresh.append(q)
        return fresh

    def _count_engine_call(self, engine: str) -> None:
        self.state.engine_calls[engine] = self.state.engine_calls.get(engine, 0) + 1

    # -- budget / stop conditions -------------------------------------------------

    def _budget_exceeded(self) -> Optional[str]:
        """Return a stop reason if a mechanical cap fired, else None.

        Mechanical caps are the backstop; the reflector's verdict is
        advisory (deepplan.md design decision 2).
        """
        cfg = self.config
        elapsed = time.time() - self.state.started_at
        if self.state.round >= cfg["max_rounds"]:
            return f"max_rounds ({cfg['max_rounds']}) reached"
        if elapsed >= cfg["max_seconds"]:
            return f"max_seconds ({cfg['max_seconds']:.0f}s) elapsed"
        if self.state.llm_calls >= cfg["max_llm_calls"]:
            return f"max_llm_calls ({cfg['max_llm_calls']}) reached"
        if self.state.urls_scraped >= cfg["max_urls"]:
            return f"max_urls ({cfg['max_urls']}) reached"
        if self.state.rounds_without_new_facts >= 2:
            return "2 consecutive rounds without new facts"
        return None

    # -- progress (groundwork for the Chunk 5 job endpoint) -----------------------

    def progress(self) -> dict:
        """Snapshot of run progress for polling endpoints and logging."""
        return {
            "topic": self.topic,
            "round": self.state.round,
            "max_rounds": self.config["max_rounds"],
            "facts": len(self.state.facts),
            "contradictions": len(self.state.contradictions),
            "sources": len(self.state.url_index),
            "urls_scraped": self.state.urls_scraped,
            "llm_calls": self.state.llm_calls,
            "stop_reason": self.state.stop_reason,
            "elapsed_seconds": round(time.time() - self.state.started_at, 1),
            "done": self.state.report is not None,
        }


# --- CLI entry point (Chunk 3) ------------------------------------------------
#
# Standalone deep-research run against the real engines + LLM:
#
#   .venv/bin/python deep_research.py --topic "recent developments in CRISPR 2025"
#   .venv/bin/python deep_research.py --topic "..." --max-rounds 2 --json
#
# The same controller is what server.py will call in Chunk 4/5.


def _parse_args():
    import argparse
    parser = argparse.ArgumentParser(description="Searchie deep research (iterative report mode)")
    parser.add_argument("--topic", type=str, required=True, help="The research topic")
    parser.add_argument("--max-rounds", type=int, default=None, help="Override SEARCHIE_DEEP_MAX_ROUNDS")
    parser.add_argument("--max-seconds", type=float, default=None, help="Override SEARCHIE_DEEP_MAX_SECONDS")
    parser.add_argument("--json", action="store_true", help="Print the full result JSON instead of just the report")
    parser.add_argument("--resume", type=str, default=None, metavar="FILE", help="Resume a persisted run snapshot from research_runs/ (idempotent if already finished)")
    parser.add_argument("--debug", action="store_true", help="Enable debug logging")
    return parser.parse_args()


async def _cli_main() -> None:
    args = _parse_args()
    if args.debug:
        logger.setLevel(logging.DEBUG)
        logging.getLogger("MegaResearchSubAgent").setLevel(logging.DEBUG)

    config = deep_config()
    if args.max_rounds is not None:
        config["max_rounds"] = max(1, args.max_rounds)
    if args.max_seconds is not None:
        config["max_seconds"] = max(1.0, args.max_seconds)

    agent = _mrsa.MegaResearchSubAgent()
    try:
        if args.resume:
            controller = DeepResearchController.from_saved(agent, args.resume, config=config)
            logger.info("[Deep] Resuming run from %s", args.resume)
        else:
            controller = DeepResearchController(agent, args.topic, config=config)
        result = await controller.run()
    finally:
        await agent.close()

    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        report = result.get("report") or {}
        print(report.get("report_markdown") or "(no report produced)")
        print("\n---")
        print(f"stop_reason: {result.get('stop_reason')}")
        print(f"rounds_used: {result.get('rounds_used')}")
        progress = result.get("progress") or {}
        print(
            f"facts: {progress.get('facts')} | sources: {progress.get('sources')} "
            f"| llm_calls: {progress.get('llm_calls')} | elapsed: {progress.get('elapsed_seconds')}s"
        )
        print(f"run_id: {result.get('run_id')} | snapshot: {result.get('persisted_path')}")


if __name__ == "__main__":
    asyncio.run(_cli_main())
