"""Searchie offline regression eval (P3.3, 2026-11-25).

Two check groups:

  Group A (always, no network/LLM): pure-function checks against frozen
  fixtures — ticker detection (incl. the two 2026-11-25 live regression
  queries), JSON extraction (brace traps), citation binding, nav-dump /
  bot-wall classification, scrape-target selection, recency mapping.

  Group B (default on when the LLM endpoint answers): compression structural
  checks on frozen sweep payloads — run the real compressor against the
  local LLM and verify the output SHAPE mechanically (parseable JSON,
  fact floor, citations resolve to real source indices, no empty arrays).

  Live canary (opt-in, --live): 5 queries through the real API on :21000.
  Burn engine quota — run manually before releases/model swaps only.

Run from the searchie root:

    .venv/bin/python evals/run_eval.py            # Group A + B
    .venv/bin/python evals/run_eval.py --group-a  # pure checks only
    .venv/bin/python evals/run_eval.py --live     # + live canary (quota!)
    .venv/bin/python evals/run_eval.py --capture "query text"
                                                  # freeze a real sweep
                                                  payload as a fixture

Exit code 0 = all checks pass.
"""

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import financial_data as fd  # noqa: E402
import mega_research_sub_agent as mrsa  # noqa: E402
import searchie_utils as su  # noqa: E402

FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures"

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, ok, detail))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail and not ok else ""))


# --- Group A: pure checks -----------------------------------------------------


def check_ticker_detection() -> None:
    print("[A] ticker detection (P1.1)")
    cases = [
        # (query, expected tickers or [] for none)
        ("latest frontier LLMs released in late 2026 from OpenAI Anthropic Google and Qwen", []),
        ("open-weight frontier LLMs late 2026 DeepSeek Llama Qwen benchmarks and architectures", []),
        ("solution method metadata adapt together canada", []),
        ("solar panel efficiency comparison", []),
        ("google releases new model", []),
        ("apple pie recipe", []),
        ("meta analysis of studies", []),
        ("what is USA GDP", []),
        ("$GOOGL news", ["GOOGL"]),
        ("BTC-USD chart", ["BTC-USD"]),
        ("EURUSD=X forecast", ["EURUSD=X"]),
        ("compare AAPL and MSFT", ["AAPL", "MSFT"]),
        ("google stock price", ["GOOGL"]),
        ("how is bitcoin doing", ["BTC-USD"]),
        ("AAPL stock price today", ["AAPL"]),
        ("treated 2x6 price Lowe's Rohnert Park CA", []),
    ]
    for query, expected in cases:
        got = fd.detect_tickers(query)
        check(f"detect_tickers({query[:48]!r})", got == expected, f"expected {expected}, got {got}")


def check_json_extraction() -> None:
    print("[A] JSON extraction (P1.5)")
    text = (
        '{"report_markdown": "use dict.get(k) for lookups} like this", '
        '"consolidated_facts": ["a {b} c"], "ok": 1}'
    )
    result = su.extract_first_json(text)
    check("brace-in-string payload parses", result is not None and result.get("ok") == 1)
    check("simple fenced JSON", su.extract_first_json('```json\n{"a": 1}\n```') == {"a": 1})
    check("no JSON returns None", su.extract_first_json("plain text") is None)


def check_citation_binding() -> None:
    print("[A] citation binding (P1.6)")
    urls = ["https://a.com", "https://b.com", "https://c.com"]
    r = mrsa._bind_citations(["Released on the 17th, respectively [1][2][3]."], urls)
    check("no stranded space before punctuation", r[0]["text"] == "Released on the 17th, respectively.",
          f"got {r[0]['text']!r}")
    check("all markers bound", r[0]["source_urls"] == urls)
    r2 = mrsa._bind_citations(["AAPL hit $200 in June 2025 [1]."], urls)
    check("single marker clean", r2[0]["text"] == "AAPL hit $200 in June 2025.")


def check_scrape_classification() -> None:
    print("[A] scrape classification (P1.4 + F5)")
    nav = "\n".join(f"- [{2026 - i}](/{2026 - i}/)" for i in range(60)) + "\n"
    check("nav dump classified", mrsa._looks_like_nav_dump(nav))
    article = "# Post\n\n" + "Real prose sentence with content. " * 200 + "\n[link](https://x)\n"
    check("article not classified", not mrsa._looks_like_nav_dump(article))
    stub = "Warning: This page maybe requiring CAPTCHA or login.\nPlease verify.\n" + "x" * 30
    check("bot-wall stub classified", mrsa._is_bot_wall_stub(stub))
    check("bot-wall stub is not a nav dump", not mrsa._looks_like_nav_dump(stub))

    # Frozen real-ish fixtures if present
    for fx in sorted(FIXTURE_DIR.glob("scrape_*.txt")):
        body = fx.read_text()
        expected = "navdump" in fx.stem
        check(f"fixture {fx.name}", mrsa._looks_like_nav_dump(body) == expected)


def check_scrape_selection() -> None:
    print("[A] scrape-target selection (P1.2)")
    wiki = "https://en.wikipedia.org/wiki/Qwen"
    tav = ["https://t.example/1", "https://t.example/2", "https://t.example/3"]
    exa = ["https://e.example/1", "https://e.example/2"]
    targets = mrsa._select_scrape_targets([[wiki], tav, exa], 3)
    check("wikipedia skipped, engines interleaved",
          targets == ["https://t.example/1", "https://e.example/1", "https://t.example/2"],
          f"got {targets}")
    check("wiki-only selects nothing", mrsa._select_scrape_targets([[wiki]], 3) == [])


def check_recency() -> None:
    print("[A] recency mapping (P3.1/D4)")
    check("breaking -> 7d", mrsa._recency_days("breaking news about GPUs") == 7)
    check("latest -> 90d", mrsa._recency_days("latest frontier LLMs") == 90)
    check("this week -> 14d", mrsa._recency_days("this week in AI") == 14)
    check("2026 -> 365d", mrsa._recency_days("models of 2026") == 365)
    check("no recency -> None", mrsa._recency_days("history of the steam engine") is None)
    check("tavily bucket week", mrsa._tavily_time_range(7) == "week")
    check("exa cutoff is ISO date", mrsa._exa_start_published_date(30).startswith("20"))


# --- Group B: compression structural checks on frozen payloads ----------------


def _load_compression_fixtures() -> list[dict]:
    out = []
    for fx in sorted(FIXTURE_DIR.glob("compression_*.json")):
        try:
            out.append(json.loads(fx.read_text()))
        except json.JSONDecodeError as e:
            print(f"  [WARN] fixture {fx.name} unreadable: {e}")
    return out


async def check_compression_fixtures() -> None:
    print("[B] compression structural checks (frozen sweeps, real LLM)")
    fixtures = _load_compression_fixtures()
    if not fixtures:
        check("compression fixtures exist", False, "no compression_*.json in evals/fixtures/ — run --capture first")
        return
    agent = mrsa.MegaResearchSubAgent()
    try:
        for fx in fixtures:
            name = fx.get("name", fx.get("topic", "?"))[:40]
            urls = fx.get("discovered_urls") or []
            t0 = time.monotonic()
            result = await agent.compress_with_model(
                fx.get("payload", ""), fx.get("topic", "eval"),
                ticker_context=fx.get("ticker_context", ""),
                discovered_urls=urls or None,
            )
            elapsed = time.monotonic() - t0
            check(f"{name}: no error field", not result.get("error"), str(result.get("error"))[:120])
            facts = result.get("consolidated_facts") or []
            check(f"{name}: fact floor (>=3)", len(facts) >= 3, f"got {len(facts)}")
            links = result.get("critical_links") or []
            check(f"{name}: links floor (>=2)", len(links) >= 2, f"got {len(links)}")
            # Every bound citation index must resolve to a real fixture URL.
            n_urls = min(len(urls), 10)
            bound = result.get("facts_with_citations") or []
            bad = [f for f in bound if len(f.get("source_urls", [])) > 0 and
                   any(u not in urls for u in f["source_urls"])]
            check(f"{name}: citations resolve to real URLs", not bad,
                  f"{len(bad)} facts cite unknown URLs")
            if urls:
                with_cites = [f for f in bound if f.get("source_urls")]
                check(f"{name}: some facts carry citations", len(with_cites) >= 1,
                      f"{len(with_cites)}/{len(bound)}")
            print(f"    ({name}: {len(facts)} facts, {len(links)} links, {elapsed:.0f}s)")
    finally:
        await agent.close()


# --- Live canary (opt-in) ------------------------------------------------------


def check_live_canary() -> None:
    print("[LIVE] canary — burns engine quota; intended before releases")
    import urllib.request

    queries = [
        "latest frontier LLMs released in late 2026 from OpenAI Anthropic Google and Qwen",
        "open-weight frontier LLMs late 2026 DeepSeek Llama Qwen benchmarks and architectures",
        "what is the capital of Australia",
        "SPY stock price today",
        "https://example.com/",
    ]
    for q in queries:
        req = urllib.request.Request(
            "http://localhost:21000/chat",
            data=json.dumps({"sender": "eval-canary", "query": q}).encode(),
            headers={"Content-Type": "application/json"},
        )
        t0 = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                d = json.loads(resp.read())
            elapsed = time.monotonic() - t0
            is_url = q.startswith("http")
            if is_url:
                ok = bool((d.get("page") or {}).get("content"))
                check(f"read canary {q[:40]!r}", ok, "empty page")
            else:
                ok = bool(d.get("consolidated_facts")) and not d.get("error")
                check(f"research canary {q[:40]!r}", ok, str(d.get("error"))[:120])
            print(f"    ({elapsed:.0f}s)")
        except Exception as e:  # noqa: BLE001
            check(f"canary {q[:40]!r}", False, str(e)[:120])


# --- Fixture capture ------------------------------------------------------------


async def capture(query: str) -> None:
    """Run a real sweep and freeze payload + URLs as a compression fixture."""
    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    agent = mrsa.MegaResearchSubAgent()
    try:
        result = await agent.run_sweep(query)
        payload, engine_status, discovered_urls = result[0], result[1], result[2]  # 4-tuple tolerant
    finally:
        await agent.close()
    stamp = time.strftime("%Y%m%d-%H%M%S")
    slug = "".join(c if c.isalnum() else "-" for c in query.lower())[:40].strip("-")
    fx = {
        "name": f"{stamp} {slug}",
        "topic": query,
        "payload": payload,
        "discovered_urls": discovered_urls,
        "engine_status": engine_status,
    }
    path = FIXTURE_DIR / f"compression_{stamp}_{slug[:24]}.json"
    path.write_text(json.dumps(fx, indent=2, ensure_ascii=False))
    print(f"captured: {path} (payload {len(payload)} chars, {len(discovered_urls)} urls)")


# --- Main -----------------------------------------------------------------------


def check_deep_layer() -> None:
    print("[A] deep-research layer (D1/D2/D3, 2026-11-25)")
    # D2.2 canonicalization
    check("arxiv variants collapse",
          mrsa._canonicalize_url("https://arxiv.org/pdf/2509.13765") == "https://arxiv.org/abs/2509.13765",
          mrsa._canonicalize_url("https://arxiv.org/pdf/2509.13765"))
    check("tracking params stripped",
          mrsa._canonicalize_url("https://e.com/p?utm_source=x&id=1") == "https://e.com/p?id=1")
    check("github owner/repo case-insensitive",
          mrsa._canonicalize_url("https://GitHub.com/WeiboAI/VibeThinker") == "https://github.com/weiboai/vibethinker/")
    # D2.2 raw rewrites
    check("github blob -> raw",
          mrsa._raw_text_rewrite("https://github.com/o/r/blob/main/README.md")
          == "https://raw.githubusercontent.com/o/r/main/README.md")
    check("hf blob -> raw",
          mrsa._raw_text_rewrite("https://huggingface.co/ns/m/blob/main/x.json")
          == "https://huggingface.co/ns/m/raw/main/x.json")
    # D1.2 focus excerpt
    body = ("filler filler filler " * 500) + "KVCACHE magic benchmark 42 " * 200
    out = mrsa._focused_excerpt(body, "q8_0 KVCACHE quantization")
    check("excerpt keeps head+scored windows", "KVCACHE magic benchmark" in out and len(out) < len(body))
    check("short body passes through", mrsa._focused_excerpt("x" * 5000, "focus") == "x" * 5000)
    # D3.2 wikipedia operator skip
    check("operator query skipped", mrsa._query_is_operator_search("site:reddit.com LLM skepticism"))
    check("plain query not skipped", not mrsa._query_is_operator_search("sodium-ion battery commercialization"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Searchie offline regression eval")
    parser.add_argument("--capture", metavar="QUERY", help="freeze a real sweep payload as a fixture")
    parser.add_argument("--group-a", action="store_true", help="pure checks only (skip LLM)")
    parser.add_argument("--live", action="store_true", help="also run the live canary (burns quota)")
    args = parser.parse_args()

    if args.capture:
        asyncio.run(capture(args.capture))
        return

    print("Searchie offline eval")
    print("=" * 50)
    check_ticker_detection()
    check_json_extraction()
    check_citation_binding()
    check_scrape_classification()
    check_scrape_selection()
    check_recency()
    check_deep_layer()

    if not args.group_a:
        print()
        asyncio.run(check_compression_fixtures())

    if args.live:
        print()
        check_live_canary()

    failed = [r for r in RESULTS if not r[1]]
    print()
    print("=" * 50)
    print(f"{len(RESULTS) - len(failed)}/{len(RESULTS)} checks passed")
    if failed:
        for name, _, detail in failed:
            print(f"  FAIL: {name} — {detail}")
        sys.exit(1)
    print("EVAL PASS")


if __name__ == "__main__":
    main()
