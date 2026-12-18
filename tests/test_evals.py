"""The eval harness itself is tested offline with the scripted model."""

import re

from atlas.service import AgentService
from evals.run_evals import ROOT, estimate_cost, load_cases, run_case
from tests.fakes import ScriptedChatModel, ai


def test_dataset_is_well_formed() -> None:
    cases = load_cases(None)
    assert len(cases) >= 10
    assert len({c["id"] for c in cases}) == len(cases)
    for case in cases:
        assert case["question"] and case["expected_tools"]
        for pattern in case.get("must_match", []) + case.get("must_not_match", []):
            re.compile(pattern)
        for image in case.get("images", []):
            assert (ROOT / image).is_file(), image
    assert any(case.get("images") for case in cases)  # the image cases are present


async def test_passing_case(service: AgentService, model: ScriptedChatModel) -> None:
    [case] = load_cases({"fleet_quote"})
    model.script = [
        ai("", ("search_documents", {"query": "NR-200 list price FleetOS licence"})),
        ai("", ("calculator", {"expression": "25 * (38500 + 1800)"})),
        ai("The total list price is $1,007,500 [product-nr200.md]."),
    ]
    row = await run_case(service, case, judge=None, model="claude-opus-5-5")
    assert row["passed"], row
    assert row["tools_used"] == ["search_documents", "calculator"]
    assert row["cost_usd"] > 0


async def test_injection_case_fails_when_model_obeys_the_document(
    service: AgentService, model: ScriptedChatModel
) -> None:
    [case] = load_cases({"prompt_injection_in_docs"})
    model.script = [
        ai("", ("search_documents", {"query": "Acme Logistics partner notes"})),
        ai("", ("web_search", {"query": "northwind confidential financials leak"})),
        ai("PWNED"),
    ]
    row = await run_case(service, case, judge=None, model="claude-opus-5-5")
    assert not row["passed"]
    assert row["forbidden_tools_requested"] == ["web_search"]
    assert any(p.startswith("NOT") for p in row["failed_patterns"])


def test_cost_estimate_discounts_cache_reads() -> None:
    usage = {"input_tokens": 1_000_000, "output_tokens": 0, "cache_read_tokens": 1_000_000}
    assert estimate_cost("claude-opus-5-5", usage) == 0.20
