from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from atlas.approval import ApprovalPolicy, parse_decisions
from atlas.messages import estimate_tokens, normalize_ai_message, reasoning_of, text_of


def test_text_and_reasoning_extraction() -> None:
    msg = AIMessage(
        content=[
            {"type": "thinking", "thinking": "Plan: look it up.", "signature": "s"},
            {"type": "text", "text": "Answer "},
            {"type": "tool_use", "id": "t1", "name": "calculator", "input": {}},
            {"type": "text", "text": "here."},
        ]
    )
    assert text_of(msg) == "Answer here."
    assert reasoning_of(msg) == "Plan: look it up."
    assert text_of(HumanMessage(content="plain")) == "plain"


def test_normalize_is_a_noop_without_fallback() -> None:
    msg = AIMessage(content=[{"type": "text", "text": "hi"}])
    assert normalize_ai_message(msg) is msg


def test_normalize_fallback_block_for_replay() -> None:
    msg = AIMessage(
        content=[
            {"type": "thinking", "thinking": "", "signature": "a"},
            {"type": "tool_use", "id": "t_old", "name": "calculator", "input": {"expression": "1"}},
            {"type": "text", "text": "partial "},
            {
                "type": "fallback",
                "from_": {"model": "claude-opus-5-5"},
                "to": {"model": "claude-opus-5"},
                "index": 3,
            },
            {"type": "thinking", "thinking": "", "signature": "b"},
            {"type": "tool_use", "id": "t_new", "name": "calculator", "input": {"expression": "2"}},
        ],
        tool_calls=[
            {"id": "t_old", "name": "calculator", "args": {"expression": "1"}},
            {"id": "t_new", "name": "calculator", "args": {"expression": "2"}},
        ],
    )
    out = normalize_ai_message(msg)
    types = [b["type"] for b in out.content]  # type: ignore[index]
    # Internal blocks before the boundary are dropped; text and everything after are kept.
    assert types == ["text", "fallback", "thinking", "tool_use"]
    fallback = out.content[1]
    assert fallback == {
        "type": "fallback",
        "from": {"model": "claude-opus-5-5"},
        "to": {"model": "claude-opus-5"},
    }  # type: ignore[comparison-overlap]
    assert [tc["id"] for tc in out.tool_calls] == ["t_new"]


def test_estimate_tokens_prefers_reported_usage() -> None:
    ai = AIMessage(
        content="ok",
        usage_metadata={"input_tokens": 5000, "output_tokens": 200, "total_tokens": 5200},
    )
    tail = ToolMessage(content="x" * 400, tool_call_id="t")
    assert estimate_tokens([HumanMessage(content="hi"), ai, tail]) == 5200 + 100
    assert estimate_tokens([HumanMessage(content="y" * 800)]) == 200  # heuristic: 4 chars/token


def test_policy_and_fail_closed_parsing() -> None:
    policy = ApprovalPolicy(["web_search"])
    calls = [
        {"id": "a", "name": "web_search", "args": {"query": "q"}},
        {"id": "b", "name": "calculator", "args": {"expression": "1"}},
        {"id": "c", "name": "web_search", "args": {"query": "z"}},
    ]
    pending = policy.pending(calls)  # type: ignore[arg-type]
    assert [p["id"] for p in pending] == ["a", "c"]

    decisions = parse_decisions({"a": {"action": "approve"}, "c": {"action": "launch"}}, pending)
    assert decisions["a"] == {"action": "approve"}
    assert decisions["c"]["action"] == "reject"  # malformed -> rejected
    assert parse_decisions(None, pending)["a"]["action"] == "reject"  # missing -> rejected
    as_list = parse_decisions(
        [{"tool_call_id": "a", "action": "edit", "args": {"query": "new"}}], pending
    )
    assert as_list["a"] == {"action": "edit", "args": {"query": "new"}}
