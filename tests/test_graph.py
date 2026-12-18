"""End-to-end graph behaviour with a scripted model: tools, approval, memory, guards."""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from atlas.approval import DecisionIn
from atlas.config import Settings
from atlas.graph import REFUSAL_REPLY, STEP_LIMIT_REPLY
from atlas.rag import HybridRetriever
from atlas.service import (
    AgentService,
    ApprovalPendingError,
    InvalidDecisionsError,
    NoPendingApprovalError,
    ThreadNotFoundError,
)
from tests.fakes import FakeSearchBackend, ScriptedChatModel, ai

USER = "alice"


async def new_thread(service: AgentService, user: str = USER) -> str:
    return await service.create_thread(user)


def tool_messages(service_model: ScriptedChatModel) -> list[ToolMessage]:
    return [m for m in service_model.calls[-1] if isinstance(m, ToolMessage)]


async def test_plain_answer(service: AgentService, model: ScriptedChatModel) -> None:
    model.script = [ai("Hello! How can I help?")]
    thread = await new_thread(service)
    result = await service.run(thread, USER, "hi")
    assert result.status == "completed"
    assert result.reply == "Hello! How can I help?"
    assert result.reasoning == "Let me think."
    assert result.usage["input_tokens"] == 100
    # The system prompt is sent first and contains the frozen context.
    first_call = model.calls[0]
    assert isinstance(first_call[0], SystemMessage)
    assert "User id: alice" in str(first_call[0].content)
    # Automatic prompt caching is requested on every call.
    assert model.call_kwargs[0]["cache_control"] == {"type": "ephemeral"}


@pytest.mark.parametrize("provider", ["gemini", "groq"])
async def test_free_providers_get_no_claude_only_parameters(
    provider: str,
    settings: Settings,
    model: ScriptedChatModel,
    summarizer: ScriptedChatModel,
    retriever: HybridRetriever,
    search: FakeSearchBackend,
) -> None:
    settings.provider = provider  # type: ignore[assignment]
    model.script = [ai("Hello!")]
    async with AgentService.create(
        settings, model=model, summarizer=summarizer, retriever=retriever, search_backend=search
    ) as service:
        result = await service.run(await new_thread(service), USER, "hi")
    assert result.reply == "Hello!"
    assert "cache_control" not in model.call_kwargs[0]  # other providers would reject it


async def test_safety_stop_from_gemini_is_handled_as_a_refusal(
    service: AgentService, model: ScriptedChatModel
) -> None:
    model.script = [ai("", finish_reason="SAFETY")]
    result = await service.run(await new_thread(service), USER, "something unsafe")
    assert result.reply == REFUSAL_REPLY


async def test_auto_approved_tools_run_without_interrupt(
    service: AgentService, model: ScriptedChatModel
) -> None:
    model.script = [
        ai(
            "Checking the report and computing growth.",
            ("search_documents", {"query": "Q3 2026 revenue"}),
            ("calculator", {"expression": "(53.1 - 46.8) / 46.8 * 100"}),
        ),
        ai("Revenue grew 13.46% QoQ [financials-fy2026.md]."),
    ]
    thread = await new_thread(service)
    result = await service.run(thread, USER, "How much did revenue grow from Q2 to Q3?")

    assert result.status == "completed"
    assert result.reply and "13.46%" in result.reply
    assert [c.name for c in result.tool_calls] == ["search_documents", "calculator"]
    assert all(c.status == "success" for c in result.tool_calls)
    outputs = {m.name: str(m.content) for m in tool_messages(model)}
    assert "financials-fy2026.md" in outputs["search_documents"]
    assert outputs["calculator"].endswith("= 13.46153846")


async def test_web_search_requires_approval_then_runs(
    service: AgentService, model: ScriptedChatModel, search: FakeSearchBackend
) -> None:
    model.script = [ai("", ("web_search", {"query": "AMR market growth 2026"})), ai("Up 23%.")]
    thread = await new_thread(service)

    paused = await service.run(thread, USER, "How fast is the AMR market growing?")
    assert paused.status == "awaiting_approval"
    assert paused.reply is None
    [request] = paused.pending_approvals
    assert request["tool"] == "web_search"
    assert request["args"] == {"query": "AMR market growth 2026"}
    assert search.queries == []  # nothing ran yet

    done = await service.resume(
        thread, USER, [DecisionIn(tool_call_id=request["tool_call_id"], action="approve")]
    )
    assert done.status == "completed"
    assert done.reply == "Up 23%."
    assert search.queries == ["AMR market growth 2026"]

    thread_view = await service.get_thread(thread, USER)
    [entry] = thread_view["audit_log"]
    assert entry["action"] == "approve" and entry["reviewer"] == USER


async def test_rejected_call_is_reported_to_model_not_executed(
    service: AgentService, model: ScriptedChatModel, search: FakeSearchBackend
) -> None:
    model.script = [ai("", ("web_search", {"query": "competitor pricing"})), ai("Understood.")]
    thread = await new_thread(service)
    paused = await service.run(thread, USER, "Look up competitor pricing")
    tc_id = paused.pending_approvals[0]["tool_call_id"]

    done = await service.resume(
        thread, USER, [DecisionIn(tool_call_id=tc_id, action="reject", reason="not allowed")]
    )
    assert done.reply == "Understood."
    assert search.queries == []
    [tool_msg] = tool_messages(model)
    assert tool_msg.status == "error"
    assert "rejected" in str(tool_msg.content) and "not allowed" in str(tool_msg.content)


async def test_edited_call_runs_with_new_args_and_tells_the_model(
    service: AgentService, model: ScriptedChatModel, search: FakeSearchBackend
) -> None:
    model.script = [ai("", ("web_search", {"query": "northwind internal roadmap"})), ai("Done.")]
    thread = await new_thread(service)
    paused = await service.run(thread, USER, "search")
    tc_id = paused.pending_approvals[0]["tool_call_id"]

    await service.resume(
        thread,
        USER,
        [DecisionIn(tool_call_id=tc_id, action="edit", args={"query": "AMR industry trends"})],
    )
    assert search.queries == ["AMR industry trends"]
    [tool_msg] = tool_messages(model)
    assert "edited the arguments" in str(tool_msg.content)
    # History stays append-only: the original tool_use block is untouched.
    ai_msg = next(m for m in model.calls[-1] if isinstance(m, AIMessage) and m.tool_calls)
    assert ai_msg.tool_calls[0]["args"] == {"query": "northwind internal roadmap"}


async def test_cannot_send_message_while_approval_pending(
    service: AgentService, model: ScriptedChatModel
) -> None:
    model.script = [ai("", ("web_search", {"query": "x y"}))]
    thread = await new_thread(service)
    await service.run(thread, USER, "search something")
    with pytest.raises(ApprovalPendingError):
        await service.run(thread, USER, "another message")


async def test_resume_validates_decisions(service: AgentService, model: ScriptedChatModel) -> None:
    thread = await new_thread(service)
    with pytest.raises(NoPendingApprovalError):
        await service.resume(thread, USER, [DecisionIn(tool_call_id="x", action="approve")])

    model.script = [ai("", ("web_search", {"query": "x y"}))]
    await service.run(thread, USER, "search")
    with pytest.raises(InvalidDecisionsError):
        await service.resume(thread, USER, [DecisionIn(tool_call_id="wrong", action="approve")])


async def test_threads_are_private_to_their_owner(service: AgentService) -> None:
    thread = await new_thread(service, "alice")
    with pytest.raises(ThreadNotFoundError):
        await service.run(thread, "mallory", "hi")
    with pytest.raises(ThreadNotFoundError):
        await service.get_thread(thread, "mallory")
    assert [t["thread_id"] for t in await service.list_threads("alice")] == [thread]
    assert await service.list_threads("mallory") == []


async def test_long_term_memory_is_saved_and_used_in_new_threads(
    service: AgentService, model: ScriptedChatModel
) -> None:
    model.script = [
        ai("", ("save_memory", {"content": "Works in the Bengaluru office", "category": "fact"})),
        ai("Noted!"),
    ]
    first = await new_thread(service)
    paused = await service.run(first, USER, "FYI I work in the Bengaluru office")
    await service.resume(
        first,
        USER,
        [DecisionIn(tool_call_id=paused.pending_approvals[0]["tool_call_id"], action="approve")],
    )
    memories = await service.list_memories(USER)
    assert [m["content"] for m in memories] == ["Works in the Bengaluru office"]

    # A brand-new thread starts with the memory in its system prompt.
    model.script = [ai("You're in Bengaluru.")]
    second = await new_thread(service)
    await service.run(second, USER, "Which office am I in?")
    assert "Works in the Bengaluru office" in str(model.calls[-1][0].content)
    # ...but memories never leak across users.
    model.script = [ai("Hi Bob")]
    bob_thread = await new_thread(service, "bob")
    await service.run(bob_thread, "bob", "hi")
    assert "Bengaluru office" not in str(model.calls[-1][0].content)


async def test_history_is_append_only_across_turns(
    service: AgentService, model: ScriptedChatModel
) -> None:
    """Every model call must extend the previous call's input byte-for-byte.

    Claude binds thinking blocks to the exact conversation prefix; any rewrite of earlier
    turns (trimming, re-rendered system prompt, edited tool calls) would invalidate them.
    """
    model.script = [
        ai("", ("calculator", {"expression": "2 + 2"})),
        ai("4"),
        ai("", ("search_documents", {"query": "PTO carry over"})),
        ai("5 days."),
        ai("You're welcome."),
    ]
    thread = await new_thread(service)
    for question in ["what is 2+2", "how many PTO days carry over?", "thanks"]:
        await service.run(thread, USER, question)

    def key(m: object) -> tuple[str, str]:
        return (type(m).__name__, repr(getattr(m, "content", "")))

    for previous, current in zip(model.calls, model.calls[1:], strict=False):
        assert [key(m) for m in current[: len(previous)]] == [key(m) for m in previous]


async def test_refusal_closes_turn_gracefully(
    service: AgentService, model: ScriptedChatModel
) -> None:
    model.script = [AIMessage(content=[], response_metadata={"stop_reason": "refusal"})]
    thread = await new_thread(service)
    result = await service.run(thread, USER, "something disallowed")
    assert result.status == "completed"
    assert result.reply == REFUSAL_REPLY


async def test_runaway_tool_loop_is_stopped(
    service: AgentService, model: ScriptedChatModel
) -> None:
    # max_tool_rounds=3 in the test settings; the model never stops calling tools.
    model.script = [ai("", ("calculator", {"expression": f"{i} + 1"})) for i in range(10)]
    thread = await new_thread(service)
    result = await service.run(thread, USER, "loop forever")
    assert result.status == "completed"
    assert result.reply == STEP_LIMIT_REPLY
    # Every tool call got a result, so the thread is still valid for the next turn.
    state = (await service.graph.aget_state(service._config(thread))).values
    calls = {tc["id"] for m in state["messages"] if isinstance(m, AIMessage) for tc in m.tool_calls}
    results = {m.tool_call_id for m in state["messages"] if isinstance(m, ToolMessage)}
    assert calls == results
    model.script = [ai("Back to normal.")]
    assert (await service.run(thread, USER, "hello again")).reply == "Back to normal."


async def test_unknown_tool_and_bad_args_become_tool_errors(
    service: AgentService, model: ScriptedChatModel
) -> None:
    model.script = [
        ai("", ("delete_database", {}), ("search_documents", {"query": ""})),
        ai("Sorry."),
    ]
    thread = await new_thread(service)
    await service.run(thread, USER, "do it")
    msgs = {m.name: m for m in tool_messages(model)}
    assert msgs["delete_database"].status == "error"
    assert "unknown tool" in str(msgs["delete_database"].content)
    assert msgs["search_documents"].status == "error"  # min_length=2 validation


async def test_compaction_replaces_history_with_summary(
    settings, model: ScriptedChatModel, summarizer: ScriptedChatModel, retriever, search
) -> None:
    settings.compaction_threshold_tokens = 100  # each scripted call reports 120 tokens
    summarizer.script = [AIMessage(content="- User asked about PTO; answer: 20 days.")]
    model.script = [ai("20 days."), ai("Yes, 5 carry over.")]
    async with AgentService.create(
        settings, model=model, summarizer=summarizer, retriever=retriever, search_backend=search
    ) as svc:
        thread = await svc.create_thread(USER)
        await svc.run(thread, USER, "How many PTO days?")
        result = await svc.run(thread, USER, "Do they carry over?")
        assert result.reply == "Yes, 5 carry over."

        # The summariser saw the old transcript as plain text...
        assert "USER: How many PTO days?" in str(summarizer.calls[0][-1].content)
        # ...and the model's next call got only [summary, latest question], no old turns.
        last_input = model.calls[-1]
        humans = [m for m in last_input if isinstance(m, HumanMessage)]
        assert len(humans) == 2
        assert "summarised" in str(humans[0].content) and "20 days" in str(humans[0].content)
        assert humans[1].content == "Do they carry over?"
        assert not any(isinstance(m, AIMessage) for m in last_input)
        assert (await svc.get_thread(thread, USER))["compactions"] == 1
