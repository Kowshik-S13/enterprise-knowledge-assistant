"""Team mode: a supervisor routes work between specialists (scripted models, no network)."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any

from langchain_core.exceptions import OutputParserException
from langchain_core.messages import SystemMessage

from atlas.approval import DecisionIn
from atlas.config import Settings
from atlas.rag import HybridRetriever
from atlas.service import AgentService
from atlas.team import SUPERVISOR_PROMPT, Route
from tests.fakes import FakeSearchBackend, ScriptedChatModel, ai

USER = "alice"


class ScriptedRouter:
    """Stands in for the supervisor model: returns pre-written routing decisions."""

    def __init__(self, *routes: Route | Exception) -> None:
        self.routes = list(routes)
        self.calls: list[list[Any]] = []

    async def ainvoke(self, messages: list[Any], *args: Any, **kwargs: Any) -> Route:
        self.calls.append(messages)
        nxt = self.routes.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


TeamFactory = Callable[[ScriptedRouter], Any]


@asynccontextmanager
async def team(
    settings: Settings,
    model: ScriptedChatModel,
    retriever: HybridRetriever,
    router: ScriptedRouter,
) -> AsyncIterator[AgentService]:
    async with AgentService.create(
        settings,
        model=model,
        summarizer=ScriptedChatModel(),
        retriever=retriever,
        search_backend=FakeSearchBackend(),
        router=router,  # type: ignore[arg-type]
    ) as service:
        yield service


async def test_supervisor_routes_research_then_analysis_then_writer(
    settings: Settings, model: ScriptedChatModel, retriever: HybridRetriever
) -> None:
    model.script = [
        ai("", ("search_documents", {"query": "Q3 2026 FleetOS revenue total revenue"})),
        ai("Q3 FleetOS revenue was $10.8M of $53.1M total [financials-fy2026.md]."),
        ai("", ("calculator", {"expression": "10.8 / 53.1 * 100"})),
        ai("10.8 / 53.1 × 100 = 20.34%."),
        ai("FleetOS was **20.3%** of Q3 revenue ($10.8M of $53.1M) [financials-fy2026.md]."),
    ]
    router = ScriptedRouter(
        Route(next="researcher", task="Find Q3 FleetOS revenue and total revenue."),
        Route(next="analyst", task="Compute FleetOS's share of Q3 revenue."),
        Route(next="finish", reason="share computed"),
    )
    async with team(settings, model, retriever, router) as service:
        thread = await service.create_thread(USER)
        result = await service.run(thread, USER, "What share of Q3 revenue came from FleetOS?")
        view = await service.get_thread(thread, USER)

    assert result.status == "completed"
    assert result.reply and "20.3%" in result.reply
    # Tool calls from every specialist belong to the same user turn.
    assert [(c.name, c.status) for c in result.tool_calls] == [
        ("search_documents", "success"),
        ("calculator", "success"),
    ]
    handoffs = [m for m in view["messages"] if m["role"] == "handoff"]
    assert [h["to"] for h in handoffs] == ["researcher", "analyst", "writer"]
    assert view["title"] == "What share of Q3 revenue came from FleetOS?"

    # The supervisor gets its own prompt and a text transcript, not the raw history.
    assert len(router.calls) == 3
    assert router.calls[0][0] == SystemMessage(content=SUPERVISOR_PROMPT)
    assert "FleetOS" in str(router.calls[0][1].content)

    # Every specialist call shares one frozen system prompt (with the team section) and
    # extends the previous call: the history stays append-only.
    system_prompts = {str(call[0].content) for call in model.calls}
    assert len(system_prompts) == 1 and "# Team mode" in next(iter(system_prompts))
    for before, after in zip(model.calls, model.calls[1:], strict=False):
        assert after[: len(before)] == before


async def test_specialists_only_use_their_own_tools(
    settings: Settings, model: ScriptedChatModel, retriever: HybridRetriever
) -> None:
    model.script = [
        ai("", ("web_search", {"query": "AMR market size"})),  # analyst tries a researcher tool
        ai("I can't search the web; nothing to calculate."),
        ai("I couldn't find market data."),
    ]
    router = ScriptedRouter(
        Route(next="analyst", task="Compute the market growth."), Route(next="finish")
    )
    async with team(settings, model, retriever, router) as service:
        thread = await service.create_thread(USER)
        result = await service.run(thread, USER, "How fast is the AMR market growing?")

    # Rejected by role before any human approval was requested.
    assert result.status == "completed"
    [call] = result.tool_calls
    assert call.name == "web_search" and call.status == "error"
    assert "analyst may not use web_search" in (call.output_preview or "")


async def test_approval_still_pauses_inside_the_team(
    settings: Settings, model: ScriptedChatModel, retriever: HybridRetriever
) -> None:
    model.script = [
        ai("", ("web_search", {"query": "latest stable Python release"})),
        ai("The latest stable release is Python 3.14 [1](https://python.org)."),
        ai("The latest stable Python release is **3.14** [1](https://python.org)."),
    ]
    router = ScriptedRouter(
        Route(next="researcher", task="Find the latest Python release."), Route(next="finish")
    )
    async with team(settings, model, retriever, router) as service:
        thread = await service.create_thread(USER)
        paused = await service.run(thread, USER, "What's the latest Python release?")
        assert paused.status == "awaiting_approval"
        [pending] = paused.pending_approvals
        done = await service.resume(
            thread, USER, [DecisionIn(tool_call_id=pending["tool_call_id"], action="approve")]
        )
    assert done.status == "completed"
    assert done.reply and "3.14" in done.reply


async def test_stream_reports_handoffs(
    settings: Settings, model: ScriptedChatModel, retriever: HybridRetriever
) -> None:
    model.script = [ai("PTO is 20 days [employee-handbook.md]."), ai("You get **20 PTO days**.")]
    router = ScriptedRouter(
        Route(next="researcher", task="Look up PTO days."), Route(next="finish")
    )
    async with team(settings, model, retriever, router) as service:
        thread = await service.create_thread(USER)
        events = [e async for e in service.stream_run(thread, USER, "How many PTO days?")]
    handoffs = [e["data"]["to"] for e in events if e["event"] == "handoff"]
    assert handoffs == ["researcher", "writer"]
    assert events[-1]["event"] == "done"


async def test_unparseable_routing_decision_wraps_up(
    settings: Settings, model: ScriptedChatModel, retriever: HybridRetriever
) -> None:
    model.script = [ai("Finding one."), ai("Final answer.")]
    router = ScriptedRouter(
        Route(next="researcher", task="Look into it."),
        OutputParserException("not JSON"),  # the model returned something that isn't a Route
    )
    async with team(settings, model, retriever, router) as service:
        thread = await service.create_thread(USER)
        result = await service.run(thread, USER, "Tell me about the NR-200.")
    assert len(router.calls) == 2
    assert result.reply == "Final answer."  # the writer finished with what the team had


async def test_supervisor_decisions_are_bounded(
    settings: Settings, model: ScriptedChatModel, retriever: HybridRetriever
) -> None:
    settings.max_team_steps = 2
    model.script = [ai("Finding one."), ai("Finding two."), ai("Final answer.")]
    router = ScriptedRouter(
        Route(next="researcher", task="Look into it."),
        Route(next="researcher", task="Look deeper."),
    )
    async with team(settings, model, retriever, router) as service:
        thread = await service.create_thread(USER)
        result = await service.run(thread, USER, "Tell me about the NR-200.")
    assert len(router.calls) == 2  # the third decision is forced to "finish" without asking
    assert result.reply == "Final answer."


async def test_greeting_without_work_goes_to_the_researcher(
    settings: Settings, model: ScriptedChatModel, retriever: HybridRetriever
) -> None:
    model.script = [
        ai("Hello! I can answer questions about Northwind."),
        ai("Hello! How can I help?"),
    ]
    router = ScriptedRouter(Route(next="finish"), Route(next="finish"))
    async with team(settings, model, retriever, router) as service:
        thread = await service.create_thread(USER)
        result = await service.run(thread, USER, "hi")
        view = await service.get_thread(thread, USER)
    assert result.reply == "Hello! How can I help?"
    assert [m["to"] for m in view["messages"] if m["role"] == "handoff"] == ["researcher", "writer"]


def test_router_builds_structured_output_for_every_provider() -> None:
    from langchain_core.runnables import Runnable

    from atlas.team import build_router

    keys = {"gemini": "GOOGLE_API_KEY", "groq": "GROQ_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}
    for provider, key in keys.items():
        settings = Settings(_env_file=None, provider=provider, **{key: "test-key"})  # type: ignore[call-arg, arg-type]
        assert isinstance(build_router(settings), Runnable)
