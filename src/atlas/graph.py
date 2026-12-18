"""The agent graph.

    START ─▶ prepare ─▶ agent ──(no tool calls)──────────────────────▶ END
                          │
                          ├──(needs approval)─▶ human_review ─▶ tools ─┐
                          ├──(auto-approved)────────────────────▶ tools ┤
                          └──(step budget blown)─▶ finalize ─▶ END     │
                          ▲                                            │
                          └────────────────────────────────────────────┘

* **prepare** — builds the frozen system prompt on a thread's first turn (with the user's
  long-term memories) and compacts the thread when it outgrows its token budget.
* **agent** — one LLM call with all tools bound.
* **human_review** — `interrupt()`s the graph. State is checkpointed, the process can even
  restart, and the run resumes when a reviewer approves / edits / rejects each call.
* **tools** — executes calls in parallel with timeouts and error capture; rejected or edited
  calls are reported to the model transparently.
* **finalize** — closes the turn cleanly if the model exceeds its tool-step budget.
"""

from __future__ import annotations

import asyncio
import json
import time
from datetime import UTC, datetime
from typing import Any, Literal

from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    ToolCall,
    ToolMessage,
)
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime
from langgraph.store.base import BaseStore
from langgraph.types import RetryPolicy, interrupt
from pydantic import ValidationError

from atlas.approval import ApprovalPolicy, approval_request, parse_decisions
from atlas.config import Settings
from atlas.llm import is_transient_llm_error
from atlas.messages import (
    estimate_tokens,
    is_refusal,
    normalize_ai_message,
    render_transcript,
    text_of,
)
from atlas.observability import (
    APPROVALS,
    COMPACTIONS,
    LLM_CALLS,
    LLM_TOKENS,
    TOOL_CALLS,
    TOOL_LATENCY,
    get_logger,
)
from atlas.prompts import COMPACTED_HISTORY_PREFIX, SUMMARIZER_PROMPT, render_system_prompt
from atlas.state import AgentContext, AgentState, AuditEntry, ReviewDecision
from atlas.team import (
    ROLE_TOOLS,
    SUPERVISOR_PROMPT,
    TEAM_SECTION,
    WRITER_TASK,
    Route,
    handoff_message,
    is_handoff,
)
from atlas.tools.memory import list_memories

log = get_logger(__name__)

AtlasGraph = CompiledStateGraph[AgentState, AgentContext, AgentState, AgentState]

REFUSAL_REPLY = (
    "I'm not able to help with that request. If you think this is a mistake, try rephrasing "
    "or contact the platform team."
)
STEP_LIMIT_REPLY = (
    "I stopped because this question needed more tool steps than I'm allowed in one turn. "
    "Here is what I can say so far — try narrowing the question or asking a follow-up."
)


def build_graph(
    *,
    settings: Settings,
    model: BaseChatModel,
    summarizer: BaseChatModel,
    tools: list[BaseTool],
    checkpointer: BaseCheckpointSaver | None = None,
    store: BaseStore | None = None,
    router: Runnable[Any, Any] | None = None,
) -> AtlasGraph:
    """Build the agent graph. Passing a `router` (the supervisor model) enables team mode."""
    team = router is not None
    policy = ApprovalPolicy(settings.approval_tools)
    tools_by_name = {t.name: t for t in tools}
    model_with_tools = model.bind_tools(tools)  # tool_choice stays "auto"
    # Claude: automatic prompt caching of the (append-only) prefix. Gemini caches implicitly;
    # the other providers would reject the unknown parameter.
    invoke_kwargs: dict[str, Any] = (
        {"cache_control": {"type": "ephemeral"}} if settings.provider == "anthropic" else {}
    )

    # ── prepare ──────────────────────────────────────────────────────────────
    async def build_system_prompt(user_id: str, runtime_store: BaseStore | None) -> str:
        memories: list[str] = []
        if runtime_store is not None:
            items = await list_memories(runtime_store, user_id)
            memories = [m["content"] for m in items[-settings.max_memories_in_prompt :]]
        prompt = render_system_prompt(user_id=user_id, memories=memories)
        return prompt + TEAM_SECTION if team else prompt

    def role_allows(state: AgentState, tool_name: str) -> bool:
        """Team mode: may the active specialist use this tool? (Always true otherwise.)"""
        role = state.get("active_agent") if team else None
        return role is None or tool_name in ROLE_TOOLS.get(role, frozenset())

    async def prepare(state: AgentState, runtime: Runtime[AgentContext]) -> dict[str, Any]:
        user_id = runtime.context.user_id if runtime.context else "anonymous"
        update: dict[str, Any] = {
            "tool_rounds": 0,
            "review": None,
            "active_agent": None,
            "team_steps": 0,
        }
        messages = state["messages"]

        if not state.get("system_prompt"):
            update["system_prompt"] = await build_system_prompt(user_id, runtime.store)
            return update

        history, latest = messages[:-1], messages[-1]
        if (
            isinstance(latest, HumanMessage)
            and len(history) >= 2
            and estimate_tokens(history) > settings.compaction_threshold_tokens
        ):
            # "Simple compaction": replace the whole history with one summary and replay
            # nothing else. Trimming or summarising only *part* of the history would edit
            # earlier turns, which invalidates the model's preserved thinking blocks.
            try:
                summary = await summarizer.ainvoke(
                    [
                        SystemMessage(content=SUMMARIZER_PROMPT),
                        HumanMessage(content=render_transcript(history)),
                    ]
                )
                summary_text = text_of(summary)
                if not summary_text:
                    raise ValueError("empty summary")
            except Exception as exc:  # compaction is best-effort; never fail the turn
                log.warning("compaction_failed", error=str(exc))
                return update
            COMPACTIONS.inc()
            log.info("conversation_compacted", messages_before=len(messages))
            update["messages"] = [
                RemoveMessage(id=REMOVE_ALL_MESSAGES),
                HumanMessage(content=COMPACTED_HISTORY_PREFIX + summary_text),
                latest,
            ]
            # A fresh context window: safe to rebuild the prompt with up-to-date memories.
            update["system_prompt"] = await build_system_prompt(user_id, runtime.store)
            update["compactions"] = state.get("compactions", 0) + 1
        return update

    # ── agent ────────────────────────────────────────────────────────────────
    async def agent(state: AgentState) -> dict[str, Any]:
        system = SystemMessage(
            content=state.get("system_prompt") or render_system_prompt("anonymous", [])
        )
        response = await model_with_tools.ainvoke([system, *state["messages"]], **invoke_kwargs)
        assert isinstance(response, AIMessage)
        response = normalize_ai_message(response)
        _record_llm_metrics(response)

        if is_refusal(response):
            details = response.response_metadata.get("stop_details") or {}
            log.warning("model_refusal", category=details.get("category"))
            # Don't store a declined (possibly partial) turn; close the turn politely.
            return {
                "messages": [AIMessage(content=REFUSAL_REPLY, response_metadata={"refusal": True})]
            }
        return {"messages": [response]}

    def route_after_agent(state: AgentState) -> str:
        last = state["messages"][-1]
        if not isinstance(last, AIMessage) or not (last.tool_calls or last.invalid_tool_calls):
            # Team mode: a specialist finished its task; the supervisor decides what's next.
            # The writer's message is the final answer, and a refusal ends the turn.
            refused = isinstance(last, AIMessage) and last.response_metadata.get("refusal")
            if team and not refused and state.get("active_agent") != "writer":
                return "supervisor"
            return END
        if state.get("tool_rounds", 0) > settings.max_tool_rounds:
            return "finalize"
        if policy.pending([tc for tc in last.tool_calls if role_allows(state, tc["name"])]):
            return "human_review"
        return "tools"

    # ── supervisor (team mode) ───────────────────────────────────────────────
    async def supervisor(state: AgentState) -> dict[str, Any]:
        assert router is not None
        steps = state.get("team_steps", 0)
        messages = state["messages"]
        turn = _turn_messages(messages)
        worked = any(isinstance(m, AIMessage) and text_of(m) for m in turn)

        route: Route
        if steps >= settings.max_team_steps:
            route = Route(next="finish", reason="supervisor step limit reached")
        else:
            try:
                decided = await router.ainvoke(
                    [
                        SystemMessage(content=SUPERVISOR_PROMPT),
                        HumanMessage(content=render_transcript(messages[-40:])),
                    ]
                )
                route = decided if isinstance(decided, Route) else Route.model_validate(decided)
            except (OutputParserException, ValidationError) as exc:
                # A malformed decision shouldn't fail the turn: wrap up with what we have.
                log.warning("supervisor_unparseable_route", error=str(exc)[:300])
                route = Route(next="finish", reason="unparseable routing decision")

        if route.next == "finish":
            # Nothing to finish yet (e.g. "hi"): let the researcher reply directly.
            role, task = (
                ("writer", WRITER_TASK)
                if worked
                else ("researcher", "Reply to the user's latest message directly.")
            )
        else:
            role, task = route.next, route.task or "Do the next step of the user's request."
        log.info("team_handoff", to=role, step=steps + 1, reason=route.reason[:200])
        return {
            "messages": [handoff_message(role, task)],
            "active_agent": role,
            "team_steps": steps + 1,
        }

    # ── human_review ─────────────────────────────────────────────────────────
    def human_review(state: AgentState, runtime: Runtime[AgentContext]) -> dict[str, Any]:
        last = state["messages"][-1]
        assert isinstance(last, AIMessage)
        pending = policy.pending([tc for tc in last.tool_calls if role_allows(state, tc["name"])])
        # Pauses the run here. The client receives the payload; the value passed to
        # Command(resume=...) is returned by interrupt() when the run continues.
        resume_value = interrupt(approval_request(pending))
        decisions = parse_decisions(resume_value, pending)

        reviewer = runtime.context.user_id if runtime.context else "anonymous"
        now = datetime.now(UTC).isoformat()
        audit: list[AuditEntry] = []
        for tc in pending:
            d = decisions[tc["id"] or ""]
            APPROVALS.labels(tool=tc["name"], action=d["action"]).inc()
            entry: AuditEntry = {
                "at": now,
                "tool_call_id": tc["id"] or "",
                "tool": tc["name"],
                "requested_args": tc["args"],
                "action": d["action"],
                "executed_args": None if d["action"] == "reject" else d.get("args", tc["args"]),
                "reviewer": reviewer,
            }
            if d.get("reason"):
                entry["reason"] = d["reason"]
            audit.append(entry)
        log.info("human_review", decisions={k: v["action"] for k, v in decisions.items()})
        return {"review": decisions, "audit_log": audit}

    # ── tools ────────────────────────────────────────────────────────────────
    async def run_tool(
        tc: ToolCall, decision: ReviewDecision | None, over_budget: bool, role: str | None
    ) -> ToolMessage:
        name, tc_id = tc["name"], tc["id"] or ""

        def reply(content: str, status: Literal["success", "error"] = "error") -> ToolMessage:
            TOOL_CALLS.labels(tool=name, status=status).inc()
            return ToolMessage(
                content=content[: settings.max_tool_output_chars],
                tool_call_id=tc_id,
                name=name,
                status=status,
            )

        if over_budget:
            return reply(
                "Error: the tool-step budget for this turn is used up. Answer now with the "
                "information you already have."
            )
        tool = tools_by_name.get(name)
        if tool is None:
            return reply(f"Error: unknown tool {name!r}. Available: {sorted(tools_by_name)}")
        if role is not None and name not in ROLE_TOOLS.get(role, frozenset()):
            allowed = ", ".join(sorted(ROLE_TOOLS.get(role, frozenset()))) or "none"
            return reply(
                f"Error: the {role} may not use {name} (allowed: {allowed}). Finish your task "
                "with your own tools; the supervisor can give that work to another specialist."
            )

        args = tc["args"]
        note = ""
        if policy.requires_approval(name):
            decision = decision or {"action": "reject", "reason": "No decision recorded."}
            if decision["action"] == "reject":
                reason = decision.get("reason") or "no reason given"
                return reply(
                    f"The human reviewer rejected this tool call (reason: {reason}). "
                    "Do not retry it; continue without it."
                )
            if decision["action"] == "edit":
                args = decision.get("args") or args
                note = (
                    "[A human reviewer edited the arguments before execution. Executed with: "
                    f"{json.dumps(args, ensure_ascii=False)}]\n"
                )

        start = time.perf_counter()
        try:
            result = await asyncio.wait_for(tool.ainvoke(args), timeout=settings.tool_timeout_s)
        except TimeoutError:
            return reply(f"Error: {name} timed out after {settings.tool_timeout_s:.0f}s.")
        except Exception as exc:  # tool errors go back to the model, not up the stack
            log.warning("tool_error", tool=name, error=str(exc))
            return reply(f"Error: {name} failed: {type(exc).__name__}: {exc}"[:2_000])
        finally:
            TOOL_LATENCY.labels(tool=name).observe(time.perf_counter() - start)
        return reply(note + str(result), status="success")

    async def tools_node(state: AgentState) -> dict[str, Any]:
        last = state["messages"][-1]
        assert isinstance(last, AIMessage)
        decisions = state.get("review") or {}
        rounds = state.get("tool_rounds", 0) + 1
        over_budget = rounds > settings.max_tool_rounds

        role = state.get("active_agent") if team else None
        results = await asyncio.gather(
            *(
                run_tool(tc, decisions.get(tc["id"] or ""), over_budget, role)
                for tc in last.tool_calls
            )
        )
        # Every tool_use block needs a tool_result, including ones whose JSON didn't parse.
        invalid = [
            ToolMessage(
                content=f"Error: could not parse the arguments for {itc.get('name')}: "
                f"{itc.get('error')}",
                tool_call_id=itc["id"],
                name=itc.get("name") or "unknown",
                status="error",
            )
            for itc in last.invalid_tool_calls
            if itc.get("id")
        ]
        return {"messages": [*results, *invalid], "review": None, "tool_rounds": rounds}

    # ── finalize ─────────────────────────────────────────────────────────────
    def finalize(state: AgentState) -> dict[str, Any]:
        last = state["messages"][-1]
        assert isinstance(last, AIMessage)
        closing: list[Any] = [
            ToolMessage(
                content="Error: tool-step budget exhausted; call not executed.",
                tool_call_id=tc["id"] or "",
                name=tc["name"],
                status="error",
            )
            for tc in [*last.tool_calls, *last.invalid_tool_calls]
            if tc.get("id")
        ]
        log.warning("tool_step_budget_exhausted", rounds=state.get("tool_rounds"))
        return {"messages": [*closing, AIMessage(content=STEP_LIMIT_REPLY)]}

    # ── wiring ───────────────────────────────────────────────────────────────
    graph = StateGraph(AgentState, context_schema=AgentContext)
    graph.add_node("prepare", prepare)
    graph.add_node(
        "agent",
        agent,
        retry_policy=RetryPolicy(
            max_attempts=2, initial_interval=2.0, retry_on=is_transient_llm_error
        ),
    )
    graph.add_node("human_review", human_review)
    graph.add_node("tools", tools_node)
    graph.add_node("finalize", finalize)
    if team:
        graph.add_node(
            "supervisor",
            supervisor,
            retry_policy=RetryPolicy(
                max_attempts=2, initial_interval=2.0, retry_on=is_transient_llm_error
            ),
        )

    graph.add_edge(START, "prepare")
    graph.add_edge("prepare", "supervisor" if team else "agent")
    if team:
        graph.add_edge("supervisor", "agent")
    graph.add_conditional_edges(
        "agent",
        route_after_agent,
        ["human_review", "tools", "finalize", END, *(["supervisor"] if team else [])],
    )
    graph.add_edge("human_review", "tools")
    graph.add_edge("tools", "agent")
    graph.add_edge("finalize", END)
    return graph.compile(checkpointer=checkpointer, store=store, name="atlas")


def _turn_messages(messages: list[Any]) -> list[Any]:
    """Messages since the user's latest message (supervisor handoffs don't count)."""
    for i in range(len(messages) - 1, -1, -1):
        if isinstance(messages[i], HumanMessage) and not is_handoff(messages[i]):
            return list(messages[i + 1 :])
    return list(messages)


def _record_llm_metrics(message: AIMessage) -> None:
    model = str(
        message.response_metadata.get("model_name")
        or message.response_metadata.get("model")
        or "unknown"
    )
    LLM_CALLS.labels(
        model=model, stop_reason=str(message.response_metadata.get("stop_reason"))
    ).inc()
    usage: dict[str, Any] = dict(message.usage_metadata or {})
    LLM_TOKENS.labels(model=model, kind="input").inc(usage.get("input_tokens", 0))
    LLM_TOKENS.labels(model=model, kind="output").inc(usage.get("output_tokens", 0))
    cache_read = (usage.get("input_token_details") or {}).get("cache_read", 0)
    LLM_TOKENS.labels(model=model, kind="cache_read").inc(cache_read or 0)
