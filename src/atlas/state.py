"""Graph state and per-run context."""

from __future__ import annotations

import operator
from dataclasses import dataclass
from typing import Annotated, Any, Literal, NotRequired, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


@dataclass(frozen=True)
class AgentContext:
    """Per-invocation context, passed with `graph.ainvoke(..., context=...)`.

    Not persisted in the checkpoint — it describes *who* is running this turn.
    """

    user_id: str = "anonymous"


ReviewAction = Literal["approve", "edit", "reject"]


class ReviewDecision(TypedDict):
    action: ReviewAction
    args: NotRequired[dict[str, Any]]  # replacement arguments when action == "edit"
    reason: NotRequired[str]  # shown to the model when action == "reject"


class AuditEntry(TypedDict):
    at: str
    tool_call_id: str
    tool: str
    requested_args: dict[str, Any]
    action: ReviewAction
    executed_args: dict[str, Any] | None
    reviewer: str
    reason: NotRequired[str]


class AgentState(TypedDict):
    # Conversation history. `add_messages` appends (and de-duplicates by id); we never
    # rewrite earlier turns — see atlas/messages.py for why.
    messages: Annotated[list[AnyMessage], add_messages]
    # System prompt, built once when the thread starts and frozen until the next compaction.
    system_prompt: NotRequired[str]
    # Human review decisions for the pending tool calls, keyed by tool_call_id.
    review: NotRequired[dict[str, ReviewDecision] | None]
    # Tool rounds used in the current user turn (runaway-loop guard).
    tool_rounds: NotRequired[int]
    # Append-only record of every human review decision on this thread.
    audit_log: Annotated[list[AuditEntry], operator.add]
    compactions: NotRequired[int]
    # Team mode only: the specialist currently working, and supervisor decisions this turn.
    active_agent: NotRequired[str | None]
    team_steps: NotRequired[int]
