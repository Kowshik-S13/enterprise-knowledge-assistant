"""Human-in-the-loop approval policy.

Risk-tiered: read-only, internal tools (calculator, document search) run automatically;
tools that send data to third parties (web search) or write persistent state (memory) pause
the graph until a human approves, edits or rejects the call.

The policy **fails closed**: a pending call with no valid decision is treated as rejected.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from langchain_core.messages import ToolCall
from pydantic import BaseModel, Field, model_validator

from atlas.state import ReviewAction, ReviewDecision

RISK_NOTES: dict[str, str] = {
    "web_search": "Sends the query to an external search provider.",
    "save_memory": "Stores personal information about the user permanently.",
}


class ApprovalPolicy:
    def __init__(self, tools_requiring_approval: Iterable[str]) -> None:
        self.tools = frozenset(tools_requiring_approval)

    def requires_approval(self, tool_name: str) -> bool:
        return tool_name in self.tools

    def pending(self, tool_calls: Iterable[ToolCall]) -> list[ToolCall]:
        return [tc for tc in tool_calls if self.requires_approval(tc["name"])]


def approval_request(tool_calls: list[ToolCall]) -> dict[str, Any]:
    """Payload surfaced to the client through `interrupt()`."""
    return {
        "type": "tool_approval",
        "requests": [
            {
                "tool_call_id": tc["id"],
                "tool": tc["name"],
                "args": tc["args"],
                "risk": RISK_NOTES.get(tc["name"], "Requires human approval."),
            }
            for tc in tool_calls
        ],
    }


class DecisionIn(BaseModel):
    """A reviewer's decision on one tool call (validated at the API boundary)."""

    tool_call_id: str
    action: ReviewAction
    args: dict[str, Any] | None = Field(default=None, description="Required when action=edit")
    reason: str | None = Field(default=None, max_length=1000)

    @model_validator(mode="after")
    def _edit_needs_args(self) -> DecisionIn:
        if self.action == "edit" and not self.args:
            raise ValueError("action 'edit' requires 'args'")
        return self

    def to_decision(self) -> ReviewDecision:
        decision: ReviewDecision = {"action": self.action}
        if self.args is not None:
            decision["args"] = self.args
        if self.reason:
            decision["reason"] = self.reason
        return decision


def parse_decisions(resume_value: Any, pending: list[ToolCall]) -> dict[str, ReviewDecision]:
    """Turn whatever the client resumed with into one decision per pending call.

    Accepts {tool_call_id: decision} or a list of decisions. Anything missing or malformed
    becomes a rejection (fail closed).
    """
    raw: Mapping[str, Any] = {}
    if isinstance(resume_value, Mapping):
        raw = resume_value
    elif isinstance(resume_value, list):
        raw = {str(d.get("tool_call_id")): d for d in resume_value if isinstance(d, Mapping)}

    decisions: dict[str, ReviewDecision] = {}
    for tc in pending:
        tc_id = tc["id"] or ""
        candidate = raw.get(tc_id)
        try:
            decisions[tc_id] = DecisionIn.model_validate(
                {**(candidate or {}), "tool_call_id": tc_id}
            ).to_decision()
        except Exception:
            decisions[tc_id] = {"action": "reject", "reason": "No valid decision was provided."}
    return decisions
