"""Multi-agent "team" mode: a supervisor routes work between specialist agents.

Pattern: **supervisor + specialists** (also called orchestrator-workers).

* The **supervisor** never answers. It reads the conversation and returns a typed `Route`
  (structured output, validated by Pydantic): which specialist acts next and what exactly
  they should do, or "finish".
* The **researcher** finds facts (internal documents, the web, saving memories).
* The **analyst** does arithmetic with the calculator, using facts already found.
* The **writer** composes the final answer from the team's findings when the supervisor
  finishes. It has no tools.

Design choices worth knowing:

* **One shared conversation.** Specialists see each other's work; a handoff is an appended
  message, so history stays append-only (which Claude's preserved thinking requires).
* **One system prompt and one tool list for every specialist.** Changing either between calls
  would change the prompt prefix (breaking prompt caching and Claude's thinking replay).
  Each role's tool permissions are therefore enforced in code, in the tools node, rather than
  by binding different tools: least privilege without a prefix change.
* **Bounded.** A per-turn limit on supervisor decisions, plus the usual tool-step budget.
"""

from __future__ import annotations

from typing import Any, Literal

from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.runnables import Runnable
from pydantic import BaseModel, Field

from atlas.config import Settings
from atlas.llm import build_chat_model

Role = Literal["researcher", "analyst", "writer"]

# Least privilege: which tools each role may call (enforced in graph.tools_node).
ROLE_TOOLS: dict[str, frozenset[str]] = {
    "researcher": frozenset({"search_documents", "web_search", "save_memory"}),
    "analyst": frozenset({"calculator"}),
    "writer": frozenset(),
}

WRITER_TASK = (
    "Write the final answer to the user's latest question using the team's findings above. "
    "Lead with the answer, keep the citations, and don't call any tools."
)

SUPERVISOR_PROMPT = """\
You coordinate a small team that answers questions from employees of Northwind Robotics.

Team:
- researcher: finds facts. Tools: search_documents (internal documents), web_search (public
  web; a human must approve each search), save_memory (durable facts about the user).
- analyst: does arithmetic with the calculator, using numbers the researcher already found.

Read the conversation and choose the single next step:
- "researcher" when facts are still missing;
- "analyst" when the needed facts are known and a calculation is needed;
- "finish" when the specialists' messages contain everything needed to answer the user's
  latest question (a writer will then compose the final answer).

Give the chosen specialist one short, specific task. Don't answer the question yourself, and
don't send the same task twice."""

TEAM_SECTION = """
# Team mode
You work in a team. The latest "[Supervisor → role]" message tells you which role you are
playing and your task. Do only that task with that role's tools:
- researcher: search_documents, web_search, save_memory (report numbers, but leave any
  arithmetic to the analyst);
- analyst: calculator;
- writer: no tools; write the final answer from the findings above.
Report your findings briefly; the supervisor decides what happens next.
"""


class Route(BaseModel):
    """The supervisor's decision (returned as structured output)."""

    next: Literal["researcher", "analyst", "finish"] = Field(
        description="Who acts next, or 'finish' when the question can be answered."
    )
    task: str = Field(
        default="",
        description="One or two sentences telling the specialist exactly what to do.",
    )
    reason: str = Field(default="", description="Why this is the right next step.")


def handoff_message(role: str, task: str) -> HumanMessage:
    """The supervisor's instruction to a specialist, appended to the shared conversation."""
    return HumanMessage(
        content=f"[Supervisor → {role}] {task}",
        name="supervisor",
        additional_kwargs={"handoff": role},
    )


def is_handoff(message: BaseMessage) -> bool:
    return isinstance(message, HumanMessage) and bool(message.additional_kwargs.get("handoff"))


def handoff_role(message: BaseMessage) -> str | None:
    role = message.additional_kwargs.get("handoff") if is_handoff(message) else None
    return str(role) if role else None


def build_router(settings: Settings) -> Runnable[Any, Any]:
    """The supervisor model: the configured LLM constrained to return a `Route`."""
    if settings.provider == "anthropic":
        # Forced tool choice is rejected by current Claude models; JSON schema output works.
        model = build_chat_model(settings, effort="low", max_tokens=4_000, streaming=False)
        return model.with_structured_output(Route, method="json_schema")
    # Groq's open models follow tool-style structured output more reliably than JSON schema.
    method = "function_calling" if settings.provider == "groq" else "json_schema"
    # One complete JSON object is needed, so streaming adds nothing (and leaves streams open).
    model = build_chat_model(settings, streaming=False)
    return model.with_structured_output(Route, method=method)
