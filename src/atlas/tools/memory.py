"""Long-term memory tool: lets the agent remember facts about a user across conversations.

Short-term memory (the conversation itself) lives in the LangGraph checkpointer, keyed by
thread. Long-term memory lives in the LangGraph `Store`, keyed by *user*, so facts saved in
one thread are available in every future thread for that user.

Writing to memory stores personal data, so `save_memory` requires human approval by default.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Literal

from langchain_core.tools import BaseTool, StructuredTool
from langgraph.config import get_store
from langgraph.runtime import get_runtime
from langgraph.store.base import BaseStore
from pydantic import BaseModel, Field

from atlas.state import AgentContext

MemoryCategory = Literal["preference", "fact", "goal", "other"]


def memory_namespace(user_id: str) -> tuple[str, ...]:
    return ("memories", user_id)


class SaveMemoryInput(BaseModel):
    content: str = Field(
        description="One self-contained fact about the user, written in the third person, "
        "e.g. 'Prefers answers in bullet points' or 'Works in the Bengaluru office'.",
        min_length=3,
        max_length=500,
    )
    category: MemoryCategory = Field(default="fact")


async def _save_memory(content: str, category: MemoryCategory = "fact") -> str:
    store = get_store()
    user_id = get_runtime(AgentContext).context.user_id
    key = uuid.uuid4().hex
    await store.aput(
        memory_namespace(user_id),
        key,
        {"content": content, "category": category, "created_at": datetime.now(UTC).isoformat()},
    )
    return f"Saved to long-term memory (id={key}): {content}"


def build_memory_tool() -> BaseTool:
    return StructuredTool.from_function(
        coroutine=_save_memory,
        name="save_memory",
        description=(
            "Save a durable fact about the user (preferences, role, location, goals) so it is "
            "remembered in future conversations. Only save information the user stated "
            "about themselves that will still be useful later; never save secrets, "
            "passwords or one-off task details."
        ),
        args_schema=SaveMemoryInput,
    )


async def list_memories(store: BaseStore, user_id: str, limit: int = 50) -> list[dict[str, str]]:
    items = await store.asearch(memory_namespace(user_id), limit=limit)
    items.sort(key=lambda it: it.value.get("created_at", ""))
    return [{"id": it.key, **it.value} for it in items]


async def delete_memory(store: BaseStore, user_id: str, memory_id: str) -> bool:
    if await store.aget(memory_namespace(user_id), memory_id) is None:
        return False
    await store.adelete(memory_namespace(user_id), memory_id)
    return True
