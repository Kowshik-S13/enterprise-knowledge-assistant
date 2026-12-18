"""Deterministic test doubles: a scripted chat model and a fake search backend."""

from __future__ import annotations

import uuid
from collections.abc import Callable, Sequence
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import ConfigDict, Field

from atlas.tools.search import SearchResult

Script = AIMessage | Callable[[list[BaseMessage]], AIMessage]


class ScriptedChatModel(BaseChatModel):
    """Returns pre-scripted responses in order and records every input it receives."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    script: list[Script] = Field(default_factory=list)
    calls: list[list[BaseMessage]] = Field(default_factory=list)
    call_kwargs: list[dict[str, Any]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> ScriptedChatModel:  # type: ignore[override]
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.calls.append(list(messages))
        self.call_kwargs.append(kwargs)
        if not self.script:
            raise AssertionError("ScriptedChatModel ran out of scripted responses")
        item = self.script.pop(0)
        message = item(messages) if callable(item) else item
        message = message.model_copy(update={"id": f"run-{uuid.uuid4().hex}"})
        if message.usage_metadata is None:
            message.usage_metadata = {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120}
        return ChatResult(generations=[ChatGeneration(message=message)])


def ai(text: str = "", *tool_calls: tuple[str, dict[str, Any]], **meta: Any) -> AIMessage:
    """Build an AIMessage that looks like a Claude response (thinking + text + tool_use)."""
    content: list[Any] = [{"type": "thinking", "thinking": "Let me think.", "signature": "sig"}]
    if text:
        content.append({"type": "text", "text": text})
    calls = []
    for name, args in tool_calls:
        tc_id = f"toolu_{uuid.uuid4().hex[:12]}"
        content.append({"type": "tool_use", "id": tc_id, "name": name, "input": args})
        calls.append({"id": tc_id, "name": name, "args": args, "type": "tool_call"})
    return AIMessage(content=content, tool_calls=calls, response_metadata=meta)


class FakeSearchBackend:
    name = "fake"

    def __init__(self) -> None:
        self.queries: list[str] = []

    async def search(self, query: str, max_results: int) -> list[SearchResult]:
        self.queries.append(query)
        return [
            SearchResult(
                title="Warehouse robotics market report",
                url="https://example.com/amr-market",
                snippet="The AMR market grew 23% in 2026.",
            )
        ]
