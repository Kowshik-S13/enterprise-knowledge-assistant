"""Application service: the one place that knows how to run, resume and inspect threads.

The FastAPI layer, the CLI and the eval harness all go through `AgentService`, so business
rules (thread ownership, one run per thread at a time, no new message while an approval is
pending) are enforced identically everywhere.
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal, cast

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage
from langchain_core.runnables import Runnable, RunnableConfig
from langgraph.store.base import BaseStore
from langgraph.types import Command, StreamMode

from atlas.approval import DecisionIn
from atlas.config import Settings
from atlas.graph import AtlasGraph, build_graph
from atlas.images import (
    MAX_IMAGES_PER_MESSAGE,
    VISION_PROVIDERS,
    ImageError,
    data_url,
    decode_image,
    image_block,
    image_blocks,
)
from atlas.llm import build_chat_model, build_summarizer_model
from atlas.messages import reasoning_of, text_of
from atlas.observability import get_logger
from atlas.persistence import open_persistence
from atlas.rag import HybridRetriever
from atlas.state import AgentContext
from atlas.team import build_router, handoff_role, is_handoff
from atlas.tools import build_tools
from atlas.tools.memory import delete_memory, list_memories
from atlas.tools.search import SearchBackend, make_search_backend

log = get_logger(__name__)

THREADS_NS = ("threads",)
STREAM_MODES: list[StreamMode] = ["messages", "updates"]


# ── Errors (mapped to HTTP status codes by the API layer) ────────────────────
class ServiceError(Exception):
    status_code = 400


class ThreadNotFoundError(ServiceError):
    status_code = 404


class ThreadBusyError(ServiceError):
    status_code = 409


class ApprovalPendingError(ServiceError):
    status_code = 409


class NoPendingApprovalError(ServiceError):
    status_code = 409


class InvalidRequestError(ServiceError):
    status_code = 422


class InvalidDecisionsError(InvalidRequestError):
    pass


# ── Results ──────────────────────────────────────────────────────────────────
@dataclass
class ToolCallView:
    id: str
    name: str
    args: dict[str, Any]
    status: str | None = None  # success | error | None (not executed yet)
    output_preview: str | None = None


@dataclass
class RunResult:
    thread_id: str
    status: Literal["completed", "awaiting_approval"]
    reply: str | None
    reasoning: str | None
    tool_calls: list[ToolCallView] = field(default_factory=list)
    pending_approvals: list[dict[str, Any]] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def render_message(m: AnyMessage) -> dict[str, Any]:
    if is_handoff(m):  # team mode: the supervisor's instruction to a specialist
        return {"role": "handoff", "to": handoff_role(m), "content": text_of(m)}
    if isinstance(m, HumanMessage):
        return {
            "role": "user",
            "content": text_of(m),
            "images": [data_url(b) for b in image_blocks(m)],
        }
    if isinstance(m, AIMessage):
        return {
            "role": "assistant",
            "content": text_of(m),
            "reasoning": reasoning_of(m) or None,
            "tool_calls": [
                {"id": tc["id"], "name": tc["name"], "args": tc["args"]} for tc in m.tool_calls
            ],
        }
    if isinstance(m, ToolMessage):
        return {
            "role": "tool",
            "tool_call_id": m.tool_call_id,
            "name": m.name,
            "status": m.status,
            "content": str(m.content)[:2_000],
        }
    return {"role": m.type, "content": text_of(m)}


def _current_turn(messages: Sequence[AnyMessage]) -> list[AnyMessage]:
    """Messages produced since the latest user message (supervisor handoffs excluded)."""
    for i in range(len(messages) - 1, -1, -1):
        if isinstance(messages[i], HumanMessage) and not is_handoff(messages[i]):
            return list(messages[i + 1 :])
    return list(messages)


class AgentService:
    def __init__(
        self,
        graph: AtlasGraph,
        store: BaseStore,
        settings: Settings,
        retriever: HybridRetriever,
    ) -> None:
        self.graph = graph
        self.store = store
        self.settings = settings
        self.retriever = retriever
        self._locks: dict[str, asyncio.Lock] = {}

    # ── construction ─────────────────────────────────────────────────────────
    @classmethod
    @asynccontextmanager
    async def create(
        cls,
        settings: Settings,
        *,
        model: BaseChatModel | None = None,
        summarizer: BaseChatModel | None = None,
        retriever: HybridRetriever | None = None,
        search_backend: SearchBackend | Literal["default"] | None = "default",
        router: Runnable[Any, Any] | None = None,
    ) -> AsyncIterator[AgentService]:
        """Build the service. Team mode (`ATLAS_AGENT_MODE=team`, or an explicit `router`)
        adds a supervisor that routes work between specialist agents."""
        if router is None and settings.agent_mode == "team":
            router = build_router(settings)
        retriever = retriever or HybridRetriever.from_directory(
            settings.docs_dir,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            dense=settings.dense_retrieval,
            embedding_model=settings.embedding_model,
            rerank=settings.rerank,
            rerank_model=settings.rerank_model,
        )
        backend = make_search_backend(settings) if search_backend == "default" else search_backend
        tools = build_tools(settings, retriever, backend)
        async with open_persistence(settings) as (checkpointer, store):
            graph = build_graph(
                settings=settings,
                model=model or build_chat_model(settings),
                summarizer=summarizer or build_summarizer_model(settings),
                tools=tools,
                checkpointer=checkpointer,
                store=store,
                router=router,
            )
            yield cls(graph, store, settings, retriever)

    # ── threads ──────────────────────────────────────────────────────────────
    async def create_thread(self, user_id: str, title: str | None = None) -> str:
        thread_id = uuid.uuid4().hex
        await self.store.aput(
            THREADS_NS,
            thread_id,
            {"owner": user_id, "title": title or "New conversation", "created_at": _now()},
        )
        return thread_id

    async def list_threads(self, user_id: str, limit: int = 50) -> list[dict[str, Any]]:
        items = await self.store.asearch(THREADS_NS, filter={"owner": user_id}, limit=limit)
        return sorted(
            ({"thread_id": it.key, **it.value} for it in items),
            key=lambda t: t["created_at"],
            reverse=True,
        )

    async def _authorize(self, thread_id: str, user_id: str) -> dict[str, Any]:
        item = await self.store.aget(THREADS_NS, thread_id)
        # Same 404 for "missing" and "someone else's" so thread ids can't be probed.
        if item is None or item.value.get("owner") != user_id:
            raise ThreadNotFoundError(f"thread {thread_id} not found")
        return item.value

    async def get_thread(self, thread_id: str, user_id: str) -> dict[str, Any]:
        meta = await self._authorize(thread_id, user_id)
        snapshot = await self.graph.aget_state(self._config(thread_id))
        values = snapshot.values or {}
        return {
            "thread_id": thread_id,
            **meta,
            "messages": [render_message(m) for m in values.get("messages", [])],
            "pending_approvals": self._pending(snapshot),
            "audit_log": values.get("audit_log", []),
            "compactions": values.get("compactions", 0),
        }

    async def delete_thread(self, thread_id: str, user_id: str) -> None:
        await self._authorize(thread_id, user_id)
        async with self._exclusive(thread_id):
            await self.graph.checkpointer.adelete_thread(thread_id)  # type: ignore[union-attr]
            await self.store.adelete(THREADS_NS, thread_id)

    # ── memories ─────────────────────────────────────────────────────────────
    async def list_memories(self, user_id: str) -> list[dict[str, str]]:
        return await list_memories(self.store, user_id)

    async def delete_memory(self, user_id: str, memory_id: str) -> bool:
        return await delete_memory(self.store, user_id, memory_id)

    # ── runs ─────────────────────────────────────────────────────────────────
    async def run(
        self, thread_id: str, user_id: str, message: str, images: Sequence[str] = ()
    ) -> RunResult:
        payload = await self._prepare_run(thread_id, user_id, message, images)
        async with self._exclusive(thread_id):
            await self._ensure_no_pending(thread_id)
            await self.graph.ainvoke(
                payload, self._config(thread_id), context=AgentContext(user_id)
            )
            return await self.result(thread_id)

    async def resume(
        self, thread_id: str, user_id: str, decisions: Sequence[DecisionIn]
    ) -> RunResult:
        await self._authorize(thread_id, user_id)
        async with self._exclusive(thread_id):
            command = await self._resume_command(thread_id, decisions)
            await self.graph.ainvoke(
                command, self._config(thread_id), context=AgentContext(user_id)
            )
            return await self.result(thread_id)

    async def stream_run(
        self, thread_id: str, user_id: str, message: str, images: Sequence[str] = ()
    ) -> AsyncIterator[dict[str, Any]]:
        payload = await self._prepare_run(thread_id, user_id, message, images)
        async with self._exclusive(thread_id):
            await self._ensure_no_pending(thread_id)
            async for event in self._stream(payload, thread_id, user_id):
                yield event

    async def stream_resume(
        self, thread_id: str, user_id: str, decisions: Sequence[DecisionIn]
    ) -> AsyncIterator[dict[str, Any]]:
        await self._authorize(thread_id, user_id)
        async with self._exclusive(thread_id):
            command = await self._resume_command(thread_id, decisions)
            async for event in self._stream(command, thread_id, user_id):
                yield event

    async def result(self, thread_id: str) -> RunResult:
        snapshot = await self.graph.aget_state(self._config(thread_id))
        messages: list[AnyMessage] = (snapshot.values or {}).get("messages", [])
        turn = _current_turn(messages)
        pending = self._pending(snapshot)

        results = {m.tool_call_id: m for m in turn if isinstance(m, ToolMessage)}
        calls: list[ToolCallView] = []
        usage = {"input_tokens": 0, "output_tokens": 0, "cache_read_tokens": 0}
        reasoning: list[str] = []
        for m in turn:
            if not isinstance(m, AIMessage):
                continue
            if r := reasoning_of(m):
                reasoning.append(r)
            u: dict[str, Any] = dict(m.usage_metadata or {})
            usage["input_tokens"] += u.get("input_tokens", 0)
            usage["output_tokens"] += u.get("output_tokens", 0)
            usage["cache_read_tokens"] += (u.get("input_token_details") or {}).get(
                "cache_read", 0
            ) or 0
            for tc in m.tool_calls:
                res = results.get(tc["id"] or "")
                calls.append(
                    ToolCallView(
                        id=tc["id"] or "",
                        name=tc["name"],
                        args=tc["args"],
                        status=res.status if res else None,
                        output_preview=str(res.content)[:500] if res else None,
                    )
                )

        last = messages[-1] if messages else None
        reply = text_of(last) if isinstance(last, AIMessage) and not pending else None
        return RunResult(
            thread_id=thread_id,
            status="awaiting_approval" if pending else "completed",
            reply=reply,
            reasoning="\n\n".join(reasoning) or None,
            tool_calls=calls,
            pending_approvals=pending,
            usage=usage,
        )

    # ── internals ────────────────────────────────────────────────────────────
    async def _prepare_run(
        self, thread_id: str, user_id: str, message: str, images: Sequence[str] = ()
    ) -> Any:
        message = message.strip()
        if not message:
            raise InvalidRequestError("message must not be empty")
        if len(message) > self.settings.max_message_chars:
            raise InvalidRequestError(
                f"message longer than {self.settings.max_message_chars} characters"
            )
        blocks = self._image_blocks(images)
        meta = await self._authorize(thread_id, user_id)
        if meta.get("title") == "New conversation":
            await self.store.aput(THREADS_NS, thread_id, {**meta, "title": message[:80]})
        content: str | list[str | dict[str, Any]] = (
            [{"type": "text", "text": message}, *blocks] if blocks else message
        )
        return {"messages": [HumanMessage(content=content, id=uuid.uuid4().hex)]}

    def _image_blocks(self, images: Sequence[str]) -> list[dict[str, Any]]:
        if not images:
            return []
        if self.settings.provider not in VISION_PROVIDERS:
            raise InvalidRequestError(
                f"images need a vision-capable provider (gemini or anthropic); "
                f"ATLAS_PROVIDER is {self.settings.provider}"
            )
        if len(images) > MAX_IMAGES_PER_MESSAGE:
            raise InvalidRequestError(f"at most {MAX_IMAGES_PER_MESSAGE} images per message")
        blocks = []
        for i, encoded in enumerate(images, start=1):
            try:
                blocks.append(image_block(*decode_image(encoded)))
            except ImageError as exc:
                raise InvalidRequestError(f"image {i}: {exc}") from exc
        return blocks

    async def _ensure_no_pending(self, thread_id: str) -> None:
        snapshot = await self.graph.aget_state(self._config(thread_id))
        if snapshot.interrupts:
            raise ApprovalPendingError(
                "this thread is waiting for a tool approval; approve or reject it first"
            )

    async def _resume_command(self, thread_id: str, decisions: Sequence[DecisionIn]) -> Command:
        snapshot = await self.graph.aget_state(self._config(thread_id))
        pending = self._pending(snapshot)
        if not pending:
            raise NoPendingApprovalError("there is no pending approval on this thread")
        expected = {p["tool_call_id"] for p in pending}
        given = {d.tool_call_id for d in decisions}
        if given != expected:
            raise InvalidDecisionsError(
                f"decisions must cover exactly the pending tool calls: {sorted(expected)}"
            )
        return Command(resume={d.tool_call_id: d.to_decision() for d in decisions})

    async def _stream(
        self, graph_input: Any, thread_id: str, user_id: str
    ) -> AsyncIterator[dict[str, Any]]:
        """Translate LangGraph stream parts into a small, stable client event protocol."""
        async for part in self.graph.astream(
            graph_input,
            self._config(thread_id),
            context=AgentContext(user_id),
            stream_mode=STREAM_MODES,
        ):
            mode, chunk = cast(tuple[str, Any], part)  # (mode, payload) with multiple modes
            if mode == "messages":
                message, metadata = chunk
                # Chunks when the model streams; a whole AIMessage when it doesn't.
                if metadata.get("langgraph_node") != "agent" or not isinstance(message, AIMessage):
                    continue
                for event in _chunk_events(message):
                    yield event
            elif mode == "updates":
                for node, update in chunk.items():
                    if node == "__interrupt__":
                        for intr in update:
                            yield {"event": "approval_required", "data": intr.value}
                    elif node == "supervisor" and update:
                        for m in update.get("messages", []):
                            if is_handoff(m):
                                yield {
                                    "event": "handoff",
                                    "data": {"to": handoff_role(m), "task": text_of(m)},
                                }
                    elif node == "agent" and update:
                        for m in update.get("messages", []):
                            for tc in getattr(m, "tool_calls", []):
                                yield {
                                    "event": "tool_call",
                                    "data": {
                                        "id": tc["id"],
                                        "name": tc["name"],
                                        "args": tc["args"],
                                    },
                                }
                    elif node == "tools" and update:
                        for m in update.get("messages", []):
                            yield {
                                "event": "tool_result",
                                "data": {
                                    "tool_call_id": m.tool_call_id,
                                    "name": m.name,
                                    "status": m.status,
                                    "preview": str(m.content)[:500],
                                },
                            }
        yield {"event": "done", "data": (await self.result(thread_id)).to_dict()}

    @staticmethod
    def _pending(snapshot: Any) -> list[dict[str, Any]]:
        pending: list[dict[str, Any]] = []
        for intr in getattr(snapshot, "interrupts", ()) or ():
            value = intr.value
            if isinstance(value, dict) and value.get("type") == "tool_approval":
                pending.extend(value.get("requests", []))
        return pending

    @staticmethod
    def _config(thread_id: str) -> RunnableConfig:
        return {"configurable": {"thread_id": thread_id}, "recursion_limit": 60}

    @asynccontextmanager
    async def _exclusive(self, thread_id: str) -> AsyncIterator[None]:
        """One run per thread at a time (per process). Multi-replica: use a Redis lock."""
        lock = self._locks.setdefault(thread_id, asyncio.Lock())
        if lock.locked():
            raise ThreadBusyError("another request is already running on this thread")
        try:
            async with lock:
                yield
        finally:
            if not lock.locked():
                self._locks.pop(thread_id, None)


def _chunk_events(chunk: AIMessage) -> list[dict[str, Any]]:
    content = chunk.content
    if isinstance(content, str):
        return [{"event": "token", "data": {"text": content}}] if content else []
    events: list[dict[str, Any]] = []
    for block in content:
        if not isinstance(block, dict):
            continue
        if block.get("type") == "text" and block.get("text"):
            events.append({"event": "token", "data": {"text": block["text"]}})
        elif block.get("type") == "thinking" and block.get("thinking"):
            events.append({"event": "reasoning", "data": {"text": block["thinking"]}})
    return events


def _now() -> str:
    return datetime.now(UTC).isoformat()
