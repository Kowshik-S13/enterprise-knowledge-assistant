from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from atlas.config import Settings
from atlas.rag import HybridRetriever
from atlas.service import AgentService
from tests.fakes import FakeSearchBackend, ScriptedChatModel

DOCS = Path(__file__).resolve().parents[1] / "data" / "docs"


@pytest.fixture(scope="session")
def retriever() -> HybridRetriever:
    return HybridRetriever.from_directory(DOCS)


@pytest.fixture
def settings() -> Settings:
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        env="test",
        # The graph tests cover the Claude-specific behaviour (prompt caching, append-only
        # replay); provider differences are covered in test_config_and_llm.py and the wire tests.
        provider="anthropic",
        persistence="memory",
        docs_dir=DOCS,
        approval_tools=["web_search", "save_memory"],
        max_tool_rounds=3,
        compaction_threshold_tokens=1_000_000,
        api_keys=[],
    )


@pytest.fixture
def model() -> ScriptedChatModel:
    return ScriptedChatModel()


@pytest.fixture
def summarizer() -> ScriptedChatModel:
    return ScriptedChatModel()


@pytest.fixture
def search() -> FakeSearchBackend:
    return FakeSearchBackend()


@pytest.fixture
async def service(
    settings: Settings,
    model: ScriptedChatModel,
    summarizer: ScriptedChatModel,
    retriever: HybridRetriever,
    search: FakeSearchBackend,
) -> AsyncIterator[AgentService]:
    async with AgentService.create(
        settings, model=model, summarizer=summarizer, retriever=retriever, search_backend=search
    ) as svc:
        yield svc
