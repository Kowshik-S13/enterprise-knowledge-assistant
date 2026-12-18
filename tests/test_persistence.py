"""Durability: a run paused for approval survives a full service restart.

Runs against SQLite always, and against Postgres when ATLAS_TEST_POSTGRES_URL is set
(CI starts a Postgres service container for this).
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from pydantic import SecretStr

from atlas.approval import DecisionIn
from atlas.config import Settings
from atlas.rag import HybridRetriever
from atlas.service import AgentService
from tests.fakes import FakeSearchBackend, ScriptedChatModel, ai

PG_URL = os.getenv("ATLAS_TEST_POSTGRES_URL")
BACKENDS = [
    "sqlite",
    pytest.param("postgres", marks=pytest.mark.skipif(not PG_URL, reason="no PG")),
]


@pytest.mark.parametrize("backend", BACKENDS)
async def test_pending_approval_survives_restart(
    backend: str, tmp_path: Path, settings: Settings, retriever: HybridRetriever
) -> None:
    settings.persistence = backend  # type: ignore[assignment]
    settings.sqlite_path = tmp_path / "atlas.db"
    if backend == "postgres":
        settings.postgres_url = SecretStr(PG_URL or "")

    search = FakeSearchBackend()
    model = ScriptedChatModel(
        script=[ai("", ("web_search", {"query": "AMR market"})), ai("It grew 23%.")]
    )

    def open_service() -> object:
        return AgentService.create(
            settings,
            model=model,
            summarizer=ScriptedChatModel(),
            retriever=retriever,
            search_backend=search,
        )

    # Process 1: run until the graph pauses for human approval, then shut down.
    async with open_service() as svc:  # type: ignore[attr-defined]
        thread = await svc.create_thread("alice")
        paused = await svc.run(thread, "alice", "How fast is the AMR market growing?")
        assert paused.status == "awaiting_approval"
        tc_id = paused.pending_approvals[0]["tool_call_id"]

    # Process 2: a fresh service on the same database resumes exactly where it stopped.
    async with open_service() as svc:  # type: ignore[attr-defined]
        view = await svc.get_thread(thread, "alice")
        assert view["pending_approvals"][0]["tool_call_id"] == tc_id
        done = await svc.resume(thread, "alice", [DecisionIn(tool_call_id=tc_id, action="approve")])
        assert done.reply == "It grew 23%."
        assert search.queries == ["AMR market"]
        if backend == "postgres":
            await svc.delete_thread(thread, "alice")
