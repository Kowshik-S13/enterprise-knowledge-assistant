"""HTTP API tests: auth, the approval flow over HTTP, SSE streaming, errors, ops endpoints."""

from __future__ import annotations

import json
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from atlas.api.app import create_app
from atlas.config import Settings
from atlas.rag import HybridRetriever
from atlas.service import AgentService
from tests.fakes import FakeSearchBackend, ScriptedChatModel, ai

KEY = "test-secret-key"


@pytest.fixture
def api_settings(settings: Settings) -> Settings:
    settings.api_keys = [KEY]
    settings.rate_limit_per_minute = 1000
    return settings


@pytest.fixture
def client(
    api_settings: Settings,
    model: ScriptedChatModel,
    summarizer: ScriptedChatModel,
    retriever: HybridRetriever,
    search: FakeSearchBackend,
) -> Iterator[TestClient]:
    def factory(s: Settings):  # type: ignore[no-untyped-def]
        return AgentService.create(
            s, model=model, summarizer=summarizer, retriever=retriever, search_backend=search
        )

    with TestClient(create_app(api_settings, factory)) as c:
        c.headers.update({"X-API-Key": KEY, "X-User-Id": "alice"})
        yield c


def new_thread(client: TestClient) -> str:
    resp = client.post("/v1/threads")
    assert resp.status_code == 201
    return resp.json()["thread_id"]


def test_health_and_readiness(client: TestClient) -> None:
    assert client.get("/healthz").json()["status"] == "ok"
    ready = client.get("/readyz")
    assert ready.status_code == 200 and ready.json()["ready"] is True


def test_auth_is_required(client: TestClient) -> None:
    assert client.post("/v1/threads", headers={"X-API-Key": "wrong"}).status_code == 401
    del client.headers["X-API-Key"]
    resp = client.get("/v1/threads")
    assert resp.status_code == 401
    assert resp.json()["error"]["code"] == "http_401"


def test_rejects_malformed_user_id(client: TestClient) -> None:
    assert client.get("/v1/threads", headers={"X-User-Id": "../../etc"}).status_code == 400


def test_full_approval_flow_over_http(
    client: TestClient, model: ScriptedChatModel, search: FakeSearchBackend
) -> None:
    model.script = [ai("", ("web_search", {"query": "AMR market 2026"})), ai("It grew 23%.")]
    thread = new_thread(client)

    paused = client.post(f"/v1/threads/{thread}/messages", json={"message": "AMR market?"})
    assert paused.status_code == 200, paused.text
    body = paused.json()
    assert body["status"] == "awaiting_approval"
    tc_id = body["pending_approvals"][0]["tool_call_id"]

    # Sending a new message while an approval is pending is a conflict.
    conflict = client.post(f"/v1/threads/{thread}/messages", json={"message": "hello?"})
    assert conflict.status_code == 409
    assert conflict.json()["error"]["code"] == "approvalpending"

    done = client.post(
        f"/v1/threads/{thread}/approvals",
        json={"decisions": [{"tool_call_id": tc_id, "action": "approve"}]},
    )
    assert done.status_code == 200
    assert done.json()["reply"] == "It grew 23%."
    assert search.queries == ["AMR market 2026"]

    detail = client.get(f"/v1/threads/{thread}").json()
    assert [m["role"] for m in detail["messages"]] == ["user", "assistant", "tool", "assistant"]
    assert detail["audit_log"][0]["action"] == "approve"
    assert detail["title"] == "AMR market?"


def test_edit_without_args_is_a_validation_error(client: TestClient) -> None:
    thread = new_thread(client)
    resp = client.post(
        f"/v1/threads/{thread}/approvals",
        json={"decisions": [{"tool_call_id": "x", "action": "edit"}]},
    )
    assert resp.status_code == 422


def test_threads_are_isolated_between_users(client: TestClient) -> None:
    thread = new_thread(client)
    other = {"X-User-Id": "mallory"}
    assert client.get(f"/v1/threads/{thread}", headers=other).status_code == 404
    assert (
        client.post(
            f"/v1/threads/{thread}/messages", json={"message": "hi"}, headers=other
        ).status_code
        == 404
    )
    assert client.delete(f"/v1/threads/{thread}", headers=other).status_code == 404
    assert client.delete(f"/v1/threads/{thread}").status_code == 204
    assert client.get(f"/v1/threads/{thread}").status_code == 404


def _sse_events(text: str) -> list[tuple[str, dict]]:
    events, current = [], None
    for line in text.splitlines():
        if line.startswith("event:"):
            current = line.split(":", 1)[1].strip()
        elif line.startswith("data:") and current:
            events.append((current, json.loads(line.split(":", 1)[1].strip())))
            current = None
    return events


def test_streaming_emits_tool_and_approval_events(
    client: TestClient, model: ScriptedChatModel
) -> None:
    model.script = [
        ai("Let me compute that.", ("calculator", {"expression": "6 * 7"})),
        ai("", ("web_search", {"query": "meaning of 42"})),
        ai("The answer is 42."),
    ]
    thread = new_thread(client)
    with client.stream(
        "POST", f"/v1/threads/{thread}/messages", json={"message": "6*7?", "stream": True}
    ) as resp:
        assert resp.status_code == 200
        events = _sse_events(resp.read().decode())
    names = [e for e, _ in events]
    assert "token" in names and "reasoning" in names
    assert names.count("tool_call") == 2 and "tool_result" in names
    assert names[-2:] == ["approval_required", "done"]
    done = events[-1][1]
    assert done["status"] == "awaiting_approval"

    tc_id = done["pending_approvals"][0]["tool_call_id"]
    with client.stream(
        "POST",
        f"/v1/threads/{thread}/approvals",
        json={"decisions": [{"tool_call_id": tc_id, "action": "reject"}], "stream": True},
    ) as resp:
        events = _sse_events(resp.read().decode())
    assert events[-1][0] == "done"
    assert events[-1][1]["reply"] == "The answer is 42."


def test_streaming_errors_before_first_event_are_http_errors(client: TestClient) -> None:
    resp = client.post(
        "/v1/threads/does-not-exist/messages", json={"message": "hi", "stream": True}
    )
    assert resp.status_code == 404


def test_rate_limit(client: TestClient, model: ScriptedChatModel) -> None:
    client.app.state.rate_limiter.limit = 2  # type: ignore[attr-defined]
    model.script = [ai("one"), ai("two")]
    thread = new_thread(client)
    for _ in range(2):
        assert (
            client.post(f"/v1/threads/{thread}/messages", json={"message": "x"}).status_code == 200
        )
    limited = client.post(f"/v1/threads/{thread}/messages", json={"message": "x"})
    assert limited.status_code == 429
    assert "Retry-After" in limited.headers


def test_memories_endpoints(client: TestClient, model: ScriptedChatModel) -> None:
    model.script = [ai("", ("save_memory", {"content": "Prefers metric units"})), ai("Saved.")]
    thread = new_thread(client)
    paused = client.post(f"/v1/threads/{thread}/messages", json={"message": "I prefer metric"})
    tc_id = paused.json()["pending_approvals"][0]["tool_call_id"]
    client.post(
        f"/v1/threads/{thread}/approvals",
        json={"decisions": [{"tool_call_id": tc_id, "action": "approve"}]},
    )
    memories = client.get("/v1/memories").json()
    assert [m["content"] for m in memories] == ["Prefers metric units"]
    assert client.get("/v1/memories", headers={"X-User-Id": "bob"}).json() == []
    assert client.delete(f"/v1/memories/{memories[0]['id']}").status_code == 204
    assert client.delete(f"/v1/memories/{memories[0]['id']}").status_code == 404


def test_metrics_and_request_id(client: TestClient) -> None:
    client.get("/healthz")
    resp = client.get("/metrics", headers={"X-Request-Id": "abc123"})
    assert resp.headers["X-Request-Id"] == "abc123"
    assert "atlas_http_requests_total" in resp.text
