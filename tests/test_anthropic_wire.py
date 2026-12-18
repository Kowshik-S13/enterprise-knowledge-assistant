"""Wire-level integration: the *real* ChatAnthropic + Anthropic SDK against a mocked HTTP API.

Every other graph test uses a scripted model. This one replays Anthropic streaming events
(thinking with a signature, a streamed tool call, then a text answer) through the real SDK and
LangChain parsing, and inspects the exact JSON requests the agent sends. It checks that thinking
blocks are replayed verbatim, that the request carries effort / caching / fallback settings, and
that the second request extends the first (append-only history).
"""

from __future__ import annotations

import json
from typing import Any

import anthropic
import httpx2
import pytest

from atlas.config import Settings
from atlas.llm import SERVER_SIDE_FALLBACK_BETA, build_chat_model
from atlas.rag import HybridRetriever
from atlas.service import AgentService
from tests.fakes import FakeSearchBackend, ScriptedChatModel
from tests.test_images import PNG_B64


def sse(*events: dict[str, Any]) -> bytes:
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events).encode()


def final_usage(output_tokens: int) -> dict[str, int]:
    """The API's message_delta usage is cumulative and includes input and cache counts."""
    return {
        "input_tokens": 900,
        "cache_read_input_tokens": 2000,
        "cache_creation_input_tokens": 0,
        "output_tokens": output_tokens,
    }


def message_start(msg_id: str) -> dict[str, Any]:
    return {
        "type": "message_start",
        "message": {
            "id": msg_id,
            "type": "message",
            "role": "assistant",
            "model": "claude-opus-5-5",
            "content": [],
            "stop_reason": None,
            "stop_sequence": None,
            "usage": {
                "input_tokens": 900,
                "output_tokens": 1,
                "cache_read_input_tokens": 2000,
                "cache_creation_input_tokens": 0,
            },
        },
    }


TOOL_TURN = sse(
    message_start("msg_1"),
    {
        "type": "content_block_start",
        "index": 0,
        "content_block": {"type": "thinking", "thinking": "", "signature": ""},
    },
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "thinking_delta", "thinking": "Use the calculator."},
    },
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "signature_delta", "signature": "SIG-abc123"},
    },
    {"type": "content_block_stop", "index": 0},
    {
        "type": "content_block_start",
        "index": 1,
        "content_block": {"type": "tool_use", "id": "toolu_01", "name": "calculator", "input": {}},
    },
    {
        "type": "content_block_delta",
        "index": 1,
        "delta": {"type": "input_json_delta", "partial_json": '{"expression": '},
    },
    {
        "type": "content_block_delta",
        "index": 1,
        "delta": {"type": "input_json_delta", "partial_json": '"6 * 7"}'},
    },
    {"type": "content_block_stop", "index": 1},
    {
        "type": "message_delta",
        "delta": {"stop_reason": "tool_use", "stop_sequence": None},
        "usage": final_usage(40),
    },
    {"type": "message_stop"},
)

ANSWER_TURN = sse(
    message_start("msg_2"),
    {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "text_delta", "text": "6 × 7 = **42**."},
    },
    {"type": "content_block_stop", "index": 0},
    {
        "type": "message_delta",
        "delta": {"stop_reason": "end_turn", "stop_sequence": None},
        "usage": final_usage(12),
    },
    {"type": "message_stop"},
)


async def test_real_sdk_round_trip(settings: Settings, retriever: HybridRetriever) -> None:
    requests: list[tuple[dict[str, str], dict[str, Any]]] = []
    responses = [TOOL_TURN, ANSWER_TURN]

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append((dict(request.headers), json.loads(request.content)))
        return httpx2.Response(
            200, headers={"content-type": "text/event-stream"}, content=responses.pop(0)
        )

    settings.anthropic_api_key = "sk-ant-test"  # type: ignore[assignment]
    model = build_chat_model(settings)
    # Swap only the HTTP transport; everything above it (SDK, LangChain) is the real code.
    model.__dict__["_async_client"] = anthropic.AsyncAnthropic(
        api_key="sk-ant-test",
        max_retries=0,
        http_client=anthropic.DefaultAsyncHttpxClient(transport=httpx2.MockTransport(handler)),
    )

    async with AgentService.create(
        settings,
        model=model,
        summarizer=ScriptedChatModel(),
        retriever=retriever,
        search_backend=FakeSearchBackend(),
    ) as service:
        thread = await service.create_thread("alice")
        result = await service.run(thread, "alice", "What is 6 times 7?")

    # The agent completed the tool loop through the real parsing code.
    assert result.status == "completed"
    assert result.reply == "6 × 7 = **42**."
    assert [(c.name, c.args, c.status) for c in result.tool_calls] == [
        ("calculator", {"expression": "6 * 7"}, "success")
    ]
    assert result.reasoning == "Use the calculator."
    assert result.usage["cache_read_tokens"] == 4000  # 2000 per call, reported by the API

    assert len(requests) == 2
    headers, first = requests[0]
    _, second = requests[1]

    # Request configuration as designed.
    assert first["model"] == "claude-opus-5-5"
    assert first["stream"] is True
    assert first["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert first["output_config"] == {"effort": "medium"}
    assert first["cache_control"] == {"type": "ephemeral"}
    assert first["fallbacks"] == "default"
    assert SERVER_SIDE_FALLBACK_BETA in headers["anthropic-beta"]
    assert "tool_choice" not in first  # forced tool choice is not supported on this model
    assert [t["name"] for t in first["tools"]] == [
        "search_documents",
        "calculator",
        "web_search",
        "save_memory",
    ]

    # The second request replays the first verbatim, then appends the new turns.
    assert second["system"] == first["system"]
    assert second["tools"] == first["tools"]
    assert second["messages"][: len(first["messages"])] == first["messages"]
    assistant, tool_result = second["messages"][len(first["messages"]) :]
    thinking, tool_use = assistant["content"]
    assert thinking == {
        "type": "thinking",
        "thinking": "Use the calculator.",
        "signature": "SIG-abc123",
    }
    assert tool_use["type"] == "tool_use" and tool_use["input"] == {"expression": "6 * 7"}
    assert tool_result["content"][0]["type"] == "tool_result"
    assert tool_result["content"][0]["tool_use_id"] == "toolu_01"
    assert "= 42" in tool_result["content"][0]["content"]


FALLBACK_TURN = sse(
    message_start("msg_fb"),
    {
        "type": "content_block_start",
        "index": 0,
        "content_block": {
            "type": "fallback",
            "from": {"model": "claude-opus-5-5"},
            "to": {"model": "claude-opus-5"},
        },
    },
    {"type": "content_block_stop", "index": 0},
    {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
    {
        "type": "content_block_delta",
        "index": 1,
        "delta": {"type": "text_delta", "text": "Here you go."},
    },
    {"type": "content_block_stop", "index": 1},
    {
        "type": "message_delta",
        "delta": {"stop_reason": "end_turn", "stop_sequence": None},
        "usage": final_usage(5),
    },
    {"type": "message_stop"},
)


MID_OUTPUT_FALLBACK_TURN = sse(
    message_start("msg_mid"),
    {
        "type": "content_block_start",
        "index": 0,
        "content_block": {"type": "thinking", "thinking": "", "signature": ""},
    },
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "signature_delta", "signature": "SIG-declined"},
    },
    {"type": "content_block_stop", "index": 0},
    {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
    {
        "type": "content_block_delta",
        "index": 1,
        "delta": {"type": "text_delta", "text": "Partial "},
    },
    {"type": "content_block_stop", "index": 1},
    {
        "type": "content_block_start",
        "index": 2,
        "content_block": {
            "type": "fallback",
            "from": {"model": "claude-opus-5-5"},
            "to": {"model": "claude-opus-5"},
        },
    },
    {"type": "content_block_stop", "index": 2},
    {
        "type": "content_block_start",
        "index": 3,
        "content_block": {"type": "thinking", "thinking": "", "signature": ""},
    },
    {
        "type": "content_block_delta",
        "index": 3,
        "delta": {"type": "signature_delta", "signature": "SIG-fallback"},
    },
    {"type": "content_block_stop", "index": 3},
    {"type": "content_block_start", "index": 4, "content_block": {"type": "text", "text": ""}},
    {"type": "content_block_delta", "index": 4, "delta": {"type": "text_delta", "text": "answer."}},
    {"type": "content_block_stop", "index": 4},
    {
        "type": "message_delta",
        "delta": {"stop_reason": "end_turn", "stop_sequence": None},
        "usage": final_usage(9),
    },
    {"type": "message_stop"},
)
FALLBACK_BLOCK = {
    "type": "fallback",
    "from": {"model": "claude-opus-5-5"},
    "to": {"model": "claude-opus-5"},
}


@pytest.mark.parametrize(
    ("stream", "expected_replay"),
    [
        pytest.param(
            FALLBACK_TURN,
            [FALLBACK_BLOCK, {"type": "text", "text": "Here you go."}],
            id="pre-output",
        ),
        pytest.param(
            MID_OUTPUT_FALLBACK_TURN,
            # Thinking from before the boundary is omitted; text and the boundary stay.
            [
                {"type": "text", "text": "Partial "},
                FALLBACK_BLOCK,
                {"type": "thinking", "thinking": "", "signature": "SIG-fallback"},
                {"type": "text", "text": "answer."},
            ],
            id="mid-output",
        ),
    ],
)
async def test_fallback_block_is_replayed_in_wire_format(
    stream: bytes,
    expected_replay: list[dict[str, Any]],
    settings: Settings,
    retriever: HybridRetriever,
) -> None:
    """After a server-side refusal fallback, the next request must echo the `fallback` block
    where the API put it, in wire form (`from`, not the SDK's `from_`; no streaming `index`),
    and omit internal blocks that came before it."""
    requests: list[dict[str, Any]] = []
    responses = [stream, ANSWER_TURN]

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(json.loads(request.content))
        return httpx2.Response(
            200, headers={"content-type": "text/event-stream"}, content=responses.pop(0)
        )

    settings.anthropic_api_key = "sk-ant-test"  # type: ignore[assignment]
    model = build_chat_model(settings)
    model.__dict__["_async_client"] = anthropic.AsyncAnthropic(
        api_key="sk-ant-test",
        max_retries=0,
        http_client=anthropic.DefaultAsyncHttpxClient(transport=httpx2.MockTransport(handler)),
    )
    async with AgentService.create(
        settings,
        model=model,
        summarizer=ScriptedChatModel(),
        retriever=retriever,
        search_backend=FakeSearchBackend(),
    ) as service:
        thread = await service.create_thread("alice")
        await service.run(thread, "alice", "first question")
        await service.run(thread, "alice", "second question")

    replayed = requests[1]["messages"][1]
    assert replayed["role"] == "assistant"
    assert replayed["content"] == expected_replay


async def test_images_are_sent_to_claude_as_base64_blocks(
    settings: Settings, retriever: HybridRetriever
) -> None:
    requests: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(json.loads(request.content))
        return httpx2.Response(
            200, headers={"content-type": "text/event-stream"}, content=ANSWER_TURN
        )

    settings.anthropic_api_key = "sk-ant-test"  # type: ignore[assignment]
    model = build_chat_model(settings)
    model.__dict__["_async_client"] = anthropic.AsyncAnthropic(
        api_key="sk-ant-test",
        max_retries=0,
        http_client=anthropic.DefaultAsyncHttpxClient(transport=httpx2.MockTransport(handler)),
    )
    async with AgentService.create(
        settings,
        model=model,
        summarizer=ScriptedChatModel(),
        retriever=retriever,
        search_backend=FakeSearchBackend(),
    ) as service:
        thread = await service.create_thread("alice")
        await service.run(thread, "alice", "What is on this screen?", [PNG_B64])

    content = requests[0]["messages"][0]["content"]
    assert content[0]["type"] == "text" and content[0]["text"] == "What is on this screen?"
    image = content[1]
    assert image["type"] == "image"
    assert image["source"] == {"type": "base64", "media_type": "image/png", "data": PNG_B64}
