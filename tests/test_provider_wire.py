"""Wire-level integration for the free providers: real LangChain + provider SDK, mocked HTTP.

Like tests/test_anthropic_wire.py, only the HTTP transport is replaced. Each test replays a
streamed tool call and then a streamed answer, runs the full agent loop through the real
parsing code, and inspects the exact JSON requests. Nothing here needs a key or network.
"""

from __future__ import annotations

import base64
import json
from typing import Any

import httpx2
import openai

from atlas.config import Settings
from atlas.llm import GROQ_BASE_URL, build_chat_model
from atlas.rag import HybridRetriever
from atlas.service import AgentService
from tests.fakes import FakeSearchBackend, ScriptedChatModel
from tests.test_images import PNG_B64

TOOL_ORDER = ["search_documents", "calculator", "web_search", "save_memory"]


def sse(*payloads: dict[str, Any], done: bool = False) -> bytes:
    body = "".join(f"data: {json.dumps(p)}\n\n" for p in payloads)
    return (body + ("data: [DONE]\n\n" if done else "")).encode()


async def run_agent(
    settings: Settings,
    model: Any,
    retriever: HybridRetriever,
    question: str,
    images: list[str] | None = None,
) -> Any:
    async with AgentService.create(
        settings,
        model=model,
        summarizer=ScriptedChatModel(),
        retriever=retriever,
        search_backend=FakeSearchBackend(),
    ) as service:
        thread = await service.create_thread("alice")
        return await service.run(thread, "alice", question, images or [])


# ── Gemini (google-genai SDK) ──────────────────────────────────────────────────

SIGNATURE = "U0lHLWFiYw=="  # base64 thought signature; Gemini 3 requires it echoed back


def gemini_event(parts: list[dict[str, Any]], *, finish: bool, usage: int | None) -> dict[str, Any]:
    candidate: dict[str, Any] = {"content": {"role": "model", "parts": parts}, "index": 0}
    if finish:
        candidate["finishReason"] = "STOP"
    event: dict[str, Any] = {"candidates": [candidate], "modelVersion": "gemini-3.5-flash"}
    if usage is not None:
        event["usageMetadata"] = {
            "promptTokenCount": usage,
            "candidatesTokenCount": 12,
            "totalTokenCount": usage + 12,
        }
    return event


GEMINI_TOOL_TURN = sse(
    gemini_event(
        [
            {
                "functionCall": {"name": "calculator", "args": {"expression": "6 * 7"}},
                "thoughtSignature": SIGNATURE,
            }
        ],
        finish=True,
        usage=900,
    )
)
GEMINI_ANSWER_TURN = sse(
    gemini_event([{"text": "6 × 7 = "}], finish=False, usage=None),
    gemini_event([{"text": "42."}], finish=True, usage=950),
)


async def test_gemini_tool_loop_over_the_wire(retriever: HybridRetriever) -> None:
    requests: list[tuple[str, dict[str, Any]]] = []
    responses = [GEMINI_TOOL_TURN, GEMINI_ANSWER_TURN]

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append((str(request.url), json.loads(request.content)))
        return httpx2.Response(
            200, headers={"content-type": "text/event-stream"}, content=responses.pop(0)
        )

    settings = Settings(  # type: ignore[call-arg]
        _env_file=None, env="test", persistence="memory", GOOGLE_API_KEY="g-test"
    )
    model = build_chat_model(
        settings, client_args={"transport": httpx2.MockTransport(handler)}, max_retries=0
    )
    result = await run_agent(settings, model, retriever, "What is 6 times 7?")

    assert result.status == "completed"
    assert result.reply == "6 × 7 = 42."
    assert [(c.name, c.args, c.status) for c in result.tool_calls] == [
        ("calculator", {"expression": "6 * 7"}, "success")
    ]
    assert result.usage["input_tokens"] == 900 + 950

    assert len(requests) == 2
    (url, first), (_, second) = requests
    assert "gemini-flash-lite-latest:streamGenerateContent" in url
    assert "Northwind Robotics" in json.dumps(first["systemInstruction"])
    declared = [f["name"] for t in first["tools"] for f in t.get("functionDeclarations", [])]
    assert declared == TOOL_ORDER
    assert "cache_control" not in json.dumps(first)  # Claude-only parameter never sent

    # The second request replays the model's function call with its thought signature and
    # adds the tool result as a functionResponse.
    parts = [p for c in second["contents"] for p in c["parts"]]
    call = next(p for p in parts if "functionCall" in p)
    assert call["functionCall"]["name"] == "calculator"
    assert call.get("thoughtSignature") == SIGNATURE
    response = next(p["functionResponse"] for p in parts if "functionResponse" in p)
    assert response["name"] == "calculator"
    assert "= 42" in json.dumps(response["response"])


# ── Groq (OpenAI-compatible API, openai SDK) ──────────────────────────────────


def chat_chunk(delta: dict[str, Any], finish: str | None = None) -> dict[str, Any]:
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "llama-3.3-70b-versatile",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }


def usage_chunk(prompt_tokens: int) -> dict[str, Any]:
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "llama-3.3-70b-versatile",
        "choices": [],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": 10,
            "total_tokens": prompt_tokens + 10,
        },
    }


GROQ_TOOL_TURN = sse(
    chat_chunk(
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "index": 0,
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "calculator", "arguments": ""},
                }
            ],
        }
    ),
    chat_chunk({"tool_calls": [{"index": 0, "function": {"arguments": '{"expression": '}}]}),
    chat_chunk({"tool_calls": [{"index": 0, "function": {"arguments": '"6 * 7"}'}}]}),
    chat_chunk({}, finish="tool_calls"),
    usage_chunk(800),
    done=True,
)
GROQ_ANSWER_TURN = sse(
    chat_chunk({"role": "assistant", "content": "6 × 7 = "}),
    chat_chunk({"content": "42."}),
    chat_chunk({}, finish="stop"),
    usage_chunk(850),
    done=True,
)


async def test_groq_tool_loop_over_the_wire(retriever: HybridRetriever) -> None:
    requests: list[tuple[str, dict[str, Any]]] = []
    responses = [GROQ_TOOL_TURN, GROQ_ANSWER_TURN]

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append((str(request.url), json.loads(request.content)))
        return httpx2.Response(
            200, headers={"content-type": "text/event-stream"}, content=responses.pop(0)
        )

    settings = Settings(  # type: ignore[call-arg]
        _env_file=None, env="test", persistence="memory", provider="groq", GROQ_API_KEY="gsk-test"
    )
    model = build_chat_model(
        settings,
        http_async_client=openai.DefaultAsyncHttpxClient(transport=httpx2.MockTransport(handler)),
        max_retries=0,
    )
    result = await run_agent(settings, model, retriever, "What is 6 times 7?")

    assert result.status == "completed"
    assert result.reply == "6 × 7 = 42."
    assert [(c.name, c.args, c.status) for c in result.tool_calls] == [
        ("calculator", {"expression": "6 * 7"}, "success")
    ]
    assert result.usage["input_tokens"] == 800 + 850

    assert len(requests) == 2
    (url, first), (_, second) = requests
    assert url == f"{GROQ_BASE_URL}/chat/completions"
    assert first["model"] == "llama-3.3-70b-versatile"
    assert first["stream"] is True
    # Groq's free tier counts the output cap toward tokens-per-minute, so it stays small.
    assert (first.get("max_completion_tokens") or first.get("max_tokens")) == 2_048
    assert [t["function"]["name"] for t in first["tools"]] == TOOL_ORDER
    assert first["messages"][0]["role"] == "system"
    assert "cache_control" not in json.dumps(first)

    # Append-only: the second request replays the first, then the call and its result.
    assert second["messages"][: len(first["messages"])] == first["messages"]
    assistant, tool = second["messages"][len(first["messages"]) :]
    assert assistant["tool_calls"][0]["id"] == "call_1"
    assert json.loads(assistant["tool_calls"][0]["function"]["arguments"]) == {
        "expression": "6 * 7"
    }
    assert tool["role"] == "tool" and tool["tool_call_id"] == "call_1"
    assert "= 42" in tool["content"]


async def test_gemini_receives_attached_images_inline(retriever: HybridRetriever) -> None:
    requests: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(json.loads(request.content))
        return httpx2.Response(
            200, headers={"content-type": "text/event-stream"}, content=GEMINI_ANSWER_TURN
        )

    settings = Settings(  # type: ignore[call-arg]
        _env_file=None, env="test", persistence="memory", GOOGLE_API_KEY="g-test"
    )
    model = build_chat_model(
        settings, client_args={"transport": httpx2.MockTransport(handler)}, max_retries=0
    )
    result = await run_agent(settings, model, retriever, "What is on this screen?", [PNG_B64])

    assert result.status == "completed"
    parts = requests[0]["contents"][-1]["parts"]
    assert any(p.get("text") == "What is on this screen?" for p in parts)
    inline = next(p["inlineData"] for p in parts if "inlineData" in p)
    # The SDK sends URL-safe base64 and may spell the key either way; compare the bytes.
    assert (inline.get("mimeType") or inline.get("mime_type")) == "image/png"
    assert base64.urlsafe_b64decode(inline["data"]) == base64.b64decode(PNG_B64)
