"""Image attachments: validation, conversion, and how they flow through the service and API."""

from __future__ import annotations

import base64
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import HumanMessage

from atlas.api import create_app
from atlas.config import Settings
from atlas.images import (
    MAX_IMAGE_BYTES,
    ImageError,
    decode_image,
    image_block,
    image_blocks,
    sniff_media_type,
)
from atlas.messages import estimate_tokens, render_transcript
from atlas.rag import HybridRetriever
from atlas.service import AgentService, InvalidRequestError
from tests.fakes import FakeSearchBackend, ScriptedChatModel, ai

# A valid 1x1 PNG.
PNG_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9"
    "awAAAABJRU5ErkJggg=="
)
PNG = base64.b64decode(PNG_B64)


def test_media_type_is_detected_from_the_bytes() -> None:
    assert sniff_media_type(PNG) == "image/png"
    assert sniff_media_type(b"\xff\xd8\xff\xe0rest") == "image/jpeg"
    assert sniff_media_type(b"GIF89a....") == "image/gif"
    assert sniff_media_type(b"RIFF\x00\x00\x00\x00WEBPVP8 ") == "image/webp"
    assert sniff_media_type(b"%PDF-1.7") is None


def test_decode_accepts_base64_and_data_urls() -> None:
    assert decode_image(PNG_B64) == (PNG, "image/png")
    # The client's claimed type is ignored: the bytes decide.
    assert decode_image(f"data:image/jpeg;base64,{PNG_B64}") == (PNG, "image/png")


@pytest.mark.parametrize(
    ("encoded", "message"),
    [
        ("not base64!!", "not valid base64"),
        ("", "empty"),
        (base64.b64encode(b"%PDF-1.7 not an image").decode(), "unsupported type"),
        (base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"0" * MAX_IMAGE_BYTES).decode(), "larger than"),
    ],
)
def test_decode_rejects_bad_images(encoded: str, message: str) -> None:
    with pytest.raises(ImageError, match=message):
        decode_image(encoded)


def test_images_are_cheap_in_the_compaction_estimate() -> None:
    big = HumanMessage(
        content=[{"type": "text", "text": "what is this?"}, image_block(PNG * 5000, "image/png")]
    )
    # Counting the base64 text would claim ~100k tokens; an image is counted as a block.
    assert estimate_tokens([big]) < 2_000
    assert "[1 image(s) attached]" in render_transcript([big])


async def test_image_reaches_the_model_and_the_thread_view(
    service: AgentService, model: ScriptedChatModel
) -> None:
    model.script = [ai("That screen shows fault E-217.")]
    thread = await service.create_thread("alice")
    result = await service.run(thread, "alice", "What is on this screen?", [PNG_B64])
    assert result.reply == "That screen shows fault E-217."

    sent = model.calls[0][-1]
    assert isinstance(sent, HumanMessage)
    assert sent.content[0] == {"type": "text", "text": "What is on this screen?"}  # type: ignore[index]
    assert image_blocks(sent) == [{"type": "image", "base64": PNG_B64, "mime_type": "image/png"}]

    view = await service.get_thread(thread, "alice")
    user_message = view["messages"][0]
    assert user_message["content"] == "What is on this screen?"
    assert user_message["images"] == [f"data:image/png;base64,{PNG_B64}"]
    assert view["title"] == "What is on this screen?"


async def test_invalid_or_too_many_images_are_rejected(service: AgentService) -> None:
    thread = await service.create_thread("alice")
    with pytest.raises(InvalidRequestError, match="image 1: not valid base64"):
        await service.run(thread, "alice", "look", ["%%%"])
    with pytest.raises(InvalidRequestError, match="at most 3 images"):
        await service.run(thread, "alice", "look", [PNG_B64] * 4)


async def test_text_only_provider_rejects_images(
    settings: Settings,
    model: ScriptedChatModel,
    summarizer: ScriptedChatModel,
    retriever: HybridRetriever,
    search: FakeSearchBackend,
) -> None:
    settings.provider = "groq"
    async with AgentService.create(
        settings, model=model, summarizer=summarizer, retriever=retriever, search_backend=search
    ) as service:
        thread = await service.create_thread("alice")
        with pytest.raises(InvalidRequestError, match="vision-capable provider"):
            await service.run(thread, "alice", "look", [PNG_B64])
    assert model.calls == []  # rejected before any model call


@pytest.fixture
def api_client(
    settings: Settings,
    model: ScriptedChatModel,
    summarizer: ScriptedChatModel,
    retriever: HybridRetriever,
    search: FakeSearchBackend,
) -> Iterator[TestClient]:
    def factory(s: Settings):  # type: ignore[no-untyped-def]
        return AgentService.create(
            s, model=model, summarizer=summarizer, retriever=retriever, search_backend=search
        )

    with TestClient(create_app(settings, factory)) as client:
        client.headers.update({"X-User-Id": "alice"})
        yield client


def test_api_accepts_images_and_returns_them(
    api_client: TestClient, model: ScriptedChatModel
) -> None:
    model.script = [ai("A tiny test image.")]
    thread = api_client.post("/v1/threads").json()["thread_id"]
    resp = api_client.post(
        f"/v1/threads/{thread}/messages", json={"message": "what is this?", "images": [PNG_B64]}
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["reply"] == "A tiny test image."
    detail = api_client.get(f"/v1/threads/{thread}").json()
    assert detail["messages"][0]["images"] == [f"data:image/png;base64,{PNG_B64}"]

    bad = api_client.post(
        f"/v1/threads/{thread}/messages", json={"message": "and this?", "images": ["%%%"]}
    )
    assert bad.status_code == 422
    assert "not valid base64" in bad.json()["error"]["message"]
