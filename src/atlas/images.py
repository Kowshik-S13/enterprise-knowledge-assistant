"""Image attachments: validation and conversion to LangChain content blocks.

Users can attach photos to a question (for example a robot's error screen). Images arrive as
base64 (or `data:` URLs), are checked here, and become standard LangChain `image` content
blocks that every vision-capable provider integration understands.

The media type is detected from the file's own bytes, never taken from the client, so a
mislabelled upload can't cause a confusing provider error.
"""

from __future__ import annotations

import base64
import binascii
from typing import Any

from langchain_core.messages import BaseMessage

MAX_IMAGES_PER_MESSAGE = 3
MAX_IMAGE_BYTES = 4 * 1024 * 1024  # under every provider's per-image limit (Claude: 5 MB)
VISION_PROVIDERS = frozenset({"gemini", "anthropic"})  # Groq's default model is text-only
# Rough token cost of one image, used only for the compaction size estimate.
IMAGE_TOKEN_ESTIMATE = 1_500

_SIGNATURES = (
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"GIF87a", "image/gif"),
    (b"GIF89a", "image/gif"),
)


class ImageError(ValueError):
    """An attachment that isn't a usable image."""


def sniff_media_type(data: bytes) -> str | None:
    """Detect PNG, JPEG, GIF or WebP from the file signature."""
    for signature, media_type in _SIGNATURES:
        if data.startswith(signature):
            return media_type
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def decode_image(encoded: str) -> tuple[bytes, str]:
    """Decode a base64 image or `data:` URL; return its bytes and detected media type."""
    if encoded.startswith("data:"):
        encoded = encoded.partition(",")[2]
    try:
        data = base64.b64decode("".join(encoded.split()), validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ImageError("not valid base64") from exc
    if not data:
        raise ImageError("empty")
    if len(data) > MAX_IMAGE_BYTES:
        raise ImageError(f"larger than {MAX_IMAGE_BYTES // (1024 * 1024)} MB")
    media_type = sniff_media_type(data)
    if media_type is None:
        raise ImageError("unsupported type; use PNG, JPEG, WebP or GIF")
    return data, media_type


def image_block(data: bytes, media_type: str) -> dict[str, Any]:
    """A LangChain standard image content block."""
    return {
        "type": "image",
        "base64": base64.b64encode(data).decode("ascii"),
        "mime_type": media_type,
    }


def image_blocks(message: BaseMessage) -> list[dict[str, Any]]:
    """The image blocks in a message (empty for plain-text messages)."""
    if isinstance(message.content, str):
        return []
    return [b for b in message.content if isinstance(b, dict) and b.get("type") == "image"]


def data_url(block: dict[str, Any]) -> str:
    return f"data:{block.get('mime_type', 'image/png')};base64,{block.get('base64', '')}"
