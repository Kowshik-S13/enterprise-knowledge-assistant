"""Helpers for reading and normalising LangChain messages from any provider.

The rules below exist for Claude and are harmless for the other providers. Two rules drive
this module:

1. **History is append-only.** Current Claude models bind each thinking block to the exact
   conversation prefix that produced it. Editing or deleting earlier turns invalidates later
   thinking blocks (and the prompt cache), so nothing here ever rewrites a stored message.
2. **Normalise once, on the way in.** When an AI message arrives we convert it to the exact
   wire form the API expects to receive back, then store it. Every later request replays the
   same bytes.
"""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage, AnyMessage, BaseMessage

from atlas.images import IMAGE_TOKEN_ESTIMATE, image_blocks

# Block types the model emits internally that must not be replayed from *before* a fallback
# boundary (see `normalize_ai_message`).
_INTERNAL_BLOCK_TYPES = {"thinking", "redacted_thinking", "tool_use", "server_tool_use"}


def text_of(message: BaseMessage) -> str:
    """Return only the user-visible text of a message (ignores thinking/tool blocks)."""
    content = message.content
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(str(block.get("text", "")))
    return "".join(parts).strip()


def reasoning_of(message: BaseMessage) -> str:
    """Return the summarised reasoning (thinking blocks) of an AI message, if any."""
    if isinstance(message.content, str):
        return ""
    return "\n\n".join(
        str(b.get("thinking", "")).strip()
        for b in message.content
        if isinstance(b, dict) and b.get("type") == "thinking" and b.get("thinking")
    )


# How each provider reports "the safety system stopped this answer": Gemini's finish reasons
# and the OpenAI-compatible `content_filter`. Claude uses `stop_reason == "refusal"`.
_SAFETY_FINISH_REASONS = {"SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII", "content_filter"}


def is_refusal(message: AIMessage) -> bool:
    meta = message.response_metadata
    finish = meta.get("finish_reason")
    finish_name = str(getattr(finish, "name", finish) or "")  # may be an enum or a string
    return meta.get("stop_reason") == "refusal" or finish_name in _SAFETY_FINISH_REASONS


def normalize_ai_message(message: AIMessage) -> AIMessage:
    """Convert server-side-fallback blocks to the form the API accepts on replay.

    When a safety classifier declines and the API retries on a fallback model, the response
    carries a `fallback` block. The SDK serialises its `from` field as `from_` (a Python
    keyword workaround) and streaming adds an `index` key; both must be undone before the
    block is echoed back. After a *mid-output* fallback the API also requires that internal
    blocks (thinking, tool_use) that appear before the last `fallback` block are omitted.
    """
    content = message.content
    if isinstance(content, str) or not any(
        isinstance(b, dict) and b.get("type") == "fallback" for b in content
    ):
        return message

    blocks: list[Any] = list(content)
    last_fallback = max(
        i for i, b in enumerate(blocks) if isinstance(b, dict) and b.get("type") == "fallback"
    )
    dropped_tool_ids: set[str] = set()
    normalised: list[Any] = []
    for i, block in enumerate(blocks):
        if not isinstance(block, dict):
            normalised.append(block)
            continue
        if i < last_fallback and block.get("type") in _INTERNAL_BLOCK_TYPES:
            if block.get("type") == "tool_use" and block.get("id"):
                dropped_tool_ids.add(block["id"])
            continue
        if block.get("type") == "fallback":
            block = {k: v for k, v in block.items() if k != "index"}
            if "from_" in block:
                block["from"] = block.pop("from_")
        normalised.append(block)

    return message.model_copy(
        update={
            "content": normalised,
            "tool_calls": [tc for tc in message.tool_calls if tc.get("id") not in dropped_tool_ids],
        }
    )


def estimate_tokens(messages: list[AnyMessage]) -> int:
    """Best-effort size of the conversation in tokens.

    Prefers the exact input-token count the API reported for the most recent model call;
    falls back to a ~4 chars/token heuristic for history the model has not seen yet.
    """
    last_ai_index = None
    for i in range(len(messages) - 1, -1, -1):
        msg = messages[i]
        if isinstance(msg, AIMessage) and msg.usage_metadata:
            last_ai_index = i
            break

    def tokens(msgs: list[AnyMessage]) -> int:
        # An image's base64 text says nothing about its token cost, so count it as a block.
        total = 0
        for m in msgs:
            images = image_blocks(m)
            text = text_of(m) if images else str(m.content)
            total += len(text) // 4 + len(images) * IMAGE_TOKEN_ESTIMATE
        return total

    if last_ai_index is None:
        return tokens(messages)
    ai = messages[last_ai_index]
    assert isinstance(ai, AIMessage) and ai.usage_metadata
    known = ai.usage_metadata.get("input_tokens", 0) + ai.usage_metadata.get("output_tokens", 0)
    return known + tokens(messages[last_ai_index + 1 :])


def render_transcript(messages: list[AnyMessage], max_chars_per_message: int = 4_000) -> str:
    """Render a conversation as plain text (used as input to the summariser)."""
    lines: list[str] = []
    for m in messages:
        if m.type == "human":
            attached = len(image_blocks(m))
            note = f" [{attached} image(s) attached]" if attached else ""
            lines.append(f"USER: {text_of(m)[:max_chars_per_message]}{note}")
        elif isinstance(m, AIMessage):
            text = text_of(m)
            if text:
                lines.append(f"ASSISTANT: {text[:max_chars_per_message]}")
            for tc in m.tool_calls:
                lines.append(f"ASSISTANT called tool {tc['name']}({tc['args']})")
        elif m.type == "tool":
            lines.append(f"TOOL RESULT: {str(m.content)[:max_chars_per_message]}")
    return "\n".join(lines)
