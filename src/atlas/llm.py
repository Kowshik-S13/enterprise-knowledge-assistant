"""Chat model factory — the single seam between the agent and the LLM provider.

Three providers, chosen with `ATLAS_PROVIDER` (see docs/ARCHITECTURE.md → "LLM configuration"):

* **gemini** (default): Google Gemini via `langchain-google-genai`. Free tier, no card needed.
* **groq**: open models (Llama, gpt-oss) on Groq's OpenAI-compatible API, via
  `langchain-openai`. Free tier, no card needed.
* **anthropic**: Claude Opus 5.5 (paid). Claude specifics handled here:

  * Thinking is always on for this model. `effort` is the control for depth, latency and cost.
  * `thinking.display="summarized"` returns a readable summary of the reasoning for the UI.
  * Forced `tool_choice` ("any"/specific tool) is rejected by this model, so tools are bound
    with the default `auto` and the system prompt steers tool use.
  * Server-side refusal fallback (`fallbacks="default"`) retries a classifier decline on the
    model Anthropic recommends for that category, so a false positive is not an outage.

Everything above this module is provider-agnostic: the graph sees a LangChain chat model, and
provider failures arrive as LangChain's standard `ModelError` types (each integration raises
subclasses that also inherit from its SDK's own exceptions).
"""

from __future__ import annotations

from typing import Any

import anthropic
import google.genai.errors
from langchain_anthropic import ChatAnthropic
from langchain_core.exceptions import (
    ModelAuthenticationError,
    ModelError,
    ModelPermissionDeniedError,
    ModelRateLimitError,
)
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessageChunk
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai.chat_models import ChatGoogleGenerativeAIError
from langchain_openai import ChatOpenAI

from atlas.config import Settings

SERVER_SIDE_FALLBACK_BETA = "server-side-fallback-2026-07-01"
GROQ_BASE_URL = "https://api.groq.com/openai/v1"

# Sent when no key is configured, so the app and CLI can start (document search, health
# checks) and the first model call fails with `Settings.missing_key_message()` instead.
PLACEHOLDER_KEY = "not-configured"

# Exception types an LLM call can raise; the API maps them to 502/503, never a 500.
LLM_ERRORS: tuple[type[Exception], ...] = (
    ModelError,
    anthropic.APIError,
    ChatGoogleGenerativeAIError,
    google.genai.errors.APIError,
)

# Models that support the server-side `fallbacks` parameter. Haiku has none, and older
# models don't accept the "default" form, so it is only sent where it is known to work.
_FALLBACK_CAPABLE_PREFIXES = ("claude-opus-5", "claude-sonnet-5-5", "claude-fable-5")


class AtlasChatAnthropic(ChatAnthropic):
    """`ChatAnthropic` that keeps server-side `fallback` content blocks when streaming.

    The stock streaming parser drops block types it doesn't know, and `fallback` is one of
    them. The API requires the block to be echoed back in place, so it is kept here in its
    wire form (`from`, not the SDK's `from_`). `normalize_ai_message` then strips the
    streaming `index` and applies the other replay rules. Guarded by
    tests/test_anthropic_wire.py, so a library upgrade that changes this path fails loudly.
    """

    def _make_message_chunk_from_anthropic_event(
        self,
        event: Any,
        *,
        stream_usage: bool = True,
        coerce_content_to_string: bool,
        block_start_event: Any = None,
    ) -> tuple[AIMessageChunk | None, Any]:
        block = getattr(event, "content_block", None)
        if (
            block is not None
            and event.type == "content_block_start"
            and getattr(block, "type", None) == "fallback"
            and not coerce_content_to_string
        ):
            payload = block.model_dump(by_alias=True, exclude_none=True)
            payload["index"] = event.index
            return AIMessageChunk(content=[payload]), event
        return super()._make_message_chunk_from_anthropic_event(
            event,
            stream_usage=stream_usage,
            coerce_content_to_string=coerce_content_to_string,
            block_start_event=block_start_event,
        )


def build_chat_model(settings: Settings, **overrides: Any) -> BaseChatModel:
    """Create the main agent model for the configured provider."""
    if settings.provider == "gemini":
        return _build_gemini(settings, overrides)
    if settings.provider == "groq":
        return _build_groq(settings, overrides)
    return _build_claude(settings, overrides)


def build_summarizer_model(settings: Settings) -> BaseChatModel:
    """Model used to compact long conversations. Summarising is easy, so keep it cheap."""
    if settings.provider == "anthropic":
        return build_chat_model(settings, effort="low", max_tokens=8_000)
    return build_chat_model(settings, max_tokens=min(settings.max_tokens, 8_000))


def is_transient_llm_error(exc: Exception) -> bool:
    """Retry the agent node only on errors a retry can fix (after the SDK's own retries)."""
    if isinstance(exc, ModelError):
        return exc.is_retryable
    return isinstance(
        exc,
        anthropic.APIConnectionError | anthropic.RateLimitError | anthropic.InternalServerError,
    )


def describe_llm_error(settings: Settings, exc: Exception) -> tuple[int, str]:
    """HTTP status and a user-facing message for a failed LLM call."""
    if settings.llm_api_key is None:
        return 503, settings.missing_key_message()
    auth_errors = (
        ModelAuthenticationError,
        ModelPermissionDeniedError,
        anthropic.AuthenticationError,
        anthropic.PermissionDeniedError,
    )
    # Gemini reports a bad key as a 400 "API key not valid", not as a 401.
    if isinstance(exc, auth_errors) or "api key" in str(exc).lower():
        return 503, "LLM credentials are missing or invalid"
    if isinstance(exc, ModelRateLimitError | anthropic.RateLimitError):
        return 503, "LLM provider rate limit reached (free tiers have small quotas); retry shortly"
    return 502, "LLM provider error"


def _api_key(settings: Settings) -> str:
    key = settings.llm_api_key
    return key.get_secret_value() if key is not None else PLACEHOLDER_KEY


def _build_gemini(settings: Settings, overrides: dict[str, Any]) -> BaseChatModel:
    overrides.pop("effort", None)  # Claude-only knob
    kwargs: dict[str, Any] = {
        "model": overrides.pop("model", settings.model),
        "google_api_key": _api_key(settings),
        "max_output_tokens": overrides.pop("max_tokens", settings.max_tokens),
        "timeout": settings.request_timeout_s,
        "max_retries": settings.llm_max_retries,
        "streaming": True,
    }
    kwargs.update(overrides)
    return ChatGoogleGenerativeAI(**kwargs)


def _build_groq(settings: Settings, overrides: dict[str, Any]) -> BaseChatModel:
    overrides.pop("effort", None)  # Claude-only knob
    kwargs: dict[str, Any] = {
        "model": overrides.pop("model", settings.model),
        "api_key": _api_key(settings),
        "base_url": GROQ_BASE_URL,
        "max_tokens": overrides.pop("max_tokens", settings.max_tokens),
        "timeout": settings.request_timeout_s,
        "max_retries": settings.llm_max_retries,
        "streaming": True,
        "stream_usage": True,  # token counts for metrics, compaction and evals
    }
    kwargs.update(overrides)
    return ChatOpenAI(**kwargs)


def _build_claude(settings: Settings, overrides: dict[str, Any]) -> BaseChatModel:
    model_name: str = overrides.pop("model", settings.model)
    kwargs: dict[str, Any] = {
        "model": model_name,
        "max_tokens": overrides.pop("max_tokens", settings.max_tokens),
        "effort": overrides.pop("effort", settings.effort),
        "thinking": {"type": "adaptive", "display": settings.thinking_display},
        "max_retries": settings.llm_max_retries,
        "default_request_timeout": settings.request_timeout_s,
        # Always stream from the API, even when the caller wants one final message: long
        # responses then never hit HTTP idle timeouts, and every code path behaves the same.
        "streaming": True,
    }
    if settings.anthropic_api_key is not None:
        kwargs["api_key"] = settings.anthropic_api_key

    if settings.refusal_fallback and model_name.startswith(_FALLBACK_CAPABLE_PREFIXES):
        kwargs["betas"] = [SERVER_SIDE_FALLBACK_BETA]
        kwargs["model_kwargs"] = {"fallbacks": "default"}

    kwargs.update(overrides)
    return AtlasChatAnthropic(**kwargs)
