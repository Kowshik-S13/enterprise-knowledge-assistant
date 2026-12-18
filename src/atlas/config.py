"""Typed, validated configuration loaded from environment variables / `.env`.

Every knob has a safe default so the service boots with only one LLM key set: `GOOGLE_API_KEY`
for the default (free) Gemini provider, `GROQ_API_KEY` for Groq or `ANTHROPIC_API_KEY` for
Claude. All settings use the `ATLAS_` prefix (the internal short name); third-party keys keep
their standard names.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

from pydantic import AliasChoices, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

Effort = Literal["low", "medium", "high", "xhigh", "max"]
Provider = Literal["gemini", "groq", "anthropic"]
CommaList = Annotated[list[str], NoDecode]

# Used when ATLAS_MODEL is not set. `gemini-flash-lite-latest` is Google's alias for the newest
# Flash-Lite model, so the default keeps working when individual versions are retired. Full
# Flash (`gemini-flash-latest`) is often overloaded on the free tier (503 "high demand").
DEFAULT_MODELS: dict[str, str] = {
    "gemini": "gemini-flash-lite-latest",
    "groq": "llama-3.3-70b-versatile",
    "anthropic": "claude-opus-5-5",
}
# Groq's free tier counts `max_tokens` toward its small tokens-per-minute limit, so a large
# value makes every request "too large". The others leave room for thinking tokens.
DEFAULT_MAX_TOKENS: dict[str, int] = {"gemini": 16_000, "groq": 2_048, "anthropic": 16_000}
KEY_ENV_VARS: dict[str, str] = {
    "gemini": "GOOGLE_API_KEY",
    "groq": "GROQ_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
}
KEY_URLS: dict[str, str] = {
    "gemini": "https://aistudio.google.com/apikey",
    "groq": "https://console.groq.com/keys",
    "anthropic": "https://platform.claude.com",
}

# The project folder when running from a checkout (src/atlas/config.py → project root). In an
# installed package (the Docker image) this points inside site-packages; that is harmless,
# because it is only used when a relative path doesn't exist from the current folder.
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def resolve_project_path(path: Path, *, is_file: bool) -> Path:
    """Resolve a relative path from the current folder, else from the project folder.

    Lets `atlas`, the tests and IDE test runners work from any folder (for example a parent
    workspace) while keeping the usual meaning: relative to where you run it.
    """
    if path.is_absolute():
        return path
    if (path.parent if is_file else path).exists():
        return path
    candidate = PROJECT_ROOT / path
    return candidate if (candidate.parent if is_file else candidate).exists() else path


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="ATLAS_",
        # The project's .env is always read; a .env in the current folder (if different)
        # overrides it.
        env_file=(str(PROJECT_ROOT / ".env"), ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ── LLM ────────────────────────────────────────────────────────────────
    # gemini and groq have free tiers (no card needed); anthropic (Claude) is paid.
    provider: Provider = "gemini"
    model: str = ""  # empty = the provider's default (DEFAULT_MODELS)
    max_tokens: int = 0  # 0 = the provider's default (DEFAULT_MAX_TOKENS)
    google_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("GOOGLE_API_KEY", "GEMINI_API_KEY", "ATLAS_GOOGLE_API_KEY"),
    )
    groq_api_key: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("GROQ_API_KEY", "ATLAS_GROQ_API_KEY")
    )
    anthropic_api_key: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("ANTHROPIC_API_KEY", "ATLAS_ANTHROPIC_API_KEY")
    )
    # Claude only. Effort is the main cost/latency/quality lever on current Claude models. The
    # API default for Opus 5.5 is "medium"; we set it explicitly so behaviour never shifts.
    effort: Effort = "medium"
    # Claude only. "summarized" returns a readable summary of the model's reasoning for the UI.
    # Thinking is billed the same whatever is displayed.
    thinking_display: Literal["summarized", "omitted"] = "summarized"
    # Claude only. Server-side fallback: if a safety classifier declines a request, the API
    # retries it on the model Anthropic recommends for that category instead of refusing.
    refusal_fallback: bool = True
    request_timeout_s: float = 300.0  # long, high-effort answers can take minutes
    llm_max_retries: int = 2  # SDK-level retries (429/5xx/connection) with backoff

    # ── Tools ──────────────────────────────────────────────────────────────
    search_backend: Literal["auto", "tavily", "duckduckgo", "none"] = "auto"
    tavily_api_key: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("TAVILY_API_KEY", "ATLAS_TAVILY_API_KEY")
    )
    search_max_results: int = 5
    tool_timeout_s: float = 30.0
    max_tool_output_chars: int = 8_000
    max_tool_rounds: int = 8

    # ── Agent mode ─────────────────────────────────────────────────────────
    # single: one agent with every tool. team: a supervisor routes work between a researcher,
    # an analyst and a writer (multi-agent; more LLM calls per question).
    agent_mode: Literal["single", "team"] = "single"
    max_team_steps: int = 6  # supervisor decisions per user turn

    # ── Retrieval (document lookup) ────────────────────────────────────────
    docs_dir: Path = Path("data/docs")
    chunk_size: int = 900
    chunk_overlap: int = 150
    dense_retrieval: bool = False  # requires the `dense` extra (fastembed)
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    # Second-stage cross-encoder reranking of the top candidates (also needs the `dense` extra;
    # downloads an ~80 MB model once).
    rerank: bool = False
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"

    # ── Human-in-the-loop ──────────────────────────────────────────────────
    # Tools listed here pause the graph for human approval before running.
    approval_tools: CommaList = Field(default_factory=lambda: ["web_search", "save_memory"])

    # ── Memory ─────────────────────────────────────────────────────────────
    persistence: Literal["memory", "sqlite", "postgres"] = "sqlite"
    sqlite_path: Path = Path("data/atlas.db")
    postgres_url: SecretStr | None = None
    # When a thread's context grows past this many tokens, it is summarised into one message.
    compaction_threshold_tokens: int = 60_000
    max_memories_in_prompt: int = 25

    # ── API ────────────────────────────────────────────────────────────────
    api_keys: CommaList = Field(default_factory=list)  # empty = auth disabled (dev only)
    rate_limit_per_minute: int = 30
    cors_origins: CommaList = Field(default_factory=lambda: ["http://localhost:8501"])
    max_message_chars: int = 8_000

    # ── Ops ────────────────────────────────────────────────────────────────
    env: Literal["dev", "prod", "test"] = "dev"
    log_level: str = "INFO"
    log_json: bool = False

    @field_validator(
        "google_api_key",
        "groq_api_key",
        "anthropic_api_key",
        "tavily_api_key",
        "postgres_url",
        mode="before",
    )
    @classmethod
    def _blank_is_unset(cls, v: object) -> object:
        # `GOOGLE_API_KEY=` in a .env file means "not configured", not "empty key".
        return None if isinstance(v, str) and not v.strip() else v

    @model_validator(mode="after")
    def _defaults(self) -> Settings:
        if not self.model.strip():
            self.model = DEFAULT_MODELS[self.provider]
        if self.max_tokens <= 0:
            self.max_tokens = DEFAULT_MAX_TOKENS[self.provider]
        self.docs_dir = resolve_project_path(self.docs_dir, is_file=False)
        self.sqlite_path = resolve_project_path(self.sqlite_path, is_file=True)
        return self

    @field_validator("approval_tools", "api_keys", "cors_origins", mode="before")
    @classmethod
    def _split_csv(cls, v: object) -> object:
        if isinstance(v, str):
            return [item.strip() for item in v.split(",") if item.strip()]
        return v

    @property
    def auth_enabled(self) -> bool:
        return bool(self.api_keys)

    @property
    def llm_api_key(self) -> SecretStr | None:
        """The API key for the selected provider, or None if it is not configured."""
        keys = {
            "gemini": self.google_api_key,
            "groq": self.groq_api_key,
            "anthropic": self.anthropic_api_key,
        }
        return keys[self.provider]

    def missing_key_message(self) -> str:
        env_var = KEY_ENV_VARS[self.provider]
        return (
            f"{env_var} is not set (ATLAS_PROVIDER={self.provider}). Create a key at "
            f"{KEY_URLS[self.provider]} and add {env_var}=... to your .env file."
        )


@lru_cache
def get_settings() -> Settings:
    return Settings()
