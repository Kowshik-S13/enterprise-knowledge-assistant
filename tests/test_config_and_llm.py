"""Configuration, LLM factory and search-backend wiring (no network calls)."""

from __future__ import annotations

from pathlib import Path

import pytest
from langchain_core.exceptions import ModelAPIError, ModelInvalidRequestError, ModelRateLimitError
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from typer.testing import CliRunner

from atlas.cli import app as cli_app
from atlas.config import Settings
from atlas.llm import (
    GROQ_BASE_URL,
    PLACEHOLDER_KEY,
    SERVER_SIDE_FALLBACK_BETA,
    build_chat_model,
    build_summarizer_model,
    describe_llm_error,
    is_transient_llm_error,
)
from atlas.tools.search import (
    DuckDuckGoBackend,
    SearchResult,
    TavilyBackend,
    format_results,
    make_search_backend,
)


def make_settings(**overrides: object) -> Settings:
    values: dict[str, object] = {"provider": "anthropic", "anthropic_api_key": "sk-ant-test"}
    values.update(overrides)
    return Settings(_env_file=None, **values)  # type: ignore[call-arg, arg-type]


@pytest.fixture(autouse=True)
def _no_llm_keys_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("GOOGLE_API_KEY", "GEMINI_API_KEY", "GROQ_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(name, raising=False)


def test_default_provider_is_free_gemini() -> None:
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    assert s.provider == "gemini"
    assert s.model == "gemini-flash-lite-latest"
    assert s.max_tokens == 16_000
    assert s.llm_api_key is None
    assert "GOOGLE_API_KEY" in s.missing_key_message()
    assert "aistudio.google.com" in s.missing_key_message()


def test_provider_defaults_and_overrides() -> None:
    groq = Settings(_env_file=None, provider="groq", GROQ_API_KEY="gsk-test")  # type: ignore[call-arg]
    assert groq.model == "llama-3.3-70b-versatile"
    assert groq.max_tokens == 2_048  # free tier counts max_tokens toward tokens-per-minute
    assert groq.llm_api_key is not None
    custom = make_settings(provider="groq", model="openai/gpt-oss-120b", max_tokens=4000)
    assert (custom.model, custom.max_tokens) == ("openai/gpt-oss-120b", 4000)
    gemini = Settings(_env_file=None, GEMINI_API_KEY="g-test")  # type: ignore[call-arg]
    assert gemini.llm_api_key is not None  # GEMINI_API_KEY works as well as GOOGLE_API_KEY


def test_gemini_model_configuration() -> None:
    s = Settings(_env_file=None, GOOGLE_API_KEY="g-test")  # type: ignore[call-arg]
    model = build_chat_model(s)
    assert isinstance(model, ChatGoogleGenerativeAI)
    assert model.model == "gemini-flash-lite-latest"
    assert model.max_output_tokens == 16_000
    assert model.google_api_key is not None
    assert model.google_api_key.get_secret_value() == "g-test"
    assert model.streaming is True


def test_gemini_without_a_key_still_builds() -> None:
    # The app and CLI must start without a key (doc search, health checks); calls then fail
    # with a clear message instead of a crash at startup.
    model = build_chat_model(Settings(_env_file=None))  # type: ignore[call-arg]
    assert isinstance(model, ChatGoogleGenerativeAI)
    assert model.google_api_key is not None
    assert model.google_api_key.get_secret_value() == PLACEHOLDER_KEY


def test_groq_model_configuration() -> None:
    s = Settings(_env_file=None, provider="groq", GROQ_API_KEY="gsk-test")  # type: ignore[call-arg]
    model = build_chat_model(s)
    assert isinstance(model, ChatOpenAI)
    assert model.model_name == "llama-3.3-70b-versatile"
    assert model.openai_api_base == GROQ_BASE_URL
    assert model.max_tokens == 2_048
    assert model.streaming is True and model.stream_usage is True
    summarizer = build_summarizer_model(s)
    assert isinstance(summarizer, ChatOpenAI) and summarizer.max_tokens == 2_048


def test_transient_errors_are_retried_and_others_are_not() -> None:
    assert is_transient_llm_error(ModelRateLimitError("slow down"))
    assert is_transient_llm_error(ModelAPIError("overloaded"))
    assert not is_transient_llm_error(ModelInvalidRequestError("bad request"))
    assert not is_transient_llm_error(ValueError("not an LLM error"))


def test_llm_errors_map_to_helpful_messages() -> None:
    no_key = Settings(_env_file=None)  # type: ignore[call-arg]
    status, message = describe_llm_error(no_key, ModelAPIError("x"))
    assert status == 503 and "GOOGLE_API_KEY" in message
    keyed = Settings(_env_file=None, GOOGLE_API_KEY="g-test")  # type: ignore[call-arg]
    assert describe_llm_error(keyed, ModelRateLimitError("x"))[0] == 503
    bad_key = ModelInvalidRequestError("400 API key not valid. Please pass a valid API key.")
    assert describe_llm_error(keyed, bad_key) == (503, "LLM credentials are missing or invalid")
    assert describe_llm_error(keyed, ModelAPIError("boom"))[0] == 502


def test_cli_explains_a_missing_key(monkeypatch: pytest.MonkeyPatch) -> None:
    # Ignore any developer .env so the test never calls a real API.
    monkeypatch.setattr("atlas.cli.get_settings", lambda: Settings(_env_file=None))  # type: ignore[call-arg]
    result = CliRunner().invoke(cli_app, ["ask", "hello"])
    assert result.exit_code == 2
    assert "GOOGLE_API_KEY" in result.output


def test_csv_env_lists(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ATLAS_APPROVAL_TOOLS", "web_search, calculator")
    monkeypatch.setenv("ATLAS_API_KEYS", "k1,k2")
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    assert s.approval_tools == ["web_search", "calculator"]
    assert s.api_keys == ["k1", "k2"] and s.auth_enabled


def test_blank_secrets_mean_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    monkeypatch.setenv("TAVILY_API_KEY", "  ")
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    assert s.anthropic_api_key is None and s.tavily_api_key is None


def test_main_model_configuration() -> None:
    model = build_chat_model(make_settings())
    assert model.model == "claude-opus-5-5"  # type: ignore[attr-defined]
    assert model.reasoning_effort == "medium"  # type: ignore[attr-defined]
    assert model.thinking == {"type": "adaptive", "display": "summarized"}  # type: ignore[attr-defined]
    assert model.betas == [SERVER_SIDE_FALLBACK_BETA]  # type: ignore[attr-defined]
    assert model.model_kwargs == {"fallbacks": "default"}  # type: ignore[attr-defined]
    assert model.streaming is True  # type: ignore[attr-defined]


def test_fallback_is_skipped_for_models_without_it() -> None:
    model = build_chat_model(make_settings(model="claude-haiku-5-5"))
    assert not model.betas  # type: ignore[attr-defined]
    assert "fallbacks" not in model.model_kwargs  # type: ignore[attr-defined]
    disabled = build_chat_model(make_settings(refusal_fallback=False))
    assert not disabled.betas  # type: ignore[attr-defined]


def test_summarizer_uses_low_effort() -> None:
    assert build_summarizer_model(make_settings()).reasoning_effort == "low"  # type: ignore[attr-defined]


def test_search_backend_selection() -> None:
    assert make_search_backend(make_settings(search_backend="none")) is None
    assert isinstance(make_search_backend(make_settings()), DuckDuckGoBackend)
    tavily = make_search_backend(make_settings(TAVILY_API_KEY="tvly-test"))
    assert isinstance(tavily, TavilyBackend)
    with pytest.raises(ValueError, match="TAVILY_API_KEY"):
        make_search_backend(make_settings(search_backend="tavily"))


def test_format_results_wraps_untrusted_content() -> None:
    out = format_results("q", [SearchResult("Title", "https://x.example", "snippet")], 1000)
    assert out.startswith('<search_results query="q">') and out.endswith("</search_results>")
    assert "No web results" in format_results("q", [], 1000)


def test_cli_search_docs() -> None:
    result = CliRunner().invoke(cli_app, ["search-docs", "NR-200 warranty", "--top-k", "2"])
    assert result.exit_code == 0, result.output
    assert "product-nr200.md" in result.output


def test_paths_resolve_from_any_folder(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:

    from atlas.config import PROJECT_ROOT

    # Started from another folder (e.g. a parent VS Code workspace), the project still finds
    # its documents and its database folder.
    monkeypatch.delenv("ATLAS_DOCS_DIR", raising=False)
    monkeypatch.delenv("ATLAS_SQLITE_PATH", raising=False)
    monkeypatch.chdir(tmp_path)
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    assert s.docs_dir == PROJECT_ROOT / "data" / "docs"
    assert s.sqlite_path == PROJECT_ROOT / "data" / "atlas.db"
    # A folder that exists where you run keeps its usual, relative meaning ...
    (tmp_path / "data" / "docs").mkdir(parents=True)
    assert Settings(_env_file=None).docs_dir == Path("data/docs")  # type: ignore[call-arg]
    # ... and absolute paths are never changed.
    elsewhere = tmp_path / "elsewhere"
    assert Settings(_env_file=None, docs_dir=elsewhere).docs_dir == elsewhere  # type: ignore[call-arg]
