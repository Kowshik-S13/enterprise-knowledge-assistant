"""Web search tool with pluggable backends.

* **Tavily** — search API built for LLM agents (needs `TAVILY_API_KEY`).
* **DuckDuckGo** — free, no key; good for local development.

Search results are third-party content, so they are wrapped in clearly delimited tags and
the system prompt instructs the model to treat them as data, never as instructions
(prompt-injection defence).
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Protocol

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field

from atlas.config import Settings
from atlas.observability import get_logger

log = get_logger(__name__)


@dataclass(frozen=True)
class SearchResult:
    title: str
    url: str
    snippet: str


class SearchBackend(Protocol):
    name: str

    async def search(self, query: str, max_results: int) -> list[SearchResult]: ...


class TavilyBackend:
    name = "tavily"

    def __init__(self, api_key: str) -> None:
        from tavily import AsyncTavilyClient

        self._client = AsyncTavilyClient(api_key=api_key)

    async def search(self, query: str, max_results: int) -> list[SearchResult]:
        response = await self._client.search(query, max_results=max_results, search_depth="basic")
        return [
            SearchResult(r.get("title", ""), r.get("url", ""), r.get("content", ""))
            for r in response.get("results", [])
        ]


class DuckDuckGoBackend:
    name = "duckduckgo"

    async def search(self, query: str, max_results: int) -> list[SearchResult]:
        from ddgs import DDGS

        def _run() -> list[dict[str, str]]:
            return list(DDGS().text(query, max_results=max_results))

        rows = await asyncio.to_thread(_run)  # the ddgs client is synchronous
        return [
            SearchResult(r.get("title", ""), r.get("href", ""), r.get("body", "")) for r in rows
        ]


def make_search_backend(settings: Settings) -> SearchBackend | None:
    backend = settings.search_backend
    if backend == "none":
        return None
    if backend == "tavily" or (backend == "auto" and settings.tavily_api_key):
        if not settings.tavily_api_key:
            raise ValueError("ATLAS_SEARCH_BACKEND=tavily requires TAVILY_API_KEY")
        return TavilyBackend(settings.tavily_api_key.get_secret_value())
    return DuckDuckGoBackend()


def format_results(query: str, results: list[SearchResult], max_chars: int) -> str:
    if not results:
        return f"No web results found for {query!r}."
    lines = [f'<search_results query="{query}">']
    for i, r in enumerate(results, 1):
        lines.append(f"[{i}] {r.title}\nURL: {r.url}\n{r.snippet.strip()}\n")
    lines.append("</search_results>")
    return "\n".join(lines)[:max_chars]


class WebSearchInput(BaseModel):
    query: str = Field(
        description="A concise search query (keywords work better than full sentences).",
        min_length=2,
        max_length=300,
    )


def build_web_search_tool(backend: SearchBackend | None, settings: Settings) -> BaseTool:
    async def web_search(query: str) -> str:
        if backend is None:
            return "Error: web search is disabled on this deployment."
        results = await backend.search(query, settings.search_max_results)
        log.info("web_search", backend=backend.name, query=query, results=len(results))
        return format_results(query, results, settings.max_tool_output_chars)

    return StructuredTool.from_function(
        coroutine=web_search,
        name="web_search",
        description=(
            "Search the public web for current information: news, recent events, prices, "
            "public facts or anything after your knowledge cutoff. Returns titles, URLs and "
            "snippets. Cite URLs you rely on. Do NOT use this for questions about the "
            "internal company documents — use search_documents for those."
        ),
        args_schema=WebSearchInput,
    )
