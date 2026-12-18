"""The MCP server, exercised through a real MCP client connected in memory (no subprocess)."""

from __future__ import annotations

from typing import Any

from mcp.client.client import Client

from atlas.config import Settings
from atlas.mcp_server import build_mcp_server
from atlas.rag import HybridRetriever


def text_of(result: Any) -> str:
    return "".join(getattr(part, "text", "") for part in result.content)


async def test_lists_only_read_only_tools(settings: Settings, retriever: HybridRetriever) -> None:
    async with Client(build_mcp_server(settings, retriever)) as client:
        tools = await client.list_tools()
    names = sorted(t.name for t in tools.tools)
    # web_search and save_memory need approval and a user identity: not exposed here.
    assert names == ["calculator", "search_documents"]
    search = next(t for t in tools.tools if t.name == "search_documents")
    assert "query" in search.input_schema["properties"]


async def test_tools_return_the_same_results_as_the_agent(
    settings: Settings, retriever: HybridRetriever
) -> None:
    async with Client(build_mcp_server(settings, retriever)) as client:
        calc = await client.call_tool("calculator", {"expression": "12 * (61000 + 1800)"})
        docs = await client.call_tool("search_documents", {"query": "NR-200 warranty", "top_k": 2})
    assert "753,600" in text_of(calc) or "753600" in text_of(calc)
    assert 'source="product-nr200.md' in text_of(docs)


async def test_resources_and_prompts(settings: Settings, retriever: HybridRetriever) -> None:
    async with Client(build_mcp_server(settings, retriever)) as client:
        index = await client.read_resource("docs://index")
        doc = await client.read_resource("docs://product-nr200.md")
        prompt = await client.get_prompt("answer_with_citations", {"question": "PTO days?"})
    index_text = "".join(getattr(c, "text", "") for c in index.contents)
    assert "employee-handbook.md" in index_text and "Parental Leave" in index_text
    assert "E-217" in "".join(getattr(c, "text", "") for c in doc.contents)
    rendered = "".join(getattr(m.content, "text", "") for m in prompt.messages)
    assert "search_documents" in rendered and "PTO days?" in rendered
