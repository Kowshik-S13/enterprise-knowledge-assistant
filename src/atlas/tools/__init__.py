"""Tool registry.

The tool list is built once at startup, in a fixed order, and bound to the model for every
request. Keeping it stable matters: changing the tool set mid-conversation would invalidate
the prompt cache and the model's earlier thinking blocks.
"""

from __future__ import annotations

from langchain_core.tools import BaseTool

from atlas.config import Settings
from atlas.rag import HybridRetriever
from atlas.tools.calculator import calculator
from atlas.tools.documents import build_document_tool
from atlas.tools.memory import build_memory_tool
from atlas.tools.search import SearchBackend, build_web_search_tool


def build_tools(
    settings: Settings, retriever: HybridRetriever, search_backend: SearchBackend | None
) -> list[BaseTool]:
    return [
        build_document_tool(retriever, settings.max_tool_output_chars),
        calculator,
        build_web_search_tool(search_backend, settings),
        build_memory_tool(),
    ]


__all__ = ["build_tools"]
