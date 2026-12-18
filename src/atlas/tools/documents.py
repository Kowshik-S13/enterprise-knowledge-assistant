"""Document lookup tool: retrieval-augmented generation over the internal knowledge base."""

from __future__ import annotations

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field

from atlas.rag import HybridRetriever


class DocumentSearchInput(BaseModel):
    query: str = Field(
        description="What to look for in the internal documents. Use the key terms.",
        min_length=2,
        max_length=300,
    )
    top_k: int = Field(default=4, ge=1, le=8, description="How many passages to return.")


def build_document_tool(retriever: HybridRetriever, max_chars: int) -> BaseTool:
    def search_documents(query: str, top_k: int = 4) -> str:
        hits = retriever.search(query, top_k=top_k)
        if not hits:
            return (
                f"No internal documents matched {query!r}. Try different keywords, or say "
                "that the knowledge base does not cover it."
            )
        parts = [f'<documents query="{query}">']
        for hit in hits:
            c = hit.chunk
            section = f" § {c.section}" if c.section else ""
            parts.append(
                f'<document id="{c.id}" source="{c.source}{section}">\n{c.text}\n</document>'
            )
        parts.append("</documents>")
        return "\n".join(parts)[:max_chars]

    return StructuredTool.from_function(
        func=search_documents,
        name="search_documents",
        description=(
            "Search the internal company knowledge base (Northwind Robotics handbook, "
            "policies, product specs, financial reports). Returns the most relevant passages "
            "with their source ids. Always cite the source of facts you use, e.g. "
            "[handbook.md]. Search again with different keywords if the first results "
            "don't answer the question."
        ),
        args_schema=DocumentSearchInput,
    )
