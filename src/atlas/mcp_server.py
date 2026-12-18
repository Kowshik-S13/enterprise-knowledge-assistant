"""MCP server: the knowledge base and calculator as tools any MCP client can use.

The **Model Context Protocol (MCP)** is an open standard for connecting AI applications to
tools and data. Instead of every app writing its own integration, a tool is published once as
an MCP server, and any MCP client (Claude Desktop, Claude Code, IDEs, other agents) can
discover and call it. An MCP server offers three kinds of things:

* **tools**: functions the model can call (here: `search_documents`, `calculator`);
* **resources**: read-only data the client can load (here: the list of documents and each
  document's text);
* **prompts**: reusable prompt templates (here: "answer with citations").

Run it over stdio, which is how desktop clients launch local servers:

    uv run atlas mcp

Only read-only capabilities are exposed. `web_search` and `save_memory` need a human approval
and a user identity, which belong to the agent service, not to a shared tool server.
"""

from __future__ import annotations

from mcp.server.mcpserver import MCPServer

from atlas.config import Settings
from atlas.rag import HybridRetriever
from atlas.tools.calculator import calculator as calculator_tool
from atlas.tools.documents import build_document_tool


def build_mcp_server(settings: Settings, retriever: HybridRetriever) -> MCPServer:
    """Create the MCP server around an already-built retriever."""
    documents = build_document_tool(retriever, settings.max_tool_output_chars)
    sources = sorted({c.source for c in retriever.chunks})

    server = MCPServer(
        name="northwind-knowledge",
        title="Northwind knowledge base",
        instructions=(
            "Search Northwind Robotics' internal documents (handbook, security policy, product "
            "specs, financials) and do exact arithmetic. Cite sources as [file.md]."
        ),
    )

    @server.tool(title="Search internal documents")
    def search_documents(query: str, top_k: int = 4) -> str:
        """Search Northwind's internal documents. Returns passages with their source file."""
        return str(documents.invoke({"query": query, "top_k": max(1, min(top_k, 8))}))

    @server.tool(title="Calculator")
    def calculator(expression: str) -> str:
        """Evaluate an arithmetic expression exactly, e.g. "(53.1 - 46.8) / 46.8 * 100"."""
        return str(calculator_tool.invoke({"expression": expression}))

    @server.resource("docs://index", title="Document index", mime_type="text/plain")
    def document_index() -> str:
        """Every document in the knowledge base with its sections."""
        lines: list[str] = []
        for source in sources:
            sections = sorted({c.section for c in retriever.chunks if c.source == source})
            lines.append(source)
            lines.extend(f"  - {s}" for s in sections if s)
        return "\n".join(lines)

    @server.resource("docs://{name}", title="Document text", mime_type="text/markdown")
    def document_text(name: str) -> str:
        """The full text of one document, e.g. docs://product-nr200.md."""
        if name not in sources:
            raise ValueError(f"unknown document {name!r}; see docs://index")
        return (settings.docs_dir / name).read_text(encoding="utf-8")

    @server.prompt(title="Answer with citations")
    def answer_with_citations(question: str) -> str:
        """A prompt that tells the model to answer from the knowledge base and cite it."""
        return (
            "Answer the question using only the Northwind knowledge base. Call "
            "search_documents first, use the calculator for any arithmetic, cite every fact "
            "as [file.md], and say plainly if the documents don't contain the answer.\n\n"
            f"Question: {question}"
        )

    return server
