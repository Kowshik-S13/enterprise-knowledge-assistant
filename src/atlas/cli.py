"""Command-line interface.

atlas chat                 interactive chat with streaming + approval prompts
atlas ask "question"       one-shot question (--image photo.png to attach; --auto-approve)
atlas serve                run the HTTP API
atlas search-docs "query"  debug the retriever
atlas mcp                  serve the knowledge base and calculator over MCP (stdio)
atlas memories             show what the assistant remembers about a user
"""

from __future__ import annotations

import asyncio
import base64
import json
import sys
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table

from atlas.approval import DecisionIn
from atlas.config import get_settings
from atlas.llm import LLM_ERRORS, describe_llm_error
from atlas.observability import configure_logging
from atlas.service import AgentService, ServiceError

app = typer.Typer(
    add_completion=False,
    help=(
        "Enterprise Knowledge Assistant - LangGraph agent with tools, memory and "
        "human-in-the-loop approval."
    ),
)
console = Console()


def _setup() -> None:
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if sys.platform == "win32" and reconfigure:  # let the Windows console print UTF-8
        reconfigure(encoding="utf-8")
    settings = get_settings()
    configure_logging("WARNING", settings.log_json)


def _require_llm_key() -> None:
    settings = get_settings()
    if settings.llm_api_key is None:
        console.print(f"[red]{settings.missing_key_message()}[/red]")
        raise typer.Exit(code=2)


async def _ask_decisions(pending: list[dict[str, Any]], auto_approve: bool) -> list[DecisionIn]:
    decisions: list[DecisionIn] = []
    for req in pending:
        args = json.dumps(req["args"], ensure_ascii=False)
        console.print(
            Panel(
                f"[bold]{req['tool']}[/bold]({args})\n[dim]{req['risk']}[/dim]",
                title="Approval required",
                border_style="yellow",
            )
        )
        if auto_approve:
            console.print("[yellow]auto-approved[/yellow]")
            decisions.append(DecisionIn(tool_call_id=req["tool_call_id"], action="approve"))
            continue
        choice = await asyncio.to_thread(
            Prompt.ask, "[a]pprove / [e]dit / [r]eject", choices=["a", "e", "r"], default="a"
        )
        if choice == "a":
            decisions.append(DecisionIn(tool_call_id=req["tool_call_id"], action="approve"))
        elif choice == "e":
            raw = await asyncio.to_thread(Prompt.ask, "New arguments (JSON)", default=args)
            decisions.append(
                DecisionIn(tool_call_id=req["tool_call_id"], action="edit", args=json.loads(raw))
            )
        else:
            reason = await asyncio.to_thread(Prompt.ask, "Reason", default="Not approved")
            decisions.append(
                DecisionIn(tool_call_id=req["tool_call_id"], action="reject", reason=reason)
            )
    return decisions


async def _render(events: AsyncIterator[dict[str, Any]]) -> dict[str, Any]:
    """Print a stream of service events; return the final `done` payload."""
    in_reasoning = in_text = False
    final: dict[str, Any] = {}
    async for ev in events:
        kind, data = ev["event"], ev["data"]
        if kind == "reasoning":
            if not in_reasoning:
                console.print("\n[dim italic]thinking…[/dim italic]")
                in_reasoning = True
            console.print(f"[dim]{data['text']}[/dim]", end="")
        elif kind == "token":
            if not in_text:
                console.print("\n[bold cyan]assistant>[/bold cyan] ", end="")
                in_text = True
            console.print(data["text"], end="", markup=False, highlight=False)
        elif kind == "handoff":
            in_reasoning = in_text = False
            console.print(f"\n[yellow]⇢ supervisor → {data['to']}[/yellow]", end=" ")
            console.print(data["task"].split("] ", 1)[-1], style="dim", markup=False)
        elif kind == "tool_call":
            in_reasoning = in_text = False
            console.print(f"\n[magenta]→ {data['name']}[/magenta]({json.dumps(data['args'])})")
        elif kind == "tool_result":
            colour = "green" if data["status"] == "success" else "red"
            preview = data["preview"].replace("\n", " ")[:160]
            console.print(f"[{colour}]← {data['name']}[/{colour}] [dim]{preview}[/dim]")
        elif kind == "done":
            final = data
    console.print()
    usage = final.get("usage", {})
    if usage:
        console.print(
            f"[dim]tokens in={usage.get('input_tokens')} out={usage.get('output_tokens')} "
            f"cached={usage.get('cache_read_tokens')}[/dim]"
        )
    return final


async def _turn(
    service: AgentService,
    thread_id: str,
    user: str,
    message: str,
    auto_approve: bool,
    images: list[str] | None = None,
) -> None:
    final = await _render(service.stream_run(thread_id, user, message, images or []))
    while final.get("status") == "awaiting_approval":
        decisions = await _ask_decisions(final["pending_approvals"], auto_approve)
        final = await _render(service.stream_resume(thread_id, user, decisions))


@app.command()
def chat(
    user: str = typer.Option("local-user", help="User id (memories are per user)."),
    thread: str | None = typer.Option(None, help="Resume an existing thread id."),
) -> None:
    """Interactive chat in the terminal."""
    _setup()
    _require_llm_key()

    async def main() -> None:
        async with AgentService.create(get_settings()) as service:
            thread_id = thread or await service.create_thread(user)
            console.print(
                Panel(
                    f"thread [bold]{thread_id}[/bold] · user [bold]{user}[/bold]\n"
                    "Type a question. Commands: /new  /memories  /quit",
                    title="Knowledge Assistant",
                    border_style="cyan",
                )
            )
            while True:
                try:
                    message = await asyncio.to_thread(
                        console.input, "\n[bold green]you>[/bold green] "
                    )
                except (EOFError, KeyboardInterrupt):
                    break
                message = message.strip()
                if not message:
                    continue
                if message in ("/quit", "/exit"):
                    break
                if message == "/new":
                    thread_id = await service.create_thread(user)
                    console.print(f"[dim]new thread {thread_id}[/dim]")
                    continue
                if message == "/memories":
                    for m in await service.list_memories(user):
                        console.print(f"• {m['content']} [dim]({m['category']})[/dim]")
                    continue
                try:
                    await _turn(service, thread_id, user, message, auto_approve=False)
                except ServiceError as exc:
                    console.print(f"[red]{exc}[/red]")
                except LLM_ERRORS as exc:  # e.g. a free-tier rate limit: keep the chat open
                    console.print(f"[red]{describe_llm_error(get_settings(), exc)[1]}[/red]")

    asyncio.run(main())


@app.command()
def ask(
    question: str,
    user: str = typer.Option("local-user"),
    auto_approve: bool = typer.Option(False, help="Approve every tool call (non-interactive)."),
    image: list[Path] | None = typer.Option(  # noqa: B008 - typer's documented pattern
        None, "--image", exists=True, dir_okay=False, help="Attach an image (repeatable)."
    ),
) -> None:
    """Ask one question and print the answer."""
    _setup()
    _require_llm_key()
    images = [base64.b64encode(p.read_bytes()).decode("ascii") for p in image or []]

    async def main() -> None:
        async with AgentService.create(get_settings()) as service:
            thread_id = await service.create_thread(user)
            try:
                await _turn(service, thread_id, user, question, auto_approve, images)
            except ServiceError as exc:
                console.print(f"[red]{exc}[/red]")
                raise typer.Exit(code=2) from exc

    asyncio.run(main())


@app.command()
def serve(
    host: str = "127.0.0.1",
    port: int = 8000,
    reload: bool = False,
) -> None:
    """Run the HTTP API (OpenAPI docs at /docs)."""
    import uvicorn

    uvicorn.run("atlas.api.app:create_app", factory=True, host=host, port=port, reload=reload)


@app.command("mcp")
def mcp_server() -> None:
    """Run the MCP server over stdio (Claude Desktop, Claude Code, IDEs, other agents)."""
    from atlas.mcp_server import build_mcp_server
    from atlas.rag import HybridRetriever

    s = get_settings()
    configure_logging("WARNING", s.log_json, stream=sys.stderr)  # stdout carries the protocol
    retriever = HybridRetriever.from_directory(
        s.docs_dir,
        s.chunk_size,
        s.chunk_overlap,
        s.dense_retrieval,
        s.embedding_model,
        rerank=s.rerank,
        rerank_model=s.rerank_model,
    )
    build_mcp_server(s, retriever).run("stdio")


@app.command("search-docs")
def search_docs(query: str, top_k: int = 4) -> None:
    """Show what the document retriever returns for a query."""
    _setup()
    from atlas.rag import HybridRetriever

    s = get_settings()
    retriever = HybridRetriever.from_directory(
        s.docs_dir,
        s.chunk_size,
        s.chunk_overlap,
        s.dense_retrieval,
        s.embedding_model,
        rerank=s.rerank,
        rerank_model=s.rerank_model,
    )
    table = Table(
        "score", "bm25", "dense", "rerank", "source", "text", title=f"{query!r} ({retriever.mode})"
    )
    for hit in retriever.search(query, top_k=top_k):
        table.add_row(
            f"{hit.score:.4f}",
            str(hit.bm25_rank or "-"),
            str(hit.dense_rank or "-"),
            "-" if hit.rerank_score is None else f"{hit.rerank_score:.2f}",
            f"{hit.chunk.source}\n[dim]{hit.chunk.section}[/dim]",
            hit.chunk.text[:220].replace("\n", " "),
        )
    console.print(table)


@app.command()
def memories(user: str = typer.Option("local-user")) -> None:
    """List what the assistant remembers about a user."""
    _setup()

    async def main() -> None:
        async with AgentService.create(get_settings()) as service:
            items = await service.list_memories(user)
            if not items:
                console.print("[dim]No memories yet.[/dim]")
            for m in items:
                console.print(Markdown(f"- **{m['category']}** — {m['content']} `({m['id']})`"))

    asyncio.run(main())


if __name__ == "__main__":
    app()
