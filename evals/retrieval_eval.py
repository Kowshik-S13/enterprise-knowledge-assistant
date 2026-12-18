"""Retrieval evaluation: how often search puts the right section first, with no LLM involved.

    uv run --extra dense python -m evals.retrieval_eval

Each labelled query names the document and section(s) that answer it. For every retriever
configuration we report:

* **hit@1**: the right section is the first result;
* **hit@3**: it is somewhere in the top 3 (what the agent usually reads);
* **MRR**: mean reciprocal rank, 1/rank of the first right result (0 if not in the top 5).

Measuring retrieval separately from answers shows *where* a RAG system fails: a wrong answer
with the right passage retrieved is a generation problem; without it, a retrieval problem.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

from atlas.config import get_settings
from atlas.observability import configure_logging
from atlas.rag import HybridRetriever, SearchHit

ROOT = Path(__file__).parent
CONFIGS: dict[str, dict[str, bool]] = {
    "bm25": {"dense": False, "rerank": False},
    "bm25+rerank": {"dense": False, "rerank": True},
    "hybrid": {"dense": True, "rerank": False},
    "hybrid+rerank": {"dense": True, "rerank": True},
}
console = Console()


def load_queries() -> list[dict[str, Any]]:
    lines = (ROOT / "retrieval_dataset.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def is_relevant(hit: SearchHit, case: dict[str, Any]) -> bool:
    section = hit.chunk.section.lower()
    return hit.chunk.source == case["source"] and any(
        s.lower() in section for s in case["sections"]
    )


def evaluate(retriever: HybridRetriever, cases: list[dict[str, Any]], k: int = 5) -> dict[str, Any]:
    hit1 = hit3 = 0
    reciprocal = 0.0
    misses: list[dict[str, Any]] = []
    for case in cases:
        hits = retriever.search(case["query"], top_k=k)
        rank = next((i + 1 for i, h in enumerate(hits) if is_relevant(h, case)), None)
        hit1 += rank == 1
        hit3 += rank is not None and rank <= 3
        reciprocal += 1 / rank if rank else 0.0
        if rank != 1:
            top = hits[0].chunk if hits else None
            misses.append(
                {
                    "query": case["query"],
                    "rank": rank,
                    "top_result": f"{top.source} > {top.section}" if top else None,
                }
            )
    n = len(cases)
    return {"hit@1": hit1 / n, "hit@3": hit3 / n, "mrr": reciprocal / n, "misses": misses}


def main(args: argparse.Namespace) -> int:
    configure_logging("WARNING")
    settings = get_settings()
    cases = load_queries()
    results: dict[str, Any] = {}
    for name in args.configs.split(","):
        flags = CONFIGS[name]
        retriever = HybridRetriever.from_directory(
            settings.docs_dir,
            settings.chunk_size,
            settings.chunk_overlap,
            dense=flags["dense"],
            embedding_model=settings.embedding_model,
            rerank=flags["rerank"],
            rerank_model=settings.rerank_model,
        )
        if retriever.mode != name:  # a model could not be loaded; don't report a fake result
            console.print(f"[yellow]{name}: unavailable (got {retriever.mode})[/yellow]")
            continue
        results[name] = evaluate(retriever, cases)

    table = Table(title=f"Retrieval evaluation ({len(cases)} labelled queries)")
    for col in ("configuration", "hit@1", "hit@3", "MRR"):
        table.add_column(col)
    for name, r in results.items():
        table.add_row(name, f"{r['hit@1']:.0%}", f"{r['hit@3']:.0%}", f"{r['mrr']:.3f}")
    console.print(table)
    for name, r in results.items():
        for miss in r["misses"]:
            console.print(
                f"[dim]{name}: {miss['query']!r} -> rank {miss['rank']} "
                f"(top: {miss['top_result']})[/dim]"
            )

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out = ROOT / "results" / f"retrieval-{stamp}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    console.print(f"[dim]saved {out}[/dim]")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs", default=",".join(CONFIGS), help="comma-separated configs")
    raise SystemExit(main(parser.parse_args()))
