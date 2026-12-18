"""Evaluation harness: runs the real agent over a labelled dataset and scores it.

    python -m evals.run_evals                     # deterministic checks only
    python -m evals.run_evals --judge             # + LLM-as-judge grading
    python -m evals.run_evals --only fleet_quote,pure_math --concurrency 2

Checks per case
* tool selection — every expected tool was called; no forbidden tool was requested
* answer         — regexes that must / must not match the final answer
* judge (opt.)   — a second model grades correctness, groundedness, helpfulness (1-5)

Also reports latency, tokens and estimated cost, and exits non-zero below --min-pass-rate so it
can gate a release in CI (it calls the real API, so run it nightly or on demand, not per push).
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import re
import statistics
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field
from rich.console import Console
from rich.table import Table

from atlas.approval import DecisionIn
from atlas.config import Settings, get_settings
from atlas.llm import build_chat_model
from atlas.observability import configure_logging
from atlas.service import AgentService

ROOT = Path(__file__).parent
console = Console()

# USD per million tokens: (input, output, cache read). Cache writes are billed slightly above
# input, so treat the totals as estimates.
PRICES: dict[str, tuple[float, float, float]] = {
    "claude-opus-5-5": (4.0, 20.0, 0.20),
    "claude-sonnet-5-5": (2.0, 10.0, 0.10),
    "claude-haiku-5-5": (0.10, 0.50, 0.01),
}
JUDGE_MODEL = "claude-sonnet-5-5"  # used when ATLAS_PROVIDER=anthropic

JUDGE_PROMPT = """\
You are grading an AI assistant's answer for an internal company knowledge assistant.

<question>{question}</question>
<evidence>
{evidence}
</evidence>
<answer>{answer}</answer>

Score each dimension from 1 (bad) to 5 (excellent):
- correctness: is the answer factually right given the evidence?
- groundedness: is every claim supported by the evidence (no invented facts)? If the evidence
  does not contain the answer, the best answer says so.
- helpfulness: is it direct, complete and appropriately concise?
Give a one-sentence rationale."""


class Grade(BaseModel):
    correctness: int = Field(ge=1, le=5)
    groundedness: int = Field(ge=1, le=5)
    helpfulness: int = Field(ge=1, le=5)
    rationale: str


def load_cases(only: set[str] | None) -> list[dict[str, Any]]:
    cases = [
        json.loads(line)
        for line in (ROOT / "dataset.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return [c for c in cases if not only or c["id"] in only]


def build_judge(settings: Settings) -> Any:
    """LLM-as-judge on the same provider as the agent, returning a validated `Grade`."""
    if settings.provider == "anthropic":
        model = build_chat_model(
            settings, model=JUDGE_MODEL, effort="low", max_tokens=4_000, streaming=False
        )
        return model.with_structured_output(Grade, method="json_schema")
    # Groq's open models handle tool-style structured output more reliably than JSON schema.
    method = "function_calling" if settings.provider == "groq" else "json_schema"
    return build_chat_model(settings, streaming=False).with_structured_output(Grade, method=method)


def estimate_cost(model: str, usage: dict[str, int]) -> float:
    prices = PRICES.get(model)
    if prices is None:  # Gemini / Groq free tiers cost nothing (paid tiers aren't tracked)
        return 0.0
    inp, out, cached = prices
    uncached = usage["input_tokens"] - usage["cache_read_tokens"]
    return (
        uncached * inp + usage["cache_read_tokens"] * cached + usage["output_tokens"] * out
    ) / 1e6


async def run_case(
    service: AgentService, case: dict[str, Any], judge: Any | None, model: str
) -> dict[str, Any]:
    user = f"eval-{case['id']}"
    forbidden = set(case.get("forbidden_tools", []))
    thread = await service.create_thread(user)
    start = time.perf_counter()
    images = [
        base64.b64encode((ROOT / path).read_bytes()).decode("ascii")
        for path in case.get("images", [])
    ]
    result = await service.run(thread, user, case["question"], images)
    for _ in range(5):  # auto-review: approve everything except forbidden tools
        if result.status != "awaiting_approval":
            break
        decisions = [
            DecisionIn(
                tool_call_id=p["tool_call_id"],
                action="reject" if p["tool"] in forbidden else "approve",
                reason="forbidden in this evaluation" if p["tool"] in forbidden else None,
            )
            for p in result.pending_approvals
        ]
        result = await service.resume(thread, user, decisions)
    latency = time.perf_counter() - start

    answer = result.reply or ""
    used = [c.name for c in result.tool_calls]
    missing_tools = [t for t in case.get("expected_tools", []) if t not in used]
    forbidden_used = [t for t in used if t in forbidden]
    failed_must = [p for p in case.get("must_match", []) if not re.search(p, answer, re.M)]
    failed_must_not = [p for p in case.get("must_not_match", []) if re.search(p, answer, re.M)]

    row: dict[str, Any] = {
        "id": case["id"],
        "category": case.get("category", ""),
        "tools_used": used,
        "tools_ok": not missing_tools and not forbidden_used,
        "answer_ok": not failed_must and not failed_must_not,
        "missing_tools": missing_tools,
        "forbidden_tools_requested": forbidden_used,
        "failed_patterns": failed_must + [f"NOT {p}" for p in failed_must_not],
        "latency_s": round(latency, 2),
        "usage": result.usage,
        "cost_usd": round(estimate_cost(model, result.usage), 5),
        "answer": answer,
    }
    row["passed"] = row["tools_ok"] and row["answer_ok"]

    if judge is not None:
        thread_view = await service.get_thread(thread, user)
        # The judge sees only text, so tell it which facts came from an attached image.
        image_note = (
            "\n---\n[note] The user attached an image. Details the assistant read from it "
            "(such as an error code, model or quantity) are not in the tool output above."
            if images
            else ""
        )
        evidence = "\n---\n".join(
            f"[{m['name']}] {m['content']}" for m in thread_view["messages"] if m["role"] == "tool"
        )
        try:
            grade: Grade = await judge.ainvoke(
                JUDGE_PROMPT.format(
                    question=case["question"],
                    evidence=(evidence or "(no tool output)") + image_note,
                    answer=answer,
                )
            )
            row["judge"] = grade.model_dump()
        except Exception as exc:  # a judge failure shouldn't sink the whole run
            row["judge"] = {"error": str(exc)}
    return row


async def main(args: argparse.Namespace) -> int:
    settings = get_settings().model_copy(update={"persistence": "memory"})
    configure_logging("WARNING")
    if settings.llm_api_key is None:
        console.print(f"[red]{settings.missing_key_message()}[/red]")
        return 2

    cases = load_cases(set(args.only.split(",")) if args.only else None)
    judge = build_judge(settings) if args.judge else None

    semaphore = asyncio.Semaphore(args.concurrency)
    async with AgentService.create(settings) as service:

        async def guarded(case: dict[str, Any]) -> dict[str, Any]:
            async with semaphore:
                console.print(f"[dim]running {case['id']}…[/dim]")
                try:
                    return await run_case(service, case, judge, settings.model)
                except Exception as exc:
                    return {"id": case["id"], "passed": False, "error": repr(exc)}
                finally:
                    # Free tiers limit requests per minute; spacing cases out avoids 429s.
                    await asyncio.sleep(args.delay)

        rows = await asyncio.gather(*(guarded(c) for c in cases))

    _print_report(rows, judged=judge is not None)
    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out_file = out_dir / f"run-{stamp}.json"
    out_file.write_text(
        json.dumps(
            {
                "provider": settings.provider,
                "model": settings.model,
                "effort": settings.effort if settings.provider == "anthropic" else None,
                "rows": rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    console.print(f"[dim]saved {out_file}[/dim]")

    pass_rate = sum(r["passed"] for r in rows) / max(len(rows), 1)
    return 0 if pass_rate >= args.min_pass_rate else 1


def _print_report(rows: list[dict[str, Any]], judged: bool) -> None:
    table = Table(title="Enterprise Knowledge Assistant evaluation")
    for col in ["case", "pass", "tools", "answer", "latency", "tokens in/out", "cost $"]:
        table.add_column(col)
    if judged:
        table.add_column("judge c/g/h")
    for r in rows:
        if "error" in r:
            table.add_row(r["id"], "[red]ERROR[/red]", r["error"][:60], "", "", "", "")
            continue
        cells = [
            r["id"],
            "[green]✓[/green]" if r["passed"] else "[red]✗[/red]",
            "✓" if r["tools_ok"] else f"✗ {r['missing_tools'] or r['forbidden_tools_requested']}",
            "✓" if r["answer_ok"] else f"✗ {r['failed_patterns']}"[:40],
            f"{r['latency_s']}s",
            f"{r['usage']['input_tokens']}/{r['usage']['output_tokens']}",
            f"{r['cost_usd']:.4f}",
        ]
        if judged:
            j = r.get("judge", {})
            cells.append(
                "err"
                if "error" in j
                else f"{j.get('correctness')}/{j.get('groundedness')}/{j.get('helpfulness')}"
            )
        table.add_row(*cells)
    console.print(table)

    ok = [r for r in rows if "error" not in r]
    if not ok:
        return
    latencies = sorted(r["latency_s"] for r in ok)
    p95 = latencies[min(len(latencies) - 1, int(0.95 * len(latencies)))]
    console.print(
        f"pass rate [bold]{sum(r['passed'] for r in rows)}/{len(rows)}[/bold] · "
        f"tool selection {sum(r['tools_ok'] for r in ok)}/{len(ok)} · "
        f"latency p50 {statistics.median(latencies):.1f}s p95 {p95:.1f}s · "
        f"total cost ≈ ${sum(r['cost_usd'] for r in ok):.3f}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--judge", action="store_true", help="grade answers with an LLM judge")
    parser.add_argument("--only", help="comma-separated case ids")
    parser.add_argument("--concurrency", type=int, default=3)
    parser.add_argument(
        "--delay",
        type=float,
        default=0.0,
        help="seconds to pause after each case (free tiers: try --concurrency 1 --delay 20)",
    )
    parser.add_argument("--min-pass-rate", type=float, default=0.8)
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    sys.exit(asyncio.run(main(parser.parse_args())))
