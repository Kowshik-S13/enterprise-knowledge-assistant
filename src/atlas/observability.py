"""Observability: structured logging + Prometheus metrics.

Tracing is handled by LangSmith with zero code: set `LANGSMITH_TRACING=true` and
`LANGSMITH_API_KEY` and every graph run, LLM call and tool call is traced.
"""

from __future__ import annotations

import logging
import sys
from typing import TextIO

import structlog
from prometheus_client import Counter, Histogram

# ── Metrics ─────────────────────────────────────────────────────────────────
HTTP_REQUESTS = Counter("atlas_http_requests_total", "HTTP requests", ["method", "route", "status"])
HTTP_LATENCY = Histogram("atlas_http_request_seconds", "HTTP request latency", ["method", "route"])
LLM_TOKENS = Counter("atlas_llm_tokens_total", "LLM tokens", ["model", "kind"])
LLM_CALLS = Counter("atlas_llm_calls_total", "LLM calls", ["model", "stop_reason"])
TOOL_CALLS = Counter("atlas_tool_calls_total", "Tool executions", ["tool", "status"])
TOOL_LATENCY = Histogram("atlas_tool_seconds", "Tool latency", ["tool"])
APPROVALS = Counter("atlas_approvals_total", "Human review decisions", ["tool", "action"])
COMPACTIONS = Counter("atlas_compactions_total", "Conversation compactions")


# ── Logging ─────────────────────────────────────────────────────────────────
def configure_logging(
    level: str = "INFO", json_logs: bool = False, stream: TextIO | None = None
) -> None:
    """Route stdlib and structlog logs through one formatter (stdout unless `stream` is given)."""
    shared: list[structlog.types.Processor] = [
        structlog.contextvars.merge_contextvars,  # request_id, thread_id ... bound per request
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        structlog.processors.StackInfoRenderer(),
    ]
    renderer: structlog.types.Processor = (
        structlog.processors.JSONRenderer() if json_logs else structlog.dev.ConsoleRenderer()
    )
    structlog.configure(
        processors=[*shared, structlog.stdlib.ProcessorFormatter.wrap_for_formatter],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )
    formatter = structlog.stdlib.ProcessorFormatter(
        foreign_pre_chain=shared,
        processors=[
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            structlog.processors.format_exc_info,
            renderer,
        ],
    )
    handler = logging.StreamHandler(stream or sys.stdout)
    handler.setFormatter(formatter)
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(level.upper())
    for noisy in ("httpx", "httpcore", "httpx2", "anthropic", "primp", "ddgs", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    return structlog.get_logger(name)
