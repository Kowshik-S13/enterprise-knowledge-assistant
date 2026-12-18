"""HTTP routes. Thin: validate input, call AgentService, shape output."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Request, Response, status
from fastapi.responses import PlainTextResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from sse_starlette.sse import EventSourceResponse

from atlas import __version__
from atlas.api.schemas import (
    ApprovalRequest,
    CreateThreadRequest,
    ErrorResponse,
    Memory,
    MessageRequest,
    RunResponse,
    ThreadCreated,
    ThreadDetail,
    ThreadSummary,
)
from atlas.api.security import Principal, get_principal, rate_limited_principal
from atlas.observability import get_logger
from atlas.service import AgentService, ServiceError

log = get_logger(__name__)

router = APIRouter(prefix="/v1", responses={404: {"model": ErrorResponse}})
ops = APIRouter(tags=["ops"])


def get_service(request: Request) -> AgentService:
    return request.app.state.service


ServiceDep = Annotated[AgentService, Depends(get_service)]
PrincipalDep = Annotated[Principal, Depends(get_principal)]
# LLM-backed endpoints are rate limited; cheap reads are not.
LimitedPrincipalDep = Annotated[Principal, Depends(rate_limited_principal)]


# ── threads ──────────────────────────────────────────────────────────────────
@router.post("/threads", response_model=ThreadCreated, status_code=201, tags=["threads"])
async def create_thread(
    principal: PrincipalDep,
    service: ServiceDep,
    body: CreateThreadRequest | None = None,
) -> ThreadCreated:
    thread_id = await service.create_thread(principal.user_id, body.title if body else None)
    return ThreadCreated(thread_id=thread_id)


@router.get("/threads", response_model=list[ThreadSummary], tags=["threads"])
async def list_threads(
    principal: PrincipalDep,
    service: ServiceDep,
) -> list[dict[str, Any]]:
    return await service.list_threads(principal.user_id)


@router.get("/threads/{thread_id}", response_model=ThreadDetail, tags=["threads"])
async def get_thread(
    thread_id: str,
    principal: PrincipalDep,
    service: ServiceDep,
) -> dict[str, Any]:
    return await service.get_thread(thread_id, principal.user_id)


@router.delete("/threads/{thread_id}", status_code=204, tags=["threads"])
async def delete_thread(
    thread_id: str,
    principal: PrincipalDep,
    service: ServiceDep,
) -> Response:
    await service.delete_thread(thread_id, principal.user_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


# ── runs ─────────────────────────────────────────────────────────────────────
@router.post(
    "/threads/{thread_id}/messages",
    response_model=RunResponse,
    tags=["runs"],
    summary="Send a message. Returns the reply, or pending tool approvals.",
)
async def send_message(
    thread_id: str,
    body: MessageRequest,
    principal: LimitedPrincipalDep,
    service: ServiceDep,
) -> Any:
    user = principal.user_id
    if body.stream:
        return await _sse(service.stream_run(thread_id, user, body.message, body.images))
    result = await service.run(thread_id, user, body.message, body.images)
    return result.to_dict()


@router.post(
    "/threads/{thread_id}/approvals",
    response_model=RunResponse,
    tags=["runs"],
    summary="Approve, edit or reject the pending tool calls and resume the run.",
)
async def submit_approvals(
    thread_id: str,
    body: ApprovalRequest,
    principal: LimitedPrincipalDep,
    service: ServiceDep,
) -> Any:
    if body.stream:
        return await _sse(service.stream_resume(thread_id, principal.user_id, body.decisions))
    result = await service.resume(thread_id, principal.user_id, body.decisions)
    return result.to_dict()


async def _sse(events: AsyncIterator[dict[str, Any]]) -> EventSourceResponse:
    """Start the stream before returning, so validation errors become proper HTTP errors."""
    first = await anext(events)  # raises ServiceError -> 4xx JSON response

    async def gen() -> AsyncIterator[dict[str, str]]:
        yield {"event": first["event"], "data": json.dumps(first["data"])}
        try:
            async for ev in events:
                yield {"event": ev["event"], "data": json.dumps(ev["data"], default=str)}
        except ServiceError as exc:
            yield {"event": "error", "data": json.dumps({"message": str(exc)})}
        except Exception:
            log.exception("stream_failed")
            yield {"event": "error", "data": json.dumps({"message": "internal error"})}

    return EventSourceResponse(gen(), ping=15)


# ── memories ─────────────────────────────────────────────────────────────────
@router.get("/memories", response_model=list[Memory], tags=["memory"])
async def list_memories(
    principal: PrincipalDep,
    service: ServiceDep,
) -> list[dict[str, str]]:
    return await service.list_memories(principal.user_id)


@router.delete("/memories/{memory_id}", status_code=204, tags=["memory"])
async def delete_memory(
    memory_id: str,
    principal: PrincipalDep,
    service: ServiceDep,
) -> Response:
    if not await service.delete_memory(principal.user_id, memory_id):
        raise _not_found("memory not found")
    return Response(status_code=status.HTTP_204_NO_CONTENT)


def _not_found(message: str) -> ServiceError:
    err = ServiceError(message)
    err.status_code = 404
    return err


# ── ops ──────────────────────────────────────────────────────────────────────
@ops.get("/healthz")
async def healthz() -> dict[str, str]:
    """Liveness: the process is up."""
    return {"status": "ok", "version": __version__}


@ops.get("/readyz")
async def readyz(request: Request, response: Response) -> dict[str, Any]:
    """Readiness: dependencies are configured and the service can take traffic."""
    settings = request.app.state.settings
    service: AgentService | None = getattr(request.app.state, "service", None)
    checks = {
        "service": service is not None,
        "llm_credentials": settings.llm_api_key is not None or settings.env == "test",
        "knowledge_base": bool(service and service.retriever.chunks),
    }
    ready = all(checks.values())
    if not ready:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return {"ready": ready, "checks": checks}


@ops.get("/metrics", response_class=PlainTextResponse)
async def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
