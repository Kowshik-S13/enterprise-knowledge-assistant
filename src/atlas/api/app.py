"""FastAPI application factory.

Run locally:   uvicorn atlas.api.app:create_app --factory --reload
"""

from __future__ import annotations

import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager

import structlog
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from atlas import __version__
from atlas.api.routes import ops, router
from atlas.api.security import SlidingWindowRateLimiter
from atlas.config import Settings, get_settings
from atlas.llm import LLM_ERRORS, describe_llm_error
from atlas.observability import HTTP_LATENCY, HTTP_REQUESTS, configure_logging, get_logger
from atlas.service import AgentService, ServiceError

log = get_logger(__name__)

ServiceFactory = Callable[[Settings], AbstractAsyncContextManager[AgentService]]


def create_app(
    settings: Settings | None = None, service_factory: ServiceFactory | None = None
) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level, settings.log_json)
    factory: ServiceFactory = service_factory or AgentService.create

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if settings.llm_api_key is None and settings.env != "test":
            log.warning("llm_key_missing", detail=settings.missing_key_message())
        if not settings.auth_enabled:
            log.warning("API authentication is DISABLED (set ATLAS_API_KEYS in production)")
        async with factory(settings) as service:
            app.state.service = service
            log.info("atlas_started", provider=settings.provider, model=settings.model)
            yield
        log.info("atlas_stopped")

    app = FastAPI(
        title="Enterprise Knowledge Assistant API",
        version=__version__,
        description="LangGraph agent with tools, memory and human-in-the-loop approval.",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.rate_limiter = SlidingWindowRateLimiter(settings.rate_limit_per_minute)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Content-Type", "X-API-Key", "X-User-Id", "X-Request-Id"],
    )

    @app.middleware("http")
    async def request_context(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(request_id=request_id)
        start = time.perf_counter()
        route = request.url.path
        try:
            response = await call_next(request)
        except Exception:
            log.exception("unhandled_error", path=route)
            response = JSONResponse(
                {"error": {"code": "internal_error", "message": "internal server error"}},
                status_code=500,
            )
        elapsed = time.perf_counter() - start
        if (matched := request.scope.get("route")) is not None:
            route = getattr(matched, "path", route)  # template path keeps metric cardinality low
        HTTP_REQUESTS.labels(request.method, route, str(response.status_code)).inc()
        HTTP_LATENCY.labels(request.method, route).observe(elapsed)
        response.headers["X-Request-Id"] = request_id
        if route not in ("/healthz", "/readyz", "/metrics"):
            log.info(
                "http_request",
                method=request.method,
                path=route,
                status=response.status_code,
                ms=round(elapsed * 1000, 1),
            )
        return response

    @app.exception_handler(ServiceError)
    async def service_error(_: Request, exc: ServiceError) -> JSONResponse:
        code = type(exc).__name__.removesuffix("Error").lower() or "error"
        return JSONResponse(
            {"error": {"code": code, "message": str(exc)}}, status_code=exc.status_code
        )

    async def llm_error(_: Request, exc: Exception) -> JSONResponse:
        # Upstream failures are the LLM provider's, not the client's: 502/503, never a 500.
        status_code, message = describe_llm_error(settings, exc)
        log.error("llm_error", error_type=type(exc).__name__, detail=str(exc)[:500])
        return JSONResponse(
            {"error": {"code": "llm_unavailable", "message": message}},
            status_code=status_code,
            headers={"Retry-After": "10"} if status_code == 503 else None,
        )

    for error_type in LLM_ERRORS:
        app.add_exception_handler(error_type, llm_error)

    @app.exception_handler(HTTPException)
    async def http_error(_: Request, exc: HTTPException) -> JSONResponse:
        return JSONResponse(
            {"error": {"code": f"http_{exc.status_code}", "message": exc.detail}},
            status_code=exc.status_code,
            headers=exc.headers,
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            {"error": {"code": "validation_error", "message": str(exc.errors()[:3])}},
            status_code=422,
        )

    app.include_router(ops)
    app.include_router(router)
    return app
