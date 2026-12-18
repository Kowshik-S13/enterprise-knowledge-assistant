"""Authentication and rate limiting.

Model: API keys identify *trusted clients* (your web backend, the Streamlit UI, a gateway).
The client forwards the end user's id in `X-User-Id`; threads and memories are scoped to it.
For a public deployment, replace `get_principal` with JWT/OIDC validation — nothing else in
the codebase needs to change.
"""

from __future__ import annotations

import hmac
import re
import time
from collections import deque
from dataclasses import dataclass
from typing import Annotated

from fastapi import Depends, Header, HTTPException, Request, status

from atlas.config import Settings

_USER_ID = re.compile(r"^[A-Za-z0-9_.@-]{1,64}$")
DEV_USER = "local-user"


@dataclass(frozen=True)
class Principal:
    user_id: str
    client: str  # which API key (by index) or "dev"


def _settings(request: Request) -> Settings:
    return request.app.state.settings


def get_principal(
    request: Request,
    x_api_key: Annotated[str | None, Header()] = None,
    x_user_id: Annotated[str | None, Header()] = None,
) -> Principal:
    settings = _settings(request)
    user_id = x_user_id or DEV_USER
    if not _USER_ID.match(user_id):
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "invalid X-User-Id header")

    if not settings.auth_enabled:
        return Principal(user_id=user_id, client="dev")

    if x_api_key:
        for i, key in enumerate(settings.api_keys):
            # Constant-time comparison avoids leaking key prefixes through timing.
            if hmac.compare_digest(x_api_key.encode(), key.encode()):
                return Principal(user_id=user_id, client=f"key-{i}")
    raise HTTPException(
        status.HTTP_401_UNAUTHORIZED,
        "missing or invalid API key",
        headers={"WWW-Authenticate": "ApiKey"},
    )


class SlidingWindowRateLimiter:
    """Per-principal sliding-window limiter (in-process).

    With several replicas, move this to Redis or enforce it at the API gateway.
    """

    def __init__(self, limit: int, window_s: float = 60.0) -> None:
        self.limit = limit
        self.window_s = window_s
        self._hits: dict[str, deque[float]] = {}

    def check(self, key: str) -> float | None:
        """Record a hit. Returns seconds to wait if the limit is exceeded, else None."""
        now = time.monotonic()
        hits = self._hits.setdefault(key, deque())
        while hits and now - hits[0] > self.window_s:
            hits.popleft()
        if len(hits) >= self.limit:
            return self.window_s - (now - hits[0])
        hits.append(now)
        return None


def rate_limited_principal(
    request: Request, principal: Annotated[Principal, Depends(get_principal)]
) -> Principal:
    limiter: SlidingWindowRateLimiter = request.app.state.rate_limiter
    retry_after = limiter.check(f"{principal.client}:{principal.user_id}")
    if retry_after is not None:
        raise HTTPException(
            status.HTTP_429_TOO_MANY_REQUESTS,
            "rate limit exceeded",
            headers={"Retry-After": str(max(1, int(retry_after)))},
        )
    return principal
