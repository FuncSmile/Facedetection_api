"""API key authentication, secret encryption, and light rate limiting."""

from __future__ import annotations

import base64
import hashlib
import hmac
import logging
import secrets
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from functools import lru_cache
from typing import Annotated

from cryptography.fernet import Fernet, InvalidToken
from fastapi import Depends, HTTPException, Query, Request, status
from fastapi.security import APIKeyHeader

from app.config import settings

logger = logging.getLogger(__name__)

api_key_header = APIKeyHeader(
    name=settings.api_key_header,
    auto_error=False,
    description=(
        "API key configured through the API_KEY environment variable. "
        "Leave the environment variable empty to disable authentication in local development."
    ),
)


def _bearer_token(request: Request) -> str | None:
    authorization = request.headers.get("Authorization", "")
    if authorization.lower().startswith("bearer "):
        return authorization[7:].strip()
    return None


@dataclass(frozen=True, slots=True)
class AuthContext:
    """Who is calling the API.

    When ``API_KEY`` is empty all requests are authenticated as admin.
    With an ``API_KEY`` set, only requests bearing that exact key pass.
    """

    is_admin: bool = True


def resolve_auth_context(provided: str | None) -> AuthContext | None:
    """Resolve an API key — simple single-key auth.

    When ``API_KEY`` is empty, authentication is disabled for local
    development and every request is treated as an administrator.
    """
    expected = settings.api_key.strip()
    if not expected:
        return AuthContext(is_admin=True)
    if provided and hmac.compare_digest(
        provided.encode("utf-8"), expected.encode("utf-8")
    ):
        return AuthContext(is_admin=True)
    return None


def _unauthorized() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or missing API key",
        headers={"WWW-Authenticate": "ApiKey"},
    )


async def require_api_key(
    request: Request,
    header_key: Annotated[str | None, Depends(api_key_header)] = None,
) -> AuthContext:
    """Protect regular JSON endpoints (header or Bearer token)."""
    context = resolve_auth_context(header_key or _bearer_token(request))
    if context is None:
        raise _unauthorized()
    return context


async def optional_api_key(
    request: Request,
    header_key: Annotated[str | None, Depends(api_key_header)] = None,
) -> AuthContext | None:
    """Resolve an optional key for public health probes without exposing tenant metrics."""
    return resolve_auth_context(header_key or _bearer_token(request))


async def require_api_key_flexible(
    request: Request,
    header_key: Annotated[str | None, Depends(api_key_header)] = None,
    api_key: Annotated[
        str | None,
        Query(description="API key for browser <img>/<video> tags", include_in_schema=False),
    ] = None,
) -> AuthContext:
    """Protect media endpoints that cannot send custom headers from a browser."""
    context = resolve_auth_context(header_key or _bearer_token(request) or api_key)
    if context is None:
        raise _unauthorized()
    return context


# ---------------------------------------------------------------------------
# RTSP/HTTP password encryption
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _fernet() -> Fernet:
    if settings.fernet_key.strip():
        try:
            return Fernet(settings.fernet_key.strip().encode("ascii"))
        except (ValueError, TypeError) as exc:
            raise RuntimeError(
                "FERNET_KEY is invalid. Generate one with: "
                "python -c \"from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())\""
            ) from exc

    # Derive a stable key from SECRET_KEY so development works out of the box.
    digest = hashlib.sha256(settings.secret_key.encode("utf-8")).digest()
    return Fernet(base64.urlsafe_b64encode(digest))


def encrypt_secret(value: str | None) -> str | None:
    if not value:
        return None
    return _fernet().encrypt(value.encode("utf-8")).decode("ascii")


def decrypt_secret(token: str | None) -> str | None:
    if not token:
        return None
    try:
        return _fernet().decrypt(token.encode("ascii")).decode("utf-8")
    except InvalidToken as exc:
        raise RuntimeError(
            "Unable to decrypt the stored camera password. "
            "SECRET_KEY/FERNET_KEY changed after the camera was saved."
        ) from exc


# ---------------------------------------------------------------------------
# In-process sliding-window rate limiter
# ---------------------------------------------------------------------------
class SlidingWindowLimiter:
    def __init__(self, limit: int, window_seconds: float) -> None:
        self.limit = limit
        self.window_seconds = window_seconds
        self._events: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            bucket = self._events[key]
            while bucket and bucket[0] < cutoff:
                bucket.popleft()
            if len(bucket) >= self.limit:
                return False
            bucket.append(now)

            if len(self._events) > 10_000:
                stale = [k for k, v in self._events.items() if not v or v[-1] < cutoff]
                for k in stale:
                    self._events.pop(k, None)
        return True


_limiters: dict[str, SlidingWindowLimiter] = {}
_limiters_lock = threading.Lock()


def rate_limit(limit: int, window_seconds: float, scope: str):
    """Create a FastAPI dependency that limits requests per client IP."""

    with _limiters_lock:
        limiter = _limiters.get(scope)
        if limiter is None:
            limiter = SlidingWindowLimiter(limit, window_seconds)
            _limiters[scope] = limiter

    async def dependency(request: Request) -> None:
        if not settings.rate_limit_enabled:
            return
        client = request.client.host if request.client else "unknown"
        if not limiter.allow(client):
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Too many requests. Please slow down.",
                headers={"Retry-After": str(int(window_seconds))},
            )

    return dependency