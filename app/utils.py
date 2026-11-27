"""Small, dependency-free helpers shared across the application."""

from __future__ import annotations

import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit, urlunsplit

MASK = "******"
_SENSITIVE_QUERY_KEYS = {
    "token",
    "access_token",
    "auth",
    "api_key",
    "apikey",
    "key",
    "password",
    "pass",
    "pwd",
    "secret",
}
_UNSAFE_FILENAME = re.compile(r"[^A-Za-z0-9._-]+")


def utcnow() -> datetime:
    """Naive UTC timestamp (all database timestamps are stored in UTC)."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


def isoformat_z(value: datetime | None) -> str | None:
    if value is None:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def sanitize_filename(value: str, *, fallback: str = "file") -> str:
    """Convert an arbitrary string into a safe single path component."""
    normalized = unicodedata.normalize("NFKD", value or "")
    normalized = normalized.encode("ascii", "ignore").decode("ascii")
    cleaned = _UNSAFE_FILENAME.sub("_", normalized).strip("._-")
    return (cleaned or fallback)[:80]


def ascii_safe(value: str, *, fallback: str = "Unknown") -> str:
    """OpenCV's putText only renders ASCII reliably."""
    try:
        value.encode("ascii")
        return value
    except UnicodeEncodeError:
        return fallback


def _host_port(parts) -> str:  # type: ignore[no-untyped-def]
    host = parts.hostname or ""
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    try:
        port = parts.port
    except ValueError:
        port = None
    if port:
        return f"{host}:{port}"
    return host


def split_url_credentials(url: str) -> tuple[str, str | None, str | None]:
    """Return ``(url_without_credentials, username, password)``.

    Non-network URLs such as ``device:0`` are returned unchanged.
    """
    try:
        parts = urlsplit(url)
    except ValueError:
        return url, None, None

    if not parts.username and not parts.password:
        return url, None, None

    base = urlunsplit((parts.scheme, _host_port(parts), parts.path, parts.query, parts.fragment))
    username = unquote(parts.username) if parts.username else None
    password = unquote(parts.password) if parts.password else None
    return base, username, password


def inject_credentials(url: str, username: str | None, password: str | None) -> str:
    """Insert URL-encoded credentials into a network URL."""
    if not username and not password:
        return url

    try:
        parts = urlsplit(url)
    except ValueError:
        return url

    if parts.scheme not in {"rtsp", "rtsps", "http", "https"}:
        return url

    userinfo = quote(username or "", safe="")
    if password:
        userinfo = f"{userinfo}:{quote(password, safe='')}"
    if not userinfo:
        return url

    netloc = f"{userinfo}@{_host_port(parts)}"
    return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))


def mask_url(url: str) -> str:
    """Redact passwords and common secret query parameters for API output/logs."""
    if not url:
        return url

    try:
        parts = urlsplit(url)
    except ValueError:
        return MASK

    if parts.scheme not in {"rtsp", "rtsps", "http", "https"}:
        return url

    netloc = _host_port(parts)
    if parts.username:
        user = quote(parts.username, safe="")
        netloc = f"{user}:{MASK}@{netloc}" if parts.password else f"{user}@{netloc}"

    query = parts.query
    if query:
        pairs = []
        for pair in query.split("&"):
            key = pair.split("=", 1)[0].lower()
            if key in _SENSITIVE_QUERY_KEYS:
                pairs.append(f"{pair.split('=', 1)[0]}={MASK}")
            else:
                pairs.append(pair)
        query = "&".join(pairs)

    return urlunsplit((parts.scheme, netloc, parts.path, query, parts.fragment))


def resolve_within(base: Path, candidate: str | Path) -> Path:
    """Resolve ``candidate`` and guarantee it stays inside ``base``."""
    base_resolved = base.expanduser().resolve()
    path = Path(candidate)
    if not path.is_absolute():
        path = base_resolved / path
    resolved = path.expanduser().resolve()
    if resolved != base_resolved and base_resolved not in resolved.parents:
        raise ValueError("Path escapes the allowed directory")
    return resolved


def safe_relative_path(value: str) -> str:
    """Normalize a stored relative path to POSIX separators."""
    return value.replace("\\", "/").lstrip("/")


def clamp(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(maximum, value))
