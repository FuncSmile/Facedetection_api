"""Asynchronous webhook dispatcher for detection events.

When an organization has a ``webhook_url`` configured, the dispatcher sends a
JSON payload for every actionable detection (VERIFIED, UNKNOWN_ALERT,
BLACKLIST_ALERT).  Dispatching runs in a background thread so that the camera
worker is never blocked by slow HTTP endpoints.

Payload schema (POST, ``Content-Type: application/json``)::

    {
        "event_type":     "VERIFIED" | "UNKNOWN_ALERT" | "BLACKLIST_ALERT",
        "organization_id": 1,
        "camera_id":       3,
        "location_name":  "Pintu Masuk",
        "subject_name":   "Muhamad Fadli" | null,
        "subject_id":      42 | null,
        "status_tag":     "ACTIVE" | null,
        "metadata_json":  "{...}" | null,
        "confidence_score": 0.87,
        "timestamp":      "2026-01-15T10:30:00Z"
    }

Design notes
------------
* The module has **no** mandatory dependency on ``httpx`` or ``requests``.  It
  tries ``httpx`` first (already in requirements for FastAPI), then falls back
  to the stdlib ``urllib.request``.  If neither works the event is logged and
  silently dropped — webhook delivery is best-effort.
* Errors are logged but never propagated to the caller so the camera worker
  stays stable.
* A lightweight bounded queue prevents memory growth if the target is down.
"""

from __future__ import annotations

import json
import logging
import queue
import threading
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from urllib.parse import urlsplit

logger = logging.getLogger(__name__)

_MAX_QUEUE_SIZE = 500
_TIMEOUT_SECONDS = 10


@dataclass(frozen=True, slots=True)
class WebhookEvent:
    """Immutable event payload ready for JSON serialization."""

    event_type: str
    organization_id: int
    camera_id: int
    location_name: str
    subject_name: str | None
    subject_id: int | None
    status_tag: str | None
    metadata_json: str | None
    confidence_score: float
    timestamp: str


def _isoformat_z(value: datetime | None = None) -> str:
    """UTC ISO-8601 with ``Z`` suffix."""
    if value is None:
        value = datetime.now(timezone.utc)
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def build_event(
    *,
    event_type: str,
    organization_id: int,
    camera_id: int,
    location_name: str,
    subject_name: str | None = None,
    subject_id: int | None = None,
    status_tag: str | None = None,
    metadata_json: str | None = None,
    confidence_score: float = 0.0,
    detected_at: datetime | None = None,
) -> WebhookEvent:
    """Create a ``WebhookEvent`` with sane defaults."""
    return WebhookEvent(
        event_type=event_type,
        organization_id=organization_id,
        camera_id=camera_id,
        location_name=location_name,
        subject_name=subject_name,
        subject_id=subject_id,
        status_tag=status_tag,
        metadata_json=metadata_json,
        confidence_score=round(max(0.0, min(1.0, float(confidence_score))), 4),
        timestamp=_isoformat_z(detected_at),
    )


# ---------------------------------------------------------------------------
# HTTP delivery helpers (httpx preferred, stdlib fallback)
# ---------------------------------------------------------------------------
def _safe_url(url: str) -> str:
    """Return ``scheme://host:port`` so webhook secrets never reach the logs."""
    try:
        parts = urlsplit(url)
        if not parts.hostname:
            return "<invalid-url>"
        host = parts.hostname
        if parts.port:
            host = f"{host}:{parts.port}"
        return f"{parts.scheme or '?'}://{host}"
    except ValueError:
        return "<invalid-url>"


def _post_httpx(url: str, payload: dict, client=None) -> None:  # type: ignore[no-untyped-def]
    if client is not None:
        response = client.post(url, json=payload)
        response.raise_for_status()
        return

    import httpx  # noqa: PLC0415 — lazy import keeps startup fast

    with httpx.Client(timeout=_TIMEOUT_SECONDS, follow_redirects=False) as own_client:
        response = own_client.post(url, json=payload)
        response.raise_for_status()


def _post_stdlib(url: str, payload: dict) -> None:
    import urllib.request  # noqa: PLC0415

    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=_TIMEOUT_SECONDS) as resp:  # noqa: S310
        _ = resp.read()


def _post(url: str, payload: dict, client=None) -> None:  # type: ignore[no-untyped-def]
    """POST JSON to *url*, trying httpx first then falling back to stdlib."""
    try:
        _post_httpx(url, payload, client)
    except ImportError:
        _post_stdlib(url, payload)


# ---------------------------------------------------------------------------
# Background dispatcher
# ---------------------------------------------------------------------------
class EventDispatcher:
    """Best-effort webhook sender running in a single daemon thread.

    Usage::

        dispatcher = EventDispatcher()
        dispatcher.start()
        dispatcher.dispatch("https://hooks.example.com/alert", event)
        # ...
        dispatcher.shutdown()
    """

    def __init__(
        self,
        *,
        max_queue_size: int = _MAX_QUEUE_SIZE,
        workers: int = 2,
    ) -> None:
        self._queue: queue.Queue[tuple[str, WebhookEvent] | None] = queue.Queue(
            maxsize=max_queue_size,
        )
        self._worker_count = max(1, int(workers))
        self._threads: list[threading.Thread] = []
        self._started = False

    # -- lifecycle -----------------------------------------------------------
    def start(self) -> None:
        if self._started:
            return
        self._threads = [
            threading.Thread(
                target=self._worker,
                name=f"event-dispatcher-{index + 1}",
                daemon=True,
            )
            for index in range(self._worker_count)
        ]
        self._started = True
        for thread in self._threads:
            thread.start()
        logger.info("Event dispatcher started with %s worker(s)", self._worker_count)

    def shutdown(self) -> None:
        if not self._started:
            return
        for _ in self._threads:
            self._queue.put(None)  # one sentinel per worker
        for thread in self._threads:
            thread.join(timeout=_TIMEOUT_SECONDS + 2.0)
        self._threads = []
        self._started = False
        logger.info("Event dispatcher stopped")

    # -- public API ----------------------------------------------------------
    def dispatch(self, webhook_url: str, event: WebhookEvent) -> None:
        """Enqueue an event for delivery.  Drops silently if the queue is full."""
        if not webhook_url or not self._started:
            return
        try:
            self._queue.put_nowait((webhook_url, event))
        except queue.Full:
            logger.warning(
                "Event dispatcher queue full — dropping %s event for org %s",
                event.event_type,
                event.organization_id,
            )

    # -- worker loop ---------------------------------------------------------
    def _worker(self) -> None:
        # Reuse one HTTP client so TLS/connection setup is not repeated for
        # every detection.  httpx is optional; the stdlib path still works.
        client = None
        try:
            import httpx  # noqa: PLC0415

            client = httpx.Client(
                timeout=_TIMEOUT_SECONDS,
                follow_redirects=False,
            )
        except Exception:  # noqa: BLE001 - fall back to urllib when httpx is unusable
            logger.debug("httpx client unavailable; using stdlib webhook delivery")
            client = None

        try:
            while True:
                item = self._queue.get()
                if item is None:
                    break
                url, event = item
                try:
                    _post(url, asdict(event), client)
                    logger.debug(
                        "Webhook delivered: %s -> %s (org=%s, cam=%s)",
                        event.event_type,
                        _safe_url(url),
                        event.organization_id,
                        event.camera_id,
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "Webhook delivery failed: %s -> %s: %s",
                        event.event_type,
                        _safe_url(url),
                        exc,
                    )
        finally:
            if client is not None:
                client.close()


# ---------------------------------------------------------------------------
# Module-level singleton (lazy, started via lifespan)
# ---------------------------------------------------------------------------
_dispatcher: EventDispatcher | None = None
_dispatcher_lock = threading.Lock()


def get_event_dispatcher() -> EventDispatcher:
    global _dispatcher
    if _dispatcher is None:
        with _dispatcher_lock:
            if _dispatcher is None:
                _dispatcher = EventDispatcher()
    return _dispatcher
