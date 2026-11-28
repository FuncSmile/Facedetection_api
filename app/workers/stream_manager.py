"""Multi-threaded CCTV reader, inference dispatcher, and detection logger.

Architecture per camera:
    reader thread  -> keeps reading frames, draws overlays, handles reconnect
    shared executor -> runs YuNet + FaceNet512 (serialized by FaceEngine locks)

Inference runs in a shared executor rather than the reader thread so a slow
model never blocks frame reading (which would create RTSP latency). Only one
inference job per camera is in flight at a time; intermediate frames are dropped.

Multi-tenant additions
----------------------
* ``record_detection`` now resolves the ``event_type`` based on
  ``User.status_tag`` and ``Camera.alert_on_unknown``.
* When the camera's organization has a ``webhook_url``, events are dispatched
  asynchronously via ``EventDispatcher``.
"""

from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field

import cv2
import numpy as np
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from app.config import settings
from app.database import SessionLocal
from app.models import Camera, DetectionLog, User
from app.services import storage
from app.services.camera_source import display_camera_url, resolve_camera_url
from app.services.event_dispatcher import EventDispatcher, build_event, get_event_dispatcher
from app.services.face_engine import FaceEngine, FaceDetection, MatchResult
from app.services.video_source import open_capture
from app.utils import ascii_safe, utcnow

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Event-type resolution
# ---------------------------------------------------------------------------
def resolve_event_type(
    *,
    is_known: bool,
    status_tag: str | None,
    alert_on_unknown: bool,
) -> str:
    """Determine the event_type for a detection based on the multi-tenant spec.

    * ``BLACKLIST_ALERT`` — the subject's ``status_tag`` is ``BLACKLIST``.
    * ``UNKNOWN_ALERT``  — the face is unknown **and** the camera has
      ``alert_on_unknown=True``.
    * ``VERIFIED``       — normal recognised detection (default).
    """
    if is_known and status_tag and status_tag.upper() == "BLACKLIST":
        return "BLACKLIST_ALERT"
    if not is_known and alert_on_unknown:
        return "UNKNOWN_ALERT"
    return "VERIFIED"


class CooldownTracker:
    """Limit duplicate log rows for the same subject + camera."""

    def __init__(self) -> None:
        self._seen: dict[tuple[int, int | None], float] = {}
        self._lock = threading.Lock()

    def try_acquire(self, camera_id: int, subject_id: int | None, window_seconds: int) -> bool:
        if window_seconds <= 0:
            return True

        now = time.monotonic()
        key = (camera_id, subject_id)
        with self._lock:
            last = self._seen.get(key)
            if last is not None and (now - last) < window_seconds:
                return False
            self._seen[key] = now

            if len(self._seen) > 10_000:
                cutoff = now - max(window_seconds, 3600)
                stale = [item for item, timestamp in self._seen.items() if timestamp < cutoff]
                for item in stale:
                    self._seen.pop(item, None)
        return True

    def clear_camera(self, camera_id: int) -> None:
        with self._lock:
            for key in [key for key in self._seen if key[0] == camera_id]:
                self._seen.pop(key, None)


class CameraRuntime:
    """Mutable runtime state for one camera, safe to read from API threads."""

    def __init__(self, camera_id: int) -> None:
        self.camera_id = camera_id
        self.status = "stopped"
        self.ai_status = "idle"
        self.ai_error: str | None = None
        self.last_error: str | None = None
        self.last_frame_at = None
        self.last_detection_at = None
        self.fps = 0.0
        self.reconnects = 0
        self.detected_faces = 0
        self.detections_logged = 0
        self._lock = threading.RLock()

    def set_status(self, status: str, *, error: str | None = None) -> None:
        with self._lock:
            self.status = status
            if error is not None:
                self.last_error = error[:500]

    def clear_error(self) -> None:
        with self._lock:
            self.last_error = None

    def set_ai(self, status: str, error: str | None = None) -> None:
        with self._lock:
            self.ai_status = status
            self.ai_error = error[:500] if error else None

    def mark_frame(self, fps: float | None = None) -> None:
        with self._lock:
            self.last_frame_at = utcnow()
            if fps is not None:
                self.fps = round(fps, 2)

    def mark_reconnect(self) -> None:
        with self._lock:
            self.reconnects += 1
            self.ai_status = "idle"
            self.ai_error = None

    def mark_faces(self, count: int) -> None:
        with self._lock:
            self.detected_faces += count

    def mark_logged(self) -> None:
        with self._lock:
            self.last_detection_at = utcnow()
            self.detections_logged += 1

    def mark_stopped(self) -> None:
        with self._lock:
            self.status = "stopped"
            self.fps = 0.0

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "status": self.status,
                "ai_status": self.ai_status,
                "ai_error": self.ai_error,
                "last_error": self.last_error,
                "last_frame_at": self.last_frame_at,
                "last_detection_at": self.last_detection_at,
                "fps": self.fps,
                "reconnects": self.reconnects,
                "detected_faces": self.detected_faces,
                "detections_logged": self.detections_logged,
            }


@dataclass(slots=True)
class FaceResult:
    x: int
    y: int
    width: int
    height: int
    label: str
    is_known: bool
    score: float
    user_id: int | None


@dataclass(slots=True)
class _FrameStats:
    frames: int = 0
    window_start: float = field(default_factory=time.monotonic)


class CameraWorker(threading.Thread):
    def __init__(
        self,
        manager: "StreamManager",
        runtime: CameraRuntime,
        source_url: str,
        location_name: str,
        display_url: str,
        *,
        organization_id: int | None = None,
        alert_on_unknown: bool = False,
    ) -> None:
        super().__init__(name=f"camera-{runtime.camera_id}", daemon=True)
        self.manager = manager
        self.runtime = runtime
        self.camera_id = runtime.camera_id
        self._source_url = source_url
        self._location_name = location_name
        self._display_url = display_url
        self._organization_id = organization_id
        self._alert_on_unknown = alert_on_unknown

        self._stop_event = threading.Event()
        self._infer_inflight = threading.Event()
        self._infer_retry_at = 0.0

        self._jpeg_lock = threading.Lock()
        self._latest_jpeg: bytes | None = None
        self._last_encode_at = 0.0
        self._watch_lock = threading.Lock()
        self._watchers = 0

        self._results_lock = threading.Lock()
        self._last_results: list[FaceResult] = []
        self._frame_count = 0
        self._stats = _FrameStats()

    # ------------------------------------------------------------------
    # Public control / stream access
    # ------------------------------------------------------------------
    def stop(self) -> None:
        self._stop_event.set()

    def is_streaming(self) -> bool:
        return self.is_alive() and not self._stop_event.is_set()

    def add_watcher(self) -> None:
        with self._watch_lock:
            self._watchers += 1

    def remove_watcher(self) -> None:
        with self._watch_lock:
            self._watchers = max(0, self._watchers - 1)

    def latest_jpeg(self) -> bytes | None:
        with self._jpeg_lock:
            return self._latest_jpeg

    # ------------------------------------------------------------------
    # Reader loop
    # ------------------------------------------------------------------
    def run(self) -> None:
        delay = max(1, settings.reconnect_delay_seconds)
        first_attempt = True
        try:
            while not self._stop_event.is_set():
                self.runtime.set_status(
                    "starting" if first_attempt else "reconnecting",
                    error=None if first_attempt else self.runtime.last_error,
                )
                if not first_attempt:
                    self.runtime.mark_reconnect()

                try:
                    capture = open_capture(
                        self._source_url, settings.camera_open_timeout_ms
                    )
                except Exception as exc:  # noqa: BLE001 - keep the reconnect loop alive
                    logger.warning("Camera %s open error: %s", self.camera_id, exc)
                    capture = None

                if capture is None:
                    self.runtime.set_status(
                        "reconnecting",
                        error=(
                            "Could not open the stream. Check the camera power, IP, "
                            "credentials, and Wi-Fi network."
                        ),
                    )
                    self._stop_event.wait(delay)
                    first_attempt = False
                    continue

                connected = False
                self._stats = _FrameStats()
                try:
                    while not self._stop_event.is_set():
                        ok, frame = capture.read()
                        if not ok or frame is None or not frame.size:
                            raise RuntimeError("Camera frame read failed")

                        now = time.monotonic()
                        self._stats.frames += 1
                        fps: float | None = None
                        elapsed = now - self._stats.window_start
                        if elapsed >= 1.0:
                            fps = self._stats.frames / elapsed
                            self._stats.frames = 0
                            self._stats.window_start = now

                        if not connected:
                            connected = True
                            self.runtime.set_status("online")
                            self.runtime.clear_error()
                            logger.info(
                                "Camera %s is online (%s)",
                                self.camera_id,
                                self._display_url,
                            )

                        self.runtime.mark_frame(fps)
                        self._frame_count += 1

                        if self._frame_count % max(1, settings.frame_skip) == 0:
                            self._submit_inference(frame)

                        self._render(frame)
                        self._maybe_encode(frame, now)
                except Exception as exc:  # noqa: BLE001 - worker must never die
                    self.runtime.set_status("reconnecting", error=str(exc))
                    self.runtime.set_ai("idle")
                    self._set_results([])
                    # Drop the cached frame so viewers do not keep seeing a
                    # stale "online" image while the camera is reconnecting.
                    with self._jpeg_lock:
                        self._latest_jpeg = None
                    logger.warning("Camera %s read error: %s", self.camera_id, exc)
                finally:
                    capture.release()

                if self._stop_event.is_set():
                    break

                self._stop_event.wait(delay)
                first_attempt = False
        except Exception as exc:  # noqa: BLE001
            logger.exception("Camera worker %s crashed", self.camera_id)
            self.runtime.set_status("error", error=str(exc))
        finally:
            self.runtime.mark_stopped()
            self._set_results([])
            logger.info("Camera %s worker stopped", self.camera_id)

    # ------------------------------------------------------------------
    # Inference dispatch
    # ------------------------------------------------------------------
    def _submit_inference(self, frame: np.ndarray) -> None:
        if self._infer_inflight.is_set():
            return

        now = time.monotonic()
        if not self.manager.engine.ready:
            if self.manager.engine.error:
                self.runtime.set_ai("error", self.manager.engine.error)
            else:
                self.runtime.set_ai("loading")
            if now < self._infer_retry_at:
                return

        self._infer_inflight.set()
        try:
            future = self.manager.executor.submit(self._infer, frame.copy())
        except RuntimeError:
            self._infer_inflight.clear()
            return
        future.add_done_callback(self._inference_finished)

    def _inference_finished(self, future: Future) -> None:
        self._infer_inflight.clear()
        try:
            results = future.result()
        except Exception as exc:  # noqa: BLE001
            self._infer_retry_at = time.monotonic() + 10.0
            self.runtime.set_ai("error", str(exc))
            logger.warning("Camera %s inference failed: %s", self.camera_id, exc)
            return

        if results is None:
            return

        self.runtime.set_ai("ready")
        self.runtime.mark_faces(len(results))
        self._set_results(results)

    def _infer(self, frame: np.ndarray) -> list[FaceResult]:
        detections = self.manager.engine.detect(frame)
        results: list[FaceResult] = []

        for detection in detections:
            crop = self.manager.engine.crop_face(frame, detection)
            if crop is None:
                continue

            try:
                embedding = self.manager.engine.extract_embedding(crop)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Camera %s embedding failed: %s", self.camera_id, exc)
                continue

            # Matching is scoped to the camera's organization so one tenant can
            # never identify another tenant's enrolled subjects.
            match = self.manager.engine.store.match(
                embedding,
                organization_id=self._organization_id,
            )
            result = self._handle_match(crop, detection, match)
            results.append(result)

        return results

    def _handle_match(
        self,
        crop: np.ndarray,
        detection: FaceDetection,
        match: MatchResult,
    ) -> FaceResult:
        is_known = match.is_known
        if is_known:
            display_name = match.name or f"User {match.user_id}"
            label = f"{ascii_safe(display_name, fallback=f'User {match.user_id}')} {match.score:.2f}"
        else:
            label = f"Unknown {match.score:.2f}"

        # A security camera that alerts on unknown faces must still persist and
        # dispatch those events even when the global "log unknown" flag is off.
        should_log = is_known or settings.log_unknown_faces or self._alert_on_unknown
        if should_log:
            subject_id = match.user_id if is_known else None
            if self.manager.cooldown.try_acquire(
                self.camera_id,
                subject_id,
                settings.detection_cooldown_seconds,
            ):
                # One short-lived query returns both fields used below.
                status_tag, metadata_json = (
                    self._lookup_subject(subject_id) if subject_id else (None, None)
                )

                event_type = resolve_event_type(
                    is_known=is_known,
                    status_tag=status_tag,
                    alert_on_unknown=self._alert_on_unknown,
                )

                snapshot_path = self._save_snapshot(crop, is_known, subject_id)
                self.manager.record_detection(
                    camera_id=self.camera_id,
                    user_id=subject_id,
                    organization_id=self._organization_id,
                    camera_location=self._location_name,
                    score=match.score,
                    snapshot_path=snapshot_path,
                    is_known=is_known,
                    event_type=event_type,
                    status_tag=status_tag,
                    metadata_json=metadata_json,
                    subject_name=match.name,
                )
                self.runtime.mark_logged()

        return FaceResult(
            x=detection.x,
            y=detection.y,
            width=detection.width,
            height=detection.height,
            label=label,
            is_known=is_known,
            score=match.score,
            user_id=match.user_id,
        )

    def _lookup_subject(self, user_id: int) -> tuple[str | None, str | None]:
        """Read ``status_tag`` and ``metadata_json`` in one short-lived query."""
        try:
            with SessionLocal() as session:
                row = session.execute(
                    select(User.status_tag, User.metadata_json).where(User.id == user_id)
                ).one_or_none()
                return (row.status_tag, row.metadata_json) if row else (None, None)
        except Exception:  # noqa: BLE001
            return None, None

    def _save_snapshot(
        self,
        crop: np.ndarray,
        is_known: bool,
        user_id: int | None,
    ) -> str | None:
        if not settings.save_snapshots:
            return None
        if not is_known and not settings.save_unknown_snapshots:
            return None

        try:
            prefix = f"user_{user_id}" if user_id is not None else "unknown"
            path = storage.save_jpeg_frame(
                crop,
                f"snapshots/camera_{self.camera_id}",
                prefix,
                quality=settings.snapshot_jpeg_quality,
            )
            return storage.relative_path(path)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Camera %s snapshot save failed: %s", self.camera_id, exc)
            return None

    # ------------------------------------------------------------------
    # Overlay / JPEG encoding
    # ------------------------------------------------------------------
    def _set_results(self, results: list[FaceResult]) -> None:
        with self._results_lock:
            self._last_results = results

    def _get_results(self) -> list[FaceResult]:
        with self._results_lock:
            return list(self._last_results)

    def _render(self, frame: np.ndarray) -> None:
        results = self._get_results()
        height, width = frame.shape[:2]
        font_scale = max(0.45, min(0.9, width / 1280.0 * 0.8))
        thickness = max(1, int(round(width / 960.0)))

        for result in results:
            color = (0, 200, 0) if result.is_known else (0, 0, 255)
            x1, y1 = result.x, result.y
            x2, y2 = result.x + result.width, result.y + result.height
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness + 1)

            text = ascii_safe(result.label)
            (text_width, text_height), baseline = cv2.getTextSize(
                text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
            )
            text_y = max(text_height + baseline + 4, y1)
            cv2.rectangle(
                frame,
                (x1, text_y - text_height - baseline - 4),
                (x1 + text_width + 6, text_y + baseline),
                color,
                -1,
            )
            cv2.putText(
                frame,
                text,
                (x1 + 3, text_y - baseline),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (255, 255, 255),
                thickness,
                cv2.LINE_AA,
            )

        state = self.runtime.snapshot()
        overlay = (
            f"{ascii_safe(self._location_name)} | {state['status']} | "
            f"{state['fps']:.1f} FPS | AI {state['ai_status']}"
        )
        cv2.putText(
            frame,
            overlay,
            (10, max(20, int(22 * font_scale))),
            cv2.FONT_HERSHEY_SIMPLEX,
            max(0.45, font_scale * 0.75),
            (0, 255, 255),
            thickness,
            cv2.LINE_AA,
        )

    def _maybe_encode(self, frame: np.ndarray, now: float) -> None:
        with self._watch_lock:
            if self._watchers <= 0:
                return

        interval = 1.0 / max(1, settings.stream_jpeg_fps)
        if now - self._last_encode_at < interval:
            return

        ok, buffer = cv2.imencode(
            ".jpg",
            frame,
            [int(cv2.IMWRITE_JPEG_QUALITY), int(settings.stream_jpeg_quality)],
        )
        if not ok:
            return

        with self._jpeg_lock:
            self._latest_jpeg = buffer.tobytes()
            self._last_encode_at = now


class StreamManager:
    def __init__(self, engine: FaceEngine) -> None:
        self.engine = engine
        self.executor = ThreadPoolExecutor(
            max_workers=max(1, settings.inference_workers),
            thread_name_prefix="face-inference",
        )
        self.cooldown = CooldownTracker()
        self._event_dispatcher: EventDispatcher = get_event_dispatcher()
        self._workers: dict[int, CameraWorker] = {}
        self._runtimes: dict[int, CameraRuntime] = {}
        # Cache organization webhook URLs to avoid a DB query on every detection.
        self._org_webhooks: dict[int, str | None] = {}
        self._lock = threading.RLock()
        self._shutting_down = False

    # ------------------------------------------------------------------
    # Organization webhook cache
    # ------------------------------------------------------------------
    def refresh_org_webhooks(self) -> None:
        """Reload all organization webhook URLs from the database."""
        try:
            from app.models import Organization  # noqa: PLC0415

            with SessionLocal() as session:
                orgs = session.execute(
                    select(Organization.id, Organization.webhook_url)
                ).all()
            with self._lock:
                self._org_webhooks = {org_id: url for org_id, url in orgs}
        except Exception:  # noqa: BLE001
            logger.debug("Could not refresh organization webhook cache")

    def _get_webhook_url(self, organization_id: int | None) -> str | None:
        if organization_id is None:
            return None
        with self._lock:
            return self._org_webhooks.get(organization_id)

    # ------------------------------------------------------------------
    # Camera lifecycle
    # ------------------------------------------------------------------
    def start_camera(self, camera: Camera) -> None:
        camera_id = int(camera.id)
        with self._lock:
            if self._shutting_down:
                return
            existing = self._workers.get(camera_id)
            if existing is not None and existing.is_streaming():
                return

            runtime = self._runtimes.get(camera_id) or CameraRuntime(camera_id)
            self._runtimes[camera_id] = runtime

        try:
            source_url = resolve_camera_url(camera)
            display_url = display_camera_url(camera)
        except Exception as exc:  # noqa: BLE001
            runtime.set_status("error", error=str(exc))
            logger.error("Camera %s configuration error: %s", camera_id, exc)
            return

        worker = CameraWorker(
            manager=self,
            runtime=runtime,
            source_url=source_url,
            location_name=camera.location_name,
            display_url=display_url,
            organization_id=camera.organization_id,
            alert_on_unknown=camera.alert_on_unknown,
        )

        with self._lock:
            if self._shutting_down:
                return
            self._workers[camera_id] = worker
            runtime.set_status("starting")

        worker.start()
        logger.info(
            "Started camera worker %s (%s, %s)",
            camera_id,
            camera.location_name,
            display_url,
        )

    def stop_camera(self, camera_id: int, *, remove: bool = False) -> None:
        with self._lock:
            worker = self._workers.pop(camera_id, None)
            runtime = self._runtimes.get(camera_id)
            if remove:
                self._runtimes.pop(camera_id, None)

        if worker is not None:
            worker.stop()
            worker.join(timeout=5.0)
        if runtime is not None:
            runtime.mark_stopped()
            runtime.set_ai("idle")

        self.cooldown.clear_camera(camera_id)
        logger.info("Stopped camera worker %s", camera_id)

    def remove_camera(self, camera_id: int) -> None:
        self.stop_camera(camera_id, remove=True)

    def sync(self, cameras: list[Camera]) -> None:
        """Reconcile workers with the database (used at startup)."""
        camera_ids = set()
        for camera in cameras:
            camera_ids.add(int(camera.id))
            if camera.is_active:
                with self._lock:
                    worker = self._workers.get(int(camera.id))
                if worker is None or not worker.is_streaming():
                    self.start_camera(camera)
            else:
                self.stop_camera(int(camera.id))

        with self._lock:
            stale = [camera_id for camera_id in self._workers if camera_id not in camera_ids]
        for camera_id in stale:
            self.remove_camera(camera_id)

    def shutdown(self) -> None:
        with self._lock:
            self._shutting_down = True
            workers = list(self._workers.values())
            self._workers.clear()

        for worker in workers:
            worker.stop()
        for worker in workers:
            worker.join(timeout=5.0)

        self.executor.shutdown(wait=False, cancel_futures=True)
        self._event_dispatcher.shutdown()
        logger.info("Stream manager shut down")

    # ------------------------------------------------------------------
    # Embedding cache
    # ------------------------------------------------------------------
    def reload_embeddings(self, session) -> dict[str, int | None]:  # type: ignore[no-untyped-def]
        return self.engine.store.reload(session)

    # ------------------------------------------------------------------
    # Detection logging
    # ------------------------------------------------------------------
    def record_detection(
        self,
        *,
        camera_id: int,
        user_id: int | None,
        organization_id: int | None,
        camera_location: str,
        score: float,
        snapshot_path: str | None,
        is_known: bool,
        event_type: str = "VERIFIED",
        status_tag: str | None = None,
        metadata_json: str | None = None,
        subject_name: str | None = None,
    ) -> None:
        if self._shutting_down:
            return

        payload = {
            "camera_id": camera_id,
            "user_id": user_id,
            "organization_id": organization_id,
            "confidence_score": max(0.0, min(1.0, float(score))),
            "is_known": is_known,
            "event_type": event_type,
            "snapshot_path": snapshot_path,
        }

        session = SessionLocal()
        try:
            session.add(DetectionLog(**payload))
            session.commit()
        except IntegrityError:
            # The user may have been deleted between matching and logging.
            session.rollback()
            try:
                session.add(DetectionLog(**{
                    **payload,
                    "user_id": None,
                    "is_known": False,
                    "event_type": "VERIFIED",
                }))
                session.commit()
            except Exception as exc:  # noqa: BLE001
                session.rollback()
                logger.warning(
                    "Could not persist fallback detection for camera %s (%s): %s",
                    camera_id,
                    camera_location,
                    exc,
                )
                return
        except Exception as exc:  # noqa: BLE001
            session.rollback()
            logger.warning(
                "Could not persist detection for camera %s (%s): %s",
                camera_id,
                camera_location,
                exc,
            )
            return
        finally:
            session.close()

        logger.info(
            "Detection camera=%s user=%s score=%.3f known=%s event=%s",
            camera_id,
            user_id,
            score,
            is_known,
            event_type,
        )

        # Dispatch webhook if the organization has one configured.
        if organization_id is not None:
            webhook_url = self._get_webhook_url(organization_id)
            if webhook_url:
                event = build_event(
                    event_type=event_type,
                    organization_id=organization_id,
                    camera_id=camera_id,
                    location_name=camera_location,
                    subject_name=subject_name,
                    subject_id=user_id,
                    status_tag=status_tag,
                    metadata_json=metadata_json,
                    confidence_score=score,
                )
                self._event_dispatcher.dispatch(webhook_url, event)

    # ------------------------------------------------------------------
    # Runtime / MJPEG helpers
    # ------------------------------------------------------------------
    def runtime(self, camera_id: int) -> dict:
        with self._lock:
            runtime = self._runtimes.get(camera_id)
        return runtime.snapshot() if runtime else CameraRuntime(camera_id).snapshot()

    def runtimes(self) -> dict[int, dict]:
        with self._lock:
            items = list(self._runtimes.items())
        return {camera_id: runtime.snapshot() for camera_id, runtime in items}

    def get_worker(self, camera_id: int) -> CameraWorker | None:
        with self._lock:
            return self._workers.get(camera_id)

    def is_streaming(self, camera_id: int) -> bool:
        worker = self.get_worker(camera_id)
        return bool(worker and worker.is_streaming())

    def add_watcher(self, camera_id: int) -> bool:
        worker = self.get_worker(camera_id)
        if worker is None or not worker.is_streaming():
            return False
        worker.add_watcher()
        return True

    def remove_watcher(self, camera_id: int) -> None:
        worker = self.get_worker(camera_id)
        if worker is not None:
            worker.remove_watcher()

    def latest_jpeg(self, camera_id: int) -> bytes | None:
        worker = self.get_worker(camera_id)
        return worker.latest_jpeg() if worker else None

    def wait_for_jpeg(self, camera_id: int, timeout_seconds: float = 3.0) -> bytes | None:
        """Used by the snapshot endpoint; wakes the encoder with a temp watcher."""
        if not self.add_watcher(camera_id):
            return None
        try:
            deadline = time.monotonic() + max(0.1, timeout_seconds)
            while time.monotonic() < deadline:
                frame = self.latest_jpeg(camera_id)
                if frame is not None:
                    return frame
                time.sleep(0.05)
            return self.latest_jpeg(camera_id)
        finally:
            self.remove_watcher(camera_id)

    def counts(self) -> dict[str, int]:
        with self._lock:
            runtimes = list(self._runtimes.values())
        online = sum(1 for runtime in runtimes if runtime.status == "online")
        reconnecting = sum(1 for runtime in runtimes if runtime.status == "reconnecting")
        return {
            "total": len(runtimes),
            "online": online,
            "reconnecting": reconnecting,
        }
