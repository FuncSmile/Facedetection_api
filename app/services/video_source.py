"""OpenCV capture helpers shared by the probe endpoint and stream workers.

Keeping this in one place avoids subtle differences between "test connection"
and the actual background reader (backend selection, timeouts, buffer size).
"""

from __future__ import annotations

import base64
import logging
import os
import platform
import sys
import time
from dataclasses import dataclass

import cv2
import numpy as np

from app.services.rtsp_builder import is_webcam_source

logger = logging.getLogger(__name__)

_FFMPEG_CONFIGURED = False


def _configure_ffmpeg() -> None:
    """Prefer TCP for RTSP; UDP packet loss is a common cause of corrupted frames."""
    global _FFMPEG_CONFIGURED
    if _FFMPEG_CONFIGURED:
        return
    os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
    _FFMPEG_CONFIGURED = True


def _backend_params(timeout_ms: int) -> list[int]:
    params: list[int] = []
    for name, value in (
        ("CAP_PROP_OPEN_TIMEOUT_MSEC", timeout_ms),
        ("CAP_PROP_READ_TIMEOUT_MSEC", timeout_ms),
    ):
        prop = getattr(cv2, name, None)
        if prop is not None:
            params.extend([int(prop), int(value)])
    return params


def _webcam_backends() -> list[int]:
    if sys.platform == "win32":
        backends = [getattr(cv2, "CAP_DSHOW", cv2.CAP_ANY), getattr(cv2, "CAP_MSMF", cv2.CAP_ANY)]
    elif sys.platform.startswith("linux"):
        backends = [getattr(cv2, "CAP_V4L2", cv2.CAP_ANY)]
    else:
        backends = [cv2.CAP_ANY]

    result: list[int] = []
    for backend in backends + [cv2.CAP_ANY]:
        if backend not in result:
            result.append(backend)
    return result


def open_capture(source: str, timeout_ms: int = 5000) -> cv2.VideoCapture | None:
    """Open a local device or network stream, returning ``None`` on failure."""
    if is_webcam_source(source):
        try:
            index = int(source.split(":", 1)[1])
        except (IndexError, ValueError):
            return None

        for backend in _webcam_backends():
            capture = cv2.VideoCapture(index, backend)
            if capture.isOpened():
                capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                logger.info(
                    "Opened local camera %s with backend %s on %s",
                    index,
                    backend,
                    platform.system(),
                )
                return capture
            capture.release()
        return None

    _configure_ffmpeg()
    backend = getattr(cv2, "CAP_FFMPEG", cv2.CAP_ANY)
    params = _backend_params(timeout_ms)

    capture: cv2.VideoCapture | None = None
    try:
        capture = (
            cv2.VideoCapture(source, backend, params)
            if params
            else cv2.VideoCapture(source, backend)
        )
    except TypeError:
        capture = cv2.VideoCapture(source, backend)
    except cv2.error:
        capture = None

    if capture is None or not capture.isOpened():
        if capture is not None:
            capture.release()
        return None

    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return capture


@dataclass(slots=True)
class ProbeResult:
    success: bool
    message: str
    latency_ms: float | None = None
    frame: np.ndarray | None = None
    width: int | None = None
    height: int | None = None


def probe_source(source: str, timeout_ms: int = 5000) -> ProbeResult:
    """Open a source and read a real frame (up to 5 attempts for slow cameras)."""
    started = time.perf_counter()
    capture = open_capture(source, timeout_ms=timeout_ms)
    if capture is None:
        return ProbeResult(
            success=False,
            message="Could not open the stream. Check the IP, port, credentials, and network.",
            latency_ms=round((time.perf_counter() - started) * 1000, 2),
        )

    frame = None
    try:
        for _ in range(5):
            ok, candidate = capture.read()
            if ok and candidate is not None and candidate.size:
                frame = candidate
                break
            time.sleep(0.05)
    finally:
        capture.release()

    latency_ms = round((time.perf_counter() - started) * 1000, 2)
    if frame is None:
        return ProbeResult(
            success=False,
            message="Stream opened but no video frame was received within the timeout.",
            latency_ms=latency_ms,
        )

    height, width = frame.shape[:2]
    return ProbeResult(
        success=True,
        message="Connected successfully.",
        latency_ms=latency_ms,
        frame=frame,
        width=width,
        height=height,
    )


def frame_to_jpeg_base64(
    frame: np.ndarray,
    *,
    max_width: int = 960,
    quality: int = 80,
) -> str:
    height, width = frame.shape[:2]
    if width > max_width:
        scale = max_width / float(width)
        frame = cv2.resize(
            frame,
            (max_width, max(1, int(round(height * scale)))),
            interpolation=cv2.INTER_AREA,
        )

    ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("Failed to encode preview frame")
    return base64.b64encode(buffer.tobytes()).decode("ascii")
