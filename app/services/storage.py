"""Safe filesystem persistence for enrollment photos and detection snapshots."""

from __future__ import annotations

import logging
import shutil
import uuid
from pathlib import Path

import cv2
import numpy as np

from app.config import settings
from app.utils import resolve_within, safe_relative_path, sanitize_filename, utcnow

logger = logging.getLogger(__name__)


def upload_subdir(subdir: str) -> Path:
    path = resolve_within(settings.uploads_path, subdir)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _unique_stem(prefix: str) -> str:
    timestamp = utcnow().strftime("%Y%m%d_%H%M%S_%f")
    suffix = uuid.uuid4().hex[:8]
    return f"{sanitize_filename(prefix, fallback='image')}_{timestamp}_{suffix}"


def save_image_bytes(data: bytes, subdir: str, prefix: str, *, extension: str = ".jpg") -> Path:
    directory = upload_subdir(subdir)
    path = directory / f"{_unique_stem(prefix)}{extension}"
    path.write_bytes(data)
    return path


def save_jpeg_frame(
    frame: np.ndarray,
    subdir: str,
    prefix: str,
    *,
    quality: int = 90,
) -> Path:
    directory = upload_subdir(subdir)
    path = directory / f"{_unique_stem(prefix)}.jpg"
    ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("Failed to encode snapshot")
    path.write_bytes(buffer.tobytes())
    return path


def relative_path(path: Path) -> str:
    return safe_relative_path(path.resolve().relative_to(settings.uploads_path).as_posix())


def resolve_stored_path(relative: str) -> Path:
    return resolve_within(settings.uploads_path, safe_relative_path(relative))


def delete_stored_file(relative: str | None) -> None:
    if not relative:
        return
    try:
        path = resolve_stored_path(relative)
        if path.is_file():
            path.unlink()
    except (ValueError, OSError):
        logger.warning("Could not delete stored file: %s", relative)


def delete_directory(path: Path) -> None:
    try:
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=True)
    except OSError:
        logger.warning("Could not delete directory: %s", path)


def delete_enrollment_directory(user_id: int) -> None:
    delete_directory(settings.enrollments_path / f"user_{user_id}")


def delete_camera_snapshots(camera_id: int) -> None:
    delete_directory(settings.snapshots_path / f"camera_{camera_id}")
