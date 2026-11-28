"""Face detection (YuNet), embedding extraction (FaceNet512), and vector cache.

Design notes
------------
* DeepFace/TensorFlow is imported lazily so the API can boot quickly and tests
  of unrelated modules stay fast.
* YuNet and FaceNet are not always thread-safe, so all inference is funneled
  through locks. Camera reader threads stay responsive because inference runs
  in a small shared executor (see ``app.workers.stream_manager``).
* Embeddings are stored L2-normalized, which turns cosine similarity into a
  single matrix multiplication.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import threading
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import BASE_DIR, settings
from app.models import FaceEmbedding, User
from app.utils import clamp

logger = logging.getLogger(__name__)

_MODEL_DOWNLOAD_LOCK = threading.Lock()


def ensure_yunet_model(path: Path | None = None) -> Path:
    """Download the OpenCV Zoo YuNet model on first use."""
    target = path or settings.yunet_model_path
    target.parent.mkdir(parents=True, exist_ok=True)

    if target.is_file() and target.stat().st_size > 100_000:
        return target

    with _MODEL_DOWNLOAD_LOCK:
        if target.is_file() and target.stat().st_size > 100_000:
            return target

        # Reuse the model that older scripts kept in the project root.
        legacy = BASE_DIR / settings.yunet_model_filename
        if legacy.is_file() and legacy.stat().st_size > 100_000:
            shutil.copy2(legacy, target)
            logger.info("Copied existing YuNet model to %s", target)
            return target

        tmp = target.with_suffix(target.suffix + ".part")
        logger.info("Downloading YuNet model from OpenCV Zoo: %s", settings.yunet_model_url)
        try:
            urllib.request.urlretrieve(settings.yunet_model_url, tmp)  # noqa: S310
            if not tmp.is_file() or tmp.stat().st_size < 100_000:
                raise RuntimeError("Downloaded YuNet model is too small / invalid")
            tmp.replace(target)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise

    logger.info("YuNet model ready: %s", target)
    return target


@dataclass(frozen=True, slots=True)
class FaceDetection:
    x: int
    y: int
    width: int
    height: int
    score: float
    landmarks: np.ndarray | None = None

    @property
    def box(self) -> tuple[int, int, int, int]:
        return self.x, self.y, self.width, self.height


@dataclass(frozen=True, slots=True)
class MatchResult:
    user_id: int | None
    name: str | None
    score: float
    pose_label: str | None = None
    embedding_id: int | None = None

    @property
    def is_known(self) -> bool:
        return self.user_id is not None


def cosine_similarity(vector_a: np.ndarray, vector_b: np.ndarray) -> float:
    a = np.asarray(vector_a, dtype=np.float32).reshape(-1)
    b = np.asarray(vector_b, dtype=np.float32).reshape(-1)
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denominator <= 0.0:
        return 0.0
    return float(np.dot(a, b) / denominator)


def _normalize(vector: np.ndarray) -> np.ndarray:
    array = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(array))
    if norm <= 0.0:
        raise ValueError("Embedding has zero norm")
    return array / norm


class EmbeddingStore:
    """Thread-safe in-memory matrix of all enrolled face embeddings."""

    def __init__(self, threshold: float = 0.60) -> None:
        self.threshold = threshold
        self._lock = threading.RLock()
        self._matrix = np.empty((0, 0), dtype=np.float32)
        self._user_ids = np.empty((0,), dtype=np.int64)
        # Organization id per embedding row. ``-1`` represents a legacy
        # subject that has not been assigned to an organization yet.
        self._org_ids = np.empty((0,), dtype=np.int64)
        # Precomputed row indices per organization: avoids an O(n) mask on
        # every single inference call.
        self._org_index: dict[int, np.ndarray] = {}
        self._inverse = np.empty((0,), dtype=np.int64)
        self._unique_user_ids = np.empty((0,), dtype=np.int64)
        self._names: dict[int, str] = {}
        self._poses: list[str] = []
        self._embedding_ids: list[int] = []
        self._dimension: int | None = None

    def reload(self, session: Session) -> dict[str, int | None]:
        rows = session.execute(
            select(
                FaceEmbedding.id,
                FaceEmbedding.user_id,
                FaceEmbedding.pose_label,
                FaceEmbedding.embedding_json,
                User.name,
                User.organization_id,
            )
            .join(User, User.id == FaceEmbedding.user_id)
            .order_by(FaceEmbedding.id)
        ).all()

        vectors: list[np.ndarray] = []
        user_ids: list[int] = []
        org_ids: list[int] = []
        poses: list[str] = []
        embedding_ids: list[int] = []
        names: dict[int, str] = {}
        dimension: int | None = None

        for (
            embedding_id,
            user_id,
            pose_label,
            embedding_json,
            user_name,
            organization_id,
        ) in rows:
            try:
                raw = json.loads(embedding_json)
                vector = np.asarray(raw, dtype=np.float32).reshape(-1)
            except (TypeError, ValueError, json.JSONDecodeError):
                logger.warning("Skipping malformed embedding id=%s", embedding_id)
                continue

            if not np.all(np.isfinite(vector)):
                logger.warning("Skipping non-finite embedding id=%s", embedding_id)
                continue

            if dimension is None:
                dimension = int(vector.size)
            if vector.size != dimension:
                logger.warning(
                    "Skipping embedding id=%s: dimension %s != %s",
                    embedding_id,
                    vector.size,
                    dimension,
                )
                continue

            try:
                vectors.append(_normalize(vector))
            except ValueError:
                continue

            user_ids.append(int(user_id))
            org_ids.append(int(organization_id) if organization_id is not None else -1)
            poses.append(pose_label or "front")
            embedding_ids.append(int(embedding_id))
            names[int(user_id)] = user_name

        if vectors:
            matrix = np.vstack(vectors).astype(np.float32, copy=False)
            user_array = np.asarray(user_ids, dtype=np.int64)
            org_array = np.asarray(org_ids, dtype=np.int64)
            unique_ids, inverse = np.unique(user_array, return_inverse=True)
        else:
            matrix = np.empty((0, dimension or 0), dtype=np.float32)
            user_array = np.empty((0,), dtype=np.int64)
            org_array = np.empty((0,), dtype=np.int64)
            unique_ids = np.empty((0,), dtype=np.int64)
            inverse = np.empty((0,), dtype=np.int64)

        org_index = (
            {
                int(key): np.flatnonzero(org_array == key)
                for key in np.unique(org_array)
            }
            if org_array.size
            else {}
        )

        with self._lock:
            self._matrix = matrix
            self._user_ids = user_array
            self._org_ids = org_array
            self._org_index = org_index
            self._inverse = inverse
            self._unique_user_ids = unique_ids
            self._names = names
            self._poses = poses
            self._embedding_ids = embedding_ids
            self._dimension = dimension

        stats = {
            "embeddings": len(embedding_ids),
            "users": int(unique_ids.size),
            "dimension": dimension,
        }
        logger.info("Face cache reloaded: %s", stats)
        return stats

    def match(
        self,
        embedding: np.ndarray,
        *,
        organization_id: int | None = None,
    ) -> MatchResult:
        """Find the closest subject, scoped to one organization.

        Tenant isolation is enforced here: a camera belonging to organization A
        can never match a subject enrolled under organization B.  Cameras and
        subjects without an organization (legacy single-tenant data) are kept in
        their own ``-1`` bucket, so upgrading the database does not silently make
        every legacy subject visible to every tenant.
        """
        try:
            query = _normalize(embedding)
        except ValueError:
            return MatchResult(None, None, 0.0)

        with self._lock:
            matrix = self._matrix
            user_ids = self._user_ids
            org_index = self._org_index
            inverse = self._inverse
            unique_ids = self._unique_user_ids
            names = self._names
            poses = self._poses
            embedding_ids = self._embedding_ids
            threshold = self.threshold

        if matrix.size == 0 or unique_ids.size == 0:
            return MatchResult(None, None, 0.0)
        if query.size != matrix.shape[1]:
            logger.warning(
                "Embedding dimension mismatch: query=%s cache=%s", query.size, matrix.shape[1]
            )
            return MatchResult(None, None, 0.0)

        org_key = int(organization_id) if organization_id is not None else -1
        candidates = org_index.get(org_key)
        if candidates is None or candidates.size == 0:
            return MatchResult(None, None, 0.0)

        scores = matrix[candidates] @ query
        candidate_user_ids = user_ids[candidates]
        best_per_user = np.full(unique_ids.size, -np.inf, dtype=np.float32)
        np.maximum.at(best_per_user, inverse[candidates], scores)

        best_user_index = int(np.argmax(best_per_user))
        raw_score = float(best_per_user[best_user_index])
        display_score = clamp(raw_score, 0.0, 1.0)

        if raw_score < threshold:
            return MatchResult(None, None, display_score)

        user_id = int(unique_ids[best_user_index])
        masked_scores = np.where(candidate_user_ids == user_id, scores, -np.inf)
        best_row = int(candidates[int(np.argmax(masked_scores))])

        return MatchResult(
            user_id=user_id,
            name=names.get(user_id),
            score=display_score,
            pose_label=poses[best_row] if best_row < len(poses) else None,
            embedding_id=embedding_ids[best_row] if best_row < len(embedding_ids) else None,
        )

    def stats(self) -> dict[str, int | None]:
        with self._lock:
            return {
                "embeddings": len(self._embedding_ids),
                "users": int(self._unique_user_ids.size),
                "dimension": self._dimension,
            }

    @property
    def count(self) -> int:
        with self._lock:
            return len(self._embedding_ids)


class FaceEngine:
    def __init__(self) -> None:
        self.model_name = settings.model_name
        self.similarity_threshold = settings.similarity_threshold
        self.crop_margin = settings.face_crop_margin
        self.max_faces = settings.max_faces_per_frame
        self.store = EmbeddingStore(threshold=settings.similarity_threshold)

        self._detector: cv2.FaceDetectorYN | None = None
        self._deepface = None
        self._ready = False
        self._init_error: str | None = None
        self._init_lock = threading.Lock()
        self._detect_lock = threading.Lock()
        self._infer_lock = threading.Lock()

    # ------------------------------------------------------------------
    # Status
    # ------------------------------------------------------------------
    @property
    def ready(self) -> bool:
        return self._ready

    @property
    def error(self) -> str | None:
        return self._init_error

    @property
    def status(self) -> str:
        if self._ready:
            return "ready"
        if self._init_error:
            return "error"
        return "loading"

    # ------------------------------------------------------------------
    # Lazy model initialization
    # ------------------------------------------------------------------
    def _ensure_detector(self) -> cv2.FaceDetectorYN:
        if self._detector is not None:
            return self._detector

        with self._init_lock:
            if self._detector is not None:
                return self._detector

            if not hasattr(cv2, "FaceDetectorYN"):
                raise RuntimeError(
                    "cv2.FaceDetectorYN is unavailable. Install opencv-contrib-python "
                    "or a recent opencv-python build."
                )

            model_path = ensure_yunet_model()
            self._detector = cv2.FaceDetectorYN.create(
                str(model_path),
                "",
                (320, 320),
                settings.yunet_score_threshold,
                settings.yunet_nms_threshold,
                settings.yunet_top_k,
            )
            logger.info("YuNet detector initialized")
            return self._detector

    def _ensure_model(self) -> None:
        if self._deepface is not None:
            return

        with self._init_lock:
            if self._deepface is not None:
                return

            # DeepFace 0.0.10x still expects the Keras 2 compatibility package.
            os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
            os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

            from deepface import DeepFace  # imported lazily; heavy TensorFlow import

            logger.info("Loading face recognition model %s ...", self.model_name)
            started = time.perf_counter()
            DeepFace.build_model(self.model_name)
            self._deepface = DeepFace
            logger.info(
                "Face recognition model %s loaded in %.2fs",
                self.model_name,
                time.perf_counter() - started,
            )

    def warmup(self) -> None:
        """Load both models and run one dummy inference."""
        started = time.perf_counter()
        try:
            self._ensure_detector()
            self._ensure_model()
            dummy = np.zeros((160, 160, 3), dtype=np.uint8)
            with self._infer_lock:
                self._deepface.represent(
                    img_path=dummy,
                    model_name=self.model_name,
                    detector_backend="skip",
                    enforce_detection=False,
                    align=False,
                    l2_normalize=True,
                )
            self._ready = True
            self._init_error = None
            logger.info("Face engine warmup completed in %.2fs", time.perf_counter() - started)
        except Exception as exc:
            self._init_error = str(exc)
            logger.exception("Face engine warmup failed")
            raise

    # ------------------------------------------------------------------
    # Detection / embedding
    # ------------------------------------------------------------------
    def detect(self, image: np.ndarray) -> list[FaceDetection]:
        if image is None or image.size == 0:
            return []

        detector = self._ensure_detector()
        height, width = image.shape[:2]
        max_width = max(160, settings.inference_max_width)
        scale = min(1.0, max_width / float(width))

        if scale < 1.0:
            resized = cv2.resize(
                image,
                (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            resized = image

        resized_height, resized_width = resized.shape[:2]
        with self._detect_lock:
            detector.setInputSize((resized_width, resized_height))
            _, faces = detector.detect(resized)

        if faces is None or len(faces) == 0:
            return []

        detections: list[FaceDetection] = []
        for row in faces[: self.max_faces]:
            try:
                x, y, box_width, box_height = (float(value) for value in row[:4])
                score = float(row[14]) if len(row) > 14 else 0.0
            except (TypeError, ValueError, IndexError):
                continue

            x = max(0, int(round(x / scale)))
            y = max(0, int(round(y / scale)))
            box_width = min(width - x, int(round(box_width / scale)))
            box_height = min(height - y, int(round(box_height / scale)))
            if box_width < 8 or box_height < 8:
                continue

            landmarks = None
            if len(row) >= 14:
                landmarks = np.asarray(row[4:14], dtype=np.float32).reshape(5, 2)
                landmarks = landmarks / scale

            detections.append(
                FaceDetection(
                    x=x,
                    y=y,
                    width=box_width,
                    height=box_height,
                    score=score,
                    landmarks=landmarks,
                )
            )

        detections.sort(key=lambda item: item.score, reverse=True)
        return detections

    def crop_face(
        self,
        image: np.ndarray,
        detection: FaceDetection,
        margin: float | None = None,
    ) -> np.ndarray | None:
        height, width = image.shape[:2]
        ratio = self.crop_margin if margin is None else margin
        pad_x = int(detection.width * ratio)
        pad_y = int(detection.height * ratio)

        x1 = max(0, detection.x - pad_x)
        y1 = max(0, detection.y - pad_y)
        x2 = min(width, detection.x + detection.width + pad_x)
        y2 = min(height, detection.y + detection.height + pad_y)
        if x2 <= x1 or y2 <= y1:
            return None

        crop = image[y1:y2, x1:x2]
        return crop if crop.size else None

    def extract_embedding(self, face_image: np.ndarray) -> np.ndarray:
        if face_image is None or face_image.size == 0:
            raise ValueError("Empty face crop")

        self._ensure_model()
        with self._infer_lock:
            representations = self._deepface.represent(
                img_path=face_image,
                model_name=self.model_name,
                detector_backend="skip",
                enforce_detection=False,
                align=False,
                l2_normalize=True,
            )

        if not representations:
            raise RuntimeError("Face embedding extraction returned no result")

        embedding = np.asarray(representations[0]["embedding"], dtype=np.float32).reshape(-1)
        if embedding.size == 0 or not np.all(np.isfinite(embedding)):
            raise RuntimeError("Face embedding is invalid")
        return _normalize(embedding)

    def identify(
        self,
        frame: np.ndarray,
        *,
        organization_id: int | None = None,
    ) -> list[tuple[FaceDetection, MatchResult, np.ndarray]]:
        """Convenience helper for tests/scripts: detect + match every face."""
        results: list[tuple[FaceDetection, MatchResult, np.ndarray]] = []
        for detection in self.detect(frame):
            crop = self.crop_face(frame, detection)
            if crop is None:
                continue
            embedding = self.extract_embedding(crop)
            results.append(
                (
                    detection,
                    self.store.match(embedding, organization_id=organization_id),
                    crop,
                )
            )
        return results


_engine: FaceEngine | None = None
_engine_lock = threading.Lock()


def get_face_engine() -> FaceEngine:
    global _engine
    if _engine is None:
        with _engine_lock:
            if _engine is None:
                _engine = FaceEngine()
    return _engine
