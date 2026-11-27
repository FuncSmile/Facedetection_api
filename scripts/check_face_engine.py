"""Verify YuNet detection + FaceNet512 embeddings on local photos.

Example:
    python scripts/check_face_engine.py foto_fadli_depan.jpg foto_fadli_kiri.jpg foto_fadli_kanan.jpg
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow "python scripts/check_face_engine.py" from the project root.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from app.services.face_engine import cosine_similarity, get_face_engine  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "photos",
        nargs="*",
        default=[
            "foto_fadli_depan.jpg",
            "foto_fadli_kiri.jpg",
            "foto_fadli_kanan.jpg",
        ],
        help="Photos to test (default: the three sample photos in the project root)",
    )
    parser.add_argument("--threshold", type=float, default=None)
    args = parser.parse_args()

    photos = [Path(item) for item in args.photos]
    missing = [str(item) for item in photos if not item.is_file()]
    if missing:
        print(f"Missing files: {', '.join(missing)}")
        sys.exit(2)

    engine = get_face_engine()
    print("Loading models (first run may download weights)...")
    engine.warmup()
    print(f"Engine status: {engine.status}\n")

    embeddings: list[np.ndarray] = []
    for photo in photos:
        image = cv2.imread(str(photo))
        if image is None:
            print(f"{photo.name}: could not read image")
            continue

        detections = engine.detect(image)
        print(f"{photo.name}: {len(detections)} face(s) detected")
        if not detections:
            continue

        detection = max(detections, key=lambda item: item.width * item.height)
        crop = engine.crop_face(image, detection)
        if crop is None:
            print("  crop failed")
            continue

        embedding = engine.extract_embedding(crop)
        embeddings.append(embedding)
        print(
            f"  box={detection.box} score={detection.score:.3f} "
            f"embedding={embedding.shape}"
        )

    if len(embeddings) < 2:
        print("\nNot enough embeddings for a similarity matrix.")
        return

    threshold = args.threshold if args.threshold is not None else engine.similarity_threshold
    print(f"\nCosine similarity matrix (threshold={threshold:.2f}):")
    for index, photo in enumerate(photos[: len(embeddings)]):
        values = [
            f"{cosine_similarity(embeddings[index], embeddings[other]):.3f}"
            for other in range(len(embeddings))
        ]
        print(f"  {photo.name:32s} " + " ".join(values))


if __name__ == "__main__":
    main()
