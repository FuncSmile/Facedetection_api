from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.database import Base
from app.models import FaceEmbedding, User
from app.services.face_engine import EmbeddingStore, cosine_similarity


def _store(tmp_path: Path, threshold: float = 0.60) -> tuple[EmbeddingStore, Session]:
    engine = create_engine(f"sqlite:///{(tmp_path / 'test.db').as_posix()}")
    Base.metadata.create_all(engine)
    session = Session(engine)

    alice = User(name="Alice", role_or_status="Student")
    bob = User(name="Bob", role_or_status="Staff")
    session.add_all([alice, bob])
    session.flush()

    vectors = {
        (alice.id, "front"): [1.0, 0.0, 0.0, 0.0],
        (alice.id, "left"): [0.80, 0.60, 0.0, 0.0],
        (bob.id, "front"): [0.0, 1.0, 0.0, 0.0],
    }
    for (user_id, pose), vector in vectors.items():
        session.add(
            FaceEmbedding(
                user_id=user_id,
                pose_label=pose,
                embedding_json=json.dumps(vector),
            )
        )
    session.commit()

    store = EmbeddingStore(threshold=threshold)
    store.reload(session)
    return store, session


def test_cache_matches_best_user_and_pose(tmp_path: Path) -> None:
    store, session = _store(tmp_path)
    try:
        match = store.match(np.array([0.95, 0.15, 0.0, 0.0], dtype=np.float32))
        assert match.user_id is not None
        assert match.name == "Alice"
        assert match.pose_label == "front"
        assert match.score > 0.9
        assert store.stats()["embeddings"] == 3
        assert store.stats()["users"] == 2
    finally:
        session.close()


def test_unknown_face_returns_no_user(tmp_path: Path) -> None:
    store, session = _store(tmp_path)
    try:
        match = store.match(np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32))
        assert match.user_id is None
        assert match.name is None
        assert not match.is_known
    finally:
        session.close()


def test_match_all_embeddings_globally(tmp_path: Path) -> None:
    """All embeddings are matched globally (no organization scoping)."""
    engine = create_engine(f"sqlite:///{(tmp_path / 'global.db').as_posix()}")
    Base.metadata.create_all(engine)
    session = Session(engine)

    try:
        alice = User(name="Alice", role_or_status="Staff")
        bob = User(name="Bob", role_or_status="Staff")
        session.add_all([alice, bob])
        session.flush()

        vectors = {
            alice.id: [1.0, 0.0, 0.0, 0.0],
            bob.id: [0.0, 1.0, 0.0, 0.0],
        }
        for user_id, vector in vectors.items():
            session.add(
                FaceEmbedding(
                    user_id=user_id,
                    pose_label="front",
                    embedding_json=json.dumps(vector),
                )
            )
        session.commit()

        store = EmbeddingStore(threshold=0.60)
        store.reload(session)

        # Alice matched globally
        match_a = store.match(
            np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        )
        assert match_a.name == "Alice"

        # Bob matched globally
        match_b = store.match(
            np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32),
        )
        assert match_b.name == "Bob"
    finally:
        session.close()


def test_cosine_similarity_range() -> None:
    assert cosine_similarity(np.array([1.0, 0.0]), np.array([1.0, 0.0])) == pytest.approx(1.0)
    assert cosine_similarity(np.array([1.0, 0.0]), np.array([0.0, 1.0])) == pytest.approx(0.0)
    assert cosine_similarity(np.array([1.0, 0.0]), np.array([-1.0, 0.0])) == pytest.approx(-1.0)