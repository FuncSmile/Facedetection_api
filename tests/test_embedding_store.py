from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.database import Base
from app.models import FaceEmbedding, Organization, User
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


def test_match_is_scoped_to_organization(tmp_path: Path) -> None:
    engine = create_engine(f"sqlite:///{(tmp_path / 'tenant.db').as_posix()}")
    Base.metadata.create_all(engine)
    session = Session(engine)

    try:
        org_a = Organization(name="Tenant A", category="BUSINESS")
        org_b = Organization(name="Tenant B", category="SECURITY")
        session.add_all([org_a, org_b])
        session.flush()

        alice = User(name="Alice", role_or_status="Staff", organization_id=org_a.id)
        bob = User(name="Bob", role_or_status="Staff", organization_id=org_b.id)
        legacy = User(name="Legacy", role_or_status="Staff", organization_id=None)
        session.add_all([alice, bob, legacy])
        session.flush()

        vectors = {
            alice.id: [1.0, 0.0, 0.0, 0.0],
            bob.id: [0.0, 1.0, 0.0, 0.0],
            legacy.id: [0.0, 0.0, 1.0, 0.0],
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

        # Alice can only be matched by her own tenant.
        match_a = store.match(
            np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            organization_id=org_a.id,
        )
        assert match_a.name == "Alice"

        match_b = store.match(
            np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            organization_id=org_b.id,
        )
        assert match_b.user_id is None

        # Unassigned/legacy subjects are isolated from real tenants.
        legacy_match = store.match(
            np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32),
            organization_id=None,
        )
        assert legacy_match.name == "Legacy"

        tenant_looking_for_legacy = store.match(
            np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32),
            organization_id=org_a.id,
        )
        assert tenant_looking_for_legacy.user_id is None
    finally:
        session.close()


def test_cosine_similarity_range() -> None:
    assert cosine_similarity(np.array([1.0, 0.0]), np.array([1.0, 0.0])) == pytest.approx(1.0)
    assert cosine_similarity(np.array([1.0, 0.0]), np.array([0.0, 1.0])) == pytest.approx(0.0)
    assert cosine_similarity(np.array([1.0, 0.0]), np.array([-1.0, 0.0])) == pytest.approx(-1.0)
