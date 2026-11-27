"""Test environment must be configured before importing the application."""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

_TEST_ROOT = Path(tempfile.mkdtemp(prefix="face_backend_tests_"))

os.environ["ENVIRONMENT"] = "test"
os.environ["DEBUG"] = "false"
os.environ["DATABASE_URL"] = f"sqlite:///{(_TEST_ROOT / 'test.db').as_posix()}"
os.environ["DATA_DIR"] = str(_TEST_ROOT / "data")
os.environ["UPLOADS_DIR"] = str(_TEST_ROOT / "uploads")
os.environ["MODELS_DIR"] = str(_TEST_ROOT / "models")
os.environ["WARMUP_ON_STARTUP"] = "false"
os.environ["API_KEY"] = "test-key"
os.environ["RATE_LIMIT_ENABLED"] = "false"


def pytest_sessionfinish(session, exitstatus) -> None:  # noqa: ANN001
    shutil.rmtree(_TEST_ROOT, ignore_errors=True)
