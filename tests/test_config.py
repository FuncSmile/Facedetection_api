from __future__ import annotations

from app.config import Settings


def test_api_prefix_normalization() -> None:
    assert Settings(api_prefix="/api").api_prefix == "/api"
    assert Settings(api_prefix="api").api_prefix == "/api"
    assert Settings(api_prefix="/api/").api_prefix == "/api"
    assert Settings(api_prefix="").api_prefix == "/api"
    assert Settings(api_prefix="/").api_prefix == ""
    assert (
        Settings(api_prefix="C:/Program Files/Git/api").api_prefix == "/api"
    )
