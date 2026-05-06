"""Shared pytest fixtures."""

import pytest


@pytest.fixture(autouse=True)
def block_real_api(monkeypatch):
    """Belt-and-suspenders: clear any real API key from the env so a
    forgotten patch can't accidentally hit the real endpoint during tests."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
