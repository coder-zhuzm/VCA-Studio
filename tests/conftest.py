"""Pytest shared fixtures for VCA-Studio V2."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _default_test_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Allow lightweight offline stubs in unit tests unless a test explicitly disables it."""
    monkeypatch.setenv("VCA_ALLOW_TEST_FALLBACK", "1")
