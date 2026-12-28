"""Shared data of the tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from autopanostitch.settings.settings import Settings

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def settings() -> Settings:
    return Settings()


@pytest.fixture(scope="session")
def church() -> Path:
    """Three photos that belong to the project."""
    return ROOT / "matlab" / "oop" / "images" / "Church"


@pytest.fixture(scope="session")
def inputs_file() -> Path:
    return ROOT / "inputs.yaml"
