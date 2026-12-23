from __future__ import annotations

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session")
def root() -> Path:
    return ROOT


@pytest.fixture(scope="session")
def registry() -> list[dict]:
    return json.loads((ROOT / "machine-learning/artifacts/registry.json").read_text())["models"]
