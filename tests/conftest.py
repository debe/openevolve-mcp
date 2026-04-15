"""Shared pytest fixtures for openevolve-mcp tests."""
from __future__ import annotations

from pathlib import Path

import pytest

SAMPLE_PROGRAM_CODE = '''\
def compute(x: int) -> int:
    """Trivial seed program used by test fixtures."""
    return x * 2
'''


@pytest.fixture
def sample_program_code() -> str:
    return SAMPLE_PROGRAM_CODE


@pytest.fixture
def sample_program_path(tmp_path: Path, sample_program_code: str) -> Path:
    path = tmp_path / "initial_program.py"
    path.write_text(sample_program_code)
    return path
