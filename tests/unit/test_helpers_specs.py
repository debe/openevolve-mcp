"""Tests for openevolve_mcp.helpers.specs."""
from __future__ import annotations

from pathlib import Path

import pytest

from openevolve_mcp.helpers.specs import Spec, format_as_context, load_spec


FIXTURE_PATH = Path(__file__).parents[1] / "fixtures" / "spec.md"


def test_load_spec_reads_title_and_assertions() -> None:
    spec = load_spec(FIXTURE_PATH)
    assert isinstance(spec, Spec)
    assert spec.title == "Compute Function Spec"
    # 3 task-list items + 2 MUST/SHOULD bullets = 5 total
    assert len(spec.assertions) == 5
    assert "Accepts any integer (positive, zero, or negative)" in spec.assertions
    assert "Returns a value of the same sign as the input" in spec.assertions
    assert "Preserves exact integer precision" in spec.assertions
    assert "Reject None with a TypeError" in spec.assertions
    assert "Run in O(1) time" in spec.assertions


def test_load_spec_context_is_raw_markdown() -> None:
    spec = load_spec(FIXTURE_PATH)
    assert "# Compute Function Spec" in spec.context
    assert "Non-goals" in spec.context


def test_load_spec_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_spec(tmp_path / "no_such_file.md")


def test_load_spec_empty_file(tmp_path: Path) -> None:
    empty = tmp_path / "empty.md"
    empty.write_text("")
    spec = load_spec(empty)
    assert spec.title is None
    assert spec.assertions == []


def test_format_as_context_contains_title_and_assertions() -> None:
    spec = load_spec(FIXTURE_PATH)
    rendered = format_as_context(spec)
    assert "Compute Function Spec" in rendered
    assert "Assertions (5)" in rendered
    assert "Accepts any integer" in rendered
    assert "Full spec" in rendered
