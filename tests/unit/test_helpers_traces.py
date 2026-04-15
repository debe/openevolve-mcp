"""Tests for openevolve_mcp.helpers.traces."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from openevolve_mcp.helpers.traces import (
    DiffReport,
    Trace,
    TraceEvent,
    diff_outputs,
    iter_events,
    replay,
)


FIXTURE_PATH = Path(__file__).parents[1] / "fixtures" / "trace.jsonl"


def test_iter_events_yields_three_events() -> None:
    events = list(iter_events(FIXTURE_PATH))
    assert len(events) == 3
    assert all(isinstance(e, TraceEvent) for e in events)
    assert events[0].input == 1
    assert events[0].expected_output == 2
    assert events[2].input == -3
    assert events[2].expected_output == -6


def test_trace_from_path_materialises_all_events() -> None:
    trace = Trace.from_path(FIXTURE_PATH)
    assert len(trace.events) == 3
    assert trace.inputs == [1, 5, -3]
    assert trace.expected_outputs == [2, 10, -6]


def test_trace_from_path_missing_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        Trace.from_path(tmp_path / "nope.jsonl")


def test_iter_events_malformed_line_raises(tmp_path: Path) -> None:
    bad = tmp_path / "bad.jsonl"
    bad.write_text("{not valid json}\n")
    with pytest.raises(ValueError, match="Malformed JSONL"):
        list(iter_events(bad))


def test_iter_events_non_object_row_raises(tmp_path: Path) -> None:
    arr = tmp_path / "arr.jsonl"
    arr.write_text("[1, 2, 3]\n")
    with pytest.raises(ValueError, match="not an object"):
        list(iter_events(arr))


def test_diff_outputs_exact_match() -> None:
    report = diff_outputs([1, 2, 3], [1, 2, 3])
    assert isinstance(report, DiffReport)
    assert report.matches == 3
    assert report.total == 3
    assert report.pass_rate == 1.0
    assert report.mismatches == []


def test_diff_outputs_partial_match() -> None:
    report = diff_outputs([1, 2, 3], [1, 99, 3])
    assert report.matches == 2
    assert report.total == 3
    assert report.pass_rate == pytest.approx(2 / 3)
    assert len(report.mismatches) == 1
    assert report.mismatches[0]["index"] == 1


def test_diff_outputs_length_mismatch() -> None:
    report = diff_outputs([1, 2, 3], [1, 2])
    assert report.matches == 0
    assert report.total == 3
    assert report.pass_rate == 0.0
    assert report.mismatches[0]["reason"] == "length mismatch"


def test_diff_outputs_numeric_tolerance() -> None:
    report = diff_outputs([1.0, 2.0], [1.01, 2.0], tolerance=0.02)
    assert report.matches == 2


def test_diff_outputs_nested_dict() -> None:
    exp = [{"a": 1, "b": [1, 2]}]
    act = [{"a": 1, "b": [1, 2]}]
    assert diff_outputs(exp, act).pass_rate == 1.0
    act_bad = [{"a": 1, "b": [1, 3]}]
    assert diff_outputs(exp, act_bad).pass_rate == 0.0


def test_diff_outputs_as_metrics_shape() -> None:
    report = diff_outputs([1, 2, 3], [1, 2, 99])
    metrics = report.as_metrics()
    assert set(metrics.keys()) == {"pass_rate", "total_events", "matches", "mismatches"}
    assert metrics["pass_rate"] == pytest.approx(2 / 3)


def test_replay_invokes_runner_per_event() -> None:
    trace = Trace.from_path(FIXTURE_PATH)
    calls: list[Any] = []

    def runner(program_path: Path, inp: Any) -> Any:
        calls.append((program_path, inp))
        return inp * 2  # pretend perfect implementation

    outputs = replay(Path("/fake/program.py"), trace, runner)
    assert outputs == [2, 10, -6]
    assert len(calls) == 3
    assert all(c[0] == Path("/fake/program.py") for c in calls)
