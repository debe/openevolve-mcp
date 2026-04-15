"""JSONL session trace helpers.

Thin utilities for reading recorded session traces (one JSON object per
line), iterating their events, replaying them against a candidate program,
and comparing actual output against expected output.

Like `specs`, this is a helper Claude Code imports directly in its own
session. The MCP server never invokes it on commit.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator


@dataclass
class TraceEvent:
    """One event from a JSONL trace file.

    `data` is the parsed JSON object verbatim — no field schema is
    assumed. Conveniences for `input` and `expected_output` look at the
    obvious field names and fall back to None.
    """

    index: int
    data: dict[str, Any]

    @property
    def input(self) -> Any:
        return self.data.get("input")

    @property
    def expected_output(self) -> Any:
        for key in ("expected_output", "output", "expected"):
            if key in self.data:
                return self.data[key]
        return None


@dataclass
class Trace:
    path: Path
    events: list[TraceEvent] = field(default_factory=list)

    @classmethod
    def from_path(cls, path: str | Path) -> "Trace":
        resolved = Path(path).expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Trace file not found: {resolved}")
        events = list(iter_events(resolved))
        return cls(path=resolved, events=events)

    @property
    def inputs(self) -> list[Any]:
        return [e.input for e in self.events]

    @property
    def expected_outputs(self) -> list[Any]:
        return [e.expected_output for e in self.events]


def iter_events(path: str | Path) -> Iterator[TraceEvent]:
    """Yield `TraceEvent` objects one at a time without buffering the file."""
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Trace file not found: {resolved}")
    with resolved.open("r", encoding="utf-8") as f:
        idx = 0
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                data = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Malformed JSONL at {resolved}:{idx + 1}: {exc.msg}"
                ) from exc
            if not isinstance(data, dict):
                raise ValueError(
                    f"JSONL row at {resolved}:{idx + 1} is not an object"
                )
            yield TraceEvent(index=idx, data=data)
            idx += 1


@dataclass
class DiffReport:
    """Outcome of comparing expected and actual trace outputs."""

    total: int
    matches: int
    mismatches: list[dict[str, Any]]

    @property
    def pass_rate(self) -> float:
        return self.matches / self.total if self.total else 0.0

    def as_metrics(self) -> dict[str, float]:
        """Convert to a metrics dict suitable for `evolve_commit`."""
        return {
            "pass_rate": self.pass_rate,
            "total_events": float(self.total),
            "matches": float(self.matches),
            "mismatches": float(len(self.mismatches)),
        }


def diff_outputs(
    expected: list[Any],
    actual: list[Any],
    *,
    tolerance: float = 0.0,
) -> DiffReport:
    """Compare two same-length lists of outputs element by element.

    Numeric comparisons use `tolerance` (default 0, exact). Nested
    dict/list structures are walked recursively.
    """
    if len(expected) != len(actual):
        return DiffReport(
            total=max(len(expected), len(actual)),
            matches=0,
            mismatches=[
                {
                    "reason": "length mismatch",
                    "expected_length": len(expected),
                    "actual_length": len(actual),
                }
            ],
        )

    matches = 0
    mismatches: list[dict[str, Any]] = []
    for i, (exp, act) in enumerate(zip(expected, actual)):
        if _values_match(exp, act, tolerance):
            matches += 1
        else:
            mismatches.append({"index": i, "expected": exp, "actual": act})
    return DiffReport(total=len(expected), matches=matches, mismatches=mismatches)


def _values_match(expected: Any, actual: Any, tolerance: float) -> bool:
    if isinstance(expected, float) or isinstance(actual, float):
        try:
            return abs(float(expected) - float(actual)) <= tolerance
        except (TypeError, ValueError):
            return False
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            return False
        if set(expected.keys()) != set(actual.keys()):
            return False
        return all(_values_match(expected[k], actual[k], tolerance) for k in expected)
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(expected) != len(actual):
            return False
        return all(_values_match(e, a, tolerance) for e, a in zip(expected, actual))
    return expected == actual


def replay(
    program_path: str | Path,
    trace: Trace,
    runner: Callable[[Path, Any], Any],
) -> list[Any]:
    """Run a user-supplied runner over every event in `trace`.

    The runner callback receives `(program_path, event_input)` and is
    expected to return the program's output for that input. Keeping the
    runner external means this helper doesn't care how the program is
    invoked — import, subprocess, HTTP, container, whatever.
    """
    resolved = Path(program_path)
    return [runner(resolved, event.input) for event in trace.events]
