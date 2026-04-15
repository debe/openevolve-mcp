"""Tests for openevolve_mcp.manager.SessionManager."""
from __future__ import annotations

from pathlib import Path

import pytest

from openevolve_mcp.errors import SessionConfigError, UnknownSessionError
from openevolve_mcp.manager import SessionManager


async def test_create_session_seeds_initial_program(
    tmp_path: Path, sample_program_path: Path
) -> None:
    manager = SessionManager(tmp_path / "sessions")
    session = await manager.create(
        initial_program_path=sample_program_path,
        feature_dimensions=["pass_rate", "complexity"],
    )
    assert len(session.db.programs) == 1
    seed_program = next(iter(session.db.programs.values()))
    assert seed_program.code == sample_program_path.read_text()
    assert seed_program.metrics == {"pass_rate": 0.0, "complexity": 0.0}
    assert seed_program.generation == 0
    assert seed_program.parent_id is None
    assert session.iteration == 0
    assert session.output_dir.exists()


async def test_create_session_with_seed_metrics(
    tmp_path: Path, sample_program_path: Path
) -> None:
    manager = SessionManager(tmp_path / "sessions")
    session = await manager.create(
        initial_program_path=sample_program_path,
        feature_dimensions=["pass_rate"],
        seed_metrics={"pass_rate": 0.73},
    )
    seed = next(iter(session.db.programs.values()))
    assert seed.metrics["pass_rate"] == pytest.approx(0.73)


async def test_create_session_honours_config_dict(
    tmp_path: Path, sample_program_path: Path
) -> None:
    manager = SessionManager(tmp_path / "sessions")
    session = await manager.create(
        initial_program_path=sample_program_path,
        feature_dimensions=["score"],
        config={"num_islands": 3, "population_size": 50},
    )
    assert session.db_config.num_islands == 3
    assert session.db_config.population_size == 50


async def test_create_rejects_missing_initial_program(tmp_path: Path) -> None:
    manager = SessionManager(tmp_path / "sessions")
    with pytest.raises(SessionConfigError):
        await manager.create(
            initial_program_path=tmp_path / "does-not-exist.py",
            feature_dimensions=["score"],
        )


async def test_get_unknown_session_raises(tmp_path: Path) -> None:
    manager = SessionManager(tmp_path / "sessions")
    with pytest.raises(UnknownSessionError):
        await manager.get("nope")


async def test_close_removes_session(
    tmp_path: Path, sample_program_path: Path
) -> None:
    manager = SessionManager(tmp_path / "sessions")
    session = await manager.create(
        initial_program_path=sample_program_path,
        feature_dimensions=["score"],
    )
    sid = session.session_id
    await manager.close(sid)
    with pytest.raises(UnknownSessionError):
        await manager.get(sid)


async def test_list_sessions_round_trip(
    tmp_path: Path, sample_program_path: Path
) -> None:
    manager = SessionManager(tmp_path / "sessions")
    before = await manager.list_sessions()
    assert before == []

    session_a = await manager.create(
        initial_program_path=sample_program_path,
        feature_dimensions=["score"],
        session_name="alpha",
    )
    session_b = await manager.create(
        initial_program_path=sample_program_path,
        feature_dimensions=["score"],
        session_name="beta",
    )
    after = await manager.list_sessions()
    names = {entry["name"] for entry in after}
    assert names == {"alpha", "beta"}
    sids = {entry["session_id"] for entry in after}
    assert sids == {session_a.session_id, session_b.session_id}
    for entry in after:
        assert entry["num_programs"] == 1
        assert entry["iteration"] == 0
