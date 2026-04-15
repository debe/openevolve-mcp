"""Tests for checkpoint_all() and install_shutdown_handlers()."""
from __future__ import annotations

import atexit
import signal
from pathlib import Path

import pytest

from openevolve_mcp.manager import SessionManager
from openevolve_mcp.server import install_shutdown_handlers


async def test_checkpoint_all_writes_every_session(
    tmp_path: Path, sample_program_path: Path
) -> None:
    manager = SessionManager(tmp_path / "sessions")
    s1 = await manager.create(
        initial_program_path=sample_program_path,
        feature_dimensions=["score"],
        session_name="alpha",
    )
    s2 = await manager.create(
        initial_program_path=sample_program_path,
        feature_dimensions=["score"],
        session_name="beta",
    )

    paths = await manager.checkpoint_all()
    assert len(paths) == 2

    by_name = {p.name: p for p in paths}
    assert "alpha" in by_name and "beta" in by_name
    for p in paths:
        assert (p / "session.json").is_file()
        assert (p / "db" / "metadata.json").is_file()

    # Idempotent — a second call should just overwrite
    paths_again = await manager.checkpoint_all()
    assert {p for p in paths_again} == {p for p in paths}


async def test_checkpoint_all_empty_manager(tmp_path: Path) -> None:
    manager = SessionManager(tmp_path / "sessions")
    paths = await manager.checkpoint_all()
    assert paths == []


def test_install_shutdown_handlers_is_idempotent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Installing the handlers should not raise and should register atexit."""
    registered: list[object] = []

    def fake_register(func, *args, **kwargs):  # type: ignore[no-untyped-def]
        registered.append(func)
        return func

    monkeypatch.setattr(atexit, "register", fake_register)
    previous_sigterm = signal.getsignal(signal.SIGTERM)

    try:
        manager = SessionManager(tmp_path / "sessions")
        install_shutdown_handlers(manager)
        assert len(registered) == 1
        assert signal.getsignal(signal.SIGTERM) is not previous_sigterm
    finally:
        signal.signal(signal.SIGTERM, previous_sigterm)
