"""Checkpoint and resume integration tests.

Flow: create a session, commit a few children, checkpoint, close, throw
away the SessionManager, create a fresh one, resume from the saved
checkpoint, and confirm the state survived.
"""
from __future__ import annotations

from pathlib import Path

import pytest
from fastmcp import Client

from openevolve_mcp.manager import SessionManager
from openevolve_mcp.server import create_server


async def test_init_commit_checkpoint_resume(
    tmp_path: Path, sample_program_path: Path
) -> None:
    root = tmp_path / "sessions"

    # Phase 1: run a small evolution loop, then checkpoint and close.
    manager_a = SessionManager(root)
    server_a = create_server(manager_a)
    async with Client(server_a) as client:
        init = await client.call_tool(
            "evolve_init",
            {
                "initial_program_path": str(sample_program_path),
                "feature_dimensions": ["pass_rate", "complexity"],
                "config": {"num_islands": 3},
                "seed_metrics": {"pass_rate": 0.1, "complexity": 0.5},
                "session_name": "rehydrate-me",
            },
        )
        session_id_a = init.data["session_id"]
        output_dir = init.data["output_dir"]

        for step in range(3):
            proposal = await client.call_tool(
                "evolve_propose", {"session_id": session_id_a}
            )
            parent_id = proposal.data["parent"]["id"]
            await client.call_tool(
                "evolve_commit",
                {
                    "session_id": session_id_a,
                    "parent_id": parent_id,
                    "child_code": proposal.data["parent"]["code"] + f"\n# {step}",
                    "metrics": {
                        "pass_rate": 0.4,
                        "complexity": 0.6,
                        "score": 0.5 + 0.1 * step,
                    },
                    "change_description": f"step {step}",
                },
            )

        checkpoint = await client.call_tool(
            "evolve_checkpoint", {"session_id": session_id_a}
        )
        checkpoint_path = checkpoint.data["checkpoint_path"]
        assert checkpoint.data["num_programs"] == 4  # seed + 3 children
        assert checkpoint.data["iteration"] == 3

        close = await client.call_tool(
            "evolve_close",
            {"session_id": session_id_a, "checkpoint": False},
        )
        assert close.data["checkpoint_path"] is None

    assert (Path(checkpoint_path) / "session.json").is_file()
    assert (Path(checkpoint_path) / "db" / "metadata.json").is_file()

    # Phase 2: spin up a fresh manager + server and resume.
    manager_b = SessionManager(root)
    server_b = create_server(manager_b)
    async with Client(server_b) as client:
        resume = await client.call_tool(
            "evolve_resume", {"checkpoint_path": checkpoint_path}
        )
        r = resume.data
        assert r["num_programs"] == 4
        assert r["iteration"] == 3
        assert r["num_islands"] == 3
        assert r["feature_dimensions"] == ["pass_rate", "complexity"]
        assert r["name"] == "rehydrate-me"
        resumed_id = r["session_id"]

        status = await client.call_tool(
            "evolve_status", {"session_id": resumed_id}
        )
        assert status.data["num_programs"] == 4
        assert status.data["iteration"] == 3

        # A further commit should continue the iteration counter
        proposal = await client.call_tool(
            "evolve_propose", {"session_id": resumed_id}
        )
        parent_id = proposal.data["parent"]["id"]
        commit = await client.call_tool(
            "evolve_commit",
            {
                "session_id": resumed_id,
                "parent_id": parent_id,
                "child_code": proposal.data["parent"]["code"] + "\n# after resume",
                "metrics": {
                    "pass_rate": 0.5,
                    "complexity": 0.6,
                    "score": 0.95,
                },
            },
        )
        assert commit.data["iteration"] == 4
        assert commit.data["num_programs"] == 5


async def test_resume_fails_on_missing_checkpoint(tmp_path: Path) -> None:
    manager = SessionManager(tmp_path / "sessions")
    server = create_server(manager)
    async with Client(server) as client:
        with pytest.raises(Exception):
            await client.call_tool(
                "evolve_resume",
                {"checkpoint_path": str(tmp_path / "does-not-exist")},
            )


async def test_close_with_checkpoint_true_writes_files(
    tmp_path: Path, sample_program_path: Path
) -> None:
    manager = SessionManager(tmp_path / "sessions")
    server = create_server(manager)
    async with Client(server) as client:
        init = await client.call_tool(
            "evolve_init",
            {
                "initial_program_path": str(sample_program_path),
                "feature_dimensions": ["score"],
                "session_name": "auto-checkpoint",
            },
        )
        session_id = init.data["session_id"]
        output_dir = Path(init.data["output_dir"])

        close = await client.call_tool(
            "evolve_close",
            {"session_id": session_id, "checkpoint": True},
        )
        assert close.data["checkpoint_path"] == str(output_dir)
        assert (output_dir / "session.json").is_file()
        assert (output_dir / "db" / "metadata.json").is_file()
