"""Integration tests for the auxiliary evolve_* tools."""
from __future__ import annotations

from pathlib import Path

import pytest
from fastmcp import Client

from openevolve_mcp.manager import SessionManager
from openevolve_mcp.server import create_server


async def _init_and_seed(
    client: Client, program_path: Path, feature_dims: list[str]
) -> str:
    init = await client.call_tool(
        "evolve_init",
        {
            "initial_program_path": str(program_path),
            "feature_dimensions": feature_dims,
            "config": {"num_islands": 3},
        },
    )
    return init.data["session_id"]


async def test_evolve_best_empty_vs_populated(
    tmp_path: Path, sample_program_path: Path
) -> None:
    manager = SessionManager(tmp_path / "sessions")
    server = create_server(manager)
    async with Client(server) as client:
        session_id = await _init_and_seed(
            client, sample_program_path, ["score"]
        )
        best = await client.call_tool(
            "evolve_best", {"session_id": session_id}
        )
        assert best.data["found"] is True
        assert best.data["id"].startswith("seed-")
        assert best.data["generation"] == 0


async def test_evolve_inspect_program_roundtrip(
    tmp_path: Path, sample_program_path: Path
) -> None:
    manager = SessionManager(tmp_path / "sessions")
    server = create_server(manager)
    async with Client(server) as client:
        session_id = await _init_and_seed(
            client, sample_program_path, ["score"]
        )
        best = await client.call_tool(
            "evolve_best", {"session_id": session_id}
        )
        seed_id = best.data["id"]
        inspect = await client.call_tool(
            "evolve_inspect_program",
            {"session_id": session_id, "program_id": seed_id},
        )
        assert inspect.data["id"] == seed_id
        assert inspect.data["code"] == sample_program_path.read_text()
        assert inspect.data["generation"] == 0


async def test_evolve_inspect_unknown_program(
    tmp_path: Path, sample_program_path: Path
) -> None:
    manager = SessionManager(tmp_path / "sessions")
    server = create_server(manager)
    async with Client(server) as client:
        session_id = await _init_and_seed(
            client, sample_program_path, ["score"]
        )
        with pytest.raises(Exception):
            await client.call_tool(
                "evolve_inspect_program",
                {"session_id": session_id, "program_id": "nonexistent"},
            )


async def test_evolve_migrate_returns_stats(
    tmp_path: Path, sample_program_path: Path
) -> None:
    manager = SessionManager(tmp_path / "sessions")
    server = create_server(manager)
    async with Client(server) as client:
        session_id = await _init_and_seed(
            client, sample_program_path, ["score"]
        )
        result = await client.call_tool(
            "evolve_migrate", {"session_id": session_id}
        )
        assert result.data["migrated"] is True
        assert len(result.data["island_sizes_before"]) == 3
        assert len(result.data["island_sizes_after"]) == 3
        assert len(result.data["island_generations"]) == 3


async def test_evolve_list_sessions(
    tmp_path: Path, sample_program_path: Path
) -> None:
    manager = SessionManager(tmp_path / "sessions")
    server = create_server(manager)
    async with Client(server) as client:
        empty = await client.call_tool("evolve_list_sessions", {})
        assert empty.data == []

        init = await client.call_tool(
            "evolve_init",
            {
                "initial_program_path": str(sample_program_path),
                "feature_dimensions": ["score"],
                "session_name": "foo",
            },
        )
        listed = await client.call_tool("evolve_list_sessions", {})
        assert len(listed.data) == 1
        assert listed.data[0]["name"] == "foo"
        assert listed.data[0]["session_id"] == init.data["session_id"]
        assert listed.data[0]["num_programs"] == 1


async def test_evolve_apply_diff_happy_path(
    tmp_path: Path, sample_program_path: Path
) -> None:
    manager = SessionManager(tmp_path / "sessions")
    server = create_server(manager)
    async with Client(server) as client:
        session_id = await _init_and_seed(
            client, sample_program_path, ["score"]
        )
        proposal = await client.call_tool(
            "evolve_propose", {"session_id": session_id}
        )
        parent_id = proposal.data["parent"]["id"]

        diff = (
            "<<<<<<< SEARCH\n"
            "    return x * 2\n"
            "=======\n"
            "    return x * 3\n"
            ">>>>>>> REPLACE\n"
        )
        result = await client.call_tool(
            "evolve_apply_diff",
            {
                "session_id": session_id,
                "parent_id": parent_id,
                "diff_text": diff,
            },
        )
        assert result.data["num_blocks_parsed"] == 1
        assert result.data["num_blocks_applied"] == 1
        assert "return x * 3" in result.data["child_code"]
        assert "return x * 2" not in result.data["child_code"]


async def test_evolve_apply_diff_no_match_raises(
    tmp_path: Path, sample_program_path: Path
) -> None:
    manager = SessionManager(tmp_path / "sessions")
    server = create_server(manager)
    async with Client(server) as client:
        session_id = await _init_and_seed(
            client, sample_program_path, ["score"]
        )
        proposal = await client.call_tool(
            "evolve_propose", {"session_id": session_id}
        )
        parent_id = proposal.data["parent"]["id"]

        diff = (
            "<<<<<<< SEARCH\n"
            "    this line does not exist\n"
            "=======\n"
            "    replacement\n"
            ">>>>>>> REPLACE\n"
        )
        with pytest.raises(Exception):
            await client.call_tool(
                "evolve_apply_diff",
                {
                    "session_id": session_id,
                    "parent_id": parent_id,
                    "diff_text": diff,
                },
            )


async def test_evolve_apply_diff_empty_text_raises(
    tmp_path: Path, sample_program_path: Path
) -> None:
    manager = SessionManager(tmp_path / "sessions")
    server = create_server(manager)
    async with Client(server) as client:
        session_id = await _init_and_seed(
            client, sample_program_path, ["score"]
        )
        proposal = await client.call_tool(
            "evolve_propose", {"session_id": session_id}
        )
        parent_id = proposal.data["parent"]["id"]
        with pytest.raises(Exception):
            await client.call_tool(
                "evolve_apply_diff",
                {
                    "session_id": session_id,
                    "parent_id": parent_id,
                    "diff_text": "no diff markers here",
                },
            )
