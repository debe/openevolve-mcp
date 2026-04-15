"""Integration tests for evolve_propose."""
from __future__ import annotations

from pathlib import Path

from fastmcp import Client

from openevolve_mcp.manager import SessionManager
from openevolve_mcp.server import create_server


async def test_propose_returns_seed_as_parent(
    tmp_path: Path, sample_program_path: Path
) -> None:
    manager = SessionManager(tmp_path / "sessions")
    server = create_server(manager)

    async with Client(server) as client:
        init = await client.call_tool(
            "evolve_init",
            {
                "initial_program_path": str(sample_program_path),
                "feature_dimensions": ["pass_rate", "complexity"],
            },
        )
        session_id = init.data["session_id"]

        proposal = await client.call_tool(
            "evolve_propose", {"session_id": session_id}
        )
        p = proposal.data

        assert p["iteration"] == 0
        assert p["island_idx"] == 0
        assert p["current_island_generation"] == 0
        assert p["feature_dimensions"] == ["pass_rate", "complexity"]

        parent = p["parent"]
        assert parent["id"].startswith("seed-")
        assert parent["code"] == sample_program_path.read_text()
        assert parent["metrics"] == {"pass_rate": 0.0, "complexity": 0.0}
        assert parent["generation"] == 0
        assert parent["parent_id"] is None

        # Only one program exists, so inspirations come back empty
        assert p["inspirations"] == []

        # top_programs contains the seed with a code summary
        assert len(p["top_programs"]) == 1
        assert p["top_programs"][0]["id"] == parent["id"]
        assert "code_summary" in p["top_programs"][0]

        assert p["current_best"]["id"] == parent["id"]
        assert p["rendered_prompt"] is None


async def test_propose_respects_explicit_island_idx(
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
                "config": {"num_islands": 4},
            },
        )
        session_id = init.data["session_id"]

        proposal = await client.call_tool(
            "evolve_propose", {"session_id": session_id, "island_idx": 2}
        )
        assert proposal.data["island_idx"] == 2
