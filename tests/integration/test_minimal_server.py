"""Integration tests for the minimal FastMCP server surface.

Uses FastMCP's in-process `Client` (no stdio, no subprocess) to drive the
server directly and assert round-trip behaviour over all registered tools.
"""
from __future__ import annotations

from pathlib import Path

import pytest
from fastmcp import Client

from openevolve_mcp.manager import SessionManager
from openevolve_mcp.server import create_server


async def test_init_status_close_round_trip(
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
                "session_name": "alpha",
            },
        )
        session_id = init.data["session_id"]
        assert init.data["name"] == "alpha"
        assert init.data["num_islands"] == 5
        assert init.data["iteration"] == 0
        assert init.data["feature_dimensions"] == ["pass_rate", "complexity"]

        status = await client.call_tool("evolve_status", {"session_id": session_id})
        assert status.data["num_programs"] == 1
        assert status.data["iteration"] == 0
        assert status.data["best"]["id"].startswith("seed-")
        assert status.data["feature_dimensions"] == ["pass_rate", "complexity"]

        close = await client.call_tool(
            "evolve_close", {"session_id": session_id, "checkpoint": False}
        )
        assert close.data["checkpoint_path"] is None

        # session should be gone now
        with pytest.raises(Exception):
            await client.call_tool("evolve_status", {"session_id": session_id})


async def test_init_rejects_missing_initial_program(tmp_path: Path) -> None:
    manager = SessionManager(tmp_path / "sessions")
    server = create_server(manager)

    async with Client(server) as client:
        with pytest.raises(Exception):
            await client.call_tool(
                "evolve_init",
                {
                    "initial_program_path": str(tmp_path / "nope.py"),
                    "feature_dimensions": ["score"],
                },
            )
