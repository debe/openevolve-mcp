"""End-to-end loop test: init → propose → commit ×5 → status.

Drives the FastMCP server in-process and simulates Claude Code producing
five successive child mutations with deterministic metrics. Verifies
iteration bookkeeping, best-program tracking, and that each commit is
accepted into an island.
"""
from __future__ import annotations

from pathlib import Path

import pytest
from fastmcp import Client

from openevolve_mcp.manager import SessionManager
from openevolve_mcp.server import create_server


async def test_five_iteration_loop(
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
                "config": {"num_islands": 3, "population_size": 50},
                "seed_metrics": {"pass_rate": 0.2, "complexity": 0.4},
            },
        )
        session_id = init.data["session_id"]
        assert init.data["num_islands"] == 3

        # Simulate five iterations of monotonically-improving children.
        # `score` is a non-feature metric, so it becomes fitness directly
        # (see openevolve.utils.metrics_utils.get_fitness_score).
        scores_submitted: list[float] = []
        for step in range(5):
            proposal = await client.call_tool(
                "evolve_propose", {"session_id": session_id}
            )
            parent_id = proposal.data["parent"]["id"]
            child_code = proposal.data["parent"]["code"] + f"\n# mutation {step}\n"
            score = 0.4 + 0.1 * step  # 0.4, 0.5, 0.6, 0.7, 0.8

            commit = await client.call_tool(
                "evolve_commit",
                {
                    "session_id": session_id,
                    "parent_id": parent_id,
                    "child_code": child_code,
                    "metrics": {
                        "pass_rate": 0.3,
                        "complexity": 0.5,
                        "score": score,
                    },
                    "change_description": f"Mutation step {step}",
                },
            )
            c = commit.data
            assert c["stored"] is True
            assert c["iteration"] == step + 1
            assert c["generation"] >= 1
            assert c["island_idx"] is not None
            assert c["num_programs"] == step + 2  # seed + step + 1
            scores_submitted.append(score)

        # After five monotonically improving commits, the final commit must
        # have been the new best.
        assert commit.data["is_new_best"] is True

        status = await client.call_tool("evolve_status", {"session_id": session_id})
        s = status.data
        assert s["num_programs"] == 6  # seed + 5 children
        assert s["iteration"] == 5
        best = s["best"]
        assert best["metrics"]["score"] == pytest.approx(max(scores_submitted))
        assert best["generation"] >= 1


async def test_commit_rejects_missing_feature_dimension(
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
        parent_id = proposal.data["parent"]["id"]

        with pytest.raises(Exception):  # FastMCP wraps the error
            await client.call_tool(
                "evolve_commit",
                {
                    "session_id": session_id,
                    "parent_id": parent_id,
                    "child_code": "def compute(x): return x * 3\n",
                    "metrics": {"pass_rate": 0.9},  # missing "complexity"
                },
            )


async def test_commit_rejects_unknown_parent(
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
            },
        )
        session_id = init.data["session_id"]

        with pytest.raises(Exception):
            await client.call_tool(
                "evolve_commit",
                {
                    "session_id": session_id,
                    "parent_id": "not-a-real-parent",
                    "child_code": "x = 1",
                    "metrics": {"score": 0.5},
                },
            )
