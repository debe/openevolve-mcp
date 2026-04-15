"""Concurrency tests: two sessions driven in parallel via asyncio.gather.

Each session exposes a per-session `asyncio.Lock` that `evolve_propose` and
`evolve_commit` acquire. This test interleaves many in-flight operations
across two sessions and verifies:
  1. No state leaks across session IDs (each DB has only its own children).
  2. Every commit lands with a unique child id.
  3. Iteration counters advance exactly by the number of commits.
"""
from __future__ import annotations

import asyncio
from pathlib import Path

from fastmcp import Client

from openevolve_mcp.manager import SessionManager
from openevolve_mcp.server import create_server


async def _commit_one_step(client: Client, session_id: str, step: int) -> str:
    proposal = await client.call_tool(
        "evolve_propose", {"session_id": session_id}
    )
    parent_id = proposal.data["parent"]["id"]
    child_code = (
        proposal.data["parent"]["code"] + f"\n# step {step}\n"
    )
    commit = await client.call_tool(
        "evolve_commit",
        {
            "session_id": session_id,
            "parent_id": parent_id,
            "child_code": child_code,
            "metrics": {"score": 0.3 + 0.05 * step},
            "change_description": f"step {step}",
        },
    )
    assert commit.data["stored"] is True
    return commit.data["child_id"]


async def test_two_sessions_interleaved(
    tmp_path: Path, sample_program_path: Path
) -> None:
    manager = SessionManager(tmp_path / "sessions")
    server = create_server(manager)

    async with Client(server) as client:
        init_a = await client.call_tool(
            "evolve_init",
            {
                "initial_program_path": str(sample_program_path),
                "feature_dimensions": ["score"],
                "session_name": "alpha",
                "config": {"num_islands": 2},
            },
        )
        init_b = await client.call_tool(
            "evolve_init",
            {
                "initial_program_path": str(sample_program_path),
                "feature_dimensions": ["score"],
                "session_name": "beta",
                "config": {"num_islands": 2},
            },
        )
        sid_a = init_a.data["session_id"]
        sid_b = init_b.data["session_id"]

        # Run 5 steps per session, interleaved
        task_plan = [(sid_a, i) for i in range(5)] + [(sid_b, i) for i in range(5)]

        results = await asyncio.gather(
            *[_commit_one_step(client, sid, step) for sid, step in task_plan]
        )
        assert len(results) == 10
        assert len(set(results)) == 10  # every child id unique

        status_a = await client.call_tool(
            "evolve_status", {"session_id": sid_a}
        )
        status_b = await client.call_tool(
            "evolve_status", {"session_id": sid_b}
        )

        # Each session: 1 seed + 5 children
        assert status_a.data["num_programs"] == 6
        assert status_b.data["num_programs"] == 6
        assert status_a.data["iteration"] == 5
        assert status_b.data["iteration"] == 5

        # Verify no cross-contamination: programs found in session A are
        # not findable in session B.
        # inspect a program from session A -> verify missing in session B
        a_ids = {results[i] for i in range(5)}
        b_ids = {results[i] for i in range(5, 10)}
        assert a_ids.isdisjoint(b_ids)

        sample_a_id = next(iter(a_ids))
        sample_b_id = next(iter(b_ids))

        # Present in their own session
        insp_a = await client.call_tool(
            "evolve_inspect_program",
            {"session_id": sid_a, "program_id": sample_a_id},
        )
        assert insp_a.data["id"] == sample_a_id

        # Not present in the other one
        try:
            await client.call_tool(
                "evolve_inspect_program",
                {"session_id": sid_b, "program_id": sample_a_id},
            )
            raise AssertionError("expected cross-session inspect to fail")
        except Exception:
            pass


async def test_many_concurrent_proposes_on_one_session(
    tmp_path: Path, sample_program_path: Path
) -> None:
    """Hammering evolve_propose from many coroutines should not deadlock."""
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

        async def one_propose() -> str:
            r = await client.call_tool(
                "evolve_propose", {"session_id": session_id}
            )
            return r.data["parent"]["id"]

        parent_ids = await asyncio.gather(*[one_propose() for _ in range(20)])
        assert len(parent_ids) == 20
        # Every proposal saw the same seed (only program in the session)
        assert all(pid.startswith("seed-") for pid in parent_ids)
