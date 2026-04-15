"""FastMCP server exposing OpenEvolve's database primitives to Claude Code.

The server is constructed with a `SessionManager` as a closure variable, so
tests can inject an isolated manager while `main()` wires up a default one
pointed at `~/.openevolve_mcp_sessions/` (or $OPENEVOLVE_MCP_ROOT).
"""
from __future__ import annotations

import asyncio
import atexit
import json
import os
import signal
import sys
import time
import types
import uuid
from pathlib import Path
from typing import Any

from fastmcp import FastMCP

from openevolve_mcp._oe import (
    Program,
    apply_diff_blocks,
    extract_diffs,
)
from openevolve_mcp._version import __version__
from openevolve_mcp.errors import (
    FeatureDimensionMismatch,
    MCPToolError,
    UnknownProgramError,
)
from openevolve_mcp.manager import SessionManager

ARTIFACT_SIZE_CAP_BYTES = 32 * 1024


def create_server(
    manager: SessionManager, *, name: str = "openevolve-mcp"
) -> FastMCP:
    """Build a FastMCP app backed by `manager`.

    Every tool closes over `manager`, so the server itself owns no state
    beyond what FastMCP tracks internally.
    """
    mcp: FastMCP = FastMCP(name)

    @mcp.tool(
        name="evolve_init",
        description=(
            "Create a new evolution session seeded with an initial program. "
            "`feature_dimensions` is authoritative and overwrites whatever is "
            "in `config` / `config_yaml_path`. Returns the session id, which "
            "must be passed to every subsequent tool call."
        ),
    )
    async def evolve_init(
        initial_program_path: str,
        feature_dimensions: list[str],
        output_dir: str | None = None,
        config: dict[str, Any] | None = None,
        config_yaml_path: str | None = None,
        session_name: str | None = None,
        language: str = "python",
        seed_metrics: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        session = await manager.create(
            initial_program_path=initial_program_path,
            feature_dimensions=feature_dimensions,
            output_dir=output_dir,
            config=config,
            config_yaml_path=config_yaml_path,
            session_name=session_name,
            language=language,
            seed_metrics=seed_metrics,
        )
        return {
            "session_id": session.session_id,
            "name": session.name,
            "iteration": session.iteration,
            "num_islands": session.db_config.num_islands,
            "feature_dimensions": list(session.feature_dimensions),
            "output_dir": str(session.output_dir),
        }

    @mcp.tool(
        name="evolve_status",
        description=(
            "Return a snapshot of an evolution session: total programs, "
            "per-island stats, current best program, and iteration counter."
        ),
    )
    async def evolve_status(session_id: str) -> dict[str, Any]:
        session = await manager.get(session_id)
        db = session.db
        best = db.get_best_program()
        return {
            "session_id": session.session_id,
            "name": session.name,
            "iteration": session.iteration,
            "num_programs": len(db.programs),
            "current_island": db.current_island,
            "island_generations": list(db.island_generations),
            "island_sizes": [len(island) for island in db.islands],
            "feature_dimensions": list(session.feature_dimensions),
            "best": _summarise_program(best) if best else None,
        }

    @mcp.tool(
        name="evolve_propose",
        description=(
            "Sample a parent program from the requested island and return the "
            "context Claude Code needs to write a mutation: parent code + "
            "metrics, inspirations from the same island, the current best "
            "program, top programs overall, and iteration bookkeeping."
        ),
    )
    async def evolve_propose(
        session_id: str,
        island_idx: int | None = None,
        num_inspirations: int = 5,
        num_top_programs: int = 3,
        include_rendered_prompt: bool = False,
    ) -> dict[str, Any]:
        session = await manager.get(session_id)
        async with session.lock:
            db = session.db
            target_island = (
                island_idx if island_idx is not None else db.current_island
            )
            parent, inspirations = db.sample_from_island(
                target_island, num_inspirations=num_inspirations
            )
            top_programs = db.get_top_programs(n=num_top_programs)
            best = db.get_best_program()

            return {
                "session_id": session.session_id,
                "iteration": session.iteration,
                "island_idx": target_island,
                "current_island_generation": db.island_generations[target_island],
                "parent": _program_full(parent),
                "inspirations": [_program_full(p) for p in inspirations],
                "top_programs": [_program_summary(p) for p in top_programs],
                "current_best": _summarise_program(best) if best else None,
                "feature_dimensions": list(session.feature_dimensions),
                "rendered_prompt": None,
            }

    @mcp.tool(
        name="evolve_commit",
        description=(
            "Submit a mutated child program. Required `metrics` must cover "
            "every configured feature dimension (keys may be a superset). "
            "The child is stored on the parent's island, the iteration "
            "counter advances, and island migration is auto-checked."
        ),
    )
    async def evolve_commit(
        session_id: str,
        parent_id: str,
        child_code: str,
        metrics: dict[str, float],
        artifacts: dict[str, str] | None = None,
        change_description: str = "",
        target_island: int | None = None,
    ) -> dict[str, Any]:
        session = await manager.get(session_id)
        async with session.lock:
            db = session.db
            parent = db.get(parent_id)
            if parent is None:
                raise UnknownProgramError(
                    f"Parent program {parent_id!r} not found in session "
                    f"{session.session_id!r}"
                )

            missing = set(session.feature_dimensions) - set(metrics.keys())
            if missing:
                raise FeatureDimensionMismatch(
                    f"Committed metrics are missing required feature "
                    f"dimensions: {sorted(missing)}. Required: "
                    f"{session.feature_dimensions}, got: "
                    f"{sorted(metrics.keys())}"
                )
            for key, value in metrics.items():
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise FeatureDimensionMismatch(
                        f"Metric {key!r} must be a number, got "
                        f"{type(value).__name__}"
                    )

            artifacts_json: str | None = None
            if artifacts:
                artifacts_json = json.dumps(dict(artifacts))
                total = len(artifacts_json.encode("utf-8"))
                if total > ARTIFACT_SIZE_CAP_BYTES:
                    raise MCPToolError(
                        f"Artifacts payload is {total} bytes, which exceeds "
                        f"the {ARTIFACT_SIZE_CAP_BYTES}-byte cap. Write large "
                        "artifacts to disk under session.output_dir and "
                        "reference them by filename instead."
                    )

            child_id = f"p_{uuid.uuid4().hex[:12]}"
            child = Program(
                id=child_id,
                code=child_code,
                language=session.language,
                parent_id=parent_id,
                generation=parent.generation + 1,
                metrics={k: float(v) for k, v in metrics.items()},
                iteration_found=session.iteration + 1,
                timestamp=time.time(),
                changes_description=change_description,
                artifacts_json=artifacts_json,
            )

            session.iteration += 1
            db.add(child, iteration=session.iteration, target_island=target_island)

            accepted = "island" in child.metadata
            assigned_island = child.metadata.get("island")

            migrated = False
            if accepted and assigned_island is not None:
                db.increment_island_generation(assigned_island)
                if db.should_migrate():
                    db.migrate_programs()
                    migrated = True

            best = db.get_best_program()
            is_new_best = best is not None and best.id == child_id

            return {
                "child_id": child_id,
                "stored": accepted,
                "is_new_best": is_new_best,
                "iteration": session.iteration,
                "generation": child.generation,
                "island_idx": assigned_island,
                "migrated": migrated,
                "num_programs": len(db.programs),
            }

    @mcp.tool(
        name="evolve_checkpoint",
        description=(
            "Write the session's database and manifest to its output_dir. "
            "Returns the checkpoint path and the iteration it represents. "
            "Safe to call repeatedly — each call overwrites the previous one."
        ),
    )
    async def evolve_checkpoint(session_id: str) -> dict[str, Any]:
        path = await manager.checkpoint(session_id)
        session = await manager.get(session_id)
        return {
            "checkpoint_path": str(path),
            "iteration": session.iteration,
            "num_programs": len(session.db.programs),
        }

    @mcp.tool(
        name="evolve_resume",
        description=(
            "Rehydrate a session from a previously-written checkpoint "
            "directory. A fresh session_id is issued; the session's "
            "output_dir is set to the checkpoint directory so subsequent "
            "commits land alongside the prior state."
        ),
    )
    async def evolve_resume(
        checkpoint_path: str, session_name: str | None = None
    ) -> dict[str, Any]:
        session = await manager.resume(
            checkpoint_path, session_name=session_name
        )
        return {
            "session_id": session.session_id,
            "name": session.name,
            "iteration": session.iteration,
            "num_programs": len(session.db.programs),
            "num_islands": session.db_config.num_islands,
            "feature_dimensions": list(session.feature_dimensions),
            "output_dir": str(session.output_dir),
        }

    @mcp.tool(
        name="evolve_best",
        description=(
            "Return the best program in a session. If `metric` is given, "
            "ranks by that metric; otherwise uses the session's combined "
            "fitness (combined_score if present, else average of "
            "non-feature metrics)."
        ),
    )
    async def evolve_best(
        session_id: str, metric: str | None = None
    ) -> dict[str, Any]:
        session = await manager.get(session_id)
        best = session.db.get_best_program(metric=metric)
        if best is None:
            return {"found": False}
        return {
            "found": True,
            "id": best.id,
            "code": best.code,
            "metrics": dict(best.metrics),
            "generation": best.generation,
            "parent_id": best.parent_id,
            "iteration_found": best.iteration_found,
            "changes_description": best.changes_description,
        }

    @mcp.tool(
        name="evolve_inspect_program",
        description=(
            "Return the full `Program` record for a given id in a session. "
            "Useful for debugging or for pulling a specific historical "
            "program back into context for a future mutation."
        ),
    )
    async def evolve_inspect_program(
        session_id: str, program_id: str
    ) -> dict[str, Any]:
        session = await manager.get(session_id)
        program = session.db.get(program_id)
        if program is None:
            raise UnknownProgramError(
                f"Program {program_id!r} not found in session "
                f"{session.session_id!r}"
            )
        return program.to_dict()

    @mcp.tool(
        name="evolve_migrate",
        description=(
            "Force island migration immediately, bypassing the normal "
            "generation-based check. Returns the island stats after "
            "migration so Claude Code can see the population redistribution."
        ),
    )
    async def evolve_migrate(session_id: str) -> dict[str, Any]:
        session = await manager.get(session_id)
        async with session.lock:
            db = session.db
            before_sizes = [len(island) for island in db.islands]
            db.migrate_programs()
            after_sizes = [len(island) for island in db.islands]
            return {
                "migrated": True,
                "island_sizes_before": before_sizes,
                "island_sizes_after": after_sizes,
                "island_generations": list(db.island_generations),
            }

    @mcp.tool(
        name="evolve_list_sessions",
        description=(
            "Return summaries of every session currently loaded into the "
            "server's memory. Does not auto-discover saved-but-not-loaded "
            "checkpoints on disk — use `evolve_resume` for those."
        ),
    )
    async def evolve_list_sessions() -> list[dict[str, Any]]:
        return await manager.list_sessions()

    @mcp.tool(
        name="evolve_apply_diff",
        description=(
            "Apply a SEARCH/REPLACE diff to a parent program's code and "
            "return the resulting child source. Pure helper — does not "
            "commit anything. Useful when Claude Code wants to author a "
            "mutation as a diff rather than a full rewrite, and wants to "
            "see the resolved child before calling evolve_commit. The diff "
            "format is the same one OpenEvolve's prompt templates ask for: "
            "`<<<<<<< SEARCH ... ======= ... >>>>>>> REPLACE` blocks."
        ),
    )
    async def evolve_apply_diff(
        session_id: str, parent_id: str, diff_text: str
    ) -> dict[str, Any]:
        session = await manager.get(session_id)
        parent = session.db.get(parent_id)
        if parent is None:
            raise UnknownProgramError(
                f"Parent program {parent_id!r} not found in session "
                f"{session.session_id!r}"
            )
        blocks = extract_diffs(diff_text)
        if not blocks:
            raise MCPToolError(
                "No SEARCH/REPLACE blocks parsed from diff_text. Expected "
                "format: <<<<<<< SEARCH ... ======= ... >>>>>>> REPLACE"
            )
        child_code, applied = apply_diff_blocks(parent.code, blocks)
        if applied == 0:
            raise MCPToolError(
                "None of the SEARCH blocks matched the parent code. "
                "Re-read the parent and try again, or author a full rewrite."
            )
        return {
            "child_code": child_code,
            "num_blocks_parsed": len(blocks),
            "num_blocks_applied": applied,
        }

    @mcp.tool(
        name="evolve_close",
        description=(
            "Close an active session and drop it from the in-memory map. "
            "When `checkpoint=True` (default), the session is checkpointed "
            "to its output_dir before being removed."
        ),
    )
    async def evolve_close(
        session_id: str, checkpoint: bool = True
    ) -> dict[str, Any]:
        checkpoint_path: str | None = None
        if checkpoint:
            path = await manager.checkpoint(session_id)
            checkpoint_path = str(path)
        await manager.close(session_id)
        return {"checkpoint_path": checkpoint_path}

    return mcp


def _summarise_program(program: Program) -> dict[str, Any]:
    return {
        "id": program.id,
        "metrics": dict(program.metrics),
        "generation": program.generation,
        "iteration_found": program.iteration_found,
        "parent_id": program.parent_id,
    }


def _program_full(program: Program) -> dict[str, Any]:
    """Full program snapshot for Claude to use as a mutation seed."""
    return {
        "id": program.id,
        "code": program.code,
        "metrics": dict(program.metrics),
        "generation": program.generation,
        "parent_id": program.parent_id,
        "changes_description": program.changes_description,
        "language": program.language,
    }


def _program_summary(program: Program, *, max_lines: int = 40) -> dict[str, Any]:
    """Compact summary of a program — first `max_lines` of code only."""
    lines = program.code.splitlines()
    snippet = "\n".join(lines[:max_lines])
    if len(lines) > max_lines:
        snippet += f"\n# ... ({len(lines) - max_lines} more lines truncated)"
    return {
        "id": program.id,
        "metrics": dict(program.metrics),
        "generation": program.generation,
        "code_summary": snippet,
    }


def _default_root() -> Path:
    env = os.environ.get("OPENEVOLVE_MCP_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    return Path.home() / ".openevolve_mcp_sessions"


def install_shutdown_handlers(manager: SessionManager) -> None:
    """Install atexit + SIGTERM hooks to checkpoint every live session.

    SIGINT is deliberately left to asyncio's default handling: it raises
    `KeyboardInterrupt` inside the FastMCP loop, which unwinds normally
    and then triggers atexit. SIGTERM does not trigger atexit by default,
    so we install an explicit handler that calls `sys.exit(0)` — that
    path runs atexit, which then flushes checkpoints.

    In contexts where signal handlers can't be installed (non-main thread,
    test runners), the call is a silent no-op.
    """

    def _checkpoint_on_exit() -> None:
        try:
            asyncio.run(manager.checkpoint_all())
        except RuntimeError as exc:
            print(
                f"[openevolve-mcp] shutdown checkpoint skipped: {exc}",
                file=sys.stderr,
            )
        except Exception as exc:  # noqa: BLE001 - best-effort on shutdown
            print(
                f"[openevolve-mcp] shutdown checkpoint failed: {exc}",
                file=sys.stderr,
            )

    atexit.register(_checkpoint_on_exit)

    def _sigterm_handler(
        signum: int, frame: types.FrameType | None
    ) -> None:
        sys.exit(0)

    try:
        signal.signal(signal.SIGTERM, _sigterm_handler)
    except (ValueError, OSError):
        # Non-main-thread installation or platform doesn't allow it —
        # tests don't rely on this path, so swallow and move on.
        pass


def main() -> None:
    """Console-script entry point: run the server over stdio."""
    manager = SessionManager(_default_root())
    install_shutdown_handlers(manager)
    server = create_server(manager)
    server.run()


if __name__ == "__main__":
    main()
