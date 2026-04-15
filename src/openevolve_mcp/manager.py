"""Owns the set of live `EvolutionSession` instances."""
from __future__ import annotations

import asyncio
import json
import shutil
import time
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping

from openevolve_mcp._oe import (
    OPENEVOLVE_VERSION,
    DatabaseConfig,
    Program,
    ProgramDatabase,
)
from openevolve_mcp.config_builder import build_database_config
from openevolve_mcp.errors import (
    ResumeMismatchError,
    SessionConfigError,
    UnknownSessionError,
)
from openevolve_mcp.session import EvolutionSession

MANIFEST_FILENAME = "session.json"
DB_DIRNAME = "db"


class SessionManager:
    """Owns the set of live `EvolutionSession` instances.

    The manager's global lock only guards the `_sessions` dict (add /
    remove / list). Each session carries its own `asyncio.Lock` for
    serialising writes to its own database — see `EvolutionSession.lock`.
    """

    def __init__(self, root_dir: str | Path) -> None:
        self.root_dir = Path(root_dir).resolve()
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self._sessions: dict[str, EvolutionSession] = {}
        self._dict_lock = asyncio.Lock()

    async def create(
        self,
        *,
        initial_program_path: str | Path,
        feature_dimensions: list[str],
        output_dir: str | Path | None = None,
        config: Mapping[str, Any] | None = None,
        config_yaml_path: str | None = None,
        session_name: str | None = None,
        language: str = "python",
        seed_metrics: Mapping[str, float] | None = None,
    ) -> EvolutionSession:
        """Create a new session, seed it with the initial program, and store it."""
        session_id = uuid.uuid4().hex
        name = session_name or f"session-{session_id[:8]}"

        initial_path = Path(initial_program_path).resolve()
        if not initial_path.is_file():
            raise SessionConfigError(
                f"initial_program_path does not exist or is not a file: {initial_path}"
            )
        initial_code = initial_path.read_text()

        out_path = Path(output_dir).resolve() if output_dir else (self.root_dir / name)
        out_path.mkdir(parents=True, exist_ok=True)

        db_config = build_database_config(
            feature_dimensions=list(feature_dimensions),
            config=config,
            config_yaml_path=config_yaml_path,
        )
        # db_path is deliberately left as None: keeping the runtime database
        # pure in-memory avoids per-program disk writes inside db.add(). The
        # explicit checkpoint tool writes the whole database to
        # `output_dir/db` atomically when the caller asks.
        db_config.db_path = None
        db_config.in_memory = True

        db = ProgramDatabase(db_config)

        seed_values = dict(seed_metrics) if seed_metrics else {}
        metrics: dict[str, float] = {
            dim: float(seed_values.get(dim, 0.0)) for dim in feature_dimensions
        }

        seed_program = Program(
            id=f"seed-{uuid.uuid4().hex[:12]}",
            code=initial_code,
            language=language,
            parent_id=None,
            generation=0,
            metrics=metrics,
            iteration_found=0,
            timestamp=time.time(),
            changes_description="Initial seed program",
        )
        db.add(seed_program, iteration=0)

        session = EvolutionSession(
            session_id=session_id,
            name=name,
            db_config=db_config,
            db=db,
            output_dir=out_path,
            feature_dimensions=list(feature_dimensions),
            language=language,
            initial_program_path=initial_path,
            iteration=0,
        )

        async with self._dict_lock:
            self._sessions[session_id] = session

        return session

    async def get(self, session_id: str) -> EvolutionSession:
        async with self._dict_lock:
            if session_id not in self._sessions:
                raise UnknownSessionError(f"No session with id {session_id!r}")
            return self._sessions[session_id]

    async def close(self, session_id: str) -> None:
        async with self._dict_lock:
            if session_id not in self._sessions:
                raise UnknownSessionError(f"No session with id {session_id!r}")
            del self._sessions[session_id]

    async def list_sessions(self) -> list[dict[str, Any]]:
        async with self._dict_lock:
            return [
                {
                    "session_id": s.session_id,
                    "name": s.name,
                    "iteration": s.iteration,
                    "num_programs": len(s.db.programs),
                    "output_dir": str(s.output_dir),
                    "created_at": s.created_at,
                }
                for s in self._sessions.values()
            ]

    async def checkpoint(self, session_id: str) -> Path:
        """Persist the session's database and manifest to `output_dir`.

        The write is staged in `db.tmp/` and `session.json.tmp` first, then
        swapped into place. A crash between the swap steps loses only the
        old checkpoint (the new one is fully written before the swap begins).
        """
        session = await self.get(session_id)
        async with session.lock:
            return await asyncio.to_thread(_checkpoint_session_sync, session)

    async def checkpoint_all(self) -> list[Path]:
        """Checkpoint every live session. Used by shutdown handlers."""
        async with self._dict_lock:
            sessions = list(self._sessions.values())
        paths: list[Path] = []
        for session in sessions:
            async with session.lock:
                paths.append(
                    await asyncio.to_thread(_checkpoint_session_sync, session)
                )
        return paths

    async def resume(
        self,
        checkpoint_path: str | Path,
        *,
        session_name: str | None = None,
    ) -> EvolutionSession:
        """Rehydrate a session from a previously-written checkpoint directory.

        The checkpoint directory is reused as the session's `output_dir`, so
        subsequent commits land in the same place they were first written.
        """
        checkpoint = Path(checkpoint_path).resolve()
        if not checkpoint.is_dir():
            raise ResumeMismatchError(
                f"Checkpoint path is not a directory: {checkpoint}"
            )

        manifest_path = checkpoint / MANIFEST_FILENAME
        if not manifest_path.is_file():
            raise ResumeMismatchError(
                f"Missing {MANIFEST_FILENAME} at {manifest_path}"
            )

        db_dir = checkpoint / DB_DIRNAME
        if not db_dir.is_dir():
            raise ResumeMismatchError(
                f"Missing {DB_DIRNAME}/ at {db_dir}"
            )

        manifest = json.loads(manifest_path.read_text())

        saved_version = manifest.get("openevolve_version")
        if saved_version and saved_version != OPENEVOLVE_VERSION:
            # Warn but don't fail — OpenEvolve may have minor-version drift
            # that's still compatible. A future strict mode could flip this.
            pass

        db_config = DatabaseConfig(**manifest["db_config"])
        db_config.db_path = None  # keep runtime DB in-memory
        db = ProgramDatabase(db_config)
        db.load(str(db_dir))

        if list(db_config.feature_dimensions) != list(manifest["feature_dimensions"]):
            raise ResumeMismatchError(
                "Feature dimensions on disk disagree between db_config "
                f"({db_config.feature_dimensions!r}) and manifest "
                f"({manifest['feature_dimensions']!r})."
            )

        session_id = uuid.uuid4().hex
        session = EvolutionSession(
            session_id=session_id,
            name=session_name or manifest["name"],
            db_config=db_config,
            db=db,
            output_dir=checkpoint,
            feature_dimensions=list(manifest["feature_dimensions"]),
            language=manifest["language"],
            initial_program_path=Path(manifest["initial_program_path"]),
            iteration=int(manifest["iteration"]),
            last_checkpoint_iter=int(manifest["iteration"]),
        )

        async with self._dict_lock:
            self._sessions[session_id] = session

        return session


def _checkpoint_session_sync(session: EvolutionSession) -> Path:
    """Write db/ + session.json under `session.output_dir` (blocking)."""
    output = session.output_dir
    output.mkdir(parents=True, exist_ok=True)

    db_target = output / DB_DIRNAME
    manifest_target = output / MANIFEST_FILENAME
    tmp_db = output / f"{DB_DIRNAME}.tmp"
    tmp_manifest = output / f"{MANIFEST_FILENAME}.tmp"

    # Clear any leftover tmp state from an earlier interrupted run.
    if tmp_db.exists():
        shutil.rmtree(tmp_db)
    if tmp_manifest.exists():
        tmp_manifest.unlink()

    session.db.save(str(tmp_db), iteration=session.iteration)

    manifest: dict[str, Any] = {
        "name": session.name,
        "language": session.language,
        "iteration": session.iteration,
        "initial_program_path": str(session.initial_program_path),
        "feature_dimensions": list(session.feature_dimensions),
        "openevolve_version": OPENEVOLVE_VERSION,
        "db_config": asdict(session.db_config),
    }
    tmp_manifest.write_text(json.dumps(manifest, indent=2))

    if db_target.exists():
        shutil.rmtree(db_target)
    if manifest_target.exists():
        manifest_target.unlink()
    tmp_db.rename(db_target)
    tmp_manifest.rename(manifest_target)

    session.last_checkpoint_iter = session.iteration
    return output
