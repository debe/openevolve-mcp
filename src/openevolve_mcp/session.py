"""Per-session state for an evolution loop."""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from pathlib import Path

from openevolve_mcp._oe import DatabaseConfig, ProgramDatabase


@dataclass
class EvolutionSession:
    """State for a single running evolution loop.

    Everything the server tracks per session lives here: the OpenEvolve
    database, the config it was built from, the filesystem paths to write
    into, and an `asyncio.Lock` serialising writes so two concurrent
    `evolve_commit` calls don't race.
    """

    session_id: str
    name: str
    db_config: DatabaseConfig
    db: ProgramDatabase
    output_dir: Path
    feature_dimensions: list[str]
    language: str
    initial_program_path: Path
    iteration: int = 0
    last_checkpoint_iter: int = 0
    created_at: float = field(default_factory=time.time)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
