"""Single import surface for OpenEvolve symbols used by openevolve-mcp.

Centralising imports here means that if OpenEvolve moves, renames, or
drops a symbol, only this file breaks — every other module in
openevolve-mcp imports from here rather than reaching into openevolve
directly.

Network note: none of these symbols trigger network activity on import or
on construction. `ProgramDatabase.__init__` only instantiates a client
when `DatabaseConfig.embedding_model` or `novelty_llm` are non-None, and
we never set either from the MCP server.
"""
from __future__ import annotations

from openevolve import __version__ as OPENEVOLVE_VERSION
from openevolve.config import Config, DatabaseConfig, PromptConfig
from openevolve.database import Program, ProgramDatabase
from openevolve.prompt.sampler import PromptSampler
from openevolve.utils.code_utils import (
    apply_diff_blocks,
    extract_diffs,
    parse_full_rewrite,
)

__all__ = [
    "OPENEVOLVE_VERSION",
    "Config",
    "DatabaseConfig",
    "PromptConfig",
    "Program",
    "ProgramDatabase",
    "PromptSampler",
    "apply_diff_blocks",
    "extract_diffs",
    "parse_full_rewrite",
]
