"""Build OpenEvolve `DatabaseConfig` objects from dicts or YAML files.

Key design decision: this module never constructs an `LLMConfig`.
`ProgramDatabase.__init__` only needs a `DatabaseConfig`, and that
dataclass has no network-backed fields — `novelty_llm` and
`embedding_model` both default to None so the database instantiates with
zero network access. Loading a full `Config` via `Config.from_yaml()` is
also safe because the default empty `LLMConfig()` validates cleanly
(see `config.py:154-163`).
"""
from __future__ import annotations

from typing import Any, Mapping

from openevolve_mcp._oe import Config, DatabaseConfig
from openevolve_mcp.errors import SessionConfigError


def build_database_config(
    feature_dimensions: list[str],
    *,
    config: Mapping[str, Any] | None = None,
    config_yaml_path: str | None = None,
) -> DatabaseConfig:
    """Build a `DatabaseConfig` from one of three sources.

    Precedence:

    1. ``config_yaml_path``: load the full ``Config`` via
       ``Config.from_yaml`` and extract its ``.database`` attribute.
    2. ``config``: overlay the dict onto a fresh ``DatabaseConfig``
       (unknown keys raise ``SessionConfigError``).
    3. Neither: use ``DatabaseConfig()`` defaults.

    ``feature_dimensions`` is always authoritative: it unconditionally
    overwrites whatever the YAML or dict specified. This lets callers
    provide a base config template and layer the actual target metrics
    on top without needing to edit the template.
    """
    if not feature_dimensions:
        raise SessionConfigError("`feature_dimensions` must not be empty.")

    if config_yaml_path and config:
        raise SessionConfigError(
            "Pass either `config` or `config_yaml_path`, not both."
        )

    if config_yaml_path:
        full = Config.from_yaml(config_yaml_path)
        db_config = full.database
    elif config is not None:
        db_config = _database_config_from_dict(config)
    else:
        db_config = DatabaseConfig()

    db_config.feature_dimensions = list(feature_dimensions)
    return db_config


def _database_config_from_dict(source: Mapping[str, Any]) -> DatabaseConfig:
    """Build a `DatabaseConfig` from a flat dict, rejecting unknown keys."""
    known = {f.name for f in DatabaseConfig.__dataclass_fields__.values()}
    unknown = set(source.keys()) - known
    if unknown:
        raise SessionConfigError(
            f"Unknown DatabaseConfig fields: {sorted(unknown)}. "
            f"Known fields: {sorted(known)}."
        )
    return DatabaseConfig(**dict(source))
