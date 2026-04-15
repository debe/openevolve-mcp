"""Tests for openevolve_mcp.config_builder."""
from __future__ import annotations

from pathlib import Path

import pytest

from openevolve_mcp._oe import DatabaseConfig, ProgramDatabase
from openevolve_mcp.config_builder import build_database_config
from openevolve_mcp.errors import SessionConfigError


def test_defaults_only() -> None:
    db_config = build_database_config(feature_dimensions=["score"])
    assert isinstance(db_config, DatabaseConfig)
    assert db_config.feature_dimensions == ["score"]
    assert db_config.num_islands == 5


def test_dict_overlay_sets_convenience_knobs() -> None:
    db_config = build_database_config(
        feature_dimensions=["pass_rate", "complexity"],
        config={"num_islands": 3, "population_size": 100, "feature_bins": 8},
    )
    assert db_config.num_islands == 3
    assert db_config.population_size == 100
    assert db_config.feature_bins == 8
    assert db_config.feature_dimensions == ["pass_rate", "complexity"]


def test_feature_dimensions_always_authoritative() -> None:
    db_config = build_database_config(
        feature_dimensions=["winning"],
        config={"feature_dimensions": ["losing"], "num_islands": 2},
    )
    assert db_config.feature_dimensions == ["winning"]
    assert db_config.num_islands == 2


def test_yaml_path_load(tmp_path: Path) -> None:
    yaml_path = tmp_path / "config.yaml"
    yaml_path.write_text(
        "database:\n"
        "  num_islands: 7\n"
        "  feature_bins: 12\n"
    )
    db_config = build_database_config(
        feature_dimensions=["score"],
        config_yaml_path=str(yaml_path),
    )
    assert db_config.num_islands == 7
    assert db_config.feature_bins == 12
    assert db_config.feature_dimensions == ["score"]


def test_yaml_and_dict_are_mutually_exclusive(tmp_path: Path) -> None:
    yaml_path = tmp_path / "config.yaml"
    yaml_path.write_text("database:\n  num_islands: 7\n")
    with pytest.raises(SessionConfigError):
        build_database_config(
            feature_dimensions=["score"],
            config={"num_islands": 3},
            config_yaml_path=str(yaml_path),
        )


def test_unknown_dict_field_rejected() -> None:
    with pytest.raises(SessionConfigError, match="Unknown DatabaseConfig fields"):
        build_database_config(
            feature_dimensions=["score"],
            config={"not_a_real_field": 42},
        )


def test_empty_feature_dimensions_rejected() -> None:
    with pytest.raises(SessionConfigError):
        build_database_config(feature_dimensions=[])


def test_program_database_no_network_clients(monkeypatch: pytest.MonkeyPatch) -> None:
    """ProgramDatabase from build_database_config must not create any client."""
    from openevolve.embedding import EmbeddingClient

    original_init = EmbeddingClient.__init__
    calls: list[tuple] = []

    def _spy(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        calls.append((args, kwargs))
        return original_init(self, *args, **kwargs)

    monkeypatch.setattr(EmbeddingClient, "__init__", _spy)

    db_config = build_database_config(feature_dimensions=["score"])
    db = ProgramDatabase(db_config)

    assert db.embedding_client is None
    assert db.novelty_llm is None
    assert calls == [], "EmbeddingClient was instantiated but should not have been"
