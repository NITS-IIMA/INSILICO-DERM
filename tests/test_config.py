"""Configuration loading, validation and override behaviour."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from insilico_derm.config import RunConfig, load_config, load_yaml


def test_defaults_are_valid() -> None:
    cfg = RunConfig()
    assert cfg.run.seed > 0
    assert cfg.docking.engine == "mock"
    assert cfg.gate.lipinski.mw_max == 500.0


def test_loads_shipped_default_config(repo_root) -> None:
    cfg = load_config(repo_root / "configs" / "default.yaml")
    assert cfg.run.name == "demo-run"
    assert cfg.skin_pharma.markers.mode == "surrogate"
    assert cfg.stats.correction == "fdr_bh"


def test_dotted_overrides() -> None:
    cfg = load_config(None, docking__engine="vina", run__seed=7)
    assert cfg.docking.engine == "vina"
    assert cfg.run.seed == 7
    # run.seed must propagate to the docking stage when that stage has no explicit seed.
    assert cfg.docking.seed == 7


def test_unknown_key_is_rejected() -> None:
    with pytest.raises(ValidationError):
        load_config(None, docking__nonsense=1)


def test_explicit_box_requires_center() -> None:
    with pytest.raises(ValidationError):
        RunConfig.model_validate({"docking": {"box": {"mode": "explicit"}}})


def test_calibrated_marker_mode_requires_csv() -> None:
    with pytest.raises(ValidationError):
        RunConfig.model_validate({"skin_pharma": {"markers": {"mode": "calibrated"}}})


def test_roundtrip_yaml() -> None:
    cfg = RunConfig()
    text = cfg.to_yaml()
    assert "docking:" in text and "engine: mock" in text


def test_safety_and_target_yaml_parse(repo_root) -> None:
    targets = load_yaml(repo_root / "configs" / "skin_targets.yaml")
    alerts = load_yaml(repo_root / "configs" / "safety_alerts.yaml")
    assert len(targets["targets"]) >= 15
    assert {"irritation", "sensitisation", "phototoxicity"} <= set(alerts)
