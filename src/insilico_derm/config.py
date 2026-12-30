"""Pydantic-validated configuration models for every pipeline stage.

Configuration is the single source of truth for a run: the resolved config is written
verbatim into the report bundle so any result can be regenerated.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from insilico_derm.resources import resolve_config


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class RunMeta(_Base):
    name: str = "run"
    seed: int = 20251229
    out_dir: Path = Path("reports/run")
    n_jobs: int = Field(default=1, ge=1)


class PrepConfig(_Base):
    remove_waters: bool = True
    keep_structural_waters: bool = False
    keep_heteroatoms: list[str] = Field(default_factory=list)
    remove_altloc: bool = True
    ph: float = Field(default=7.4, ge=0.0, le=14.0)
    add_polar_hydrogens: bool = True
    standardize_ligands: bool = True
    canonicalize_tautomer: bool = False
    max_tautomers: int = Field(default=1, ge=1, le=64)

    @field_validator("keep_heteroatoms")
    @classmethod
    def _upper(cls, v: list[str]) -> list[str]:
        return [x.strip().upper() for x in v if x.strip()]


class LipinskiThresholds(_Base):
    mw_max: float = 500.0
    hbd_max: int = 5
    hba_max: int = 10
    clogp_max: float = 5.0
    mr_min: float = 40.0
    mr_max: float = 130.0
    max_violations: int = Field(default=1, ge=0, le=5)


class GateConfig(_Base):
    apply_lipinski_gate: bool = False
    lipinski: LipinskiThresholds = Field(default_factory=LipinskiThresholds)
    pains: bool = True
    brenk: bool = False


class BoxConfig(_Base):
    mode: Literal["explicit", "ligand_centroid", "auto_pocket"] = "ligand_centroid"
    center: tuple[float, float, float] | None = None
    size: tuple[float, float, float] = (22.0, 22.0, 22.0)
    padding: float = Field(default=4.0, ge=0.0)

    @model_validator(mode="after")
    def _explicit_needs_center(self) -> BoxConfig:
        if self.mode == "explicit" and self.center is None:
            raise ValueError("box.mode='explicit' requires box.center=[x, y, z]")
        return self


class DockingConfig(_Base):
    engine: Literal["mock", "vina", "smina", "gnina"] = "mock"
    binary: str | None = None
    exhaustiveness: int = Field(default=8, ge=1)
    num_modes: int = Field(default=9, ge=1)
    energy_range: float = Field(default=3.0, gt=0)
    cpu: int = Field(default=1, ge=1)
    seed: int = 20251229
    timeout_s: int = Field(default=900, ge=1)
    box: BoxConfig = Field(default_factory=BoxConfig)


class RescoreConfig(_Base):
    enabled: bool = True
    model: Literal["gbr_ensemble", "ridge_ensemble"] = "gbr_ensemble"
    n_estimators: int = Field(default=25, ge=1)
    ensemble_size: int = Field(default=8, ge=2)
    split: Literal["scaffold", "random"] = "scaffold"
    test_size: float = Field(default=0.25, gt=0, lt=1)
    val_size: float = Field(default=0.15, ge=0, lt=1)
    leakage_check: bool = True


class RedockConfig(_Base):
    enabled: bool = False
    rmsd_threshold: float = Field(default=2.0, gt=0)


class AdmetConfig(_Base):
    enabled: bool = True
    external_csv: Path | None = None


class MarkerConfig(_Base):
    mode: Literal["surrogate", "calibrated"] = "surrogate"
    calibration_csv: Path | None = None
    hill_coefficient: float = Field(default=1.0, gt=0)
    emax_percent: float = Field(default=85.0, gt=0, le=100)
    dg_uncertainty_kcal: float = Field(default=1.5, ge=0)
    n_monte_carlo: int = Field(default=2000, ge=100)

    @model_validator(mode="after")
    def _calibrated_needs_csv(self) -> MarkerConfig:
        if self.mode == "calibrated" and self.calibration_csv is None:
            raise ValueError("markers.mode='calibrated' requires markers.calibration_csv")
        return self


class SkinPharmaConfig(_Base):
    enabled: bool = True
    # Resolved through insilico_derm.resources at load time, so the bundled copy is used when
    # the repository's configs/ directory is not present.
    targets_config: Path = Path("configs/skin_targets.yaml")
    surface_ph: float = Field(default=5.5, ge=0, le=14)
    viable_ph: float = Field(default=7.4, ge=0, le=14)
    applied_concentration_uM: float = Field(default=50.0, gt=0)
    exposure_hours: float = Field(default=8.0, gt=0)
    markers: MarkerConfig = Field(default_factory=MarkerConfig)


class SafetyConfig(_Base):
    enabled: bool = True
    alerts_config: Path = Path("configs/safety_alerts.yaml")
    uv_epsilon_csv: Path | None = None
    uv_epsilon_cutoff: float = Field(default=1000.0, gt=0)
    quantum: bool = False


class StatsConfig(_Base):
    alpha: float = Field(default=0.05, gt=0, lt=1)
    correction: Literal["fdr_bh", "bonferroni", "holm", "none"] = "fdr_bh"
    bootstrap_iterations: int = Field(default=2000, ge=100)
    group_by: str = "class"


ReportFormat = Literal["markdown", "html", "csv", "json"]


def _default_report_formats() -> list[ReportFormat]:
    return ["markdown", "html", "csv", "json"]


class ReportConfig(_Base):
    formats: list[ReportFormat] = Field(default_factory=_default_report_formats)
    parquet: bool = False
    figures: bool = True
    figure_format: Literal["png", "svg"] = "png"
    dpi: int = Field(default=200, ge=72)


class RunConfig(_Base):
    """Top-level configuration object for a complete pipeline run."""

    run: RunMeta = Field(default_factory=RunMeta)
    prep: PrepConfig = Field(default_factory=PrepConfig)
    gate: GateConfig = Field(default_factory=GateConfig)
    docking: DockingConfig = Field(default_factory=DockingConfig)
    rescore: RescoreConfig = Field(default_factory=RescoreConfig)
    redock: RedockConfig = Field(default_factory=RedockConfig)
    admet: AdmetConfig = Field(default_factory=AdmetConfig)
    skin_pharma: SkinPharmaConfig = Field(default_factory=SkinPharmaConfig)
    safety: SafetyConfig = Field(default_factory=SafetyConfig)
    stats: StatsConfig = Field(default_factory=StatsConfig)
    reports: ReportConfig = Field(default_factory=ReportConfig)

    @model_validator(mode="after")
    def _propagate_seed(self) -> RunConfig:
        # A single `run.seed` governs the whole run unless a stage overrides it explicitly.
        if self.docking.seed == DockingConfig.model_fields["seed"].default:
            object.__setattr__(self.docking, "seed", self.run.seed)
        return self

    def to_yaml(self) -> str:
        return yaml.safe_dump(
            yaml_safe(self.model_dump(mode="json")), sort_keys=False, default_flow_style=False
        )


def yaml_safe(obj: Any) -> Any:
    """Convert pydantic JSON dumps (Paths, tuples) into plain YAML-serialisable types."""
    if isinstance(obj, dict):
        return {str(k): yaml_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [yaml_safe(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    return obj


def load_config(path: str | Path | None = None, **overrides: Any) -> RunConfig:
    """Load and validate a run configuration.

    Args:
        path: YAML file. ``None`` yields the built-in defaults.
        overrides: Dotted-path overrides, e.g. ``docking__engine="vina"`` or
            ``{"docking": {"engine": "vina"}}`` via ``**{"docking": {...}}``.
    """
    raw: dict[str, Any] = {}
    if path is not None:
        # resolve_config falls back to the copy inside the package, so `pip install
        # insilico-derm` followed by `insilico-derm pipeline -c configs/default.yaml` works
        # without a repository checkout.
        with resolve_config(path).open("r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
    for key, value in overrides.items():
        if value is None:
            continue
        cursor = raw
        parts = key.split("__")
        for part in parts[:-1]:
            cursor = cursor.setdefault(part, {})
        cursor[parts[-1]] = value
    return RunConfig.model_validate(raw)


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load an auxiliary YAML knowledge base (targets, safety alerts).

    Every caller of the target panel and the safety alert library goes through here, so the
    bundled-copy fallback is applied once rather than at each call site.
    """
    with resolve_config(path).open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a YAML mapping at the top level")
    return data
