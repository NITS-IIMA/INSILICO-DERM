"""Pydantic-validated configuration models for every pipeline stage.

Configuration is the single source of truth for a run: the resolved config is written
verbatim into the report bundle so any result can be regenerated.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, cast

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


class PrepIonConfig(_Base):
    """Charge-aware ligand preparation.

    ``charge_mode`` decides who assigns the protonation state that is actually docked:

    ``preserve_input``
        the input SMILES is authoritative. The only mode in which a deliberately paired
        acid/conjugate-base set survives to the docking input.
    ``obabel_ph74``
        Open Babel re-assigns protonation at a fixed pH. Convenient, and it silently
        overrides the input: paired charge states collapse into byte-identical files.
    ``molscrub_states``
        Molscrub assigns the protonation and tautomer state (open-source). Written alongside
        Meeko, so the molecule that was speciated is the molecule written to PDBQT. The
        preferred open backend when one dominant state is wanted.
    ``dimorphite_enum``
        Dimorphite-DL enumerates microstates over a pH window (open-source). Reach for this
        when the question is how many states coexist across the skin's pH gradient.
    ``open_speciation``
        Try the open backends in order - Molscrub, then Dimorphite-DL, then the built-in
        estimator - and record which one answered. ``backends_that_answered()`` on the plan
        reports what actually ran, as distinct from what was asked for.
    ``epik_ligprep`` / ``moka_speciation``
        Schrodinger Epik/LigPrep or Molecular Discovery MoKa, with state penalties and
        populations. Both are licensed; without a licence the run falls back and says so.
    """

    enabled: bool = True
    charge_mode: Literal[
        "preserve_input",
        "obabel_ph74",
        "molscrub_states",
        "dimorphite_enum",
        "open_speciation",
        "epik_ligprep",
        "moka_speciation",
    ] = "preserve_input"
    #: pH at which species are enumerated. The skin surface sits at 4.5-5.5 and the viable
    #: layers at 7.4, and an ionisable group can change charge between the two.
    ph: float = Field(default=5.5, ge=0.0, le=14.0)
    ph_tolerance: float = Field(default=1.0, ge=0.0, le=4.0)
    #: Keep microstates down to this Boltzmann population; below it they are noise.
    min_population: float = Field(default=0.05, ge=0.0, le=1.0)
    max_microstates: int = Field(default=8, ge=1, le=64)
    #: What to do when two declared charge states produce byte-identical docking inputs.
    #: ``fail`` is the honest default: the run has lost the distinction it was testing.
    collapse_policy: Literal["fail", "warn", "ignore"] = "fail"
    writer: Literal["auto", "meeko", "obabel"] = "auto"
    epik_path: Path | None = None
    moka_path: Path | None = None


class SolvationConfig(_Base):
    """Implicit-solvent rescoring of docked poses, reported beside the raw Vina score."""

    backend: Literal["none", "openmm_gbsa"] = "none"
    solvent_model: Literal["obc1", "obc2", "hct", "gbn", "gbn2"] = "obc2"
    max_poses_per_target: int = Field(default=1, ge=1, le=20)
    #: Relax the pose with its heavy atoms restrained before the single points are taken. A
    #: docked pose comes out of a scoring function, not a force field, so without this the
    #: energy is usually dominated by hydrogen placement and the closest contacts.
    minimise_pose: bool = True


class Stage2Config(_Base):
    """Stage 2 of the funnel: ask a second opinion about a pose that Stage 1 liked.

    Nothing here changes a docking score. Each of these stages asks a different question of
    the same geometry, and all three answers are reported beside the docking score rather
    than in place of it:

    ``rescoring_functions``
        Vina-family scoring functions to re-evaluate the pose with. ``vinardo`` is a separate
        reparameterisation of the same binary, so it costs nothing to install and nothing to
        run; where it and Vina rank differently, the ranking belongs to the function. ``ad4``
        scores against AutoGrid maps rather than a receptor and therefore needs
        ``ad4_maps_prefix``; without it the stage says so instead of erroring per pose.
    ``pose_checks``
        PoseBusters plausibility checks. A pose that interpenetrates its receptor can score
        well *because* of the overlap, so in a funnel that promotes on score this is the
        failure most likely to be promoted.
    ``gnina``
        CNN pose scoring. Needs an external binary this package does not install; set
        ``gnina_fixture_dir`` instead to read a stand-in file, which is how CI exercises it.
    """

    enabled: bool = False
    #: How many poses per ligand and target to carry into Stage 2, best score first.
    max_poses_per_target: int = Field(default=1, ge=1, le=20)
    retain_pose_files: bool = True
    rescoring_functions: list[Literal["vina", "vinardo", "ad4"]] = Field(
        default_factory=lambda: cast("list[Literal['vina', 'vinardo', 'ad4']]", ["vinardo"])
    )
    ad4_maps_prefix: Path | None = None
    vina_binary: Path | None = None
    #: Flag a pose whose rescored value differs from the docking score by more than this.
    disagreement_kcal_mol: float = Field(default=2.0, gt=0)
    pose_checks: bool = True
    pose_check_config: Literal["mol", "dock"] = "dock"
    gnina: bool = False
    gnina_binary: Path | None = None
    gnina_fixture_dir: Path | None = None
    gnina_cnn_scoring: Literal["none", "rescore", "refinement", "all"] = "rescore"
    #: Below this CNN pose score the network does not recognise the geometry as a binding mode.
    gnina_low_confidence: float = Field(default=0.5, ge=0.0, le=1.0)


class BenchmarkConfig(_Base):
    """Redocking and decoy-enrichment validation of the docking setup itself."""

    redock: bool = False
    enrichment: bool = False
    rmsd_threshold: float = Field(default=2.0, gt=0)
    decoys_per_active: int = Field(default=50, ge=5)
    #: Below this many actives no enrichment metric is reported at all, because AUROC and
    #: EF on a handful of actives are dominated by which compounds happened to be included.
    min_actives: int = Field(default=5, ge=2)
    bedroc_alpha: float = Field(default=20.0, gt=0)
    actives_csv: Path | None = None
    cache_dir: Path = Path(".cache/benchmark")


class MolecularWeightDistribution(_Base):
    """Polydispersity of the polymer as supplied."""

    mn_kda: float = Field(default=50.0, gt=0)
    mw_kda: float = Field(default=120.0, gt=0)

    @model_validator(mode="after")
    def _ordered(self) -> MolecularWeightDistribution:
        if self.mw_kda < self.mn_kda:
            raise ValueError(
                f"mw_kda ({self.mw_kda}) must be >= mn_kda ({self.mn_kda}); the weight-average "
                f"cannot fall below the number-average"
            )
        return self


class SurfaceFilmConfig(_Base):
    """Bulk surface film and conditioning behaviour of a polyelectrolyte as supplied.

    This is the one part of the pipeline that applies to the intact polymer rather than to a
    repeat unit, because film formation is a bulk colloidal property. Nothing here is a
    receptor claim, and nothing here licenses one.
    """

    enabled: bool = False
    mw_kda_distribution: MolecularWeightDistribution = Field(
        default_factory=MolecularWeightDistribution
    )
    degree_of_deacetylation_pct: float = Field(default=85.0, ge=0.0, le=100.0)
    counter_ion: str = "chloride"
    formulation_ph: float = Field(default=5.0, ge=0.0, le=14.0)
    solids_wt_pct: float = Field(default=1.0, gt=0.0, le=100.0)
    uv_filters: list[str] = Field(default_factory=list)
    #: Corneometer / Tewameter pairs, if any, to calibrate the TEWL hypothesis band against.
    calibration_csv: Path | None = None


class SeepageConfig(_Base):
    """Multi-compartment permeation, layer retention and systemic clearance."""

    enabled: bool = False
    #: Infinite-dose Franz-cell convention: an applied concentration held at the surface for
    #: the exposure window, not a finite dose that depletes.
    applied_concentration_ug_ml: float = Field(default=50.0, gt=0)
    exposure_hours: float = Field(default=8.0, gt=0)
    #: Franz-cell, tape-stripping or confocal-Raman data to calibrate against.
    calibration_csv: Path | None = None


class DossierConfig(_Base):
    """Exports from licensed expert systems, imported rather than reimplemented."""

    derek_nexus: Path | None = None
    sarah_nexus: Path | None = None
    oecd_qsar_toolbox: Path | None = None

    def as_mapping(self) -> dict[str, Path]:
        return {
            name: path for name, path in (
                ("derek_nexus", self.derek_nexus),
                ("sarah_nexus", self.sarah_nexus),
                ("oecd_qsar_toolbox", self.oecd_qsar_toolbox),
            ) if path is not None
        }


class SafetyBridgeConfig(_Base):
    """External QSAR, Toxtree and OECD QSAR Toolbox, all imported or run, never reimplemented.

    Everything here is off unless a path or a port is given. None of the three tools is a
    dependency of this package and none is fetched: OPERA is a compiled-MATLAB standalone, VEGA
    is free to use but not open source, Toxtree is a Java jar, and the Toolbox Web API only
    answers while the Toolbox WebSuite is open on the same machine.
    """

    enabled: bool = True
    #: ``source: path`` for an export to import, keyed by one of ``opera``, ``vega`` or
    #: ``generic``. ``generic`` reads a table already in this package's shape.
    qsar_exports: dict[str, Path] = Field(default_factory=dict)
    #: Restrict the OPERA import to these endpoints, by their column prefix (``LogP``,
    #: ``LD50``). Empty imports every endpoint the file carries.
    opera_endpoints: list[str] = Field(default_factory=list)
    #: Treat a prediction as able to support a claim only when the tool placed the structure in
    #: domain. Turning this off does not change a single imported value, only the gate.
    require_in_domain: bool = True

    #: Path to the Toxtree jar. Without it the Cramer stage reports why it did not run.
    toxtree_jar: Path | None = None
    #: A directory of stand-in Toxtree output, for exercising the path with no jar and no JRE.
    toxtree_fixture_dir: Path | None = None
    toxtree_modules: list[Literal["cramer", "cramer_revised", "kroes_ttc"]] = Field(
        default_factory=lambda: cast(
            "list[Literal['cramer', 'cramer_revised', 'kroes_ttc']]", ["cramer"]
        )
    )

    #: Host and port of a local QSAR Toolbox Web API. The port is assigned by the Toolbox
    #: WebSuite at run time, so there is no default worth guessing.
    toolbox_host: str = "127.0.0.1"
    toolbox_port: int | None = None
    #: Override any route template; see ``safety_bridge.toolbox_api.DEFAULT_ROUTES``, of which
    #: only ``version`` is a documented path.
    toolbox_routes: dict[str, str] = Field(default_factory=dict)
    toolbox_fixture_dir: Path | None = None
    toolbox_route: str = "search_smiles"


class FunnelConfig(_Base):
    """The three-stage funnel, the confirmation axis and the claim-promotion gate.

    The funnel recomputes nothing. It reads the tables the stages wrote and records how far each
    row got and what that permits, which is the part a reviewer needs and no individual stage
    can supply.
    """

    enabled: bool = True
    #: The claim each ingredient-target row is tested against. One sentence, in the wording
    #: somebody would actually put on a product, because that is what the gate is deciding.
    claim: str = "binds and modulates this target"
    #: The confirmation level a claim needs. Stage 2 by default: Stage 3 depends on external
    #: tools most users will not have, and a gate nobody can pass teaches nothing.
    minimum_confirmation: Literal[
        "TRIAGE_ONLY", "STAGE2_CONFIRMED", "STAGE3_CONFIRMED", "MEASURED"
    ] = "STAGE2_CONFIRMED"
    #: How close a second scoring function has to come, in kcal/mol, to count as agreeing.
    agreement_kcal_mol: float = Field(default=2.0, gt=0)
    #: Join the confirmation axis into the master summary as its own columns.
    annotate_master_summary: bool = True


class ChiSquareConfig(_Base):
    """Contingency and goodness-of-fit testing over the run's categorical outputs."""

    enabled: bool = True
    #: ``column_a x column_b`` pairs to cross-tabulate. Empty means the built-in plan.
    pairs: list[str] = Field(default_factory=list)
    #: Fall back to an exact test when Cochran's rule fails, rather than reporting a chi-square
    #: statistic whose reference distribution does not hold.
    exact_fallback: bool = True
    heatmap: bool = True


class StatsConfig(_Base):
    alpha: float = Field(default=0.05, gt=0, lt=1)
    correction: Literal["fdr_bh", "bonferroni", "holm", "none"] = "fdr_bh"
    bootstrap_iterations: int = Field(default=2000, ge=100)
    group_by: str = "class"
    chi_square: ChiSquareConfig = Field(default_factory=ChiSquareConfig)


ReportFormat = Literal["markdown", "html", "csv", "json"]


def _default_report_formats() -> list[ReportFormat]:
    return ["markdown", "html", "csv", "json"]


class ReportConfig(_Base):
    formats: list[ReportFormat] = Field(default_factory=_default_report_formats)
    parquet: bool = False
    figures: bool = True
    figure_format: Literal["png", "svg"] = "png"
    dpi: int = Field(default=200, ge=72)
    #: Emit one self-contained HTML document with every figure inlined, so the report can be
    #: mailed or archived as a single file.
    single_document: bool = True
    #: Render the combined executive and scope matrix across docking, film, seepage, safety.
    combined_scope_matrix: bool = True


class RunConfig(_Base):
    """Top-level configuration object for a complete pipeline run."""

    run: RunMeta = Field(default_factory=RunMeta)
    prep: PrepConfig = Field(default_factory=PrepConfig)
    prep_ion: PrepIonConfig = Field(default_factory=PrepIonConfig)
    gate: GateConfig = Field(default_factory=GateConfig)
    docking: DockingConfig = Field(default_factory=DockingConfig)
    rescore: RescoreConfig = Field(default_factory=RescoreConfig)
    solvation: SolvationConfig = Field(default_factory=SolvationConfig)
    stage2: Stage2Config = Field(default_factory=Stage2Config)
    benchmark: BenchmarkConfig = Field(default_factory=BenchmarkConfig)
    redock: RedockConfig = Field(default_factory=RedockConfig)
    admet: AdmetConfig = Field(default_factory=AdmetConfig)
    skin_pharma: SkinPharmaConfig = Field(default_factory=SkinPharmaConfig)
    safety: SafetyConfig = Field(default_factory=SafetyConfig)
    dossiers: DossierConfig = Field(default_factory=DossierConfig)
    safety_bridge: SafetyBridgeConfig = Field(default_factory=SafetyBridgeConfig)
    funnel: FunnelConfig = Field(default_factory=FunnelConfig)
    surface_film: SurfaceFilmConfig = Field(default_factory=SurfaceFilmConfig)
    seepage: SeepageConfig = Field(default_factory=SeepageConfig)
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
