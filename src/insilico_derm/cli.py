"""Command-line interface.

Subcommands mirror the pipeline stages, so each can be run and inspected on its own:

    insilico-derm prep        --ligands data/demo/ingredients.csv --receptors data/demo/receptors
    insilico-derm dock        --ligands ... --receptors ... --engine vina
    insilico-derm rescore     --matrix reports/run/tables/docking_affinity_matrix.csv
    insilico-derm admet       --ligands ...
    insilico-derm skin-pharma --ligands ... --receptors ...
    insilico-derm safety      --ligands ... --uv-epsilon data/demo/uv_epsilon.csv
    insilico-derm report      --from-dir reports/run
    insilico-derm pipeline    --config configs/default.yaml --ligands ... --receptors ...
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import typer

from insilico_derm import DISCLAIMER, __version__
from insilico_derm.config import load_config
from insilico_derm.logging_utils import configure_logging, get_logger
from insilico_derm.resources import BUNDLED_CONFIGS, BUNDLED_DATA, bundled_config_path
from insilico_derm.seeds import set_global_seed

LOG = get_logger(__name__)

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help=(
        "Machine-learning-assisted in silico docking, dermo-cosmetic skin-layer "
        "pharmacology, "
        "ADME/T and cosmetic safety profiling with automated statistical reporting."
    ),
)

ConfigOpt = typer.Option(None, "--config", "-c", help="YAML run configuration.")
LigandsOpt = typer.Option(None, "--ligands", "-l", help="Ligand CSV/TSV/SMI/SDF file.")
ReceptorsOpt = typer.Option(None, "--receptors", "-r", help="Directory of <TARGET_ID>.pdb files.")
OutOpt = typer.Option(None, "--out", "-o", help="Output directory (overrides run.out_dir).")
TargetsOpt = typer.Option(None, "--targets", "-t", help="Comma-separated target ids to use.")
SeedOpt = typer.Option(None, "--seed", help="Random seed (overrides run.seed).")
ChargeModeOpt = typer.Option(
    None, "--charge-mode",
    help=(
        "How the docked ionisation state is assigned: preserve_input | obabel_ph74 | "
        "molscrub_states | dimorphite_enum | open_speciation | epik_ligprep | "
        "moka_speciation. Only preserve_input keeps a deliberately paired acid / conjugate "
        "base distinct in the docking input. Run 'prep-ion doctor' to see which backends can "
        "actually produce a state here."
    ),
)
VerboseOpt = typer.Option(False, "--verbose", "-v", help="Debug logging.")


def _load(config: Optional[Path], out: Optional[Path], seed: Optional[int],
          **overrides: Any) -> Any:
    cfg = load_config(config, **{k: v for k, v in overrides.items() if v is not None})
    if out is not None:
        cfg.run.out_dir = out
    if seed is not None:
        cfg.run.seed = seed
        cfg.docking.seed = seed
    set_global_seed(cfg.run.seed)
    return cfg


def _targets(value: Optional[str]) -> list[str] | None:
    if not value:
        return None
    return [t.strip() for t in value.split(",") if t.strip()]


def _write(frame: pd.DataFrame, path: Path, label: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    typer.echo(f"{label}: {len(frame)} row(s) -> {path}")


@app.callback()
def main(verbose: bool = VerboseOpt) -> None:
    """Configure logging for every subcommand."""
    configure_logging(verbose)


@app.command()
def version() -> None:
    """Print the package version and the standing disclaimer."""
    typer.echo(f"insilico-derm {__version__}")
    typer.echo(DISCLAIMER)


@app.command()
def prep(
    ligands: Optional[Path] = LigandsOpt,
    receptors: Optional[Path] = ReceptorsOpt,
    config: Optional[Path] = ConfigOpt,
    out: Optional[Path] = OutOpt,
    targets: Optional[str] = TargetsOpt,
    seed: Optional[int] = SeedOpt,
    export_sdf: bool = typer.Option(False, "--export-sdf", help="Write 3D-embedded ligand SDF."),
) -> None:
    """Prepare ligands and receptors: standardise, protonate, clean, QC and define grids."""
    from insilico_derm.chem.descriptors import descriptor_frame
    from insilico_derm.chem.io import load_ligands, write_sdf
    from insilico_derm.docking.runner import DockingRunner
    from insilico_derm.pipeline import _target_specs
    from insilico_derm.skin_pharma.targets import load_target_panel

    cfg = _load(config, out, seed)
    out_dir = Path(cfg.run.out_dir)
    if ligands is None:
        raise typer.BadParameter("--ligands is required")
    lig_set = load_ligands(
        ligands, ph=cfg.prep.ph, standardize=cfg.prep.standardize_ligands,
        add_polar_hydrogens=cfg.prep.add_polar_hydrogens,
        canonicalize_tautomer=cfg.prep.canonicalize_tautomer,
    )
    _write(descriptor_frame(lig_set, cfg.gate.lipinski),
           out_dir / "tables" / "ligand_descriptors.csv", "ligand descriptors")
    if export_sdf:
        path = write_sdf(lig_set, out_dir / "prepared" / "ligands_3d.sdf", seed=cfg.run.seed)
        typer.echo(f"3D ligands -> {path}")

    if receptors is not None:
        panel = load_target_panel(cfg.skin_pharma.targets_config)
        specs = _target_specs(panel, Path(receptors), target_ids=_targets(targets),
                              keep_heteroatoms=cfg.prep.keep_heteroatoms)
        runner = DockingRunner(cfg.docking, cfg.prep, work_dir=out_dir / "work")
        rows = []
        for spec in specs:
            receptor, box = runner.load_target(spec)
            receptor.write_pdb(out_dir / "prepared" / f"{spec.target_id}_prepared.pdb")
            rows.append({"target": spec.target_id, **receptor.qc.as_dict(), **box.as_dict()})
        if rows:
            _write(pd.DataFrame(rows), out_dir / "tables" / "structure_qc.csv", "structure QC")


@app.command()
def dock(
    ligands: Optional[Path] = LigandsOpt,
    receptors: Optional[Path] = ReceptorsOpt,
    config: Optional[Path] = ConfigOpt,
    out: Optional[Path] = OutOpt,
    targets: Optional[str] = TargetsOpt,
    seed: Optional[int] = SeedOpt,
    engine: Optional[str] = typer.Option(None, "--engine", "-e",
                                         help="mock | vina | smina | gnina"),
    binary: Optional[str] = typer.Option(None, "--binary", help="Path to the engine binary."),
    exhaustiveness: Optional[int] = typer.Option(None, "--exhaustiveness"),
    num_modes: Optional[int] = typer.Option(None, "--num-modes"),
) -> None:
    """Dock the ligand set into the target panel and write the affinity matrix."""
    from insilico_derm.chem.io import load_ligands
    from insilico_derm.docking.affinity import binding_affinity_table
    from insilico_derm.docking.runner import (
        DockingRunner,
        affinity_records,
        control_scores,
    )
    from insilico_derm.pipeline import _target_specs
    from insilico_derm.skin_pharma.targets import load_target_panel

    cfg = _load(config, out, seed, docking__engine=engine, docking__binary=binary,
                docking__exhaustiveness=exhaustiveness, docking__num_modes=num_modes)
    if ligands is None or receptors is None:
        raise typer.BadParameter("--ligands and --receptors are both required")
    out_dir = Path(cfg.run.out_dir)
    lig_set = load_ligands(ligands, ph=cfg.prep.ph,
                           canonicalize_tautomer=cfg.prep.canonicalize_tautomer)
    panel = load_target_panel(cfg.skin_pharma.targets_config)
    specs = _target_specs(panel, Path(receptors), target_ids=_targets(targets),
                          keep_heteroatoms=cfg.prep.keep_heteroatoms)
    if not specs:
        typer.echo("No receptor files matched the target panel.", err=True)
        raise typer.Exit(code=2)
    runner = DockingRunner(cfg.docking, cfg.prep, work_dir=out_dir / "work")
    campaign = runner.run(lig_set, specs)
    affinity = binding_affinity_table(
        affinity_records(campaign, lig_set),
        temperature_k=panel.temperature_k,
        reference_scores=control_scores(campaign, panel.controls()),
    )
    merged = affinity.merge(
        campaign.docking_frame().drop(columns=["dg_kcal_mol"], errors="ignore"),
        on=["ligand", "target"], how="left",
    )
    tables_dir = out_dir / "tables"
    _write(merged, tables_dir / "docking_affinity_matrix.csv", "docking matrix")
    _write(campaign.interaction_frame(), tables_dir / "interaction_fingerprints.csv",
           "interaction fingerprints")
    _write(campaign.receptor_qc_frame(), tables_dir / "structure_qc.csv", "structure QC")
    if campaign.failures:
        _write(pd.DataFrame(campaign.failures), tables_dir / "run_failures.csv", "failures")
    if cfg.docking.engine == "mock":
        typer.echo(
            "NOTE: engine=mock - scores are descriptor surrogates, not docking predictions.",
            err=True,
        )


@app.command()
def rescore(
    matrix: Path = typer.Option(..., "--matrix", "-m", help="docking_affinity_matrix.csv"),
    config: Optional[Path] = ConfigOpt,
    out: Optional[Path] = OutOpt,
    seed: Optional[int] = SeedOpt,
    label: Optional[str] = typer.Option(None, "--label",
                                        help="Experimental label column (e.g. pic50)."),
) -> None:
    """Train the uncertainty-aware ML rescorer on an existing docking matrix."""
    from insilico_derm.ml.rescore import train_rescorer

    cfg = _load(config, out, seed)
    frame = pd.read_csv(matrix)
    model, report = train_rescorer(
        frame, label_column=label, model=cfg.rescore.model,
        ensemble_size=cfg.rescore.ensemble_size, n_estimators=cfg.rescore.n_estimators,
        split=cfg.rescore.split, test_size=cfg.rescore.test_size,
        val_size=cfg.rescore.val_size, seed=cfg.run.seed,
        leakage_check=cfg.rescore.leakage_check,
    )
    out_dir = Path(cfg.run.out_dir) / "tables"
    _write(pd.DataFrame([report.as_dict()]), out_dir / "rescore_summary.csv", "rescore summary")
    if not report.predictions.empty:
        _write(report.predictions, out_dir / "rescore_predictions.csv", "rescore predictions")
    if model is not None and not report.importance.empty:
        _write(report.importance, out_dir / "rescore_feature_importance.csv", "importance")
    for warning in report.warnings:
        typer.echo(f"WARNING: {warning}", err=True)


@app.command()
def admet(
    ligands: Path = typer.Option(..., "--ligands", "-l"),
    config: Optional[Path] = ConfigOpt,
    out: Optional[Path] = OutOpt,
    external: Optional[Path] = typer.Option(None, "--external",
                                            help="Third-party ADME/T batch export to merge."),
) -> None:
    """Compute the ADME/T and toxicity scorecard."""
    from insilico_derm.admet.importers import merge_external_admet
    from insilico_derm.admet.predictors import admet_frame
    from insilico_derm.chem.io import load_ligands

    cfg = _load(config, out, None)
    lig_set = load_ligands(ligands, ph=cfg.prep.ph,
                           canonicalize_tautomer=cfg.prep.canonicalize_tautomer)
    frame = merge_external_admet(admet_frame(lig_set), external or cfg.admet.external_csv)
    _write(frame, Path(cfg.run.out_dir) / "tables" / "admet_scorecard.csv", "ADME/T scorecard")


@app.command(name="skin-pharma")
def skin_pharma_cmd(
    ligands: Path = typer.Option(..., "--ligands", "-l"),
    receptors: Optional[Path] = ReceptorsOpt,
    config: Optional[Path] = ConfigOpt,
    out: Optional[Path] = OutOpt,
    targets: Optional[str] = TargetsOpt,
    seed: Optional[int] = SeedOpt,
    assays: Optional[Path] = typer.Option(None, "--assays",
                                          help="Measured ELISA/DCFDA table (calibrated mode)."),
    concentration: Optional[float] = typer.Option(None, "--concentration-um",
                                                  help="Applied surface concentration (uM)."),
) -> None:
    """Penetration modelling, skin-target docking and predicted marker modulation."""
    from insilico_derm.chem.io import load_ligands
    from insilico_derm.docking.affinity import binding_affinity_table
    from insilico_derm.docking.runner import DockingRunner, affinity_records
    from insilico_derm.pipeline import _target_specs
    from insilico_derm.skin_pharma.markers import calibrate_markers, predict_marker_panel
    from insilico_derm.skin_pharma.penetration import penetration_frame
    from insilico_derm.skin_pharma.targets import load_target_panel

    cfg = _load(config, out, seed,
                skin_pharma__applied_concentration_uM=concentration)
    out_dir = Path(cfg.run.out_dir) / "tables"
    lig_set = load_ligands(ligands, ph=cfg.prep.ph,
                           canonicalize_tautomer=cfg.prep.canonicalize_tautomer)
    penetration = penetration_frame(
        lig_set, surface_ph=cfg.skin_pharma.surface_ph, viable_ph=cfg.skin_pharma.viable_ph,
        applied_concentration_uM=cfg.skin_pharma.applied_concentration_uM,
    )
    _write(penetration, out_dir / "skin_penetration.csv", "skin penetration")

    if receptors is None:
        typer.echo("No --receptors given: marker prediction needs docking scores.", err=True)
        return
    panel = load_target_panel(cfg.skin_pharma.targets_config)
    specs = _target_specs(panel, Path(receptors), target_ids=_targets(targets),
                          keep_heteroatoms=cfg.prep.keep_heteroatoms)
    runner = DockingRunner(cfg.docking, cfg.prep, work_dir=Path(cfg.run.out_dir) / "work")
    campaign = runner.run(lig_set, specs)
    affinity = binding_affinity_table(affinity_records(campaign, lig_set),
                                      temperature_k=panel.temperature_k)
    markers = predict_marker_panel(
        affinity[["ligand", "target", "dg_kcal_mol"]], penetration, panel,
        applied_concentration_uM=cfg.skin_pharma.applied_concentration_uM,
        hill_coefficient=cfg.skin_pharma.markers.hill_coefficient,
        default_emax_percent=cfg.skin_pharma.markers.emax_percent,
        dg_uncertainty_kcal=cfg.skin_pharma.markers.dg_uncertainty_kcal,
        n_monte_carlo=cfg.skin_pharma.markers.n_monte_carlo, seed=cfg.run.seed,
    )
    _write(markers, out_dir / "marker_predictions.csv", "marker predictions")
    source = assays or cfg.skin_pharma.markers.calibration_csv
    if source is not None:
        merged, results = calibrate_markers(source, markers, penetration)
        _write(pd.DataFrame([r.as_dict() for r in results]),
               out_dir / "marker_calibration.csv", "marker calibration")
        _write(merged, out_dir / "marker_calibration_detail.csv", "calibration detail")


@app.command()
def safety(
    ligands: Path = typer.Option(..., "--ligands", "-l"),
    config: Optional[Path] = ConfigOpt,
    out: Optional[Path] = OutOpt,
    uv_epsilon: Optional[Path] = typer.Option(None, "--uv-epsilon",
                                              help="Measured UV-Vis epsilon table."),
    quantum: bool = typer.Option(False, "--quantum",
                                 help="Use xtb/psi4 electronic descriptors when installed."),
) -> None:
    """Skin irritation, sensitisation (DPRA/LLNA) and phototoxicity screening."""
    from insilico_derm.chem.io import load_ligands
    from insilico_derm.reporting.tables import safety_scorecard
    from insilico_derm.skin_pharma.safety import SafetyKnowledgeBase, safety_frame

    cfg = _load(config, out, None, safety__quantum=quantum or None)
    lig_set = load_ligands(ligands, ph=cfg.prep.ph,
                           canonicalize_tautomer=cfg.prep.canonicalize_tautomer)
    kb = SafetyKnowledgeBase.from_yaml(cfg.safety.alerts_config)
    frame = safety_frame(
        lig_set, kb, uv_epsilon=uv_epsilon or cfg.safety.uv_epsilon_csv,
        uv_epsilon_cutoff=cfg.safety.uv_epsilon_cutoff,
        enable_quantum=cfg.safety.quantum,
    )
    out_dir = Path(cfg.run.out_dir) / "tables"
    _write(frame, out_dir / "safety_detail.csv", "safety detail")
    _write(safety_scorecard(frame), out_dir / "safety_scorecard.csv", "safety scorecard")
    typer.echo(f"Alert libraries loaded: {kb.summary()}")


@app.command()
def report(
    from_dir: Path = typer.Option(..., "--from-dir", "-f",
                                  help="Directory containing a tables/ subdirectory."),
    config: Optional[Path] = ConfigOpt,
    out: Optional[Path] = OutOpt,
    max_rows: int = typer.Option(60, "--max-rows", help="Rows per Markdown/HTML table."),
) -> None:
    """Rebuild the Markdown/HTML report bundle from existing CSV tables."""
    from insilico_derm.reporting.report import write_report

    cfg = _load(config, out, None)
    tables_dir = Path(from_dir) / "tables"
    if not tables_dir.is_dir():
        raise typer.BadParameter(f"{tables_dir} does not exist")
    tables = {
        path.stem: pd.read_csv(path) for path in sorted(tables_dir.glob("*.csv"))
    }
    if not tables:
        raise typer.BadParameter(f"no CSV tables found in {tables_dir}")
    bundle = write_report(
        tables, out or from_dir, meta={"run_name": Path(from_dir).name,
                                       "engine": cfg.docking.engine, "seed": cfg.run.seed},
        formats=cfg.reports.formats, figures=cfg.reports.figures,
        figure_format=cfg.reports.figure_format, dpi=cfg.reports.dpi,
        parquet=cfg.reports.parquet, config_yaml=cfg.to_yaml(), max_markdown_rows=max_rows,
    )
    typer.echo(f"Report: {bundle.markdown} / {bundle.html}")


@app.command()
def pipeline(
    ligands: Path = typer.Option(..., "--ligands", "-l"),
    receptors: Optional[Path] = ReceptorsOpt,
    config: Optional[Path] = ConfigOpt,
    out: Optional[Path] = OutOpt,
    targets: Optional[str] = TargetsOpt,
    seed: Optional[int] = SeedOpt,
    engine: Optional[str] = typer.Option(None, "--engine", "-e"),
    assays: Optional[Path] = typer.Option(None, "--assays"),
    uv_epsilon: Optional[Path] = typer.Option(None, "--uv-epsilon"),
    redock: bool = typer.Option(False, "--redock", help="Enable redocking validation."),
    charge_mode: Optional[str] = ChargeModeOpt,
    film: bool = typer.Option(
        False, "--film", help="Enable the surface film and conditioning stage."
    ),
    seepage_stage: bool = typer.Option(
        False, "--seepage", help="Enable the multi-compartment seepage stage."
    ),
    solvation: Optional[str] = typer.Option(
        None, "--solvation",
        help="Implicit-solvent rescoring backend: none | openmm_gbsa.",
    ),
    stage2: bool = typer.Option(
        False, "--stage2",
        help=(
            "Enable Stage 2: retain each pose, rescore it with a second scoring function and "
            "check that it is a plausible geometry. Reported beside the docking score."
        ),
    ),
    rescoring: Optional[str] = typer.Option(
        None, "--rescoring",
        help=(
            "Comma-separated Stage 2 scoring functions: vina | vinardo | ad4. Implies "
            "--stage2. ad4 also needs stage2.ad4_maps_prefix, because it scores against "
            "AutoGrid maps rather than a receptor."
        ),
    ),
    gnina_binary: Optional[Path] = typer.Option(
        None, "--gnina-binary",
        help="Path to a gnina binary for CNN pose scoring. Implies --stage2.",
    ),
    gnina_fixtures: Optional[Path] = typer.Option(
        None, "--gnina-fixtures",
        help=(
            "Directory of stand-in gnina output to read instead of running it. Implies "
            "--stage2; results are marked as coming from a fixture."
        ),
    ),
    qsar: Optional[str] = typer.Option(
        None, "--qsar",
        help=(
            "Comma-separated 'source=path' QSAR exports to import, where source is opera, "
            "vega or generic. Each prediction carries its applicability-domain flag and "
            "reliability; out-of-domain rows are kept and flagged, never dropped."
        ),
    ),
    toxtree_jar: Optional[Path] = typer.Option(
        None, "--toxtree-jar",
        help=(
            "Path to the Toxtree jar, for the Cramer class and the threshold of "
            "toxicological concern. Needs a Java runtime; nothing is downloaded."
        ),
    ),
    toxtree_fixtures: Optional[Path] = typer.Option(
        None, "--toxtree-fixtures",
        help=(
            "Directory of stand-in Toxtree output to read instead of running the jar. "
            "Results are marked as coming from a fixture."
        ),
    ),
    toolbox_port: Optional[int] = typer.Option(
        None, "--toolbox-port",
        help=(
            "Port of a local OECD QSAR Toolbox Web API. The Toolbox WebSuite assigns it at "
            "run time and binds to localhost, so there is no default."
        ),
    ),
    toolbox_fixtures: Optional[Path] = typer.Option(
        None, "--toolbox-fixtures",
        help="Directory of stand-in QSAR Toolbox responses, one JSON file per route.",
    ),
) -> None:
    """Run every stage and write the full report bundle."""
    from insilico_derm.pipeline import run_pipeline

    cfg = _load(config, out, seed, docking__engine=engine)
    if uv_epsilon is not None:
        cfg.safety.uv_epsilon_csv = uv_epsilon
    if redock:
        cfg.redock.enabled = True
    if charge_mode is not None:
        cfg.prep_ion.charge_mode = charge_mode
    if solvation is not None:
        cfg.solvation.backend = solvation
    if film:
        cfg.surface_film.enabled = True
    if seepage_stage:
        cfg.seepage.enabled = True
    if rescoring is not None:
        cfg.stage2.rescoring_functions = [
            part.strip() for part in rescoring.split(",") if part.strip()
        ]  # validated by the pydantic model
    if gnina_binary is not None:
        cfg.stage2.gnina_binary = gnina_binary
        cfg.stage2.gnina = True
    if gnina_fixtures is not None:
        cfg.stage2.gnina_fixture_dir = gnina_fixtures
        cfg.stage2.gnina = True
    if stage2 or rescoring is not None or cfg.stage2.gnina:
        cfg.stage2.enabled = True
    if qsar is not None:
        for item in qsar.split(","):
            source, _, path = item.partition("=")
            if not path.strip():
                raise typer.BadParameter(
                    f"--qsar expects 'source=path' entries; got {item.strip()!r}"
                )
            cfg.safety_bridge.qsar_exports[source.strip().lower()] = Path(path.strip())
    if toxtree_jar is not None:
        cfg.safety_bridge.toxtree_jar = toxtree_jar
    if toxtree_fixtures is not None:
        cfg.safety_bridge.toxtree_fixture_dir = toxtree_fixtures
    if toolbox_port is not None:
        cfg.safety_bridge.toolbox_port = toolbox_port
    if toolbox_fixtures is not None:
        cfg.safety_bridge.toolbox_fixture_dir = toolbox_fixtures
    result = run_pipeline(
        cfg, ligand_source=ligands, receptor_dir=receptors,
        target_ids=_targets(targets), assay_csv=assays,
    )
    typer.echo("")
    typer.echo(f"Tables written : {len(result.tables)}")
    for name, frame in sorted(result.tables.items()):
        typer.echo(f"  - {name:38s} {len(frame):4d} rows x {len(frame.columns):3d} cols")
    if result.report:
        typer.echo(f"Figures        : {len(result.report.figures)}")
        typer.echo(f"Markdown report: {result.report.markdown}")
        typer.echo(f"HTML report    : {result.report.html}")
        if result.report.single_document:
            typer.echo(f"Single-file    : {result.report.single_document}")
    typer.echo("")
    typer.echo(DISCLAIMER)


@app.command()
def doctor() -> None:
    """Report every dependency, what it is for, and the exact command to install it."""
    from insilico_derm.deps import DEFAULT_BIN_DIR, check_dependencies, path_export_hint

    deps = check_dependencies()
    width = max(len(d.name) for d in deps)
    typer.echo(f"insilico-derm {__version__} dependency check\n")
    for dep in deps:
        marker = {"OK": "[ok]", "MISSING": "[!!]", "OPTIONAL-MISSING": "[--]"}[dep.status]
        detail = dep.version or dep.location or ""
        typer.echo(f"  {marker} {dep.name:<{width}}  {detail}")
        if not dep.found:
            typer.echo(f"       {dep.purpose}")
            typer.echo(f"       install: {dep.install_hint}")

    missing_required = [d for d in deps if d.status == "MISSING"]
    missing_optional = [d for d in deps if d.status == "OPTIONAL-MISSING"]
    typer.echo("")
    if missing_required:
        typer.echo(f"{len(missing_required)} required dependency/dependencies missing.")
    if any(d.auto_installable for d in missing_required + missing_optional):
        typer.echo("Run 'insilico-derm install-deps' to install what can be installed "
                   "automatically.")
    if not missing_required and not missing_optional:
        typer.echo("Everything is installed: real docking with --engine vina is available.")
    elif not missing_required:
        typer.echo("The pipeline will run. Missing optional components only limit which "
                   "engines and conversions are available.")
    if DEFAULT_BIN_DIR.exists():
        typer.echo(f"\nBinaries installed by this package live in {DEFAULT_BIN_DIR}.")
        typer.echo(f"To use them from any shell, add:\n  {path_export_hint()}")


@app.command(name="install-deps")
def install_deps(
    vina: bool = typer.Option(True, "--vina/--no-vina", help="Install AutoDock Vina."),
    python_extras: bool = typer.Option(
        True, "--python/--no-python", help="pip install Open Babel, Meeko and gemmi."
    ),
    bin_dir: Optional[Path] = typer.Option(
        None, "--bin-dir", help="Where to put downloaded binaries."
    ),
    overwrite: bool = typer.Option(False, "--overwrite", help="Re-download even if present."),
) -> None:
    """Install the docking dependencies that can be installed automatically.

    Open Babel and Meeko come from PyPI as prebuilt wheels. AutoDock Vina is downloaded as the
    official statically linked release binary published by the Scripps CCSB (Apache-2.0); it is
    not pip-installable, because the PyPI source distribution needs Boost and a C++ toolchain.
    """
    from insilico_derm.deps import (
        DEFAULT_BIN_DIR,
        install_python_extras,
        install_vina,
        path_export_hint,
    )

    target_dir = bin_dir or DEFAULT_BIN_DIR
    failures = 0

    if python_extras:
        typer.echo("Installing Python components (openbabel-wheel, meeko, gemmi)...")
        installed = install_python_extras()
        for package in installed:
            typer.echo(f"  installed {package}")
        if not installed:
            typer.echo("  nothing installed - check pip output above", err=True)
            failures += 1

    if vina:
        typer.echo(f"Installing AutoDock Vina into {target_dir}...")
        try:
            path = install_vina(target_dir, overwrite=overwrite)
        except RuntimeError as exc:
            typer.echo(f"  {exc}", err=True)
            failures += 1
        else:
            typer.echo(f"  installed {path}")
            typer.echo(f"  add to PATH with: {path_export_hint(target_dir)}")
            typer.echo("  (the pipeline also finds it there without changing PATH)")

    typer.echo("")
    typer.echo("Run 'insilico-derm doctor' to confirm.")
    if failures:
        raise typer.Exit(code=1)


@app.command(name="fetch-receptors")
def fetch_receptors(
    out: Path = typer.Option(
        Path("data/receptors"), "--out", "-o", help="Where prepared receptors are written."
    ),
    config: Optional[Path] = ConfigOpt,
    targets: Optional[str] = TargetsOpt,
    cache_dir: Optional[Path] = typer.Option(
        None, "--cache-dir", help="Where raw PDB/mmCIF downloads are cached."
    ),
    keep_structural_waters: bool = typer.Option(
        False, "--keep-structural-waters", help="Retain ordered, buried waters."
    ),
    overwrite: bool = typer.Option(False, "--overwrite", help="Re-download cached entries."),
) -> None:
    """Download and prepare a real receptor structure for every target in the skin panel.

    Entries come from the RCSB PDB (public domain, CC0). Each is cleaned, its co-crystal ligand
    located for grid-box placement, and a QC row written. Targets with no experimental structure
    are reported as skipped with the reason, never fabricated.
    """
    from insilico_derm.chem.fetch import fetch_frame, fetch_panel_structures
    from insilico_derm.skin_pharma.targets import load_target_panel

    cfg = _load(config, None, None)
    panel = load_target_panel(cfg.skin_pharma.targets_config)
    raw_dir = cache_dir or (Path(out) / "_raw")

    typer.echo(f"Fetching structures for {len(panel)} target(s) from the RCSB PDB...")
    records = fetch_panel_structures(
        panel,
        raw_dir=raw_dir,
        prepared_dir=out,
        target_ids=_targets(targets),
        keep_structural_waters=keep_structural_waters,
        overwrite=overwrite,
    )

    frame = fetch_frame(records)
    _write(frame, Path(out) / "structure_provenance.csv", "structure provenance")

    ok = [r for r in records if r.ok]
    skipped = [r for r in records if r.status == "skipped"]
    failed = [r for r in records if r.status == "failed"]
    typer.echo("")
    for record in records:
        if record.ok:
            resolution = f"{record.resolution_a:.2f} A" if record.resolution_a else "n/a"
            ligand = record.cocrystal_ligand or "no co-crystal ligand"
            typer.echo(f"  [ok] {record.target_id:14s} {record.pdb_id}  {resolution:>8s}  {ligand}")
        else:
            typer.echo(f"  [{record.status[:2]}] {record.target_id:14s} {record.reason}")
    typer.echo("")
    typer.echo(f"{len(ok)} prepared, {len(skipped)} skipped, {len(failed)} failed -> {out}")
    if ok:
        typer.echo(f"Run the pipeline against them with:  --receptors {out}")


prep_ion_app = typer.Typer(
    no_args_is_help=True,
    help="Charge-aware ligand preparation: speciation, adapters and the charge-collapse gate.",
)
app.add_typer(prep_ion_app, name="prep-ion")

benchmark_app = typer.Typer(
    no_args_is_help=True,
    help="Validate the docking setup itself: redocking RMSD and decoy enrichment.",
)
app.add_typer(benchmark_app, name="benchmark")

funnel_app = typer.Typer(
    no_args_is_help=True,
    help=(
        "The three-stage funnel: export species for a tool that cannot be called from here, "
        "import what it returned, and report how far each row got."
    ),
)
app.add_typer(funnel_app, name="funnel")


@funnel_app.command("export")
def funnel_export(
    ligands: Path = typer.Option(..., "--ligands", "-l", help="The ligand CSV to export."),
    out: Path = typer.Option(..., "--out", "-o", help="Where to write the export file."),
    target: str = typer.Option(
        "generic", "--target",
        help=(
            "Which tool the export is for: generic | toxtree | opera | vega | qsar_toolbox | "
            "derek. Each gets the columns that tool looks a structure up by."
        ),
    ),
    note: str = typer.Option("", "--note", help="A line recorded in the manifest."),
) -> None:
    """Write this run's species in the shape an external tool expects, plus a manifest."""
    from insilico_derm.chem.io import load_ligands
    from insilico_derm.funnel import FunnelError, export_species

    loaded = load_ligands(ligands)
    species = {
        lig.name: {
            "smiles": lig.smiles,
            "cas": str(getattr(lig, "cas", "") or ""),
            "entity_class": str(getattr(lig, "entity_type", "") or ""),
        }
        for lig in loaded
    }
    try:
        path, manifest = export_species(
            species, out, target=target, note=note,
        )
    except FunnelError as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(f"Exported {len(species)} species for {target}")
    typer.echo(f"  file     : {path}")
    typer.echo(f"  manifest : {manifest}")
    typer.echo(
        "\nA field this run does not have is written empty rather than guessed: an invented "
        "CAS number returns somebody else's toxicology."
    )


@funnel_app.command("import")
def funnel_import(
    path: Path = typer.Option(..., "--file", "-f", help="The file the tool returned."),
    source: str = typer.Option(
        ..., "--source",
        help="Which tool produced it: opera | vega | generic | toxtree | derek_nexus | "
             "sarah_nexus | oecd_qsar_toolbox.",
    ),
    out: Optional[Path] = typer.Option(
        None, "--out", "-o", help="Write the normalised table here as CSV."
    ),
) -> None:
    """Read an external tool's output through that tool's own reader."""
    from insilico_derm.funnel import FunnelError, import_results

    try:
        frame = import_results(path, source=source)
    except FunnelError as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(f"Imported {len(frame)} rows from {source}")
    if not frame.empty and "ad_flag" in frame.columns:
        counts = frame["ad_flag"].value_counts().to_dict()
        typer.echo(f"  applicability domain: {counts}")
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(out, index=False)
        typer.echo(f"  written: {out}")


@funnel_app.command("report")
def funnel_report(
    run: Path = typer.Option(
        ..., "--run", "-r", help="A finished run directory, or its tables/ directory."
    ),
    minimum_confirmation: str = typer.Option(
        "STAGE2_CONFIRMED", "--minimum-confirmation",
        help="TRIAGE_ONLY | STAGE2_CONFIRMED | STAGE3_CONFIRMED | MEASURED.",
    ),
    claim: str = typer.Option(
        "binds and modulates this target", "--claim",
        help="The claim each ingredient-target row is tested against.",
    ),
    write: bool = typer.Option(
        True, "--write/--no-write", help="Write the funnel tables beside the run's own."
    ),
) -> None:
    """Derive the confirmation axis, claim gate, matrix and calibration summary from a run."""
    from insilico_derm.funnel import FunnelError, build_funnel, read_tables, write_tables

    try:
        tables = read_tables(run)
        funnel_tables, notes = build_funnel(
            tables, claim=claim, minimum_confirmation=minimum_confirmation,
        )
    except FunnelError as exc:
        raise typer.BadParameter(str(exc)) from exc
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc

    typer.echo("")
    for name, frame in funnel_tables.items():
        typer.echo(f"  - {name:28s} {len(frame):4d} rows x {len(frame.columns):3d} cols")
    if "funnel_summary" in funnel_tables:
        typer.echo("")
        for row in funnel_tables["funnel_summary"].itertuples():
            typer.echo(
                f"  {row.confirmation_level:18s} {row.rows:5d} rows "
                f"({row.percent_of_rows:5.1f}%)"
            )
    if notes:
        typer.echo("")
        for note in notes:
            typer.echo(f"  ! {note}")
    if write:
        written = write_tables(funnel_tables, run)
        typer.echo("")
        typer.echo(f"Wrote {len(written)} table(s) into {run}")


@prep_ion_app.command("run")
def prep_ion_run(
    ligands: Path = typer.Option(..., "--ligands", "-l"),
    config: Optional[Path] = ConfigOpt,
    out: Optional[Path] = OutOpt,
    charge_mode: Optional[str] = ChargeModeOpt,
    ph: Optional[float] = typer.Option(
        None, "--ph", help="pH at which species are enumerated (skin surface 4.5-5.5)."
    ),
) -> None:
    """Enumerate ionisation states and write the speciation tables."""
    from insilico_derm.chem.io import load_ligands
    from insilico_derm.prep_ion import plan_speciation, speciation_tables

    cfg = _load(config, out, None)
    if charge_mode is not None:
        cfg.prep_ion.charge_mode = charge_mode  # validated by the pydantic model
    if ph is not None:
        cfg.prep_ion.ph = ph
    lig_set = load_ligands(
        ligands, ph=cfg.prep.ph, standardize=cfg.prep.standardize_ligands,
        add_polar_hydrogens=cfg.prep.add_polar_hydrogens,
    )
    plan = plan_speciation(
        lig_set, mode=cfg.prep_ion.charge_mode, ph=cfg.prep_ion.ph,
        ph_window=(cfg.prep_ion.ph - cfg.prep_ion.ph_tolerance,
                   cfg.prep_ion.ph + cfg.prep_ion.ph_tolerance),
    )
    tables_dir = Path(cfg.run.out_dir) / "tables"
    for name, frame in speciation_tables(plan).items():
        _write(frame, tables_dir / f"{name}.csv", name.replace("_", " "))
    typer.echo(f"Backend used   : {plan.backend_used}")
    overridden = plan.overridden()
    if overridden:
        typer.echo(
            f"CAUTION: {len(overridden)} species were assigned a different ionisation state "
            f"than submitted: {', '.join(sorted(overridden))}",
            err=True,
        )
    for warning in plan.warnings:
        typer.echo(f"  ! {warning}", err=True)


@prep_ion_app.command("doctor")
def prep_ion_doctor() -> None:
    """Report which speciation and rescoring adapters are usable here."""
    from insilico_derm.docking.solvation import backend_status
    from insilico_derm.prep_ion.adapters import adapter_status
    from insilico_derm.prep_ion.writers import meeko_available

    typer.echo("Speciation adapters")
    for status in adapter_status():
        mark = "ok" if status.available else "--"
        typer.echo(f"  [{mark}] {status.name:18s} {status.kind:12s} {status.detail}")
        if not status.available and status.install_hint:
            typer.echo(f"         install: {status.install_hint}")
    typer.echo("")
    typer.echo("Solvated rescoring backends")
    for entry in backend_status():
        mark = "ok" if entry["available"] else "--"
        typer.echo(
            f"  [{mark}] {entry['backend']:18s} {entry['licence']:12s} {entry['detail']}"
        )
        if not entry["available"]:
            typer.echo(f"         install: {entry['install_hint']}")
    typer.echo("")
    if meeko_available():
        typer.echo("[ok] meeko is installed: the charge-preserving PDBQT path is available.")
    else:
        typer.echo(
            "[--] meeko is NOT installed. Without it, every PDBQT goes through Open Babel, "
            "which re-assigns protonation, so a paired acid and conjugate base collapse into "
            "byte-identical docking inputs. Install with: pip install meeko",
            err=True,
        )


@benchmark_app.command("redock")
def benchmark_redock(
    receptors: Path = typer.Option(..., "--receptors", "-r"),
    config: Optional[Path] = ConfigOpt,
    out: Optional[Path] = OutOpt,
    targets: Optional[str] = TargetsOpt,
    engine: Optional[str] = typer.Option(None, "--engine", "-e"),
) -> None:
    """Re-dock each deposited ligand into its own structure and report symmetry-aware RMSD."""
    from insilico_derm.benchmark import run_redock_campaign
    from insilico_derm.skin_pharma.targets import load_target_panel

    cfg = _load(config, out, None, docking__engine=engine)
    panel = load_target_panel(cfg.skin_pharma.targets_config)
    campaign = run_redock_campaign(
        panel, receptors, cfg.docking, cfg.prep,
        target_ids=_targets(targets),
        work_dir=Path(cfg.run.out_dir) / "work" / "redock",
        seed=cfg.run.seed,
        threshold=cfg.benchmark.rmsd_threshold,
        cache_dir=cfg.benchmark.cache_dir,
    )
    _write(
        campaign.frame(), Path(cfg.run.out_dir) / "tables" / "redock_benchmark.csv",
        "redocking benchmark",
    )
    typer.echo("")
    typer.echo(campaign.verdict())


@benchmark_app.command("enrichment")
def benchmark_enrichment(
    actives: Path = typer.Option(
        ..., "--actives", help="CSV of known actives: name, smiles, target."
    ),
    receptors: Path = typer.Option(..., "--receptors", "-r"),
    decoys: Optional[Path] = typer.Option(
        None, "--decoys",
        help=(
            "CSV library the decoys are drawn from (name, smiles). Without it nothing is "
            "computed: property-matched decoys must come from a real compound collection."
        ),
    ),
    config: Optional[Path] = ConfigOpt,
    out: Optional[Path] = OutOpt,
    targets: Optional[str] = TargetsOpt,
    engine: Optional[str] = typer.Option(None, "--engine", "-e"),
) -> None:
    """Dock actives against property-matched decoys and report AUROC, BEDROC and EF."""
    from insilico_derm.benchmark import enrichment_frame, run_enrichment_campaign
    from insilico_derm.skin_pharma.targets import load_target_panel

    cfg = _load(config, out, None, docking__engine=engine)
    panel = load_target_panel(cfg.skin_pharma.targets_config)
    results, docked, warnings = run_enrichment_campaign(
        actives, panel, receptors, cfg.docking, cfg.prep,
        decoy_library=decoys or cfg.benchmark.actives_csv,
        target_ids=_targets(targets),
        work_dir=Path(cfg.run.out_dir) / "work" / "enrichment",
        decoys_per_active=cfg.benchmark.decoys_per_active,
        min_actives=cfg.benchmark.min_actives,
        seed=cfg.run.seed,
    )
    tables_dir = Path(cfg.run.out_dir) / "tables"
    if results:
        _write(enrichment_frame(results), tables_dir / "enrichment_benchmark.csv",
               "decoy enrichment")
    if not docked.empty:
        _write(docked, tables_dir / "enrichment_docking.csv", "actives and decoys docked")
    typer.echo("")
    for warning in warnings:
        typer.echo(f"  ! {warning}", err=True)
    for result in results:
        if result.withheld_reason:
            typer.echo(f"  ! {result.target}: {result.withheld_reason}", err=True)


@app.command(name="surface-film")
def surface_film_cmd(
    config: Optional[Path] = ConfigOpt,
    out: Optional[Path] = OutOpt,
    formulations: Optional[Path] = typer.Option(
        None, "--formulations",
        help="CSV of formulations; without it the config's single formulation is used.",
    ),
    calibration: Optional[Path] = typer.Option(
        None, "--calibration", help="Measured Corneometer / Tewameter CSV to fit against."
    ),
) -> None:
    """Score surface film formation and conditioning for a polymer as supplied."""
    from insilico_derm.surface_film import (
        FilmFormulation,
        calibrate_film,
        film_frame,
        film_profile,
        film_warnings,
        formulations_from_frame,
    )

    cfg = _load(config, out, None)
    if formulations is not None:
        entries = formulations_from_frame(pd.read_csv(formulations))
    else:
        entries = [
            FilmFormulation(
                name=cfg.run.name,
                mn_kda=cfg.surface_film.mw_kda_distribution.mn_kda,
                mw_kda=cfg.surface_film.mw_kda_distribution.mw_kda,
                degree_of_deacetylation_pct=cfg.surface_film.degree_of_deacetylation_pct,
                counter_ion=cfg.surface_film.counter_ion,
                formulation_ph=cfg.surface_film.formulation_ph,
                solids_wt_pct=cfg.surface_film.solids_wt_pct,
                uv_filter_present=bool(cfg.surface_film.uv_filters),
                uv_filter_name=", ".join(cfg.surface_film.uv_filters),
            )
        ]
    frame = film_frame(entries)
    tables_dir = Path(cfg.run.out_dir) / "tables"
    _write(frame, tables_dir / "surface_film_scorecard.csv", "surface film scorecard")
    source = calibration or cfg.surface_film.calibration_csv
    if source is not None:
        merged, fit = calibrate_film(frame, source)
        _write(merged, tables_dir / "surface_film_calibration_detail.csv", "film calibration")
        _write(fit, tables_dir / "surface_film_calibration.csv", "film calibration fit")
    typer.echo("")
    for warning in film_warnings([film_profile(e) for e in entries]):
        typer.echo(f"  ! {warning}", err=True)


@app.command()
def seepage(
    ligands: Path = typer.Option(..., "--ligands", "-l"),
    config: Optional[Path] = ConfigOpt,
    out: Optional[Path] = OutOpt,
    calibration: Optional[Path] = typer.Option(
        None, "--calibration",
        help="Measured Franz-cell / tape-stripping / confocal-Raman CSV to fit against.",
    ),
) -> None:
    """Model permeation, layer retention and systemic clearance across the five compartments."""
    from insilico_derm.applicability import classify_ligands, filter_for_stage
    from insilico_derm.chem.io import load_ligands
    from insilico_derm.seepage import (
        calibrate_seepage,
        inputs_from_penetration,
        seepage_frame,
        seepage_warnings,
    )
    from insilico_derm.skin_pharma.penetration import penetration_frame

    cfg = _load(config, out, None)
    lig_set = load_ligands(
        ligands, ph=cfg.prep.ph, standardize=cfg.prep.standardize_ligands,
        add_polar_hydrogens=cfg.prep.add_polar_hydrogens,
    )
    domains = classify_ligands(lig_set)
    penetration = penetration_frame(
        lig_set, surface_ph=cfg.skin_pharma.surface_ph, viable_ph=cfg.skin_pharma.viable_ph,
        applied_concentration_uM=cfg.skin_pharma.applied_concentration_uM,
    )
    frame = seepage_frame(
        inputs_from_penetration(
            penetration,
            charges={n: int(getattr(lig, "formal_charge", 0))
                     for n, lig in zip(lig_set.names, lig_set)},
            entity_classes={n: d.entity_class for n, d in domains.items()},
        ),
        exposure_hours=cfg.seepage.exposure_hours,
        applied_concentration_ug_ml=cfg.seepage.applied_concentration_ug_ml,
    )
    frame = filter_for_stage(frame, domains, "seepage", ligand_column="ingredient")
    tables_dir = Path(cfg.run.out_dir) / "tables"
    _write(frame, tables_dir / "seepage_depth_profile.csv", "seepage depth profile")
    source = calibration or cfg.seepage.calibration_csv
    if source is not None:
        merged, fit = calibrate_seepage(frame, source)
        _write(merged, tables_dir / "seepage_calibration_detail.csv", "seepage calibration")
        _write(fit, tables_dir / "seepage_calibration.csv", "seepage calibration fit")
    typer.echo("")
    for warning in seepage_warnings(frame):
        typer.echo(f"  ! {warning}", err=True)


def app_main() -> None:
    """Console-script entry point."""
    try:
        app()
    except KeyboardInterrupt:  # pragma: no cover
        typer.echo("interrupted", err=True)
        sys.exit(130)


if __name__ == "__main__":  # pragma: no cover
    app_main()


@app.command(name="demo-data")
def demo_data(
    out: Path = typer.Option(
        Path("insilico-derm-demo"), "--out", "-o", help="Directory to write the starter files to."
    ),
) -> None:
    """Write a runnable starter ingredient list and configuration into a new directory.

    A user who installed from PyPI has no repository checkout, so there is nothing for
    ``--ligands`` to point at. This writes the demo ingredient set and both configurations so
    the quickstart in the README works straight after ``pip install``.
    """
    out.mkdir(parents=True, exist_ok=True)
    (out / "configs").mkdir(exist_ok=True)

    written: list[Path] = []
    for name in BUNDLED_DATA:
        target = out / name
        target.write_bytes(bundled_config_path(name).read_bytes())
        written.append(target)
    for name in BUNDLED_CONFIGS:
        target = out / "configs" / name
        target.write_bytes(bundled_config_path(name).read_bytes())
        written.append(target)

    for path in written:
        typer.echo(f"  wrote {path}")
    typer.echo("")
    typer.echo(f"Next:  cd {out}")
    typer.echo("")
    typer.echo("Descriptors, penetration and safety only, no receptors needed:")
    typer.echo("  insilico-derm pipeline -c configs/default.yaml -l ingredients.csv -o reports/demo")
    typer.echo("")
    typer.echo("Add docking, with real experimental structures and the real Vina engine:")
    typer.echo("  insilico-derm install-deps")
    typer.echo("  insilico-derm fetch-receptors -t TNF_ALPHA,KEAP1,MMP1,TYROSINASE -o receptors")
    typer.echo(
        "  insilico-derm pipeline -c configs/vina.yaml -l ingredients.csv -r receptors "
        "-o reports/vina"
    )
