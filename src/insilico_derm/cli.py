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
) -> None:
    """Run every stage and write the full report bundle."""
    from insilico_derm.pipeline import run_pipeline

    cfg = _load(config, out, seed, docking__engine=engine)
    if uv_epsilon is not None:
        cfg.safety.uv_epsilon_csv = uv_epsilon
    if redock:
        cfg.redock.enabled = True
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
