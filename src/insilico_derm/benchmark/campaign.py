"""Orchestration for the two benchmarks: redocking and decoy enrichment.

The low-level pieces live in :mod:`insilico_derm.benchmark.redock` and
:mod:`insilico_derm.benchmark.enrichment`. This module resolves them against a prepared
receptor directory, so that both benchmarks can be run from the same inputs an ordinary
screen uses, with nothing invented along the way.

Neither benchmark reports a number it cannot support. A target with no deposited ligand is
skipped with a reason rather than redocked against a pose that does not exist, and a target
with too few actives has its enrichment metrics withheld rather than computed on a set where
a single compound decides the answer.
"""

from __future__ import annotations

import csv
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd
from rdkit import Chem

from insilico_derm.config import DockingConfig, PrepConfig
from insilico_derm.docking.runner import DockingRunner, TargetSpec
from insilico_derm.logging_utils import get_logger
from insilico_derm.skin_pharma.targets import SkinTargetPanel

from .enrichment import (
    DecoySpec,
    EnrichmentResult,
    evaluate_enrichment,
    property_matched_decoys,
)
from .redock import RedockCampaign, run_redock_benchmark

LOG = get_logger(__name__)

PROVENANCE_FILE = "structure_provenance.csv"


def deposited_structures(receptor_dir: str | Path) -> dict[str, tuple[Path, str, str]]:
    """Map target id to ``(deposited structure, pdb id, ligand code)``.

    Read from the ``structure_provenance.csv`` that ``fetch-receptors`` writes beside the
    prepared receptors. Redocking needs the *deposited* structure, because receptor
    preparation strips the co-crystallised ligand that is the reference pose; without this
    file there is nothing to reproduce and the benchmark says so rather than inventing a
    target.
    """
    receptor_dir = Path(receptor_dir)
    manifest = receptor_dir / PROVENANCE_FILE
    if not manifest.exists():
        LOG.warning(
            "%s holds no %s, so no deposited structures are available to redock against. "
            "Re-run 'insilico-derm fetch-receptors' into this directory.",
            receptor_dir, PROVENANCE_FILE,
        )
        return {}
    out: dict[str, tuple[Path, str, str]] = {}
    with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            target = (row.get("target_id") or "").strip()
            source = (row.get("source_path") or "").strip()
            ligand = (row.get("cocrystal_ligand") or "").strip()
            pdb_id = (row.get("pdb_id") or "").strip()
            if not target or not source or ligand in ("", "none"):
                continue
            path = Path(source)
            if not path.exists():
                LOG.debug("%s: cached structure %s is gone", target, path)
                continue
            out[target] = (path, pdb_id, ligand)
    return out


def _specs(
    panel: SkinTargetPanel,
    receptor_dir: Path,
    target_ids: Sequence[str] | None,
    keep_heteroatoms: Sequence[str],
) -> list[TargetSpec]:
    specs: list[TargetSpec] = []
    for target in panel.select(target_ids):
        path = receptor_dir / f"{target.id}.pdb"
        if not path.exists():
            continue
        specs.append(
            TargetSpec(
                target_id=target.id,
                receptor_path=path,
                site_center=target.site_center,
                site_residues=target.site_residues,
                reference_ligand=target.reference_ligand,
                keep_heteroatoms=tuple(
                    {*keep_heteroatoms, *target.required_cofactors}
                ),
            )
        )
    return specs


def run_redock_campaign(
    panel: SkinTargetPanel,
    receptor_dir: str | Path,
    docking: DockingConfig,
    prep: PrepConfig | None = None,
    *,
    target_ids: Sequence[str] | None = None,
    work_dir: Path,
    seed: int = 20251229,
    threshold: float = 2.0,
    cache_dir: Path | None = None,
) -> RedockCampaign:
    """Redock every deposited ligand into its own prepared receptor."""
    receptor_dir = Path(receptor_dir)
    prep = prep or PrepConfig()
    specs = _specs(panel, receptor_dir, target_ids, prep.keep_heteroatoms)
    if not specs:
        raise ValueError(
            f"no prepared receptors in {receptor_dir} match the target panel; run "
            f"'insilico-derm fetch-receptors' first"
        )
    runner = DockingRunner(docking, prep, work_dir=work_dir)
    receptors: dict[str, Any] = {}
    for spec in specs:
        receptor, _box = runner.load_target(spec)
        receptors[spec.target_id] = receptor
    return run_redock_benchmark(
        runner.engine,
        receptors,
        deposited_structures(receptor_dir),
        work_dir=work_dir,
        seed=seed,
        cache_dir=cache_dir,
        box_size=docking.box.size,
        exhaustiveness=docking.exhaustiveness,
        cpu=docking.cpu,
        timeout_s=docking.timeout_s,
        threshold=threshold,
    )


def _read_actives(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def run_enrichment_campaign(
    actives_csv: str | Path,
    panel: SkinTargetPanel,
    receptor_dir: str | Path,
    docking: DockingConfig,
    prep: PrepConfig | None = None,
    *,
    decoy_library: str | Path | None = None,
    target_ids: Sequence[str] | None = None,
    work_dir: Path,
    decoys_per_active: int = 50,
    min_actives: int = 5,
    seed: int = 20251229,
) -> tuple[list[EnrichmentResult], pd.DataFrame, list[str]]:
    """Dock known actives against property-matched decoys and score the ranking.

    Returns the per-target results, the docked table that produced them, and any warnings
    about the decoy selection. The actives CSV needs ``name``, ``smiles`` and ``target``
    columns; the decoy library, when supplied, needs ``name`` and ``smiles``.
    """
    from insilico_derm.chem.io import Ligand, LigandSet

    receptor_dir = Path(receptor_dir)
    prep = prep or PrepConfig()
    rows = _read_actives(actives_csv)
    if not rows:
        raise ValueError(f"{actives_csv} holds no rows")

    actives: list[tuple[str, Chem.Mol]] = []
    active_targets: dict[str, str] = {}
    for row in rows:
        name = (row.get("name") or row.get("ligand") or "").strip()
        smiles = (row.get("smiles") or "").strip()
        mol = Chem.MolFromSmiles(smiles) if smiles else None
        if not name or mol is None:
            LOG.warning("skipping active %r: no parsable SMILES", name or row)
            continue
        actives.append((name, mol))
        active_targets[name] = (row.get("target") or "").strip()

    candidates: list[tuple[str, Chem.Mol]] = []
    if decoy_library is not None:
        for row in _read_actives(decoy_library):
            name = (row.get("name") or row.get("ligand") or "").strip()
            mol = Chem.MolFromSmiles((row.get("smiles") or "").strip())
            if name and mol is not None:
                candidates.append((name, mol))
    warnings: list[str] = []
    if not candidates:
        warnings.append(
            "no decoy library was supplied, so enrichment cannot be computed. Property-matched "
            "decoys must come from a real compound collection; generating them would measure "
            "the generator, not the docking setup."
        )
        return [], pd.DataFrame(), warnings

    spec = DecoySpec(decoys_per_active=decoys_per_active)
    selection, decoy_warnings = property_matched_decoys(actives, candidates, spec)
    warnings.extend(decoy_warnings)
    if selection.empty:
        warnings.append("no candidate passed the property-matching window; nothing to dock")
        return [], pd.DataFrame(), warnings

    by_name = dict(actives) | dict(candidates)
    screened = LigandSet()
    labels: dict[str, int] = {}
    for name, _mol in actives:
        screened.add(Ligand(name=name, smiles=Chem.MolToSmiles(by_name[name]),
                            mol=by_name[name], source="active"))
        labels[name] = 1
    for name in selection["decoy"].astype(str).unique():
        if name in labels or name not in by_name:
            continue
        screened.add(Ligand(name=name, smiles=Chem.MolToSmiles(by_name[name]),
                            mol=by_name[name], source="decoy"))
        labels[name] = 0

    specs = _specs(panel, receptor_dir, target_ids, prep.keep_heteroatoms)
    if not specs:
        raise ValueError(f"no prepared receptors in {receptor_dir} match the target panel")
    runner = DockingRunner(docking, prep, work_dir=work_dir)
    campaign = runner.run(screened, specs)
    docked = campaign.docking_frame()
    if docked.empty:
        warnings.append("every docking failed; no enrichment can be computed")
        return [], docked, warnings
    docked["is_active"] = docked["ligand"].map(labels).fillna(0).astype(int)
    docked["intended_target"] = docked["ligand"].map(active_targets).fillna("")

    results = [
        evaluate_enrichment(docked, target=target, min_actives=min_actives)
        for target in sorted(docked["target"].astype(str).unique())
    ]
    return results, docked, warnings
