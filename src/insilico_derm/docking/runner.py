"""Orchestration of docking campaigns across ligand x target grids."""

from __future__ import annotations

import tempfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
from rdkit.Chem import Crippen

from insilico_derm.chem.io import Ligand, LigandSet
from insilico_derm.chem.pocket import GridBox, define_box
from insilico_derm.chem.receptor import Receptor, prepare_receptor
from insilico_derm.config import DockingConfig, PrepConfig
from insilico_derm.docking.base import DockingEngine, DockingError, DockingResult
from insilico_derm.docking.external import GninaEngine, SminaEngine, VinaEngine
from insilico_derm.docking.interactions import InteractionFingerprint, fingerprint_pose
from insilico_derm.docking.mock import MockEngine
from insilico_derm.logging_utils import get_logger

LOG = get_logger(__name__)

ENGINES: dict[str, type[DockingEngine]] = {
    "mock": MockEngine,
    "vina": VinaEngine,
    "smina": SminaEngine,
    "gnina": GninaEngine,
}


def get_engine(name: str, binary: str | None = None, **options: Any) -> DockingEngine:
    """Instantiate a docking engine adapter by name."""
    try:
        cls = ENGINES[name]
    except KeyError as exc:
        raise DockingError(
            f"unknown docking engine {name!r}; available: {sorted(ENGINES)}"
        ) from exc
    return cls(binary=binary, **options)


@dataclass(slots=True)
class TargetSpec:
    """A docking target: a receptor file plus its binding-site annotation."""

    target_id: str
    receptor_path: Path
    reference_ligand: str | None = None
    site_center: tuple[float, float, float] | None = None
    site_residues: tuple[str, ...] = ()
    keep_heteroatoms: tuple[str, ...] = ()
    chains: tuple[str, ...] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class CampaignOutput:
    """Everything a docking campaign produced, ready for the reporting layer."""

    results: list[DockingResult]
    fingerprints: list[InteractionFingerprint]
    receptors: dict[str, Receptor]
    boxes: dict[str, GridBox]
    failures: list[dict[str, str]] = field(default_factory=list)

    def docking_frame(self) -> pd.DataFrame:
        return pd.DataFrame([r.as_dict() for r in self.results])

    def interaction_frame(self) -> pd.DataFrame:
        return pd.DataFrame([fp.summary() for fp in self.fingerprints])

    def interaction_detail_frame(self) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        for fp in self.fingerprints:
            rows.extend(fp.detail_rows())
        return pd.DataFrame(rows)

    def receptor_qc_frame(self) -> pd.DataFrame:
        rows = []
        for name, receptor in self.receptors.items():
            row = {"target": name, **receptor.qc.as_dict()}
            box = self.boxes.get(name)
            if box is not None:
                row.update(box.as_dict())
            rows.append(row)
        return pd.DataFrame(rows)


class DockingRunner:
    """Run a ligand x target docking campaign with one configured engine."""

    def __init__(
        self,
        docking_config: DockingConfig,
        prep_config: PrepConfig | None = None,
        *,
        engine: DockingEngine | None = None,
        work_dir: Path | None = None,
        charge_mode: str = "obabel_ph74",
        ligand_writer: str = "auto",
        keep_pose_files: bool = False,
    ) -> None:
        self.cfg = docking_config
        self.prep = prep_config or PrepConfig()
        self.engine = engine or get_engine(
            docking_config.engine, docking_config.binary,
            charge_mode=charge_mode, ligand_writer=ligand_writer,
            keep_pose_files=keep_pose_files,
        )
        self._tmp: tempfile.TemporaryDirectory[str] | None = None
        if work_dir is None:
            self._tmp = tempfile.TemporaryDirectory(prefix="insilico-derm-dock-")
            work_dir = Path(self._tmp.name)
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)

    def __del__(self) -> None:  # pragma: no cover - cleanup only
        if self._tmp is not None:
            self._tmp.cleanup()

    def load_target(self, spec: TargetSpec) -> tuple[Receptor, GridBox]:
        """Prepare a receptor and resolve its grid box, honouring the prep configuration."""
        keep_het = sorted({*self.prep.keep_heteroatoms, *spec.keep_heteroatoms})
        extract = [spec.reference_ligand] if spec.reference_ligand else ["LIG"]
        receptor = prepare_receptor(
            spec.receptor_path,
            name=spec.target_id,
            remove_waters=self.prep.remove_waters,
            keep_structural_waters=self.prep.keep_structural_waters,
            keep_heteroatoms=keep_het,
            remove_altloc=self.prep.remove_altloc,
            chains=spec.chains,
            extract_ligand_resnames=extract,
        )
        mode = self.cfg.box.mode
        center: tuple[float, float, float] | None = self.cfg.box.center
        if spec.site_center is not None and mode in ("explicit", "ligand_centroid"):
            mode, center = "explicit", spec.site_center
        box = define_box(
            receptor,
            mode=mode,
            center=center,
            size=self.cfg.box.size,
            padding=self.cfg.box.padding,
            reference_ligand=spec.reference_ligand,
            site_residues=spec.site_residues,
        )
        return receptor, box

    def run(
        self,
        ligands: LigandSet | Sequence[Ligand],
        targets: Iterable[TargetSpec],
        *,
        fingerprints: bool = True,
    ) -> CampaignOutput:
        """Dock every ligand into every target."""
        lig_list = list(ligands)
        out = CampaignOutput(results=[], fingerprints=[], receptors={}, boxes={})
        for spec in targets:
            try:
                receptor, box = self.load_target(spec)
            except (ValueError, OSError) as exc:
                LOG.error("target %s could not be prepared: %s", spec.target_id, exc)
                out.failures.append(
                    {"target": spec.target_id, "ligand": "*", "stage": "prep", "error": str(exc)}
                )
                continue
            out.receptors[spec.target_id] = receptor
            out.boxes[spec.target_id] = box
            target_dir = self.work_dir / spec.target_id
            target_dir.mkdir(parents=True, exist_ok=True)
            for ligand in lig_list:
                try:
                    result = self.engine.dock(
                        ligand,
                        receptor,
                        box,
                        work_dir=target_dir,
                        seed=self.cfg.seed,
                        num_modes=self.cfg.num_modes,
                        exhaustiveness=self.cfg.exhaustiveness,
                        energy_range=self.cfg.energy_range,
                        cpu=self.cfg.cpu,
                        timeout_s=self.cfg.timeout_s,
                    )
                except DockingError as exc:
                    LOG.error("docking failed %s/%s: %s", ligand.name, spec.target_id, exc)
                    out.failures.append(
                        {"target": spec.target_id, "ligand": ligand.name,
                         "stage": "dock", "error": str(exc)}
                    )
                    continue
                out.results.append(result)
                if fingerprints and result.poses:
                    out.fingerprints.append(
                        fingerprint_pose(
                            result.best, receptor, ligand.mol, ligand_name=ligand.name
                        )
                    )
        LOG.info(
            "campaign complete: %d result(s), %d failure(s) with engine %s",
            len(out.results), len(out.failures), self.engine.name,
        )
        return out


def affinity_records(
    campaign: CampaignOutput, ligands: LigandSet | Sequence[Ligand]
) -> list[dict[str, Any]]:
    """Build the input records for :func:`insilico_derm.docking.affinity.binding_affinity_table`."""
    by_name = {lig.name: lig for lig in ligands}
    records: list[dict[str, Any]] = []
    for result in campaign.results:
        lig = by_name.get(result.ligand)
        if lig is None:
            continue
        records.append(
            {
                "ligand": result.ligand,
                "target": result.receptor,
                "dg_kcal_mol": result.best_score,
                "heavy_atoms": lig.heavy_atoms,
                "clogp": float(Crippen.MolLogP(lig.mol)),
            }
        )
    return records


def control_scores(campaign: CampaignOutput, controls: Mapping[str, str]) -> dict[str, float]:
    """Extract per-target reference (positive control) docking scores."""
    out: dict[str, float] = {}
    for result in campaign.results:
        wanted = controls.get(result.receptor)
        if wanted and result.ligand == wanted:
            out[result.receptor] = result.best_score
    return out
