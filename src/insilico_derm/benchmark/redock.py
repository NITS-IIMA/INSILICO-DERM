"""Native-ligand redocking across a target panel.

For each target that has a usable co-crystallised ligand, the ligand is rebuilt from the
deposited structure (:mod:`.native`), docked into the prepared receptor with the same engine
and box the production run uses, and compared with its experimental pose.

Two RMSD values are reported because they answer different questions. The top-ranked pose's
RMSD says whether the *scoring function* picks the right answer. The best RMSD over all poses
says whether the *search* found it at all. A setup that finds the pose but ranks it third has
a scoring problem; one that never finds it has a sampling or box problem. Collapsing the two
hides which.

Targets without a redockable ligand are listed as explicit skips with a reason - an apo
structure, a protein-protein interface with nothing bound, or a component definition that
could not be reconciled with the deposited copy. They are never silently omitted, because a
benchmark that quietly drops its hard cases is not a benchmark.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from insilico_derm.benchmark.native import NativeLigand, recover_native_ligand
from insilico_derm.chem.io import Ligand
from insilico_derm.chem.pocket import GridBox, define_box
from insilico_derm.docking.base import DockingEngine, DockingError
from insilico_derm.docking.rmsd import pose_rmsd
from insilico_derm.logging_utils import get_logger

LOG = get_logger(__name__)

DEFAULT_RMSD_THRESHOLD = 2.0


@dataclass(slots=True)
class RedockRecord:
    """Outcome of redocking one native ligand, or the reason it was skipped."""

    target: str
    pdb_id: str = ""
    ligand_code: str = ""
    status: str = "ok"
    reason: str = ""
    n_heavy_atoms: int = 0
    n_poses: int = 0
    dg_kcal_mol: float = float("nan")
    rmsd_top_pose_a: float = float("nan")
    rmsd_best_pose_a: float = float("nan")
    best_pose_rank: int = -1
    threshold_a: float = DEFAULT_RMSD_THRESHOLD
    passed: bool = False
    box_centre: tuple[float, float, float] | None = None
    template_source: str = ""

    def as_dict(self) -> dict[str, Any]:
        def r(value: float) -> float | None:
            return None if value != value else round(float(value), 3)

        row: dict[str, Any] = {
            "target": self.target,
            "pdb_id": self.pdb_id,
            "ligand_code": self.ligand_code,
            "status": self.status,
            "reason": self.reason,
            "n_heavy_atoms": self.n_heavy_atoms,
            "n_poses": self.n_poses,
            "dg_kcal_mol": r(self.dg_kcal_mol),
            "rmsd_top_pose_a": r(self.rmsd_top_pose_a),
            "rmsd_best_pose_a": r(self.rmsd_best_pose_a),
            "best_pose_rank": self.best_pose_rank,
            "rmsd_threshold_a": self.threshold_a,
            "redock_pass": self.passed,
            "template_source": self.template_source,
            "provenance": "VINA_DOCKING" if self.status == "ok" else "NOT_APPLICABLE",
        }
        if self.box_centre is not None:
            row["box_center_x"], row["box_center_y"], row["box_center_z"] = (
                round(v, 3) for v in self.box_centre
            )
        return row


@dataclass(slots=True)
class RedockCampaign:
    """All redocking records plus the summary a report needs."""

    records: list[RedockRecord] = field(default_factory=list)
    threshold_a: float = DEFAULT_RMSD_THRESHOLD

    @property
    def attempted(self) -> list[RedockRecord]:
        return [r for r in self.records if r.status == "ok"]

    @property
    def skipped(self) -> list[RedockRecord]:
        return [r for r in self.records if r.status != "ok"]

    @property
    def n_passed(self) -> int:
        return sum(1 for r in self.attempted if r.passed)

    @property
    def success_rate(self) -> float:
        attempted = self.attempted
        return float("nan") if not attempted else self.n_passed / len(attempted)

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame([r.as_dict() for r in self.records]) if self.records else pd.DataFrame()

    def summary_frame(self) -> pd.DataFrame:
        attempted = self.attempted
        rmsds = [r.rmsd_top_pose_a for r in attempted if r.rmsd_top_pose_a == r.rmsd_top_pose_a]
        return pd.DataFrame(
            [
                {
                    "n_targets": len(self.records),
                    "n_redocked": len(attempted),
                    "n_skipped": len(self.skipped),
                    "n_passed": self.n_passed,
                    "success_rate": (
                        None if self.success_rate != self.success_rate
                        else round(self.success_rate, 4)
                    ),
                    "median_rmsd_top_pose_a": (
                        round(float(np.median(rmsds)), 3) if rmsds else None
                    ),
                    "rmsd_threshold_a": self.threshold_a,
                    "interpretation": self.verdict(),
                    "provenance": "VINA_DOCKING",
                }
            ]
        )

    def verdict(self) -> str:
        """A plain sentence about what the numbers mean, including when they mean little."""
        attempted = self.attempted
        if not attempted:
            return (
                "No target in this panel carried a redockable co-crystal ligand, so the "
                "docking setup has not been validated against any experimental pose."
            )
        rate = self.success_rate
        if len(attempted) < 5:
            return (
                f"{self.n_passed} of {len(attempted)} native ligands were reproduced within "
                f"{self.threshold_a:g} A. With fewer than five redocked targets this is an "
                f"indication, not a success rate."
            )
        if rate >= 0.7:
            return (
                f"{self.n_passed} of {len(attempted)} native ligands reproduced within "
                f"{self.threshold_a:g} A ({rate * 100:.0f} %), which is in the range usually "
                f"accepted for a validated docking setup."
            )
        if rate >= 0.4:
            return (
                f"{self.n_passed} of {len(attempted)} native ligands reproduced within "
                f"{self.threshold_a:g} A ({rate * 100:.0f} %). This is mixed: treat rankings "
                f"on the failing targets with caution and inspect their boxes."
            )
        return (
            f"Only {self.n_passed} of {len(attempted)} native ligands reproduced within "
            f"{self.threshold_a:g} A ({rate * 100:.0f} %). The setup does not reproduce known "
            f"geometry on this panel, and affinity rankings from it should not be relied on "
            f"until the failures are understood."
        )


def _box_for(receptor: Any, native: NativeLigand, size: Sequence[float]) -> GridBox:
    """Box centred on the native ligand: the fairest possible test of the search."""
    return define_box(
        receptor, mode="explicit", center=native.centroid, size=tuple(size),
    )


def redock_target(
    engine: DockingEngine,
    receptor: Any,
    native: NativeLigand,
    *,
    work_dir: Path,
    seed: int,
    box_size: Sequence[float] = (22.0, 22.0, 22.0),
    exhaustiveness: int = 16,
    num_modes: int = 9,
    cpu: int = 1,
    timeout_s: int = 1800,
    threshold: float = DEFAULT_RMSD_THRESHOLD,
) -> RedockRecord:
    """Redock one native ligand and score the result against its crystal pose."""
    record = RedockRecord(
        target=getattr(receptor, "name", ""), pdb_id=native.pdb_id,
        ligand_code=native.code, n_heavy_atoms=native.n_heavy_atoms,
        threshold_a=threshold, template_source=native.template_source,
    )
    if native.mol is None:
        record.status = "skipped"
        record.reason = native.template_source
        return record

    ligand = Ligand(
        name=f"{native.code}_native", mol=native.mol, smiles="", source="deposited_structure",
    )
    box = _box_for(receptor, native, box_size)
    record.box_centre = box.center
    try:
        result = engine.dock(
            ligand, receptor, box, work_dir=Path(work_dir), seed=seed, num_modes=num_modes,
            exhaustiveness=exhaustiveness, cpu=cpu, timeout_s=timeout_s,
        )
    except DockingError as exc:
        record.status = "failed"
        record.reason = str(exc)[:300]
        return record

    poses = [p for p in result.poses if p.coordinates.shape[0] == native.coords.shape[0]]
    if not poses:
        record.status = "skipped"
        shape = result.poses[0].coordinates.shape[0] if result.poses else 0
        record.reason = (
            f"the docked poses have {shape} atoms against {native.coords.shape[0]} in the "
            f"deposited copy, so no atom-wise RMSD is defined"
        )
        return record

    record.n_poses = len(poses)
    record.dg_kcal_mol = float(poses[0].score)
    rmsds = [
        pose_rmsd(
            pose.coordinates, native.coords, mol=native.mol,
            elements=list(native.elements), symmetry_corrected=True,
        )
        for pose in poses
    ]
    record.rmsd_top_pose_a = rmsds[0]
    best_index = int(np.argmin(rmsds))
    record.rmsd_best_pose_a = rmsds[best_index]
    record.best_pose_rank = best_index + 1
    record.passed = record.rmsd_top_pose_a <= threshold
    return record


def run_redock_benchmark(
    engine: DockingEngine,
    receptors: dict[str, Any],
    structures: dict[str, tuple[Path, str, str]],
    *,
    work_dir: Path,
    seed: int,
    cache_dir: Path | None = None,
    box_size: Sequence[float] = (22.0, 22.0, 22.0),
    exhaustiveness: int = 16,
    cpu: int = 1,
    timeout_s: int = 1800,
    threshold: float = DEFAULT_RMSD_THRESHOLD,
) -> RedockCampaign:
    """Redock every target that has a usable native ligand.

    ``structures`` maps target id to ``(deposited_structure_path, pdb_id, ligand_code)``.
    """
    campaign = RedockCampaign(threshold_a=threshold)
    for target_id, receptor in receptors.items():
        entry = structures.get(target_id)
        if entry is None:
            campaign.records.append(
                RedockRecord(
                    target=target_id, status="skipped",
                    reason="no deposited structure was cached for this target",
                )
            )
            continue
        path, pdb_id, code = entry
        native, reason = recover_native_ligand(
            path, code, pdb_id, cache_dir=cache_dir,
        )
        if native is None or not native.usable:
            campaign.records.append(
                RedockRecord(
                    target=target_id, pdb_id=pdb_id, ligand_code=code, status="skipped",
                    reason=reason or "no redockable ligand",
                    n_heavy_atoms=native.n_heavy_atoms if native else 0,
                )
            )
            continue
        LOG.info("redocking %s native ligand %s (%d heavy atoms)",
                 target_id, code, native.n_heavy_atoms)
        record = redock_target(
            engine, receptor, native, work_dir=Path(work_dir) / target_id, seed=seed,
            box_size=box_size, exhaustiveness=exhaustiveness, cpu=cpu, timeout_s=timeout_s,
            threshold=threshold,
        )
        record.target = target_id
        campaign.records.append(record)
    return campaign
