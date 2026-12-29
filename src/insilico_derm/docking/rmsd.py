"""Pose RMSD and redocking validation.

Symmetry-corrected RMSD is computed by enumerating the ligand's graph automorphisms with
RDKit substructure matching, which is the standard way to avoid spuriously large RMSD
values for symmetric groups (phenyl, carboxylate, t-butyl).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from rdkit import Chem

from insilico_derm.docking.base import Pose


def _heavy_atom_mask(elements: Sequence[str]) -> np.ndarray:
    return np.asarray([e.upper() != "H" for e in elements], dtype=bool)


def pose_rmsd(
    pose_coords: np.ndarray,
    reference_coords: np.ndarray,
    *,
    mol: Chem.Mol | None = None,
    elements: Sequence[str] | None = None,
    symmetry_corrected: bool = True,
) -> float:
    """In-place RMSD between a pose and a reference pose (no superposition).

    Redocking validation compares poses in the crystallographic frame, so the structures
    are deliberately NOT superimposed - that is what makes the < 2.0 A criterion meaningful.
    """
    pose_coords = np.asarray(pose_coords, dtype=float)
    reference_coords = np.asarray(reference_coords, dtype=float)
    if elements is not None:
        mask = _heavy_atom_mask(elements)
        if mask.sum() and mask.shape[0] == pose_coords.shape[0]:
            pose_coords = pose_coords[mask]
            if mask.shape[0] == reference_coords.shape[0]:
                reference_coords = reference_coords[mask]
    if pose_coords.shape != reference_coords.shape:
        raise ValueError(
            f"coordinate shape mismatch: {pose_coords.shape} vs {reference_coords.shape}"
        )

    def _rmsd(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.sqrt(((a - b) ** 2).sum(axis=1).mean()))

    best = _rmsd(pose_coords, reference_coords)
    if not symmetry_corrected or mol is None:
        return best
    heavy_mol = Chem.RemoveHs(Chem.Mol(mol))
    if heavy_mol.GetNumAtoms() != pose_coords.shape[0]:
        return best
    matches = heavy_mol.GetSubstructMatches(
        heavy_mol, uniquify=False, useChirality=False, maxMatches=1000
    )
    for match in matches:
        permuted = reference_coords[list(match)]
        best = min(best, _rmsd(pose_coords, permuted))
    return best


@dataclass(slots=True)
class RedockResult:
    """Outcome of redocking one co-crystallised ligand."""

    target: str
    ligand: str
    best_pose_rank: int
    rmsd_best_scored: float
    rmsd_best_overall: float
    threshold: float
    passed: bool
    n_poses: int
    dg_kcal_mol: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "ligand": self.ligand,
            "n_poses": self.n_poses,
            "dg_kcal_mol": round(self.dg_kcal_mol, 3),
            "best_scored_pose_rmsd_a": round(self.rmsd_best_scored, 3),
            "best_overall_pose_rmsd_a": round(self.rmsd_best_overall, 3),
            "best_overall_pose_rank": self.best_pose_rank,
            "rmsd_threshold_a": self.threshold,
            "redock_pass": self.passed,
        }


def redock_validation(
    poses: Sequence[Pose],
    reference_coords: np.ndarray,
    *,
    target: str,
    ligand: str,
    mol: Chem.Mol | None = None,
    threshold: float = 2.0,
) -> RedockResult:
    """Compare docked poses against the crystallographic pose.

    Two numbers are reported, because they answer different questions:
      * ``rmsd_best_scored``  - did the top-ranked pose reproduce the crystal pose?
        (the honest measure of whether the scoring function works)
      * ``rmsd_best_overall`` - did the search find the crystal pose at all?
        (the measure of whether sampling was adequate)
    """
    if not poses:
        raise ValueError("no poses supplied for redocking validation")
    ordered = sorted(poses, key=lambda p: p.score)
    rmsds: list[float] = []
    for pose in ordered:
        rmsds.append(
            pose_rmsd(
                pose.coordinates, reference_coords, mol=mol, elements=pose.elements
            )
        )
    best_idx = int(np.argmin(rmsds))
    return RedockResult(
        target=target,
        ligand=ligand,
        best_pose_rank=ordered[best_idx].rank,
        rmsd_best_scored=rmsds[0],
        rmsd_best_overall=rmsds[best_idx],
        threshold=threshold,
        passed=rmsds[0] <= threshold,
        n_poses=len(poses),
        dg_kcal_mol=ordered[0].score,
    )
