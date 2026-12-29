"""Deterministic mock docking engine.

Purpose: let the whole pipeline - grid definition, pose handling, interaction
fingerprinting, rescoring, statistics and reporting - run and be tested without any
external binary, network access or licence. Poses are real 3D coordinates placed inside
the grid box, so geometric code paths are genuinely exercised.

Scores are produced by a transparent, descriptor-based surrogate scoring function. They
are plausible in magnitude and ordering but they are NOT physics-based predictions:
every result is tagged ``MOCK_DRY_RUN`` and the reporting layer refuses to drop that tag.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import Crippen, Lipinski, rdMolDescriptors

from insilico_derm.chem.io import Ligand
from insilico_derm.chem.pocket import GridBox
from insilico_derm.chem.receptor import Receptor
from insilico_derm.docking.base import DockingEngine, DockingResult, Pose
from insilico_derm.seeds import derive_seed

# Surrogate scoring-function weights (kcal/mol per unit of each term).
W_BURIED_SURFACE = -0.095     # per heavy atom, size-dependent dispersion term
W_HBOND = -0.42               # per donor/acceptor that can reach the pocket wall
W_HYDROPHOBIC = -0.26         # per lipophilic contact unit
W_ROTOR_PENALTY = 0.22        # entropic cost per rotatable bond
W_POLAR_DESOLVATION = 0.012   # per A^2 of TPSA buried against an apolar wall
W_CHARGE_PENALTY = 0.45       # per unit of formal charge (desolvation cost)
BASE_OFFSET = -1.2


class MockEngine(DockingEngine):
    """Dry-run engine with reproducible, descriptor-driven surrogate scores."""

    name = "mock"
    binary_name = None

    def available(self) -> bool:  # always usable
        return True

    def version(self) -> str:
        return "insilico-derm-mock/1.0"

    def _surrogate_score(self, mol: Chem.Mol, receptor: Receptor, rng: np.random.Generator) -> float:
        heavy = mol.GetNumHeavyAtoms()
        clogp = float(Crippen.MolLogP(mol))
        tpsa = float(rdMolDescriptors.CalcTPSA(mol))
        hbd = int(Lipinski.NumHDonors(mol))
        hba = int(Lipinski.NumHAcceptors(mol))
        rotors = int(Lipinski.NumRotatableBonds(mol))
        charge = abs(Chem.GetFormalCharge(mol))
        aromatic = int(rdMolDescriptors.CalcNumAromaticRings(mol))

        # Receptor character: fraction of polar wall atoms shapes the H-bond/lipophilic mix.
        polar_fraction = (
            sum(1 for a in receptor.atoms if a.is_polar) / max(1, len(receptor.atoms))
        )
        hbond_capacity = min(hbd + hba, 8) * (0.45 + polar_fraction)
        lipophilic_units = max(0.0, clogp) * (1.35 - polar_fraction) + 0.6 * aromatic

        score = (
            BASE_OFFSET
            + W_BURIED_SURFACE * heavy
            + W_HBOND * hbond_capacity
            + W_HYDROPHOBIC * lipophilic_units
            + W_ROTOR_PENALTY * rotors
            + W_POLAR_DESOLVATION * tpsa * (1.0 - polar_fraction)
            + W_CHARGE_PENALTY * charge
        )
        # Reproducible per-(ligand, receptor) jitter standing in for search stochasticity.
        score += float(rng.normal(0.0, 0.35))
        return float(np.clip(score, -16.0, 0.5))

    def dock(
        self,
        ligand: Ligand,
        receptor: Receptor,
        box: GridBox,
        *,
        work_dir: Path,
        seed: int,
        num_modes: int = 9,
        exhaustiveness: int = 8,
        energy_range: float = 3.0,
        cpu: int = 1,
        timeout_s: int = 900,
    ) -> DockingResult:
        started = time.perf_counter()
        child = derive_seed(seed, ligand.name, receptor.name)
        rng = np.random.default_rng(child)

        mol3d = ligand.with_3d(seed=child % (2**31 - 1))
        conf = mol3d.GetConformer()
        base = np.asarray(conf.GetPositions(), dtype=float)
        base -= base.mean(axis=0)
        elements = [a.GetSymbol().upper() for a in mol3d.GetAtoms()]

        best = self._surrogate_score(ligand.mol, receptor, rng)
        centre = np.asarray(box.center, dtype=float)
        half = np.asarray(box.size, dtype=float) / 2.0
        # Engines return modes in ascending score order, so the penalties are sorted and
        # the first pose is always the best one.
        penalties = np.concatenate(
            [[0.0], np.sort(rng.uniform(0.15, 1.6, size=max(0, num_modes - 1)))]
        )
        poses: list[Pose] = []
        for rank, penalty in enumerate(penalties, start=1):
            score = best + float(penalty)
            if score - best > energy_range:
                break
            # Random rigid-body placement that keeps every atom inside the box.
            rot = _random_rotation(rng)
            shift_scale = 0.0 if rank == 1 else min(2.5, 0.35 * (rank - 1))
            offset = rng.normal(0.0, shift_scale, size=3)
            coords = base @ rot.T + centre + offset
            extent = np.abs(coords - centre).max(axis=0)
            over = extent > half
            if over.any():
                coords = centre + (coords - centre) * np.where(over, half / extent, 1.0)
            displacement = float(np.linalg.norm(coords.mean(axis=0) - centre))
            poses.append(
                Pose(
                    rank=rank,
                    score=round(score, 3),
                    coordinates=coords,
                    elements=elements,
                    rmsd_lb=0.0 if rank == 1 else round(displacement, 3),
                    rmsd_ub=0.0 if rank == 1 else round(displacement * 1.6, 3),
                    extra={"mock_surrogate": 1.0},
                )
            )

        runtime = time.perf_counter() - started
        return DockingResult(
            ligand=ligand.name,
            receptor=receptor.name,
            engine=self.name,
            poses=poses,
            box=box,
            runtime_s=runtime,
            engine_version=self.version(),
            log=(
                "MOCK DRY RUN - surrogate descriptor scoring function; no physics-based "
                f"search performed (seed={child})."
            ),
            provenance="MOCK_DRY_RUN",
            warnings=["Scores are mock surrogates, not docking predictions."],
        )


def _random_rotation(rng: np.random.Generator) -> np.ndarray:
    """Uniformly distributed random rotation matrix (Shoemake's quaternion method)."""
    u1, u2, u3 = rng.random(3)
    q = np.array(
        [
            np.sqrt(1 - u1) * np.sin(2 * np.pi * u2),
            np.sqrt(1 - u1) * np.cos(2 * np.pi * u2),
            np.sqrt(u1) * np.sin(2 * np.pi * u3),
            np.sqrt(u1) * np.cos(2 * np.pi * u3),
        ]
    )
    x, y, z, w = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )

