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
        rec_coords = (
            np.asarray([[a.x, a.y, a.z] for a in receptor.atoms], dtype=float)
            if receptor.atoms
            else np.zeros((0, 3))
        )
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
            # A rigid random placement routinely drops the ligand through the pocket wall,
            # which then reads out as dozens of sub-angstrom "hydrogen bonds". Resolve that
            # before the pose is returned: first by reorienting in place, which is what a real
            # search does and which keeps the ligand in the cavity, and only then by nudging it.
            anchor = _clamp_to_box(
                (base @ rot.T + centre + offset).mean(axis=0, keepdims=True), centre, half
            )[0]
            coords = _best_orientation(base, anchor, rec_coords, rng, first_rotation=rot)
            coords = _clamp_to_box(coords, centre, half)
            coords, n_clashes = _relieve_clashes(coords, rec_coords, centre, half)
            displacement = float(np.linalg.norm(coords.mean(axis=0) - centre))
            poses.append(
                Pose(
                    rank=rank,
                    score=round(score, 3),
                    coordinates=coords,
                    elements=elements,
                    rmsd_lb=0.0 if rank == 1 else round(displacement, 3),
                    rmsd_ub=0.0 if rank == 1 else round(displacement * 1.6, 3),
                    extra={"mock_surrogate": 1.0, "residual_clashes": float(n_clashes)},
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


#: Heavy-atom separation below which two atoms are interpenetrating rather than in contact.
#: Matches ``interactions.CLASH_MAX`` so a relieved pose produces no clash rows.
MIN_CONTACT_A = 2.4

#: How many rigid-body relief steps to attempt before giving up and reporting the remainder.
MAX_RELIEF_STEPS = 60


def _clamp_to_box(coords: np.ndarray, centre: np.ndarray, half: np.ndarray) -> np.ndarray:
    """Scale a pose about the box centre until every atom lies inside the box."""
    extent = np.abs(coords - centre).max(axis=0)
    over = extent > half
    if not over.any():
        return coords
    with np.errstate(divide="ignore", invalid="ignore"):
        factor = np.where(over & (extent > 0), half / np.where(extent > 0, extent, 1.0), 1.0)
    return centre + (coords - centre) * factor


def _clearest_point(
    rec_coords: np.ndarray, centre: np.ndarray, half: np.ndarray, *, n: int = 9
) -> np.ndarray:
    """The point inside the box furthest from any receptor atom.

    When a ligand simply does not fit where it was dropped, pushing it around the box one step
    at a time can stall against a wall. Seating it at the most open point first gives the relief
    loop somewhere to work from, and that point is the best available stand-in for a pocket
    centre. The grid is coarse on purpose: this is a placement heuristic, not a search.
    """
    if rec_coords.size == 0:
        return centre.copy()
    axes = [np.linspace(centre[k] - half[k], centre[k] + half[k], n) for k in range(3)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    # Nearest-receptor-atom distance for each candidate, in chunks to bound memory.
    best_point, best_clearance = centre.copy(), -1.0
    for start in range(0, len(grid), 256):
        chunk = grid[start : start + 256]
        d = np.sqrt(((chunk[:, None, :] - rec_coords[None, :, :]) ** 2).sum(axis=2)).min(axis=1)
        idx = int(np.argmax(d))
        if float(d[idx]) > best_clearance:
            best_clearance = float(d[idx])
            best_point = chunk[idx]
    return best_point


#: Orientations tried when seating a ligand in the pocket. A rod-shaped molecule in a small
#: cavity fits in some orientations and not others, so reorienting beats shoving it about.
N_ORIENTATION_TRIES = 24


def _count_clashes(coords: np.ndarray, rec_coords: np.ndarray, min_contact: float) -> int:
    if rec_coords.size == 0 or coords.size == 0:
        return 0
    dist = np.sqrt(((coords[:, None, :] - rec_coords[None, :, :]) ** 2).sum(axis=2))
    return int((dist < min_contact).sum())


def _best_orientation(
    base: np.ndarray,
    anchor: np.ndarray,
    rec_coords: np.ndarray,
    rng: np.random.Generator,
    *,
    first_rotation: np.ndarray,
    min_contact: float = MIN_CONTACT_A,
    n_tries: int = N_ORIENTATION_TRIES,
) -> np.ndarray:
    """Place ``base`` at ``anchor`` in whichever random orientation clashes least.

    Reorienting in place is the physically right first move: it keeps the ligand inside the
    cavity it was placed in, whereas translating to escape a wall clash tends to push it out
    through the pocket mouth and leave it contacting nothing at all.
    """
    best = base @ first_rotation.T + anchor
    best_clashes = _count_clashes(best, rec_coords, min_contact)
    if best_clashes == 0 or rec_coords.size == 0:
        return best
    for _ in range(n_tries):
        trial = base @ _random_rotation(rng).T + anchor
        clashes = _count_clashes(trial, rec_coords, min_contact)
        if clashes < best_clashes:
            best, best_clashes = trial, clashes
            if clashes == 0:
                break
    return best


def _settle_back(
    coords: np.ndarray,
    origin: np.ndarray,
    rec_coords: np.ndarray,
    min_contact: float,
    *,
    steps: int = 12,
) -> np.ndarray:
    """Pull a relieved pose back towards where it started, as far as it can go cleanly.

    The relief loop pushes in whole steps, so it routinely overshoots and leaves the ligand
    floating in the middle of the cavity with no contacts at all - which is just as unphysical
    as burying it, and would read out as a ligand that touches nothing. A bisection back towards
    the original placement recovers the closest clash-free pose, which is the one that actually
    makes contacts with the pocket wall.
    """
    low, high = 0.0, 1.0  # 0 = stay where relief left it, 1 = back at the original placement
    best = coords
    for _ in range(steps):
        mid = (low + high) / 2.0
        trial = coords + (origin - coords) * mid
        dist = np.sqrt(((trial[:, None, :] - rec_coords[None, :, :]) ** 2).sum(axis=2))
        if dist.min() >= min_contact:
            best, low = trial, mid
        else:
            high = mid
    return best


def _relieve_clashes(
    coords: np.ndarray,
    rec_coords: np.ndarray,
    centre: np.ndarray,
    half: np.ndarray,
    *,
    min_contact: float = MIN_CONTACT_A,
    max_steps: int = MAX_RELIEF_STEPS,
) -> tuple[np.ndarray, int]:
    """Push a rigidly placed ligand out of the receptor until no heavy atoms interpenetrate.

    This is deliberately a rigid-body translation, not a minimisation: the mock engine makes no
    claim to find a binding mode, only to produce a pose whose *geometry is physically possible*
    so that interaction counting is meaningful. Each step moves the whole ligand along the summed
    repulsion from every clashing receptor atom, then re-clamps it into the box.

    Returns the moved coordinates and the number of clashes still present, which is recorded on
    the pose rather than hidden - a pose that cannot be relieved is a real signal that the box
    does not enclose an open pocket.
    """
    if rec_coords.size == 0 or coords.size == 0:
        return coords, 0

    origin = coords.copy()
    for _ in range(max_steps):
        diff = coords[:, None, :] - rec_coords[None, :, :]
        dist = np.sqrt((diff**2).sum(axis=2))
        clashing = dist < min_contact
        n_clashes = int(clashing.sum())
        if n_clashes == 0:
            return _settle_back(coords, origin, rec_coords, min_contact), 0

        # Summed outward repulsion, weighted by how deep each overlap is.
        depth = np.where(clashing, min_contact - dist, 0.0)
        safe = np.where(dist > 1e-6, dist, 1e-6)
        direction = (diff / safe[:, :, None] * depth[:, :, None]).sum(axis=(0, 1))
        norm = float(np.linalg.norm(direction))
        if norm < 1e-9:
            # Perfectly symmetric burial: nudge along the box's longest axis instead.
            direction = np.zeros(3)
            direction[int(np.argmax(half))] = 1.0
            norm = 1.0
        step = direction / norm * max(0.25, float(depth.max()))
        moved = _clamp_to_box(coords + step, centre, half)
        if np.allclose(moved, coords):
            # The clamp is cancelling the step: the pose is pinned against the box wall.
            break
        coords = moved

    diff = coords[:, None, :] - rec_coords[None, :, :]
    dist = np.sqrt((diff**2).sum(axis=2))
    remaining = int((dist < min_contact).sum())
    if remaining == 0:
        return coords, 0

    # Translation alone could not seat it. Re-centre on the most open point in the box and try
    # once more; if that still leaves overlap, the box genuinely has no cavity big enough for
    # this ligand, and the count is returned so the caller can record it.
    target = _clearest_point(rec_coords, centre, half)
    recentred = _clamp_to_box(coords - coords.mean(axis=0) + target, centre, half)
    for _ in range(max_steps):
        diff = recentred[:, None, :] - rec_coords[None, :, :]
        dist = np.sqrt((diff**2).sum(axis=2))
        clashing = dist < min_contact
        if not clashing.any():
            return recentred, 0
        depth = np.where(clashing, min_contact - dist, 0.0)
        safe = np.where(dist > 1e-6, dist, 1e-6)
        direction = (diff / safe[:, :, None] * depth[:, :, None]).sum(axis=(0, 1))
        norm = float(np.linalg.norm(direction))
        if norm < 1e-9:
            break
        stepped = _clamp_to_box(
            recentred + direction / norm * max(0.25, float(depth.max())), centre, half
        )
        if np.allclose(stepped, recentred):
            break
        recentred = stepped

    diff = recentred[:, None, :] - rec_coords[None, :, :]
    dist = np.sqrt((diff**2).sum(axis=2))
    after = int((dist < min_contact).sum())
    return (recentred, after) if after < remaining else (coords, remaining)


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

