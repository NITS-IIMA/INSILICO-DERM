"""Binding-site and grid-box definition.

Three modes are supported and all of them record the exact box that was used:
  * ``explicit``        - user-supplied centre (e.g. from the literature).
  * ``ligand_centroid`` - centroid of a co-crystallised ligand, padded.
  * ``auto_pocket``     - grid-based cavity detection (LIGSITE-style buriedness scan).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from insilico_derm.chem.receptor import Atom, Receptor
from insilico_derm.logging_utils import get_logger

LOG = get_logger(__name__)

VDW_RADII = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "P": 1.80, "H": 1.09,
             "ZN": 1.39, "MG": 1.73, "FE": 1.56, "CU": 1.40, "MN": 1.61, "CA": 1.97}


def _triple(values: Iterable[float]) -> tuple[float, float, float]:
    """Narrow an iterable of three floats to a fixed-length tuple."""
    a, b, c = (float(v) for v in values)
    return (a, b, c)


@dataclass(frozen=True, slots=True)
class GridBox:
    """An exactly reproducible docking grid box."""

    center: tuple[float, float, float]
    size: tuple[float, float, float]
    mode: str
    provenance: str
    pocket_volume_a3: float | None = None
    lining_residues: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "center_x": round(self.center[0], 3),
            "center_y": round(self.center[1], 3),
            "center_z": round(self.center[2], 3),
            "size_x": round(self.size[0], 3),
            "size_y": round(self.size[1], 3),
            "size_z": round(self.size[2], 3),
            "box_mode": self.mode,
            "box_provenance": self.provenance,
            "pocket_volume_a3": self.pocket_volume_a3,
            "lining_residues": ";".join(self.lining_residues) or "n/a",
        }

    @property
    def volume(self) -> float:
        return float(np.prod(self.size))


def _coords(atoms: Sequence[Atom]) -> np.ndarray:
    return np.asarray([[a.x, a.y, a.z] for a in atoms], dtype=float)


#: Radius used to list the residues lining a box centre, and to decide whether an
#: explicitly supplied centre actually sits inside the structure at all.
_LINING_RADIUS = 10.0


def _lining(receptor: Receptor, center: np.ndarray,
            radius: float = _LINING_RADIUS) -> tuple[str, ...]:
    coords = _coords(receptor.atoms)
    if coords.size == 0:
        return ()
    distances = np.linalg.norm(coords - center, axis=1)
    labels: list[str] = []
    for idx in np.argsort(distances):
        if distances[idx] > radius:
            break
        label = receptor.atoms[idx].residue_label
        if label not in labels:
            labels.append(label)
    return tuple(labels[:25])


def detect_pocket(
    receptor: Receptor,
    *,
    spacing: float = 1.0,
    probe_radius: float = 1.4,
    min_buriedness: int = 5,
    margin: float = 4.0,
) -> tuple[np.ndarray, float, np.ndarray]:
    """LIGSITE-style cavity scan.

    Grid points outside the protein van der Waals volume are scored by how many of the
    seven scan axes are blocked by protein in both directions ("protein-solvent-protein"
    events). The largest connected cluster of buried points is returned.

    Returns:
        (centre, volume_in_cubic_angstrom, cluster_points)
    """
    coords = _coords(receptor.atoms)
    radii = np.asarray(
        [VDW_RADII.get(a.element, 1.7) + probe_radius for a in receptor.atoms], dtype=float
    )
    lo = coords.min(axis=0) - margin
    hi = coords.max(axis=0) + margin
    axes = [np.arange(lo[d], hi[d] + spacing, spacing) for d in range(3)]
    shape = tuple(len(a) for a in axes)
    occupancy = np.zeros(shape, dtype=bool)

    # Mark grid points inside the (inflated) protein volume.
    for point, radius in zip(coords, radii):
        idx_lo = [max(0, int(np.floor((point[d] - radius - lo[d]) / spacing))) for d in range(3)]
        idx_hi = [min(shape[d] - 1, int(np.ceil((point[d] + radius - lo[d]) / spacing)))
                  for d in range(3)]
        if any(idx_lo[d] > idx_hi[d] for d in range(3)):
            continue
        sub = np.ix_(
            np.arange(idx_lo[0], idx_hi[0] + 1),
            np.arange(idx_lo[1], idx_hi[1] + 1),
            np.arange(idx_lo[2], idx_hi[2] + 1),
        )
        gx = axes[0][idx_lo[0]: idx_hi[0] + 1][:, None, None]
        gy = axes[1][idx_lo[1]: idx_hi[1] + 1][None, :, None]
        gz = axes[2][idx_lo[2]: idx_hi[2] + 1][None, None, :]
        d2 = (gx - point[0]) ** 2 + (gy - point[1]) ** 2 + (gz - point[2]) ** 2
        occupancy[sub] |= d2 <= radius**2

    free = ~occupancy
    buriedness = np.zeros(shape, dtype=np.int8)
    directions = [
        (1, 0, 0), (0, 1, 0), (0, 0, 1),
        (1, 1, 1), (1, 1, -1), (1, -1, 1), (-1, 1, 1),
    ]
    for dx, dy, dz in directions:
        fwd = _blocked_along(occupancy, (dx, dy, dz))
        bwd = _blocked_along(occupancy, (-dx, -dy, -dz))
        buriedness += (fwd & bwd & free).astype(np.int8)

    cavity = buriedness >= min_buriedness
    if not cavity.any():
        LOG.warning("no cavity found at buriedness>=%d; falling back to protein centroid",
                    min_buriedness)
        centre = coords.mean(axis=0)
        return centre, 0.0, np.empty((0, 3))

    labels = _label_components(cavity)
    counts = np.bincount(labels.ravel())
    counts[0] = 0
    best = int(np.argmax(counts))
    pts = np.argwhere(labels == best)
    world = np.stack([axes[d][pts[:, d]] for d in range(3)], axis=1)
    volume = float(pts.shape[0] * spacing**3)
    return world.mean(axis=0), volume, world


def _blocked_along(occupancy: np.ndarray, direction: tuple[int, int, int]) -> np.ndarray:
    """True where protein occupancy exists somewhere along ``direction`` from each point."""
    blocked = np.zeros_like(occupancy, dtype=bool)
    acc = occupancy.copy()
    # Cumulative OR by repeated shifting (log-free but bounded by the grid diameter).
    steps = max(occupancy.shape)
    shift = 1
    while shift < steps:
        offset = (direction[0] * shift, direction[1] * shift, direction[2] * shift)
        acc = acc | _shift(acc, offset)
        shift *= 2
    blocked = _shift(acc, direction)
    return blocked


def _shift(arr: np.ndarray, offset: tuple[int, int, int]) -> np.ndarray:
    out = np.zeros_like(arr)
    src = [slice(None)] * 3
    dst = [slice(None)] * 3
    for dim, off in enumerate(offset):
        if off > 0:
            src[dim] = slice(0, arr.shape[dim] - off) if off < arr.shape[dim] else slice(0, 0)
            dst[dim] = slice(off, arr.shape[dim]) if off < arr.shape[dim] else slice(0, 0)
        elif off < 0:
            src[dim] = slice(-off, arr.shape[dim]) if -off < arr.shape[dim] else slice(0, 0)
            dst[dim] = slice(0, arr.shape[dim] + off) if -off < arr.shape[dim] else slice(0, 0)
    out[tuple(dst)] = arr[tuple(src)]
    return out


def _label_components(mask: np.ndarray) -> np.ndarray:
    """6-connectivity connected-component labelling (no SciPy dependency)."""
    labels = np.zeros(mask.shape, dtype=np.int32)
    current = 0
    nx, ny, nz = mask.shape
    for start in zip(*np.nonzero(mask)):
        if labels[start]:
            continue
        current += 1
        stack = [start]
        while stack:
            i, j, k = stack.pop()
            if labels[i, j, k] or not mask[i, j, k]:
                continue
            labels[i, j, k] = current
            for di, dj, dk in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                ii, jj, kk = i + di, j + dj, k + dk
                if 0 <= ii < nx and 0 <= jj < ny and 0 <= kk < nz and mask[ii, jj, kk] \
                        and not labels[ii, jj, kk]:
                    stack.append((ii, jj, kk))
    return labels


def define_box(
    receptor: Receptor,
    *,
    mode: str = "ligand_centroid",
    center: Iterable[float] | None = None,
    size: Iterable[float] = (22.0, 22.0, 22.0),
    padding: float = 4.0,
    reference_ligand: str | None = None,
    site_residues: Iterable[str] | None = None,
) -> GridBox:
    """Resolve a grid box for ``receptor`` according to ``mode``."""
    size_list = [float(s) for s in size]
    if len(size_list) != 3:
        raise ValueError("size must have three components")
    size_t = _triple(size_list)

    if mode == "explicit":
        if center is None:
            raise ValueError("mode='explicit' requires a centre")
        c = _triple(center)
        lining = _lining(receptor, np.asarray(c))
        if not lining:
            # A site centre taken from one crystal form, chain or numbering scheme can land
            # tens of angstroms away from the structure actually supplied. Docking there is
            # not wrong-but-approximate, it is empty space: every pose would report zero
            # contacts. Fall back to a derived box and say so loudly rather than produce a
            # table of silent zeroes.
            LOG.warning(
                "%s: the explicit site centre (%.1f, %.1f, %.1f) has no receptor atom within "
                "%.0f A - it does not match this structure. Falling back to a derived box.",
                receptor.name, c[0], c[1], c[2], _LINING_RADIUS,
            )
            fallback = define_box(
                receptor, mode="ligand_centroid", size=size_t, padding=padding,
                reference_ligand=reference_ligand, site_residues=site_residues,
            )
            return GridBox(
                fallback.center, fallback.size, f"{fallback.mode}_fallback",
                f"explicit centre ({c[0]:.1f}, {c[1]:.1f}, {c[2]:.1f}) lies outside this "
                f"structure; {fallback.provenance}",
                pocket_volume_a3=fallback.pocket_volume_a3,
                lining_residues=fallback.lining_residues,
            )
        return GridBox(c, size_t, mode, "user-supplied coordinates", lining_residues=lining)

    if mode == "ligand_centroid":
        candidates = receptor.cocrystal_ligands
        chosen: str | None = None
        if reference_ligand and reference_ligand.upper() in candidates:
            chosen = reference_ligand.upper()
        elif candidates:
            chosen = max(candidates, key=lambda k: len(candidates[k]))
        if chosen is not None:
            lig_coords = _coords(candidates[chosen])
            centre = lig_coords.mean(axis=0)
            extent = lig_coords.max(axis=0) - lig_coords.min(axis=0) + 2 * padding
            resolved = _triple(max(s, e) for s, e in zip(size_t, extent))
            return GridBox(
                _triple(centre), resolved, mode,
                f"centroid of co-crystallised ligand {chosen} (+{padding:g} A padding)",
                lining_residues=_lining(receptor, centre),
            )
        if site_residues:
            wanted = {r.upper() for r in site_residues}
            sel = [a for a in receptor.atoms if a.residue_label.upper() in wanted
                   or f"{a.resname}{a.resseq}".upper() in wanted or a.resname.upper() in wanted]
            if sel:
                centre = _coords(sel).mean(axis=0)
                return GridBox(
                    _triple(centre), size_t, "site_residues",
                    f"centroid of annotated site residues ({len(sel)} atoms)",
                    lining_residues=_lining(receptor, centre),
                )
        LOG.warning("no co-crystal ligand or site residues for %s; using auto_pocket",
                    receptor.name)
        mode = "auto_pocket"

    if mode == "auto_pocket":
        centre, volume, points = detect_pocket(receptor)
        if points.size:
            extent = points.max(axis=0) - points.min(axis=0) + 2 * padding
            resolved = _triple(min(max(s, e), 40.0) for s, e in zip(size_t, extent))
        else:
            resolved = size_t
        return GridBox(
            _triple(centre), resolved, "auto_pocket",
            f"largest detected cavity (LIGSITE-style scan, {volume:.0f} A^3)",
            pocket_volume_a3=volume,
            lining_residues=_lining(receptor, centre),
        )

    raise ValueError(f"unknown box mode: {mode!r}")
