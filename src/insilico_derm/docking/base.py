"""Engine-agnostic docking interfaces.

Every adapter returns the same ``DockingResult``, so the runner, the rescoring module and
the reporting layer never need to know which engine produced a pose.
"""

from __future__ import annotations

import os
import re
import shutil
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from insilico_derm.chem.io import Ligand
from insilico_derm.chem.pocket import GridBox
from insilico_derm.chem.receptor import Receptor


class DockingError(RuntimeError):
    """Raised when an external docking engine fails or is unavailable."""


@dataclass(slots=True)
class Pose:
    """A single docked pose."""

    rank: int
    score: float                       # engine score, kcal/mol for Vina-family engines
    coordinates: np.ndarray            # (n_atoms, 3)
    elements: list[str]
    rmsd_lb: float | None = None
    rmsd_ub: float | None = None
    extra: dict[str, float] = field(default_factory=dict)

    @property
    def centroid(self) -> np.ndarray:
        return self.coordinates.mean(axis=0)


@dataclass(slots=True)
class DockingResult:
    """The complete outcome of docking one ligand into one receptor."""

    ligand: str
    receptor: str
    engine: str
    poses: list[Pose]
    box: GridBox
    runtime_s: float
    engine_version: str = "unknown"
    log: str = ""
    provenance: str = "DOCKED"
    warnings: list[str] = field(default_factory=list)
    #: Files the engine wrote, kept so a second stage can re-read the pose it scored. Without
    #: these, every rescoring stage reports "no pose on disk" however correct its physics is,
    #: which is what happened before they were recorded.
    receptor_pdb: Path | None = None
    receptor_pdbqt: Path | None = None
    poses_file: Path | None = None

    @property
    def best(self) -> Pose:
        if not self.poses:
            raise DockingError(f"no poses for {self.ligand} / {self.receptor}")
        return min(self.poses, key=lambda p: p.score)

    @property
    def best_score(self) -> float:
        return self.best.score

    def as_dict(self) -> dict[str, Any]:
        return {
            "ligand": self.ligand,
            "target": self.receptor,
            "engine": self.engine,
            "engine_version": self.engine_version,
            "n_poses": len(self.poses),
            "dg_kcal_mol": round(self.best_score, 4),
            "score_mean_kcal_mol": round(float(np.mean([p.score for p in self.poses])), 4),
            "score_spread_kcal_mol": round(
                float(max(p.score for p in self.poses) - min(p.score for p in self.poses)), 4
            ),
            "runtime_s": round(self.runtime_s, 3),
            "provenance": self.provenance,
            **self.box.as_dict(),
        }


class DockingEngine(ABC):
    """Adapter interface implemented by every docking back end."""

    name: str = "abstract"
    binary_name: str | None = None

    def __init__(self, binary: str | None = None, **options: Any) -> None:
        self.binary = binary or self.binary_name
        self.options = options

    def resolve_binary(self) -> str:
        """Return the executable path, raising a clear error when it is absent."""
        if self.binary is None:
            raise DockingError(f"{self.name} has no binary configured")
        resolved = shutil.which(self.binary) or (
            str(Path(self.binary)) if Path(self.binary).exists() else None
        )
        if resolved is None:
            # Binaries installed by `insilico-derm install-deps` live in a private directory
            # that the user may not have added to PATH, so look there before giving up.
            from ..deps import DEFAULT_BIN_DIR

            candidate = DEFAULT_BIN_DIR / Path(self.binary).name
            if candidate.exists() and os.access(candidate, os.X_OK):
                resolved = str(candidate)
        if resolved is None:
            raise DockingError(
                f"{self.name} binary {self.binary!r} not found on PATH. Run "
                f"'insilico-derm install-deps' to install it, or 'insilico-derm doctor' to see "
                f"what is missing; otherwise set docking.binary in the config, or run with "
                f"docking.engine='mock'."
            )
        return resolved

    def available(self) -> bool:
        try:
            self.resolve_binary()
        except DockingError:
            return False
        return True

    @abstractmethod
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
        """Dock one ligand into one receptor and return every retained pose."""

    def version(self) -> str:
        return "unknown"


#: AutoDock atom types are not element symbols. A PDBQT file written by Vina or Meeko types an
#: aromatic carbon "A", an acceptor oxygen "OA", a donor-capable nitrogen "NA" and a polar
#: hydrogen "HD". Passing those strings on as elements makes every oxygen in a real docked pose
#: invisible to hydrogen-bond detection and every aromatic carbon invisible to hydrophobic
#: contact detection, because neither matches "O" or "C". They are normalised here, at the only
#: place PDBQT is parsed, so the rest of the package only ever sees real element symbols.
_AUTODOCK_TYPE_TO_ELEMENT = {
    "A": "C",    # aromatic carbon
    "C": "C",
    "NA": "N",   # nitrogen acceptor - not sodium, in a PDBQT context
    "NS": "N",
    "N": "N",
    "OA": "O",   # oxygen acceptor
    "OS": "O",
    "O": "O",
    "SA": "S",
    "S": "S",
    "HD": "H",   # polar hydrogen, donor
    "HS": "H",
    "H": "H",
    "G0": "C",   # macrocycle ring-closure glue atoms carry no chemistry of their own
    "G1": "C",
    "G2": "C",
    "G3": "C",
    "CG0": "C",
    "CG1": "C",
    "CG2": "C",
    "CG3": "C",
}


def autodock_type_to_element(raw: str) -> str:
    """Map an AutoDock atom type to an element symbol, leaving real symbols untouched."""
    token = raw.strip().upper()
    return _AUTODOCK_TYPE_TO_ELEMENT.get(token, token)


def poses_from_pdbqt(text: str) -> list[Pose]:
    """Parse Vina/Smina multi-model PDBQT output into poses."""
    poses: list[Pose] = []
    coords: list[list[float]] = []
    elements: list[str] = []
    score: float | None = None
    rmsd_lb: float | None = None
    rmsd_ub: float | None = None
    rank = 0
    for line in text.splitlines():
        if line.startswith("MODEL"):
            coords, elements, score, rmsd_lb, rmsd_ub = [], [], None, None, None
        elif line.startswith("REMARK") and "VINA RESULT" in line:
            parts = line.split()
            try:
                score = float(parts[3])
                rmsd_lb = float(parts[4])
                rmsd_ub = float(parts[5])
            except (IndexError, ValueError):
                pass
        elif line.startswith("REMARK minimizedAffinity"):
            try:
                score = float(line.split()[-1])
            except ValueError:
                pass
        elif line.startswith(("ATOM", "HETATM")):
            try:
                coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
                elements.append(
                    autodock_type_to_element(
                        line[77:79].strip() or line[12:16].strip()[:1]
                    )
                )
            except (ValueError, IndexError):
                continue
        elif line.startswith("ENDMDL") and coords and score is not None:
            rank += 1
            poses.append(
                Pose(
                    rank=rank,
                    score=score,
                    coordinates=np.asarray(coords, dtype=float),
                    elements=list(elements),
                    rmsd_lb=rmsd_lb,
                    rmsd_ub=rmsd_ub,
                )
            )
    return poses


def poses_from_sdf(text: str, score_tags: Sequence[str] = ("minimizedAffinity", "CNNaffinity")) -> list[Pose]:
    """Parse an SDF produced by smina/gnina, reading the score from a property tag."""
    poses: list[Pose] = []
    for rank, block in enumerate(text.split("$$$$"), start=1):
        block = block.strip("\n")
        if not block.strip():
            continue
        lines = block.splitlines()
        if len(lines) < 4:
            continue
        try:
            counts = lines[3]
            n_atoms = int(counts[0:3])
        except (ValueError, IndexError):
            continue
        coords: list[list[float]] = []
        elements: list[str] = []
        for line in lines[4: 4 + n_atoms]:
            try:
                coords.append([float(line[0:10]), float(line[10:20]), float(line[20:30])])
                elements.append(line[31:34].strip().upper())
            except (ValueError, IndexError):
                break
        extra: dict[str, float] = {}
        score: float | None = None
        for i, line in enumerate(lines):
            if line.startswith("> <"):
                # SDF data headers look like `> <minimizedAffinity>`; take what is inside <>.
                match = re.match(r">\s*<([^>]*)>", line)
                if match is None:
                    continue
                tag = match.group(1).strip()
                if i + 1 < len(lines):
                    try:
                        value = float(lines[i + 1].strip())
                    except ValueError:
                        continue
                    extra[tag] = value
                    if score is None and tag in score_tags:
                        score = value
        if coords and score is not None:
            poses.append(
                Pose(rank, score, np.asarray(coords, dtype=float), elements, extra=extra)
            )
    return poses
