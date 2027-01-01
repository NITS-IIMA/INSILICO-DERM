"""Turning a docking engine's output into the per-pose files that Stage 2 needs.

Why this module exists
----------------------
Every Stage 2 method - an orthogonal Vina-family scoring function, a CNN rescorer, an
implicit-solvent interaction energy, a pose-plausibility check - needs one pose on disk, by
itself, in a format that carries enough chemistry to be re-read. A docking run produces a
single multi-model PDBQT instead, and v0.2.0 recorded none of the files it wrote at all, so
the rescoring stage could not have run even with correct physics behind it.

Two conversions, and the reason they are not the same
-----------------------------------------------------
Splitting the multi-model PDBQT into one file per pose is lossless and needs nothing but the
text. Recovering an RDKit molecule from one of those files is not: Meeko merges non-polar
hydrogens when it writes a docking input, so a 20-atom aspirin reaches the engine as 13 atom
records. Transplanting pose coordinates onto the prepared molecule by index would therefore
put a hydrogen's coordinate on a carbon, silently, for every ligand with a methyl group.

Meeko embeds the molecule's SMILES and its hydrogen mapping in the PDBQT it writes, and
``RDKitMolCreate.from_pdbqt_mol`` uses them to rebuild the full molecule with its hydrogens
and formal charges in the docked geometry. That is the only conversion used here. A PDBQT
written by anything else - Open Babel, for instance - carries no such record, so the export is
refused with that as the reason rather than approximated.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from insilico_derm.logging_utils import get_logger

LOG = get_logger(__name__)


class PoseExportError(RuntimeError):
    """Raised when a pose cannot be written in the requested form."""


@dataclass(slots=True)
class PoseFiles:
    """The files retained for one docked pose."""

    ligand: str
    target: str
    pose_rank: int
    pose_pdbqt: Path
    pose_sdf: Path | None = None
    sdf_unavailable_reason: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "ligand": self.ligand,
            "target": self.target,
            "pose_rank": self.pose_rank,
            "pose_pdbqt": str(self.pose_pdbqt),
            "pose_sdf": str(self.pose_sdf) if self.pose_sdf else "",
            "sdf_unavailable_reason": self.sdf_unavailable_reason,
        }


def split_pose_pdbqt(
    source: str | Path,
    dest_dir: str | Path,
    *,
    basename: str,
    max_poses: int | None = None,
) -> list[Path]:
    """Split a multi-model docking output into one PDBQT per pose.

    ``MODEL``/``ENDMDL`` records delimit the poses. A file with no ``MODEL`` record holds a
    single pose and is copied through, which is what a ``--score_only`` or ``--local_only`` run
    produces.

    Returns the per-pose paths in the order the engine wrote them, which for the Vina family is
    best score first.
    """
    source = Path(source)
    dest_dir = Path(dest_dir)
    try:
        text = source.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        raise PoseExportError(f"could not read the docking output {source}: {exc}") from exc
    if not text.strip():
        raise PoseExportError(f"the docking output {source} is empty")

    dest_dir.mkdir(parents=True, exist_ok=True)
    models: list[list[str]] = []
    current: list[str] | None = None
    for line in text.splitlines():
        if line.startswith("MODEL"):
            current = []
            continue
        if line.startswith("ENDMDL"):
            if current is not None:
                models.append(current)
            current = None
            continue
        if current is not None:
            current.append(line)
    if not models:
        models = [text.splitlines()]

    written: list[Path] = []
    for index, model in enumerate(models, start=1):
        if max_poses is not None and index > max_poses:
            break
        if not any(line.startswith(("ATOM", "HETATM")) for line in model):
            LOG.debug("%s: model %d carries no atom record and was skipped", source.name, index)
            continue
        path = dest_dir / f"{basename}_pose{index}.pdbqt"
        path.write_text("\n".join(model).rstrip("\n") + "\n", encoding="utf-8")
        written.append(path)
    if not written:
        raise PoseExportError(f"no model in {source} carried an atom record")
    return written


def pose_pdbqt_to_sdf(pose_pdbqt: str | Path, dst: str | Path) -> Path:
    """Write one docked pose as an SDF, with bond orders and hydrogens restored.

    Raises :class:`PoseExportError` when Meeko is absent, or when the PDBQT was not written by
    Meeko and so carries no record of the molecule it came from. Both are refusals, not
    fallbacks: an SDF guessed from PDBQT atom types would be read downstream as though its bond
    orders were known.
    """
    pose_pdbqt = Path(pose_pdbqt)
    dst = Path(dst)
    try:
        from meeko import PDBQTMolecule, RDKitMolCreate
    except ImportError as exc:
        raise PoseExportError(
            "meeko is required to recover a molecule from a docked PDBQT; pip install "
            "'meeko>=0.6,<0.10'"
        ) from exc
    from rdkit import Chem

    try:
        pdbqt_molecule = PDBQTMolecule.from_file(str(pose_pdbqt), skip_typing=True)
        molecules = RDKitMolCreate.from_pdbqt_mol(pdbqt_molecule)
    except Exception as exc:  # pragma: no cover - third-party failure surface
        raise PoseExportError(
            f"meeko could not rebuild a molecule from {pose_pdbqt.name}: {exc}. A PDBQT not "
            f"written by meeko carries no SMILES record, so the bond orders cannot be "
            f"recovered and are not guessed"
        ) from exc

    molecule = next((m for m in molecules if m is not None), None)
    if molecule is None:
        raise PoseExportError(
            f"meeko returned no molecule for {pose_pdbqt.name}; the PDBQT most likely came "
            f"from a writer that does not record the input SMILES"
        )
    if molecule.GetNumConformers() == 0:
        raise PoseExportError(f"the molecule rebuilt from {pose_pdbqt.name} carries no geometry")

    dst.parent.mkdir(parents=True, exist_ok=True)
    writer = Chem.SDWriter(str(dst))
    try:
        writer.write(molecule)
    finally:
        writer.close()
    if not dst.exists() or dst.stat().st_size == 0:
        raise PoseExportError(f"writing {dst} produced an empty file")
    return dst


def retain_poses(
    source: str | Path,
    dest_dir: str | Path,
    *,
    ligand: str,
    target: str,
    max_poses: int | None = None,
    write_sdf: bool = True,
) -> list[PoseFiles]:
    """Split a docking output and, where possible, also write each pose as an SDF.

    A pose whose SDF cannot be written keeps its PDBQT and carries the reason, because the
    Vina-family and CNN rescorers need only the PDBQT; losing the SDF narrows what Stage 2 can
    do for that pose rather than removing the pose.
    """
    basename = f"{ligand}__{target}".replace("/", "_").replace(" ", "_")
    pose_paths = split_pose_pdbqt(source, dest_dir, basename=basename, max_poses=max_poses)
    retained: list[PoseFiles] = []
    for rank, pose_path in enumerate(pose_paths, start=1):
        entry = PoseFiles(ligand=ligand, target=target, pose_rank=rank, pose_pdbqt=pose_path)
        if write_sdf:
            try:
                entry.pose_sdf = pose_pdbqt_to_sdf(
                    pose_path, pose_path.with_suffix(".sdf")
                )
            except PoseExportError as exc:
                entry.sdf_unavailable_reason = str(exc)
                LOG.info("%s pose %d: no SDF written (%s)", basename, rank, exc)
        retained.append(entry)
    return retained
