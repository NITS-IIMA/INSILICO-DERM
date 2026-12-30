"""Structure writers that honour the chosen charge mode.

The ligand path in v0.1.0 went RDKit -> SDF -> ``obabel -p 7.4`` -> PDBQT. The last step
re-assigns protonation, so the state chosen upstream never survived to the docking engine.
Meeko was already a declared dependency of the package but was not on that path.

Here the writer is selected by charge mode:

* every mode except ``obabel_ph74`` writes ligands with Meeko, which converts the RDKit
  molecule as given and keeps its formal charges;
* ``obabel_ph74`` reproduces the old behaviour exactly, for comparison against v0.1.0 runs;
* when Meeko is absent, Open Babel is used with ``-h`` rather than ``-p``, which adds
  hydrogens without re-deciding the ionisation, and the degradation is recorded.

Receptors still go through Open Babel with ``-xr``: a protein needs pH-based protonation and
has no user-specified charge state to preserve.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from rdkit import Chem

from insilico_derm.logging_utils import get_logger

LOG = get_logger(__name__)


class StructureWriteError(RuntimeError):
    """Raised when a structure file could not be produced."""


def _run(cmd: list[str], timeout_s: int, cwd: Path) -> subprocess.CompletedProcess[str]:
    LOG.debug("exec: %s", " ".join(cmd))
    try:
        return subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout_s, cwd=str(cwd), check=False
        )
    except subprocess.TimeoutExpired as exc:  # pragma: no cover - depends on binary
        raise StructureWriteError(f"{cmd[0]} timed out after {timeout_s}s") from exc


def meeko_available() -> bool:
    try:
        import meeko  # noqa: F401
    except ImportError:
        return False
    return True


def ligand_pdbqt_meeko(mol: Chem.Mol, dst: Path) -> Path:
    """Write a ligand PDBQT with Meeko, preserving the molecule's formal charges.

    Meeko needs explicit hydrogens and 3D coordinates; both are expected to be present
    already, since the caller embeds the conformer.
    """
    try:
        from meeko import MoleculePreparation
    except ImportError as exc:  # pragma: no cover - guarded by meeko_available
        raise StructureWriteError("meeko is not installed") from exc

    prep = MoleculePreparation()
    try:
        setups = prep.prepare(mol)
    except Exception as exc:  # pragma: no cover - third-party surface
        raise StructureWriteError(f"meeko failed to prepare the ligand: {exc}") from exc

    text: str | None = None
    # Meeko's API changed shape across versions: 0.5 returns setups and writes through
    # PDBQTWriterLegacy, while older builds expose write_pdbqt_string() on the preparation.
    if setups:
        try:
            from meeko import PDBQTWriterLegacy

            setup = setups[0] if isinstance(setups, (list, tuple)) else setups
            written = PDBQTWriterLegacy.write_string(setup)
            text = written[0] if isinstance(written, tuple) else written
        except ImportError:
            text = None
    if text is None and hasattr(prep, "write_pdbqt_string"):
        text = prep.write_pdbqt_string()
    if not text:
        raise StructureWriteError("meeko produced an empty PDBQT")

    dst = Path(dst).resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(text, encoding="utf-8")
    return dst


def ligand_pdbqt_obabel(
    src: Path,
    dst: Path,
    *,
    timeout_s: int,
    reassign_ph: float | None,
) -> Path:
    """Convert a ligand file to PDBQT with Open Babel.

    ``reassign_ph`` of ``None`` uses ``-h`` (add hydrogens, keep the drawn ionisation). A
    float uses ``-p <ph>``, which re-decides the ionisation and is only correct when the
    caller has asked for that explicitly.
    """
    obabel = shutil.which("obabel")
    if obabel is None:
        raise StructureWriteError(
            "Open Babel ('obabel') is required to produce PDBQT inputs. Install openbabel, "
            "install meeko for the preserving path, or supply pre-converted .pdbqt files."
        )
    # Resolve before handing the path over: obabel runs with cwd set to the source directory,
    # so a relative destination would be interpreted beneath it and the write would fail.
    src = Path(src).resolve()
    dst = Path(dst).resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [obabel, str(src), "-O", str(dst)]
    cmd += ["-p", f"{reassign_ph:g}"] if reassign_ph is not None else ["-h"]
    result = _run(cmd, timeout_s, src.parent)
    if not dst.exists() or dst.stat().st_size == 0:
        raise StructureWriteError(
            f"obabel failed to write {dst}: {result.stderr.strip()[:400]}"
        )
    return dst


def receptor_pdbqt(src: Path, dst: Path, *, timeout_s: int, ph: float = 7.4) -> Path:
    """Convert a receptor PDB to PDBQT. Protonation at ``ph`` is correct for a protein."""
    obabel = shutil.which("obabel")
    if obabel is None:
        raise StructureWriteError(
            "Open Babel ('obabel') is required to produce receptor PDBQT inputs."
        )
    src = Path(src).resolve()
    dst = Path(dst).resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    result = _run(
        [obabel, str(src), "-O", str(dst), "-p", f"{ph:g}", "-xr"], timeout_s, src.parent
    )
    if not dst.exists() or dst.stat().st_size == 0:
        raise StructureWriteError(
            f"obabel failed to write {dst}: {result.stderr.strip()[:400]}"
        )
    return dst


def write_ligand_pdbqt(
    mol: Chem.Mol,
    sdf_path: Path,
    dst: Path,
    *,
    charge_mode: str,
    timeout_s: int = 900,
) -> tuple[Path, str]:
    """Write the ligand PDBQT appropriate to ``charge_mode``.

    Returns the path and the writer actually used, so the run records whether the preserving
    path was taken or degraded to Open Babel.
    """
    if charge_mode == "obabel_ph74":
        return (
            ligand_pdbqt_obabel(sdf_path, dst, timeout_s=timeout_s, reassign_ph=7.4),
            "obabel -p 7.4 (protonation re-assigned)",
        )
    if meeko_available():
        try:
            return ligand_pdbqt_meeko(mol, dst), "meeko (input charge state preserved)"
        except StructureWriteError as exc:
            LOG.warning(
                "meeko could not prepare this ligand (%s); falling back to obabel -h, which "
                "adds hydrogens without re-deciding the ionisation", exc
            )
    else:
        LOG.warning(
            "meeko is not installed, so the charge-preserving ligand path is unavailable; "
            "using obabel -h. Install meeko (pip install meeko) for %s mode to be exact.",
            charge_mode,
        )
    return (
        ligand_pdbqt_obabel(sdf_path, dst, timeout_s=timeout_s, reassign_ph=None),
        "obabel -h (hydrogens added, ionisation kept as drawn)",
    )


def pdbqt_formal_charge(path: str | Path) -> float:
    """Sum the partial charges in a PDBQT file.

    Open Babel writes zeros for every atom in its PDBQT output, so a total of exactly 0.0
    across a charged species means the charges were never assigned rather than that the
    molecule is neutral. Callers use this to tell the two cases apart.
    """
    total = 0.0
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.startswith(("ATOM", "HETATM")):
            continue
        fields = line.split()
        if len(fields) < 3:
            continue
        for field in reversed(fields):
            try:
                total += float(field)
            except ValueError:
                continue
            break
    return total


def pdbqt_atom_count(path: str | Path) -> int:
    """Number of ATOM/HETATM records in a PDBQT file."""
    return sum(
        1
        for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
        if line.startswith(("ATOM", "HETATM"))
    )
