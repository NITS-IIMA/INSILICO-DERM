"""CLI adapters for AutoDock Vina, smina and GNINA.

Licence / availability notes (see also README "External tools"):
  * AutoDock Vina - Apache-2.0, free for academic and commercial use.
  * smina         - GPL-2.0 fork of Vina with custom scoring-function support.
  * GNINA         - Apache-2.0, adds CNN rescoring; a CUDA GPU is recommended.
  * Open Babel    - GPL-2.0, used here only to convert PDB/SDF to PDBQT.
  * Commercial suites (Glide, GOLD, MOE, ICM, CDOCKER) are deliberately NOT wrapped:
    their licences forbid redistribution of wrappers that embed their interfaces, and
    they require a site licence. Use their own CLIs and import the scores with
    ``insilico_derm.admet.importers.load_external_table`` style adapters.

None of these binaries are bundled. The runner falls back to the mock engine only when
explicitly configured to do so; otherwise a missing binary raises ``DockingError``.
"""

from __future__ import annotations

import shutil
import subprocess
import time
from pathlib import Path

from rdkit import Chem

from insilico_derm.chem.io import Ligand
from insilico_derm.chem.pocket import GridBox
from insilico_derm.chem.receptor import Receptor
from insilico_derm.docking.base import (
    DockingEngine,
    DockingError,
    DockingResult,
    poses_from_pdbqt,
    poses_from_sdf,
)
from insilico_derm.logging_utils import get_logger

LOG = get_logger(__name__)


def _run(cmd: list[str], timeout_s: int, cwd: Path) -> subprocess.CompletedProcess[str]:
    LOG.debug("exec: %s", " ".join(cmd))
    try:
        return subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout_s, cwd=str(cwd), check=False
        )
    except subprocess.TimeoutExpired as exc:  # pragma: no cover - depends on binary
        raise DockingError(f"{cmd[0]} timed out after {timeout_s}s") from exc


def _obabel_to_pdbqt(
    src: Path,
    dst: Path,
    *,
    receptor: bool,
    timeout_s: int,
    reassign_ph: float | None = 7.4,
) -> Path:
    """Convert a PDB/SDF file to PDBQT using Open Babel.

    ``reassign_ph`` is the pH at which Open Babel re-assigns protonation. Passing ``None``
    adds hydrogens without touching the ionisation state the input already carries, which is
    what a deliberately charged species needs: ``-p 7.4`` overrides the input, so an acid and
    its conjugate base come out byte-identical and the pairing being tested is destroyed.
    """
    obabel = shutil.which("obabel")
    if obabel is None:
        raise DockingError(
            "Open Babel ('obabel') is required to produce PDBQT inputs for Vina/smina. "
            "Install openbabel, or supply pre-converted .pdbqt files."
        )
    # Both paths are resolved before the call. obabel runs with cwd=src.parent, so a relative
    # --out would be written beneath the ligand's own directory and the conversion fails with
    # "Cannot write to".
    src = Path(src).resolve()
    dst = Path(dst).resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [obabel, str(src), "-O", str(dst)]
    cmd += ["-p", f"{reassign_ph}"] if reassign_ph is not None else ["-h"]
    if receptor:
        cmd += ["-xr"]
    result = _run(cmd, timeout_s, src.parent)
    if not dst.exists() or dst.stat().st_size == 0:
        raise DockingError(f"obabel failed to write {dst}: {result.stderr.strip()[:400]}")
    return dst


class _VinaFamilyEngine(DockingEngine):
    """Shared implementation for Vina-compatible command-line engines."""

    output_format = "pdbqt"

    @property
    def charge_mode(self) -> str:
        """How the ionisation state of the docked ligand is assigned.

        Anything other than ``obabel_ph74`` keeps the input structure's own charge state, so
        a paired acid / conjugate base reaches Vina as two distinct inputs.
        """
        return str(self.options.get("charge_mode", "obabel_ph74"))

    @property
    def ligand_writer(self) -> str:
        return str(self.options.get("ligand_writer", "auto"))

    @property
    def keep_pose_files(self) -> bool:
        """Retain complex/ligand structures so poses can be rescored afterwards."""
        return bool(self.options.get("keep_pose_files", False))

    def version(self) -> str:
        try:
            result = _run([self.resolve_binary(), "--version"], 60, Path.cwd())
        except DockingError:
            return "unavailable"
        return (result.stdout or result.stderr).strip().splitlines()[0][:120] or "unknown"

    def _build_command(
        self, binary: str, receptor_file: Path, ligand_file: Path, out_file: Path,
        box: GridBox, *, seed: int, num_modes: int, exhaustiveness: int,
        energy_range: float, cpu: int,
    ) -> list[str]:
        return [
            binary,
            "--receptor", str(receptor_file),
            "--ligand", str(ligand_file),
            "--out", str(out_file),
            "--center_x", f"{box.center[0]:.3f}",
            "--center_y", f"{box.center[1]:.3f}",
            "--center_z", f"{box.center[2]:.3f}",
            "--size_x", f"{box.size[0]:.3f}",
            "--size_y", f"{box.size[1]:.3f}",
            "--size_z", f"{box.size[2]:.3f}",
            "--seed", str(seed),
            "--num_modes", str(num_modes),
            "--exhaustiveness", str(exhaustiveness),
            "--energy_range", f"{energy_range:.2f}",
            "--cpu", str(cpu),
        ]

    def _prepare_inputs(
        self, ligand: Ligand, receptor: Receptor, work_dir: Path, seed: int, timeout_s: int
    ) -> tuple[Path, Path]:
        receptor_pdb = work_dir / f"{receptor.name}.pdb"
        receptor.write_pdb(receptor_pdb)
        ligand_sdf = work_dir / f"{ligand.name}.sdf"
        writer = Chem.SDWriter(str(ligand_sdf))
        try:
            writer.write(ligand.with_3d(seed=seed % (2**31 - 1)))
        finally:
            writer.close()
        if self.output_format == "pdbqt":
            receptor_pdbqt = _obabel_to_pdbqt(
                receptor_pdb, work_dir / f"{receptor.name}.pdbqt",
                receptor=True, timeout_s=timeout_s,
            )
            return receptor_pdbqt, self._ligand_pdbqt(ligand, ligand_sdf, work_dir, timeout_s)
        return receptor_pdb, ligand_sdf

    def _ligand_pdbqt(
        self, ligand: Ligand, ligand_sdf: Path, work_dir: Path, timeout_s: int
    ) -> Path:
        """Write the ligand's docking input under the configured charge mode."""
        dst = work_dir / f"{ligand.name}.pdbqt"
        if self.charge_mode == "obabel_ph74":
            return _obabel_to_pdbqt(
                ligand_sdf, dst, receptor=False, timeout_s=timeout_s, reassign_ph=7.4
            )
        from ..prep_ion.writers import StructureWriteError, write_ligand_pdbqt

        try:
            path, writer_used = write_ligand_pdbqt(
                ligand.mol, ligand_sdf, dst,
                charge_mode=self.charge_mode, timeout_s=timeout_s,
            )
        except StructureWriteError as exc:
            raise DockingError(
                f"could not write a charge-preserving PDBQT for {ligand.name}: {exc}"
            ) from exc
        LOG.debug(
            "%s: PDBQT written by %s under charge mode %s",
            ligand.name, writer_used, self.charge_mode,
        )
        return path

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
        binary = self.resolve_binary()
        work_dir = Path(work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()

        receptor_file, ligand_file = self._prepare_inputs(
            ligand, receptor, work_dir, seed, timeout_s
        )
        suffix = ".pdbqt" if self.output_format == "pdbqt" else ".sdf"
        out_file = work_dir / f"{ligand.name}__{receptor.name}_out{suffix}"
        cmd = self._build_command(
            binary, receptor_file, ligand_file, out_file, box,
            seed=seed, num_modes=num_modes, exhaustiveness=exhaustiveness,
            energy_range=energy_range, cpu=cpu,
        )
        result = _run(cmd, timeout_s, work_dir)
        if result.returncode != 0 or not out_file.exists():
            raise DockingError(
                f"{self.name} failed for {ligand.name}/{receptor.name} "
                f"(exit {result.returncode}): {(result.stderr or result.stdout).strip()[:500]}"
            )
        text = out_file.read_text(encoding="utf-8", errors="replace")
        poses = (
            poses_from_pdbqt(text) if self.output_format == "pdbqt" else poses_from_sdf(text)
        )
        if not poses:
            raise DockingError(f"{self.name} produced no parseable poses in {out_file}")
        return DockingResult(
            ligand=ligand.name,
            receptor=receptor.name,
            engine=self.name,
            poses=poses,
            box=box,
            runtime_s=time.perf_counter() - started,
            engine_version=self.version(),
            log=result.stdout[-4000:],
            provenance="DOCKED",
            receptor_pdb=work_dir / f"{receptor.name}.pdb",
            receptor_pdbqt=(
                receptor_file if self.output_format == "pdbqt" else None
            ),
            poses_file=out_file,
        )


class VinaEngine(_VinaFamilyEngine):
    """AutoDock Vina 1.2+ (Apache-2.0)."""

    name = "vina"
    binary_name = "vina"
    output_format = "pdbqt"


class SminaEngine(_VinaFamilyEngine):
    """smina (GPL-2.0): Vina fork with flexible scoring functions and SDF I/O."""

    name = "smina"
    binary_name = "smina"
    output_format = "sdf"

    def _build_command(self, binary: str, receptor_file: Path, ligand_file: Path,
                       out_file: Path, box: GridBox, *, seed: int, num_modes: int,
                       exhaustiveness: int, energy_range: float, cpu: int) -> list[str]:
        cmd = super()._build_command(
            binary, receptor_file, ligand_file, out_file, box, seed=seed,
            num_modes=num_modes, exhaustiveness=exhaustiveness,
            energy_range=energy_range, cpu=cpu,
        )
        scoring = self.options.get("scoring")
        if scoring:
            cmd += ["--scoring", str(scoring)]
        return cmd


class GninaEngine(_VinaFamilyEngine):
    """GNINA (Apache-2.0): Vina search plus CNN pose scoring. GPU strongly recommended."""

    name = "gnina"
    binary_name = "gnina"
    output_format = "sdf"

    def _build_command(self, binary: str, receptor_file: Path, ligand_file: Path,
                       out_file: Path, box: GridBox, *, seed: int, num_modes: int,
                       exhaustiveness: int, energy_range: float, cpu: int) -> list[str]:
        cmd = super()._build_command(
            binary, receptor_file, ligand_file, out_file, box, seed=seed,
            num_modes=num_modes, exhaustiveness=exhaustiveness,
            energy_range=energy_range, cpu=cpu,
        )
        cmd += ["--cnn_scoring", str(self.options.get("cnn_scoring", "rescore"))]
        if not self.options.get("gpu", False):
            cmd += ["--no_gpu"]
        return cmd
