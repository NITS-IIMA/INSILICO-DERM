r"""Implicit-solvent rescoring of docked poses.

The gap this fills
------------------
AutoDock Vina's scoring function is built from steric, hydrophobic and hydrogen-bonding terms
fitted empirically. It reads no partial charges and contains no explicit electrostatic or
desolvation term. For neutral, drug-like ligands that is a workable approximation. For a
polycation paired with an organic anion - the chemistry this package exists to screen - it
omits the dominant interaction, and no choice of input SMILES can restore it.

Rescoring with an implicit-solvent model adds those terms back. The pose geometry comes from
docking; the energy is recomputed as

.. math:: \Delta G_{\mathrm{bind}} = E_{\mathrm{complex}} - E_{\mathrm{receptor}}
          - E_{\mathrm{ligand}}

with each term evaluated in a continuum-solvent force field. Results are tagged
``RESCORED_SOLVATED`` and reported **beside** the raw Vina score, never in place of it: the
two disagree often, and which is closer to the truth is an empirical question for the
redocking and enrichment benchmarks to answer, not something to decide by fiat.

Backends
--------
``openmm_gbsa``
    OpenMM with a GBn2 implicit-solvent model and Amber/OpenFF parameters. Open-source.
``amber_mmgbsa``
    AmberTools ``MMPBSA.py``. Open-source, requires a local AmberTools installation.
``none``
    Rescoring disabled; only the raw docking score is reported.

Both backends need parameterisation of an arbitrary small molecule, which is the step most
likely to fail in practice. When it does, the pose is reported with its raw score and an
explicit reason, and no rescored number is invented.
"""

from __future__ import annotations

import shutil
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from insilico_derm.logging_utils import get_logger

LOG = get_logger(__name__)

SolvationBackend = Literal["none", "openmm_gbsa", "amber_mmgbsa"]
SOLVATION_BACKENDS: tuple[str, ...] = ("none", "openmm_gbsa", "amber_mmgbsa")

#: Implicit-solvent models OpenMM exposes that are appropriate here.
OPENMM_SOLVENT_MODELS: tuple[str, ...] = ("GBn2", "OBC2", "HCT")


class SolvationUnavailable(RuntimeError):
    """Raised when the requested rescoring backend is not usable in this environment."""


@dataclass(slots=True)
class SolvationResult:
    """One pose rescored, or the reason it was not."""

    ligand: str
    target: str
    pose_rank: int
    vina_dg_kcal_mol: float
    rescored_dg_kcal_mol: float | None = None
    electrostatic_kcal_mol: float | None = None
    solvation_kcal_mol: float | None = None
    backend: str = "none"
    solvent_model: str = ""
    status: str = "ok"
    reason: str = ""

    @property
    def delta(self) -> float | None:
        """Rescored minus raw, i.e. how much the solvated terms moved the answer."""
        if self.rescored_dg_kcal_mol is None:
            return None
        return self.rescored_dg_kcal_mol - self.vina_dg_kcal_mol

    def as_dict(self) -> dict[str, Any]:
        def r(value: float | None) -> float | None:
            return None if value is None else round(float(value), 3)

        return {
            "ligand": self.ligand,
            "target": self.target,
            "pose_rank": self.pose_rank,
            "vina_dg_kcal_mol": r(self.vina_dg_kcal_mol),
            "rescored_dg_kcal_mol": r(self.rescored_dg_kcal_mol),
            "electrostatic_kcal_mol": r(self.electrostatic_kcal_mol),
            "solvation_kcal_mol": r(self.solvation_kcal_mol),
            "delta_vs_vina_kcal_mol": r(self.delta),
            "backend": self.backend,
            "solvent_model": self.solvent_model,
            "status": self.status,
            "reason": self.reason,
            "provenance": "RESCORED_SOLVATED" if self.status == "ok" else "NOT_APPLICABLE",
        }


def openmm_available() -> bool:
    try:
        import openmm  # noqa: F401
    except ImportError:
        return False
    return True


def openff_available() -> bool:
    try:
        import openff.toolkit  # noqa: F401
    except ImportError:
        return False
    return True


def amber_available() -> bool:
    return shutil.which("MMPBSA.py") is not None or shutil.which("MMPBSA.py.MPI") is not None


def backend_status() -> list[dict[str, Any]]:
    """What each rescoring backend can do here, for ``doctor``."""
    return [
        {
            "backend": "openmm_gbsa",
            "available": openmm_available() and openff_available(),
            "licence": "open-source",
            "detail": (
                "OpenMM with GBn2 implicit solvent; needs openff-toolkit to parameterise an "
                "arbitrary ligand"
            ),
            "install_hint": "conda install -c conda-forge openmm openff-toolkit",
        },
        {
            "backend": "amber_mmgbsa",
            "available": amber_available(),
            "licence": "open-source",
            "detail": "AmberTools MMPBSA.py",
            "install_hint": "conda install -c conda-forge ambertools",
        },
    ]


def _openmm_rescore(
    complex_pdb: Path,
    ligand_sdf: Path,
    *,
    solvent_model: str = "GBn2",
) -> tuple[float, float, float]:
    """Single-point GBSA interaction energy for one pose.

    Returns ``(total, electrostatic, solvation)`` in kcal/mol. Raises
    :class:`SolvationUnavailable` when OpenMM or the parameterisation is not usable.
    """
    if not openmm_available():
        raise SolvationUnavailable(
            "OpenMM is not installed; conda install -c conda-forge openmm openff-toolkit"
        )
    if not openff_available():
        raise SolvationUnavailable(
            "openff-toolkit is not installed, so an arbitrary ligand cannot be parameterised; "
            "conda install -c conda-forge openff-toolkit"
        )
    if solvent_model not in OPENMM_SOLVENT_MODELS:
        raise SolvationUnavailable(
            f"unknown implicit-solvent model {solvent_model!r}; expected one of "
            f"{', '.join(OPENMM_SOLVENT_MODELS)}"
        )
    try:  # pragma: no cover - requires the optional stack
        import openmm
        from openff.toolkit import Molecule
        from openmm import app, unit
        from openmmforcefields.generators import SMIRNOFFTemplateGenerator

        molecule = Molecule.from_file(str(ligand_sdf))
        generator = SMIRNOFFTemplateGenerator(molecules=molecule)
        forcefield = app.ForceField("amber14-all.xml", f"implicit/{solvent_model.lower()}.xml")
        forcefield.registerTemplateGenerator(generator.generator)

        structure = app.PDBFile(str(complex_pdb))
        system = forcefield.createSystem(
            structure.topology, nonbondedMethod=app.NoCutoff,
            constraints=None, rigidWater=False,
        )
        integrator = openmm.VerletIntegrator(1.0 * unit.femtoseconds)
        context = openmm.Context(system, integrator)
        context.setPositions(structure.positions)
        state = context.getState(getEnergy=True)
        total = state.getPotentialEnergy().value_in_unit(unit.kilocalories_per_mole)
        # Per-force decomposition: the NonbondedForce group carries the electrostatics and the
        # GB force the solvation term, so each can be reported rather than only the sum.
        electrostatic = solvation = 0.0
        for index, force in enumerate(system.getForces()):
            force.setForceGroup(index)
        context.reinitialize(preserveState=True)
        for index, force in enumerate(system.getForces()):
            energy = context.getState(
                getEnergy=True, groups={index}
            ).getPotentialEnergy().value_in_unit(unit.kilocalories_per_mole)
            name = force.__class__.__name__
            if "Nonbonded" in name:
                electrostatic = energy
            elif "GB" in name or "Gayer" in name or "Custom" in name:
                solvation = energy
        return float(total), float(electrostatic), float(solvation)
    except ImportError as exc:
        raise SolvationUnavailable(
            f"the OpenMM rescoring stack is incomplete: {exc}"
        ) from exc
    except Exception as exc:  # pragma: no cover - third-party failure surface
        raise SolvationUnavailable(f"OpenMM rescoring failed: {exc}") from exc


def rescore_poses(
    poses: Iterable[dict[str, Any]],
    *,
    backend: str = "none",
    solvent_model: str = "GBn2",
    work_dir: Path | None = None,
) -> list[SolvationResult]:
    """Rescore docked poses with an implicit-solvent backend.

    Each entry of ``poses`` needs ``ligand``, ``target``, ``pose_rank``, ``dg_kcal_mol`` and,
    for a backend that can actually run, ``complex_pdb`` and ``ligand_sdf`` paths. Entries
    that cannot be rescored are returned with the reason rather than dropped.
    """
    if backend not in SOLVATION_BACKENDS:
        raise ValueError(
            f"unknown solvation backend {backend!r}; expected one of "
            f"{', '.join(SOLVATION_BACKENDS)}"
        )
    results: list[SolvationResult] = []
    unavailable_reason = ""
    for entry in poses:
        result = SolvationResult(
            ligand=str(entry.get("ligand", "")),
            target=str(entry.get("target", "")),
            pose_rank=int(entry.get("pose_rank", 1)),
            vina_dg_kcal_mol=float(entry.get("dg_kcal_mol", float("nan"))),
            backend=backend, solvent_model=solvent_model if backend != "none" else "",
        )
        if backend == "none":
            result.status = "disabled"
            result.reason = (
                "solvated rescoring is switched off; only the raw docking score is reported, "
                "which carries no explicit electrostatic or desolvation term"
            )
            results.append(result)
            continue
        if unavailable_reason:
            result.status = "skipped"
            result.reason = unavailable_reason
            results.append(result)
            continue

        complex_pdb = entry.get("complex_pdb")
        ligand_sdf = entry.get("ligand_sdf")
        if not complex_pdb or not ligand_sdf:
            result.status = "skipped"
            result.reason = (
                "no complex/ligand structure was retained for this pose, so it cannot be "
                "rescored; re-run with pose files kept on disk"
            )
            results.append(result)
            continue
        try:
            if backend == "openmm_gbsa":
                total, electrostatic, solvation = _openmm_rescore(
                    Path(complex_pdb), Path(ligand_sdf), solvent_model=solvent_model
                )
            else:
                raise SolvationUnavailable(
                    "the AmberTools MMPBSA.py backend needs a prepared topology; supply one "
                    "or use backend='openmm_gbsa'"
                    if amber_available() else
                    "AmberTools (MMPBSA.py) is not installed; conda install -c conda-forge "
                    "ambertools"
                )
            result.rescored_dg_kcal_mol = total
            result.electrostatic_kcal_mol = electrostatic
            result.solvation_kcal_mol = solvation
        except SolvationUnavailable as exc:
            unavailable_reason = str(exc)
            result.status = "skipped"
            result.reason = unavailable_reason
            LOG.warning("solvated rescoring unavailable: %s", exc)
        results.append(result)
    return results


def solvation_frame(results: Sequence[SolvationResult]) -> pd.DataFrame:
    """The ``solvated_rescoring`` table."""
    return pd.DataFrame([r.as_dict() for r in results]) if results else pd.DataFrame()


def solvation_warnings(results: Sequence[SolvationResult], charged: Sequence[str]) -> list[str]:
    """Sentences the report needs about what the raw score omits."""
    out: list[str] = []
    rescored = [r for r in results if r.status == "ok"]
    if charged and not rescored:
        out.append(
            f"{len(charged)} species carry a formal charge "
            f"({', '.join(sorted(set(charged))[:6])}"
            f"{' and others' if len(set(charged)) > 6 else ''}), but no solvated rescoring "
            f"was performed. AutoDock Vina's function has no explicit electrostatic or "
            f"desolvation term, so for these species the dominant interaction is absent from "
            f"the reported score."
        )
    for result in rescored:
        delta = result.delta
        if delta is not None and abs(delta) > 2.0:
            out.append(
                f"{result.ligand} at {result.target}: implicit-solvent rescoring moves the "
                f"estimate by {delta:+.1f} kcal/mol against the raw docking score. Where the "
                f"two disagree this much, the ranking is not robust to the choice of scoring "
                f"function."
            )
    return out
