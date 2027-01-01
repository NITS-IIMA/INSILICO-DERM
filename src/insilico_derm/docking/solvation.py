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
    OpenMM with an Amber implicit-solvent model and OpenFF ligand parameters. Open-source.
``none``
    Rescoring disabled; only the raw docking score is reported.

An ``amber_mmgbsa`` backend was declared here previously and raised on every call, because
AmberTools' ``MMPBSA.py`` needs prepared topologies this package does not build. A backend that
can never answer is worse than an absent one - it appears in ``doctor`` as a choice and spends a
run's time arriving at a skip - so it has been removed rather than left in place.

The backend needs parameterisation of an arbitrary small molecule, which is the step most
likely to fail in practice. When it does, the pose is reported with its raw score and an
explicit reason, and no rescored number is invented.

What is reported
----------------
Three numbers, not one. ``rescored_dg_kcal_mol`` is the interaction energy; ``nonbonded`` and
``solvation`` are the terms it decomposes into. ``nonbonded`` is Lennard-Jones together with
Coulomb, which is what OpenMM's ``NonbondedForce`` computes - it is deliberately not called an
electrostatic term, because it is not one. ``valence_residual`` is the bonded contribution that
must cancel in the three-point difference, carried through as a self-check rather than dropped:
a value that is not zero means the three topologies did not describe the same atoms.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from insilico_derm.logging_utils import get_logger

LOG = get_logger(__name__)

SolvationBackend = Literal["none", "openmm_gbsa"]
SOLVATION_BACKENDS: tuple[str, ...] = ("none", "openmm_gbsa")

#: Implicit-solvent models OpenMM ships as Amber ``implicit/*.xml`` force-field files. OBC2 is
#: the default: it is the model the Amber implicit-solvent parameters were fitted alongside and
#: the one most widely reported for MM-GBSA rescoring.
OPENMM_SOLVENT_MODELS: tuple[str, ...] = ("obc1", "obc2", "hct", "gbn", "gbn2")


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
    nonbonded_kcal_mol: float | None = None
    solvation_kcal_mol: float | None = None
    valence_residual_kcal_mol: float | None = None
    minimised: bool = False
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
            "nonbonded_kcal_mol": r(self.nonbonded_kcal_mol),
            "solvation_kcal_mol": r(self.solvation_kcal_mol),
            "valence_residual_kcal_mol": r(self.valence_residual_kcal_mol),
            "pose_minimised": self.minimised,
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


def backend_status() -> list[dict[str, Any]]:
    """What each rescoring backend can do here, for ``doctor``."""
    return [
        {
            "backend": "openmm_gbsa",
            "available": openmm_available() and openff_available(),
            "licence": "open-source",
            "detail": (
                "OpenMM with an Amber implicit-solvent model, scored as a three-point "
                "interaction energy"
                + (
                    "; a SMIRNOFF template generator is present, so an arbitrary ligand can "
                    "be typed"
                    if smirnoff_generator_available()
                    else "; no SMIRNOFF template generator (openmmforcefields) is installed, "
                    "so only a ligand the Amber force field already types will parameterise"
                )
            ),
            "install_hint": (
                "pip install 'insilico-derm[solvation]' (Python 3.12+); for an arbitrary "
                "ligand also: conda install -c conda-forge openmmforcefields"
            ),
        },
    ]


def smirnoff_generator_available() -> bool:
    """True when a SMIRNOFF residue-template generator can be built here.

    ``openmmforcefields`` is what supplies it, and it is deliberately **not** a dependency of
    the ``solvation`` extra: its only release on PyPI is a yanked source distribution, and its
    GAFF path pulls AmberTools, which is conda-only. Where it is absent, a ligand that the base
    Amber force field can already type still rescores; an arbitrary small molecule cannot, and
    is told so by name rather than failing somewhere inside ``createSystem``.
    """
    try:
        from openmmforcefields.generators import SMIRNOFFTemplateGenerator  # noqa: F401
    except ImportError:
        return False
    return True


def _register_ligand_templates(forcefield: Any, ligand: Any) -> None:
    """Attach a SMIRNOFF template generator for ``ligand`` when one can be built."""
    try:
        from openmmforcefields.generators import SMIRNOFFTemplateGenerator
    except ImportError:
        LOG.info(
            "openmmforcefields is not installed, so no SMIRNOFF template generator was "
            "registered; only a ligand the Amber force field can type will parameterise"
        )
        return
    generator = SMIRNOFFTemplateGenerator(molecules=ligand)
    forcefield.registerTemplateGenerator(generator.generator)


@dataclass(slots=True)
class InteractionEnergy:
    """A three-point interaction energy and the terms it decomposes into.

    ``total`` is :math:`E_{complex} - E_{receptor} - E_{ligand}`, every term evaluated at the
    *same* geometry. That is the single-trajectory MM-GBSA convention: because the two partners
    are not re-relaxed apart, no conformational strain leaks into the number, and the bonded
    terms cancel exactly. ``valence_residual`` is that cancellation measured rather than
    assumed - it must come out at zero to within floating-point noise, and a non-zero value
    means the three topologies were not the same atoms, which invalidates the difference.

    ``nonbonded`` carries Lennard-Jones **and** Coulomb together, because that is what
    OpenMM's ``NonbondedForce`` computes; it is not an electrostatic term and is not named as
    one. ``solvation`` is the generalised-Born polar term.
    """

    total: float
    nonbonded: float
    solvation: float
    valence_residual: float
    complex_energy: float
    receptor_energy: float
    ligand_energy: float
    minimised: bool
    receptor_atoms: int
    ligand_atoms: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "interaction_total_kcal_mol": round(self.total, 3),
            "interaction_nonbonded_kcal_mol": round(self.nonbonded, 3),
            "interaction_solvation_kcal_mol": round(self.solvation, 3),
            "valence_residual_kcal_mol": round(self.valence_residual, 6),
            "minimised": self.minimised,
            "receptor_atoms": self.receptor_atoms,
            "ligand_atoms": self.ligand_atoms,
        }


def interaction_from_terms(
    complex_terms: Mapping[str, float],
    receptor_terms: Mapping[str, float],
    ligand_terms: Mapping[str, float],
    *,
    minimised: bool,
    receptor_atoms: int,
    ligand_atoms: int,
    valence_tolerance: float = 1e-3,
) -> InteractionEnergy:
    """Combine three single-point decompositions into one interaction energy.

    Separated from the OpenMM call so the arithmetic that matters - the subtraction, and the
    bonded cancellation that proves the three systems were the same atoms - can be checked
    without a force field being installed.

    Raises :class:`SolvationUnavailable` when the bonded terms fail to cancel. That is not a
    tolerance to loosen: a non-zero residual means the complex was not the receptor plus the
    ligand, so the difference is not an interaction energy and must not be reported as one.
    """
    required = ("total", "nonbonded", "solvation", "valence")
    for label, terms in (
        ("complex", complex_terms), ("receptor", receptor_terms), ("ligand", ligand_terms)
    ):
        missing = [key for key in required if key not in terms]
        if missing:
            raise SolvationUnavailable(
                f"the {label} single point is missing the {', '.join(missing)} term(s)"
            )

    def difference(key: str) -> float:
        return float(complex_terms[key] - receptor_terms[key] - ligand_terms[key])

    valence_residual = difference("valence")
    if abs(valence_residual) > valence_tolerance:
        raise SolvationUnavailable(
            f"the bonded terms did not cancel across the three single points "
            f"({valence_residual:+.4f} kcal/mol, tolerance {valence_tolerance:g}), so the "
            f"complex was not the receptor plus the ligand and the difference is not an "
            f"interaction energy"
        )
    return InteractionEnergy(
        total=difference("total"),
        nonbonded=difference("nonbonded"),
        solvation=difference("solvation"),
        valence_residual=valence_residual,
        complex_energy=float(complex_terms["total"]),
        receptor_energy=float(receptor_terms["total"]),
        ligand_energy=float(ligand_terms["total"]),
        minimised=minimised,
        receptor_atoms=receptor_atoms,
        ligand_atoms=ligand_atoms,
    )


#: Force-group indices used to decompose a single-point energy.
_GROUP_NONBONDED = 1
_GROUP_SOLVATION = 2
_GROUP_VALENCE = 3


def _assign_force_groups(system: Any) -> None:
    """Put the nonbonded, generalised-Born and remaining forces in separate groups.

    Groups have to be set before a ``Context`` is built from the system, which is why this runs
    on the system rather than on a live context.
    """
    for force in system.getForces():
        name = type(force).__name__
        if "Nonbonded" in name:
            force.setForceGroup(_GROUP_NONBONDED)
        elif name.startswith("GB") or name == "CustomGBForce":
            force.setForceGroup(_GROUP_SOLVATION)
        else:
            force.setForceGroup(_GROUP_VALENCE)


def _single_point(system: Any, positions: Any) -> dict[str, float]:
    """Total and per-group potential energy of one system at one geometry, in kcal/mol."""
    import openmm
    from openmm import unit

    _assign_force_groups(system)
    integrator = openmm.VerletIntegrator(1.0 * unit.femtoseconds)
    try:
        context = openmm.Context(system, integrator, openmm.Platform.getPlatformByName("CPU"))
        context.setPositions(positions)
        kcal = unit.kilocalories_per_mole
        energies = {
            "total": context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(kcal)
        }
        for label, group in (
            ("nonbonded", _GROUP_NONBONDED),
            ("solvation", _GROUP_SOLVATION),
            ("valence", _GROUP_VALENCE),
        ):
            state = context.getState(getEnergy=True, groups={group})
            energies[label] = state.getPotentialEnergy().value_in_unit(kcal)
        return energies
    finally:
        del integrator


def _minimise_with_restraints(
    forcefield: Any,
    topology: Any,
    positions: Any,
    *,
    restraint_k_kcal_per_a2: float,
    max_iterations: int,
) -> Any:
    """Relax a complex with its heavy atoms restrained, and return the new positions.

    A docked pose comes out of a scoring function, not out of a force field, so its hydrogens
    and its closest contacts are usually strained enough to dominate an unminimised energy.
    Restraining the heavy atoms lets those relax without letting the pose itself move, which is
    the point: the geometry being rescored has to remain the geometry that was docked.

    The restraint lives only in this throwaway system. The single points that follow are taken
    from clean systems, so no restraint energy can reach the reported interaction energy.
    """
    import openmm
    from openmm import app, unit

    system = forcefield.createSystem(
        topology, nonbondedMethod=app.NoCutoff, constraints=None, rigidWater=False
    )
    restraint = openmm.CustomExternalForce("k*((x-x0)^2+(y-y0)^2+(z-z0)^2)")
    restraint.addGlobalParameter(
        "k",
        restraint_k_kcal_per_a2
        * unit.kilocalories_per_mole
        / unit.angstroms**2,
    )
    for name in ("x0", "y0", "z0"):
        restraint.addPerParticleParameter(name)
    reference = positions.value_in_unit(unit.nanometers)
    for atom in topology.atoms():
        if atom.element is None or atom.element.symbol == "H":
            continue
        x, y, z = reference[atom.index]
        restraint.addParticle(atom.index, [float(x), float(y), float(z)])
    system.addForce(restraint)

    integrator = openmm.VerletIntegrator(1.0 * unit.femtoseconds)
    context = openmm.Context(system, integrator, openmm.Platform.getPlatformByName("CPU"))
    context.setPositions(positions)
    openmm.LocalEnergyMinimizer.minimize(context, maxIterations=max_iterations)
    return context.getState(getPositions=True).getPositions()


def _openmm_rescore(
    receptor_pdb: Path,
    ligand_sdf: Path,
    *,
    solvent_model: str = "OBC2",
    minimise: bool = True,
    restraint_k_kcal_per_a2: float = 10.0,
    max_minimisation_iterations: int = 500,
) -> InteractionEnergy:
    """Three-point implicit-solvent interaction energy for one posed complex.

    ``receptor_pdb`` is the prepared receptor and ``ligand_sdf`` the ligand **in its docked
    pose**, as an SDF so that bond orders and formal charges are unambiguous. The complex is
    assembled here from those two, rather than read back from a complex PDB: a PDB has no bond
    orders, so a ligand recovered from one cannot be parameterised reliably, and the attempt
    fails in a way that is easy to mistake for the backend being unavailable.

    Raises :class:`SolvationUnavailable` when the stack or the parameterisation is not usable.
    """
    if not openmm_available():
        raise SolvationUnavailable(
            "OpenMM is not installed; pip install 'insilico-derm[solvation]'"
        )
    if not openff_available():
        raise SolvationUnavailable(
            "openff-toolkit is not installed, so an arbitrary ligand cannot be parameterised. "
            "It requires Python 3.12 or newer; pip install 'insilico-derm[solvation]'"
        )
    model = solvent_model.lower()
    if model not in OPENMM_SOLVENT_MODELS:
        raise SolvationUnavailable(
            f"unknown implicit-solvent model {solvent_model!r}; expected one of "
            f"{', '.join(OPENMM_SOLVENT_MODELS)}"
        )
    receptor_pdb = Path(receptor_pdb)
    ligand_sdf = Path(ligand_sdf)
    for path, label in ((receptor_pdb, "receptor PDB"), (ligand_sdf, "ligand SDF")):
        if not path.exists():
            raise SolvationUnavailable(f"the {label} {path} does not exist")

    try:
        from openff.toolkit import Molecule
        from openmm import app
    except ImportError as exc:
        raise SolvationUnavailable(
            f"the OpenMM rescoring stack is incomplete: {exc}"
        ) from exc

    try:
        # --- ligand first: parameterise it before anything is assembled, so a ligand that
        # cannot be typed fails here with that as the reason rather than halfway through
        # building a complex.
        ligand = Molecule.from_file(str(ligand_sdf), allow_undefined_stereo=True)
        if isinstance(ligand, list):
            if not ligand:
                raise SolvationUnavailable(f"{ligand_sdf} contains no molecule")
            ligand = ligand[0]
        if not ligand.conformers:
            raise SolvationUnavailable(
                f"{ligand_sdf} carries no 3D conformer, so there is no pose to rescore"
            )
        forcefield = app.ForceField(
            "amber14-all.xml", f"implicit/{model}.xml"
        )
        _register_ligand_templates(forcefield, ligand)

        # --- receptor, hydrogens added against the same force field it will be scored with
        receptor = app.PDBFile(str(receptor_pdb))
        receptor_modeller = app.Modeller(receptor.topology, receptor.positions)
        # Any hydrogens already on the receptor are discarded and rebuilt against the force
        # field that is about to score them. A prepared receptor may arrive with none, or with
        # some named by whichever tool wrote the file; rebuilding is the only way to be sure
        # the names match the templates, and hydrogen placement is the cheapest part of this.
        existing_hydrogens = [
            atom for atom in receptor_modeller.topology.atoms()
            if atom.element is not None and atom.element.symbol == "H"
        ]
        if existing_hydrogens:
            receptor_modeller.delete(existing_hydrogens)
        receptor_modeller.addHydrogens(forcefield)
        receptor_topology = receptor_modeller.topology
        receptor_positions = receptor_modeller.positions
        n_receptor = receptor_topology.getNumAtoms()

        # --- complex, built by concatenation so the receptor atoms keep their indices
        ligand_topology = ligand.to_topology().to_openmm()
        ligand_positions = ligand.conformers[0].to_openmm()
        n_ligand = ligand_topology.getNumAtoms()
        complex_modeller = app.Modeller(receptor_topology, receptor_positions)
        complex_modeller.add(ligand_topology, ligand_positions)
        complex_topology = complex_modeller.topology
        complex_positions = complex_modeller.positions

        if minimise:
            complex_positions = _minimise_with_restraints(
                forcefield,
                complex_topology,
                complex_positions,
                restraint_k_kcal_per_a2=restraint_k_kcal_per_a2,
                max_iterations=max_minimisation_iterations,
            )

        # Every term is evaluated at the complex geometry, the partners simply masked out of
        # it, which is what makes the bonded contributions cancel.
        split_receptor = complex_positions[:n_receptor]
        split_ligand = complex_positions[n_receptor:]

        def build(topology: Any) -> Any:
            return forcefield.createSystem(
                topology, nonbondedMethod=app.NoCutoff, constraints=None, rigidWater=False
            )

        complex_terms = _single_point(build(complex_topology), complex_positions)
        receptor_terms = _single_point(build(receptor_topology), split_receptor)
        ligand_terms = _single_point(build(ligand_topology), split_ligand)
    except SolvationUnavailable:
        raise
    except Exception as exc:  # pragma: no cover - third-party failure surface
        # "No template found for residue N (UNK)" is what a missing SMIRNOFF generator looks
        # like from inside createSystem: the ligand arrives as an unnamed residue the Amber
        # force field has never heard of. Reported bare, it reads as a defect in the pose or
        # the receptor, so the actual cause is named here.
        detail = str(exc)
        if "No template found" in detail and not smirnoff_generator_available():
            raise SolvationUnavailable(
                f"OpenMM rescoring failed: {detail} This is the docked ligand, which the "
                f"Amber force field cannot type on its own. Typing an arbitrary small "
                f"molecule needs a SMIRNOFF residue-template generator from "
                f"openmmforcefields, whose only PyPI release is yanked: conda install -c "
                f"conda-forge openmmforcefields. Nothing is wrong with the pose."
            ) from exc
        raise SolvationUnavailable(f"OpenMM rescoring failed: {detail}") from exc

    return interaction_from_terms(
        complex_terms,
        receptor_terms,
        ligand_terms,
        minimised=minimise,
        receptor_atoms=n_receptor,
        ligand_atoms=n_ligand,
    )


def rescore_poses(
    poses: Iterable[dict[str, Any]],
    *,
    backend: str = "none",
    solvent_model: str = "OBC2",
    work_dir: Path | None = None,
    minimise: bool = True,
) -> list[SolvationResult]:
    """Rescore docked poses with an implicit-solvent backend.

    Each entry of ``poses`` needs ``ligand``, ``target``, ``pose_rank``, ``dg_kcal_mol`` and,
    for a backend that can actually run, ``receptor_pdb`` and ``ligand_sdf`` paths, the latter
    holding the ligand in its docked pose. Entries that cannot be rescored are returned with
    the reason rather than dropped.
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

        receptor_pdb = entry.get("receptor_pdb")
        ligand_sdf = entry.get("ligand_sdf")
        if not receptor_pdb or not ligand_sdf:
            result.status = "skipped"
            result.reason = (
                "this pose was not written to disk as a receptor PDB and a posed ligand SDF, "
                "so there is nothing to parameterise; re-run with pose files retained"
            )
            results.append(result)
            continue
        try:
            energy = _openmm_rescore(
                Path(receptor_pdb),
                Path(ligand_sdf),
                solvent_model=solvent_model,
                minimise=minimise,
            )
            result.rescored_dg_kcal_mol = energy.total
            result.nonbonded_kcal_mol = energy.nonbonded
            result.solvation_kcal_mol = energy.solvation
            result.valence_residual_kcal_mol = energy.valence_residual
            result.minimised = energy.minimised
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
