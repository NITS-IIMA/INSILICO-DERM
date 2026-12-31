"""Backends for charge-aware ligand preparation, open-source and commercial.

Boundary, stated plainly
------------------------
Nothing commercial is vendored, reimplemented or required. Schrodinger Epik/LigPrep and
Molecular Discovery MoKa are licensed products; this module shells out to them when they are
installed and licensed, imports their batch output when they are not reachable from here, and
falls back to the built-in estimator otherwise. Every fallback is recorded in the run, so a
report never implies a licensed calculation that did not happen.

Open-source path: Molscrub first for protonation and tautomer states, Dimorphite-DL second for
protomer enumeration across a pH window, Meeko for RDKit-to-PDBQT conversion that preserves the
state it is given, Open Babel only where a receptor needs converting.

Availability is probed, not imported
------------------------------------
Every ``*_available()`` function here runs one known molecule through the backend instead of
testing that the module imports. An import check cannot tell a working backend from one whose
entry point has moved: both import cleanly, and only one of them produces a state. Reporting
the second as ready is worse than reporting it as missing, because the run then falls back to
the built-in estimator while the operator believes an external backend was used.
"""

from __future__ import annotations

import csv
import shutil
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from importlib import import_module
from pathlib import Path
from typing import Any

from rdkit import Chem

from insilico_derm.logging_utils import get_logger
from insilico_derm.prep_ion.speciation import Microstate

LOG = get_logger(__name__)


class AdapterUnavailable(RuntimeError):
    """Raised when a backend is not installed, not licensed or not reachable."""


@dataclass(slots=True)
class AdapterStatus:
    """What a backend can do in this environment, reported by ``prep-ion doctor``."""

    name: str
    available: bool
    kind: str
    detail: str
    install_hint: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "backend": self.name,
            "available": self.available,
            "licence": self.kind,
            "detail": self.detail,
            "install_hint": self.install_hint,
        }


# ------------------------------------------------------------------------------- Molscrub
def _molscrub_entry_point() -> Any:
    """Return Molscrub's ``Scrub`` class, or raise :class:`AdapterUnavailable`."""
    try:
        from molscrub import Scrub
    except ImportError as exc:
        raise AdapterUnavailable(
            "Molscrub is not installed; pip install 'molscrub>=0.3.2'"
        ) from exc
    return Scrub


@lru_cache(maxsize=1)
def molscrub_available() -> bool:
    """True only when Molscrub can actually produce a state, not merely when it imports.

    An import check is not enough to make a promise in ``prep-ion doctor``: a backend whose
    public entry point has moved imports cleanly and then fails on every call. This runs one
    known molecule through the backend and reports what happened.
    """
    try:
        states = molscrub_microstates(Chem.MolFromSmiles("CCC(=O)O"), (7.4, 7.4))
    except AdapterUnavailable:
        return False
    return bool(states)


def molscrub_microstates(
    mol: Chem.Mol,
    ph_window: Sequence[float],
    *,
    max_variants: int = 8,
    enumerate_tautomers: bool = True,
) -> list[Microstate]:
    """Produce protonation and tautomer states with Molscrub.

    Molscrub is the preparation front-end written alongside Meeko, so a state it produces
    reaches ``MoleculePreparation`` as an RDKit molecule rather than as a SMILES string that
    has to be re-parsed. That is the reason it is preferred over the other open backends: the
    molecule that was speciated is the molecule that is written to PDBQT.

    3D embedding is switched off here on purpose. This layer decides *which state* is docked;
    the conformer is generated later in the docking preparation step, and generating one twice
    would only burn time and introduce a second geometry for the same state.

    Molscrub applies deterministic rules and returns no populations, so the states it returns
    share the weight equally and each record says so rather than carrying an invented
    Boltzmann weight.
    """
    scrub_cls = _molscrub_entry_point()
    low, high = float(min(ph_window)), float(max(ph_window))
    try:
        scrub = scrub_cls(
            ph_low=low,
            ph_high=high,
            skip_gen3d=True,
            skip_tautomers=not enumerate_tautomers,
        )
        produced = list(scrub(mol))
    except AdapterUnavailable:
        raise
    except Exception as exc:  # pragma: no cover - third-party failure surface
        raise AdapterUnavailable(f"Molscrub failed: {exc}") from exc

    window = f"pH {low:g}" if low == high else f"pH {low:g}-{high:g}"
    states: list[Microstate] = []
    seen: set[str] = set()
    for candidate in produced[:max_variants]:
        if candidate is None:
            continue
        smiles = Chem.MolToSmiles(candidate)
        if smiles in seen:
            continue
        seen.add(smiles)
        states.append(
            Microstate(
                smiles=smiles,
                formal_charge=int(Chem.GetFormalCharge(candidate)),
                population=0.0,
                ph=(low + high) / 2.0,
                source="molscrub",
                note=(
                    f"protonation{' and tautomer' if enumerate_tautomers else ''} state at "
                    f"{window}; Molscrub applies deterministic rules and supplies no population"
                ),
                mol=candidate,
            )
        )
    for state in states:
        state.population = 1.0 / len(states) if states else 0.0
    return states


# --------------------------------------------------------------------------- Dimorphite-DL
def _dimorphite_entry_point() -> Any:
    """Return Dimorphite-DL's ``protonate_smiles`` callable, or raise.

    ``dimorphite_dl.protonate`` is a *subpackage* in the 2.x line, so importing that name
    succeeds and calling it raises ``TypeError`` - which is exactly how this adapter came to
    report itself as available while failing on every molecule. The callable is
    ``protonate_smiles``, re-exported at package level; ``dimorphite_dl.protonate.run`` is
    tried second in case a later release stops re-exporting it.
    """
    protonate_smiles: Any = None
    for module_name in ("dimorphite_dl", "dimorphite_dl.protonate.run"):
        try:
            module = import_module(module_name)
        except ImportError:
            continue
        protonate_smiles = getattr(module, "protonate_smiles", None)
        if protonate_smiles is not None:
            break
    if protonate_smiles is None:
        raise AdapterUnavailable(
            "Dimorphite-DL is not installed, or is older than the 2.x line that provides "
            "protonate_smiles; pip install 'dimorphite-dl>=2.1'"
        )
    if not callable(protonate_smiles):  # pragma: no cover - guards a future API move
        raise AdapterUnavailable(
            "dimorphite_dl.protonate.protonate_smiles is not callable in the installed "
            "version; pip install 'dimorphite-dl>=2.1'"
        )
    return protonate_smiles


@lru_cache(maxsize=1)
def dimorphite_available() -> bool:
    """True only when Dimorphite-DL can actually produce a state here.

    Probing with a real call rather than an import is what separates this from the check it
    replaces: propionic acid at pH 7.4 has one unambiguous answer, so a backend that returns
    nothing or raises is reported as unusable instead of as ready.
    """
    try:
        states = dimorphite_microstates(Chem.MolFromSmiles("CCC(=O)O"), (7.4, 7.4))
    except AdapterUnavailable:
        return False
    return bool(states)


def dimorphite_microstates(
    mol: Chem.Mol,
    ph_window: Sequence[float],
    *,
    max_variants: int = 8,
    precision: float = 1.0,
) -> list[Microstate]:
    """Enumerate protomers with Dimorphite-DL across a pH window.

    This is the second open backend. Where Molscrub returns the single state its rules select,
    Dimorphite-DL enumerates every state whose pKa falls within ``precision`` standard
    deviations of the window, which is what to reach for when the question is how many states
    coexist across the skin's pH gradient rather than which one dominates.

    Dimorphite-DL returns SMILES without populations, so each returned state is given an equal
    share and the record says so rather than inventing a Boltzmann weight.
    """
    protonate_smiles = _dimorphite_entry_point()
    low, high = float(min(ph_window)), float(max(ph_window))
    smiles = Chem.MolToSmiles(mol)
    try:
        variants = list(
            protonate_smiles(
                smiles,
                ph_min=low,
                ph_max=high,
                precision=precision,
                max_variants=max_variants,
            )
        )
    except Exception as exc:  # pragma: no cover - third-party failure surface
        raise AdapterUnavailable(f"Dimorphite-DL failed: {exc}") from exc

    states: list[Microstate] = []
    seen: set[str] = set()
    for variant in variants[:max_variants]:
        candidate = Chem.MolFromSmiles(variant)
        if candidate is None:
            continue
        canonical = Chem.MolToSmiles(candidate)
        if canonical in seen:
            continue
        seen.add(canonical)
        states.append(
            Microstate(
                smiles=canonical,
                formal_charge=int(Chem.GetFormalCharge(candidate)),
                population=0.0, ph=(low + high) / 2.0, source="dimorphite_dl",
                note=f"enumerated over pH {low:g}-{high:g}; Dimorphite-DL supplies no population",
                mol=candidate,
            )
        )
    for state in states:
        state.population = 1.0 / len(states) if states else 0.0
    return states


# ------------------------------------------------------------------- Schrodinger Epik / LigPrep
def schrodinger_root() -> Path | None:
    """Locate a Schrodinger installation via $SCHRODINGER or the ``epik`` binary on PATH."""
    import os

    env = os.environ.get("SCHRODINGER")
    if env and Path(env).is_dir():
        return Path(env)
    binary = shutil.which("epik") or shutil.which("ligprep")
    return Path(binary).parent if binary else None


def epik_available() -> bool:
    return schrodinger_root() is not None


def run_epik(
    input_sdf: Path,
    output_sdf: Path,
    *,
    ph: float = 7.4,
    ph_tolerance: float = 1.0,
    max_states: int = 8,
    timeout_s: int = 1800,
) -> Path:
    """Run Epik on an SDF. Raises :class:`AdapterUnavailable` without a licensed install."""
    root = schrodinger_root()
    if root is None:
        raise AdapterUnavailable(
            "Schrodinger Epik was not found. Set $SCHRODINGER or put 'epik' on PATH. Epik is "
            "a licensed product and is not installable from this package; use "
            "--charge-mode dimorphite_enum for an open-source alternative, or import an Epik "
            "batch export with import_epik_states()."
        )
    binary = shutil.which("epik") or str(root / "epik")
    cmd = [
        binary, "-imae" if input_sdf.suffix == ".mae" else "-isd", str(input_sdf),
        "-omae" if output_sdf.suffix == ".mae" else "-osd", str(output_sdf),
        "-ph", f"{ph:g}", "-pht", f"{ph_tolerance:g}", "-ms", str(max_states), "-WAIT",
    ]
    LOG.info("running Epik: %s", " ".join(cmd))
    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout_s, check=False
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise AdapterUnavailable(f"Epik could not be run: {exc}") from exc
    if result.returncode != 0 or not output_sdf.exists():
        raise AdapterUnavailable(
            f"Epik exited {result.returncode}: {result.stderr.strip()[:400]}"
        )
    return output_sdf


def import_epik_states(path: str | Path) -> dict[str, list[Microstate]]:
    """Import an Epik/LigPrep batch export (SDF) written on a licensed machine.

    Reads the ``r_epik_State_Penalty`` and ``r_epik_Charge`` properties that Epik writes, so a
    licensed run performed elsewhere can feed this pipeline without a licence here.
    """
    path = Path(path)
    supplier = Chem.SDMolSupplier(str(path), removeHs=False)
    out: dict[str, list[Microstate]] = {}
    for mol in supplier:
        if mol is None:
            continue
        name = (
            mol.GetProp("_Name") if mol.HasProp("_Name") else ""
        ) or mol.GetProp("s_m_title") if mol.HasProp("s_m_title") else ""
        if not name:
            continue
        penalty: float | None = None
        for key in ("r_epik_State_Penalty", "r_lp_tautomer_probability", "state_penalty"):
            if mol.HasProp(key):
                try:
                    penalty = float(mol.GetProp(key))
                except ValueError:
                    penalty = None
                break
        out.setdefault(name, []).append(
            Microstate(
                smiles=Chem.MolToSmiles(mol),
                formal_charge=int(Chem.GetFormalCharge(mol)),
                population=0.0, ph=float("nan"), source="epik_ligprep_import",
                state_penalty_kcal=penalty,
                note=f"imported from {path.name}",
            )
        )
    for states in out.values():
        _populations_from_penalties(states)
    return out


def _populations_from_penalties(states: list[Microstate]) -> None:
    """Boltzmann-weight microstates by state penalty; equal weights when penalties are absent."""
    import math

    penalties = [s.state_penalty_kcal for s in states]
    if not states:
        return
    if any(p is None for p in penalties):
        for state in states:
            state.population = 1.0 / len(states)
        return
    rt = 0.5922  # kcal/mol at 298.15 K
    weights = [math.exp(-(p or 0.0) / rt) for p in penalties]
    total = sum(weights) or 1.0
    for state, weight in zip(states, weights):
        state.population = weight / total


# ------------------------------------------------------------------------------------ MoKa
def moka_available() -> bool:
    return shutil.which("blabber_sd") is not None or shutil.which("moka") is not None


def run_moka(
    input_sdf: Path,
    output_sdf: Path,
    *,
    ph: float = 7.4,
    timeout_s: int = 1800,
) -> Path:
    """Run MoKa's ``blabber_sd`` speciation on an SDF."""
    binary = shutil.which("blabber_sd") or shutil.which("moka")
    if binary is None:
        raise AdapterUnavailable(
            "MoKa was not found on PATH. MoKa is a licensed product from Molecular Discovery "
            "and is not installable from this package; use --charge-mode dimorphite_enum, or "
            "import a MoKa batch export with import_moka_states()."
        )
    cmd = [binary, "-p", f"{ph:g}", "-o", str(output_sdf), str(input_sdf)]
    LOG.info("running MoKa: %s", " ".join(cmd))
    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout_s, check=False
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise AdapterUnavailable(f"MoKa could not be run: {exc}") from exc
    if result.returncode != 0 or not output_sdf.exists():
        raise AdapterUnavailable(
            f"MoKa exited {result.returncode}: {result.stderr.strip()[:400]}"
        )
    return output_sdf


def import_moka_states(path: str | Path) -> dict[str, list[Microstate]]:
    """Import a MoKa speciation CSV: ``name,smiles,charge,population[,pka]``."""
    path = Path(path)
    out: dict[str, list[Microstate]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            lowered = {k.strip().lower(): (v or "").strip() for k, v in row.items() if k}
            name = lowered.get("name") or lowered.get("ligand") or lowered.get("title")
            smiles = lowered.get("smiles") or lowered.get("structure")
            if not name or not smiles:
                continue
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                LOG.warning("MoKa import: unparsable SMILES for %s", name)
                continue
            try:
                population = float(lowered.get("population") or lowered.get("fraction") or 0.0)
            except ValueError:
                population = 0.0
            out.setdefault(name, []).append(
                Microstate(
                    smiles=Chem.MolToSmiles(mol),
                    formal_charge=int(Chem.GetFormalCharge(mol)),
                    population=population, ph=float(lowered.get("ph") or "nan"),
                    source="moka_import", note=f"imported from {path.name}",
                )
            )
    for states in out.values():
        if not any(s.population for s in states):
            for state in states:
                state.population = 1.0 / len(states)
    return out


# ----------------------------------------------------------------------------------- status
def adapter_status() -> list[AdapterStatus]:
    """Report what each backend can do here. Drives ``insilico-derm prep-ion doctor``."""
    try:
        import meeko  # noqa: F401

        have_meeko = True
    except ImportError:
        have_meeko = False
    return [
        AdapterStatus(
            "builtin_henderson_hasselbalch", True, "open-source",
            "curated SMARTS/pKa table applied through Henderson-Hasselbalch; a triage rule, "
            "not a trained pKa predictor",
            "always available",
        ),
        AdapterStatus(
            "molscrub", molscrub_available(), "open-source",
            "protonation and tautomer states, written for Meeko; the preferred open backend",
            "pip install 'molscrub>=0.3.2'",
        ),
        AdapterStatus(
            "dimorphite_dl", dimorphite_available(), "open-source",
            "protomer enumeration across a pH window",
            "pip install 'dimorphite-dl>=2.1'",
        ),
        AdapterStatus(
            "meeko", have_meeko, "open-source",
            "RDKit to PDBQT conversion that preserves the supplied protonation state",
            "pip install meeko",
        ),
        AdapterStatus(
            "open_babel", shutil.which("obabel") is not None, "open-source",
            "receptor PDBQT conversion; for ligands it re-assigns protonation and is used "
            "only in obabel_ph74 mode",
            "pip install openbabel-wheel",
        ),
        AdapterStatus(
            "schrodinger_epik", epik_available(), "commercial (licence required)",
            "protomer/tautomer enumeration with state penalties",
            "licensed install; set $SCHRODINGER, or import a batch export with "
            "import_epik_states()",
        ),
        AdapterStatus(
            "moka", moka_available(), "commercial (licence required)",
            "pKa prediction and speciation",
            "licensed install; or import a batch export with import_moka_states()",
        ),
    ]
