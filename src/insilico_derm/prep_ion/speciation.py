r"""Charge-aware ligand speciation.

Why this module exists
----------------------
Up to v0.1.0 every ligand reached the docking engine through
``obabel <in> -O <out.pdbqt> -p 7.4``. The ``-p`` flag does not add hydrogens to the structure
as drawn: it *re-assigns* protonation at the given pH. Whatever ionisation state the input
SMILES specified was therefore discarded. Submitting salicylic acid and the salicylate anion
produced byte-identical PDBQT files and byte-identical scores, and the same held for
glucosamine against glucosaminium. The matching numbers looked like a finding about charge
being unimportant; they were an artefact of the conversion step.

That matters most for exactly the chemistry this package targets. Skin surface pH is about
4.5-5.5 while the viable layers sit near 7.4, so a carboxylic acid, an aliphatic amine and a
phenol can each be in a different state in the two compartments. A pipeline that silently
forces one pH cannot represent that.

What this module does
---------------------
It separates three things that v0.1.0 conflated:

1. **What state was asked for** - the input SMILES, or an explicit pH window.
2. **How the state was decided** - the ``charge_mode``, one of :data:`CHARGE_MODES`.
3. **What was actually written to disk** - audited downstream in :mod:`.audit`.

Each species yields one or more :class:`Microstate` objects carrying a formal charge, a
population at the requested pH and, where the backend supplies one, a state penalty. Nothing
here silently overrides the input: ``preserve_input`` means exactly that.

Backends
--------
``preserve_input``
    Dock the structure exactly as supplied. Hydrogens are added without changing the
    ionisation. This is the honest default when the submitter has already decided the state.
``obabel_ph74``
    The v0.1.0 behaviour, kept so old runs can be reproduced bit for bit. Emits a warning,
    because it overrides the input.
``molscrub_states``
    Protonation and tautomer states from Molscrub, the preparation front-end written alongside
    Meeko, so the molecule that was speciated is the molecule that is written to PDBQT.
``dimorphite_enum``
    Enumerate protomers over a pH window with Dimorphite-DL when it is installed, falling back
    to the built-in Henderson-Hasselbalch estimator below.
``open_speciation``
    Try the open backends in order - Molscrub, then Dimorphite-DL, then the built-in estimator -
    and record which one answered. Use this when the question is "speciate it with whatever is
    installed"; use the named modes when a specific backend has to be the one that ran.
``epik_ligprep``
    Schrodinger Epik / LigPrep. Requires a licence; see :mod:`.adapters`.
``moka_speciation``
    Molecular Discovery MoKa. Requires a licence; see :mod:`.adapters`.

The built-in estimator is a small curated SMARTS -> pKa table applied through the
Henderson-Hasselbalch relation. It is a coarse triage rule, not a trained pKa predictor, and
it says so in every record it produces.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, Final, Literal

import pandas as pd
from rdkit import Chem

from insilico_derm.logging_utils import get_logger

LOG = get_logger(__name__)

ChargeMode = Literal[
    "preserve_input",
    "obabel_ph74",
    "molscrub_states",
    "dimorphite_enum",
    "open_speciation",
    "epik_ligprep",
    "moka_speciation",
]

CHARGE_MODES: Final[tuple[str, ...]] = (
    "preserve_input",
    "obabel_ph74",
    "molscrub_states",
    "dimorphite_enum",
    "open_speciation",
    "epik_ligprep",
    "moka_speciation",
)

#: The open backends ``open_speciation`` tries, best first.
OPEN_SPECIATION_ORDER: Final[tuple[str, ...]] = ("molscrub", "dimorphite_dl")

#: Skin surface is acidic; the viable layers are near physiological pH.
SKIN_SURFACE_PH_WINDOW: Final[tuple[float, float]] = (4.5, 5.5)
VIABLE_LAYER_PH_WINDOW: Final[tuple[float, float]] = (7.0, 7.6)


@dataclass(frozen=True, slots=True)
class IonisableGroup:
    """One ionisable group.

    ``smarts`` matches the group in **either** protonation state, so an input drawn as the
    anion is recognised just as an input drawn as the acid. ``centre_index`` points at the
    atom in the match that actually gains or loses the proton, and ``priority`` resolves
    overlaps: salicylic acid outranks the generic aromatic carboxylic acid that also matches
    it, so the group is counted once with the right pKa.
    """

    name: str
    smarts: str
    pka: float
    kind: Literal["acid", "base"]
    centre_index: int = 0
    priority: int = 0
    note: str = ""

    def pattern(self) -> Chem.Mol | None:
        return Chem.MolFromSmarts(self.smarts)


#: Representative pKa values for the group classes this package meets. Deliberately short: a
#: long table invites the impression of a quantitative predictor, which this is not.
IONISABLE_GROUPS: Final[tuple[IonisableGroup, ...]] = (
    IonisableGroup("salicylic_acid", "[OX2H1]c1ccccc1[CX3](=O)[OX2H1,OX1-]", 2.97, "acid",
                   centre_index=9, priority=30,
                   note="intramolecular H-bond stabilises the anion"),
    IonisableGroup("alpha_hydroxy_acid", "[OX2H1][CX4][CX3](=O)[OX2H1,OX1-]", 3.86, "acid",
                   centre_index=4, priority=20,
                   note="lactic acid 3.86; glycolic acid 3.83"),
    IonisableGroup("aromatic_carboxylic_acid", "c[CX3](=O)[OX2H1,OX1-]", 4.20, "acid",
                   centre_index=3, priority=10,
                   note="benzoic acid 4.20; ortho substitution shifts it"),
    IonisableGroup("carboxylic_acid", "[CX3](=O)[OX2H1,OX1-]", 4.50, "acid",
                   centre_index=2, priority=5,
                   note="aliphatic carboxylic acids cluster near 4.2-4.9"),
    IonisableGroup("sulfonic_acid", "[SX4](=O)(=O)[OX2H1,OX1-]", -1.0, "acid",
                   centre_index=3, priority=25),
    IonisableGroup("phosphate_monoester", "[PX4](=O)([OX2H1,OX1-])[OX2H1,OX1-]", 2.0, "acid",
                   centre_index=2, priority=25),
    IonisableGroup("phenol", "[OX2H1,OX1-]c", 10.0, "acid", centre_index=0, priority=5,
                   note="unsubstituted phenol 9.95; electron-withdrawing groups lower it"),
    IonisableGroup("sugar_amine", "[NX3H2,NX4H3+][CX4;R][OX2,CX4;R]", 6.40, "base",
                   centre_index=0, priority=20,
                   note="the glucosamine C2 amine; chitosan chains titrate near 6.3-6.5"),
    IonisableGroup("aromatic_amine", "[NX3H2,NX4H3+]c", 4.60, "base",
                   centre_index=0, priority=15),
    IonisableGroup("aliphatic_primary_amine", "[NX3H2,NX4H3+][CX4]", 10.60, "base",
                   centre_index=0, priority=5),
    IonisableGroup("aliphatic_secondary_amine", "[NX3H1,NX4H2+]([CX4])[CX4]", 10.80, "base",
                   centre_index=0, priority=5),
    IonisableGroup("guanidine", "[NX3][CX3](=[NX2,NX3+])[NX3]", 12.50, "base",
                   centre_index=2, priority=25),
    IonisableGroup("imidazole", "[nX2,nX3+;r5]", 6.00, "base", centre_index=0, priority=15),
)


@dataclass(slots=True)
class Microstate:
    """One protonation microstate of a species at a stated pH.

    ``mol`` carries the backend's own RDKit molecule when it produced one. It is deliberately
    absent from :meth:`as_dict`, because it is a handle for the writer rather than a value for
    a table: a backend that built the state can hand that exact molecule to Meeko instead of
    having it rebuilt from the SMILES, which is one fewer place for a charge to be re-decided.
    """

    smiles: str
    formal_charge: int
    population: float
    ph: float
    source: str
    state_penalty_kcal: float | None = None
    note: str = ""
    mol: Chem.Mol | None = field(default=None, repr=False, compare=False)

    def as_dict(self) -> dict[str, Any]:
        return {
            "smiles": self.smiles,
            "formal_charge": self.formal_charge,
            "population": round(self.population, 4),
            "ph": self.ph,
            "state_penalty_kcal": self.state_penalty_kcal,
            "source": self.source,
            "note": self.note,
        }


@dataclass(slots=True)
class SpeciationResult:
    """Every microstate produced for one input species, plus how it was produced."""

    ligand: str
    input_smiles: str
    input_charge: int
    mode: str
    ph: float
    ph_window: tuple[float, float]
    microstates: list[Microstate] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def dominant(self) -> Microstate | None:
        return max(self.microstates, key=lambda m: m.population, default=None)

    @property
    def overrides_input(self) -> bool:
        """True when the chosen state differs from the state the submitter drew."""
        dom = self.dominant
        return dom is not None and dom.formal_charge != self.input_charge

    def as_rows(self) -> list[dict[str, Any]]:
        rows = []
        for index, state in enumerate(self.microstates):
            row = {
                "ligand": self.ligand,
                "input_smiles": self.input_smiles,
                "input_formal_charge": self.input_charge,
                "charge_mode": self.mode,
                "microstate_index": index,
                "is_dominant": state is self.dominant,
                "ph_window_low": self.ph_window[0],
                "ph_window_high": self.ph_window[1],
                "overrides_input_state": self.overrides_input,
                "warnings": "; ".join(self.warnings) or "none",
                "provenance": "PREDICTED_MODEL",
            }
            row.update(state.as_dict())
            rows.append(row)
        return rows


def _fraction_ionised(pka: float, ph: float, kind: str) -> float:
    """Henderson-Hasselbalch fraction in the charged form."""
    exponent = (ph - pka) if kind == "acid" else (pka - ph)
    # Guard the exponential so a pKa far from the pH cannot overflow.
    if exponent > 30:
        return 1.0
    if exponent < -30:
        return 0.0
    return 1.0 / (1.0 + math.pow(10.0, -exponent))


def ionisable_centres(mol: Chem.Mol) -> dict[int, IonisableGroup]:
    """Map each ionisable atom to the group that best describes it.

    Keyed by atom index, so a centre is counted once however many SMARTS matches reach it.
    That matters for sugars, where several ring paths match the same amine and a naive match
    count would multiply the predicted charge.
    """
    if mol is None:
        return {}
    centres: dict[int, IonisableGroup] = {}
    for group in IONISABLE_GROUPS:
        pattern = group.pattern()
        if pattern is None:
            continue
        for match in mol.GetSubstructMatches(pattern):
            if group.centre_index >= len(match):
                continue
            atom_idx = match[group.centre_index]
            incumbent = centres.get(atom_idx)
            if incumbent is None or group.priority > incumbent.priority:
                centres[atom_idx] = group
    return centres


def ionisable_groups(mol: Chem.Mol) -> list[tuple[IonisableGroup, int]]:
    """Ionisable groups present, with how many distinct centres each one covers."""
    counts: dict[str, tuple[IonisableGroup, int]] = {}
    for group in ionisable_centres(mol).values():
        existing = counts.get(group.name)
        counts[group.name] = (group, (existing[1] if existing else 0) + 1)
    return sorted(counts.values(), key=lambda pair: -pair[0].priority)


def predicted_charge(mol: Chem.Mol, ph: float) -> tuple[int, list[str]]:
    """Net formal charge expected at ``ph`` from the built-in group table.

    Returns the charge and the per-group reasoning, so the number is never a bare assertion.
    """
    charge = 0
    reasoning: list[str] = []
    for group, count in ionisable_groups(mol):
        fraction = _fraction_ionised(group.pka, ph, group.kind)
        if fraction >= 0.5:
            charge += (-1 if group.kind == "acid" else 1) * count
        reasoning.append(
            f"{group.name} x{count} (pKa {group.pka:g}, {fraction * 100:.0f}% ionised at "
            f"pH {ph:g})"
        )
    return charge, reasoning


def _apply_charge(mol: Chem.Mol, ph: float) -> Chem.Mol | None:
    """Build the microstate at ``ph`` by charging each ionisable centre as the pKa dictates."""
    if mol is None:
        return None
    centres = ionisable_centres(mol)
    if not centres:
        return Chem.Mol(mol)
    editable = Chem.RWMol(mol)
    for atom_idx, group in centres.items():
        charged = _fraction_ionised(group.pka, ph, group.kind) >= 0.5
        atom = editable.GetAtomWithIdx(atom_idx)
        source = mol.GetAtomWithIdx(atom_idx)
        # Hydrogen count of the NEUTRAL form, recovered from whichever state was drawn.
        neutral_h = source.GetTotalNumHs() - (1 if source.GetFormalCharge() > 0 else 0) \
            + (1 if source.GetFormalCharge() < 0 else 0)
        if group.kind == "acid":
            atom.SetFormalCharge(-1 if charged else 0)
            atom.SetNumExplicitHs(max(neutral_h - 1, 0) if charged else neutral_h)
        else:
            atom.SetFormalCharge(1 if charged else 0)
            atom.SetNumExplicitHs(neutral_h + 1 if charged else neutral_h)
        atom.SetNoImplicit(True)
    try:
        out = editable.GetMol()
        Chem.SanitizeMol(out)
        return out
    except (Chem.AtomValenceException, Chem.KekulizeException, ValueError) as exc:
        LOG.debug("microstate construction failed: %s", exc)
        return None


def builtin_microstates(
    mol: Chem.Mol,
    ph_window: Sequence[float],
    *,
    max_states: int = 4,
) -> list[Microstate]:
    """Enumerate microstates across ``ph_window`` with the built-in estimator.

    One state is produced per distinct net charge seen across the window, which keeps the
    output to the states that actually differ rather than one per sampled pH.
    """
    low, high = float(min(ph_window)), float(max(ph_window))
    samples = sorted({low, (low + high) / 2.0, high})
    seen: dict[int, Microstate] = {}
    for ph in samples:
        built = _apply_charge(mol, ph)
        if built is None:
            continue
        charge = Chem.GetFormalCharge(built)
        if charge in seen:
            continue
        _, reasoning = predicted_charge(mol, ph)
        seen[charge] = Microstate(
            smiles=Chem.MolToSmiles(built),
            formal_charge=charge,
            population=0.0,
            ph=ph,
            source="builtin_henderson_hasselbalch",
            note="; ".join(reasoning) or "no ionisable group matched",
        )
    states = list(seen.values())[:max_states]
    if not states:
        return []
    # Population at the window midpoint, flat across states that coexist there.
    mid = (low + high) / 2.0
    mid_mol = _apply_charge(mol, mid)
    mid_charge = Chem.GetFormalCharge(mid_mol) if mid_mol is not None else None
    for state in states:
        state.population = 1.0 if state.formal_charge == mid_charge else 0.0
    if not any(s.population for s in states):
        for state in states:
            state.population = 1.0 / len(states)
    return states


def speciate(
    name: str,
    mol: Chem.Mol,
    *,
    mode: str = "preserve_input",
    ph: float = 7.4,
    ph_window: Sequence[float] | None = None,
    adapter_states: Iterable[Microstate] | None = None,
) -> SpeciationResult:
    """Produce the microstates for one species under ``mode``.

    ``adapter_states`` lets an external backend (Epik, MoKa, Dimorphite) inject its own
    microstates while still going through the same record-keeping and auditing path.
    """
    if mode not in CHARGE_MODES:
        raise ValueError(f"unknown charge mode {mode!r}; expected one of {', '.join(CHARGE_MODES)}")
    window = tuple(ph_window) if ph_window else (ph, ph)
    window_pair = (float(min(window)), float(max(window)))
    input_smiles = Chem.MolToSmiles(mol) if mol is not None else ""
    input_charge = int(Chem.GetFormalCharge(mol)) if mol is not None else 0
    result = SpeciationResult(
        ligand=name, input_smiles=input_smiles, input_charge=input_charge,
        mode=mode, ph=ph, ph_window=window_pair,
    )

    if adapter_states is not None:
        result.microstates = list(adapter_states)
        if not result.microstates:
            result.warnings.append(
                f"the {mode} backend returned no microstate; falling back to preserve_input"
            )
            mode = "preserve_input"
        else:
            return result

    if mode == "preserve_input":
        result.microstates = [
            Microstate(
                smiles=input_smiles, formal_charge=input_charge, population=1.0, ph=ph,
                source="input_structure",
                note="docked exactly as supplied; no protonation change applied",
            )
        ]
        return result

    if mode == "obabel_ph74":
        result.warnings.append(
            "obabel_ph74 re-assigns protonation at pH 7.4 and discards the input ionisation "
            "state; distinct charge states of the same scaffold collapse to one structure. "
            "Kept only for reproducing v0.1.0 runs."
        )
        predicted, reasoning = predicted_charge(mol, 7.4)
        built = _apply_charge(mol, 7.4)
        result.microstates = [
            Microstate(
                smiles=Chem.MolToSmiles(built) if built is not None else input_smiles,
                formal_charge=predicted if built is not None else input_charge,
                population=1.0, ph=7.4, source="obabel -p 7.4 (state reassigned downstream)",
                note="; ".join(reasoning) or "no ionisable group matched",
            )
        ]
        return result

    # molscrub_states, dimorphite_enum, open_speciation, and the fallback path for the
    # licensed backends: every one of them lands on the built-in estimator when its backend
    # could not answer, and the warning recorded by the caller says which one was asked.
    states = builtin_microstates(mol, window_pair)
    if not states:
        result.warnings.append(
            "no ionisable group matched the built-in table; the input state was kept"
        )
        states = [
            Microstate(
                smiles=input_smiles, formal_charge=input_charge, population=1.0, ph=ph,
                source="input_structure", note="no ionisable group matched",
            )
        ]
    result.microstates = states
    return result


def speciation_frame(results: Iterable[SpeciationResult]) -> pd.DataFrame:
    """Flatten speciation records into the ``ligand_speciation`` table."""
    rows = [row for result in results for row in result.as_rows()]
    return pd.DataFrame(rows)
