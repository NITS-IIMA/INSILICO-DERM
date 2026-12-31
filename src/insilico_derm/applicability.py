"""Applicability-domain classification: which stages may speak about which species.

The problem this solves is concrete. A docking program, a Lipinski filter and a Potts-Guy
permeability correlation all accept any molecule you hand them and all return a number. None
of them refuses a polydisperse polyelectrolyte, and none of them warns you that the number is
meaningless. Chitosan salicylate and chitosan lactate are exactly that case: a polycationic
polysaccharide paired with a small organic anion, routinely written in ingredient lists as if
it were one compound.

This module assigns every input species an :class:`EntityClass` and, from that, a per-stage
verdict. Stages that are out of domain emit ``NOT_APPLICABLE`` with a reason instead of a
number. Classification is **declaration first**: an ``entity_type`` column in the ligand table
is authoritative, because the submitter knows what the species is meant to represent and no
descriptor can recover that intent. Inference is a conservative fallback, and it says so.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Final, Literal

import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors

from insilico_derm.logging_utils import get_logger

EntityClass = Literal[
    "small_molecule",
    "counter_ion",
    "repeat_unit",
    "oligomer",
    "polyelectrolyte_salt",
    "polymer",
    "reference",
    "unknown",
]

ENTITY_CLASSES: Final[tuple[str, ...]] = (
    "small_molecule",
    "counter_ion",
    "repeat_unit",
    "oligomer",
    "polyelectrolyte_salt",
    "polymer",
    "reference",
    "unknown",
)


LOG = get_logger(__name__)

#: Stage identifiers used across the pipeline.
STAGES: Final[tuple[str, ...]] = (
    "docking",
    "solvated_rescore",
    "ml_rescore",
    "admet",
    "penetration",
    "seepage",
    "markers",
    "surface_film",
    "safety_alerts",
)

#: Bos & Meinardi: solutes much above ~500 Da do not cross intact stratum corneum.
MW_500_RULE_DA: Final[float] = 500.0
#: Above this the molecule is outside any descriptor-based ADME/T or permeability model.
MW_DESCRIPTOR_DOMAIN_DA: Final[float] = 800.0
#: A glycosidic/amide repeat count at or above this is treated as an oligomer, not a monomer.
OLIGOMER_MIN_REPEATS: Final[int] = 2

_GLYCOSIDIC = Chem.MolFromSmarts("[CX4;R][OX2;!R][CX4;R]")
_AMINOSUGAR = Chem.MolFromSmarts("[NX3;H2,H3+][CX4;R][CX4;R][OX2;R]")


@dataclass(slots=True)
class DomainVerdict:
    """Whether one stage may report a number for one species, and why."""

    stage: str
    applicable: bool
    reason: str
    severity: Literal["ok", "caveat", "out_of_domain"] = "ok"

    def as_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "applicable": self.applicable,
            "severity": self.severity,
            "reason": self.reason,
        }


@dataclass(slots=True)
class SpeciesDomain:
    """The applicability profile of a single input species."""

    name: str
    entity_class: EntityClass
    basis: Literal["declared", "inferred"]
    mw: float
    formal_charge: int
    repeat_units: int
    notes: str = ""
    verdicts: dict[str, DomainVerdict] = field(default_factory=dict)

    @property
    def is_polymeric(self) -> bool:
        return self.entity_class in ("polymer", "polyelectrolyte_salt")

    def applicable(self, stage: str) -> bool:
        verdict = self.verdicts.get(stage)
        return True if verdict is None else verdict.applicable

    def reason(self, stage: str) -> str:
        verdict = self.verdicts.get(stage)
        return "" if verdict is None else verdict.reason

    def as_row(self) -> dict[str, Any]:
        row: dict[str, Any] = {
            "ligand": self.name,
            "entity_class": self.entity_class,
            "classification_basis": self.basis,
            "mw": round(self.mw, 3),
            "formal_charge": self.formal_charge,
            "repeat_units": self.repeat_units,
            "notes": self.notes,
        }
        for stage in STAGES:
            verdict = self.verdicts.get(stage)
            row[f"{stage}_applicable"] = bool(verdict.applicable) if verdict else True
            row[f"{stage}_reason"] = verdict.reason if verdict else ""
        row["provenance"] = "PREDICTED_RULE_BASED"
        return row


def count_repeat_units(mol: Chem.Mol) -> int:
    """Count glycosidic linkages, i.e. ring-O-ring bridges between saturated ring carbons.

    A monosaccharide scores 0, a disaccharide 1, and so on. This is deliberately narrow: it
    recognises the polysaccharide case this package was built around rather than pretending to
    be a general polymer detector.
    """
    if mol is None or _GLYCOSIDIC is None:
        return 0
    return len(mol.GetSubstructMatches(_GLYCOSIDIC))


def infer_entity_class(mol: Chem.Mol) -> tuple[EntityClass, str]:
    """Conservatively infer a class from structure alone.

    Returns the class and a note explaining the inference. Structure cannot tell you that a
    glucosamine ring was submitted to stand for a 200 kDa chain, so this never returns
    ``polymer`` or ``polyelectrolyte_salt``: those must be declared.
    """
    if mol is None:
        return "unknown", "the structure could not be parsed"
    mw = Descriptors.MolWt(mol)
    charge = Chem.GetFormalCharge(mol)
    links = count_repeat_units(mol)
    heavy = mol.GetNumHeavyAtoms()

    if links >= OLIGOMER_MIN_REPEATS:
        return "oligomer", f"{links} glycosidic linkages detected"
    if links == 1:
        return "oligomer", "one glycosidic linkage detected (dimer)"
    if charge != 0 and heavy <= 16:
        return "counter_ion", (
            f"small ({heavy} heavy atoms) and formally charged ({charge:+d})"
        )
    if mw > MW_DESCRIPTOR_DOMAIN_DA:
        return "unknown", (
            f"MW {mw:.0f} Da is outside the descriptor domain; declare entity_type explicitly"
        )
    return "small_molecule", f"MW {mw:.0f} Da, {heavy} heavy atoms, charge {charge:+d}"


def _verdicts(entity_class: EntityClass, mw: float) -> dict[str, DomainVerdict]:
    """Per-stage verdicts for a class. One table, so the policy is auditable in one place."""
    v: dict[str, DomainVerdict] = {}

    def add(stage: str, applicable: bool, reason: str,
            severity: Literal["ok", "caveat", "out_of_domain"] = "ok") -> None:
        v[stage] = DomainVerdict(stage, applicable, reason, severity)

    polymeric = entity_class in ("polymer", "polyelectrolyte_salt")

    if polymeric:
        poly = (
            "a polydisperse polymer has no single structure, no single molecular weight and "
            "cannot be posed in a grid box; screen its repeat unit and counter-ion instead"
        )
        add("docking", False, poly, "out_of_domain")
        add("solvated_rescore", False, "no pose to rescore: " + poly, "out_of_domain")
        add("ml_rescore", False, "no docking score to rescore: " + poly, "out_of_domain")
        add("admet", False,
            "descriptor rules (Lipinski, Veber, Egan) were derived for drug-like small "
            "molecules and return a verdict with no content for a polymer", "out_of_domain")
        add("penetration", False,
            "the Potts-Guy correlation is fitted on small neutral solutes; intact stratum "
            "corneum excludes a polymer of this size regardless of lipophilicity",
            "out_of_domain")
        add("seepage", True,
            "modelled as surface-retained: the polyelectrolyte exclusion branch is used, so "
            "no trans-barrier flux is reported", "caveat")
        add("markers", False,
            "the Hill surrogate needs a docking-derived Ki, which does not exist here",
            "out_of_domain")
        add("surface_film", True,
            "the film layer is the stage built for this class", "ok")
        add("safety_alerts", True,
            "substructure alerts can be evaluated, but they cannot cover size- or "
            "charge-density-driven hazards such as polycation membrane interaction",
            "caveat")
        return v

    if entity_class in ("repeat_unit", "oligomer"):
        carry = (
            "describes the free species, not the polymer: affinity does not scale additively "
            "with chain length and multivalent avidity is outside the model"
        )
        add("docking", True, carry, "caveat")
        add("solvated_rescore", True, carry, "caveat")
        add("ml_rescore", True,
            "chemically unlike the aromatic training set; treat as a consistency check",
            "caveat")
        add("admet", False,
            "an ADME/T verdict on one repeat unit describes the free monomer and must not be "
            "read as a property of the polymer", "out_of_domain")
        add("penetration", False,
            "a permeability estimate for the free monomer does not describe the polymer it "
            "was taken from", "out_of_domain")
        add("seepage", True, carry, "caveat")
        add("markers", False,
            "marker modulation inherits the repeat-unit caveat and would be read as a "
            "property of the ingredient", "out_of_domain")
        add("surface_film", False,
            "film formation is a bulk property of the chain, not of one unit", "out_of_domain")
        add("safety_alerts", True, "substructure alerts apply to the unit as drawn", "ok")
        return v

    # small_molecule, counter_ion, reference, unknown
    oversized = mw > MW_DESCRIPTOR_DOMAIN_DA
    add("docking", True, "ordinary small molecule" if not oversized else
        f"MW {mw:.0f} Da; docking is still defined but sampling is harder",
        "ok" if not oversized else "caveat")
    add("solvated_rescore", True, "pose available for implicit-solvent rescoring")
    add("ml_rescore", True, "inside the descriptor domain of the rescorer")
    add("admet", not oversized,
        "inside the drug-like descriptor domain" if not oversized else
        f"MW {mw:.0f} Da is outside the domain the ADME/T rules were derived on",
        "ok" if not oversized else "out_of_domain")
    add("penetration", not oversized,
        "inside the Potts-Guy domain" if not oversized else
        f"MW {mw:.0f} Da is outside the Potts-Guy fitting domain",
        "ok" if not oversized else "out_of_domain")
    add("seepage", True, "modelled through the full compartment stack")
    add("markers", True, "docking-derived Ki available for the Hill surrogate")
    add("surface_film", False,
        "film formation is a bulk polyelectrolyte property; a small molecule has none",
        "out_of_domain")
    add("safety_alerts", True, "substructure alerts apply")
    if entity_class == "unknown":
        for verdict in v.values():
            verdict.severity = "caveat" if verdict.applicable else verdict.severity
            verdict.reason = (
                "entity class could not be established; declare entity_type. " + verdict.reason
            )
    return v


def classify_species(
    name: str,
    mol: Chem.Mol,
    declared: str | None = None,
) -> SpeciesDomain:
    """Classify one species and attach its per-stage verdicts."""
    declared_clean = (declared or "").strip().lower().replace("-", "_").replace(" ", "_")
    if declared_clean in ENTITY_CLASSES:
        entity_class: EntityClass = declared_clean  # type: ignore[assignment]
        basis: Literal["declared", "inferred"] = "declared"
        note = "entity_type supplied with the ligand"
    else:
        if declared_clean:
            entity_class, note = infer_entity_class(mol)
            note = f"entity_type {declared!r} is not a known class, inferred instead: {note}"
        else:
            entity_class, note = infer_entity_class(mol)
        basis = "inferred"

    mw = float(Descriptors.MolWt(mol)) if mol is not None else float("nan")
    charge = int(Chem.GetFormalCharge(mol)) if mol is not None else 0
    links = count_repeat_units(mol) if mol is not None else 0
    domain = SpeciesDomain(
        name=name, entity_class=entity_class, basis=basis, mw=mw,
        formal_charge=charge, repeat_units=links, notes=note,
    )
    domain.verdicts = _verdicts(entity_class, mw)
    return domain


def classify_ligands(
    ligands: Iterable[Any],
    declarations: Mapping[str, str] | None = None,
) -> dict[str, SpeciesDomain]:
    """Classify a whole ligand set, honouring declared ``entity_type`` metadata.

    ``declarations`` overrides anything found on the ligand's own metadata mapping, so a CLI
    flag or a config block can correct a mislabelled input file without editing it.
    """
    declared_map = dict(declarations or {})
    out: dict[str, SpeciesDomain] = {}
    for lig in ligands:
        name = getattr(lig, "name", str(lig))
        meta = getattr(lig, "metadata", {}) or {}
        declared = declared_map.get(name)
        if declared is None:
            for key in ("entity_type", "entity_class", "species_type"):
                value = meta.get(key)
                if value:
                    declared = str(value)
                    break
        mol = getattr(lig, "mol", None)
        if mol is None:
            LOG.warning(
                "%s has no structure, so its applicability cannot be assessed; it is treated "
                "as unknown and every stage reports NOT_APPLICABLE for it", name
            )
            out[name] = SpeciesDomain(
                name=name, entity_class="unknown", basis="inferred", mw=float("nan"),
                formal_charge=0, repeat_units=0,
                notes="no structure was supplied for this species",
                verdicts=_verdicts("unknown", float("nan")),
            )
            continue
        out[name] = classify_species(name, mol, declared)
    return out


def applicability_frame(domains: Mapping[str, SpeciesDomain]) -> pd.DataFrame:
    """The applicability scorecard, one row per species."""
    if not domains:
        return pd.DataFrame()
    return pd.DataFrame([d.as_row() for d in domains.values()])


def filter_for_stage(
    frame: pd.DataFrame,
    domains: Mapping[str, SpeciesDomain],
    stage: str,
    *,
    ligand_column: str = "ligand",
) -> pd.DataFrame:
    """Blank out-of-domain rows for ``stage`` rather than dropping them.

    Dropping a row would make an out-of-domain species look as though it had never been
    submitted. Instead the numeric columns are set to NA and the row is tagged
    ``NOT_APPLICABLE`` with the reason, so the species stays visible in the table and the
    refusal is explicit.
    """
    if frame.empty or ligand_column not in frame.columns:
        return frame
    out = frame.copy()
    mask = out[ligand_column].map(
        lambda n: not domains[n].applicable(stage) if n in domains else False
    ).astype(bool)
    if not mask.any():
        return out
    # Blanking covers booleans as well as numbers: a pass/fail verdict on a species the
    # stage does not apply to is as misleading as a number, and a bool column cannot hold
    # NA, so it is widened to object first rather than silently left as False.
    blankable = [
        c for c in out.columns
        if c != ligand_column
        and (pd.api.types.is_numeric_dtype(out[c]) or pd.api.types.is_bool_dtype(out[c]))
    ]
    for column in blankable:
        if pd.api.types.is_bool_dtype(out[column]):
            out[column] = out[column].astype("object")
        out.loc[mask, column] = pd.NA
    out.loc[mask, "provenance"] = "NOT_APPLICABLE"
    out.loc[mask, "not_applicable_reason"] = out.loc[mask, ligand_column].map(
        lambda n: domains[n].reason(stage)
    )
    return out


def scope_matrix(domains: Mapping[str, SpeciesDomain]) -> pd.DataFrame:
    """Species x stage applicability badges for the combined executive summary."""
    if not domains:
        return pd.DataFrame()
    rows = []
    for name, domain in domains.items():
        row: dict[str, Any] = {"ligand": name, "entity_class": domain.entity_class}
        for stage in STAGES:
            verdict = domain.verdicts.get(stage)
            if verdict is None:
                row[stage] = "applicable"
            elif not verdict.applicable:
                row[stage] = "not applicable"
            elif verdict.severity == "caveat":
                row[stage] = "applicable, with caveats"
            else:
                row[stage] = "applicable"
        rows.append(row)
    return pd.DataFrame(rows)
