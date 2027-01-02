"""The claim-promotion gate: which claims the run's evidence supports, and which rule said so.

Why the rule ID is in the table
-------------------------------
A gate that answers yes or no is not reviewable. The thing a reader needs is *which rule fired*,
so they can disagree with the rule rather than with the verdict - and so that changing a rule
changes the table in a way a diff can show. Every row of ``claim_gate.csv`` therefore names the
rules that blocked it and the rules that cleared it, by ID.

The rules are deliberately few and deliberately blunt. They encode the things this package has
learned the hard way, each one traceable to an output that was once wrong:

``G1`` A claim needs a confirmation level, not just a score.
``G2`` A claim about a target needs a pocket.
``G3`` A claim needs the species to be in the stage's applicability domain.
``G4`` A claim must not rest on a pose that cannot exist.
``G5`` A claim must not rest on a stand-in value supplied for testing.
``G6`` A claim about an intact polymer cannot rest on a receptor score.
``G7`` A safety conclusion is not a regulatory clearance.

A gate decision is not a provenance and not a confirmation level: it is what those two, plus the
applicability domain, imply about one sentence somebody wants to put on a product. It lives in
its own table for that reason.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final

import pandas as pd

from insilico_derm.funnel.confirmation import (
    CONFIRMATION_LEVELS,
    Confirmation,
    at_least,
)
from insilico_derm.logging_utils import get_logger

LOG = get_logger(__name__)

#: Each rule: its ID, what it requires, and the sentence the report prints when it blocks.
GATE_RULES: Final[dict[str, str]] = {
    "G1": (
        "A claim needs a confirmation level at or above the configured minimum. A docking "
        "score alone orders a shortlist; it does not support a statement about an ingredient."
    ),
    "G2": (
        "A claim about a target needs a pocket. Where the grid box covers a protein-protein "
        "interface with no small-molecule site, the score reports surface complementarity and "
        "cannot be read as inhibition."
    ),
    "G3": (
        "A claim needs the species to be inside the applicability domain of the stage that "
        "produced the number. Outside it, the value is an extrapolation beyond the chemistry "
        "the model was built on."
    ),
    "G4": (
        "A claim must not rest on a pose that failed its plausibility checks. A ligand placed "
        "inside its receptor can score well because of the overlap."
    ),
    "G5": (
        "A claim must not rest on a stand-in value supplied to exercise a code path. Those "
        "rows carry result_source=fixture and are not evidence about any structure."
    ),
    "G6": (
        "A claim about an intact polymer or polyelectrolyte salt cannot rest on a receptor "
        "score. The screen is component-resolved and no number is attributed to the species as "
        "supplied."
    ),
    "G7": (
        "A structural-alert result is a screening proxy tagged IN_SILICO_ALERT. It is not a "
        "regulatory clearance and no wording derived from it may imply one."
    ),
}

#: The confirmation level a claim needs by default. Stage 2 rather than Stage 3 because Stage 3
#: depends on external tools most users will not have, and a gate nobody can ever pass teaches
#: nothing; it is raised through configuration where the evidence allows.
DEFAULT_MINIMUM_CONFIRMATION: Final[str] = "STAGE2_CONFIRMED"

#: Entity classes that may never carry a receptor-derived claim, whatever else is true.
NON_RECEPTOR_CLASSES: Final[frozenset[str]] = frozenset(
    {"polymer", "polyelectrolyte_salt"}
)


@dataclass(slots=True)
class ClaimDecision:
    """One candidate claim, the verdict on it, and the rules that decided it."""

    ligand: str
    target: str
    claim: str
    confirmation_level: str = "TRIAGE_ONLY"
    promoted: bool = False
    blocking_rules: list[str] = field(default_factory=list)
    satisfied_rules: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "ligand": self.ligand,
            "target": self.target,
            "claim": self.claim,
            "confirmation_level": self.confirmation_level,
            "promoted": self.promoted,
            "blocking_rules": ",".join(self.blocking_rules) or "none",
            "satisfied_rules": ",".join(self.satisfied_rules) or "none",
            "rule_text": " | ".join(GATE_RULES[r] for r in self.blocking_rules) or "",
            "notes": "; ".join(self.notes) or "none",
            "provenance": "NOT_APPLICABLE" if not self.promoted else "VINA_DOCKING",
        }


def _entity_classes(applicability: pd.DataFrame | None) -> dict[str, str]:
    if applicability is None or applicability.empty:
        return {}
    name = next(
        (c for c in ("species", "ligand", "ingredient") if c in applicability.columns), None
    )
    if name is None or "entity_class" not in applicability.columns:
        return {}
    return {
        str(getattr(row, name)): str(getattr(row, "entity_class", ""))
        for row in applicability.itertuples()
    }


def _tractability(targets: pd.DataFrame | None) -> dict[str, str]:
    if targets is None or targets.empty or "pocket_tractability" not in targets.columns:
        return {}
    name = next((c for c in ("target", "id") if c in targets.columns), None)
    if name is None:
        return {}
    return {
        str(getattr(row, name)): str(getattr(row, "pocket_tractability", ""))
        for row in targets.itertuples()
    }


def _fixture_backed(frames: Mapping[str, pd.DataFrame]) -> set[str]:
    """Ligands whose only Stage 2 or Stage 3 evidence came from a stand-in file."""
    out: set[str] = set()
    for frame in frames.values():
        if frame is None or frame.empty or "result_source" not in frame.columns:
            continue
        if "ligand" not in frame.columns:
            continue
        for ligand, group in frame.groupby("ligand"):
            sources = {str(s) for s in group["result_source"].dropna()}
            if sources and sources <= {"fixture"}:
                out.add(str(ligand))
    return out


def _out_of_domain(qsar: pd.DataFrame | None) -> set[str]:
    if qsar is None or qsar.empty or "ad_flag" not in qsar.columns:
        return set()
    if "ligand" not in qsar.columns:
        return set()
    out: set[str] = set()
    for ligand, group in qsar.groupby("ligand"):
        flags = {str(f) for f in group["ad_flag"].dropna()}
        if flags and "in" not in flags:
            out.add(str(ligand))
    return out


def _implausible(plausibility: pd.DataFrame | None) -> set[tuple[str, str]]:
    if plausibility is None or plausibility.empty:
        return set()
    if not {"ligand", "target"}.issubset(plausibility.columns):
        return set()
    checked: dict[tuple[str, str], bool] = {}
    for row in plausibility.itertuples():
        key = (str(row.ligand), str(row.target))
        checked[key] = checked.get(key, False) or bool(
            getattr(row, "pose_plausible", False)
        )
    return {key for key, passed in checked.items() if not passed}


def evaluate_claims(
    confirmations: Sequence[Confirmation],
    *,
    claim: str = "binds and modulates this target",
    minimum_confirmation: str = DEFAULT_MINIMUM_CONFIRMATION,
    applicability: pd.DataFrame | None = None,
    targets: pd.DataFrame | None = None,
    qsar: pd.DataFrame | None = None,
    plausibility: pd.DataFrame | None = None,
    fixture_frames: Mapping[str, pd.DataFrame] | None = None,
) -> list[ClaimDecision]:
    """Decide each candidate claim, recording every rule that fired.

    Every rule is evaluated, not short-circuited at the first block: a claim that fails three
    rules should say so, because fixing one of them will not promote it and a reader planning
    the next experiment needs to know that.
    """
    if minimum_confirmation not in CONFIRMATION_LEVELS:
        raise ValueError(
            f"unknown confirmation level {minimum_confirmation!r}; expected one of "
            f"{', '.join(CONFIRMATION_LEVELS)}"
        )
    classes = _entity_classes(applicability)
    tractability = _tractability(targets)
    fixtures = _fixture_backed(fixture_frames or {})
    outside = _out_of_domain(qsar)
    implausible = _implausible(plausibility)

    out: list[ClaimDecision] = []
    for confirmation in confirmations:
        decision = ClaimDecision(
            ligand=confirmation.ligand, target=confirmation.target, claim=claim,
            confirmation_level=confirmation.level,
        )

        if at_least(confirmation.level, minimum_confirmation):
            decision.satisfied_rules.append("G1")
        else:
            decision.blocking_rules.append("G1")
            decision.notes.append(
                f"confirmation is {confirmation.level}, below the required "
                f"{minimum_confirmation}"
            )

        pocket = tractability.get(confirmation.target, "")
        if pocket == "ppi_surface_patch":
            decision.blocking_rules.append("G2")
            decision.notes.append(
                f"{confirmation.target} is a protein-protein interface with no "
                f"small-molecule pocket"
            )
        elif pocket:
            decision.satisfied_rules.append("G2")

        if confirmation.ligand in outside:
            decision.blocking_rules.append("G3")
            decision.notes.append(
                "every external prediction for this species was outside the model's "
                "applicability domain"
            )
        elif confirmation.ligand in set(classes):
            decision.satisfied_rules.append("G3")

        if (confirmation.ligand, confirmation.target) in implausible:
            decision.blocking_rules.append("G4")
            decision.notes.append("no retained pose passed its plausibility checks")
        elif (confirmation.ligand, confirmation.target) not in implausible and plausibility \
                is not None and not plausibility.empty:
            decision.satisfied_rules.append("G4")

        if confirmation.ligand in fixtures:
            decision.blocking_rules.append("G5")
            decision.notes.append(
                "the only Stage 2 or Stage 3 evidence for this species came from a stand-in "
                "file supplied for testing"
            )

        entity = classes.get(confirmation.ligand, "")
        if entity in NON_RECEPTOR_CLASSES:
            decision.blocking_rules.append("G6")
            decision.notes.append(
                f"declared entity class {entity}: the screen is component-resolved and no "
                f"receptor score is attributed to the species as supplied"
            )

        decision.promoted = not decision.blocking_rules
        out.append(decision)
    return out


def claim_gate_frame(decisions: Sequence[ClaimDecision]) -> pd.DataFrame:
    """The ``claim_gate`` table."""
    rows = [d.as_dict() for d in decisions]
    return pd.DataFrame(rows) if rows else pd.DataFrame()


def gate_rule_frame() -> pd.DataFrame:
    """The ``claim_gate_rules`` table: the rule text itself, so the gate can be argued with."""
    return pd.DataFrame(
        [{"rule_id": rule, "requirement": text} for rule, text in GATE_RULES.items()]
    )


def gate_warnings(decisions: Sequence[ClaimDecision]) -> list[str]:
    """Sentences the report needs about what the gate did and did not let through."""
    out: list[str] = []
    if not decisions:
        return out
    promoted = [d for d in decisions if d.promoted]
    blocked = [d for d in decisions if not d.promoted]
    if not promoted:
        counts: dict[str, int] = {}
        for decision in blocked:
            for rule in decision.blocking_rules:
                counts[rule] = counts.get(rule, 0) + 1
        ranked = ", ".join(
            f"{rule} ({count})" for rule, count in sorted(counts.items(), key=lambda p: -p[1])
        )
        out.append(
            f"The claim gate promoted none of {len(decisions)} candidate claims. Rules that "
            f"blocked them, most often first: {ranked}. The rule text is in "
            f"tables/claim_gate_rules.csv; a blocked claim is a statement this run's evidence "
            f"does not reach, not a finding against the ingredient."
        )
    else:
        out.append(
            f"The claim gate promoted {len(promoted)} of {len(decisions)} candidate claims. "
            f"Promotion means the run's own rules found no reason to block the wording, not "
            f"that the claim is established: every promoted row still rests on the "
            f"confirmation level in its own column."
        )
    always = [d for d in blocked if "G6" in d.blocking_rules]
    if always:
        names = sorted({d.ligand for d in always})
        out.append(
            f"{len(names)} declared polymeric species ({', '.join(names[:4])}"
            f"{' and others' if len(names) > 4 else ''}) can carry no receptor-derived claim "
            f"under G6, whatever their scores. That is a property of the species, not an "
            f"outcome of this run, and re-running will not change it."
        )
    # G7 is a standing condition on wording rather than a per-row test, so it is stated once.
    out.append(
        "G7 stands over every row: a structural-alert result is a screening proxy tagged "
        "IN_SILICO_ALERT, never a regulatory clearance, and no wording derived from it may "
        "imply one."
    )
    return out
