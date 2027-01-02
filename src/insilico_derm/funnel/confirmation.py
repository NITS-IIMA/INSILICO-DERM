"""The confirmation axis: how far a row was confirmed, kept apart from where it came from.

Why this is not a provenance tag
--------------------------------
A triaged docking row needs to say two things at once: the number came from Vina, *and* nothing
has yet confirmed it. One tag per row cannot express both, and bolting ``TRIAGE_ONLY`` into the
provenance vocabulary would force a choice between them - which in practice means the origin
wins and the reader is left to guess whether anything checked it.

So origin stays in ``provenance`` and confirmation lives here, on its own ordered axis, joined
into the master summary as its own column. The two are independent: a ``VINA_DOCKING`` row can
be ``STAGE3_CONFIRMED`` and a ``QSAR_IMPORTED`` row can be ``TRIAGE_ONLY``.

What each level means
---------------------
The levels are evidence about a *row*, not a quality score for a molecule, and each one names
the check that produced it rather than a feeling about strength:

``TRIAGE_ONLY``
    One empirical scoring function ranked this pose and nothing else has looked at it. This is
    the default and it is where most rows stay: it is not a criticism, it is the state of the
    evidence.
``STAGE2_CONFIRMED``
    A second, independent scoring function agreed about the same geometry *and* the geometry
    survived a plausibility check. Both, because a pose that interpenetrates its receptor can
    score well under two functions for the same wrong reason.
``STAGE3_CONFIRMED``
    An external tool with its own training data agreed, and placed the structure inside its
    applicability domain. An out-of-domain agreement confirms nothing.
``MEASURED``
    Somebody measured *this*: the affinity of this ligand for this target. It is the only level
    that is not a model agreeing with a model, which is why it sits above the other three
    rather than alongside them, and nothing this package computes can reach it.

    It is reached only by importing a measured affinity for the pair. A measurement at another
    endpoint - a marker ELISA, a TEWL reading, a Franz-cell flux - does not reach it, however
    good the data: it measures what the ingredient does, not whether it binds this receptor.
    Those measurements are recorded in the evidence column as cross-references, because they
    matter to the reader, and they are deliberately not allowed to raise the level.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final, Literal

import pandas as pd

from insilico_derm.logging_utils import get_logger

LOG = get_logger(__name__)

ConfirmationLevel = Literal[
    "TRIAGE_ONLY", "STAGE2_CONFIRMED", "STAGE3_CONFIRMED", "MEASURED"
]

#: The axis, weakest first. Order is load-bearing: :func:`strongest` compares by index, and the
#: report sorts by it.
CONFIRMATION_LEVELS: Final[tuple[str, ...]] = (
    "TRIAGE_ONLY", "STAGE2_CONFIRMED", "STAGE3_CONFIRMED", "MEASURED",
)

#: What each level is evidence of, for the report's legend.
CONFIRMATION_LEGEND: Final[dict[str, str]] = {
    "TRIAGE_ONLY": (
        "One empirical scoring function ranked this pose and nothing else has examined it. "
        "Sufficient to order a shortlist, not to support a claim about the ingredient."
    ),
    "STAGE2_CONFIRMED": (
        "A second, independent scoring function agreed about the same geometry and the "
        "geometry passed its plausibility checks. Still two models agreeing with each other, "
        "about a pose neither of them observed."
    ),
    "STAGE3_CONFIRMED": (
        "An external tool with its own training data agreed, with the structure inside that "
        "tool's applicability domain. The strongest level reachable without a measurement."
    ),
    "MEASURED": (
        "This interaction itself was measured. The only level that is not a model agreeing "
        "with a model, and the only one nothing in this package can compute: it is reached by "
        "importing a measured affinity for the pair. A measurement at another endpoint is "
        "recorded as a cross-reference and does not reach it."
    ),
}

#: Disagreement beyond this, in kcal/mol, means the second function did not agree.
DEFAULT_AGREEMENT_KCAL_MOL: Final[float] = 2.0


def strongest(levels: Sequence[str]) -> str:
    """The strongest level in ``levels``, or ``TRIAGE_ONLY`` for an empty or unknown set.

    An unrecognised level is ignored rather than ranked: a typo silently sorting above
    ``MEASURED`` would promote a claim on the strength of a misspelling.
    """
    known = [level for level in levels if level in CONFIRMATION_LEVELS]
    unknown = sorted({level for level in levels if level not in CONFIRMATION_LEVELS})
    if unknown:
        LOG.warning(
            "ignoring unrecognised confirmation level(s) %s; expected one of %s",
            ", ".join(unknown), ", ".join(CONFIRMATION_LEVELS),
        )
    if not known:
        return "TRIAGE_ONLY"
    return max(known, key=CONFIRMATION_LEVELS.index)


def at_least(level: str, minimum: str) -> bool:
    """True when ``level`` is at or above ``minimum`` on the axis."""
    for name in (level, minimum):
        if name not in CONFIRMATION_LEVELS:
            raise ValueError(
                f"unknown confirmation level {name!r}; expected one of "
                f"{', '.join(CONFIRMATION_LEVELS)}"
            )
    return CONFIRMATION_LEVELS.index(level) >= CONFIRMATION_LEVELS.index(minimum)


@dataclass(slots=True)
class Confirmation:
    """One (ligand, target) pair's confirmation state and the evidence behind it."""

    ligand: str
    target: str
    level: ConfirmationLevel = "TRIAGE_ONLY"
    evidence: list[str] = field(default_factory=list)
    blockers: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "ligand": self.ligand,
            "target": self.target,
            "confirmation_level": self.level,
            "confirmation_evidence": "; ".join(self.evidence) or "none",
            "confirmation_blockers": "; ".join(self.blockers) or "none",
        }


def _pairs(frame: pd.DataFrame) -> set[tuple[str, str]]:
    if frame.empty or not {"ligand", "target"}.issubset(frame.columns):
        return set()
    return {
        (str(row.ligand), str(row.target))
        for row in frame[["ligand", "target"]].drop_duplicates().itertuples()
    }


def _stage2_state(
    orthogonal: pd.DataFrame,
    plausibility: pd.DataFrame,
    *,
    agreement_kcal_mol: float,
) -> dict[tuple[str, str], tuple[bool, list[str], list[str]]]:
    """Per pair: did a second function agree, and did the geometry survive its checks?

    Both are required. A pose that interpenetrates its receptor can score well under two
    functions for the same wrong reason, so agreement about an implausible geometry is
    agreement about an artefact.
    """
    out: dict[tuple[str, str], tuple[bool, list[str], list[str]]] = {}
    agreed: dict[tuple[str, str], list[str]] = {}
    disagreed: dict[tuple[str, str], list[str]] = {}
    if not orthogonal.empty and {"ligand", "target", "status"}.issubset(orthogonal.columns):
        for row in orthogonal.itertuples():
            key = (str(row.ligand), str(row.target))
            if str(getattr(row, "status", "")) != "ok":
                continue
            delta = getattr(row, "delta_vs_docking_kcal_mol", None)
            function = str(getattr(row, "scoring_function", "a second function"))
            if delta is None or pd.isna(delta):
                continue
            if abs(float(delta)) <= agreement_kcal_mol:
                agreed.setdefault(key, []).append(
                    f"{function} agreed within {abs(float(delta)):.1f} kcal/mol"
                )
            else:
                disagreed.setdefault(key, []).append(
                    f"{function} differed by {float(delta):+.1f} kcal/mol"
                )

    plausible: dict[tuple[str, str], bool] = {}
    implausible_reason: dict[tuple[str, str], str] = {}
    if not plausibility.empty and {"ligand", "target"}.issubset(plausibility.columns):
        for row in plausibility.itertuples():
            key = (str(row.ligand), str(row.target))
            passed = bool(getattr(row, "pose_plausible", False))
            # Any checked pose for the pair passing is enough, because the ranked poses are
            # alternatives for the same complex and one plausible geometry is what Stage 3
            # would go on to examine.
            plausible[key] = plausible.get(key, False) or passed
            if not passed:
                failed = str(getattr(row, "failed_checks", "") or "")
                if failed and failed != "none":
                    implausible_reason[key] = failed

    for key in set(agreed) | set(disagreed) | set(plausible):
        evidence = list(agreed.get(key, []))
        blockers = list(disagreed.get(key, []))
        if key in plausible:
            if plausible[key]:
                evidence.append("the pose passed its plausibility checks")
            else:
                blockers.append(
                    f"no retained pose passed its plausibility checks"
                    f"{' (' + implausible_reason[key] + ')' if key in implausible_reason else ''}"
                )
        confirmed = bool(agreed.get(key)) and plausible.get(key, False)
        if agreed.get(key) and key not in plausible:
            blockers.append(
                "a second function agreed but no plausibility check was run on the geometry"
            )
        out[key] = (confirmed, evidence, blockers)
    return out


def _stage3_state(
    qsar: pd.DataFrame, dossiers: pd.DataFrame
) -> dict[str, tuple[bool, list[str], list[str]]]:
    """Per ligand: did an external tool agree from inside its applicability domain?

    Keyed by ligand, not by pair: an external QSAR prediction is about a structure and an
    endpoint, never about a particular receptor, so spreading it across that ligand's targets
    is the only honest join - and it is why Stage 3 cannot, on its own, confirm a claim about
    one target.
    """
    out: dict[str, tuple[bool, list[str], list[str]]] = {}
    evidence: dict[str, list[str]] = {}
    blockers: dict[str, list[str]] = {}
    confirmed: dict[str, bool] = {}

    if not qsar.empty and "ligand" in qsar.columns:
        for row in qsar.itertuples():
            ligand = str(row.ligand)
            source = str(getattr(row, "qsar_source", "an external tool"))
            usable = bool(getattr(row, "usable_for_claim", False))
            ad_flag = str(getattr(row, "ad_flag", "unknown"))
            if usable:
                confirmed[ligand] = True
                evidence.setdefault(ligand, []).append(
                    f"{source} answered from inside its applicability domain"
                )
            elif ad_flag == "out":
                blockers.setdefault(ligand, []).append(
                    f"{source} placed this structure outside its applicability domain"
                )
            elif ad_flag == "unknown":
                blockers.setdefault(ligand, []).append(
                    f"{source} gave no applicability-domain verdict"
                )

    if not dossiers.empty and "ligand" in dossiers.columns:
        for row in dossiers.itertuples():
            ligand = str(row.ligand)
            source = str(getattr(row, "external_source", "an expert system"))
            in_domain = getattr(row, "external_in_domain", None)
            if in_domain is False:
                blockers.setdefault(ligand, []).append(
                    f"{source} reported this structure outside its domain"
                )
                continue
            confirmed[ligand] = True
            evidence.setdefault(ligand, []).append(f"{source} returned a determination")

    for ligand in set(evidence) | set(blockers) | set(confirmed):
        out[ligand] = (
            confirmed.get(ligand, False),
            evidence.get(ligand, []),
            blockers.get(ligand, []),
        )
    return out


def _measured_ligands(calibrations: Mapping[str, pd.DataFrame]) -> dict[str, list[str]]:
    """Ligands with a measured value somewhere in the run, and where it came from."""
    out: dict[str, list[str]] = {}
    for name, frame in calibrations.items():
        if frame is None or frame.empty:
            continue
        column = next(
            (c for c in ("ingredient", "ligand", "Ingredient") if c in frame.columns), None
        )
        if column is None:
            continue
        measured_columns = [
            c for c in frame.columns
            if "measured" in str(c).lower() or "observed" in str(c).lower()
        ]
        for row in frame.itertuples():
            ligand = str(getattr(row, column, "") or "")
            if not ligand:
                continue
            if measured_columns and all(
                pd.isna(getattr(row, str(c), None)) for c in measured_columns
            ):
                continue
            out.setdefault(ligand, []).append(f"measured data in {name}")
    return out


def classify_confirmation(
    *,
    docking: pd.DataFrame,
    orthogonal: pd.DataFrame | None = None,
    plausibility: pd.DataFrame | None = None,
    qsar: pd.DataFrame | None = None,
    dossiers: pd.DataFrame | None = None,
    calibrations: Mapping[str, pd.DataFrame] | None = None,
    agreement_kcal_mol: float = DEFAULT_AGREEMENT_KCAL_MOL,
) -> list[Confirmation]:
    """Derive a confirmation level for every (ligand, target) pair the run produced.

    Every pair in ``docking`` gets a row, including those nothing confirmed: a pair that
    vanished because no later stage reached it would read as though it had never been screened.
    Levels are not assumed to nest - a pair can be confirmed at Stage 3 without Stage 2 having
    run, which is ordinary when an external prediction exists and no second scoring function
    was configured - so the level is the strongest that was actually earned, and the evidence
    column says which.
    """
    pairs = sorted(_pairs(docking))
    if not pairs:
        return []
    stage2 = _stage2_state(
        orthogonal if orthogonal is not None else pd.DataFrame(),
        plausibility if plausibility is not None else pd.DataFrame(),
        agreement_kcal_mol=agreement_kcal_mol,
    )
    stage3 = _stage3_state(
        qsar if qsar is not None else pd.DataFrame(),
        dossiers if dossiers is not None else pd.DataFrame(),
    )
    measured = _measured_ligands(calibrations or {})

    out: list[Confirmation] = []
    for ligand, target in pairs:
        evidence: list[str] = []
        blockers: list[str] = []
        earned = ["TRIAGE_ONLY"]

        confirmed2, evidence2, blockers2 = stage2.get((ligand, target), (False, [], []))
        evidence.extend(evidence2)
        blockers.extend(blockers2)
        if confirmed2:
            earned.append("STAGE2_CONFIRMED")

        confirmed3, evidence3, blockers3 = stage3.get(ligand, (False, [], []))
        evidence.extend(evidence3)
        blockers.extend(blockers3)
        if confirmed3:
            earned.append("STAGE3_CONFIRMED")

        if ligand in measured:
            # A measurement confirms a row only when it measures that row's claim. The
            # calibration tables hold marker ELISA, TEWL and Franz-cell data: measurements of
            # what the ingredient *does*, at an endpoint that is not this receptor. Promoting
            # a docking pair to MEASURED on the strength of them would put the axis's top
            # level - the one level that is not a model agreeing with a model - behind a
            # number about a different question entirely. So it is recorded as a
            # cross-reference and the level is left where the binding evidence put it.
            evidence.extend(
                f"{note} (a different endpoint, not a measurement of this interaction)"
                for note in measured[ligand]
            )

        out.append(
            Confirmation(
                ligand=ligand, target=target,
                level=strongest(earned),  # type: ignore[arg-type]
                evidence=evidence, blockers=blockers,
            )
        )
    return out


def confirmation_frame(confirmations: Sequence[Confirmation]) -> pd.DataFrame:
    """The ``confirmation_levels`` table."""
    rows = [c.as_dict() for c in confirmations]
    return pd.DataFrame(rows) if rows else pd.DataFrame()


def join_confirmation(
    summary: pd.DataFrame,
    confirmations: Sequence[Confirmation],
    *,
    ligand_column: str = "Ingredient",
    target_column: str = "Target (PDB)",
) -> pd.DataFrame:
    """Left-join the axis into the master summary, keeping every summary row.

    A left join, deliberately: a summary row with no confirmation record still belongs in the
    summary, and it is labelled ``TRIAGE_ONLY`` rather than left blank, because a blank in this
    column is the one thing a reader would most readily misread as "fine".

    The summary's target cell carries the PDB code in brackets, so the join is on the target
    name parsed back out of it rather than on the rendered string.
    """
    if summary.empty:
        return summary
    missing = [c for c in (ligand_column, target_column) if c not in summary.columns]
    if missing:
        # Saying so rather than joining nothing: a silent miss labels every row TRIAGE_ONLY,
        # which looks like a cautious result and is in fact the axis not working at all.
        LOG.warning(
            "master summary has no %s column; the confirmation axis was not joined",
            " or ".join(missing),
        )
        return summary

    lookup = {(c.ligand, c.target): c for c in confirmations}
    levels: list[str] = []
    evidence: list[str] = []
    blockers: list[str] = []
    # Read the columns directly rather than through ``itertuples``: that renames any column
    # whose header is not a Python identifier to a positional ``_2``, so "Target (PDB)" would
    # be fetched as a missing attribute and every row would silently fall through to the
    # default. The one failure mode here that reads as correct is the one that is wrong.
    for ligand_value, target_value in zip(
        summary[ligand_column], summary[target_column], strict=True
    ):
        ligand = str(ligand_value or "")
        target = str(target_value or "").split(" (")[0].strip()
        found = lookup.get((ligand, target))
        levels.append(found.level if found else "TRIAGE_ONLY")
        evidence.append("; ".join(found.evidence) if found and found.evidence else "none")
        blockers.append("; ".join(found.blockers) if found and found.blockers else "none")
    out = summary.copy()
    out["confirmation_level"] = levels
    out["confirmation_evidence"] = evidence
    out["confirmation_blockers"] = blockers
    return out


def confirmation_warnings(confirmations: Sequence[Confirmation]) -> list[str]:
    """Sentences the report needs about how far the run's rows were actually confirmed."""
    out: list[str] = []
    if not confirmations:
        return out
    counts = dict.fromkeys(CONFIRMATION_LEVELS, 0)
    for confirmation in confirmations:
        counts[confirmation.level] += 1
    total = len(confirmations)
    triage = counts["TRIAGE_ONLY"]
    if triage == total:
        out.append(
            f"All {total} ingredient-target rows are TRIAGE_ONLY: one empirical scoring "
            f"function ranked them and nothing else examined them. That is enough to order a "
            f"shortlist and not enough to support a claim about any ingredient."
        )
    elif triage:
        out.append(
            f"{triage} of {total} ingredient-target rows remain TRIAGE_ONLY, with "
            f"{counts['STAGE2_CONFIRMED']} confirmed at Stage 2, "
            f"{counts['STAGE3_CONFIRMED']} at Stage 3 and {counts['MEASURED']} carrying "
            f"measured data. Confirmation is a property of the row, not of the ingredient."
        )
    if not counts["MEASURED"]:
        out.append(
            "No row in this run reaches MEASURED. Every confirmation here is one model "
            "agreeing with another model about a pose neither of them observed."
        )
    return out
