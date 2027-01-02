"""The funnel and provenance matrix: which stage reached which species, and what it produced.

This is the table to read first when a screen covers anything awkward. A species that was out of
domain for a stage, or that a stage never reached, is visible here as a labelled cell rather than
as an absence from some other table - and an absence is what a reader will otherwise interpret as
"nothing to report".

Each cell says one of four things, and the difference between them matters more than any number
in the run:

``reached``
    The stage ran and produced an output for this species.
``withheld``
    The stage ran and deliberately declined, because the species is outside its domain or the
    evidence was too thin to report. The reason travels with the cell.
``not_run``
    The stage was not enabled for this run. Nothing is implied about the species.
``no_output``
    The stage was enabled and reached this species but produced nothing, which is usually a
    failure and is never a negative result.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Final

import pandas as pd

from insilico_derm.funnel.confirmation import Confirmation
from insilico_derm.logging_utils import get_logger

LOG = get_logger(__name__)

CELL_STATES: Final[tuple[str, ...]] = ("reached", "withheld", "not_run", "no_output")

#: The stages the matrix reports, in funnel order, with the table each one writes.
FUNNEL_STAGES: Final[tuple[tuple[str, str], ...]] = (
    ("speciation", "ligand_speciation"),
    ("docking", "docking_affinity_matrix"),
    ("stage2_rescoring", "orthogonal_rescoring"),
    ("stage2_pose_checks", "pose_plausibility"),
    ("stage2_cnn", "cnn_rescoring"),
    ("solvated_rescoring", "solvated_rescoring"),
    ("penetration", "skin_penetration"),
    ("markers", "marker_predictions"),
    ("safety_alerts", "safety_scorecard"),
    ("qsar_import", "qsar_predictions"),
    ("toxtree", "toxtree_cramer"),
    ("qsar_toolbox", "qsar_toolbox_records"),
    ("surface_film", "surface_film_scorecard"),
    ("seepage", "seepage_depth_profile"),
)

_NAME_COLUMNS: Final[tuple[str, ...]] = (
    "ligand", "ingredient", "species", "Ingredient", "name",
)


def _names_in(frame: pd.DataFrame) -> tuple[set[str], str | None]:
    for column in _NAME_COLUMNS:
        if column in frame.columns:
            return {str(v) for v in frame[column].dropna()}, column
    return set(), None


def _withheld_reason(frame: pd.DataFrame, column: str, species: str) -> str:
    """The reason a stage gave for declining this species, where it recorded one."""
    reason_columns = [
        c for c in frame.columns
        if str(c).lower() in {"reason", "skip_reason", "withheld_reason", "status_reason"}
    ]
    if not reason_columns:
        return ""
    rows = frame[frame[column].astype(str) == species]
    for candidate in reason_columns:
        values = [str(v) for v in rows[candidate].dropna() if str(v) not in ("", "none")]
        if values:
            return values[0]
    return ""


def _cell_state(frame: pd.DataFrame | None, species: str) -> tuple[str, str]:
    """Classify one species' cell for one stage."""
    if frame is None:
        return "not_run", ""
    if frame.empty:
        return "no_output", "the stage was enabled but wrote an empty table"
    names, column = _names_in(frame)
    if column is None:
        # A stage whose table is not keyed by species, e.g. a per-target benchmark. It ran, and
        # saying "reached" for a species it does not name would be an invention.
        return "not_run", "this stage's output is not keyed by species"
    if species not in names:
        return "no_output", "the stage ran but produced no row for this species"
    rows = frame[frame[column].astype(str) == species]
    if "status" in rows.columns:
        statuses = {str(s) for s in rows["status"].dropna()}
        if statuses and not (statuses & {"ok"}):
            return "withheld", _withheld_reason(frame, column, species) or "; ".join(
                sorted(statuses)
            )
    if "provenance" in rows.columns:
        provenances = {str(p) for p in rows["provenance"].dropna()}
        if provenances == {"NOT_APPLICABLE"}:
            return "withheld", (
                _withheld_reason(frame, column, species)
                or "the stage reported this species as out of scope"
            )
    return "reached", ""


def funnel_matrix(
    species: Sequence[str],
    tables: Mapping[str, pd.DataFrame],
    *,
    enabled_stages: Sequence[str] | None = None,
) -> pd.DataFrame:
    """One row per species, one column per funnel stage, each cell a state and its reason.

    ``enabled_stages`` names the stages this run switched on. A stage absent from it is
    ``not_run`` rather than ``no_output``, which is the difference between "we did not ask" and
    "we asked and got nothing" - and conflating them is how a disabled stage comes to read as a
    negative result.
    """
    if not species:
        return pd.DataFrame()
    enabled = set(enabled_stages) if enabled_stages is not None else None
    rows: list[dict[str, str]] = []
    for name in species:
        row: dict[str, str] = {"species": str(name)}
        for stage, table in FUNNEL_STAGES:
            if enabled is not None and stage not in enabled:
                row[stage] = "not_run"
                continue
            frame = tables.get(table)
            state, reason = _cell_state(frame, str(name))
            row[stage] = state
            if reason:
                row[f"{stage}_reason"] = reason
        rows.append(row)
    frame = pd.DataFrame(rows)
    ordered = ["species"]
    for stage, _ in FUNNEL_STAGES:
        ordered.append(stage)
        if f"{stage}_reason" in frame.columns:
            ordered.append(f"{stage}_reason")
    return frame[[c for c in ordered if c in frame.columns]]


def provenance_matrix(tables: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Which provenance tags each table actually emitted, and how many rows carry each.

    Worth its own table because a tag that never appears is as informative as one that does: a
    run with no ``RESCORED_SOLVATED`` row did not rescore anything, whatever the configuration
    said, and a run with nothing but ``NOT_APPLICABLE`` in a table produced no usable output
    from that stage at all.
    """
    rows: list[dict[str, object]] = []
    for name, frame in sorted(tables.items()):
        if frame is None or frame.empty or "provenance" not in frame.columns:
            continue
        counts = frame["provenance"].astype(str).value_counts()
        for tag, count in counts.items():
            rows.append({"table": name, "provenance": str(tag), "rows": int(count)})
    return pd.DataFrame(rows) if rows else pd.DataFrame()


def funnel_summary(confirmations: Sequence[Confirmation]) -> pd.DataFrame:
    """How many ingredient-target rows sit at each confirmation level: the funnel's shape."""
    if not confirmations:
        return pd.DataFrame()
    from insilico_derm.funnel.confirmation import CONFIRMATION_LEGEND, CONFIRMATION_LEVELS

    counts = dict.fromkeys(CONFIRMATION_LEVELS, 0)
    for confirmation in confirmations:
        counts[confirmation.level] += 1
    total = len(confirmations)
    return pd.DataFrame(
        [
            {
                "confirmation_level": level,
                "rows": counts[level],
                "percent_of_rows": round(100.0 * counts[level] / total, 1),
                "what_it_means": CONFIRMATION_LEGEND[level],
            }
            for level in CONFIRMATION_LEVELS
        ]
    )


def matrix_warnings(matrix: pd.DataFrame) -> list[str]:
    """Sentences the report needs about stages that withheld or produced nothing."""
    out: list[str] = []
    if matrix.empty:
        return out
    stages = [stage for stage, _ in FUNNEL_STAGES if stage in matrix.columns]
    for stage in stages:
        states = matrix[stage].astype(str)
        withheld = matrix.loc[states == "withheld", "species"].tolist()
        if withheld:
            out.append(
                f"{stage}: withheld for {len(withheld)} species "
                f"({', '.join(str(s) for s in withheld[:4])}"
                f"{' and others' if len(withheld) > 4 else ''}). The stage ran and declined; "
                f"the reason is in the matrix beside each cell, and a withheld cell is not a "
                f"negative result."
            )
        missing = matrix.loc[states == "no_output", "species"].tolist()
        if missing:
            out.append(
                f"{stage}: enabled but produced no row for {len(missing)} species "
                f"({', '.join(str(s) for s in missing[:4])}"
                f"{' and others' if len(missing) > 4 else ''}). That is usually a failure "
                f"rather than a finding and is worth checking before the report is read."
            )
    return out
