"""The funnel orchestrator: export what an external tool needs, import what it returned, report.

Deliberately thin
-----------------
This is three file operations and a join, and it should stay that way. The work of the funnel is
done by the stages; what was missing was a way to get a run's species *out* to a tool that cannot
be called from here - Epik, Derek, OPERA, the QSAR Toolbox, all of them licensed, closed-source or
Windows-only - and to get the answers back in without hand-editing a table.

``export`` writes the species and the identifiers a tool needs to look them up. ``import_`` reads
what came back. ``report`` derives the confirmation axis, the claim gate, the funnel matrix and
the calibration summary from a run's tables and writes them beside it. No stage is re-run and no
number is recomputed: the orchestrator reads tables and writes tables.

Why a manifest travels with the export
--------------------------------------
A CSV of SMILES handed to a colleague comes back weeks later with no record of which run it came
from, which species were deliberately excluded, or what was asked. The manifest carries the run
id, the export time, the species count and the stage the export was for, so the answers can be
matched to the question. It is a convenience, not a security measure; nothing verifies it.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final

import pandas as pd

from insilico_derm.funnel.calibration import (
    calibration_summary,
    calibration_warnings,
)
from insilico_derm.funnel.confirmation import (
    classify_confirmation,
    confirmation_frame,
    confirmation_warnings,
    join_confirmation,
)
from insilico_derm.funnel.gate import (
    claim_gate_frame,
    evaluate_claims,
    gate_rule_frame,
    gate_warnings,
)
from insilico_derm.funnel.matrix import (
    funnel_matrix,
    funnel_summary,
    matrix_warnings,
    provenance_matrix,
)
from insilico_derm.logging_utils import get_logger

LOG = get_logger(__name__)

#: What each export target needs in its input file. Keys are the tool the export is *for*; the
#: columns are what that tool looks a structure up by.
EXPORT_TARGETS: Final[dict[str, tuple[str, ...]]] = {
    "generic": ("species", "smiles", "cas", "entity_class"),
    "toxtree": ("Name", "SMILES"),
    "opera": ("MoleculeID", "SMILES"),
    "vega": ("Compound", "SMILES"),
    "qsar_toolbox": ("species", "smiles", "cas"),
    "derek": ("Name", "SMILES"),
}

#: Tables the funnel writes, in the order the report reads them.
FUNNEL_TABLES: Final[tuple[str, ...]] = (
    "confirmation_levels",
    "funnel_summary",
    "funnel_matrix",
    "provenance_matrix",
    "claim_gate",
    "claim_gate_rules",
    "cross_stage_calibration",
)


class FunnelError(ValueError):
    """Raised when an export or import cannot be carried out as asked."""


def export_species(
    species: Mapping[str, Mapping[str, Any]],
    destination: str | Path,
    *,
    target: str = "generic",
    run_id: str = "",
    note: str = "",
) -> tuple[Path, Path]:
    """Write the species of a run in the shape ``target`` expects, plus a manifest.

    ``species`` maps a name to whatever is known about it - ``smiles``, ``cas``,
    ``entity_class``. A field the target wants and the run does not have is written empty rather
    than guessed: an invented CAS number is worse than a blank one, because a blank stops the
    lookup and a wrong one returns somebody else's toxicology.
    """
    if target not in EXPORT_TARGETS:
        raise FunnelError(
            f"unknown export target {target!r}; expected one of {', '.join(EXPORT_TARGETS)}"
        )
    if not species:
        raise FunnelError("there are no species to export")
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    columns = EXPORT_TARGETS[target]
    lookup = {
        "name": "species", "compound": "species", "moleculeid": "species",
        "species": "species", "smiles": "smiles", "cas": "cas",
        "entity_class": "entity_class",
    }
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for name, fields in species.items():
            row: list[str] = []
            for column in columns:
                key = lookup.get(column.strip().lower(), column.strip().lower())
                row.append(str(name) if key == "species" else str(fields.get(key, "") or ""))
            writer.writerow(row)

    manifest = destination.with_suffix(destination.suffix + ".manifest.json")
    manifest.write_text(
        json.dumps(
            {
                "run_id": run_id,
                "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "target": target,
                "columns": list(columns),
                "species_count": len(species),
                "note": note,
                "produced_by": "insilico-derm funnel export",
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    LOG.info("exported %d species for %s to %s", len(species), target, destination)
    return destination, manifest


def import_results(
    path: str | Path, *, source: str
) -> pd.DataFrame:
    """Read back what an external tool returned, through that tool's own reader.

    Routed to the readers in :mod:`insilico_derm.safety_bridge` rather than parsed here, so the
    import path an external answer takes is the same one the pipeline uses and is covered by the
    same tests.
    """
    from insilico_derm.admet.dossiers import IMPORTERS as DOSSIER_IMPORTERS
    from insilico_derm.safety_bridge.qsar import IMPORTERS as QSAR_IMPORTERS
    from insilico_derm.safety_bridge.qsar import qsar_frame
    from insilico_derm.safety_bridge.toxtree import parse_toxtree_output, toxtree_frame

    key = source.strip().lower()
    if key in QSAR_IMPORTERS:
        return qsar_frame(QSAR_IMPORTERS[key](path))
    if key in DOSSIER_IMPORTERS:
        records = DOSSIER_IMPORTERS[key](path)
        return pd.DataFrame([r.as_dict() for r in records]) if records else pd.DataFrame()
    if key in ("toxtree", "cramer"):
        return toxtree_frame(parse_toxtree_output(path, module="cramer"))
    raise FunnelError(
        f"unknown import source {source!r}; expected one of "
        f"{', '.join(sorted({*QSAR_IMPORTERS, *DOSSIER_IMPORTERS, 'toxtree'}))}"
    )


def build_funnel(
    tables: Mapping[str, pd.DataFrame],
    *,
    species: Sequence[str] | None = None,
    enabled_stages: Sequence[str] | None = None,
    claim: str = "binds and modulates this target",
    minimum_confirmation: str = "STAGE2_CONFIRMED",
    agreement_kcal_mol: float = 2.0,
) -> tuple[dict[str, pd.DataFrame], list[str]]:
    """Derive every funnel table from a run's tables, and the sentences that go with them.

    Reads only; recomputes nothing. A table the run did not write is absent rather than empty,
    which is what lets the matrix tell "not run" from "produced nothing".
    """
    calibration = calibration_summary(tables)
    confirmations = classify_confirmation(
        docking=tables.get("docking_affinity_matrix", pd.DataFrame()),
        orthogonal=tables.get("orthogonal_rescoring"),
        plausibility=tables.get("pose_plausibility"),
        qsar=tables.get("qsar_predictions"),
        dossiers=tables.get("external_dossiers"),
        calibrations={
            name: tables[name]
            for name in ("marker_calibration_detail", "surface_film_calibration_detail",
                         "seepage_calibration_detail")
            if name in tables
        },
        agreement_kcal_mol=agreement_kcal_mol,
    )
    decisions = evaluate_claims(
        confirmations,
        claim=claim,
        minimum_confirmation=minimum_confirmation,
        applicability=tables.get("applicability_domain"),
        targets=tables.get("skin_targets"),
        qsar=tables.get("qsar_predictions"),
        plausibility=tables.get("pose_plausibility"),
        fixture_frames={
            name: tables[name]
            for name in ("cnn_rescoring", "toxtree_cramer", "qsar_toolbox_records")
            if name in tables
        },
    )
    names = list(species) if species is not None else sorted(
        {c.ligand for c in confirmations}
    )
    matrix = funnel_matrix(names, tables, enabled_stages=enabled_stages)

    out: dict[str, pd.DataFrame] = {}
    if confirmations:
        out["confirmation_levels"] = confirmation_frame(confirmations)
        out["funnel_summary"] = funnel_summary(confirmations)
    if not matrix.empty:
        out["funnel_matrix"] = matrix
    provenance = provenance_matrix(tables)
    if not provenance.empty:
        out["provenance_matrix"] = provenance
    if decisions:
        out["claim_gate"] = claim_gate_frame(decisions)
        out["claim_gate_rules"] = gate_rule_frame()
    if not calibration.empty:
        out["cross_stage_calibration"] = calibration

    warnings = [
        *confirmation_warnings(confirmations),
        *matrix_warnings(matrix),
        *gate_warnings(decisions),
        *calibration_warnings(calibration),
    ]
    return out, warnings


def annotate_master_summary(
    tables: Mapping[str, pd.DataFrame], confirmations: Sequence[Any]
) -> pd.DataFrame:
    """Left-join the confirmation axis into the master summary, if the run wrote one."""
    summary = tables.get("dermo_cosmetic_master_summary", pd.DataFrame())
    if summary.empty:
        return summary
    return join_confirmation(summary, confirmations)


def read_tables(directory: str | Path) -> dict[str, pd.DataFrame]:
    """Read a run's ``tables/`` directory back in, for reporting on a finished run."""
    directory = Path(directory)
    if not directory.exists():
        raise FunnelError(f"{directory} does not exist")
    folder = directory / "tables" if (directory / "tables").is_dir() else directory
    out: dict[str, pd.DataFrame] = {}
    for path in sorted(folder.glob("*.csv")):
        try:
            out[path.stem] = pd.read_csv(path)
        except (OSError, pd.errors.ParserError) as exc:
            LOG.warning("could not read %s: %s", path, exc)
    if not out:
        raise FunnelError(f"{folder} holds no readable CSV table")
    return out


def write_tables(tables: Mapping[str, pd.DataFrame], directory: str | Path) -> list[Path]:
    """Write the funnel tables beside a run's own."""
    directory = Path(directory)
    folder = directory / "tables" if (directory / "tables").is_dir() else directory
    folder.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for name, frame in tables.items():
        if frame is None or frame.empty:
            continue
        path = folder / f"{name}.csv"
        frame.to_csv(path, index=False)
        written.append(path)
    return written
