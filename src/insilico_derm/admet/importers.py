"""Importers for external ADME/T predictions (batch CSV exports or REST responses).

The package never calls a third-party service on its own: those services have their own
terms of use and rate limits, and silent network calls make a pipeline irreproducible.
Export a batch from the service, then merge it here. Imported columns are prefixed with
``ext_`` and carry a ``*_source`` provenance column so a reader can always tell a local
rule from a third-party prediction.
"""

from __future__ import annotations

import csv
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd

from insilico_derm.logging_utils import get_logger

LOG = get_logger(__name__)

# Column aliases seen in common exports, mapped to canonical names.
CANONICAL_ALIASES: dict[str, str] = {
    "smiles": "smiles",
    "canonical_smiles": "smiles",
    "name": "ligand",
    "compound": "ligand",
    "molecule": "ligand",
    "ligand": "ligand",
    "ames": "ames",
    "ames_mutagenesis": "ames",
    "mutagenicity": "ames",
    "carcinogenicity": "carcinogenicity",
    "carcinogens": "carcinogenicity",
    "herg": "herg",
    "hia": "human_intestinal_absorption",
    "caco-2": "caco2",
    "caco2": "caco2",
    "bbb": "bbb",
    "ld50": "ld50_mg_kg",
    "oral_rat_acute_toxicity": "ld50_mg_kg",
    "skin_sensitisation": "skin_sensitisation",
    "skin_sensitization": "skin_sensitisation",
}


def load_external_table(
    path: str | Path,
    *,
    source: str = "external",
    key_column: str | None = None,
) -> pd.DataFrame:
    """Load a third-party ADME/T export and canonicalise its columns.

    Args:
        path: CSV/TSV export from ADMETlab, pkCSM, ProTox, Derek, VEGA, etc.
        source: Free-text provenance label written into ``ext_source``.
        key_column: Column holding the ligand identifier; auto-detected when omitted.
    """
    path = Path(path)
    delimiter = "\t" if path.suffix.lower() in (".tsv", ".tab") else ","
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh, delimiter=delimiter))
    if not rows:
        raise ValueError(f"{path} is empty")
    frame = pd.DataFrame(rows)
    renamed: dict[str, str] = {}
    for column in frame.columns:
        canonical = CANONICAL_ALIASES.get(column.strip().lower())
        renamed[column] = canonical or column.strip().lower().replace(" ", "_")
    frame = frame.rename(columns=renamed)
    key = key_column or ("ligand" if "ligand" in frame.columns else frame.columns[0])
    frame = frame.rename(columns={key: "ligand"})
    value_columns = [c for c in frame.columns if c != "ligand"]
    frame = frame.rename(columns={c: f"ext_{c}" for c in value_columns})
    for column in frame.columns:
        if column == "ligand":
            continue
        numeric = pd.to_numeric(frame[column], errors="coerce")
        if numeric.notna().mean() > 0.8:
            frame[column] = numeric
    frame["ext_source"] = source
    LOG.info("imported %d external ADME/T row(s) from %s", len(frame), path)
    return frame


def merge_external_admet(
    local: pd.DataFrame,
    external: pd.DataFrame | str | Path | None,
    *,
    source: str = "external",
    on: str = "ligand",
) -> pd.DataFrame:
    """Left-join an external table onto the local scorecard, keeping both provenances."""
    if external is None:
        return local
    table = (
        external
        if isinstance(external, pd.DataFrame)
        else load_external_table(external, source=source)
    )
    if on not in table.columns:
        raise ValueError(f"external table has no {on!r} column to join on")
    merged = local.merge(table, on=on, how="left", suffixes=("", "_ext"))
    missing = merged["ext_source"].isna().sum() if "ext_source" in merged else len(merged)
    if missing:
        LOG.warning("%d ligand(s) had no external ADME/T record", int(missing))
    return merged


def from_api_payload(payload: Mapping[str, Any], *, source: str) -> pd.DataFrame:
    """Convert a JSON payload (``{"results": [ {...}, ... ]}``) into an importable frame.

    Supply the payload yourself - fetch it with your own client, under that service's
    terms of use and rate limits.
    """
    results = payload.get("results", payload.get("data", []))
    if not isinstance(results, list) or not results:
        raise ValueError("payload contains no 'results'/'data' list")
    frame = pd.DataFrame(results)
    frame = frame.rename(
        columns={c: CANONICAL_ALIASES.get(str(c).lower(), str(c).lower()) for c in frame.columns}
    )
    value_columns = [c for c in frame.columns if c != "ligand"]
    frame = frame.rename(columns={c: f"ext_{c}" for c in value_columns})
    frame["ext_source"] = source
    return frame
