"""Importers for regulatory-grade external toxicology dossiers.

Why importing matters more than predicting
------------------------------------------
The structural alerts in :mod:`insilico_derm.skin_pharma.safety` are SMARTS screening proxies.
They are useful for triage and they are not what a safety assessor or a regulator will accept.
For an ICH M7 mutagenicity assessment, or a cosmetic safety dossier, the expected evidence
comes from expert systems with curated knowledge bases and citable reasoning: Lhasa's Derek
Nexus (expert alerts) and Sarah Nexus (statistical, ICH M7 complementary method), and the OECD
QSAR Toolbox for category formation and read-across.

All three are licensed or desktop tools with their own terms of use. This package does not
call them, reimplement them or ship their knowledge bases. It imports what they export, so a
determination made in the accepted tool travels with the rest of the run and is tagged as
coming from outside. Where an external verdict disagrees with a local alert, both are kept and
the disagreement is reported: silently preferring either one would hide exactly the signal a
reviewer wants.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from insilico_derm.logging_utils import get_logger

LOG = get_logger(__name__)

DossierSource = Literal["derek_nexus", "sarah_nexus", "oecd_qsar_toolbox"]

#: Derek's ordered likelihood vocabulary, strongest first.
DEREK_LIKELIHOODS: tuple[str, ...] = (
    "certain", "probable", "plausible", "equivocal", "doubted", "improbable",
    "impossible", "contradicted", "open", "nothing to report",
)

#: Derek likelihoods that count as a positive call for screening purposes.
DEREK_POSITIVE: frozenset[str] = frozenset({"certain", "probable", "plausible"})

_ALIASES: dict[str, str] = {
    "name": "ligand",
    "compound": "ligand",
    "compound name": "ligand",
    "molecule": "ligand",
    "structure name": "ligand",
    "ligand": "ligand",
    "smiles": "smiles",
    "canonical smiles": "smiles",
    "endpoint": "endpoint",
    "toxicity": "endpoint",
    "alert": "alert",
    "alert description": "alert",
    "likelihood": "likelihood",
    "prediction": "likelihood",
    "result": "likelihood",
    "reasoning": "reasoning",
    "comment": "reasoning",
    "conclusion": "likelihood",
    "domain": "in_domain",
    "applicability domain": "in_domain",
    "in domain": "in_domain",
    "confidence": "confidence",
    "category": "category",
    "analogues": "analogues",
    "profiler": "profiler",
}


@dataclass(slots=True)
class DossierRecord:
    """One endpoint call imported from an external expert system."""

    ligand: str
    source: DossierSource
    endpoint: str
    call: str
    positive: bool | None
    in_domain: bool | None = None
    reasoning: str = ""
    reference: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "ligand": self.ligand,
            "external_source": self.source,
            "endpoint": self.endpoint,
            "external_call": self.call,
            "external_positive": self.positive,
            "external_in_domain": self.in_domain,
            "external_reasoning": self.reasoning,
            "external_reference": self.reference,
            "provenance": "IN_SILICO_ALERT",
        }


def _normalise(row: Mapping[str, Any]) -> dict[str, str]:
    out: dict[str, str] = {}
    for key, value in row.items():
        if key is None:
            continue
        canonical = _ALIASES.get(str(key).strip().lower())
        if canonical and canonical not in out:
            out[canonical] = "" if value is None else str(value).strip()
    return out


def _read_rows(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    if path.suffix.lower() in (".json", ".jsn"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            for key in ("results", "records", "predictions", "data"):
                if isinstance(payload.get(key), list):
                    return list(payload[key])
            return [payload]
        return list(payload) if isinstance(payload, list) else []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def import_derek(path: str | Path) -> list[DossierRecord]:
    """Import a Derek Nexus export.

    Derek reports a likelihood on an ordered scale rather than a binary call, and the
    reasoning behind each alert is the part a reviewer reads. Both are preserved; the boolean
    is a convenience for cross-tabulation, not a replacement for the likelihood.
    """
    records: list[DossierRecord] = []
    for raw in _read_rows(path):
        row = _normalise(raw)
        ligand = row.get("ligand")
        if not ligand:
            continue
        likelihood = (row.get("likelihood") or "").strip().lower()
        if likelihood and likelihood not in DEREK_LIKELIHOODS:
            LOG.debug("Derek import: unrecognised likelihood %r for %s", likelihood, ligand)
        records.append(
            DossierRecord(
                ligand=ligand, source="derek_nexus",
                endpoint=row.get("endpoint") or "unspecified",
                call=likelihood or "nothing to report",
                positive=likelihood in DEREK_POSITIVE if likelihood else None,
                reasoning=row.get("reasoning") or row.get("alert") or "",
                reference=Path(path).name,
            )
        )
    LOG.info("imported %d Derek Nexus record(s) from %s", len(records), path)
    return records


def import_sarah(path: str | Path) -> list[DossierRecord]:
    """Import a Sarah Nexus export.

    Sarah is the statistical half of an ICH M7 assessment, and its applicability-domain flag
    is what decides whether its call can be used at all. A prediction outside the domain is
    imported with ``in_domain=False`` rather than discarded, so the gap is visible.
    """
    records: list[DossierRecord] = []
    for raw in _read_rows(path):
        row = _normalise(raw)
        ligand = row.get("ligand")
        if not ligand:
            continue
        call = (row.get("likelihood") or "").strip().lower()
        domain_raw = (row.get("in_domain") or "").strip().lower()
        in_domain: bool | None
        if domain_raw in ("true", "yes", "in domain", "in", "1"):
            in_domain = True
        elif domain_raw in ("false", "no", "out of domain", "out", "0"):
            in_domain = False
        else:
            in_domain = None
        positive = (
            True if call in ("positive", "active", "mutagenic")
            else False if call in ("negative", "inactive", "non-mutagenic")
            else None
        )
        records.append(
            DossierRecord(
                ligand=ligand, source="sarah_nexus",
                endpoint=row.get("endpoint") or "bacterial_mutagenicity",
                call=call or "equivocal", positive=positive, in_domain=in_domain,
                reasoning=row.get("reasoning") or "",
                reference=Path(path).name,
            )
        )
    LOG.info("imported %d Sarah Nexus record(s) from %s", len(records), path)
    return records


def import_qsar_toolbox(path: str | Path) -> list[DossierRecord]:
    """Import an OECD QSAR Toolbox export.

    The Toolbox's value is category formation and read-across, so the category a substance
    was placed in and the analogues used carry more information than the endpoint call alone.
    Both are kept in the reasoning field.
    """
    records: list[DossierRecord] = []
    for raw in _read_rows(path):
        row = _normalise(raw)
        ligand = row.get("ligand")
        if not ligand:
            continue
        call = (row.get("likelihood") or "").strip()
        detail = "; ".join(
            part for part in (
                f"category: {row['category']}" if row.get("category") else "",
                f"profiler: {row['profiler']}" if row.get("profiler") else "",
                f"analogues: {row['analogues']}" if row.get("analogues") else "",
                row.get("reasoning", ""),
            ) if part
        )
        positive = (
            True if call.strip().lower() in ("positive", "active", "alert", "yes")
            else False if call.strip().lower() in ("negative", "inactive", "no alert", "no")
            else None
        )
        records.append(
            DossierRecord(
                ligand=ligand, source="oecd_qsar_toolbox",
                endpoint=row.get("endpoint") or "unspecified",
                call=call or "no call", positive=positive, reasoning=detail,
                reference=Path(path).name,
            )
        )
    LOG.info("imported %d OECD QSAR Toolbox record(s) from %s", len(records), path)
    return records


IMPORTERS = {
    "derek_nexus": import_derek,
    "sarah_nexus": import_sarah,
    "oecd_qsar_toolbox": import_qsar_toolbox,
}


def load_dossiers(paths: Mapping[str, str | Path] | None) -> pd.DataFrame:
    """Import every supplied dossier into one table."""
    if not paths:
        return pd.DataFrame()
    records: list[DossierRecord] = []
    for source, path in paths.items():
        importer = IMPORTERS.get(source)
        if importer is None:
            LOG.warning(
                "unknown dossier source %r; expected one of %s",
                source, ", ".join(sorted(IMPORTERS)),
            )
            continue
        try:
            records.extend(importer(path))
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            LOG.warning("could not import %s dossier from %s: %s", source, path, exc)
    return pd.DataFrame([r.as_dict() for r in records]) if records else pd.DataFrame()


def reconcile_with_local(
    dossiers: pd.DataFrame,
    local_safety: pd.DataFrame,
    *,
    ligand_column: str = "Ingredient",
    local_flag_column: str = "Overall Safety Flag",
) -> pd.DataFrame:
    """Compare external expert calls with this package's local structural alerts.

    Disagreements are the point of this table. A local alert that no expert system reproduces
    is probably a false positive from a promiscuous SMARTS; an expert call with no local alert
    is a hazard the SMARTS library does not cover. Both are reported, neither is suppressed.
    """
    if dossiers.empty or local_safety.empty:
        return pd.DataFrame()
    name_column = (
        ligand_column if ligand_column in local_safety.columns
        else next(
            (c for c in ("ligand", "Ingredient", "ingredient") if c in local_safety.columns),
            None,
        )
    )
    flag_column = (
        local_flag_column if local_flag_column in local_safety.columns
        else next(
            (c for c in ("overall_safety_flag", "Overall Safety Flag")
             if c in local_safety.columns),
            None,
        )
    )
    if name_column is None or flag_column is None:
        # An empty table here would read as "the expert systems and the local alerts agree",
        # which is the opposite of what happened: the local frame simply did not carry the
        # columns needed to compare them.
        LOG.warning(
            "dossier reconciliation produced nothing: the local safety frame has no %s column "
            "and no %s column (columns present: %s)",
            "ligand-name" if name_column is None else "safety-flag",
            local_flag_column,
            ", ".join(map(str, local_safety.columns)) or "none",
        )
        return pd.DataFrame()

    local = local_safety[[name_column, flag_column]].rename(
        columns={name_column: "ligand", flag_column: "local_safety_flag"}
    )
    merged = dossiers.merge(local, on="ligand", how="outer")
    merged["local_positive"] = merged["local_safety_flag"].map(
        lambda v: None if pd.isna(v) else str(v).strip().upper()
        not in ("CLEAN", "NO ALERT", "NONE", "PASS", "LOW")
    )

    def verdict(row: pd.Series) -> str:
        external = row.get("external_positive")
        local_positive = row.get("local_positive")
        if pd.isna(external) or external is None:
            return "external call absent or inconclusive"
        if local_positive is None or pd.isna(local_positive):
            return "no local alert record for this species"
        if bool(external) == bool(local_positive):
            return "agree"
        if bool(external) and not bool(local_positive):
            return (
                "external system flags a hazard that the local SMARTS library does not "
                "cover; the external call governs"
            )
        return (
            "local SMARTS alert is not reproduced by the external expert system; likely a "
            "promiscuous-pattern false positive, but confirm before dismissing"
        )

    merged["agreement"] = merged.apply(verdict, axis=1)
    merged["provenance"] = "IN_SILICO_ALERT"
    return merged


def dossier_warnings(reconciliation: pd.DataFrame) -> list[str]:
    """Report-ready sentences about external-versus-local disagreement."""
    if reconciliation.empty or "agreement" not in reconciliation.columns:
        return []
    out: list[str] = []
    disagreements = reconciliation[
        reconciliation["agreement"].str.contains("governs|false positive", na=False)
    ]
    for _, row in disagreements.iterrows():
        out.append(
            f"{row.get('ligand')} ({row.get('endpoint', 'endpoint')}): "
            f"{row.get('external_source', 'external system')} says "
            f"{row.get('external_call')}, local alerts say "
            f"{row.get('local_safety_flag')}. {row.get('agreement')}."
        )
    return out
