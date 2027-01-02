"""A normalised importer for external QSAR predictions.

Why a single table with a source column, and not one tag per tool
-----------------------------------------------------------------
OPERA, VEGA and anything that follows them all answer the same shape of question: for this
structure and this endpoint, a value, how far the structure sits outside the training domain,
and how much the tool trusts its own answer. They disagree about names, units and scales, and
about nothing else that matters here.

So there is one table and one provenance tag, ``QSAR_IMPORTED``. Which tool produced a row
travels in ``qsar_source``, which model in ``qsar_model``, and the domain and trust verdicts in
``ad_flag`` and ``reliability``. Adding a third tool then adds rows, not a tag, and the
applicability-domain gate stays a test on a column rather than a branch per vendor.

What is deliberately *not* done here
------------------------------------
**No threshold is invented.** VEGA reports its own assessment string and this reads it. The
familiar 0.85 / 0.75 ADI cutoffs are the VEGAHUB authors' general experience, stated as varying
by endpoint with the model-specific values in each model's user guide — they are not something
VEGA emits and not something this package may assert on VEGA's behalf. Where a numeric cutoff
is needed to gate a claim it is configuration, with those values as a documented default.

**An out-of-domain row is kept and flagged, never dropped.** Both tools return a number for a
structure outside their domain; the number is the tool's honest extrapolation and the flag is
what says how to read it. Dropping the row would leave a shorter table that reads as though
every species had been assessed.

**Nothing is called.** OPERA is a compiled-MATLAB standalone needing a multi-gigabyte runtime;
VEGA is free to use but not open source. Both are run by the user under their own terms and
their exports imported here.
"""

from __future__ import annotations

import csv
import json
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from insilico_derm.logging_utils import get_logger

LOG = get_logger(__name__)

#: The tools this importer normalises. ``generic`` reads an already-normalised table, which is
#: how a tool with no reader here is brought in without waiting for one.
QsarSource = Literal["opera", "vega", "generic"]
QSAR_SOURCES: tuple[QsarSource, ...] = ("opera", "vega", "generic")

#: Applicability-domain verdicts, coarse on purpose: the tools do not agree finely enough for
#: anything else to survive normalisation. ``unknown`` is distinct from ``out`` - a tool that
#: reported no domain assessment has not said the structure is outside one.
AdFlag = Literal["in", "out", "unknown"]
AD_FLAGS: tuple[AdFlag, ...] = ("in", "out", "unknown")

#: How far the tool trusts its own answer, ordered best first. ``experimental`` means the tool
#: found a measured value in its training set and returned that rather than a prediction, which
#: is a different kind of row and must not be averaged in with predictions.
Reliability = Literal["experimental", "good", "moderate", "low", "unknown"]
RELIABILITY_LEVELS: tuple[Reliability, ...] = (
    "experimental", "good", "moderate", "low", "unknown",
)

#: Reliability levels a tool states positively enough to read as in-domain where it gave no
#: separate domain sentence. Used only for that fallback, not as the claim gate.
RELIABLE_LEVELS: frozenset[str] = frozenset({"experimental", "good"})

#: Reliability levels that block a claim. Only ``low`` does, because only ``low`` is the tool
#: saying it does not trust its own answer. ``unknown`` must not block: OPERA never reports a
#: reliability *word* at all - it states trust as a numeric confidence index and states the
#: domain separately - so treating its silence as a veto would mean no OPERA prediction could
#: ever support anything, which is a gate that looks conservative and is simply broken.
UNRELIABLE_LEVELS: frozenset[str] = frozenset({"low"})

#: OPERA writes one prediction column per endpoint with a fixed set of companions. Verified
#: against OPERA_Source_code/OPERA.m: ``<E>_pred``, ``<E>_predRange``, ``AD_<E>`` (0/1),
#: ``AD_index_<E>`` (continuous) and ``Conf_index_<E>`` (floored at 0.1).
_OPERA_PRED = re.compile(r"^(?P<endpoint>[A-Za-z0-9]+)_pred$")
_OPERA_IDENTIFIERS: tuple[str, ...] = ("MoleculeID", "CAS", "DTXSID", "InChiKey", "Structure")

#: OPERA endpoints whose prediction is a class label, not a quantity. GHS category 4 and EPA
#: category 2 are names that happen to be spelled with digits: read as numbers they would be
#: averaged, ranked and interpolated, and a mean GHS category of 4.5 means nothing at all.
#: CERAPP/CoMPARA activity calls and the binary biodegradation calls are the same case.
_OPERA_CATEGORICAL: frozenset[str] = frozenset(
    {"ghs", "epa", "vt", "nt", "cerapp", "compara", "readybiodeg", "biodeg"}
)

#: VEGA states the domain verdict in the same sentence as the reliability, so it is read from
#: the tool's own wording rather than derived from the reliability word beside it.
_VEGA_DOMAIN: tuple[tuple[str, AdFlag], ...] = (
    ("could be out of the applicability domain", "out"),
    ("out of the applicability domain", "out"),
    ("outside the applicability domain", "out"),
    ("into the applicability domain", "in"),
    ("in the applicability domain", "in"),
    ("inside the applicability domain", "in"),
)

#: VEGA's own wording, matched case-insensitively on the substring. The numeric ADI that sits
#: behind these words is carried through unchanged; only the tool's own verdict is read.
_VEGA_RELIABILITY: tuple[tuple[str, Reliability], ...] = (
    ("experimental", "experimental"),
    ("good", "good"),
    ("moderate", "moderate"),
    ("low", "low"),
)

_MISSING = {"", "na", "n/a", "nan", "none", "null", "-"}


class QsarImportError(ValueError):
    """Raised when a file cannot be read as the QSAR export it was declared to be."""


@dataclass(slots=True)
class QsarPrediction:
    """One endpoint prediction imported from an external QSAR tool.

    ``value`` is whatever the tool reported, in the tool's own units, which travel in
    ``units``. No conversion happens here: a unit conversion applied to a value whose scale was
    guessed rather than read is the kind of error that survives every downstream check.
    """

    ligand: str
    source: QsarSource
    model: str
    endpoint: str
    value: float | str | None
    units: str = ""
    ad_flag: AdFlag = "unknown"
    ad_score: float | None = None
    reliability: Reliability = "unknown"
    reliability_note: str = ""
    prediction_range: str = ""
    identifiers: dict[str, str] = field(default_factory=dict, repr=False)

    @property
    def usable_for_claim(self) -> bool:
        """True when the tool placed the structure in domain and did not disown the answer.

        Two conditions, because they fail independently: a confident prediction about a
        structure outside the domain is confident extrapolation, and a prediction the model
        itself calls unreliable is not rescued by being in domain.

        A missing reliability word is not a veto. Only an explicit ``low`` blocks - see
        :data:`UNRELIABLE_LEVELS` for why silence cannot.
        """
        return self.ad_flag == "in" and self.reliability not in UNRELIABLE_LEVELS

    def as_dict(self) -> dict[str, Any]:
        return {
            "ligand": self.ligand,
            "qsar_source": self.source,
            "qsar_model": self.model,
            "endpoint": self.endpoint,
            "value": self.value,
            "units": self.units,
            "ad_flag": self.ad_flag,
            "ad_score": None if self.ad_score is None else round(self.ad_score, 4),
            "reliability": self.reliability,
            "reliability_note": self.reliability_note,
            "prediction_range": self.prediction_range,
            "usable_for_claim": self.usable_for_claim,
            "provenance": "QSAR_IMPORTED",
        }


def _clean(value: Any) -> str:
    return "" if value is None else str(value).strip()


def _as_float(value: Any) -> float | None:
    text = _clean(value)
    if text.lower() in _MISSING:
        return None
    try:
        number = float(text)
    except ValueError:
        return None
    return None if math.isnan(number) else number


def _read_rows(path: str | Path) -> list[dict[str, Any]]:
    """Read a CSV, tab-separated or JSON export into rows of strings."""
    path = Path(path)
    if not path.exists():
        raise QsarImportError(f"{path} does not exist")
    suffix = path.suffix.lower()
    if suffix in (".json", ".jsn"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, Mapping):
            for key in ("results", "records", "predictions", "data"):
                inner = payload.get(key)
                if isinstance(inner, list):
                    return [dict(row) for row in inner if isinstance(row, Mapping)]
            return [dict(payload)]
        if isinstance(payload, list):
            return [dict(row) for row in payload if isinstance(row, Mapping)]
        raise QsarImportError(f"{path} holds no object or list of objects")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        sample = handle.read(8192)
        handle.seek(0)
        delimiter = "\t" if sample.count("\t") > sample.count(",") else ","
        rows = list(csv.DictReader(handle, delimiter=delimiter))
    if not rows:
        raise QsarImportError(f"{path} has a header but no rows")
    return rows


def _identifier(row: Mapping[str, Any], preferred: Sequence[str]) -> tuple[str, dict[str, str]]:
    """Pick the best available name for a row, and keep the rest.

    Every identifier that was present is kept, because a row that cannot be matched to a ligand
    by name can often be matched by CAS or DTXSID, and throwing them away here would make that
    impossible later.
    """
    found: dict[str, str] = {}
    lowered = {str(k).strip().lower(): v for k, v in row.items() if k is not None}
    for key in preferred:
        value = _clean(lowered.get(key.lower()))
        if value and value.lower() not in _MISSING:
            found[key] = value
    name = next((found[key] for key in preferred if key in found), "")
    return name, found


def import_opera(path: str | Path, *, models: Sequence[str] | None = None) -> list[QsarPrediction]:
    """Import an OPERA prediction file.

    OPERA writes one row per structure and one set of columns per endpoint: ``LogP_pred`` with
    ``LogP_predRange``, ``AD_LogP``, ``AD_index_LogP`` and ``Conf_index_LogP``. The endpoints
    present are discovered from the header rather than listed here, so a file produced with a
    different ``-e`` selection imports without a code change.

    ``AD_<E>`` is OPERA's own binary in-domain call and is used for ``ad_flag``. The continuous
    ``AD_index_<E>`` is carried as ``ad_score`` and is not thresholded: OPERA already made that
    call and a second threshold here would silently override it. ``Conf_index_<E>`` is a
    confidence, not a domain measure, and is recorded in ``reliability_note`` rather than being
    mapped onto a reliability word OPERA never used.
    """
    rows = _read_rows(path)
    header = [str(k) for k in rows[0] if k is not None]
    endpoints = [m.group("endpoint") for k in header if (m := _OPERA_PRED.match(k.strip()))]
    if not endpoints:
        raise QsarImportError(
            f"{path} has no OPERA prediction column: expected at least one '<endpoint>_pred' "
            f"header, found {', '.join(header[:8]) or 'nothing'}"
        )
    wanted = {m.lower() for m in models} if models else None
    out: list[QsarPrediction] = []
    for row in rows:
        lowered = {str(k).strip().lower(): v for k, v in row.items() if k is not None}
        name, identifiers = _identifier(row, _OPERA_IDENTIFIERS)
        for endpoint in endpoints:
            if wanted is not None and endpoint.lower() not in wanted:
                continue
            raw = _clean(lowered.get(f"{endpoint.lower()}_pred"))
            ad_raw = _as_float(lowered.get(f"ad_{endpoint.lower()}"))
            ad_flag: AdFlag = "unknown"
            if ad_raw is not None:
                ad_flag = "in" if ad_raw >= 0.5 else "out"
            ad_score = _as_float(lowered.get(f"ad_index_{endpoint.lower()}"))
            if raw.lower() in _MISSING:
                # OPERA writes NaN where it declined to predict. That is a real outcome and
                # the row is kept saying so, rather than vanishing from the table.
                out.append(
                    QsarPrediction(
                        ligand=name, source="opera", model=endpoint, endpoint=endpoint,
                        value=None,
                        # The domain verdict is kept even with no prediction beside it: an
                        # out-of-domain call is usually *why* there is no prediction, and
                        # reporting it as unknown would throw that explanation away.
                        ad_flag=ad_flag, ad_score=ad_score, reliability="unknown",
                        reliability_note="OPERA returned no prediction for this structure",
                        identifiers=identifiers,
                    )
                )
                continue
            value: float | str | None
            if endpoint.lower() in _OPERA_CATEGORICAL:
                value = raw
            else:
                value = _as_float(raw)
                if value is None:
                    value = raw
            confidence = _as_float(lowered.get(f"conf_index_{endpoint.lower()}"))
            out.append(
                QsarPrediction(
                    ligand=name, source="opera", model=endpoint, endpoint=endpoint,
                    value=value,
                    ad_flag=ad_flag,
                    ad_score=ad_score,
                    reliability="unknown",
                    reliability_note=(
                        f"OPERA Conf_index {confidence:.2f}" if confidence is not None
                        else "OPERA reported no confidence index"
                    ),
                    prediction_range=_clean(lowered.get(f"{endpoint.lower()}_predrange")),
                    identifiers=identifiers,
                )
            )
    LOG.info("imported %d OPERA predictions over %d endpoints", len(out), len(endpoints))
    return out


def normalise_vega_reliability(text: str) -> tuple[Reliability, str]:
    """Map VEGA's assessment wording onto the shared vocabulary, keeping the original.

    Matching is on VEGA's own words rather than on the ADI number beside them. VEGA's
    thresholds vary by endpoint and the published 0.85 / 0.75 figures are general guidance, so
    re-deriving the verdict here would sometimes contradict the tool's own.
    """
    lowered = text.lower()
    for needle, level in _VEGA_RELIABILITY:
        if needle in lowered:
            return level, text.strip()
    return "unknown", text.strip()


def normalise_vega_domain(text: str, reliability: Reliability) -> AdFlag:
    """Read VEGA's domain verdict from its own sentence, falling back on the reliability word.

    VEGA usually says in so many words whether the structure is in or out of the domain, and
    that sentence is the tool's verdict. Deriving the verdict from the reliability word instead
    gets it wrong in the common case: "into the Applicability Domain. moderate reliability" is
    in domain with a middling prediction, not an unknown domain.
    """
    lowered = text.lower()
    for needle, flag in _VEGA_DOMAIN:
        if needle in lowered:
            return flag
    if reliability in RELIABLE_LEVELS:
        return "in"
    if reliability == "low":
        return "out"
    return "unknown"


def import_vega(path: str | Path) -> list[QsarPrediction]:
    """Import a VEGA batch export.

    VEGA writes one row per structure per model, with the model's name, its prediction, the
    applicability-domain index and an assessment sentence. Column names differ between VEGA
    versions and between the desktop and VEGAHUB exports, so they are matched by substring on
    the header rather than by exact name.
    """
    rows = _read_rows(path)
    header = {str(k).strip().lower(): str(k) for k in rows[0] if k is not None}

    def column(*needles: str) -> str | None:
        for needle in needles:
            for lowered, original in header.items():
                if needle in lowered:
                    return original
        return None

    name_col = column("compound", "molecule", "name", "smiles", "id")
    model_col = column("model", "endpoint", "property")
    value_col = column("prediction", "predicted", "value", "result")
    adi_col = column("applicability domain index", "adi", "domain index")
    assessment_col = column("assessment", "reliability", "remark", "explanation")
    if value_col is None or model_col is None:
        raise QsarImportError(
            f"{path} does not look like a VEGA export: no model column and/or no prediction "
            f"column among {', '.join(sorted(header.values())[:8]) or 'nothing'}"
        )

    out: list[QsarPrediction] = []
    for row in rows:
        assessment = _clean(row.get(assessment_col)) if assessment_col else ""
        reliability, note = normalise_vega_reliability(assessment)
        adi = _as_float(row.get(adi_col)) if adi_col else None
        raw = _clean(row.get(value_col))
        value: float | str | None = _as_float(raw)
        if value is None and raw.lower() not in _MISSING:
            value = raw
        model = _clean(row.get(model_col)) or "unnamed VEGA model"
        out.append(
            QsarPrediction(
                ligand=_clean(row.get(name_col)) if name_col else "",
                source="vega",
                model=model,
                endpoint=model,
                value=value,
                # VEGA states the domain verdict in words; the index alone is not thresholded
                # here for the reason given in normalise_vega_reliability.
                ad_flag=normalise_vega_domain(assessment, reliability),
                ad_score=adi,
                reliability=reliability,
                reliability_note=note or "VEGA reported no assessment for this prediction",
                identifiers={"smiles": _clean(row.get("SMILES"))} if "smiles" in header else {},
            )
        )
    LOG.info("imported %d VEGA predictions", len(out))
    return out


def import_generic(path: str | Path, *, source_name: str = "generic") -> list[QsarPrediction]:
    """Import a table that is already in this module's shape.

    The escape hatch for a tool with no reader here: produce a CSV with ``ligand``, ``model``,
    ``endpoint``, ``value`` and optionally ``units``, ``ad_flag``, ``ad_score``,
    ``reliability``. It keeps a new tool from waiting on a code change, and it is explicitly
    labelled so a reviewer can see the normalisation was done by hand rather than by a reader
    that was tested against the tool's real output.
    """
    rows = _read_rows(path)
    out: list[QsarPrediction] = []
    for row in rows:
        lowered = {str(k).strip().lower(): v for k, v in row.items() if k is not None}
        ad_flag = _clean(lowered.get("ad_flag")).lower() or "unknown"
        if ad_flag not in AD_FLAGS:
            ad_flag = "unknown"
        reliability = _clean(lowered.get("reliability")).lower() or "unknown"
        if reliability not in RELIABILITY_LEVELS:
            reliability = "unknown"
        raw = _clean(lowered.get("value"))
        value: float | str | None = _as_float(raw)
        if value is None and raw.lower() not in _MISSING:
            value = raw
        out.append(
            QsarPrediction(
                ligand=_clean(lowered.get("ligand")),
                source="generic",
                model=_clean(lowered.get("model")) or source_name,
                endpoint=_clean(lowered.get("endpoint")) or _clean(lowered.get("model")),
                value=value,
                units=_clean(lowered.get("units")),
                ad_flag=ad_flag,  # type: ignore[arg-type]
                ad_score=_as_float(lowered.get("ad_score")),
                reliability=reliability,  # type: ignore[arg-type]
                reliability_note=_clean(lowered.get("reliability_note")),
            )
        )
    return out


IMPORTERS = {
    "opera": import_opera,
    "vega": import_vega,
    "generic": import_generic,
}


def load_qsar(paths: Mapping[str, str | Path] | None) -> list[QsarPrediction]:
    """Import every declared export, keyed by source name.

    A source that fails to import is logged and skipped rather than ending the run: one
    malformed export should not discard the others, and the absence shows up in the table.
    """
    if not paths:
        return []
    out: list[QsarPrediction] = []
    for source, path in paths.items():
        key = str(source).strip().lower()
        importer = IMPORTERS.get(key)
        if importer is None:
            LOG.warning(
                "unknown QSAR source %r; expected one of %s", source, ", ".join(IMPORTERS)
            )
            continue
        try:
            out.extend(importer(path))
        except (QsarImportError, OSError, json.JSONDecodeError) as exc:
            LOG.warning("could not import %s export %s: %s", key, path, exc)
    return out


def qsar_frame(predictions: Iterable[QsarPrediction]) -> pd.DataFrame:
    """The ``qsar_predictions`` table."""
    rows = [p.as_dict() for p in predictions]
    return pd.DataFrame(rows) if rows else pd.DataFrame()


def qsar_warnings(predictions: Sequence[QsarPrediction]) -> list[str]:
    """Sentences the report needs about what these predictions can and cannot support."""
    out: list[str] = []
    if not predictions:
        return out
    by_source: dict[str, list[QsarPrediction]] = {}
    for prediction in predictions:
        by_source.setdefault(prediction.source, []).append(prediction)
    for source, rows in sorted(by_source.items()):
        outside = [r for r in rows if r.ad_flag == "out"]
        if outside:
            names = sorted({r.ligand for r in outside if r.ligand})
            out.append(
                f"{source}: {len(outside)} of {len(rows)} predictions are outside the model's "
                f"applicability domain"
                f"{' (' + ', '.join(names[:4]) + ')' if names else ''}. The value is the "
                f"model's extrapolation beyond the chemistry it was trained on and cannot "
                f"support a claim on its own."
            )
        unknown = [r for r in rows if r.ad_flag == "unknown"]
        if unknown:
            out.append(
                f"{source}: {len(unknown)} of {len(rows)} predictions arrived with no "
                f"applicability-domain verdict. That is not the same as being in domain, and "
                f"these are not counted as confirmed."
            )
    experimental = [r for r in predictions if r.reliability == "experimental"]
    if experimental:
        out.append(
            f"{len(experimental)} rows are measured values the tool found in its own training "
            f"set, not predictions. They are the strongest rows in the table and must not be "
            f"pooled with predictions when a model's accuracy is summarised."
        )
    return out
