"""One cross-stage calibration table: every model in the run that met measured data.

Why the three calibrations belong in one table
----------------------------------------------
The run can calibrate three different models against three different kinds of measurement - the
marker surrogate against ELISA or DCFDA assays, the film model against TEWL or Corneometer data,
the seepage model against Franz-cell data - and each writes its own fit summary with its own
column names. Read separately, they answer "did this model fit?" one at a time. Read together
they answer the question a reviewer actually asks: *which* of this run's predictions have ever
been compared against reality, and on how many paired observations.

That question is the one the funnel turns on. ``MEASURED`` is the only confirmation level that
is not a model agreeing with a model, and this is the table that says where it came from.

What this deliberately does not do
----------------------------------
It does not pool the fits, average the R-squared values or rank the models against one another.
They are fits of different quantities against different measurements on different numbers of
points; a mean R-squared across them would be a number with no referent. The table lines them up
and leaves the comparison to the reader, with ``n_paired`` beside each one so a fit on four
points is not read beside a fit on forty.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Final

import pandas as pd

from insilico_derm.logging_utils import get_logger

LOG = get_logger(__name__)

#: Each calibrated model: the table it writes, what was predicted, and what it was compared
#: against. The measurement is named because "calibrated" means nothing without it.
CALIBRATION_SOURCES: Final[tuple[tuple[str, str, str, str], ...]] = (
    (
        "marker_calibration", "marker modulation surrogate",
        "predicted percent change in a marker", "measured ELISA or DCFDA assay data",
    ),
    (
        "surface_film_calibration", "surface film continuity model",
        "film continuity index", "measured TEWL or Corneometer data",
    ),
    (
        "seepage_calibration", "seepage and permeation model",
        "compartment retention and flux", "measured Franz-cell data",
    ),
)

#: The smallest number of paired observations this package will call a calibration. Below it a
#: fit is a line through a handful of points; the verdict says so rather than reporting an
#: R-squared that will be near 1 for arithmetic reasons.
MINIMUM_PAIRED: Final[int] = 3

_ALIASES: Final[dict[str, str]] = {
    "r2": "r_squared",
    "r_squared": "r_squared",
    "r2_adjusted": "r_squared_adjusted",
    "n": "n_paired",
    "n_paired": "n_paired",
    "rmse": "rmse",
    "spearman_rho": "spearman_rho",
    "pearson_r": "pearson_r",
    "slope": "slope",
    "intercept": "intercept",
    "fitted": "fitted",
    "verdict": "verdict",
    "marker": "subject",
    "median_log10_fold_error": "median_log10_fold_error",
}


def _harvest(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Pull the shared fields out of one stage's fit summary, whatever it called them."""
    out: list[dict[str, Any]] = []
    for row in frame.to_dict(orient="records"):
        harvested: dict[str, Any] = {}
        for key, value in row.items():
            canonical = _ALIASES.get(str(key).strip().lower())
            if canonical and canonical not in harvested:
                harvested[canonical] = value
        out.append(harvested)
    return out


def calibration_summary(tables: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """The ``cross_stage_calibration`` table: one row per calibrated model in the run.

    A model the run did not calibrate still gets a row, saying so. That is the point: a table
    holding only the models that were calibrated would let a reader assume the rest had been,
    and "not calibrated" is the normal state for most of these in most runs.
    """
    rows: list[dict[str, Any]] = []
    for table, model, predicts, against in CALIBRATION_SOURCES:
        frame = tables.get(table)
        if frame is None or frame.empty:
            rows.append(
                {
                    "model": model,
                    "source_table": table,
                    "predicts": predicts,
                    "compared_against": against,
                    "calibrated": False,
                    "subject": "",
                    "n_paired": None,
                    "r_squared": None,
                    "verdict": "no measured data was supplied for this model in this run",
                    "provenance": "NOT_APPLICABLE",
                }
            )
            continue
        for harvested in _harvest(frame):
            n_paired = harvested.get("n_paired")
            try:
                paired = int(n_paired) if n_paired is not None and not pd.isna(n_paired) else 0
            except (TypeError, ValueError):
                paired = 0
            fitted = bool(harvested.get("fitted", paired >= MINIMUM_PAIRED))
            verdict = str(harvested.get("verdict", "") or "")
            if paired and paired < MINIMUM_PAIRED:
                verdict = verdict or (
                    f"{paired} paired observations is below the {MINIMUM_PAIRED} this package "
                    f"will call a calibration; no fit is reported"
                )
                fitted = False
            if not verdict:
                # Every row says in words what it is. A blank verdict beside a number reads as
                # endorsement, and beside no number reads as nothing having been asked.
                r_squared = harvested.get("r_squared")
                if fitted and r_squared is not None and not pd.isna(r_squared):
                    verdict = (
                        f"fitted on {paired} paired observations, R-squared "
                        f"{float(r_squared):.2f}, against {against}"
                    )
                elif fitted:
                    verdict = f"fitted on {paired} paired observations against {against}"
                else:
                    verdict = (
                        "the stage reported a row but no paired measured data to fit against"
                    )
            rows.append(
                {
                    "model": model,
                    "source_table": table,
                    "predicts": predicts,
                    "compared_against": against,
                    "calibrated": fitted,
                    "subject": str(harvested.get("subject", "") or ""),
                    "n_paired": paired or None,
                    "r_squared": harvested.get("r_squared"),
                    "r_squared_adjusted": harvested.get("r_squared_adjusted"),
                    "rmse": harvested.get("rmse"),
                    "spearman_rho": harvested.get("spearman_rho"),
                    "slope": harvested.get("slope"),
                    "intercept": harvested.get("intercept"),
                    "median_log10_fold_error": harvested.get("median_log10_fold_error"),
                    "verdict": verdict,
                    "provenance": (
                        "CALIBRATED_ON_MEASURED_DATA" if fitted else "PREDICTED_MODEL"
                    ),
                }
            )
    return pd.DataFrame(rows)


def calibrated_subjects(summary: pd.DataFrame) -> set[str]:
    """Subjects carrying a genuine calibration, for the confirmation axis to read."""
    if summary.empty or "calibrated" not in summary.columns:
        return set()
    fitted = summary[summary["calibrated"].astype(bool)]
    return {str(s) for s in fitted.get("subject", pd.Series(dtype=str)).dropna() if str(s)}


def calibration_warnings(summary: pd.DataFrame) -> list[str]:
    """Sentences the report needs about what was and was not compared against measurement."""
    out: list[str] = []
    if summary.empty:
        return out
    calibrated = summary[summary["calibrated"].astype(bool)]
    uncalibrated = summary[~summary["calibrated"].astype(bool)]
    if calibrated.empty:
        out.append(
            f"None of the {len(summary)} calibratable models in this run was compared against "
            f"measured data. Every quantitative output is therefore a model prediction with no "
            f"empirical anchor, which is what the PREDICTED_MODEL tags on those rows mean."
        )
    else:
        names = sorted({str(m) for m in calibrated["model"]})
        out.append(
            f"{len(names)} of {len(CALIBRATION_SOURCES)} models were calibrated against "
            f"measured data ({', '.join(names)}). The fits are not pooled or ranked against "
            f"one another: they fit different quantities against different measurements, so "
            f"read each beside its own n_paired."
        )
    thin = calibrated[calibrated["n_paired"].fillna(0) < 10]
    if not thin.empty:
        for model, paired in zip(thin["model"], thin["n_paired"].fillna(0), strict=True):
            out.append(
                f"{model}: calibrated on {int(float(paired))} paired observations. A "
                f"fit on that few points is a description of those points, and its R-squared "
                f"should not be read as predictive accuracy on anything else."
            )
    if not uncalibrated.empty and not calibrated.empty:
        names = sorted({str(m) for m in uncalibrated["model"]})
        out.append(
            f"Not calibrated in this run: {', '.join(names)}. Those outputs remain model "
            f"predictions and cannot reach MEASURED on the confirmation axis."
        )
    return out
