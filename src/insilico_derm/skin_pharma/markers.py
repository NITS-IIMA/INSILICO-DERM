r"""Quantitative marker modulation engine (ROS, TNF-alpha, IL-6, IL-1beta, MMP-1).

Docking computes a *binding free energy*. It does not compute cytokine secretion. This
module makes the step from one to the other explicit and auditable, in two modes.

**Mode 1 - calibrated in silico surrogate (default).**
A Hill occupancy model converts the theoretical inhibition constant into fractional target
occupancy at a layer-adjusted effective concentration:

.. math::

   K_i = \exp\!\left(\frac{\Delta G}{RT}\right), \qquad
   \theta = \frac{C_{\mathrm{eff}}^{\,n}}{C_{\mathrm{eff}}^{\,n} + K_i^{\,n}}, \qquad
   \Delta\mathrm{marker}\,[\%] = -E_{\max}\,\theta

where :math:`C_{\mathrm{eff}}` is the applied formulation concentration multiplied by
(i) the predicted fraction of the dose residing in the relevant skin compartment and
(ii) the compartment's dilution factor from ``skin_targets.yaml: layer_exposure``.
Several targets feeding the same marker are combined by independent action (Bliss):
:math:`\theta_{\text{tot}} = 1 - \prod_i (1 - \theta_i)`.

Uncertainty is propagated by Monte Carlo over the docking score, using a normal error of
``dg_uncertainty_kcal`` (1.5 kcal/mol by default, a realistic Vina-family RMSE). Outputs
are percentage changes with 95% intervals, tagged ``PREDICTED_MODEL``. **They are not
ELISA pg/mL or DCFDA RFU values and must never be reported as measured.**

**Mode 2 - experimental calibration adapter.**
Given HaCaT/fibroblast ELISA (pg/mL) or DCFDA (RFU) tables, the module converts readouts
to % change versus the stated control, fits the surrogate predictors
(:math:`\Delta G`, :math:`\log K_i`, :math:`\log K_p`) against them, and reports
:math:`R^2`, RMSE and Spearman :math:`\rho` so the surrogate can be accepted, recalibrated
or rejected on evidence.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from insilico_derm.docking.affinity import R_KCAL, ki_from_dg
from insilico_derm.logging_utils import get_logger
from insilico_derm.skin_pharma.targets import SkinTargetPanel

LOG = get_logger(__name__)

# Target skin layer -> penetration compartment produced by skin_pharma.penetration.
#: Observations per predictor below which a regression is treated as overfitted. The
#: conventional rule of thumb for a stable linear fit is 10-15 observations per term; 10 is
#: used here as the lenient end of that range.
EVENTS_PER_PREDICTOR = 10

#: Below this many observations, coefficients are indicative at best whatever the R^2 says.
SMALL_SAMPLE_N = 12

#: Gap between R^2 and adjusted R^2 that marks the unadjusted value as inflated by predictor count.
R2_SHRINKAGE_ALERT = 0.15

LAYER_TO_COMPARTMENT: dict[str, str] = {
    "stratum_corneum": "Stratum Corneum",
    "viable_epidermis": "Viable Epidermis",
    "dermis_papillary": "Papillary/Reticular Dermis",
    "dermis_reticular": "Papillary/Reticular Dermis",
}
COMPARTMENT_COLUMN: dict[str, str] = {
    "Surface/Occlusive": "pct_surface_occlusive",
    "Stratum Corneum": "pct_stratum_corneum",
    "Viable Epidermis": "pct_viable_epidermis",
    "Papillary/Reticular Dermis": "pct_papillary_reticular_dermis",
}
PROVENANCE = "PREDICTED_MODEL"


@dataclass(slots=True)
class MarkerPrediction:
    """Predicted modulation of one marker by one ingredient."""

    ingredient: str
    marker: str
    marker_label: str
    direction: str
    contributing_targets: tuple[str, ...]
    c_eff_uM: float
    occupancy: float
    percent_change: float
    ci95_low: float
    ci95_high: float
    best_dg_kcal_mol: float
    best_ki_uM: float
    skin_layer: str
    mode: str = "surrogate"
    provenance: str = PROVENANCE
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "ingredient": self.ingredient,
            "marker": self.marker,
            "marker_label": self.marker_label,
            "direction": self.direction,
            "skin_layer": self.skin_layer,
            "contributing_targets": ";".join(self.contributing_targets),
            "c_eff_uM": round(self.c_eff_uM, 4),
            "target_occupancy": round(self.occupancy, 4),
            "predicted_pct_change": round(self.percent_change, 2),
            "pct_change_ci95_low": round(self.ci95_low, 2),
            "pct_change_ci95_high": round(self.ci95_high, 2),
            "best_dg_kcal_mol": round(self.best_dg_kcal_mol, 3),
            "best_ki_uM": round(self.best_ki_uM, 4),
            "engine_mode": self.mode,
            "provenance": self.provenance,
            "notes": " | ".join(self.notes) or "none",
        }


def hill_occupancy(c_eff_molar: float, ki_molar: float, hill_n: float = 1.0) -> float:
    """Fractional occupancy from the Hill equation."""
    if c_eff_molar <= 0:
        return 0.0
    if ki_molar <= 0:
        return 1.0
    num = c_eff_molar**hill_n
    return float(num / (num + ki_molar**hill_n))


def effective_concentration_uM(
    applied_uM: float,
    compartment_percent: float,
    layer_dilution: float,
) -> float:
    """C_eff = applied concentration x compartment dose fraction x compartment dilution."""
    return float(applied_uM * (compartment_percent / 100.0) * layer_dilution)


def _bliss(thetas: Sequence[float]) -> float:
    """Independent-action combination of fractional effects."""
    product = 1.0
    for theta in thetas:
        product *= max(0.0, 1.0 - float(theta))
    return float(1.0 - product)


def predict_marker_panel(
    docking: pd.DataFrame,
    penetration: pd.DataFrame,
    panel: SkinTargetPanel,
    *,
    applied_concentration_uM: float = 50.0,
    hill_coefficient: float = 1.0,
    default_emax_percent: float = 85.0,
    dg_uncertainty_kcal: float = 1.5,
    n_monte_carlo: int = 2000,
    seed: int = 0,
    temperature_k: float | None = None,
) -> pd.DataFrame:
    """Mode 1: predict percentage marker modulation with 95% uncertainty intervals.

    Args:
        docking: Table with ``ligand``, ``target`` and ``dg_kcal_mol`` columns.
        penetration: Output of :func:`insilico_derm.skin_pharma.penetration.penetration_frame`.
        panel: The loaded skin-target panel (supplies marker mapping and layer exposure).
    """
    required = {"ligand", "target", "dg_kcal_mol"}
    missing = required - set(docking.columns)
    if missing:
        raise ValueError(f"docking table is missing {sorted(missing)}")
    if "ingredient" not in penetration.columns:
        raise ValueError("penetration table must have an 'ingredient' column")

    temperature = temperature_k or panel.temperature_k
    rt = R_KCAL * temperature
    rng = np.random.default_rng(seed)
    pen = penetration.set_index("ingredient")

    rows: list[dict[str, Any]] = []
    for ingredient, lig_block in docking.groupby("ligand", sort=True):
        if ingredient not in pen.index:
            LOG.warning("no penetration profile for %s; marker prediction skipped", ingredient)
            continue
        profile = pen.loc[ingredient]
        by_marker: dict[str, list[dict[str, Any]]] = {}
        for _, record in lig_block.iterrows():
            target_id = str(record["target"])
            try:
                target = panel[target_id]
            except KeyError:
                continue
            if not target.marker:
                continue
            compartment = LAYER_TO_COMPARTMENT.get(target.layer, "Viable Epidermis")
            column = COMPARTMENT_COLUMN[compartment]
            compartment_pct = float(profile.get(column, 0.0))
            dilution = panel.layer_fraction(target.layer)
            c_eff = effective_concentration_uM(
                applied_concentration_uM, compartment_pct, dilution
            )
            by_marker.setdefault(target.marker, []).append(
                {
                    "target": target_id,
                    "dg": float(record["dg_kcal_mol"]),
                    "c_eff_uM": c_eff,
                    "layer": target.layer,
                    "compartment_pct": compartment_pct,
                }
            )

        for marker, contributions in by_marker.items():
            meta = panel.markers.get(marker, {})
            emax = float(meta.get("emax_percent", default_emax_percent))
            direction = str(meta.get("direction", "decrease"))
            label = str(meta.get("label", marker))
            sign = -1.0 if direction == "decrease" else 1.0

            # Point estimate.
            thetas = [
                hill_occupancy(
                    c["c_eff_uM"] * 1e-6, ki_from_dg(c["dg"], temperature), hill_coefficient
                )
                for c in contributions
            ]
            theta_total = _bliss(thetas)
            point = sign * emax * theta_total

            # Monte Carlo over docking-score error.
            draws = np.empty(n_monte_carlo, dtype=float)
            dg_values = np.array([c["dg"] for c in contributions])
            c_eff_values = np.array([c["c_eff_uM"] * 1e-6 for c in contributions])
            noise = rng.normal(0.0, dg_uncertainty_kcal, size=(n_monte_carlo, len(dg_values)))
            perturbed = dg_values[None, :] + noise
            ki_draws = np.exp(np.clip(perturbed / rt, -700, 700))
            with np.errstate(divide="ignore", invalid="ignore"):
                num = np.power(c_eff_values[None, :], hill_coefficient)
                den = num + np.power(ki_draws, hill_coefficient)
                theta_draws = np.where(den > 0, num / den, 0.0)
            draws = sign * emax * (1.0 - np.prod(1.0 - theta_draws, axis=1))

            best = min(contributions, key=lambda c: c["dg"])
            notes: list[str] = []
            if best["compartment_pct"] < 1.0:
                notes.append(
                    f"<1% of the applied dose is predicted to reach {best['layer']}; "
                    "modulation is limited by delivery, not by affinity"
                )
            if abs(point) < 1.0:
                notes.append("predicted modulation below 1% - treat as no effect")
            if len(contributions) > 1:
                notes.append(
                    f"{len(contributions)} target(s) combined by independent action (Bliss)"
                )

            rows.append(
                MarkerPrediction(
                    ingredient=str(ingredient),
                    marker=marker,
                    marker_label=label,
                    direction=direction,
                    contributing_targets=tuple(c["target"] for c in contributions),
                    c_eff_uM=float(np.mean([c["c_eff_uM"] for c in contributions])),
                    occupancy=theta_total,
                    percent_change=point,
                    ci95_low=float(np.percentile(draws, 2.5)),
                    ci95_high=float(np.percentile(draws, 97.5)),
                    best_dg_kcal_mol=best["dg"],
                    best_ki_uM=ki_from_dg(best["dg"], temperature) * 1e6,
                    skin_layer=best["layer"],
                    notes=notes,
                ).as_dict()
            )
    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame = frame.sort_values(["marker", "predicted_pct_change"], ignore_index=True)
    LOG.info("predicted %d ingredient-marker pair(s) in surrogate mode", len(frame))
    return frame


# ---------------------------------------------------------------------------------
# Mode 2: experimental calibration adapter
# ---------------------------------------------------------------------------------

ASSAY_UNITS = {
    "TNF_ALPHA": "pg/mL", "IL6": "pg/mL", "IL1B": "pg/mL",
    "MMP1": "pg/mL", "ROS": "RFU",
}


def load_assay_table(path: str | Path) -> pd.DataFrame:
    """Load an in vitro assay table.

    Expected columns (extra columns are preserved):
        ``ingredient``, ``marker``, ``cell_line``, ``assay``, ``value``, ``unit``,
        ``control_value`` (unstimulated or UV/LPS-stressed control), and optionally
        ``replicate`` and ``concentration_uM``.
    """
    path = Path(path)
    sep = "\t" if path.suffix.lower() in (".tsv", ".tab") else ","
    frame = pd.read_csv(path, sep=sep)
    frame.columns = [c.strip().lower() for c in frame.columns]
    required = {"ingredient", "marker", "value", "control_value"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing required column(s) {sorted(missing)}")
    frame["marker"] = frame["marker"].astype(str).str.upper().str.replace("-", "_", regex=False)
    frame["value"] = pd.to_numeric(frame["value"], errors="coerce")
    frame["control_value"] = pd.to_numeric(frame["control_value"], errors="coerce")
    frame = frame.dropna(subset=["value", "control_value"])
    frame["observed_pct_change"] = 100.0 * (frame["value"] - frame["control_value"]) / (
        frame["control_value"].replace(0, np.nan)
    )
    frame = frame.dropna(subset=["observed_pct_change"])
    frame["provenance"] = "MEASURED_IN_VITRO"
    LOG.info("loaded %d assay record(s) from %s", len(frame), path)
    return frame


@dataclass(slots=True)
class CalibrationResult:
    """Regression of measured marker change on the in silico predictors."""

    marker: str
    n: int
    predictors: tuple[str, ...]
    coefficients: dict[str, float]
    intercept: float
    r2: float
    r2_adjusted: float
    rmse: float
    spearman_rho: float
    spearman_p: float
    pearson_r: float
    dropped_predictors: tuple[str, ...] = ()
    calibrated: pd.DataFrame = field(default_factory=pd.DataFrame)

    @property
    def warnings(self) -> list[str]:
        """Automatic reliability warnings for this fit.

        A regression on a handful of points fits noise as readily as signal, and a high R^2 on
        n=9 with 3 predictors says almost nothing. These checks fire on the published rules of
        thumb so a reader never has to work it out from the numbers themselves.
        """
        notes: list[str] = []
        k = len(self.predictors)
        if self.n < EVENTS_PER_PREDICTOR * k:
            notes.append(
                f"OVERFITTING RISK: n={self.n} for {k} predictor(s); "
                f"at least {EVENTS_PER_PREDICTOR} observations per predictor "
                f"(n>={EVENTS_PER_PREDICTOR * k}) are needed for a stable fit"
            )
        if self.n < SMALL_SAMPLE_N:
            notes.append(f"SMALL SAMPLE: n={self.n}; treat coefficients as indicative only")
        if np.isfinite(self.r2) and np.isfinite(self.r2_adjusted) and (
            self.r2 - self.r2_adjusted > R2_SHRINKAGE_ALERT
        ):
            notes.append(
                f"R2 drops from {self.r2:.2f} to {self.r2_adjusted:.2f} when adjusted for "
                f"{k} predictor(s): the unadjusted value is inflated"
            )
        if np.isfinite(self.spearman_p) and self.spearman_p > 0.05:
            notes.append(
                f"rank correlation is not significant (Spearman p={self.spearman_p:.3g}): "
                f"the fit does not establish that the model ranks ingredients correctly"
            )
        return notes

    @property
    def reliability(self) -> str:
        """One-word verdict, so a scan of the table cannot miss a weak fit."""
        if not self.warnings:
            return "ADEQUATE"
        return "UNRELIABLE" if any("OVERFITTING" in w for w in self.warnings) else "WEAK"

    def as_dict(self) -> dict[str, Any]:
        return {
            "marker": self.marker,
            "n_observations": self.n,
            "predictors": ";".join(self.predictors),
            "coefficients": ";".join(f"{k}={v:.4g}" for k, v in self.coefficients.items()),
            "intercept": round(self.intercept, 4),
            "r2": round(self.r2, 4),
            "r2_adjusted": round(self.r2_adjusted, 4),
            "dropped_predictors": ";".join(self.dropped_predictors) or "none",
            "rmse_pct": round(self.rmse, 3),
            "spearman_rho": round(self.spearman_rho, 4),
            "spearman_p": f"{self.spearman_p:.3g}",
            "pearson_r": round(self.pearson_r, 4),
            "reliability": self.reliability,
            "reliability_warnings": " | ".join(self.warnings) or "none",
            "provenance": "CALIBRATED_ON_MEASURED_DATA",
        }


def _drop_collinear(
    design: pd.DataFrame, *, threshold: float = 0.98
) -> tuple[pd.DataFrame, list[str]]:
    """Drop predictors that are (near-)linear combinations of an earlier one.

    This matters here by construction: log Ki is an exact affine transform of the docking
    score (Ki = exp(dG/RT)), so passing both makes the design matrix rank-deficient and
    least squares returns enormous, meaningless coefficients with a perfect R^2.
    """
    kept: list[str] = []
    dropped: list[str] = []
    for column in design.columns:
        series = design[column]
        if series.std(ddof=0) == 0:
            dropped.append(f"{column} (constant)")
            continue
        collinear_with = next(
            (
                other for other in kept
                if abs(float(series.corr(design[other]))) >= threshold
            ),
            None,
        )
        if collinear_with is not None:
            dropped.append(f"{column} (|r|>={threshold:g} with {collinear_with})")
        else:
            kept.append(column)
    return design[kept], dropped


def calibrate_markers(
    assays: pd.DataFrame | str | Path,
    predictions: pd.DataFrame,
    penetration: pd.DataFrame,
    *,
    predictors: Sequence[str] = ("best_dg_kcal_mol", "log_kp_cm_h", "clogp"),
    min_observations: int = 6,
    collinearity_threshold: float = 0.98,
) -> tuple[pd.DataFrame, list[CalibrationResult]]:
    """Mode 2: fit and validate the surrogate against measured assay data.

    Returns:
        ``(merged_table, per_marker_results)``. The merged table pairs every measured
        observation with the surrogate prediction and the fitted (calibrated) value.
    """
    try:
        from scipy import stats
    except ImportError as exc:  # pragma: no cover - optional extra
        raise ImportError(
            "calibration needs the 'reports' extra: pip install 'insilico-derm[reports]'"
        ) from exc

    table = assays if isinstance(assays, pd.DataFrame) else load_assay_table(assays)
    if "observed_pct_change" not in table.columns:
        raise ValueError("assay table must contain 'observed_pct_change'")

    pred = predictions.copy()
    pred["log_ki"] = np.log10(pred["best_ki_uM"].clip(lower=1e-12))
    pen_cols = [c for c in ("ingredient", "log_kp_cm_h", "mw_da", "clogp") if c in penetration]
    merged = (
        table.merge(pred, on=["ingredient", "marker"], how="inner",
                    suffixes=("_measured", "_predicted"))
        .merge(penetration[pen_cols], on="ingredient", how="left")
    )
    if merged.empty:
        raise ValueError(
            "no overlap between assay records and surrogate predictions "
            "(check ingredient names and marker codes)"
        )

    results: list[CalibrationResult] = []
    calibrated_blocks: list[pd.DataFrame] = []
    for marker, block in merged.groupby("marker", sort=True):
        usable = [p for p in predictors if p in block.columns]
        design = block[usable].apply(pd.to_numeric, errors="coerce")
        y = pd.to_numeric(block["observed_pct_change"], errors="coerce")
        mask = design.notna().all(axis=1) & y.notna()
        design, y, block_use = design[mask], y[mask], block[mask]
        if len(y) < min_observations:
            LOG.warning(
                "marker %s has only %d usable observation(s) (need %d); skipped",
                marker, len(y), min_observations,
            )
            continue
        design, dropped = _drop_collinear(design, threshold=collinearity_threshold)
        if design.shape[1] == 0:
            LOG.warning("marker %s has no usable independent predictor; skipped", marker)
            continue
        # Keep at least three residual degrees of freedom so R^2 is not fit by construction.
        max_predictors = max(1, len(y) - 3)
        if design.shape[1] > max_predictors:
            dropped += [
                f"{c} (n={len(y)} supports only {max_predictors} predictor(s))"
                for c in design.columns[max_predictors:]
            ]
            design = design.iloc[:, :max_predictors]
        usable = list(design.columns)
        X = np.column_stack([np.ones(len(design)), design.to_numpy(dtype=float)])
        coef, *_ = np.linalg.lstsq(X, y.to_numpy(dtype=float), rcond=None)
        fitted = X @ coef
        residuals = y.to_numpy(dtype=float) - fitted
        ss_res = float((residuals**2).sum())
        ss_tot = float(((y - y.mean()) ** 2).sum())
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
        dof = len(y) - design.shape[1] - 1
        r2_adj = (
            1.0 - (1.0 - r2) * (len(y) - 1) / dof if dof > 0 and np.isfinite(r2)
            else float("nan")
        )
        if dropped:
            LOG.info("marker %s: dropped predictor(s) %s", marker, "; ".join(dropped))
        rho, rho_p = stats.spearmanr(block_use["predicted_pct_change"], y)
        pearson = float(np.corrcoef(block_use["predicted_pct_change"], y)[0, 1]) \
            if len(y) > 1 else float("nan")
        calibrated = block_use.assign(
            calibrated_pct_change=fitted,
            calibration_residual=residuals,
            provenance_calibration="CALIBRATED_ON_MEASURED_DATA",
        )
        calibrated_blocks.append(calibrated)
        results.append(
            CalibrationResult(
                marker=str(marker),
                n=len(y),
                predictors=tuple(usable),
                coefficients={name: float(c) for name, c in zip(usable, coef[1:])},
                intercept=float(coef[0]),
                r2=float(r2),
                r2_adjusted=float(r2_adj),
                rmse=float(np.sqrt(ss_res / len(y))),
                spearman_rho=float(rho) if np.isfinite(rho) else float("nan"),
                spearman_p=float(rho_p) if np.isfinite(rho_p) else float("nan"),
                pearson_r=pearson,
                dropped_predictors=tuple(dropped),
                calibrated=calibrated,
            )
        )
    merged_out = (
        pd.concat(calibrated_blocks, ignore_index=True) if calibrated_blocks else merged
    )
    LOG.info("calibrated %d marker model(s) on measured data", len(results))
    return merged_out, results


def marker_units(marker: str) -> str:
    """Assay unit for a marker, used only to label *measured* columns."""
    return ASSAY_UNITS.get(marker.upper(), "arbitrary units")

