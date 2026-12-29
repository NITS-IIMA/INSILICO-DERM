"""Pose rescoring with an explicitly uncertainty-aware ensemble.

Design decisions, stated plainly:
  * The model predicts a *rescore*, i.e. a refined affinity estimate, from docking output
    plus interaction features. It is a statistical model, not a force field.
  * Uncertainty is the ensemble standard deviation over bootstrap-resampled members
    (a deep-ensemble style estimate). It is reported for every prediction and widened by
    the held-out residual spread so that it is calibrated rather than merely optimistic.
  * When no experimental labels are supplied, the module refuses to invent a target and
    runs in ``self_consistency`` mode: it fits on the docking score itself and reports an
    agreement/consensus statistic only. That mode is tagged so no reader mistakes it for
    a trained affinity predictor.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from insilico_derm.logging_utils import get_logger
from insilico_derm.ml.features import build_feature_matrix
from insilico_derm.ml.splits import SplitReport, leakage_report, random_split, scaffold_split

LOG = get_logger(__name__)


def _require_sklearn() -> Any:
    try:
        import sklearn
    except ImportError as exc:  # pragma: no cover - optional extra
        raise ImportError(
            "ML rescoring needs the 'ml' extra: pip install 'insilico-derm[ml]'"
        ) from exc
    return sklearn


@dataclass(slots=True)
class RescoreModel:
    """A fitted ensemble with calibrated predictive uncertainty."""

    members: list[Any]
    feature_names: list[str]
    target_name: str
    mode: str
    residual_sigma: float
    feature_means: np.ndarray
    feature_scales: np.ndarray

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(mean_prediction, total_sigma)``."""
        Xs = (X - self.feature_means) / self.feature_scales
        preds = np.stack([m.predict(Xs) for m in self.members], axis=0)
        mean = preds.mean(axis=0)
        epistemic = preds.std(axis=0, ddof=1) if preds.shape[0] > 1 else np.zeros_like(mean)
        total = np.sqrt(epistemic**2 + self.residual_sigma**2)
        return mean, total

    def feature_importance(self) -> pd.DataFrame:
        """Mean impurity-based importance across ensemble members, when available."""
        importances = [
            np.asarray(m.feature_importances_)
            for m in self.members
            if hasattr(m, "feature_importances_")
        ]
        if not importances:
            coefs = [np.abs(np.asarray(m.coef_).ravel()) for m in self.members
                     if hasattr(m, "coef_")]
            if not coefs:
                return pd.DataFrame(columns=["feature", "importance"])
            importances = coefs
        stacked = np.stack(importances, axis=0)
        frame = pd.DataFrame(
            {
                "feature": self.feature_names,
                "importance": stacked.mean(axis=0),
                "importance_sd": stacked.std(axis=0),
            }
        )
        return frame.sort_values("importance", ascending=False, ignore_index=True)


@dataclass(slots=True)
class RescoreReport:
    """Training provenance, split diagnostics and held-out performance."""

    mode: str
    target_name: str
    split: SplitReport
    metrics: dict[str, float] = field(default_factory=dict)
    predictions: pd.DataFrame = field(default_factory=pd.DataFrame)
    importance: pd.DataFrame = field(default_factory=pd.DataFrame)
    warnings: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "rescore_mode": self.mode,
            "rescore_target": self.target_name,
            **self.split.as_dict(),
            **{f"metric_{k}": v for k, v in self.metrics.items()},
            "rescore_warnings": ";".join(self.warnings) or "none",
        }


def _make_member(model: str, seed: int, n_estimators: int) -> Any:
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.linear_model import Ridge

    if model == "ridge_ensemble":
        return Ridge(alpha=1.0, random_state=seed)
    return GradientBoostingRegressor(
        n_estimators=n_estimators,
        max_depth=3,
        learning_rate=0.08,
        subsample=0.85,
        random_state=seed,
    )


def train_rescorer(
    merged: pd.DataFrame,
    *,
    label_column: str | None = None,
    model: str = "gbr_ensemble",
    ensemble_size: int = 8,
    n_estimators: int = 25,
    split: str = "scaffold",
    test_size: float = 0.25,
    val_size: float = 0.15,
    seed: int = 0,
    leakage_check: bool = True,
    feature_columns: Sequence[str] | None = None,
) -> tuple[RescoreModel | None, RescoreReport]:
    """Fit the rescoring ensemble on ``merged``.

    Args:
        merged: One row per (ligand, target) with descriptor, docking and interaction columns.
        label_column: Experimental label (e.g. ``pic50`` or ``exp_dg_kcal_mol``). When
            ``None`` the model runs in self-consistency mode on ``dg_kcal_mol``.
    """
    _require_sklearn()
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    warnings: list[str] = []
    if label_column and label_column in merged.columns:
        labelled = merged[pd.to_numeric(merged[label_column], errors="coerce").notna()].copy()
        mode = "supervised"
        target_name = label_column
    else:
        labelled = merged.copy()
        mode = "self_consistency"
        target_name = "dg_kcal_mol"
        if label_column:
            warnings.append(
                f"label column {label_column!r} absent; fell back to self-consistency mode"
            )
        warnings.append(
            "No experimental labels supplied: predictions are a consensus re-estimate of "
            "the docking score, NOT an affinity model."
        )

    if target_name not in labelled.columns:
        raise ValueError(f"target column {target_name!r} not found")
    labelled = labelled[pd.to_numeric(labelled[target_name], errors="coerce").notna()]
    if len(labelled) < 6:
        warnings.append(f"only {len(labelled)} usable row(s); rescoring skipped")
        empty = SplitReport(strategy=split, n_total=len(labelled), n_train=0, n_val=0,
                            n_test=0, n_groups=0)
        return None, RescoreReport(mode=mode, target_name=target_name, split=empty,
                                   warnings=warnings)

    labelled = labelled.reset_index(drop=True)
    if split == "scaffold" and "smiles" in labelled.columns:
        train_idx, val_idx, test_idx, split_report = scaffold_split(
            labelled, test_size=test_size, val_size=val_size, seed=seed
        )
    else:
        if split == "scaffold":
            warnings.append("no 'smiles' column; fell back to a ligand-grouped random split")
        train_idx, val_idx, test_idx, split_report = random_split(
            labelled, test_size=test_size, val_size=val_size, seed=seed
        )
    if leakage_check:
        split_report = leakage_report(labelled, train_idx, val_idx, test_idx, split_report)
        if not split_report.clean:
            warnings.append(
                "split leakage detected - held-out metrics are optimistic; see split table"
            )

    X, names, frame = build_feature_matrix(
        labelled, feature_columns=feature_columns or None  # type: ignore[arg-type]
    ) if feature_columns else build_feature_matrix(labelled)
    y = pd.to_numeric(frame[target_name], errors="coerce").to_numpy(dtype=float)
    if mode == "self_consistency":
        # Remove the label from the features so the task is not trivially identity.
        keep = [i for i, n in enumerate(names) if n != target_name]
        X, names = X[:, keep], [names[i] for i in keep]

    X_train, y_train = X[train_idx], y[train_idx]
    means = X_train.mean(axis=0)
    scales = np.where(X_train.std(axis=0) > 1e-9, X_train.std(axis=0), 1.0)
    Xs_train = (X_train - means) / scales

    rng = np.random.default_rng(seed)
    members: list[Any] = []
    for k in range(ensemble_size):
        boot = rng.integers(0, len(X_train), size=len(X_train))
        member = _make_member(model, seed + k, n_estimators)
        member.fit(Xs_train[boot], y_train[boot])
        members.append(member)

    fitted = RescoreModel(
        members=members, feature_names=names, target_name=target_name, mode=mode,
        residual_sigma=0.0, feature_means=means, feature_scales=scales,
    )

    # Calibrate the residual term on validation data (falling back to the training fit).
    calib_idx = val_idx if len(val_idx) >= 3 else train_idx
    cal_mean, _ = fitted.predict(X[calib_idx])
    residuals = y[calib_idx] - cal_mean
    fitted.residual_sigma = float(np.sqrt(np.mean(residuals**2))) if len(residuals) else 0.0

    metrics: dict[str, float] = {}
    pred_rows: list[pd.DataFrame] = []
    for label, idx in (("train", train_idx), ("val", val_idx), ("test", test_idx)):
        if len(idx) == 0:
            continue
        mean, sigma = fitted.predict(X[idx])
        truth = y[idx]
        if len(idx) >= 2:
            metrics[f"{label}_rmse"] = float(np.sqrt(mean_squared_error(truth, mean)))
            metrics[f"{label}_mae"] = float(mean_absolute_error(truth, mean))
            if len(set(truth.tolist())) > 1:
                metrics[f"{label}_r2"] = float(r2_score(truth, mean))
                metrics[f"{label}_spearman"] = float(
                    pd.Series(truth).corr(pd.Series(mean), method="spearman")
                )
            inside = np.abs(truth - mean) <= 1.96 * np.maximum(sigma, 1e-9)
            metrics[f"{label}_coverage_95"] = float(inside.mean())
        block = pd.DataFrame(
            {
                "ligand": frame.iloc[idx].get("ligand", pd.Series(idx)).to_numpy(),
                "target": frame.iloc[idx].get("target", pd.Series(["?"] * len(idx))).to_numpy(),
                "split": label,
                "observed": truth,
                "rescore_pred": mean,
                "rescore_sigma": sigma,
                "rescore_ci95_low": mean - 1.96 * sigma,
                "rescore_ci95_high": mean + 1.96 * sigma,
            }
        )
        pred_rows.append(block)

    report = RescoreReport(
        mode=mode,
        target_name=target_name,
        split=split_report,
        metrics={k: round(v, 4) for k, v in metrics.items()},
        predictions=pd.concat(pred_rows, ignore_index=True) if pred_rows else pd.DataFrame(),
        importance=fitted.feature_importance(),
        warnings=warnings,
    )
    LOG.info("rescoring (%s) trained on %d rows: %s", mode, len(train_idx), report.metrics)
    return fitted, report
