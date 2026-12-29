"""Correlation, agreement and classification performance with bootstrap intervals."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from insilico_derm.logging_utils import get_logger

LOG = get_logger(__name__)


def _require_scipy() -> Any:
    try:
        from scipy import stats
    except ImportError as exc:  # pragma: no cover - optional extra
        raise ImportError(
            "correlation analysis needs the 'reports' extra: "
            "pip install 'insilico-derm[reports]'"
        ) from exc
    return stats


def bootstrap_ci(
    statistic_fn: Any,
    *arrays: np.ndarray,
    n_iterations: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap confidence interval for any paired statistic."""
    rng = np.random.default_rng(seed)
    n = len(arrays[0])
    if n < 3:
        return (float("nan"), float("nan"))
    draws = np.empty(n_iterations, dtype=float)
    for i in range(n_iterations):
        idx = rng.integers(0, n, size=n)
        try:
            draws[i] = float(statistic_fn(*[a[idx] for a in arrays]))
        except (ValueError, ZeroDivisionError):  # pragma: no cover
            draws[i] = np.nan
    draws = draws[np.isfinite(draws)]
    if draws.size == 0:
        return (float("nan"), float("nan"))
    tail = (1.0 - confidence) / 2.0
    return (
        float(np.percentile(draws, 100 * tail)),
        float(np.percentile(draws, 100 * (1 - tail))),
    )


def correlation_table(
    frame: pd.DataFrame,
    pairs: Sequence[tuple[str, str]],
    *,
    bootstrap_iterations: int = 2000,
    seed: int = 0,
    group_column: str | None = None,
) -> pd.DataFrame:
    """Pearson and Spearman correlation with bootstrap 95% CIs for each column pair."""
    stats = _require_scipy()
    rows: list[dict[str, Any]] = []

    def _block(block: pd.DataFrame, label: str) -> None:
        for x_col, y_col in pairs:
            if x_col not in block.columns or y_col not in block.columns:
                continue
            x = pd.to_numeric(block[x_col], errors="coerce")
            y = pd.to_numeric(block[y_col], errors="coerce")
            mask = x.notna() & y.notna()
            xv, yv = x[mask].to_numpy(), y[mask].to_numpy()
            if len(xv) < 3 or np.allclose(xv, xv[0]) or np.allclose(yv, yv[0]):
                rows.append(
                    {"group": label, "x": x_col, "y": y_col, "n": len(xv),
                     "pearson_r": None, "pearson_p": None, "spearman_rho": None,
                     "spearman_p": None, "note": "insufficient or constant data"}
                )
                continue
            pearson = stats.pearsonr(xv, yv)
            spearman = stats.spearmanr(xv, yv)
            r_low, r_high = bootstrap_ci(
                lambda a, b: np.corrcoef(a, b)[0, 1], xv, yv,
                n_iterations=bootstrap_iterations, seed=seed,
            )
            rho_low, rho_high = bootstrap_ci(
                lambda a, b: stats.spearmanr(a, b).statistic, xv, yv,
                n_iterations=bootstrap_iterations, seed=seed + 1,
            )
            # Concordance correlation coefficient (Lin) - agreement, not just association.
            ccc = (
                2 * np.cov(xv, yv, ddof=1)[0, 1]
                / (xv.var(ddof=1) + yv.var(ddof=1) + (xv.mean() - yv.mean()) ** 2)
            )
            rows.append(
                {
                    "group": label,
                    "x": x_col,
                    "y": y_col,
                    "n": len(xv),
                    "pearson_r": round(float(pearson.statistic), 4),
                    "pearson_p": float(pearson.pvalue),
                    "pearson_ci95_low": round(r_low, 4),
                    "pearson_ci95_high": round(r_high, 4),
                    "spearman_rho": round(float(spearman.statistic), 4),
                    "spearman_p": float(spearman.pvalue),
                    "spearman_ci95_low": round(rho_low, 4),
                    "spearman_ci95_high": round(rho_high, 4),
                    "lin_ccc": round(float(ccc), 4),
                    "note": "",
                }
            )

    _block(frame, "ALL")
    if group_column and group_column in frame.columns:
        for key, block in frame.groupby(group_column, sort=True):
            _block(block, str(key))
    return pd.DataFrame(rows)


#: An enrichment factor needs at least this many compounds inside the cut-off to mean anything.
#: Below it the cut rounds to one compound and EF becomes a step function of the panel size.
MIN_EF_CUTOFF_COMPOUNDS = 5

#: Panels smaller than this are too small for AUROC to count as retrospective validation.
MIN_SCREEN_SIZE = 50


def classification_metrics(
    scores: Sequence[float] | np.ndarray,
    labels: Sequence[int] | np.ndarray,
    *,
    higher_is_active: bool = False,
    bootstrap_iterations: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """AUROC, PR-AUC and enrichment for an actives/decoys set, with bootstrap CIs.

    Args:
        scores: Docking scores (more negative = better) or ML predictions.
        labels: 1 for actives, 0 for decoys.
        higher_is_active: Set ``True`` when a larger score means a better binder.
    """
    try:
        from sklearn.metrics import average_precision_score, roc_auc_score
    except ImportError as exc:  # pragma: no cover - optional extra
        raise ImportError(
            "classification metrics need the 'ml' extra: pip install 'insilico-derm[ml]'"
        ) from exc

    s = np.asarray(pd.Series(scores, dtype="float64"), dtype=float)
    y = np.asarray(pd.Series(labels, dtype="float64"), dtype=float)
    mask = np.isfinite(s) & np.isfinite(y)
    s, y = s[mask], y[mask]
    if len(np.unique(y)) < 2:
        return {"n": len(y), "auroc": None, "pr_auc": None,
                "note": "need both actives and decoys"}
    direction = s if higher_is_active else -s

    auroc = float(roc_auc_score(y, direction))
    pr_auc = float(average_precision_score(y, direction))
    auroc_ci = bootstrap_ci(
        lambda a, b: roc_auc_score(b, a) if len(np.unique(b)) > 1 else np.nan,
        direction, y, n_iterations=bootstrap_iterations, seed=seed,
    )
    # Enrichment factor at the top 1, 5 and 10 per cent of the ranked list.
    order = np.argsort(-direction)
    ranked = y[order]
    n_actives = int(y.sum())
    notes: list[str] = []
    enrichment: dict[str, float | None] = {}
    for fraction in (0.01, 0.05, 0.10):
        key = f"ef_{int(fraction * 100)}pct"
        ideal_cut = fraction * len(y)
        if ideal_cut < MIN_EF_CUTOFF_COMPOUNDS:
            # With 24 compounds the top 1 per cent is 0.24 of a molecule, so the cut rounds up
            # to 1 and EF_1%, EF_5% and EF_10% all collapse onto the same single compound -
            # a step function of the panel size, not a measure of enrichment. Reporting it as
            # a number invites exactly the over-reading this guard prevents.
            enrichment[key] = None
            notes.append(
                f"{key} not reported: the top {fraction:.0%} of {len(y)} compounds is "
                f"{ideal_cut:.2f} compounds, below the {MIN_EF_CUTOFF_COMPOUNDS} needed for "
                f"the metric to be meaningful"
            )
            continue
        cut = max(1, round(ideal_cut))
        hits = float(ranked[:cut].sum())
        expected = n_actives * cut / len(y)
        enrichment[key] = round(hits / expected, 3) if expected > 0 else float("nan")

    if len(y) < MIN_SCREEN_SIZE:
        notes.append(
            f"panel of {len(y)} compounds is far below the thousands a virtual screen "
            f"normally ranks; AUROC and PR-AUC here are descriptive, not a validation"
        )
    imbalance = n_actives / len(y)
    if imbalance > 0.6 or imbalance < 0.4:
        notes.append(
            f"class imbalance {n_actives}:{len(y) - n_actives} "
            f"({imbalance:.0%} actives) inflates PR-AUC relative to a balanced set"
        )

    return {
        "n": len(y),
        "n_actives": n_actives,
        "n_decoys": int(len(y) - n_actives),
        "auroc": round(auroc, 4),
        "auroc_ci95_low": round(auroc_ci[0], 4),
        "auroc_ci95_high": round(auroc_ci[1], 4),
        "pr_auc": round(pr_auc, 4),
        **enrichment,
        "note": " | ".join(notes) or "",
    }
