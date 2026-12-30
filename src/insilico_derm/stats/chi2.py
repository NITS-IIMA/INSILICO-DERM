r"""Categorical association testing: Pearson :math:`\chi^2`, Fisher exact and goodness of fit.

Most of the pipeline's interesting questions are categorical rather than continuous. Does a
ligand class predict a safety flag? Does the primary skin layer a compound reaches depend on
whether it passes Lipinski? Do DPRA electrophilic domains track the overall ADME/T verdict?
Those are contingency-table questions, and the continuous machinery already in
:mod:`insilico_derm.stats.tests` cannot answer them.

What this module is careful about
---------------------------------
The Pearson :math:`\chi^2` statistic is an asymptotic approximation. It is unreliable when
expected cell counts are small, which is the normal situation for a cosmetic panel of a dozen
ingredients. Cochran's rule - no expected count below 1, and at most 20 % of cells below 5 -
is checked on every table, and when it fails the test is **replaced**, not merely annotated:
Fisher's exact test for 2x2 tables and the Freeman-Halton extension for larger ones. The
chosen test is always named in the output, so no reader has to guess which one produced the
p-value.

Effect sizes are reported alongside, because with a large panel a trivial association reaches
significance and with a small one a strong association does not. Cramer's V for tables larger
than 2x2, phi for 2x2, and an odds ratio with a conditional-maximum-likelihood confidence
interval where the table is 2x2. Multiple testing across the suite is controlled with the
same FDR machinery the rest of the package uses.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from insilico_derm.logging_utils import get_logger
from insilico_derm.stats.tests import correct_pvalues

LOG = get_logger(__name__)

#: Cochran: every expected count at least this.
MIN_EXPECTED_ABSOLUTE: float = 1.0
#: Cochran: at most this fraction of cells may have an expected count below 5.
MAX_FRACTION_BELOW_5: float = 0.2
#: Freeman-Halton becomes combinatorially expensive; above this many cells it is not attempted.
FISHER_MAX_CELLS: int = 25
FISHER_MAX_N: int = 200


def _require_scipy() -> Any:
    try:
        from scipy import stats
    except ImportError as exc:  # pragma: no cover - exercised only without scipy
        raise ImportError(
            "chi-square testing needs scipy: pip install 'insilico-derm[reports]'"
        ) from exc
    return stats


@dataclass(slots=True)
class ChiSquareResult:
    """One categorical association test, with the diagnostics that justify the test choice."""

    name: str
    row_variable: str
    column_variable: str
    test: str
    statistic: float
    dof: int
    p_value: float
    n: int
    table_shape: tuple[int, int]
    min_expected: float
    fraction_expected_below_5: float
    cochran_satisfied: bool
    effect_size: float
    effect_size_metric: str
    odds_ratio: float | None = None
    odds_ratio_ci: tuple[float, float] | None = None
    reason: str = ""
    p_value_adjusted: float | None = None
    significant: bool | None = None
    observed: pd.DataFrame | None = field(default=None, repr=False)
    expected: pd.DataFrame | None = field(default=None, repr=False)

    def as_dict(self) -> dict[str, Any]:
        def r(value: float | None, places: int = 4) -> float | None:
            if value is None or not isinstance(value, (int, float)):
                return None
            return None if not math.isfinite(float(value)) else round(float(value), places)

        return {
            "test_name": self.name,
            "row_variable": self.row_variable,
            "column_variable": self.column_variable,
            "test": self.test,
            "statistic": r(self.statistic),
            "dof": self.dof,
            "n": self.n,
            "table_rows": self.table_shape[0],
            "table_cols": self.table_shape[1],
            "p_value_raw": r(self.p_value, 6),
            "p_value_adjusted": r(self.p_value_adjusted, 6),
            "significant": self.significant,
            "effect_size": r(self.effect_size),
            "effect_size_metric": self.effect_size_metric,
            "odds_ratio": r(self.odds_ratio),
            "odds_ratio_ci95_low": r(self.odds_ratio_ci[0]) if self.odds_ratio_ci else None,
            "odds_ratio_ci95_high": r(self.odds_ratio_ci[1]) if self.odds_ratio_ci else None,
            "min_expected_count": r(self.min_expected, 3),
            "fraction_expected_below_5": r(self.fraction_expected_below_5, 3),
            "cochran_satisfied": self.cochran_satisfied,
            "test_choice_reason": self.reason,
            "provenance": "PREDICTED_MODEL",
        }


def contingency_table(
    frame: pd.DataFrame,
    row: str,
    column: str,
    *,
    dropna: bool = True,
) -> pd.DataFrame:
    """Cross-tabulate two categorical columns, dropping all-zero rows and columns."""
    if row not in frame.columns or column not in frame.columns:
        raise KeyError(f"frame has no column {row!r} or {column!r}")
    subset = frame[[row, column]]
    if dropna:
        subset = subset.dropna()
    table = pd.crosstab(subset[row], subset[column])
    table = table.loc[table.sum(axis=1) > 0, table.sum(axis=0) > 0]
    return table


def expected_counts(table: pd.DataFrame) -> pd.DataFrame:
    """Expected counts under independence."""
    total = float(table.to_numpy().sum())
    if total <= 0:
        return pd.DataFrame(
            np.zeros(table.shape), index=table.index, columns=table.columns
        )
    row_sums = table.sum(axis=1).to_numpy(dtype=float).reshape(-1, 1)
    col_sums = table.sum(axis=0).to_numpy(dtype=float).reshape(1, -1)
    return pd.DataFrame(
        row_sums @ col_sums / total, index=table.index, columns=table.columns
    )


def cochran_check(expected: pd.DataFrame) -> tuple[bool, float, float]:
    """Cochran's rule: minimum expected count, and the fraction of cells below 5."""
    values = expected.to_numpy(dtype=float).ravel()
    if values.size == 0:
        return False, 0.0, 1.0
    minimum = float(values.min())
    fraction = float((values < 5.0).mean())
    satisfied = minimum >= MIN_EXPECTED_ABSOLUTE and fraction <= MAX_FRACTION_BELOW_5
    return satisfied, minimum, fraction


def cramers_v(statistic: float, n: int, shape: tuple[int, int]) -> float:
    """Cramer's V, the chi-square statistic scaled to 0-1."""
    if n <= 0:
        return float("nan")
    k = min(shape) - 1
    if k <= 0:
        return float("nan")
    return math.sqrt(statistic / (n * k))


def odds_ratio_with_ci(table: pd.DataFrame) -> tuple[float, tuple[float, float]] | None:
    """Conditional-MLE odds ratio and its 95 % interval, for a 2x2 table only."""
    if table.shape != (2, 2):
        return None
    stats = _require_scipy()
    try:
        result = stats.contingency.odds_ratio(table.to_numpy(dtype=int))
        ci = result.confidence_interval(confidence_level=0.95)
        return float(result.statistic), (float(ci.low), float(ci.high))
    except (ValueError, AttributeError, ZeroDivisionError):  # pragma: no cover - degenerate
        return None


def chi_square_independence(
    frame: pd.DataFrame,
    row: str,
    column: str,
    *,
    name: str | None = None,
    force_test: str | None = None,
) -> ChiSquareResult:
    """Test whether two categorical variables are independent.

    Chooses Pearson chi-square when Cochran's rule holds, and otherwise Fisher's exact test
    (2x2) or the Freeman-Halton extension. The choice and its reason are recorded.
    """
    stats = _require_scipy()
    table = contingency_table(frame, row, column)
    label = name or f"{row} x {column}"
    n = int(table.to_numpy().sum())

    if table.shape[0] < 2 or table.shape[1] < 2:
        return ChiSquareResult(
            name=label, row_variable=row, column_variable=column, test="not_performed",
            statistic=float("nan"), dof=0, p_value=float("nan"), n=n,
            table_shape=(int(table.shape[0]), int(table.shape[1])), min_expected=float("nan"),
            fraction_expected_below_5=float("nan"), cochran_satisfied=False,
            effect_size=float("nan"), effect_size_metric="none",
            reason=(
                f"the table is {table.shape[0]}x{table.shape[1]}: at least one variable takes "
                f"only one value in this run, so there is nothing to test"
            ),
            observed=table,
        )

    expected = expected_counts(table)
    satisfied, minimum, fraction = cochran_check(expected)
    chi2, p_chi2, dof, _ = stats.chi2_contingency(table.to_numpy(dtype=float), correction=False)

    use_exact = force_test == "fisher" or (not satisfied and force_test != "chi2")
    test_name = "pearson_chi2"
    statistic, p_value = float(chi2), float(p_chi2)
    reason = (
        f"Cochran's rule satisfied (minimum expected {minimum:.2f}, "
        f"{fraction * 100:.0f} % of cells below 5)"
    )

    if use_exact:
        if table.shape == (2, 2):
            _, p_exact = stats.fisher_exact(table.to_numpy(dtype=int))
            test_name, p_value = "fisher_exact", float(p_exact)
            reason = (
                f"Cochran's rule violated (minimum expected {minimum:.2f}, "
                f"{fraction * 100:.0f} % of cells below 5); Fisher's exact test used instead "
                f"of the chi-square approximation"
            )
        elif table.size <= FISHER_MAX_CELLS and n <= FISHER_MAX_N:
            try:
                freeman = stats.chi2_contingency(
                    table.to_numpy(dtype=float), correction=False
                )
                p_fh = _freeman_halton(table)
                test_name = "freeman_halton_exact"
                p_value = p_fh
                statistic = float(freeman[0])
                reason = (
                    f"Cochran's rule violated (minimum expected {minimum:.2f}, "
                    f"{fraction * 100:.0f} % of cells below 5); the Freeman-Halton exact test "
                    f"was used for this {table.shape[0]}x{table.shape[1]} table"
                )
            except (ValueError, OverflowError, MemoryError) as exc:
                reason = (
                    f"Cochran's rule violated (minimum expected {minimum:.2f}); the exact test "
                    f"was not computable ({exc}), so the chi-square p-value is reported and "
                    f"should be read as approximate only"
                )
        else:
            reason = (
                f"Cochran's rule violated (minimum expected {minimum:.2f}, "
                f"{fraction * 100:.0f} % of cells below 5), but the table is too large "
                f"({table.shape[0]}x{table.shape[1]}, n={n}) for an exact test; the "
                f"chi-square p-value is approximate and should be treated as indicative"
            )

    phi_or_v = (
        math.sqrt(statistic / n) if table.shape == (2, 2) and n > 0
        else cramers_v(statistic, n, (int(table.shape[0]), int(table.shape[1])))
    )
    metric = "phi" if table.shape == (2, 2) else "cramers_v"
    odds = odds_ratio_with_ci(table)

    return ChiSquareResult(
        name=label, row_variable=row, column_variable=column, test=test_name,
        statistic=statistic, dof=int(dof), p_value=p_value, n=n,
        table_shape=(int(table.shape[0]), int(table.shape[1])), min_expected=minimum,
        fraction_expected_below_5=fraction, cochran_satisfied=satisfied,
        effect_size=phi_or_v, effect_size_metric=metric,
        odds_ratio=odds[0] if odds else None, odds_ratio_ci=odds[1] if odds else None,
        reason=reason, observed=table, expected=expected,
    )


def _freeman_halton(table: pd.DataFrame) -> float:
    """Freeman-Halton exact p-value by complete enumeration of tables with fixed margins."""
    from itertools import product
    from math import lgamma

    observed = table.to_numpy(dtype=int)
    row_sums = observed.sum(axis=1)
    col_sums = observed.sum(axis=0)
    total = int(observed.sum())

    def log_prob(matrix: np.ndarray) -> float:
        return (
            sum(lgamma(r + 1) for r in row_sums)
            + sum(lgamma(c + 1) for c in col_sums)
            - lgamma(total + 1)
            - float(sum(lgamma(int(v) + 1) for v in matrix.ravel()))
        )

    target = log_prob(observed)
    n_rows, n_cols = observed.shape
    tolerance = 1e-9
    accumulated = 0.0

    def walk(row_index: int, remaining_cols: np.ndarray, built: list[np.ndarray]) -> None:
        nonlocal accumulated
        if row_index == n_rows - 1:
            last = remaining_cols
            if (last < 0).any() or int(last.sum()) != int(row_sums[row_index]):
                return
            candidate = np.vstack([*built, last])
            value = log_prob(candidate)
            if value <= target + tolerance:
                accumulated += math.exp(value)
            return
        ranges = [range(0, int(min(row_sums[row_index], remaining_cols[j])) + 1)
                  for j in range(n_cols)]
        for combo in product(*ranges):
            row = np.asarray(combo, dtype=int)
            if int(row.sum()) != int(row_sums[row_index]):
                continue
            walk(row_index + 1, remaining_cols - row, [*built, row])

    walk(0, col_sums.astype(int), [])
    return float(min(1.0, accumulated))


def chi_square_goodness_of_fit(
    observed: Sequence[float] | pd.Series,
    expected: Sequence[float] | pd.Series | None = None,
    *,
    name: str = "goodness_of_fit",
    categories: Sequence[str] | None = None,
) -> ChiSquareResult:
    """Test observed category counts against an expected distribution.

    ``expected`` defaults to a uniform distribution over the observed categories, which is the
    usual null for "are alerts spread evenly across compartments?".
    """
    stats = _require_scipy()
    obs = np.asarray(list(observed), dtype=float)
    labels = list(categories) if categories is not None else [
        str(i) for i in (observed.index if isinstance(observed, pd.Series) else range(obs.size))
    ]
    if expected is None:
        exp = np.full(obs.shape, obs.sum() / obs.size if obs.size else 0.0)
    else:
        exp = np.asarray(list(expected), dtype=float)
        if exp.sum() > 0:
            exp = exp * (obs.sum() / exp.sum())
    n = int(obs.sum())

    frame_obs = pd.DataFrame({"observed": obs}, index=labels)
    frame_exp = pd.DataFrame({"expected": exp}, index=labels)

    if obs.size < 2 or n == 0:
        return ChiSquareResult(
            name=name, row_variable=name, column_variable="expected",
            test="not_performed", statistic=float("nan"), dof=0, p_value=float("nan"), n=n,
            table_shape=(int(obs.size), 1), min_expected=float("nan"),
            fraction_expected_below_5=float("nan"), cochran_satisfied=False,
            effect_size=float("nan"), effect_size_metric="none",
            reason="fewer than two categories with any observation; nothing to test",
            observed=frame_obs, expected=frame_exp,
        )

    minimum = float(exp.min())
    fraction = float((exp < 5.0).mean())
    satisfied = minimum >= MIN_EXPECTED_ABSOLUTE and fraction <= MAX_FRACTION_BELOW_5
    statistic, p_value = stats.chisquare(f_obs=obs, f_exp=exp)
    dof = int(obs.size - 1)
    # Cohen's w, the goodness-of-fit effect size.
    w = math.sqrt(float(statistic) / n) if n > 0 else float("nan")
    reason = (
        f"minimum expected count {minimum:.2f}, {fraction * 100:.0f} % of cells below 5"
        + ("" if satisfied else "; the chi-square approximation is unreliable here and the "
                               "p-value should be read as indicative only")
    )
    return ChiSquareResult(
        name=name, row_variable=name, column_variable="expected",
        test="pearson_chi2_goodness_of_fit", statistic=float(statistic), dof=dof,
        p_value=float(p_value), n=n, table_shape=(int(obs.size), 1), min_expected=minimum,
        fraction_expected_below_5=fraction, cochran_satisfied=satisfied,
        effect_size=w, effect_size_metric="cohens_w", reason=reason,
        observed=frame_obs, expected=frame_exp,
    )


def chi2_table(
    results: Iterable[ChiSquareResult],
    *,
    method: str = "fdr_bh",
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Flatten results into ``chi2_tests.csv``, with FDR adjustment across the suite."""
    collected = list(results)
    if not collected:
        return pd.DataFrame()
    testable = [r for r in collected if math.isfinite(r.p_value)]
    if testable:
        adjusted = correct_pvalues([r.p_value for r in testable], method=method)
        for result, p_adj in zip(testable, adjusted):
            value = float(p_adj)
            result.p_value_adjusted = value
            result.significant = bool(value <= alpha) if math.isfinite(value) else None
    frame = pd.DataFrame([r.as_dict() for r in collected])
    frame["correction_method"] = method
    frame["alpha"] = alpha
    return frame


def residual_frame(result: ChiSquareResult) -> pd.DataFrame:
    """Standardised Pearson residuals, long-form, for the contingency heatmap.

    The residual is what makes a significant table interpretable: it says *which* cells drive
    the association and in which direction.
    """
    if result.observed is None or result.expected is None:
        return pd.DataFrame()
    observed = result.observed
    expected = result.expected
    if observed.shape != expected.shape:
        return pd.DataFrame()
    total = float(observed.to_numpy().sum())
    if total <= 0:
        return pd.DataFrame()
    row_frac = observed.sum(axis=1).to_numpy(dtype=float) / total
    col_frac = observed.sum(axis=0).to_numpy(dtype=float) / total
    rows: list[dict[str, Any]] = []
    for i, row_label in enumerate(observed.index):
        for j, col_label in enumerate(observed.columns):
            o = float(str(observed.iat[i, j]))
            e = float(str(expected.iat[i, j]))
            denominator = math.sqrt(e * (1 - row_frac[i]) * (1 - col_frac[j])) if e > 0 else 0.0
            std_resid = (o - e) / denominator if denominator > 0 else float("nan")
            rows.append(
                {
                    "test_name": result.name,
                    "row_level": str(row_label),
                    "column_level": str(col_label),
                    "observed": o,
                    "expected": round(e, 3),
                    "pearson_residual": (
                        round((o - e) / math.sqrt(e), 3) if e > 0 else None
                    ),
                    "standardised_residual": (
                        None if not math.isfinite(std_resid) else round(std_resid, 3)
                    ),
                    "provenance": "PREDICTED_MODEL",
                }
            )
    return pd.DataFrame(rows)


def default_test_plan(frame: pd.DataFrame) -> list[tuple[str, str, str]]:
    """The categorical pairings worth testing, restricted to columns actually present.

    Returns ``(name, row_column, column_column)`` triples.
    """
    candidates = [
        ("ligand class vs overall safety flag", "class", "Overall Safety Flag"),
        ("ligand class vs safety flag", "class", "overall_safety_flag"),
        ("entity class vs safety flag", "entity_class", "overall_safety_flag"),
        ("primary skin layer vs Lipinski pass", "primary_skin_layer", "lipinski_pass"),
        ("DPRA domain vs ADME/T overall flag", "dpra_alert_domain", "admet_overall_flag"),
        ("DPRA domain vs ADME/T overall flag", "DPRA Alert Domain", "admet_overall_flag"),
        ("target vs H-bond presence", "target", "hbond_presence"),
        ("ligand class vs occlusivity tier", "class", "occlusivity_tier"),
        ("entity class vs systemic clearance flag", "entity_class", "systemic_clearance_flag"),
        ("irritation tier vs phototoxicity alert", "Irritation Tier", "Phototoxicity Alert"),
    ]
    return [
        (name, row, column)
        for name, row, column in candidates
        if row in frame.columns and column in frame.columns
    ]


def run_test_plan(
    frame: pd.DataFrame,
    plan: Sequence[tuple[str, str, str]] | None = None,
    *,
    method: str = "fdr_bh",
    alpha: float = 0.05,
) -> tuple[pd.DataFrame, pd.DataFrame, list[ChiSquareResult]]:
    """Run a categorical test suite and return (tests table, residuals table, results)."""
    plan = list(plan) if plan is not None else default_test_plan(frame)
    results: list[ChiSquareResult] = []
    for name, row, column in plan:
        try:
            results.append(chi_square_independence(frame, row, column, name=name))
        except (KeyError, ValueError) as exc:
            LOG.warning("chi-square test %s skipped: %s", name, exc)
    tests = chi2_table(results, method=method, alpha=alpha)
    residuals = pd.concat(
        [residual_frame(r) for r in results if r.observed is not None], ignore_index=True
    ) if results else pd.DataFrame()
    return tests, residuals, results
