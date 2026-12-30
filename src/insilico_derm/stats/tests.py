"""Assumption-driven group comparisons with multiple-testing correction.

Flow, applied automatically and recorded in the output table:

1. Shapiro-Wilk normality test per group (n >= 3).
2. Levene's test for equality of variances.
3. Two groups  -> Welch's t-test if all groups pass normality, else Mann-Whitney U.
   3+ groups   -> Welch ANOVA if normal, else Kruskal-Wallis.
4. Post-hoc   -> Tukey HSD (parametric) or pairwise Mann-Whitney with Holm correction
   (non-parametric; the Dunn-equivalent ranking comparison).
5. Multiple-testing correction across the whole family of reported p-values
   (Benjamini-Hochberg FDR by default, Bonferroni or Holm on request).

Effect sizes are always reported: Hedges' g (two groups, parametric), rank-biserial
correlation (two groups, non-parametric), eta-squared / epsilon-squared (3+ groups).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


def _require_scipy() -> Any:
    try:
        from scipy import stats
    except ImportError as exc:  # pragma: no cover - optional extra
        raise ImportError(
            "statistics needs the 'reports' extra: pip install 'insilico-derm[reports]'"
        ) from exc
    return stats


@dataclass(slots=True)
class GroupComparison:
    """One omnibus comparison plus its post-hoc results."""

    variable: str
    grouping: str
    groups: list[str]
    n_per_group: dict[str, int]
    normality: dict[str, float]
    normal: bool
    equal_variance: bool
    test: str
    statistic: float
    p_value: float
    effect_size: float
    effect_size_name: str
    posthoc: pd.DataFrame = field(default_factory=pd.DataFrame)
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "variable": self.variable,
            "grouping": self.grouping,
            "groups": ";".join(self.groups),
            "n_per_group": ";".join(f"{k}={v}" for k, v in self.n_per_group.items()),
            "shapiro_p_min": (
                round(min(self.normality.values()), 5) if self.normality else None
            ),
            "normality_assumed": self.normal,
            "equal_variance_assumed": self.equal_variance,
            "test": self.test,
            "statistic": round(self.statistic, 4),
            "p_value_raw": self.p_value,
            "effect_size": round(self.effect_size, 4),
            "effect_size_metric": self.effect_size_name,
            "notes": " | ".join(self.notes) or "none",
        }


def _hedges_g(a: np.ndarray, b: np.ndarray) -> float:
    n1, n2 = len(a), len(b)
    if n1 < 2 or n2 < 2:
        return float("nan")
    pooled = np.sqrt(
        ((n1 - 1) * a.var(ddof=1) + (n2 - 1) * b.var(ddof=1)) / (n1 + n2 - 2)
    )
    if pooled == 0:
        return 0.0
    d = (a.mean() - b.mean()) / pooled
    correction = 1.0 - 3.0 / (4.0 * (n1 + n2) - 9.0)
    return float(d * correction)


def _rank_biserial(a: np.ndarray, b: np.ndarray, u_statistic: float) -> float:
    n1, n2 = len(a), len(b)
    if n1 == 0 or n2 == 0:
        return float("nan")
    return float(2.0 * u_statistic / (n1 * n2) - 1.0)


def _eta_squared(groups: Sequence[np.ndarray]) -> float:
    allv = np.concatenate(groups)
    grand = allv.mean()
    ss_between = sum(len(g) * (g.mean() - grand) ** 2 for g in groups)
    ss_total = ((allv - grand) ** 2).sum()
    return float(ss_between / ss_total) if ss_total > 0 else float("nan")


def _epsilon_squared(h_statistic: float, n: int, k: int) -> float:
    if n <= k:
        return float("nan")
    return float((h_statistic - k + 1) / (n - k))


def _tukey(groups: dict[str, np.ndarray]) -> pd.DataFrame:
    stats = _require_scipy()
    names = list(groups)
    try:
        result = stats.tukey_hsd(*[groups[n] for n in names])
    except Exception:  # pragma: no cover - scipy < 1.11
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            if j <= i:
                continue
            ci = result.confidence_interval()
            rows.append(
                {
                    "group_a": a,
                    "group_b": b,
                    "posthoc_test": "Tukey HSD",
                    "statistic": float(result.statistic[i, j]),
                    "p_value_raw": float(result.pvalue[i, j]),
                    "ci95_low": float(ci.low[i, j]),
                    "ci95_high": float(ci.high[i, j]),
                    "effect_size": _hedges_g(groups[a], groups[b]),
                    "effect_size_metric": "hedges_g",
                }
            )
    return pd.DataFrame(rows)


def _pairwise_mannwhitney(groups: dict[str, np.ndarray]) -> pd.DataFrame:
    stats = _require_scipy()
    names = list(groups)
    rows: list[dict[str, Any]] = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if len(groups[a]) < 1 or len(groups[b]) < 1:
                continue
            res = stats.mannwhitneyu(groups[a], groups[b], alternative="two-sided")
            rows.append(
                {
                    "group_a": a,
                    "group_b": b,
                    "posthoc_test": "Mann-Whitney U (Dunn-equivalent)",
                    "statistic": float(res.statistic),
                    "p_value_raw": float(res.pvalue),
                    "ci95_low": None,
                    "ci95_high": None,
                    "effect_size": _rank_biserial(groups[a], groups[b], float(res.statistic)),
                    "effect_size_metric": "rank_biserial_r",
                }
            )
    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame["p_value_holm"] = correct_pvalues(frame["p_value_raw"], method="holm")
    return frame


def compare_groups(
    frame: pd.DataFrame,
    value_column: str,
    group_column: str,
    *,
    alpha: float = 0.05,
    min_group_size: int = 2,
) -> GroupComparison:
    """Run the full assumption-driven comparison of ``value_column`` across groups."""
    stats = _require_scipy()
    if value_column not in frame.columns or group_column not in frame.columns:
        raise ValueError(f"need columns {value_column!r} and {group_column!r}")
    groups: dict[str, np.ndarray] = {}
    for key, block in frame.groupby(group_column, sort=True):
        values = pd.to_numeric(block[value_column], errors="coerce").dropna().to_numpy()
        if len(values) >= min_group_size:
            groups[str(key)] = values
    notes: list[str] = []
    if len(groups) < 2:
        return GroupComparison(
            variable=value_column, grouping=group_column, groups=list(groups),
            n_per_group={k: len(v) for k, v in groups.items()}, normality={},
            normal=False, equal_variance=False, test="not_run",
            statistic=float("nan"), p_value=float("nan"), effect_size=float("nan"),
            effect_size_name="n/a",
            notes=[f"fewer than two groups with n>={min_group_size}"],
        )

    normality: dict[str, float] = {}
    for name, values in groups.items():
        if len(values) >= 3:
            try:
                normality[name] = float(stats.shapiro(values).pvalue)
            except ValueError:  # pragma: no cover - identical values
                normality[name] = 1.0
        else:
            notes.append(f"group {name} has n<3; normality untested (assumed non-normal)")
    normal = bool(normality) and all(p > alpha for p in normality.values()) and \
        len(normality) == len(groups)
    try:
        levene_p = float(stats.levene(*groups.values()).pvalue)
    except ValueError:  # pragma: no cover
        levene_p = float("nan")
    equal_var = bool(np.isfinite(levene_p) and levene_p > alpha)

    names = list(groups)
    if len(groups) == 2:
        a, b = groups[names[0]], groups[names[1]]
        if normal:
            res = stats.ttest_ind(a, b, equal_var=False)
            test = "Welch t-test"
            effect, effect_name = _hedges_g(a, b), "hedges_g"
        else:
            res = stats.mannwhitneyu(a, b, alternative="two-sided")
            test = "Mann-Whitney U"
            effect = _rank_biserial(a, b, float(res.statistic))
            effect_name = "rank_biserial_r"
        posthoc = pd.DataFrame()
    else:
        group_arrays: list[np.ndarray] = list(groups.values())
        if normal:
            try:
                res = stats.alexandergovern(*group_arrays)
                statistic = float(res.statistic)
                pvalue = float(res.pvalue)
                test = "Welch ANOVA (Alexander-Govern)"
            except Exception:  # pragma: no cover - scipy fallback
                res = stats.f_oneway(*group_arrays)
                statistic, pvalue = float(res.statistic), float(res.pvalue)
                test = "One-way ANOVA"
            effect, effect_name = _eta_squared(group_arrays), "eta_squared"
            posthoc = _tukey(groups)
            return GroupComparison(
                variable=value_column, grouping=group_column, groups=names,
                n_per_group={k: len(v) for k, v in groups.items()}, normality=normality,
                normal=normal, equal_variance=equal_var, test=test, statistic=statistic,
                p_value=pvalue, effect_size=effect, effect_size_name=effect_name,
                posthoc=posthoc, notes=notes,
            )
        res = stats.kruskal(*group_arrays)
        test = "Kruskal-Wallis H"
        effect = _epsilon_squared(
            float(res.statistic), sum(len(v) for v in group_arrays), len(group_arrays)
        )
        effect_name = "epsilon_squared"
        posthoc = _pairwise_mannwhitney(groups)

    return GroupComparison(
        variable=value_column, grouping=group_column, groups=names,
        n_per_group={k: len(v) for k, v in groups.items()}, normality=normality,
        normal=normal, equal_variance=equal_var, test=test,
        statistic=float(res.statistic), p_value=float(res.pvalue),
        effect_size=effect, effect_size_name=effect_name, posthoc=posthoc, notes=notes,
    )


def correct_pvalues(
    pvalues: Sequence[float] | pd.Series, *, method: str = "fdr_bh"
) -> np.ndarray:
    """Multiple-testing correction. Falls back to a local implementation without statsmodels."""
    p = np.asarray(pd.Series(pvalues, dtype="float64"), dtype=float)
    finite = np.isfinite(p)
    out = np.full_like(p, np.nan, dtype=float)
    if method == "none" or not finite.any():
        return p
    try:
        from statsmodels.stats.multitest import multipletests

        out[finite] = multipletests(p[finite], method=method)[1]
        return out
    except ImportError:  # pragma: no cover - statsmodels missing
        pass
    values = p[finite]
    n = len(values)
    if method == "bonferroni":
        out[finite] = np.minimum(1.0, values * n)
    elif method == "holm":
        order = np.argsort(values)
        adjusted = np.empty(n)
        running = 0.0
        for rank, idx in enumerate(order):
            running = max(running, (n - rank) * values[idx])
            adjusted[idx] = min(1.0, running)
        out[finite] = adjusted
    else:  # Benjamini-Hochberg
        order = np.argsort(values)
        adjusted = np.empty(n)
        running = 1.0
        for rank in range(n - 1, -1, -1):
            idx = order[rank]
            running = min(running, values[idx] * n / (rank + 1))
            adjusted[idx] = min(1.0, running)
        out[finite] = adjusted
    return out


def comparison_table(
    comparisons: Sequence[GroupComparison], *, method: str = "fdr_bh", alpha: float = 0.05
) -> pd.DataFrame:
    """Assemble comparisons into one table with family-wise corrected p-values."""
    if not comparisons:
        return pd.DataFrame()
    frame = pd.DataFrame([c.as_dict() for c in comparisons])
    frame["p_value_adjusted"] = correct_pvalues(frame["p_value_raw"], method=method)
    frame["correction_method"] = method
    frame["significant"] = frame["p_value_adjusted"] < alpha
    return frame


def posthoc_table(
    comparisons: Sequence[GroupComparison], *, method: str = "fdr_bh", alpha: float = 0.05
) -> pd.DataFrame:
    """Assemble every post-hoc result with its own corrected p-values."""
    blocks = []
    for comparison in comparisons:
        if comparison.posthoc.empty:
            continue
        block = comparison.posthoc.copy()
        block.insert(0, "grouping", comparison.grouping)
        block.insert(0, "variable", comparison.variable)
        blocks.append(block)
    if not blocks:
        return pd.DataFrame()
    frame = pd.concat(blocks, ignore_index=True)
    frame["p_value_adjusted"] = correct_pvalues(frame["p_value_raw"], method=method)
    frame["correction_method"] = method
    frame["significant"] = frame["p_value_adjusted"] < alpha
    return frame
