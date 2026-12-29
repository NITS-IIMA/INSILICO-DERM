"""Descriptive statistics per group (target, chemical class, skin layer)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd


def describe_series(values: Sequence[float] | np.ndarray | pd.Series) -> dict[str, float]:
    """Mean, SD, median, IQR, min/max, n and SEM for one vector."""
    series = pd.Series(values, dtype="float64").dropna()
    n = int(series.size)
    if n == 0:
        return {k: float("nan") for k in
                ("n", "mean", "sd", "sem", "median", "q1", "q3", "iqr", "min", "max",
                 "ci95_low", "ci95_high", "cv_percent")}
    sd = float(series.std(ddof=1)) if n > 1 else 0.0
    sem = sd / np.sqrt(n) if n > 1 else 0.0
    q1, q3 = float(series.quantile(0.25)), float(series.quantile(0.75))
    mean = float(series.mean())
    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "sem": float(sem),
        "median": float(series.median()),
        "q1": q1,
        "q3": q3,
        "iqr": q3 - q1,
        "min": float(series.min()),
        "max": float(series.max()),
        "ci95_low": mean - 1.96 * sem,
        "ci95_high": mean + 1.96 * sem,
        "cv_percent": float(abs(sd / mean) * 100.0) if mean else float("nan"),
    }


def descriptive_table(
    frame: pd.DataFrame,
    value_column: str,
    group_columns: Sequence[str] = (),
    *,
    round_to: int = 4,
) -> pd.DataFrame:
    """Descriptive statistics of ``value_column``, overall and per group."""
    if value_column not in frame.columns:
        raise ValueError(f"column {value_column!r} not found")
    rows: list[dict[str, object]] = []
    overall = describe_series(frame[value_column])
    rows.append({"grouping": "ALL", "group": "all", "variable": value_column, **overall})
    for column in group_columns:
        if column not in frame.columns:
            continue
        for key, block in frame.groupby(column, sort=True):
            rows.append(
                {
                    "grouping": column,
                    "group": str(key),
                    "variable": value_column,
                    **describe_series(block[value_column]),
                }
            )
    out = pd.DataFrame(rows)
    numeric = out.select_dtypes(include="number").columns
    out[numeric] = out[numeric].round(round_to)
    return out
