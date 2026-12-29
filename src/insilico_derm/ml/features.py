"""Feature construction for pose rescoring.

Features combine (a) ligand physicochemistry, (b) docking-pose geometry and (c) the
interaction fingerprint. Target identity is encoded as a one-hot block so a single model
can rescore across a panel, while remaining inspectable.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

FEATURE_COLUMNS: tuple[str, ...] = (
    "dg_kcal_mol",
    "score_mean_kcal_mol",
    "score_spread_kcal_mol",
    "n_poses",
    "mw",
    "clogp",
    "tpsa",
    "hbd",
    "hba",
    "rotatable_bonds",
    "heavy_atoms",
    "aromatic_rings",
    "fraction_csp3",
    "molar_refractivity",
    "formal_charge",
    "n_hbonds",
    "n_hydrophobic",
    "n_pi_stacking",
    "n_cation_pi",
    "n_salt_bridges",
    "n_metal_contacts",
    "n_interacting_residues",
    "hbond_min_distance_a",
    "ligand_efficiency",
)


def build_feature_matrix(
    merged: pd.DataFrame,
    *,
    target_column: str = "target",
    feature_columns: Sequence[str] = FEATURE_COLUMNS,
    one_hot_targets: bool = True,
) -> tuple[np.ndarray, list[str], pd.DataFrame]:
    """Assemble the design matrix from the merged docking/descriptor/interaction table.

    Returns:
        ``(X, feature_names, frame_used)`` where ``frame_used`` is the row-aligned subset
        of ``merged`` that survived missing-value handling.
    """
    present = [c for c in feature_columns if c in merged.columns]
    if not present:
        raise ValueError("none of the requested feature columns are present")
    frame = merged.copy()
    block = frame[present].apply(pd.to_numeric, errors="coerce")
    # Median imputation keeps every docking record usable; the imputed columns are reported.
    medians = block.median(numeric_only=True)
    block = block.fillna(medians).fillna(0.0)
    names = list(present)
    matrices = [block.to_numpy(dtype=float)]
    if one_hot_targets and target_column in frame.columns:
        dummies = pd.get_dummies(frame[target_column].astype(str), prefix="target")
        matrices.append(dummies.to_numpy(dtype=float))
        names += list(dummies.columns)
    return np.hstack(matrices), names, frame
