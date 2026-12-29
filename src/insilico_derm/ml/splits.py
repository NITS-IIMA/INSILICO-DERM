"""Leakage-aware dataset splitting.

Random splits of a docking table leak badly: the same ligand appears against many targets,
and near-identical analogues share a scaffold. Scaffold splitting (Bemis-Murcko) keeps all
records of a scaffold on one side of the split, and :func:`leakage_report` verifies that no
ligand, InChIKey or scaffold crosses a split boundary.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

from insilico_derm.logging_utils import get_logger

LOG = get_logger(__name__)


def murcko_scaffold(smiles: str, *, generic: bool = False) -> str:
    """Bemis-Murcko scaffold SMILES; acyclic molecules return an empty scaffold marker."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return "INVALID"
    scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    if generic:
        scaffold = MurckoScaffold.MakeScaffoldGeneric(scaffold)
    smi = Chem.MolToSmiles(scaffold)
    return smi or "ACYCLIC"


@dataclass(slots=True)
class SplitReport:
    """Split composition plus explicit leakage findings."""

    strategy: str
    n_total: int
    n_train: int
    n_val: int
    n_test: int
    n_groups: int
    leaked_ligands: list[str] = field(default_factory=list)
    leaked_scaffolds: list[str] = field(default_factory=list)
    leaked_inchikeys: list[str] = field(default_factory=list)
    duplicate_rows: int = 0

    @property
    def clean(self) -> bool:
        return not (self.leaked_ligands or self.leaked_scaffolds or self.leaked_inchikeys)

    def as_dict(self) -> dict[str, Any]:
        return {
            "split_strategy": self.strategy,
            "n_total": self.n_total,
            "n_train": self.n_train,
            "n_val": self.n_val,
            "n_test": self.n_test,
            "n_groups": self.n_groups,
            "duplicate_rows": self.duplicate_rows,
            "leaked_ligands": ";".join(self.leaked_ligands) or "none",
            "leaked_scaffolds": str(len(self.leaked_scaffolds)),
            "leaked_inchikeys": ";".join(self.leaked_inchikeys) or "none",
            "leakage_clean": self.clean,
        }


def _allocate(groups: Sequence[tuple[str, list[int]]], test_size: float,
              val_size: float, n_total: int) -> tuple[list[int], list[int], list[int]]:
    """Greedy largest-group-first allocation into train/val/test."""
    n_test_target = round(test_size * n_total)
    n_val_target = round(val_size * n_total)
    test_idx: list[int] = []
    val_idx: list[int] = []
    train_idx: list[int] = []
    for _, members in groups:
        if len(test_idx) < n_test_target:
            test_idx.extend(members)
        elif len(val_idx) < n_val_target:
            val_idx.extend(members)
        else:
            train_idx.extend(members)
    if not train_idx:                     # tiny datasets: guarantee a non-empty train set
        train_idx, test_idx = test_idx, train_idx
    return sorted(train_idx), sorted(val_idx), sorted(test_idx)


def scaffold_split(
    frame: pd.DataFrame,
    *,
    smiles_column: str = "smiles",
    test_size: float = 0.25,
    val_size: float = 0.15,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, SplitReport]:
    """Split by Bemis-Murcko scaffold so no scaffold spans two subsets."""
    if smiles_column not in frame.columns:
        raise ValueError(f"scaffold split needs a {smiles_column!r} column")
    scaffolds: dict[str, list[int]] = {}
    for pos, smi in enumerate(frame[smiles_column].astype(str)):
        scaffolds.setdefault(murcko_scaffold(smi), []).append(pos)
    rng = np.random.default_rng(seed)
    ordered = sorted(scaffolds.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    # Break size ties deterministically but not alphabetically, to avoid chemotype bias.
    if len(ordered) > 1:
        sizes = np.array([len(v) for _, v in ordered])
        jitter = rng.permutation(len(ordered))
        ordered = [ordered[i] for i in np.lexsort((jitter, -sizes))]
    train, val, test = _allocate(ordered, test_size, val_size, len(frame))
    report = SplitReport(
        strategy="scaffold",
        n_total=len(frame),
        n_train=len(train),
        n_val=len(val),
        n_test=len(test),
        n_groups=len(scaffolds),
    )
    return np.asarray(train), np.asarray(val), np.asarray(test), report


def random_split(
    frame: pd.DataFrame,
    *,
    group_column: str | None = "ligand",
    test_size: float = 0.25,
    val_size: float = 0.15,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, SplitReport]:
    """Random split, grouped by ligand when ``group_column`` is given (avoids row leakage)."""
    rng = np.random.default_rng(seed)
    if group_column and group_column in frame.columns:
        groups: dict[str, list[int]] = {}
        for pos, key in enumerate(frame[group_column].astype(str)):
            groups.setdefault(key, []).append(pos)
        keys = list(groups)
        rng.shuffle(keys)
        ordered = [(k, groups[k]) for k in keys]
        n_groups = len(groups)
    else:
        order = rng.permutation(len(frame))
        ordered = [(str(i), [int(i)]) for i in order]
        n_groups = len(frame)
    train, val, test = _allocate(ordered, test_size, val_size, len(frame))
    report = SplitReport(
        strategy="random" + (f"-grouped-by-{group_column}" if group_column else ""),
        n_total=len(frame),
        n_train=len(train),
        n_val=len(val),
        n_test=len(test),
        n_groups=n_groups,
    )
    return np.asarray(train), np.asarray(val), np.asarray(test), report


def leakage_report(
    frame: pd.DataFrame,
    train_idx: Iterable[int],
    val_idx: Iterable[int],
    test_idx: Iterable[int],
    report: SplitReport,
    *,
    smiles_column: str = "smiles",
    ligand_column: str = "ligand",
    inchikey_column: str = "inchikey",
) -> SplitReport:
    """Populate ``report`` with any identifier that crosses a split boundary."""
    train = frame.iloc[list(train_idx)]
    held = pd.concat([frame.iloc[list(val_idx)], frame.iloc[list(test_idx)]])
    if ligand_column in frame.columns:
        overlap = set(train[ligand_column]) & set(held[ligand_column])
        report.leaked_ligands = sorted(map(str, overlap))
    if inchikey_column in frame.columns:
        overlap = set(train[inchikey_column]) & set(held[inchikey_column])
        report.leaked_inchikeys = sorted(map(str, overlap))
    if smiles_column in frame.columns:
        train_scaffolds = {murcko_scaffold(s) for s in train[smiles_column].astype(str)}
        held_scaffolds = {murcko_scaffold(s) for s in held[smiles_column].astype(str)}
        report.leaked_scaffolds = sorted(train_scaffolds & held_scaffolds)
    key_cols = [c for c in (ligand_column, "target") if c in frame.columns]
    if key_cols:
        report.duplicate_rows = int(frame.duplicated(subset=key_cols).sum())
    if not report.clean:
        LOG.warning(
            "leakage detected: %d ligand(s), %d scaffold(s) shared between train and held-out",
            len(report.leaked_ligands), len(report.leaked_scaffolds),
        )
    return report
