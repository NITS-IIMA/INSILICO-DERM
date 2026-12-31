r"""Enrichment metrics and property-matched decoy generation.

A docking setup is only credible if it separates molecules known to bind from molecules that
should not. Enrichment measures that: dock a set of actives together with a much larger set of
decoys and ask how far up the ranking the actives land.

The decoys have to be chosen carefully. If they differ from the actives in molecular weight,
lipophilicity or formal charge, the scoring function can rank the actives first for reasons
that have nothing to do with recognition - Vina's score correlates strongly with heavy-atom
count, so a set of actives heavier than its decoys produces excellent-looking enrichment on a
receptor that does nothing. Decoys here are therefore matched on MW, cLogP, formal charge,
rotatable bonds and hydrogen-bond counts, while being topologically dissimilar to the actives
(Tanimoto on Morgan fingerprints), which is the DUD-E construction.

Metrics
-------
**AUROC** - probability a random active outranks a random decoy. 0.5 is random.

**BEDROC** (Truchon & Bayly 2007) with :math:`\alpha = 20`, which concentrates about 80 % of
the weight in the top 8 % of the ranking. It answers the question a screening campaign
actually asks - are the actives at the *top*? - which AUROC does not.

**EF@x%** - enrichment factor, the hit rate in the top x % divided by the overall hit rate.

Every metric is withheld when the set is too small for it to mean anything, rather than
reported with a wide silent error.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors, rdFingerprintGenerator, rdMolDescriptors

from insilico_derm.logging_utils import get_logger

LOG = get_logger(__name__)

#: Below this many actives, enrichment statistics are not reported.
MIN_ACTIVES: int = 5
#: Below this many decoys per active, the ranking is too short to be informative.
MIN_DECOYS_PER_ACTIVE: int = 5
#: Truchon & Bayly's recommended early-recognition weight.
BEDROC_ALPHA: float = 20.0


@dataclass(slots=True)
class DecoySpec:
    """Property window within which a decoy counts as matched to an active."""

    mw_tolerance: float = 25.0
    clogp_tolerance: float = 1.0
    rotatable_tolerance: int = 2
    hbd_tolerance: int = 1
    hba_tolerance: int = 2
    require_same_charge: bool = True
    max_tanimoto: float = 0.35
    decoys_per_active: int = 25


def _properties(mol: Chem.Mol) -> dict[str, float]:
    return {
        "mw": float(Descriptors.MolWt(mol)),
        "clogp": float(Descriptors.MolLogP(mol)),
        "rotatable": float(rdMolDescriptors.CalcNumRotatableBonds(mol)),
        "hbd": float(rdMolDescriptors.CalcNumHBD(mol)),
        "hba": float(rdMolDescriptors.CalcNumHBA(mol)),
        "charge": float(Chem.GetFormalCharge(mol)),
    }


def _fingerprint(mol: Chem.Mol) -> Any:
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    return generator.GetFingerprint(mol)


def property_matched_decoys(
    actives: Sequence[tuple[str, Chem.Mol]],
    candidates: Sequence[tuple[str, Chem.Mol]],
    spec: DecoySpec | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Select decoys from ``candidates`` matched to ``actives`` on physical properties.

    Returns the selection table and any warnings. A candidate is rejected when it is too
    similar to an active (it might be a real binder) or when its properties fall outside the
    window, so that enrichment cannot be won on size alone.
    """
    spec = spec or DecoySpec()
    warnings: list[str] = []
    active_props = {name: _properties(mol) for name, mol in actives}
    active_fps = {name: _fingerprint(mol) for name, mol in actives}

    rows: list[dict[str, Any]] = []
    used: set[str] = set()
    for active_name, _ in actives:
        want = active_props[active_name]
        chosen = 0
        for cand_name, cand_mol in candidates:
            if chosen >= spec.decoys_per_active:
                break
            if cand_name in used or cand_name in active_props:
                continue
            props = _properties(cand_mol)
            if spec.require_same_charge and props["charge"] != want["charge"]:
                continue
            if abs(props["mw"] - want["mw"]) > spec.mw_tolerance:
                continue
            if abs(props["clogp"] - want["clogp"]) > spec.clogp_tolerance:
                continue
            if abs(props["rotatable"] - want["rotatable"]) > spec.rotatable_tolerance:
                continue
            if abs(props["hbd"] - want["hbd"]) > spec.hbd_tolerance:
                continue
            if abs(props["hba"] - want["hba"]) > spec.hba_tolerance:
                continue
            similarity = max(
                DataStructs.TanimotoSimilarity(_fingerprint(cand_mol), fp)
                for fp in active_fps.values()
            )
            if similarity > spec.max_tanimoto:
                continue
            used.add(cand_name)
            chosen += 1
            rows.append(
                {
                    "decoy": cand_name,
                    "matched_to_active": active_name,
                    "mw": round(props["mw"], 2),
                    "clogp": round(props["clogp"], 2),
                    "formal_charge": int(props["charge"]),
                    "rotatable_bonds": int(props["rotatable"]),
                    "max_tanimoto_to_active": round(similarity, 3),
                    "provenance": "PREDICTED_RULE_BASED",
                }
            )
        if chosen < spec.decoys_per_active:
            warnings.append(
                f"{active_name}: only {chosen} of {spec.decoys_per_active} matched decoys "
                f"were available in the candidate pool"
            )
    return pd.DataFrame(rows), warnings


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Area under the ROC curve, computed from ranks so ties are handled correctly.

    ``scores`` are docking energies, where lower is better, so they are negated first.
    """
    ranked = pd.Series(-np.asarray(scores, dtype=float)).rank()
    positives = labels == 1
    n_pos = int(positives.sum())
    n_neg = int((~positives).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    rank_sum = float(ranked[positives].sum())
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def bedroc(scores: np.ndarray, labels: np.ndarray, alpha: float = BEDROC_ALPHA) -> float:
    """Boltzmann-enhanced discrimination of ROC (Truchon & Bayly, 2007)."""
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=int)
    n = labels.size
    n_pos = int(labels.sum())
    if n_pos == 0 or n_pos == n:
        return float("nan")
    order = np.argsort(scores)  # lower energy ranks first
    ordered = labels[order]
    ratio = n_pos / n
    ranks = np.nonzero(ordered == 1)[0] + 1
    rie_num = float(np.sum(np.exp(-alpha * ranks / n)))
    rie_den = (
        ratio * (1.0 - math.exp(-alpha)) / (math.exp(alpha / n) - 1.0)
        if abs(math.exp(alpha / n) - 1.0) > 1e-12 else float("nan")
    )
    if not math.isfinite(rie_den) or rie_den == 0.0:
        return float("nan")
    rie = rie_num / rie_den
    factor = ratio * math.sinh(alpha / 2.0) / (math.cosh(alpha / 2.0) - math.cosh(alpha / 2.0 - alpha * ratio))
    offset = 1.0 / (1.0 - math.exp(alpha * (1.0 - ratio)))
    return rie * factor + offset


def enrichment_factor(scores: np.ndarray, labels: np.ndarray, fraction: float) -> float:
    """Hit rate in the top ``fraction`` of the ranking over the overall hit rate."""
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=int)
    n = labels.size
    n_pos = int(labels.sum())
    cut = max(1, round(n * fraction))
    if n_pos == 0 or n == 0:
        return float("nan")
    order = np.argsort(scores)
    top_hits = int(labels[order][:cut].sum())
    return (top_hits / cut) / (n_pos / n)


@dataclass(slots=True)
class EnrichmentResult:
    """Enrichment statistics for one target."""

    target: str
    n_actives: int
    n_decoys: int
    auroc: float = float("nan")
    bedroc: float = float("nan")
    ef_1pct: float = float("nan")
    ef_5pct: float = float("nan")
    ef_10pct: float = float("nan")
    reported: bool = True
    withheld_reason: str = ""
    warnings: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        def r(value: float) -> float | None:
            return None if not math.isfinite(value) else round(value, 4)

        return {
            "target": self.target,
            "n_actives": self.n_actives,
            "n_decoys": self.n_decoys,
            "auroc": r(self.auroc),
            "bedroc_alpha20": r(self.bedroc),
            "ef_1pct": r(self.ef_1pct),
            "ef_5pct": r(self.ef_5pct),
            "ef_10pct": r(self.ef_10pct),
            "reported": self.reported,
            "withheld_reason": self.withheld_reason,
            "warnings": "; ".join(self.warnings) or "none",
            "provenance": "VINA_DOCKING" if self.reported else "NOT_APPLICABLE",
        }


def evaluate_enrichment(
    frame: pd.DataFrame,
    *,
    target: str,
    score_column: str = "dg_kcal_mol",
    label_column: str = "is_active",
    min_actives: int = MIN_ACTIVES,
    min_decoys_per_active: int = MIN_DECOYS_PER_ACTIVE,
) -> EnrichmentResult:
    """Compute enrichment for one target, withholding metrics when the set is too small."""
    subset = frame[frame["target"] == target] if "target" in frame.columns else frame
    subset = subset.dropna(subset=[score_column, label_column])
    labels = subset[label_column].astype(int).to_numpy()
    scores = subset[score_column].astype(float).to_numpy()
    n_actives = int(labels.sum())
    n_decoys = int((labels == 0).sum())

    result = EnrichmentResult(target=target, n_actives=n_actives, n_decoys=n_decoys)
    if n_actives < min_actives:
        result.reported = False
        result.withheld_reason = (
            f"{n_actives} actives is below the minimum of {min_actives}; enrichment "
            f"statistics on a set this small are dominated by which molecules happened to be "
            f"included"
        )
        return result
    if n_decoys < n_actives * min_decoys_per_active:
        result.reported = False
        result.withheld_reason = (
            f"{n_decoys} decoys for {n_actives} actives is below the minimum of "
            f"{min_decoys_per_active} per active; the ranking is too short for EF@1% to be "
            f"defined meaningfully"
        )
        return result

    result.auroc = auroc(scores, labels)
    result.bedroc = bedroc(scores, labels)
    result.ef_1pct = enrichment_factor(scores, labels, 0.01)
    result.ef_5pct = enrichment_factor(scores, labels, 0.05)
    result.ef_10pct = enrichment_factor(scores, labels, 0.10)
    if n_actives + n_decoys < 100:
        result.warnings.append(
            f"only {n_actives + n_decoys} molecules ranked; EF@1% rounds to the single "
            f"top-scoring compound and is very coarse"
        )
    return result


def enrichment_frame(results: Sequence[EnrichmentResult]) -> pd.DataFrame:
    """Flatten enrichment results into the ``benchmark_enrichment`` table."""
    return pd.DataFrame([r.as_dict() for r in results]) if results else pd.DataFrame()
