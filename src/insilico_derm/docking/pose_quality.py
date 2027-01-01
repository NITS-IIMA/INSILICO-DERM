"""Pose-plausibility checks, so Stage 2 cannot promote a geometry that cannot exist.

What this guards against
------------------------
A docking score says how well a pose fits a scoring function, not whether the pose is a
molecule. An engine will happily return a geometry with a distorted ring, a bond length no
bond has, or a ligand overlapping the protein it is supposed to be bound to, and that
geometry will carry a number that sorts alongside the plausible ones. In a funnel that
promotes on score, an implausible pose is the most likely thing to be promoted, because the
same overlap that makes it impossible can make it score well.

PoseBusters is a published, maintained check suite for exactly this: chemistry preserved on
loading, bond lengths and angles within range, rings as flat or as puckered as they should be,
no internal clash, and - with the receptor supplied - no interpenetration of the protein and
no ligand placed outside the site. It is pure Python and installs from PyPI, so it runs in CI
rather than only on a workstation.

How a failure is treated
------------------------
A failing pose is **not** dropped and its score is **not** suppressed. It is marked, and the
check that failed is named, so the report can show that the number exists and why it should
not be believed. Dropping it would hide a defect in the docking setup - a mis-placed box, a
receptor missing its cofactor - behind a shorter table.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from insilico_derm.logging_utils import get_logger

LOG = get_logger(__name__)

#: PoseBusters configurations this package uses. ``mol`` checks the ligand alone; ``dock``
#: adds the receptor-relative checks and needs the prepared receptor.
POSE_CHECK_CONFIGS: tuple[str, ...] = ("mol", "dock")

#: Checks whose failure means the pose cannot be believed, as distinct from one that merely
#: reports an unusual value. Every PoseBusters column is boolean, but they are not equally
#: severe: a ligand interpenetrating the protein invalidates the pose, while an internal
#: energy ratio above the threshold is a warning about strain.
BLOCKING_CHECKS: frozenset[str] = frozenset(
    {
        "mol_pred_loaded",
        "sanitization",
        "all_atoms_connected",
        "no_radicals",
        "bond_lengths",
        "bond_angles",
        "internal_steric_clash",
        "aromatic_ring_flatness",
        "double_bond_flatness",
        "minimum_distance_to_protein",
        "volume_overlap_with_protein",
    }
)


class PoseCheckUnavailable(RuntimeError):
    """Raised when the pose-check suite is not installed."""


def posebusters_available() -> bool:
    """True when PoseBusters can be imported here."""
    try:
        import posebusters  # noqa: F401
    except ImportError:
        return False
    return True


@dataclass(slots=True)
class PoseQuality:
    """The plausibility verdict for one pose."""

    ligand: str
    target: str
    pose_rank: int
    config: str
    passed: bool = False
    failed_checks: list[str] = field(default_factory=list)
    warning_checks: list[str] = field(default_factory=list)
    checks_run: int = 0
    status: str = "ok"
    reason: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "ligand": self.ligand,
            "target": self.target,
            "pose_rank": self.pose_rank,
            "check_config": self.config,
            "pose_plausible": self.passed,
            "failed_checks": ";".join(self.failed_checks) or "none",
            "warning_checks": ";".join(self.warning_checks) or "none",
            "checks_run": self.checks_run,
            "status": self.status,
            "reason": self.reason,
            "provenance": "IN_SILICO_ALERT" if self.status == "ok" else "NOT_APPLICABLE",
        }


def check_pose(
    pose_sdf: str | Path,
    *,
    receptor: str | Path | None = None,
    config: str = "dock",
) -> tuple[bool, list[str], list[str], int]:
    """Run the check suite on one pose.

    Returns ``(passed, failed_blocking, failed_warnings, n_checks)``. ``passed`` is about the
    blocking checks alone, so a strained but geometrically sound pose stays usable while
    carrying its warning.

    Raises :class:`PoseCheckUnavailable` when PoseBusters is absent, and ``ValueError`` for an
    unknown configuration.
    """
    if config not in POSE_CHECK_CONFIGS:
        raise ValueError(
            f"unknown pose-check config {config!r}; expected one of "
            f"{', '.join(POSE_CHECK_CONFIGS)}"
        )
    if config == "dock" and receptor is None:
        raise ValueError(
            "the 'dock' configuration compares the pose with its receptor, so a receptor "
            "structure is required; use config='mol' to check the ligand alone"
        )
    try:
        from posebusters import PoseBusters
    except ImportError as exc:
        raise PoseCheckUnavailable(
            "posebusters is not installed; pip install 'insilico-derm[docking]'"
        ) from exc

    buster = PoseBusters(config=config)
    try:
        report = buster.bust(
            mol_pred=[str(pose_sdf)],
            mol_true=None,
            mol_cond=str(receptor) if receptor is not None else None,
        )
    except Exception as exc:  # pragma: no cover - third-party failure surface
        raise PoseCheckUnavailable(f"the pose checks could not be run: {exc}") from exc
    if report.empty:
        raise PoseCheckUnavailable(f"the pose checks returned no row for {pose_sdf}")

    row = report.iloc[0].to_dict()
    boolean = {str(k): v for k, v in row.items() if isinstance(v, bool)}
    failed_blocking = sorted(k for k, v in boolean.items() if not v and k in BLOCKING_CHECKS)
    failed_warnings = sorted(k for k, v in boolean.items() if not v and k not in BLOCKING_CHECKS)
    return not failed_blocking, failed_blocking, failed_warnings, len(boolean)


def check_poses(
    poses: Iterable[dict[str, Any]],
    *,
    config: str = "dock",
) -> list[PoseQuality]:
    """Check every pose that was retained as an SDF.

    Each entry needs ``ligand``, ``target``, ``pose_rank`` and ``pose_sdf``, plus
    ``receptor_pdb`` for the ``dock`` configuration. A pose without an SDF keeps its row and
    carries the reason: the checks need bond orders, which a PDBQT does not record.
    """
    entries = list(poses)
    results: list[PoseQuality] = []
    blocked = ""
    for entry in entries:
        verdict = PoseQuality(
            ligand=str(entry.get("ligand", "")),
            target=str(entry.get("target", "")),
            pose_rank=int(entry.get("pose_rank", 1)),
            config=config,
        )
        if blocked:
            verdict.status = "skipped"
            verdict.reason = blocked
            results.append(verdict)
            continue
        pose_sdf = entry.get("pose_sdf")
        receptor = entry.get("receptor_pdb")
        if not pose_sdf:
            verdict.status = "skipped"
            verdict.reason = (
                str(entry.get("sdf_unavailable_reason") or "")
                or "this pose was not retained as an SDF, and the checks need bond orders, "
                   "which a PDBQT does not record"
            )
            results.append(verdict)
            continue
        if config == "dock" and not receptor:
            verdict.status = "skipped"
            verdict.reason = (
                "the receptor-relative checks need the prepared receptor, which was not "
                "retained for this pose"
            )
            results.append(verdict)
            continue
        try:
            passed, failed, warnings, n_checks = check_pose(
                pose_sdf, receptor=receptor, config=config
            )
        except PoseCheckUnavailable as exc:
            blocked = str(exc)
            verdict.status = "skipped"
            verdict.reason = blocked
            LOG.warning("pose checks unavailable: %s", exc)
        else:
            verdict.passed = passed
            verdict.failed_checks = failed
            verdict.warning_checks = warnings
            verdict.checks_run = n_checks
        results.append(verdict)
    return results


def pose_quality_frame(results: Sequence[PoseQuality]) -> pd.DataFrame:
    """The ``pose_plausibility`` table."""
    return pd.DataFrame([r.as_dict() for r in results]) if results else pd.DataFrame()


def pose_quality_warnings(results: Sequence[PoseQuality]) -> list[str]:
    """Sentences the report needs about implausible poses.

    Named per ligand and target, because an implausible pose at one target and a plausible one
    at another point at the box or the receptor preparation for that target, not at the ligand.
    """
    out: list[str] = []
    checked = [r for r in results if r.status == "ok"]
    implausible = [r for r in checked if not r.passed]
    for result in implausible:
        out.append(
            f"{result.ligand} at {result.target} (pose {result.pose_rank}) fails "
            f"{len(result.failed_checks)} pose-plausibility check(s): "
            f"{', '.join(result.failed_checks)}. The docking score for this pose is reported "
            f"as the engine produced it, and should not be read as an affinity estimate; a "
            f"ligand that interpenetrates its receptor can score well for that reason."
        )
    if checked and not implausible:
        out.append(
            f"All {len(checked)} checked pose(s) passed the blocking plausibility checks "
            f"(chemistry, bond geometry, ring planarity, internal and receptor clash)."
        )
    skipped = [r for r in results if r.status != "ok"]
    if skipped and not checked:
        out.append(
            "No pose was checked for plausibility, so nothing here rules out a geometry that "
            f"cannot exist. Reason: {skipped[0].reason}"
        )
    return out
