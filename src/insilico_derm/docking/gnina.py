r"""CNN pose rescoring through the ``gnina`` binary, with a stand-in fixture mode for CI.

What gnina adds, and what it is not
-----------------------------------
Vina and Vinardo are empirical functions fitted to interaction terms. gnina scores a pose with
a convolutional network trained on crystallographic complexes and decoys, so it answers a
different question: not "how well does this geometry satisfy a term-based function" but "how
much does this geometry resemble complexes that were real". Two numbers come back and they are
not interchangeable:

``CNNscore``
    A pose score in :math:`[0, 1]`: the network's confidence that this geometry is a correct
    binding mode. It ranks poses *of one ligand*, and is the number to use when asking whether
    a docked pose is the right one.
``CNNaffinity``
    A predicted pK, so larger is tighter. It is the number that compares *across* ligands, and
    the one not to confuse with a Vina score: it has the opposite sign convention and different
    units.

Both are model outputs tagged ``GNINA_RESCORED``, kept apart from ``VINA_DOCKING`` and from
``RESCORED_SOLVATED`` because a CNN pose score and an implicit-solvent energy are different
claims about a pose and must not share a provenance tag.

Why this is not a dependency
----------------------------
gnina is maintained and actively released, but it is distributed only as a GitHub static
binary built against CUDA - several hundred megabytes, CPU-capable with ``--no_gpu`` - or as a
container image. It is on neither PyPI nor conda-forge, so it cannot be an extra, and CI must
not try to fetch it. The adapter therefore takes an explicit binary path, and otherwise reads a
stand-in file carrying the same lines gnina prints. That keeps the parser and everything
downstream of it under test on a machine where gnina is absent, which is every CI runner. A
result read that way is marked ``result_source='fixture'`` in the table and called out in the
report, because a stand-in value is a test of this package, not a prediction about a pose.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from insilico_derm.logging_utils import get_logger

LOG = get_logger(__name__)

#: How gnina should use the network. ``rescore`` scores the pose as given, which is what a
#: rescoring pass wants; ``refinement`` lets the network move the pose, which would make the
#: result a different geometry from the one that was docked.
CNN_SCORING_MODES: tuple[str, ...] = ("none", "rescore", "refinement", "all")

_AFFINITY = re.compile(r"^\s*Affinity:\s*(-?\d+\.?\d*)", re.MULTILINE)
_CNN_SCORE = re.compile(r"^\s*CNNscore:\s*(-?\d+\.?\d*)", re.MULTILINE)
_CNN_AFFINITY = re.compile(r"^\s*CNNaffinity:\s*(-?\d+\.?\d*)", re.MULTILINE)
_CNN_VARIANCE = re.compile(r"^\s*CNNvariance:\s*(-?\d+\.?\d*)", re.MULTILINE)


class GninaUnavailable(RuntimeError):
    """Raised when gnina cannot be used in this environment."""


@dataclass(slots=True)
class GninaResult:
    """One pose rescored by the CNN, or the reason it was not."""

    ligand: str
    target: str
    pose_rank: int
    docking_dg_kcal_mol: float
    cnn_score: float | None = None
    cnn_affinity_pk: float | None = None
    cnn_variance: float | None = None
    gnina_affinity_kcal_mol: float | None = None
    cnn_scoring: str = "rescore"
    source: str = "binary"
    status: str = "ok"
    reason: str = ""

    def as_dict(self) -> dict[str, Any]:
        def r(value: float | None, places: int = 3) -> float | None:
            return None if value is None else round(float(value), places)

        return {
            "ligand": self.ligand,
            "target": self.target,
            "pose_rank": self.pose_rank,
            "docking_dg_kcal_mol": r(self.docking_dg_kcal_mol),
            "cnn_score": r(self.cnn_score, 4),
            "cnn_affinity_pk": r(self.cnn_affinity_pk),
            "cnn_variance": r(self.cnn_variance, 4),
            "gnina_affinity_kcal_mol": r(self.gnina_affinity_kcal_mol),
            "cnn_scoring": self.cnn_scoring,
            "result_source": self.source,
            "status": self.status,
            "reason": self.reason,
            "provenance": "GNINA_RESCORED" if self.status == "ok" else "NOT_APPLICABLE",
        }


def resolve_gnina_binary(binary: str | Path | None = None) -> Path:
    """Locate the gnina binary. Never downloads one: see the module docstring."""
    if binary is not None:
        candidate = Path(binary)
        if candidate.exists():
            return candidate
        found = shutil.which(str(binary))
        if found:
            return Path(found)
        raise GninaUnavailable(
            f"the gnina binary {binary} was not found. It is distributed as a GitHub "
            "release binary or a container image, so this package does not install it "
            "and will not fetch one: check the path, or supply a stand-in output with "
            "fixture_dir"
        )
    found = shutil.which("gnina")
    if found:
        return Path(found)
    raise GninaUnavailable(
        "gnina was not found on PATH. It is distributed as a GitHub release binary or a "
        "container image, not on PyPI or conda-forge, so this package does not install it: "
        "fetch it from https://github.com/gnina/gnina/releases and pass its path, or supply a "
        "stand-in output with fixture_dir"
    )


def gnina_available(binary: str | Path | None = None) -> bool:
    """True when a gnina binary is present and answers ``--version``."""
    try:
        executable = resolve_gnina_binary(binary)
    except GninaUnavailable:
        return False
    try:
        completed = subprocess.run(
            [str(executable), "--version"], capture_output=True, text=True, timeout=60,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return completed.returncode == 0 and "gnina" in (completed.stdout + completed.stderr).lower()


def parse_gnina_output(text: str) -> list[dict[str, float]]:
    """Pull the per-pose numbers out of a gnina run's stdout.

    gnina prints one block per pose. The blocks are matched positionally across the four
    quantities, so a pose missing one of them keeps the others rather than shifting the rest.
    Only quantities actually printed appear in the result; a zero would be a legitimate value
    for ``CNNscore`` and must not stand in for a missing one.
    """
    affinities = [float(m) for m in _AFFINITY.findall(text)]
    cnn_scores = [float(m) for m in _CNN_SCORE.findall(text)]
    cnn_affinities = [float(m) for m in _CNN_AFFINITY.findall(text)]
    cnn_variances = [float(m) for m in _CNN_VARIANCE.findall(text)]
    count = max(
        len(affinities), len(cnn_scores), len(cnn_affinities), len(cnn_variances)
    )
    poses: list[dict[str, float]] = []
    for index in range(count):
        entry: dict[str, float] = {}
        for key, values in (
            ("gnina_affinity_kcal_mol", affinities),
            ("cnn_score", cnn_scores),
            ("cnn_affinity_pk", cnn_affinities),
            ("cnn_variance", cnn_variances),
        ):
            if index < len(values):
                entry[key] = values[index]
        if entry:
            poses.append(entry)
    return poses


def _fixture_text(fixture_dir: Path, ligand: str, target: str, pose_rank: int) -> str:
    """Read the stand-in output for one pose, or raise with the names that were tried."""
    stem = f"{ligand}__{target}".replace("/", "_").replace(" ", "_")
    candidates = [
        fixture_dir / f"{stem}_pose{pose_rank}.gnina.txt",
        fixture_dir / f"{stem}.gnina.txt",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate.read_text(encoding="utf-8", errors="replace")
    raise GninaUnavailable(
        f"no stand-in gnina output for {ligand} at {target} pose {pose_rank}; tried "
        f"{', '.join(c.name for c in candidates)} under {fixture_dir}"
    )


def score_pose_cnn(
    receptor_pdbqt: str | Path,
    pose_path: str | Path,
    *,
    binary: str | Path | None = None,
    cnn_scoring: str = "rescore",
    no_gpu: bool = True,
    timeout_s: int = 900,
) -> dict[str, float]:
    """Rescore one pose with the CNN and return its numbers.

    ``--score_only`` keeps the geometry fixed, which is the point: a refinement pass would
    return a different pose from the one that was docked, and the rest of the run refers to
    the docked one.
    """
    if cnn_scoring not in CNN_SCORING_MODES:
        raise ValueError(
            f"unknown cnn_scoring {cnn_scoring!r}; expected one of "
            f"{', '.join(CNN_SCORING_MODES)}"
        )
    executable = resolve_gnina_binary(binary)
    command = [
        str(executable),
        "--receptor", str(Path(receptor_pdbqt)),
        "--ligand", str(Path(pose_path)),
        "--score_only",
        "--cnn_scoring", cnn_scoring,
    ]
    if no_gpu:
        command.append("--no_gpu")
    try:
        completed = subprocess.run(
            command, capture_output=True, text=True, timeout=timeout_s, check=False
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise GninaUnavailable(f"gnina could not be run: {exc}") from exc
    poses = parse_gnina_output(completed.stdout)
    if not poses:
        detail = (completed.stderr or completed.stdout).strip().splitlines()
        message = next((line for line in reversed(detail) if line.strip()), "no output")
        raise GninaUnavailable(
            f"gnina produced no score for {Path(pose_path).name} "
            f"(exit {completed.returncode}): {message[:300]}"
        )
    return poses[0]


def rescore_poses_cnn(
    poses: Iterable[dict[str, Any]],
    *,
    binary: str | Path | None = None,
    fixture_dir: str | Path | None = None,
    cnn_scoring: str = "rescore",
    no_gpu: bool = True,
    timeout_s: int = 900,
) -> list[GninaResult]:
    """Rescore poses with the CNN, from the binary or from stand-in files.

    ``fixture_dir`` reads a stand-in file per pose instead of running anything, which is how CI
    exercises the parser and the plumbing on a runner where gnina is absent. A result read that
    way is marked ``result_source='fixture'`` in the table and called out in the report's
    warnings, so a stand-in value can never be mistaken for one computed here.
    """
    entries = list(poses)
    results: list[GninaResult] = []
    blocked = ""
    fixtures = Path(fixture_dir) if fixture_dir is not None else None
    for entry in entries:
        result = GninaResult(
            ligand=str(entry.get("ligand", "")),
            target=str(entry.get("target", "")),
            pose_rank=int(entry.get("pose_rank", 1)),
            docking_dg_kcal_mol=float(entry.get("docking_dg_kcal_mol", float("nan"))),
            cnn_scoring=cnn_scoring,
            source="fixture" if fixtures is not None else "binary",
        )
        if blocked:
            result.status = "skipped"
            result.reason = blocked
            results.append(result)
            continue
        try:
            if fixtures is not None:
                numbers = parse_gnina_output(
                    _fixture_text(fixtures, result.ligand, result.target, result.pose_rank)
                )
                if not numbers:
                    raise GninaUnavailable(
                        f"the stand-in gnina output for {result.ligand} at "
                        f"{result.target} carries no parseable score"
                    )
                found = numbers[0]
            else:
                pose_path = entry.get("pose_sdf") or entry.get("pose_pdbqt")
                receptor = entry.get("receptor_pdbqt") or entry.get("receptor_pdb")
                if not pose_path or not receptor:
                    result.status = "skipped"
                    result.reason = (
                        "this pose was not retained on disk alongside its receptor, so there "
                        "is nothing to rescore"
                    )
                    results.append(result)
                    continue
                found = score_pose_cnn(
                    receptor, pose_path, binary=binary, cnn_scoring=cnn_scoring,
                    no_gpu=no_gpu, timeout_s=timeout_s,
                )
        except GninaUnavailable as exc:
            message = str(exc)
            # A missing binary blocks every remaining pose; a missing recording blocks only
            # the pose it stands in for, so the rest are still attempted.
            if fixtures is None:
                blocked = message
            result.status = "skipped"
            result.reason = message
            LOG.warning("gnina rescoring unavailable: %s", exc)
        else:
            result.cnn_score = found.get("cnn_score")
            result.cnn_affinity_pk = found.get("cnn_affinity_pk")
            result.cnn_variance = found.get("cnn_variance")
            result.gnina_affinity_kcal_mol = found.get("gnina_affinity_kcal_mol")
        results.append(result)
    return results


def gnina_frame(results: Sequence[GninaResult]) -> pd.DataFrame:
    """The ``cnn_rescoring`` table."""
    return pd.DataFrame([r.as_dict() for r in results]) if results else pd.DataFrame()


def gnina_warnings(
    results: Sequence[GninaResult], *, low_pose_confidence: float = 0.5
) -> list[str]:
    """Sentences the report needs about the CNN's verdict on these poses."""
    out: list[str] = []
    scored = [r for r in results if r.status == "ok" and r.cnn_score is not None]
    if any(r.source == "fixture" for r in scored):
        out.append(
            "Some CNN scores in this run were read from stand-in files rather than computed "
            "by gnina. They are marked 'fixture' in the result_source column and are a test of "
            "this package, not a prediction about these poses."
        )
    unconfident = [
        r for r in scored if r.cnn_score is not None and r.cnn_score < low_pose_confidence
    ]
    for result in unconfident:
        out.append(
            f"{result.ligand} at {result.target} (pose {result.pose_rank}): CNN pose score "
            f"{result.cnn_score:.2f} is below {low_pose_confidence:g}, so the network does "
            f"not recognise this geometry as a likely binding mode. The docking score for the "
            f"pose stands as reported; what is in question is the pose, not the arithmetic."
        )
    if results and not scored:
        reasons = sorted({r.reason for r in results if r.reason})
        if reasons:
            out.append(
                "No pose was rescored by the CNN, so nothing here tests the docked geometry "
                f"against a model trained on observed complexes. Reason: {reasons[0]}"
            )
    return out
