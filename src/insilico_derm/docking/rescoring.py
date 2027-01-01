r"""Rescoring a docked pose with a second scoring function from the same binary.

The cheapest useful Stage 2 signal
----------------------------------
A docking score is a scoring function's opinion, and the question Stage 2 exists to answer is
whether a hit survives a *different* opinion. The cheapest way to ask is the binary already
installed: AutoDock Vina 1.2 carries Vinardo alongside its own function, and rescoring a pose
with ``--score_only --scoring vinardo`` costs milliseconds and introduces no new dependency,
no GPU and nothing for CI to install that is not installed already.

Vinardo is not a refinement of Vina's function; it is a separate reparameterisation, with
fewer terms, fitted against a different benchmark. Where the two agree on a ranking, that
ranking does not depend on the choice of function. Where they disagree, the disagreement is
the finding - the same rule this package applies to implicit-solvent rescoring - and neither
is promoted over the other here.

On ``ad4``
----------
AutoDock Vina 1.2 lists ``ad4`` as a third scoring function, but it cannot be used the way
``vina`` and ``vinardo`` can. Asked for ``--scoring ad4`` with a receptor, the binary answers:

    ERROR: No receptor allowed, only --flex argument with the AD4 scoring function.

AD4 scores against precomputed AutoGrid affinity maps rather than against a receptor
structure, so it needs an AutoGrid4 run first - and AutoGrid is not in the Vina distribution,
not on PyPI and not installed by this package. ``ad4`` is therefore supported here only when a
map prefix is supplied, and refused with that explanation when it is not. Treating it as a
drop-in rescorer would produce an error for every pose in a campaign.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from insilico_derm.logging_utils import get_logger

LOG = get_logger(__name__)

RescoringFunction = Literal["vina", "vinardo", "ad4"]

#: Scoring functions the Vina 1.2 binary exposes. ``ad4`` needs affinity maps; see the module
#: docstring.
RESCORING_FUNCTIONS: tuple[str, ...] = ("vina", "vinardo", "ad4")

#: Functions that can score directly against a receptor PDBQT.
RECEPTOR_SCORING_FUNCTIONS: tuple[str, ...] = ("vina", "vinardo")

_AFFINITY_PATTERN = re.compile(
    r"Estimated Free Energy of Binding\s*:\s*(-?\d+\.?\d*)", re.IGNORECASE
)
_INTERMOLECULAR_PATTERN = re.compile(
    r"Final Intermolecular Energy\s*:\s*(-?\d+\.?\d*)", re.IGNORECASE
)
_INTERNAL_PATTERN = re.compile(
    r"Final Total Internal Energy\s*:\s*(-?\d+\.?\d*)", re.IGNORECASE
)
_TORSIONAL_PATTERN = re.compile(
    r"Torsional Free Energy\s*:\s*(-?\d+\.?\d*)", re.IGNORECASE
)


class RescoringUnavailable(RuntimeError):
    """Raised when a rescoring function cannot be used in this environment."""


@dataclass(slots=True)
class RescoringResult:
    """One pose rescored with one scoring function, or the reason it was not."""

    ligand: str
    target: str
    pose_rank: int
    docking_dg_kcal_mol: float
    scoring_function: str
    rescored_dg_kcal_mol: float | None = None
    intermolecular_kcal_mol: float | None = None
    internal_kcal_mol: float | None = None
    torsional_kcal_mol: float | None = None
    status: str = "ok"
    reason: str = ""

    @property
    def delta(self) -> float | None:
        """Rescored minus the docking score, in kcal/mol."""
        if self.rescored_dg_kcal_mol is None:
            return None
        return self.rescored_dg_kcal_mol - self.docking_dg_kcal_mol

    def as_dict(self) -> dict[str, Any]:
        def r(value: float | None) -> float | None:
            return None if value is None else round(float(value), 3)

        return {
            "ligand": self.ligand,
            "target": self.target,
            "pose_rank": self.pose_rank,
            "docking_dg_kcal_mol": r(self.docking_dg_kcal_mol),
            "scoring_function": self.scoring_function,
            "rescored_dg_kcal_mol": r(self.rescored_dg_kcal_mol),
            "intermolecular_kcal_mol": r(self.intermolecular_kcal_mol),
            "internal_kcal_mol": r(self.internal_kcal_mol),
            "torsional_kcal_mol": r(self.torsional_kcal_mol),
            "delta_vs_docking_kcal_mol": r(self.delta),
            "status": self.status,
            "reason": self.reason,
            "provenance": "VINA_DOCKING" if self.status == "ok" else "NOT_APPLICABLE",
        }


def resolve_vina_binary(binary: str | Path | None = None) -> Path:
    """Locate the Vina binary, preferring an explicit path, then PATH, then the bootstrap."""
    if binary is not None:
        candidate = Path(binary)
        if candidate.exists():
            return candidate
        found = shutil.which(str(binary))
        if found:
            return Path(found)
        raise RescoringUnavailable(f"the Vina binary {binary} was not found")
    found = shutil.which("vina")
    if found:
        return Path(found)
    bootstrapped = Path.home() / ".insilico-derm" / "bin" / "vina"
    if bootstrapped.exists():
        return bootstrapped
    raise RescoringUnavailable(
        "AutoDock Vina was not found on PATH. Install it with 'insilico-derm install-deps', "
        "which fetches the official static binary, or from conda-forge"
    )


def parse_score_only_output(text: str) -> dict[str, float]:
    """Pull the energy terms out of a ``--score_only`` run's stdout.

    Returns only the terms the run actually printed. A missing total is reported by its
    absence rather than by a zero, because zero is a legitimate score.
    """
    found: dict[str, float] = {}
    for key, pattern in (
        ("rescored_dg_kcal_mol", _AFFINITY_PATTERN),
        ("intermolecular_kcal_mol", _INTERMOLECULAR_PATTERN),
        ("internal_kcal_mol", _INTERNAL_PATTERN),
        ("torsional_kcal_mol", _TORSIONAL_PATTERN),
    ):
        match = pattern.search(text)
        if match:
            found[key] = float(match.group(1))
    return found


def score_pose(
    receptor_pdbqt: str | Path,
    pose_pdbqt: str | Path,
    *,
    scoring: str = "vinardo",
    binary: str | Path | None = None,
    maps_prefix: str | Path | None = None,
    timeout_s: int = 300,
) -> dict[str, float]:
    """Score one pose in place with ``scoring``, returning its energy terms.

    ``--autobox`` is passed because ``--score_only`` still requires grid dimensions and the
    pose itself is the only sensible source for them: the box is being used to enclose a
    geometry that already exists, not to search.
    """
    if scoring not in RESCORING_FUNCTIONS:
        raise ValueError(
            f"unknown scoring function {scoring!r}; expected one of "
            f"{', '.join(RESCORING_FUNCTIONS)}"
        )
    # Checked before the binary is resolved, because this is a fact about the request and not
    # about the environment. The other way round, a machine without Vina reports the missing
    # binary for an ad4 call that could never have run even with it, and installing Vina then
    # turns a clear refusal into a second, different one.
    if scoring == "ad4" and maps_prefix is None:
        raise RescoringUnavailable(
            "the ad4 scoring function scores against AutoGrid affinity maps, not against a "
            "receptor structure: AutoDock Vina refuses '--receptor' with '--scoring ad4'. "
            "Supply maps_prefix pointing at maps produced by AutoGrid4, or rescore with "
            "vinardo, which needs nothing beyond the receptor already prepared here"
        )
    executable = resolve_vina_binary(binary)
    pose_pdbqt = Path(pose_pdbqt)
    command = [str(executable), "--ligand", str(pose_pdbqt), "--score_only",
               "--scoring", scoring, "--autobox"]
    if scoring == "ad4":
        command += ["--maps", str(maps_prefix)]
    else:
        command += ["--receptor", str(Path(receptor_pdbqt))]

    try:
        completed = subprocess.run(
            command, capture_output=True, text=True, timeout=timeout_s, check=False
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RescoringUnavailable(f"{executable.name} could not be run: {exc}") from exc

    terms = parse_score_only_output(completed.stdout)
    if "rescored_dg_kcal_mol" not in terms:
        detail = (completed.stderr or completed.stdout).strip().splitlines()
        message = next(
            (line for line in reversed(detail) if line.strip() and "report" not in line.lower()),
            "no output",
        )
        raise RescoringUnavailable(
            f"{scoring} scoring of {pose_pdbqt.name} produced no affinity "
            f"(exit {completed.returncode}): {message[:300]}"
        )
    return terms


def rescore_poses_with(
    poses: Iterable[dict[str, Any]],
    *,
    scoring_functions: Sequence[str] = ("vinardo",),
    binary: str | Path | None = None,
    maps_prefix: str | Path | None = None,
    timeout_s: int = 300,
) -> list[RescoringResult]:
    """Rescore every pose with every requested scoring function.

    Each entry needs ``ligand``, ``target``, ``pose_rank``, ``docking_dg_kcal_mol``,
    ``receptor_pdbqt`` and ``pose_pdbqt``. A pose that cannot be rescored keeps its row with
    the reason: a shorter table would read as though every pose had been rescored.

    The first failure that is environmental - a missing binary, a scoring function that cannot
    run here - stops further attempts with that function and is reported against the remaining
    poses, rather than re-running a command that is already known to fail.
    """
    for scoring in scoring_functions:
        if scoring not in RESCORING_FUNCTIONS:
            raise ValueError(
                f"unknown scoring function {scoring!r}; expected one of "
                f"{', '.join(RESCORING_FUNCTIONS)}"
            )
    entries = list(poses)
    results: list[RescoringResult] = []
    blocked: dict[str, str] = {}
    for scoring in scoring_functions:
        for entry in entries:
            result = RescoringResult(
                ligand=str(entry.get("ligand", "")),
                target=str(entry.get("target", "")),
                pose_rank=int(entry.get("pose_rank", 1)),
                docking_dg_kcal_mol=float(entry.get("docking_dg_kcal_mol", float("nan"))),
                scoring_function=scoring,
            )
            if scoring in blocked:
                result.status = "skipped"
                result.reason = blocked[scoring]
                results.append(result)
                continue
            receptor_pdbqt = entry.get("receptor_pdbqt")
            pose_pdbqt = entry.get("pose_pdbqt")
            if not pose_pdbqt or (scoring != "ad4" and not receptor_pdbqt):
                result.status = "skipped"
                result.reason = (
                    "this pose was not retained on disk as a PDBQT alongside its receptor, so "
                    "there is nothing to rescore"
                )
                results.append(result)
                continue
            try:
                terms = score_pose(
                    receptor_pdbqt or "", pose_pdbqt, scoring=scoring, binary=binary,
                    maps_prefix=maps_prefix, timeout_s=timeout_s,
                )
            except RescoringUnavailable as exc:
                blocked[scoring] = str(exc)
                result.status = "skipped"
                result.reason = str(exc)
                LOG.warning("%s rescoring unavailable: %s", scoring, exc)
            else:
                result.rescored_dg_kcal_mol = terms.get("rescored_dg_kcal_mol")
                result.intermolecular_kcal_mol = terms.get("intermolecular_kcal_mol")
                result.internal_kcal_mol = terms.get("internal_kcal_mol")
                result.torsional_kcal_mol = terms.get("torsional_kcal_mol")
            results.append(result)
    return results


def rescoring_frame(results: Sequence[RescoringResult]) -> pd.DataFrame:
    """The ``orthogonal_rescoring`` table."""
    return pd.DataFrame([r.as_dict() for r in results]) if results else pd.DataFrame()


def rescoring_warnings(
    results: Sequence[RescoringResult], *, disagreement_kcal_mol: float = 2.0
) -> list[str]:
    """Sentences the report needs about where two scoring functions disagree.

    A ranking that survives a change of scoring function is worth more than either score. One
    that does not is a ranking that depends on the function, and that is what gets said.
    """
    out: list[str] = []
    scored = [r for r in results if r.status == "ok" and r.delta is not None]
    for result in scored:
        delta = result.delta
        if delta is not None and abs(delta) > disagreement_kcal_mol:
            out.append(
                f"{result.ligand} at {result.target}: {result.scoring_function} rescoring "
                f"moves the estimate by {delta:+.1f} kcal/mol against the docking score. "
                f"Where two scoring functions disagree by this much, the ranking is a "
                f"property of the function rather than of the pose."
            )
    if results and not scored:
        reasons = sorted({r.reason for r in results if r.reason})
        if reasons:
            out.append(
                "No pose was rescored with a second scoring function, so nothing here tests "
                f"whether the ranking depends on the choice of function. Reason: {reasons[0]}"
            )
    return out
