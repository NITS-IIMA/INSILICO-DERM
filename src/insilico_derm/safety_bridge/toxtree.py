"""A batch adapter for Toxtree: Cramer class and the Kroes TTC decision tree.

Why this and not a reimplementation
-----------------------------------
The Cramer decision tree and the Kroes threshold-of-toxicological-concern tiering are what a
cosmetic safety assessment actually cites when exposure is low and there is no substance-
specific toxicology. Toxtree is the open-source implementation the SCCS and EFSA guidance is
read against, and it is a decision tree: a reimplementation would be a *different* tree with
the same name, agreeing most of the time and disagreeing silently on the structures that are
hard, which are the only ones worth asking about.

So Toxtree is run, not rebuilt. It is a Java application distributed as a jar from SourceForge,
needs a JRE, and is neither on PyPI nor installable by this package - so it is opt-in, exactly
like gnina: give it a path or give it a stand-in output. Nothing here downloads a jar.

The command line is Toxtree's own, verified against its FAQ::

    java -jar Toxtree-3.1.0.1851.jar -n -i input.csv -o out.csv -m <plugin class>

``-n`` is what keeps it headless; without it Toxtree opens a window and the batch never
returns. Its CSV input needs a header row with a column titled ``SMILES``.
"""

from __future__ import annotations

import csv
import re
import shutil
import subprocess
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from insilico_derm.logging_utils import get_logger

LOG = get_logger(__name__)

ToxtreeModule = Literal["cramer", "cramer_revised", "kroes_ttc"]

#: Toxtree plugin class names, passed to ``-m``. The capitalisation is Toxtree's own and is
#: not a typo: the original Cramer tree lives under ``toxTree`` while the later plugins use
#: ``toxtree``. Getting it wrong makes Toxtree exit without a usable message.
TOXTREE_MODULES: dict[ToxtreeModule, str] = {
    "cramer": "toxTree.tree.cramer.CramerRules",
    "cramer_revised": "toxtree.tree.cramer3.RevisedCramerDecisionTree",
    "kroes_ttc": "toxtree.plugins.kroes.Kroes1Tree",
}

#: Cramer's three classes, in the order the tree assigns them. Class III is the default for a
#: structure the tree cannot place, which is why it is the most common answer and the least
#: informative one.
CRAMER_CLASSES: tuple[str, ...] = ("Class I", "Class II", "Class III")

#: The human-oral TTC values the Cramer classes map onto, in micrograms per person per day, as
#: used in the EFSA and SCCS guidance. They are exposure thresholds for the systemic dose, not
#: properties of the molecule, and they apply only once a systemic exposure estimate exists -
#: which is why they are reported beside the class and never multiplied into one number here.
CRAMER_TTC_UG_PERSON_DAY: dict[str, float] = {
    "Class I": 1800.0,
    "Class II": 540.0,
    "Class III": 90.0,
}

_CLASS_PATTERN = re.compile(r"class\s*(i{1,3}|1|2|3)\b", re.IGNORECASE)
_ROMAN = {"i": "Class I", "ii": "Class II", "iii": "Class III",
          "1": "Class I", "2": "Class II", "3": "Class III"}

#: Cramer's own English labels for the three classes, which Toxtree prints in place of the
#: numeral in some outputs. Accepted only when no "Class N" appears in the same cell, and a
#: bare digit deliberately is not: "3" in an unnamed column is as likely to be a count, and a
#: count read as a Cramer class would put a structure in the wrong tier without a word of
#: warning. Where a module prints bare digits the column search raises instead, naming what
#: it found.
_CRAMER_WORDS: dict[str, str] = {
    "low": "Class I",
    "intermediate": "Class II",
    "high": "Class III",
}


class ToxtreeUnavailable(RuntimeError):
    """Raised when Toxtree or a Java runtime cannot be used here."""


@dataclass(slots=True)
class ToxtreeResult:
    """One structure assessed by one Toxtree decision tree."""

    ligand: str
    smiles: str
    module: ToxtreeModule
    cramer_class: str = ""
    verdict: str = ""
    explanation: str = ""
    source: str = "toxtree"
    status: str = "ok"
    reason: str = ""

    @property
    def ttc_ug_person_day(self) -> float | None:
        """The Cramer TTC for this class, where the tree assigned one."""
        return CRAMER_TTC_UG_PERSON_DAY.get(self.cramer_class)

    def as_dict(self) -> dict[str, Any]:
        return {
            "ligand": self.ligand,
            "smiles": self.smiles,
            "toxtree_module": self.module,
            "cramer_class": self.cramer_class,
            "ttc_ug_person_day": self.ttc_ug_person_day,
            "verdict": self.verdict,
            "explanation": self.explanation,
            "result_source": self.source,
            "status": self.status,
            "reason": self.reason,
            "provenance": "QSAR_IMPORTED" if self.status == "ok" else "NOT_APPLICABLE",
        }


def java_available() -> bool:
    """True when a Java runtime is on PATH and answers ``-version``."""
    java = shutil.which("java")
    if java is None:
        return False
    try:
        completed = subprocess.run(
            [java, "-version"], capture_output=True, text=True, timeout=60, check=False
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return completed.returncode == 0


def resolve_toxtree_jar(jar: str | Path | None) -> Path:
    """Locate the Toxtree jar. Never downloads one."""
    if jar is None:
        raise ToxtreeUnavailable(
            "no Toxtree jar was given. Toxtree is a Java application distributed from "
            "https://toxtree.sourceforge.net/, not on PyPI or conda-forge, so this package "
            "does not install it and will not fetch one: download the jar and pass its path, "
            "or supply a stand-in output with fixture_dir"
        )
    path = Path(jar)
    if not path.exists():
        raise ToxtreeUnavailable(f"the Toxtree jar {path} was not found")
    return path


def normalise_cramer_class(text: str) -> str:
    """Pull a Cramer class out of whatever wording the tree used.

    Toxtree words the answer differently between the original and the revised tree - "Class
    III (High)", "High (Class III)", "3" - so the class is matched rather than compared.
    """
    match = _CLASS_PATTERN.search(text or "")
    if match:
        return _ROMAN[match.group(1).lower()]
    stripped = (text or "").strip().lower()
    return _CRAMER_WORDS.get(stripped, "")


def parse_toxtree_output(path: str | Path, *, module: ToxtreeModule) -> list[ToxtreeResult]:
    """Read the CSV Toxtree wrote.

    Toxtree appends its result columns to the input row, and names them after the tree rather
    than to a fixed schema, so the class column is found by content: the one column whose
    values look like Cramer classes. A file with no such column is an error rather than a table
    of blanks, because a blank class reads as "low concern" to anyone skimming.
    """
    path = Path(path)
    if not path.exists():
        raise ToxtreeUnavailable(f"Toxtree wrote no output at {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ToxtreeUnavailable(f"{path} has a header but no rows")

    headers = [str(k) for k in rows[0] if k is not None]
    lowered = {h.lower(): h for h in headers}
    smiles_col = lowered.get("smiles", "")
    name_col = next(
        (lowered[k] for k in ("name", "ligand", "compound", "id") if k in lowered), ""
    )

    def class_score(column: str) -> int:
        return sum(1 for row in rows if normalise_cramer_class(str(row.get(column) or "")))

    scored = sorted(
        ((class_score(h), h) for h in headers if h != smiles_col), reverse=True
    )
    if not scored or scored[0][0] == 0:
        raise ToxtreeUnavailable(
            f"{path} holds no column whose values look like Cramer classes; Toxtree may have "
            f"been run with a module that does not assign one, or exited before writing its "
            f"results. Columns: {', '.join(headers[:8])}"
        )
    class_col = scored[0][1]
    explanation_col = next(
        (lowered[k] for k in ("explanation", "reasoning", "rule", "comment") if k in lowered),
        "",
    )

    out: list[ToxtreeResult] = []
    for row in rows:
        verdict = str(row.get(class_col) or "").strip()
        cramer = normalise_cramer_class(verdict)
        out.append(
            ToxtreeResult(
                ligand=str(row.get(name_col) or "").strip() if name_col else "",
                smiles=str(row.get(smiles_col) or "").strip() if smiles_col else "",
                module=module,
                cramer_class=cramer,
                verdict=verdict,
                explanation=(
                    str(row.get(explanation_col) or "").strip() if explanation_col else ""
                ),
                status="ok" if cramer else "skipped",
                reason="" if cramer else (
                    f"Toxtree returned {verdict!r}, which is not a Cramer class"
                ),
            )
        )
    return out


def run_toxtree(
    ligands: Mapping[str, str],
    *,
    module: ToxtreeModule = "cramer",
    jar: str | Path | None = None,
    work_dir: Path | None = None,
    timeout_s: int = 900,
) -> list[ToxtreeResult]:
    """Run one Toxtree decision tree over ``{name: smiles}`` and read its output back."""
    if module not in TOXTREE_MODULES:
        raise ValueError(
            f"unknown Toxtree module {module!r}; expected one of "
            f"{', '.join(TOXTREE_MODULES)}"
        )
    if not ligands:
        return []
    jar_path = resolve_toxtree_jar(jar)
    java = shutil.which("java")
    if java is None:
        raise ToxtreeUnavailable(
            "Toxtree needs a Java runtime and none is on PATH. Install a JRE (for example "
            "'apt-get install default-jre'), or supply a stand-in output with fixture_dir"
        )

    work = Path(work_dir or jar_path.parent / "toxtree-work")
    work.mkdir(parents=True, exist_ok=True)
    source = work / f"{module}_input.csv"
    destination = work / f"{module}_output.csv"
    with source.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Name", "SMILES"])
        for name, smiles in ligands.items():
            writer.writerow([name, smiles])

    command = [
        java, "-jar", str(jar_path), "-n",
        "-i", str(source), "-o", str(destination),
        "-m", TOXTREE_MODULES[module],
    ]
    try:
        completed = subprocess.run(
            command, capture_output=True, text=True, timeout=timeout_s, check=False
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ToxtreeUnavailable(f"Toxtree could not be run: {exc}") from exc
    if not destination.exists():
        detail = (completed.stderr or completed.stdout or "").strip().splitlines()
        raise ToxtreeUnavailable(
            f"Toxtree exited with code {completed.returncode} and wrote no output"
            f"{': ' + detail[-1] if detail else ''}"
        )
    return parse_toxtree_output(destination, module=module)


def _fixture_path(fixture_dir: Path, module: ToxtreeModule) -> Path | None:
    for candidate in (f"{module}.csv", f"{module}.toxtree.csv", f"toxtree_{module}.csv"):
        path = fixture_dir / candidate
        if path.exists():
            return path
    return None


def assess_with_toxtree(
    ligands: Mapping[str, str],
    *,
    module: ToxtreeModule = "cramer",
    jar: str | Path | None = None,
    fixture_dir: str | Path | None = None,
    work_dir: Path | None = None,
    timeout_s: int = 900,
) -> list[ToxtreeResult]:
    """Assess ``ligands``, from a stand-in file where one is given, otherwise by running the jar.

    A row that came from a stand-in is marked ``result_source='fixture'`` and the report says
    the tree was not run for it. A stand-in is for exercising the parsing and reporting path
    where no jar and no JRE exist, which is every CI job here; it is never evidence about a
    structure.
    """
    if fixture_dir is not None:
        directory = Path(fixture_dir)
        path = _fixture_path(directory, module)
        if path is None:
            return [
                ToxtreeResult(
                    ligand=name, smiles=smiles, module=module, source="fixture",
                    status="skipped",
                    reason=(
                        f"no stand-in Toxtree output for {module} in {directory}"
                    ),
                )
                for name, smiles in ligands.items()
            ]
        parsed = parse_toxtree_output(path, module=module)
        by_name = {result.ligand.lower(): result for result in parsed}
        by_smiles = {result.smiles: result for result in parsed if result.smiles}
        out: list[ToxtreeResult] = []
        for name, smiles in ligands.items():
            found = by_name.get(name.lower()) or by_smiles.get(smiles)
            if found is None:
                out.append(
                    ToxtreeResult(
                        ligand=name, smiles=smiles, module=module, source="fixture",
                        status="skipped",
                        reason=f"{name} is not in the stand-in Toxtree output {path.name}",
                    )
                )
                continue
            out.append(
                ToxtreeResult(
                    ligand=name, smiles=smiles, module=module,
                    cramer_class=found.cramer_class, verdict=found.verdict,
                    explanation=found.explanation, source="fixture",
                    status=found.status, reason=found.reason,
                )
            )
        return out
    try:
        return run_toxtree(
            ligands, module=module, jar=jar, work_dir=work_dir, timeout_s=timeout_s
        )
    except ToxtreeUnavailable as exc:
        LOG.warning("Toxtree unavailable: %s", exc)
        return [
            ToxtreeResult(
                ligand=name, smiles=smiles, module=module, status="skipped", reason=str(exc)
            )
            for name, smiles in ligands.items()
        ]


def toxtree_frame(results: Iterable[ToxtreeResult]) -> pd.DataFrame:
    """The ``toxtree_cramer`` table."""
    rows = [r.as_dict() for r in results]
    return pd.DataFrame(rows) if rows else pd.DataFrame()


def toxtree_warnings(results: Sequence[ToxtreeResult]) -> list[str]:
    """Sentences the report needs about how a Cramer class may be read."""
    out: list[str] = []
    if not results:
        return out
    fixtures = [r for r in results if r.source == "fixture" and r.status == "ok"]
    if fixtures:
        out.append(
            f"{len(fixtures)} Cramer classes came from a stand-in Toxtree output supplied for "
            f"testing, not from running the decision tree. They exercise the reporting path "
            f"and are not a prediction about these structures."
        )
    skipped = [r for r in results if r.status == "skipped"]
    if skipped and len(skipped) == len(results):
        out.append(
            f"No structure was assigned a Cramer class: {skipped[0].reason}. No "
            f"threshold-of-toxicological-concern comparison can be made without one."
        )
    assigned = [r for r in results if r.status == "ok" and r.cramer_class]
    if assigned:
        out.append(
            "A Cramer class is a structural classification and the TTC beside it is an "
            "exposure threshold in micrograms per person per day. Comparing them requires a "
            "systemic exposure estimate for the finished product, which this run does not "
            "produce: the class and the threshold are reported, the comparison is not made."
        )
    class_three = [r for r in assigned if r.cramer_class == "Class III"]
    if class_three and len(class_three) == len(assigned):
        out.append(
            f"All {len(class_three)} structures came back Class III. Class III is the tree's "
            f"default for a structure it cannot place, so a whole panel landing there says "
            f"more about the chemistry being outside the tree's scope than about its hazard."
        )
    return out
