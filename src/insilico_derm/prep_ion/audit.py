"""The charge-collapse audit gate.

This exists because of a specific, reproduced failure. Screening chitosan salicylate with
v0.1.0 submitted salicylic acid and the salicylate anion as separate species. Both reached
AutoDock Vina as byte-identical PDBQT files, because the conversion step re-protonated at
pH 7.4, and both returned -7.135 kcal/mol. Nothing in the run said so. The two identical rows
in the results table read as evidence that charge state does not matter here; in fact the
comparison had never been performed.

The gate closes that hole. Every structure file handed to a docking engine is hashed. When two
species that differ in formal charge produce the same hash, the run either warns loudly or
fails, depending on ``on_collapse``. The check is on the bytes actually written, not on the
inputs or the configuration, because that is the only thing that proves what was docked.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from insilico_derm.logging_utils import get_logger

LOG = get_logger(__name__)

CollapsePolicy = Literal["warn", "fail", "ignore"]


class ChargeCollapseError(RuntimeError):
    """Raised when distinct charge states collapsed and ``on_collapse='fail'``."""


@dataclass(slots=True)
class PreparedInput:
    """One structure file as actually handed to a docking engine."""

    ligand: str
    path: Path
    formal_charge: int
    sha256: str
    n_atoms: int = 0
    target: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "ligand": self.ligand,
            "target": self.target,
            "prepared_path": str(self.path),
            "formal_charge": self.formal_charge,
            "n_atoms": self.n_atoms,
            "sha256": self.sha256,
        }


@dataclass(slots=True)
class CollapseGroup:
    """A set of species whose prepared inputs are byte-identical."""

    sha256: str
    ligands: list[str]
    charges: list[int]

    @property
    def is_collapse(self) -> bool:
        """True when species that should differ in charge became the same file."""
        return len(set(self.charges)) > 1

    def as_dict(self) -> dict[str, Any]:
        return {
            "sha256": self.sha256,
            "ligands": "; ".join(self.ligands),
            "distinct_formal_charges": "; ".join(str(c) for c in sorted(set(self.charges))),
            "n_species": len(self.ligands),
            "charge_collapse": self.is_collapse,
        }


@dataclass(slots=True)
class CollapseAudit:
    """The result of auditing one docking campaign's prepared inputs."""

    inputs: list[PreparedInput] = field(default_factory=list)
    groups: list[CollapseGroup] = field(default_factory=list)
    policy: CollapsePolicy = "warn"

    @property
    def collapses(self) -> list[CollapseGroup]:
        return [g for g in self.groups if g.is_collapse]

    @property
    def clean(self) -> bool:
        return not self.collapses

    def frame(self) -> pd.DataFrame:
        """The ``charge_collapse_audit`` table."""
        if not self.groups:
            return pd.DataFrame()
        rows = [g.as_dict() for g in self.groups]
        frame = pd.DataFrame(rows)
        frame["provenance"] = "PREDICTED_RULE_BASED"
        return frame.sort_values(
            ["charge_collapse", "n_species"], ascending=[False, False]
        ).reset_index(drop=True)

    def input_frame(self) -> pd.DataFrame:
        """The ``prepared_inputs`` table: one row per structure file written."""
        if not self.inputs:
            return pd.DataFrame()
        return pd.DataFrame([i.as_dict() for i in self.inputs])

    def summary(self) -> str:
        if self.clean:
            return (
                f"charge-collapse audit clean: {len(self.inputs)} prepared input(s), no two "
                f"species with different formal charges produced the same file"
            )
        parts = [
            f"{' and '.join(g.ligands)} (charges "
            f"{', '.join(str(c) for c in sorted(set(g.charges)))})"
            for g in self.collapses
        ]
        return (
            f"charge-collapse detected in {len(self.collapses)} group(s): {'; '.join(parts)}. "
            f"These species reached the docking engine as byte-identical files, so any "
            f"difference between their scores is impossible by construction."
        )


def hash_file(path: str | Path) -> str:
    """SHA-256 of a file's bytes."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hash_structure_text(text: str) -> str:
    """SHA-256 of structure text, ignoring comment and title lines.

    Two PDBQT files can differ only in a ``REMARK`` naming the ligand while describing the
    identical molecule. Comparing raw bytes would miss that collapse, so title and remark
    records are stripped before hashing.
    """
    skip = ("REMARK", "COMPND", "TITLE", "HEADER", "#", "USER")
    kept = [
        line.rstrip()
        for line in text.splitlines()
        if line.strip() and not line.lstrip().startswith(skip)
    ]
    return hashlib.sha256("\n".join(kept).encode("utf-8")).hexdigest()


def hash_prepared_structure(path: str | Path) -> str:
    """Content hash of a prepared structure file, comment lines excluded."""
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:  # pragma: no cover - unreadable file
        return hash_file(path)
    return hash_structure_text(text)


def audit_prepared_inputs(
    inputs: Iterable[PreparedInput],
    *,
    policy: CollapsePolicy = "warn",
) -> CollapseAudit:
    """Group prepared inputs by content hash and flag charge collapses.

    Raises :class:`ChargeCollapseError` when a collapse is found and ``policy='fail'``.
    """
    collected = list(inputs)
    buckets: dict[str, CollapseGroup] = {}
    for item in collected:
        group = buckets.get(item.sha256)
        if group is None:
            buckets[item.sha256] = CollapseGroup(item.sha256, [item.ligand], [item.formal_charge])
        elif item.ligand not in group.ligands:
            group.ligands.append(item.ligand)
            group.charges.append(item.formal_charge)
    audit = CollapseAudit(inputs=collected, groups=list(buckets.values()), policy=policy)

    if audit.clean or policy == "ignore":
        if audit.clean:
            LOG.debug("%s", audit.summary())
        return audit
    message = audit.summary()
    if policy == "fail":
        raise ChargeCollapseError(message)
    LOG.warning("%s", message)
    LOG.warning(
        "set prep_ion.charge_mode to 'preserve_input' (and install meeko) to keep distinct "
        "charge states distinct, or prep_ion.on_collapse='fail' to stop the run here"
    )
    return audit


def expected_charge_map(
    speciation: Mapping[str, Any] | pd.DataFrame,
) -> dict[str, int]:
    """Map ligand name to the dominant formal charge from a speciation record."""
    if isinstance(speciation, pd.DataFrame):
        if speciation.empty or "ligand" not in speciation.columns:
            return {}
        dominant = (
            speciation[speciation.get("is_dominant", True)]
            if "is_dominant" in speciation.columns else speciation
        )
        return {
            str(row["ligand"]): int(row["formal_charge"])
            for _, row in dominant.iterrows()
            if pd.notna(row.get("formal_charge"))
        }
    out: dict[str, int] = {}
    for name, result in speciation.items():
        dom = getattr(result, "dominant", None)
        if dom is not None:
            out[str(name)] = int(dom.formal_charge)
    return out


def verify_against_speciation(
    audit: CollapseAudit,
    expected: Mapping[str, int],
) -> pd.DataFrame:
    """Compare the charge intended by speciation with what the prepared file actually carries.

    A row where the two disagree means the preparation step silently changed the ionisation,
    which is the upstream cause of a collapse rather than the collapse itself.
    """
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in audit.inputs:
        if item.ligand in seen:
            continue
        seen.add(item.ligand)
        want = expected.get(item.ligand)
        rows.append(
            {
                "ligand": item.ligand,
                "intended_formal_charge": want,
                "prepared_formal_charge": item.formal_charge,
                "state_preserved": None if want is None else want == item.formal_charge,
                "sha256": item.sha256,
                "provenance": "PREDICTED_RULE_BASED",
            }
        )
    return pd.DataFrame(rows)


def collapse_warnings(audit: CollapseAudit) -> list[str]:
    """Report-ready sentences describing every collapse found."""
    out: list[str] = []
    for group in audit.collapses:
        charges = ", ".join(str(c) for c in sorted(set(group.charges)))
        out.append(
            f"{' and '.join(group.ligands)} were submitted with different formal charges "
            f"({charges}) but reached the docking engine as the same structure. Their scores "
            f"are the same calculation reported more than once, not independent results."
        )
    return out


def pairs_expected_distinct(
    names: Sequence[str],
    charges: Mapping[str, int],
) -> list[tuple[str, str]]:
    """Pairs of species whose declared charges differ, i.e. that must not collapse."""
    out: list[tuple[str, str]] = []
    ordered = list(names)
    for i, left in enumerate(ordered):
        for right in ordered[i + 1:]:
            if left in charges and right in charges and charges[left] != charges[right]:
                out.append((left, right))
    return out
