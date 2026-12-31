"""Loading and querying the curated skin-target panel (``configs/skin_targets.yaml``)."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from insilico_derm.config import load_yaml
from insilico_derm.logging_utils import get_logger

LOG = get_logger(__name__)


@dataclass(slots=True)
class SkinTarget:
    """One dermo-cosmetic target, mapped layer -> cell type -> biological process."""

    id: str
    name: str
    pdb_id: str | None
    layer: str
    cell_types: tuple[str, ...]
    process: str
    marker: str | None
    reference_ligand: str | None = None
    site_center: tuple[float, float, float] | None = None
    site_residues: tuple[str, ...] = ()
    positive_control: str | None = None
    requires_homology_model: bool = False
    #: How tractable this site is for docking. ``cavity`` is an enclosed pocket;
    #: ``metal_chelate`` is a cavity whose recognition is dominated by a catalytic metal, so
    #: the cofactor must be retained; ``ppi_surface_patch`` is a protein-protein interface
    #: with no pocket, where a docking score reports surface complementarity and must not be
    #: read as inhibition.
    pocket_tractability: str = "cavity"
    #: Heteroatom codes that must survive receptor preparation for this site to be meaningful.
    required_cofactors: tuple[str, ...] = ()
    #: Why the site is annotated the way it is, carried into the report verbatim.
    tractability_note: str = ""
    #: How ``reference_ligand`` was established, carried into the report verbatim. A redocking
    #: benchmark reproduces this ligand's deposited pose, so a wrong code does not fail loudly:
    #: it silently withholds the only validation the docking setup has.
    reference_ligand_note: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "target": self.id,
            "target_name": self.name,
            "pdb_id": self.pdb_id,
            "skin_layer": self.layer,
            "cell_types": ";".join(self.cell_types),
            "biological_process": self.process,
            "marker": self.marker or "none",
            "positive_control": self.positive_control or "none",
            "annotated_site_residues": ";".join(self.site_residues) or "none",
            "requires_homology_model": self.requires_homology_model,
            "pocket_tractability": self.pocket_tractability,
            "required_cofactors": ";".join(self.required_cofactors) or "none",
            "tractability_note": self.tractability_note,
            "reference_ligand": self.reference_ligand or "none",
            "reference_ligand_note": self.reference_ligand_note,
            "redock_eligible": self.redock_eligibility[0],
            "redock_skip_reason": self.redock_eligibility[1] or "none",
            "site_center": (
                ";".join(f"{v:.3f}" for v in self.site_center) if self.site_center else "derived"
            ),
        }

    @property
    def is_pocket(self) -> bool:
        """True when the site is an enclosed cavity rather than a surface patch."""
        return self.pocket_tractability in ("cavity", "metal_chelate")

    @property
    def redock_eligibility(self) -> tuple[bool, str]:
        """Whether a redocking benchmark is possible here, and the reason when it is not.

        Derived from the annotation rather than declared beside it, so the two cannot drift
        apart. A target that cannot be redocked is not a defect to hide: it is a target whose
        docking setup carries no internal validation, and the run has to be able to say which
        ones those are.
        """
        if self.requires_homology_model or not self.pdb_id:
            return False, (
                "model_only: there is no deposited structure for this target, so there is no "
                "experimental pose to reproduce"
            )
        if not self.is_pocket:
            return False, (
                f"not_a_pocket: the site is annotated {self.pocket_tractability}, where a "
                f"docking score reports surface complementarity rather than occupancy of a "
                f"cavity, so reproducing a pose would not validate anything"
            )
        if not self.reference_ligand:
            return False, (
                "no_deposited_ligand: the structure carries no active-site ligand to redock. "
                "Redock a known inhibitor against a holo structure of this target instead"
            )
        return True, ""


@dataclass(slots=True)
class SkinTargetPanel:
    """The full target panel plus layer-exposure and marker metadata."""

    targets: list[SkinTarget]
    layer_exposure: dict[str, dict[str, float]]
    markers: dict[str, dict[str, Any]]
    temperature_k: float = 298.15
    version: str = "unknown"

    def __iter__(self) -> Iterator[SkinTarget]:
        return iter(self.targets)

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, target_id: str) -> SkinTarget:
        for target in self.targets:
            if target.id == target_id:
                return target
        raise KeyError(target_id)

    @property
    def ids(self) -> list[str]:
        return [t.id for t in self.targets]

    def by_layer(self, layer: str) -> list[SkinTarget]:
        return [t for t in self.targets if t.layer == layer]

    def by_marker(self, marker: str) -> list[SkinTarget]:
        return [t for t in self.targets if t.marker == marker]

    def by_process(self, process: str) -> list[SkinTarget]:
        return [t for t in self.targets if t.process == process]

    def select(self, ids: Iterable[str] | None = None,
               *, exclude_homology: bool = True) -> list[SkinTarget]:
        """Select targets by id, optionally dropping those needing a homology model."""
        chosen = self.targets if ids is None else [self[i] for i in ids]
        if exclude_homology:
            dropped = [t.id for t in chosen if t.requires_homology_model]
            if dropped:
                LOG.info("excluding homology-model targets: %s", ", ".join(dropped))
            chosen = [t for t in chosen if not t.requires_homology_model]
        return chosen

    def controls(self) -> dict[str, str]:
        return {t.id: t.positive_control for t in self.targets if t.positive_control}

    def layer_fraction(self, layer: str) -> float:
        """C_eff fraction of the applied surface concentration reaching ``layer``."""
        entry = self.layer_exposure.get(layer)
        if entry is None:
            LOG.warning("no layer_exposure entry for %r; assuming 0.05", layer)
            return 0.05
        return float(entry.get("c_eff_fraction", 0.05))

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame([t.as_dict() for t in self.targets])


def _tractability(entry: dict[str, Any], allowed: set[str]) -> str:
    """Validate the pocket-tractability tag, defaulting to ``cavity`` when absent."""
    value = str(entry.get("pocket_tractability", "cavity") or "cavity").strip().lower()
    if value not in allowed:
        raise ValueError(
            f"target {entry.get('id', '?')} has pocket_tractability={value!r}; expected one "
            f"of {sorted(allowed)}"
        )
    return value


def load_target_panel(path: str | Path) -> SkinTargetPanel:
    """Parse ``skin_targets.yaml`` into a :class:`SkinTargetPanel`."""
    data = load_yaml(path)
    raw_targets = data.get("targets")
    if not isinstance(raw_targets, list) or not raw_targets:
        raise ValueError(f"{path} has no 'targets' list")
    known = {
        "id", "name", "pdb_id", "layer", "cell_types", "process", "marker",
        "reference_ligand", "reference_ligand_note", "site_center", "site_residues",
        "positive_control",
        "requires_homology_model", "pocket_tractability", "required_cofactors",
        "tractability_note",
    }
    tractability_values = {"cavity", "metal_chelate", "ppi_surface_patch", "unknown"}
    targets: list[SkinTarget] = []
    for entry in raw_targets:
        missing = {"id", "name", "layer", "process"} - set(entry)
        if missing:
            raise ValueError(f"target {entry.get('id', '?')} is missing {sorted(missing)}")
        center = entry.get("site_center")
        targets.append(
            SkinTarget(
                id=str(entry["id"]),
                name=str(entry["name"]),
                pdb_id=entry.get("pdb_id"),
                layer=str(entry["layer"]),
                cell_types=tuple(entry.get("cell_types") or ()),
                process=str(entry["process"]),
                marker=entry.get("marker"),
                reference_ligand=entry.get("reference_ligand"),
                reference_ligand_note=str(entry.get("reference_ligand_note") or ""),
                site_center=tuple(float(v) for v in center) if center else None,  # type: ignore[arg-type]
                site_residues=tuple(str(r) for r in (entry.get("site_residues") or ())),
                positive_control=entry.get("positive_control"),
                requires_homology_model=bool(entry.get("requires_homology_model", False)),
                pocket_tractability=_tractability(entry, tractability_values),
                required_cofactors=tuple(
                    str(c).strip().upper() for c in (entry.get("required_cofactors") or ())
                ),
                tractability_note=str(entry.get("tractability_note", "") or ""),
                extra={k: v for k, v in entry.items() if k not in known},
            )
        )
    meta = data.get("meta", {}) or {}
    panel = SkinTargetPanel(
        targets=targets,
        layer_exposure=data.get("layer_exposure", {}) or {},
        markers=data.get("markers", {}) or {},
        temperature_k=float(meta.get("temperature_k", 298.15)),
        version=str(meta.get("version", "unknown")),
    )
    LOG.info("loaded %d skin target(s) from %s (v%s)", len(panel), path, panel.version)
    return panel
