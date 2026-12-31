"""Drive speciation for a whole ligand set under one charge mode.

The pipeline calls :func:`plan_speciation` once, before docking, and carries the resulting
:class:`SpeciationPlan` through the run so that the docking engine, the audit gate and the
report all refer to the same decision about each species' ionisation state.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
from rdkit import Chem

from insilico_derm.logging_utils import get_logger
from insilico_derm.prep_ion.adapters import (
    AdapterUnavailable,
    dimorphite_microstates,
    import_epik_states,
    import_moka_states,
    molscrub_microstates,
)
from insilico_derm.prep_ion.speciation import (
    Microstate,
    SpeciationResult,
    speciate,
    speciation_frame,
)

LOG = get_logger(__name__)

#: A speciation backend: a molecule and a pH window in, microstates out, or AdapterUnavailable.
_SpeciationBackend = Callable[[Chem.Mol, Sequence[float]], list[Microstate]]


@dataclass(slots=True)
class SpeciationPlan:
    """What was decided about every species' ionisation, and how."""

    mode: str
    ph: float
    ph_window: tuple[float, float]
    results: dict[str, SpeciationResult] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    backend_used: str = ""

    def dominant_charge(self, ligand: str) -> int | None:
        result = self.results.get(ligand)
        dominant = result.dominant if result else None
        return None if dominant is None else dominant.formal_charge

    def charges(self) -> dict[str, int]:
        return {
            name: result.dominant.formal_charge
            for name, result in self.results.items()
            if result.dominant is not None
        }

    def dominant_mol(self, ligand: str) -> Chem.Mol | None:
        """The RDKit molecule for the dominant microstate, ready for a charge-aware writer.

        The backend's own molecule is returned when it supplied one, so the state that was
        speciated is the state that reaches Meeko. Only when a backend returned SMILES alone
        is the molecule rebuilt from it.
        """
        result = self.results.get(ligand)
        if result is None or result.dominant is None:
            return None
        if result.dominant.mol is not None:
            return result.dominant.mol
        return Chem.MolFromSmiles(result.dominant.smiles)

    def backends_that_answered(self) -> dict[str, int]:
        """How many species each backend actually speciated, by the dominant state's source.

        ``backend_used`` records what was *asked for*; this records what *ran*. They differ
        whenever a backend was unavailable and the built-in estimator took over, which is the
        case the report has to be able to state plainly.
        """
        counts: dict[str, int] = {}
        for result in self.results.values():
            dominant = result.dominant
            if dominant is None:
                continue
            counts[dominant.source] = counts.get(dominant.source, 0) + 1
        return dict(sorted(counts.items()))

    def overridden(self) -> list[str]:
        """Species whose docked state differs from the one submitted."""
        return [n for n, r in self.results.items() if r.overrides_input]

    def frame(self) -> pd.DataFrame:
        return speciation_frame(self.results.values())

    def summary_frame(self) -> pd.DataFrame:
        """One row per species: input state, docked state and whether they agree."""
        rows: list[dict[str, Any]] = []
        for name, result in self.results.items():
            dominant = result.dominant
            rows.append(
                {
                    "ligand": name,
                    "charge_mode": result.mode,
                    "input_formal_charge": result.input_charge,
                    "docked_formal_charge": dominant.formal_charge if dominant else None,
                    "state_preserved": (
                        None if dominant is None else dominant.formal_charge == result.input_charge
                    ),
                    "n_microstates": len(result.microstates),
                    "dominant_population": round(dominant.population, 4) if dominant else None,
                    "state_penalty_kcal": dominant.state_penalty_kcal if dominant else None,
                    "backend": dominant.source if dominant else "",
                    "ph_window": f"{result.ph_window[0]:g}-{result.ph_window[1]:g}",
                    "warnings": "; ".join(result.warnings) or "none",
                    "provenance": "PREDICTED_MODEL",
                }
            )
        return pd.DataFrame(rows)


def _adapter_states(
    mode: str,
    name: str,
    mol: Chem.Mol,
    ph_window: Sequence[float],
    imported: Mapping[str, list[Microstate]] | None,
    warnings: list[str],
) -> list[Microstate] | None:
    """Fetch microstates from an external backend, or ``None`` to use the built-in path."""
    if imported is not None:
        states = imported.get(name)
        if states:
            return states
        warnings.append(
            f"{name}: no imported {mode} record found; the built-in estimator was used instead"
        )
        return None
    if mode in ("molscrub_states", "dimorphite_enum", "open_speciation"):
        chain: dict[str, tuple[tuple[str, _SpeciationBackend], ...]] = {
            "molscrub_states": (("molscrub", molscrub_microstates),),
            "dimorphite_enum": (("dimorphite_dl", dimorphite_microstates),),
            "open_speciation": (
                ("molscrub", molscrub_microstates),
                ("dimorphite_dl", dimorphite_microstates),
            ),
        }
        failures: list[str] = []
        for backend_name, call in chain[mode]:
            try:
                states = call(mol, ph_window)
            except AdapterUnavailable as exc:
                failures.append(f"{backend_name}: {exc}")
                continue
            if states:
                return states
            failures.append(f"{backend_name}: returned no microstate")
        message = (
            f"no open speciation backend answered for {mode} ({'; '.join(failures)}). The "
            f"built-in Henderson-Hasselbalch estimator was used instead."
        )
        if message not in warnings:
            warnings.append(message)
        return None
    if mode in ("epik_ligprep", "moka_speciation"):
        message = (
            f"{mode} needs a licensed installation or a batch export to import "
            f"(prep_ion.import_path). The built-in Henderson-Hasselbalch estimator was used "
            f"instead, and these results are NOT a licensed calculation."
        )
        if message not in warnings:
            warnings.append(message)
        return None
    return None


def plan_speciation(
    ligands: Iterable[Any],
    *,
    mode: str = "preserve_input",
    ph: float = 7.4,
    ph_window: Sequence[float] | None = None,
    import_path: str | Path | None = None,
) -> SpeciationPlan:
    """Decide the ionisation state of every ligand under ``mode``."""
    window = tuple(ph_window) if ph_window else (ph, ph)
    window_pair = (float(min(window)), float(max(window)))
    warnings: list[str] = []

    imported: Mapping[str, list[Microstate]] | None = None
    if import_path is not None:
        path = Path(import_path)
        try:
            if path.suffix.lower() in (".sdf", ".sd", ".mae"):
                imported = import_epik_states(path)
                backend = "epik_ligprep_import"
            else:
                imported = import_moka_states(path)
                backend = "moka_import"
            LOG.info("imported speciation for %d species from %s", len(imported), path)
        except (OSError, ValueError) as exc:
            warnings.append(f"could not import speciation from {path}: {exc}")
            imported = None
            backend = "builtin"
    else:
        backend = {
            "preserve_input": "input_structure",
            "obabel_ph74": "obabel",
            "molscrub_states": "molscrub",
            "dimorphite_enum": "dimorphite_dl",
            "open_speciation": "molscrub_then_dimorphite_dl",
            "epik_ligprep": "epik",
            "moka_speciation": "moka",
        }.get(mode, "builtin")

    plan = SpeciationPlan(
        mode=mode, ph=ph, ph_window=window_pair, warnings=warnings, backend_used=backend
    )
    for lig in ligands:
        name = getattr(lig, "name", str(lig))
        mol = getattr(lig, "mol", None)
        if mol is None:
            warnings.append(f"{name}: no structure available, speciation skipped")
            continue
        states = (
            _adapter_states(mode, name, mol, window_pair, imported, warnings)
            if mode != "preserve_input" else None
        )
        plan.results[name] = speciate(
            name, mol, mode=mode, ph=ph, ph_window=window_pair, adapter_states=states
        )
    overridden = plan.overridden()
    if overridden and mode != "preserve_input":
        warnings.append(
            f"{len(overridden)} species were docked in a different ionisation state than "
            f"submitted: {', '.join(sorted(overridden))}"
        )
    return plan


def speciation_tables(plan: SpeciationPlan) -> dict[str, pd.DataFrame]:
    """The tables a speciation plan contributes to the report bundle."""
    tables: dict[str, pd.DataFrame] = {}
    detail = plan.frame()
    if not detail.empty:
        tables["ligand_speciation"] = detail
    summary = plan.summary_frame()
    if not summary.empty:
        tables["speciation_summary"] = summary
    return tables
