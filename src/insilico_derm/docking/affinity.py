"""Binding-energy derived quantities: Ki, ligand efficiency, LLE and reference deltas."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from typing import Any

import pandas as pd

R_KCAL = 1.987204259e-3   # kcal mol^-1 K^-1
T_DEFAULT = 298.15        # K


def ki_from_dg(dg_kcal_mol: float, temperature_k: float = T_DEFAULT) -> float:
    """Theoretical inhibition constant Ki in molar units.

    Ki = exp(dG / RT). With dG in kcal/mol and R in kcal mol^-1 K^-1 this returns Ki in
    mol/L, i.e. the concentration at which half of the target is occupied under the
    assumption that the docking score equals the binding free energy. That assumption is
    the weak link: scoring functions carry roughly 1.5-2.5 kcal/mol of error, which is a
    10-70x factor on Ki. Treat Ki as an order-of-magnitude indicator only.
    """
    return float(math.exp(dg_kcal_mol / (R_KCAL * temperature_k)))


def dg_from_ki(ki_molar: float, temperature_k: float = T_DEFAULT) -> float:
    """Inverse of :func:`ki_from_dg` (used by the experimental calibration adapter)."""
    if ki_molar <= 0:
        raise ValueError("Ki must be positive")
    return float(R_KCAL * temperature_k * math.log(ki_molar))


def pki(ki_molar: float) -> float:
    """pKi = -log10(Ki[M])."""
    if ki_molar <= 0:
        raise ValueError("Ki must be positive")
    return float(-math.log10(ki_molar))


def ligand_efficiency(dg_kcal_mol: float, heavy_atoms: int) -> float:
    """LE = -dG / N_heavy (kcal mol^-1 per heavy atom)."""
    if heavy_atoms <= 0:
        raise ValueError("heavy_atoms must be positive")
    return float(-dg_kcal_mol / heavy_atoms)


def lipophilic_ligand_efficiency(pic50: float | None, clogp: float) -> float | None:
    """LLE = pIC50 - cLogP. Returns ``None`` when no measured potency is supplied.

    LLE is deliberately not computed from docking scores: it is only meaningful with
    experimental potency, so a missing pIC50 yields ``None`` rather than a fabricated value.
    """
    if pic50 is None:
        return None
    return float(pic50 - clogp)


def ligand_efficiency_dependent_lipophilicity(dg_kcal_mol: float, heavy_atoms: int,
                                              clogp: float) -> float:
    """LELP = cLogP / LE - a lipophilicity-corrected efficiency metric."""
    le = ligand_efficiency(dg_kcal_mol, heavy_atoms)
    if le == 0:
        return float("inf")
    return float(clogp / le)


def delta_delta_g(dg_kcal_mol: float, reference_dg_kcal_mol: float | None) -> float | None:
    """ddG = dG(ligand) - dG(reference control). Negative means better than the control."""
    if reference_dg_kcal_mol is None:
        return None
    return float(dg_kcal_mol - reference_dg_kcal_mol)


def format_ki(ki_molar: float) -> tuple[float, str]:
    """Human-readable Ki with an automatically chosen unit."""
    if ki_molar >= 1e-3:
        return round(ki_molar * 1e3, 3), "mM"
    if ki_molar >= 1e-6:
        return round(ki_molar * 1e6, 3), "uM"
    if ki_molar >= 1e-9:
        return round(ki_molar * 1e9, 3), "nM"
    return round(ki_molar * 1e12, 3), "pM"


def binding_affinity_table(
    records: Iterable[Mapping[str, Any]],
    *,
    temperature_k: float = T_DEFAULT,
    reference_scores: Mapping[str, float] | None = None,
    potency_pic50: Mapping[str, float] | None = None,
    reference_controls: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """Expand docking records into the full affinity/efficiency table.

    Each record must supply ``ligand``, ``target``, ``dg_kcal_mol`` and ``heavy_atoms``;
    ``clogp`` is optional but required for LLE/LELP.

    ``reference_controls`` maps a target to the name of its positive control, which is reported
    alongside the reference energy so that an absent reference is explained rather than blank.
    LLE is emitted only when measured potency is supplied in ``potency_pic50``: it is defined as
    pIC50 - logP, and a docking score is not a pIC50, so inventing one would be a fabrication.
    """
    reference_scores = reference_scores or {}
    potency_pic50 = potency_pic50 or {}
    reference_controls = reference_controls or {}
    rows: list[dict[str, Any]] = []
    for rec in records:
        dg = float(rec["dg_kcal_mol"])
        heavy = int(rec["heavy_atoms"])
        clogp = float(rec.get("clogp", 0.0))
        ki = ki_from_dg(dg, temperature_k)
        ki_value, ki_unit = format_ki(ki)
        target_id = str(rec["target"])
        ref = reference_scores.get(target_id)
        control_name = reference_controls.get(target_id)
        pic50 = potency_pic50.get(str(rec["ligand"]))
        # A blank reference must never be unexplained: say which control was expected and why
        # no value was produced, so a reader is not left guessing whether it failed silently.
        if ref is not None:
            reference_status = "docked"
        elif control_name:
            reference_status = f"control {control_name!r} not in the ligand set"
        else:
            reference_status = "no positive control defined for this target"
        rows.append(
            {
                "ligand": rec["ligand"],
                "target": rec["target"],
                "dg_kcal_mol": round(dg, 3),
                "ki_molar": ki,
                "ki_value": ki_value,
                "ki_unit": ki_unit,
                "ki_uM": round(ki * 1e6, 4),
                "pki": round(pki(ki), 3),
                "ligand_efficiency": round(ligand_efficiency(dg, heavy), 4),
                "lelp": round(ligand_efficiency_dependent_lipophilicity(dg, heavy, clogp), 3),
                "lle": (
                    round(float(lle_value), 3)
                    if (lle_value := lipophilic_ligand_efficiency(pic50, clogp)) is not None
                    else None
                ),
                "reference_control": control_name or "none",
                "reference_status": reference_status,
                "reference_dg_kcal_mol": ref,
                "ddg_vs_control_kcal_mol": (
                    round(float(ddg), 3)
                    if (ddg := delta_delta_g(dg, ref)) is not None else None
                ),
                "heavy_atoms": heavy,
                "clogp": round(clogp, 3),
                "temperature_k": temperature_k,
            }
        )
    return pd.DataFrame(rows)
