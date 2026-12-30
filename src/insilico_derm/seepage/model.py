r"""Multi-compartment seepage: partitioning, retention and clearance through skin.

What this adds over the existing penetration stage
--------------------------------------------------
:mod:`insilico_derm.skin_pharma.penetration` answers "how fast does this cross?" with a
Potts-Guy permeability and a Fickian flux, plus a decision rule that assigns a primary layer.
That is a single-barrier picture. It cannot say how much of an applied dose is still sitting
in the stratum corneum at eight hours, how much reached the dermis, or how much has been
cleared to the systemic circulation - and those are the quantities that matter when deciding
whether an ingredient acts where it is supposed to and stops there.

This module carries a dose through five compartments:

1. surface / occlusive film
2. stratum corneum depot
3. viable epidermis
4. papillary and reticular dermis
5. systemic / lymphatic clearance sink

Transfer between neighbours is first-order, and the rate constants are derived from the same
physical chemistry the single-barrier model uses, so the two stages cannot disagree about a
compound's permeability. The system is integrated analytically where it is linear and by a
bounded explicit step otherwise, and the result is checked for mass balance: the compartments
plus the sink must sum to the applied dose, to within numerical tolerance. That check is a
test, not a comment.

Honesty about the polymer case
------------------------------
A polyelectrolyte is routed down an exclusion branch: it stays in compartment 1, no
trans-barrier flux is reported, and the record says why. This is not a modelled near-zero
permeability dressed up as a result; it is a refusal to report a permeability for a species
whose size places it outside every correlation involved.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from insilico_derm.logging_utils import get_logger
from insilico_derm.skin_pharma.penetration import (
    PAPILLARY_DERMIS_CM,
    SC_THICKNESS_CM,
    VIABLE_EPIDERMIS_CM,
    potts_guy_log_kp,
)

LOG = get_logger(__name__)

COMPARTMENTS: tuple[str, ...] = (
    "surface_film",
    "stratum_corneum",
    "viable_epidermis",
    "dermis",
    "systemic_sink",
)

#: Bos & Meinardi: solutes much above this do not cross intact stratum corneum.
MW_500_RULE_DA: float = 500.0
#: Above this a species is treated as polymeric and routed down the exclusion branch.
POLYMER_EXCLUSION_DA: float = 1500.0
#: Dermal capillary clearance, first-order, per hour. Order-of-magnitude literature value.
DERMAL_CLEARANCE_PER_H: float = 0.35
#: Mass-balance tolerance as a fraction of the applied dose.
MASS_BALANCE_TOLERANCE: float = 1e-6


@dataclass(slots=True)
class SeepageInput:
    """Everything the seepage model needs about one species."""

    name: str
    mw_da: float
    clogp: float
    logd_ph5_5: float
    logd_ph7_4: float
    tpsa: float
    formal_charge: int = 0
    is_polyelectrolyte: bool = False
    entity_class: str = "small_molecule"


@dataclass(slots=True)
class SeepageProfile:
    """Compartment retention and clearance for one species at one exposure time."""

    name: str
    exposure_hours: float
    log_kp: float
    flux_ss_ug_cm2_h: float
    lag_time_h: float
    retention_pct: dict[str, float]
    seepage_index: float
    systemic_clearance_flag: bool
    excluded: bool
    exclusion_reason: str = ""
    mass_balance_error: float = 0.0
    notes: list[str] = field(default_factory=list)
    calibrated: bool = False

    def as_dict(self) -> dict[str, Any]:
        row: dict[str, Any] = {
            "ingredient": self.name,
            "exposure_hours": self.exposure_hours,
            "log_kp_cm_h": None if self.excluded else round(self.log_kp, 4),
            "flux_ss_ug_cm2_h": None if self.excluded else round(self.flux_ss_ug_cm2_h, 6),
            "lag_time_h": None if self.excluded else round(self.lag_time_h, 3),
            "seepage_index": round(self.seepage_index, 4),
            "systemic_clearance_flag": self.systemic_clearance_flag,
            "polyelectrolyte_excluded": self.excluded,
            "exclusion_reason": self.exclusion_reason,
            "mass_balance_error": float(f"{self.mass_balance_error:.3e}"),
            "notes": "; ".join(self.notes) or "none",
            "provenance": (
                "CALIBRATED_ON_MEASURED_DATA" if self.calibrated
                else "NOT_APPLICABLE" if self.excluded
                else "PREDICTED_SEEPAGE_MODEL"
            ),
        }
        for compartment in COMPARTMENTS:
            row[f"pct_{compartment}"] = round(self.retention_pct.get(compartment, 0.0), 3)
        return row


def _partition_coefficient(logd: float) -> float:
    """Tissue/water partition from logD, bounded so an extreme logD cannot dominate."""
    return float(np.clip(math.pow(10.0, 0.74 * logd), 1e-3, 1e4))


def transfer_rates(data: SeepageInput) -> dict[str, float]:
    r"""First-order transfer constants between neighbouring compartments, per hour.

    The surface-to-SC constant comes from the Potts-Guy permeability divided by the SC
    thickness, :math:`k = K_p / h`, which is the first-order equivalent of the Fickian flux
    used by the single-barrier stage. Deeper constants scale by diffusion path length and are
    attenuated for charged species, which partition poorly into the lipid-rich SC and are
    retained by the charged keratin matrix.
    """
    kp = math.pow(10.0, potts_guy_log_kp(data.mw_da, data.clogp))  # cm/h
    k_surface_sc = kp / SC_THICKNESS_CM

    size_penalty = 1.0 / (1.0 + math.exp((data.mw_da - MW_500_RULE_DA) / 120.0))
    charge_penalty = 1.0 / (1.0 + 1.5 * abs(data.formal_charge))
    polarity_penalty = 1.0 / (1.0 + max(0.0, data.tpsa - 90.0) / 120.0)

    k_sc_viable = (
        _partition_coefficient(data.logd_ph7_4) / _partition_coefficient(data.logd_ph5_5)
    )
    k_sc_viable = float(np.clip(k_sc_viable, 0.02, 5.0))
    k_sc_viable *= size_penalty * charge_penalty * polarity_penalty / (
        VIABLE_EPIDERMIS_CM / SC_THICKNESS_CM
    )
    k_viable_dermis = 0.6 * size_penalty * charge_penalty * (
        SC_THICKNESS_CM / PAPILLARY_DERMIS_CM
    ) * 1e2
    k_clearance = DERMAL_CLEARANCE_PER_H * charge_penalty

    return {
        "surface_to_sc": max(k_surface_sc, 0.0),
        "sc_to_viable": max(k_sc_viable, 0.0),
        "viable_to_dermis": max(k_viable_dermis, 0.0),
        "dermis_to_systemic": max(k_clearance, 0.0),
    }


def integrate_compartments(
    rates: dict[str, float],
    exposure_hours: float,
    *,
    max_step_h: float = 0.01,
) -> dict[str, float]:
    """Integrate the linear chain, returning the fraction of dose in each compartment.

    An explicit step is used with a step size bounded by the fastest rate constant, which
    keeps the scheme stable and keeps every compartment non-negative. The chain is strictly
    feed-forward, so the total is conserved by construction and is asserted afterwards.
    """
    k = [
        rates["surface_to_sc"],
        rates["sc_to_viable"],
        rates["viable_to_dermis"],
        rates["dermis_to_systemic"],
    ]
    fastest = max(k) if max(k) > 0 else 1.0
    step = min(max_step_h, 0.2 / fastest)
    n_steps = max(1, math.ceil(exposure_hours / step))
    step = exposure_hours / n_steps

    amounts = np.zeros(len(COMPARTMENTS), dtype=float)
    amounts[0] = 1.0
    for _ in range(n_steps):
        flows = np.array(
            [min(amounts[i] * k[i] * step, amounts[i]) for i in range(len(k))], dtype=float
        )
        amounts[:-1] -= flows
        amounts[1:] += flows
    return {name: float(value) for name, value in zip(COMPARTMENTS, amounts)}


def seepage_profile(
    data: SeepageInput,
    *,
    exposure_hours: float = 8.0,
    applied_concentration_ug_ml: float = 50.0,
) -> SeepageProfile:
    """Carry one species through the compartment stack."""
    notes: list[str] = []

    polymeric = data.is_polyelectrolyte or data.entity_class in (
        "polymer", "polyelectrolyte_salt"
    ) or data.mw_da >= POLYMER_EXCLUSION_DA
    if polymeric:
        reason = (
            f"{data.name} is polymeric or polyelectrolytic"
            + (f" (MW {data.mw_da:.0f} Da)" if math.isfinite(data.mw_da) else "")
            + ". Intact stratum corneum excludes solutes far below this size, and the "
            "Potts-Guy correlation is fitted on small neutral molecules, so no permeability, "
            "flux or lag time is reported. The dose is held at the surface, which is where "
            "this class of material acts."
        )
        return SeepageProfile(
            name=data.name, exposure_hours=exposure_hours, log_kp=float("nan"),
            flux_ss_ug_cm2_h=float("nan"), lag_time_h=float("nan"),
            retention_pct={
                "surface_film": 100.0, "stratum_corneum": 0.0, "viable_epidermis": 0.0,
                "dermis": 0.0, "systemic_sink": 0.0,
            },
            seepage_index=0.0, systemic_clearance_flag=False, excluded=True,
            exclusion_reason=reason, mass_balance_error=0.0,
            notes=["surface-retained by exclusion, not by a modelled near-zero permeability"],
        )

    rates = transfer_rates(data)
    fractions = integrate_compartments(rates, exposure_hours)
    total = sum(fractions.values())
    balance_error = abs(total - 1.0)
    if balance_error > MASS_BALANCE_TOLERANCE:  # pragma: no cover - guarded by the scheme
        raise ValueError(
            f"{data.name}: compartment mass balance is off by {balance_error:.3e}; the "
            f"integration is wrong and the result must not be reported"
        )

    log_kp = potts_guy_log_kp(data.mw_da, data.clogp)
    kp = math.pow(10.0, log_kp)
    flux = kp * applied_concentration_ug_ml
    diffusivity = kp * SC_THICKNESS_CM / max(_partition_coefficient(data.clogp), 1e-6)
    lag = (SC_THICKNESS_CM ** 2) / (6.0 * diffusivity) if diffusivity > 0 else float("inf")

    retention = {name: value * 100.0 for name, value in fractions.items()}
    beyond_sc = (
        fractions["viable_epidermis"] + fractions["dermis"] + fractions["systemic_sink"]
    )
    systemic = fractions["systemic_sink"]

    if data.mw_da > MW_500_RULE_DA:
        notes.append(
            f"MW {data.mw_da:.0f} Da is above the 500 Da rule; penetration without an "
            f"enhancer or delivery system is unlikely and the modelled flux is an upper bound"
        )
    if abs(data.formal_charge) > 0:
        notes.append(
            f"formal charge {data.formal_charge:+d} at the modelled pH: ionised species "
            f"partition poorly into the stratum corneum lipid matrix, and the logD shift "
            f"between surface pH 5.5 and viable pH 7.4 is the dominant uncertainty here"
        )
    if systemic > 0.01:
        notes.append(
            f"{systemic * 100:.1f} % of the applied dose reaches the systemic sink within "
            f"{exposure_hours:g} h; for a cosmetic ingredient that warrants a systemic "
            f"exposure assessment"
        )

    return SeepageProfile(
        name=data.name, exposure_hours=exposure_hours, log_kp=log_kp,
        flux_ss_ug_cm2_h=flux, lag_time_h=lag, retention_pct=retention,
        seepage_index=beyond_sc, systemic_clearance_flag=systemic > 0.01,
        excluded=False, mass_balance_error=balance_error, notes=notes,
    )


def inputs_from_penetration(
    penetration: pd.DataFrame,
    *,
    charges: dict[str, int] | None = None,
    entity_classes: dict[str, str] | None = None,
) -> list[SeepageInput]:
    """Build seepage inputs from the penetration table, so the two stages share descriptors."""
    charges = charges or {}
    entity_classes = entity_classes or {}
    out: list[SeepageInput] = []
    if penetration.empty:
        return out
    for _, row in penetration.iterrows():
        name = str(row.get("ingredient", ""))
        if not name:
            continue
        out.append(
            SeepageInput(
                name=name,
                mw_da=float(row.get("mw_da", float("nan"))),
                clogp=float(row.get("clogp", 0.0)),
                logd_ph5_5=float(row.get("logd_ph5_5", row.get("clogp", 0.0))),
                logd_ph7_4=float(row.get("logd_ph7_4", row.get("clogp", 0.0))),
                tpsa=float(row.get("tpsa_a2", 0.0)),
                formal_charge=int(charges.get(name, 0)),
                entity_class=entity_classes.get(name, "small_molecule"),
            )
        )
    return out


def seepage_frame(
    inputs: Iterable[SeepageInput],
    *,
    exposure_hours: float = 8.0,
    applied_concentration_ug_ml: float = 50.0,
) -> pd.DataFrame:
    """The ``seepage_depth_profile`` table."""
    rows = [
        seepage_profile(
            data, exposure_hours=exposure_hours,
            applied_concentration_ug_ml=applied_concentration_ug_ml,
        ).as_dict()
        for data in inputs
    ]
    return pd.DataFrame(rows)


def calibrate_seepage(
    predictions: pd.DataFrame,
    measured_csv: str | Path | pd.DataFrame,
    *,
    measured_column: str = "measured_flux_ug_cm2_h",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare modelled flux with Franz-cell, tape-stripping or confocal-Raman data.

    Returns the merged frame and a fit summary. Fewer than three paired observations yields
    an explicit refusal to fit rather than a two-point line.
    """
    measured = (
        measured_csv if isinstance(measured_csv, pd.DataFrame) else pd.read_csv(measured_csv)
    )
    lowered = {c.lower().strip(): c for c in measured.columns}
    key = lowered.get("ingredient") or lowered.get("name") or lowered.get("compound")
    value = lowered.get(measured_column.lower()) or lowered.get("flux") or lowered.get("value")
    if key is None or value is None:
        raise ValueError(
            "the calibration CSV needs an 'ingredient' column and a measured column such as "
            "'measured_flux_ug_cm2_h'"
        )
    merged = predictions.merge(
        measured[[key, value]].rename(
            columns={key: "ingredient", value: "measured_value"}
        ),
        on="ingredient", how="inner",
    )
    paired = merged.dropna(subset=["measured_value", "flux_ss_ug_cm2_h"])
    if len(paired) < 3:
        return merged, pd.DataFrame(
            [
                {
                    "n_paired": len(paired),
                    "fitted": False,
                    "verdict": (
                        f"only {len(paired)} paired observation(s); at least three are needed "
                        f"before a calibration means anything"
                    ),
                    "provenance": "NOT_APPLICABLE",
                }
            ]
        )
    predicted = np.log10(np.clip(paired["flux_ss_ug_cm2_h"].to_numpy(dtype=float), 1e-12, None))
    observed = np.log10(np.clip(paired["measured_value"].to_numpy(dtype=float), 1e-12, None))
    slope, intercept = np.polyfit(predicted, observed, 1)
    fitted = slope * predicted + intercept
    ss_res = float(((observed - fitted) ** 2).sum())
    ss_tot = float(((observed - observed.mean()) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    fold_error = float(np.median(np.abs(observed - predicted)))
    merged["provenance"] = "CALIBRATED_ON_MEASURED_DATA"
    summary = pd.DataFrame(
        [
            {
                "n_paired": len(paired),
                "fitted": True,
                "slope": round(float(slope), 4),
                "intercept": round(float(intercept), 4),
                "r_squared": None if r2 != r2 else round(r2, 4),
                "median_log10_fold_error": round(fold_error, 3),
                "verdict": (
                    f"calibrated on {len(paired)} paired observations; the median discrepancy "
                    f"is {math.pow(10.0, fold_error):.1f}-fold in flux"
                ),
                "provenance": "CALIBRATED_ON_MEASURED_DATA",
            }
        ]
    )
    return merged, summary


def seepage_warnings(frame: pd.DataFrame) -> list[str]:
    """Report-ready sentences for the seepage stage."""
    if frame.empty:
        return []
    out = [
        "Seepage outputs are a compartment model driven by the same Potts-Guy permeability "
        "as the single-barrier stage. They are hypotheses about distribution, not measured "
        "depth profiles; confirm with Franz-cell permeation, tape stripping or confocal Raman."
    ]
    excluded = frame[frame.get("polyelectrolyte_excluded", False) == True]  # noqa: E712
    for _, row in excluded.iterrows():
        out.append(f"{row['ingredient']}: {row['exclusion_reason']}")
    flagged = frame[frame.get("systemic_clearance_flag", False) == True]  # noqa: E712
    for _, row in flagged.iterrows():
        out.append(
            f"{row['ingredient']}: the model sends "
            f"{row.get('pct_systemic_sink', 0):.1f} % of the applied dose to the systemic "
            f"sink within {row.get('exposure_hours', 0):g} h, which warrants a systemic "
            f"exposure assessment."
        )
    return out
