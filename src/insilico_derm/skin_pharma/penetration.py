r"""Epidermal and dermal penetration modelling.

Implemented relationships, with their sources:

* **Potts-Guy (1992)** permeability coefficient through human stratum corneum:

  .. math:: \log K_p\,[\mathrm{cm/h}] = -2.7 + 0.71\,\log P - 0.0061\,MW

* **Steady-state flux** from Fick's first law: :math:`J_{ss} = K_p \cdot C_v`, with
  :math:`C_v` the applied (vehicle) concentration. Units here are
  :math:`\mu g\,cm^{-2}h^{-1}` when :math:`C_v` is given in :math:`\mu g/mL`.

* **Lag time** from the diffusional path:
  :math:`t_{lag} = h^2 / (6 D)`, with :math:`h = 20\,\mu m` (stratum corneum thickness)
  and :math:`D` recovered from :math:`K_p = D K_m / h`, where the SC/water partition
  coefficient is estimated as :math:`\log K_m = 0.74 \log P` (Cleek & Bunge).

* **500 Dalton rule** (Bos & Meinardi, 2000): molecules above ~500 Da do not meaningfully
  cross intact stratum corneum without an enhancer or a delivery system.

The compartment assignment combines MW, logD at the relevant pH, TPSA, H-bonding and
flexibility. It is a transparent decision rule, tagged ``PREDICTED_MODEL`` - not a
measured depth profile. Validate against Franz-cell or tape-stripping data.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import pandas as pd
from rdkit import Chem

from insilico_derm.chem.descriptors import compute_descriptors
from insilico_derm.chem.io import Ligand

SC_THICKNESS_CM = 20e-4        # 20 um stratum corneum
VIABLE_EPIDERMIS_CM = 100e-4   # 100 um
PAPILLARY_DERMIS_CM = 300e-4   # ~0.3 mm
RETICULAR_DERMIS_CM = 2000e-4  # ~2 mm

SKIN_COMPARTMENTS: tuple[str, ...] = (
    "Surface/Occlusive",
    "Stratum Corneum",
    "Viable Epidermis",
    "Papillary/Reticular Dermis",
)

COMPARTMENT_CELLS: dict[str, tuple[str, ...]] = {
    "Surface/Occlusive": ("corneocyte_surface",),
    "Stratum Corneum": ("corneocyte", "intercellular_lipid_matrix"),
    "Viable Epidermis": ("keratinocyte", "melanocyte", "langerhans_cell"),
    "Papillary/Reticular Dermis": ("fibroblast", "endothelial_cell", "macrophage"),
}


@dataclass(slots=True)
class PenetrationProfile:
    """Theoretical penetration parameters for one ingredient."""

    ingredient: str
    mw: float
    clogp: float
    logd_surface: float
    logd_viable: float
    tpsa: float
    hbd: int
    hba: int
    rotatable_bonds: int
    molar_refractivity: float
    log_kp_cm_h: float
    kp_cm_h: float
    flux_ss_ug_cm2_h: float
    lag_time_h: float
    sc_water_partition_log: float
    primary_compartment: str
    distribution_percent: dict[str, float]
    over_500_da: bool
    enhancer_required: bool
    flags: list[str]
    provenance: str = "PREDICTED_MODEL"

    def as_dict(self) -> dict[str, Any]:
        row: dict[str, Any] = {
            "ingredient": self.ingredient,
            "mw_da": round(self.mw, 2),
            "clogp": round(self.clogp, 3),
            "logd_ph5_5": round(self.logd_surface, 3),
            "logd_ph7_4": round(self.logd_viable, 3),
            "tpsa_a2": round(self.tpsa, 2),
            "hbd": self.hbd,
            "hba": self.hba,
            "rotatable_bonds": self.rotatable_bonds,
            "molar_refractivity": round(self.molar_refractivity, 2),
            "log_kp_cm_h": round(self.log_kp_cm_h, 3),
            "kp_cm_h": f"{self.kp_cm_h:.3e}",
            "flux_ss_ug_cm2_h": f"{self.flux_ss_ug_cm2_h:.3e}",
            "lag_time_h": round(self.lag_time_h, 2),
            "log_sc_water_partition": round(self.sc_water_partition_log, 3),
            "primary_skin_layer": self.primary_compartment,
            "target_cell_types": ";".join(COMPARTMENT_CELLS[self.primary_compartment]),
            "over_500_da": self.over_500_da,
            "enhancer_or_encapsulation_required": self.enhancer_required,
            "penetration_flags": ";".join(self.flags) or "none",
            "provenance": self.provenance,
        }
        for compartment in SKIN_COMPARTMENTS:
            key = compartment.lower().replace("/", "_").replace(" ", "_")
            row[f"pct_{key}"] = round(self.distribution_percent[compartment], 1)
        return row


def potts_guy_log_kp(mw: float, clogp: float) -> float:
    """Potts-Guy stratum-corneum permeability coefficient, log10(Kp / cm h^-1)."""
    return -2.7 + 0.71 * clogp - 0.0061 * mw


def steady_state_flux(kp_cm_h: float, applied_conc_ug_ml: float) -> float:
    """J_ss (ug cm^-2 h^-1) = Kp (cm/h) x C_vehicle (ug/mL == ug/cm^3)."""
    return kp_cm_h * applied_conc_ug_ml


def lag_time_hours(kp_cm_h: float, clogp: float, thickness_cm: float = SC_THICKNESS_CM) -> float:
    """Diffusional lag time t_lag = h^2 / (6 D), with D from Kp and log Km = 0.74 logP."""
    log_km = 0.74 * clogp
    km = 10.0**log_km
    if km <= 0 or kp_cm_h <= 0:
        return float("inf")
    diffusivity = kp_cm_h * thickness_cm / km       # cm^2 / h
    if diffusivity <= 0:
        return float("inf")
    return float(thickness_cm**2 / (6.0 * diffusivity))


def _distribution(mw: float, logd_sc: float, logd_viable: float, tpsa: float,
                  hbd: int, rotors: int) -> dict[str, float]:
    """Soft, mass-conserving allocation of an applied dose across skin compartments.

    Each compartment is given an affinity score from the properties that govern that step
    (lipid partitioning into the SC, aqueous partitioning out of it into viable tissue,
    size-limited diffusion into dermis), then scores are normalised to 100%.
    """
    size_penalty = 1.0 / (1.0 + math.exp((mw - 500.0) / 60.0))       # 500 Da sigmoid
    polarity_penalty = 1.0 / (1.0 + math.exp((tpsa - 120.0) / 20.0))
    flexibility_penalty = 1.0 / (1.0 + math.exp((rotors - 10) / 2.5))

    # Surface retention: very large, very polar, or extremely lipophilic/occlusive actives.
    surface = (
        2.5 * (1.0 - size_penalty)
        + 1.2 * max(0.0, logd_sc - 5.0) / 2.0
        + 1.0 * (1.0 - polarity_penalty)
        + 0.5 * (1.0 - flexibility_penalty)
    )
    # Stratum corneum reservoir: favoured by lipophilicity at skin-surface pH.
    sc = 1.0 + 0.55 * max(0.0, min(logd_sc, 6.0)) + 0.6 * size_penalty
    # Viable epidermis: needs both SC partitioning and aqueous release (moderate logD).
    viable = (
        size_penalty
        * polarity_penalty
        * (1.6 - 0.18 * abs(logd_viable - 2.2))
        * (1.0 + 0.1 * flexibility_penalty)
    )
    # Dermis: additionally size- and H-bond-limited.
    dermis = (
        size_penalty**1.6
        * polarity_penalty
        * (1.25 - 0.16 * abs(logd_viable - 1.8))
        * (1.0 / (1.0 + 0.12 * hbd))
    )
    raw = {
        "Surface/Occlusive": max(0.05, surface),
        "Stratum Corneum": max(0.05, sc),
        "Viable Epidermis": max(0.01, viable),
        "Papillary/Reticular Dermis": max(0.005, dermis),
    }
    total = sum(raw.values())
    return {k: 100.0 * v / total for k, v in raw.items()}


def penetration_profile(
    mol: Chem.Mol,
    *,
    name: str = "ingredient",
    surface_ph: float = 5.5,
    viable_ph: float = 7.4,
    applied_concentration_uM: float = 50.0,
) -> PenetrationProfile:
    """Compute the full theoretical penetration profile for one ingredient."""
    d = compute_descriptors(mol, ph_values=(surface_ph, viable_ph))
    logd_sc = float(d[f"logd_ph{surface_ph:g}".replace(".", "_")])
    logd_viable = float(d[f"logd_ph{viable_ph:g}".replace(".", "_")])
    mw = float(d["mw"])
    clogp = float(d["clogp"])

    log_kp = potts_guy_log_kp(mw, clogp)
    kp = 10.0**log_kp
    conc_ug_ml = applied_concentration_uM * 1e-6 * mw * 1e3   # uM -> ug/mL
    flux = steady_state_flux(kp, conc_ug_ml)
    lag = lag_time_hours(kp, clogp)

    dist = _distribution(mw, logd_sc, logd_viable, d["tpsa"], int(d["hbd"]),
                         int(d["rotatable_bonds"]))
    primary = max(dist, key=lambda k: dist[k])

    flags: list[str] = []
    over_500 = mw > 500.0
    if over_500:
        flags.append(
            "MW>500 Da (Bos & Meinardi 500 Dalton rule): intact-barrier penetration unlikely "
            "without a chemical enhancer, encapsulation (liposome/niosome), microneedling "
            "or fragmentation (e.g. low-MW hyaluronic acid)"
        )
    if mw > 1000.0:
        flags.append("MW>1000 Da: surface/film-forming behaviour expected (e.g. HA, polymers)")
    if clogp > 5.0:
        flags.append("cLogP>5: stratum corneum reservoir, slow release into viable layers")
    if clogp < 0.0:
        flags.append("cLogP<0: hydrophilic, poor SC lipid partitioning")
    if d["tpsa"] > 120.0:
        flags.append("TPSA>120 A^2: polar surface limits transcellular diffusion")
    if d["hbd"] > 5:
        flags.append("HBD>5: desolvation penalty at the SC lipid interface")
    if d["rotatable_bonds"] > 10:
        flags.append("Rotatable bonds>10: high flexibility lowers effective diffusivity")
    if abs(logd_sc - logd_viable) > 1.0:
        flags.append(
            f"Ionisation shifts logD by {abs(logd_sc - logd_viable):.2f} between pH "
            f"{surface_ph:g} and {viable_ph:g} - penetration is pH-of-formulation dependent"
        )

    return PenetrationProfile(
        ingredient=name,
        mw=mw,
        clogp=clogp,
        logd_surface=logd_sc,
        logd_viable=logd_viable,
        tpsa=float(d["tpsa"]),
        hbd=int(d["hbd"]),
        hba=int(d["hba"]),
        rotatable_bonds=int(d["rotatable_bonds"]),
        molar_refractivity=float(d["molar_refractivity"]),
        log_kp_cm_h=log_kp,
        kp_cm_h=kp,
        flux_ss_ug_cm2_h=flux,
        lag_time_h=lag,
        sc_water_partition_log=0.74 * clogp,
        primary_compartment=primary,
        distribution_percent=dist,
        over_500_da=over_500,
        enhancer_required=over_500 or clogp < -1.0 or d["tpsa"] > 140.0,
        flags=flags,
    )


def penetration_frame(
    ligands: Iterable[Ligand],
    *,
    surface_ph: float = 5.5,
    viable_ph: float = 7.4,
    applied_concentration_uM: float = 50.0,
) -> pd.DataFrame:
    """Penetration table for a set of cosmetic actives."""
    return pd.DataFrame(
        [
            penetration_profile(
                lig.mol,
                name=lig.name,
                surface_ph=surface_ph,
                viable_ph=viable_ph,
                applied_concentration_uM=applied_concentration_uM,
            ).as_dict()
            for lig in ligands
        ]
    )
