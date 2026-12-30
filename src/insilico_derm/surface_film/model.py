r"""Skin-surface film formation and conditioning for polyelectrolyte ingredients.

Why a separate stage
--------------------
Chitosan salicylate and chitosan lactate are declared in INCI as film formers, hair fixatives
and skin conditioners. None of those is a receptor-mediated effect, and nothing in a docking
pipeline measures them. Up to v0.1.0 the package had no stage that could speak about them at
all, so screening such an ingredient produced a receptor panel full of weak scores and no
account of what the material actually does on skin.

This module supplies that account, and is explicit about its status. Film behaviour is driven
by bulk properties of the chain - charge density, molecular weight distribution, solids
loading, formulation pH - not by any substructure. The outputs are therefore **ranked
hypothesis bands**, tagged ``PREDICTED_FILM_MODEL``, intended to order candidate formulations
and to be replaced by Corneometer and Tewameter readings as soon as those exist. They are not
TEWL measurements and must never be reported as such.

The physical reasoning
----------------------
*Charge density.* A chitosan chain carries one ionisable amine per deacetylated unit. The
fraction protonated follows Henderson-Hasselbalch on an amine pKa near 6.3-6.5, so at skin
surface pH (4.5-5.5) most units are cationic. Cationic charge density per unit mass is

.. math:: \sigma = \frac{\mathrm{DDA} \cdot f_{\mathrm{prot}}(\mathrm{pH})}{M_{\mathrm{unit}}}

with :math:`M_{\mathrm{unit}}` the mass-averaged repeat-unit mass of the copolymer.

*Adsorption.* The stratum corneum surface is net anionic at physiological and skin pH -
ceramide and fatty-acid carboxylates, keratin side chains - so adsorption of a polycation is
driven by electrostatic attraction, and increases with charge density. This is the same
mechanism behind cationic conditioning polymers on hair.

*Film continuity.* Continuity needs enough chain overlap, which rises with molecular weight
and with solids loading, and falls when the polydispersity index is large (a broad
distribution contains a large low-MW fraction that does not entangle).

*Counter-ion.* The counter-ion sets solubility and the pH of the final film, and a counter-ion
with its own activity, such as salicylate, is flagged as contributing an effect that is not
film formation and must be assessed separately.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from insilico_derm.logging_utils import get_logger

LOG = get_logger(__name__)

#: Mass of one deacetylated glucosamine repeat unit in the chain (Da).
GLUCOSAMINE_UNIT_DA: float = 161.16
#: Mass of one N-acetylated repeat unit in the chain (Da).
NACETYL_UNIT_DA: float = 203.19
#: Representative pKa of the chitosan C2 amine.
CHITOSAN_AMINE_PKA: float = 6.4
#: Chain overlap becomes appreciable above roughly this molecular weight (kDa).
ENTANGLEMENT_MW_KDA: float = 50.0

OcclusivityTier = Literal["none", "sparse", "discontinuous", "continuous", "occlusive"]

#: Counter-ions that carry pharmacological activity of their own.
ACTIVE_COUNTER_IONS: dict[str, str] = {
    "salicylate": (
        "salicylate is a keratolytic and anti-inflammatory beta-hydroxy acid in its own "
        "right; any biological effect of this ingredient beyond film formation is most "
        "likely attributable to the released counter-ion and must be assessed separately"
    ),
    "lactate": (
        "lactate is a natural-moisturising-factor component and a mild alpha-hydroxy acid; "
        "its hydration and desquamation effects are colligative and pH-driven, not "
        "receptor-mediated"
    ),
    "glycolate": (
        "glycolate is an alpha-hydroxy acid with its own desquamation activity at low pH"
    ),
    "glutamate": "glutamate is a humectant amino-acid counter-ion with no keratolytic action",
    "chloride": "chloride is inert; any activity comes from the polymer alone",
    "acetate": "acetate is essentially inert at cosmetic use levels",
}


@dataclass(slots=True)
class FilmFormulation:
    """The formulation inputs the film model needs.

    Every field is a formulation property rather than a molecular descriptor, because that is
    what governs film behaviour. Defaults describe a typical cosmetic chitosan salt grade.
    """

    name: str
    mn_kda: float = 100.0
    mw_kda: float = 200.0
    degree_of_deacetylation_pct: float = 85.0
    counter_ion: str = "lactate"
    formulation_ph: float = 5.0
    solids_wt_pct: float = 1.0
    uv_filter_present: bool = False
    uv_filter_name: str = ""
    cationic_surfactant_present: bool = False

    def __post_init__(self) -> None:
        if self.mn_kda <= 0 or self.mw_kda <= 0:
            raise ValueError(f"{self.name}: molecular weights must be positive")
        if self.mw_kda < self.mn_kda:
            raise ValueError(
                f"{self.name}: Mw ({self.mw_kda}) cannot be below Mn ({self.mn_kda}); the "
                f"weight average is always at least the number average"
            )
        if not 0.0 <= self.degree_of_deacetylation_pct <= 100.0:
            raise ValueError(
                f"{self.name}: degree of deacetylation must be a percentage between 0 and 100"
            )
        if not 0.0 < self.solids_wt_pct <= 100.0:
            raise ValueError(f"{self.name}: solids loading must be within (0, 100] wt%")
        if not 0.0 <= self.formulation_ph <= 14.0:
            raise ValueError(f"{self.name}: formulation pH must be between 0 and 14")

    @property
    def pdi(self) -> float:
        """Polydispersity index, Mw/Mn."""
        return self.mw_kda / self.mn_kda

    @property
    def mean_unit_mass_da(self) -> float:
        """Mass-weighted mean repeat-unit mass given the degree of deacetylation."""
        dda = self.degree_of_deacetylation_pct / 100.0
        return dda * GLUCOSAMINE_UNIT_DA + (1.0 - dda) * NACETYL_UNIT_DA


def protonated_fraction(ph: float, pka: float = CHITOSAN_AMINE_PKA) -> float:
    """Fraction of chain amines carrying a positive charge at ``ph``."""
    exponent = ph - pka
    if exponent > 30:
        return 0.0
    if exponent < -30:
        return 1.0
    return 1.0 / (1.0 + math.pow(10.0, exponent))


def charge_density_meq_per_g(formulation: FilmFormulation) -> float:
    """Cationic charge density in milliequivalents per gram of polymer.

    One charge per protonated, deacetylated unit, divided by the mean unit mass.
    """
    dda = formulation.degree_of_deacetylation_pct / 100.0
    fraction = protonated_fraction(formulation.formulation_ph)
    return 1000.0 * dda * fraction / formulation.mean_unit_mass_da


def adsorption_index(formulation: FilmFormulation) -> float:
    """Dimensionless 0-1 proxy for electrostatic adsorption onto stratum corneum.

    Scales with cationic charge density, saturating as the surface's own anionic sites are
    matched. The saturation constant is set so that a fully protonated, fully deacetylated
    chitosan (about 6.2 meq/g) sits near the top of the range.
    """
    sigma = charge_density_meq_per_g(formulation)
    half_saturation = 2.0  # meq/g
    return sigma / (sigma + half_saturation)


def continuity_index(formulation: FilmFormulation) -> float:
    """Dimensionless 0-1 proxy for how continuous the dried film is.

    Chain overlap rises with Mw and with solids loading and is degraded by a broad molecular
    weight distribution, whose low-MW tail does not entangle.
    """
    entanglement = formulation.mw_kda / (formulation.mw_kda + ENTANGLEMENT_MW_KDA)
    loading = min(1.0, math.log10(1.0 + formulation.solids_wt_pct) / math.log10(6.0))
    dispersity_penalty = 1.0 / (1.0 + 0.25 * max(0.0, formulation.pdi - 1.0))
    return entanglement * loading * dispersity_penalty


def occlusivity_tier(continuity: float) -> OcclusivityTier:
    """Band the continuity index into a tier a formulator can act on."""
    if continuity < 0.10:
        return "none"
    if continuity < 0.25:
        return "sparse"
    if continuity < 0.45:
        return "discontinuous"
    if continuity < 0.70:
        return "continuous"
    return "occlusive"


def tewl_hypothesis_band(continuity: float, adsorption: float) -> tuple[float, float, str]:
    """A *hypothesis band* for relative TEWL reduction, in per cent, with its wording.

    This is a rank-ordering device, not a prediction of an instrument reading. The band is
    deliberately wide and the accompanying sentence says what it is.
    """
    centre = 100.0 * (0.55 * continuity + 0.25 * adsorption)
    half_width = max(4.0, 0.45 * centre)
    low = max(0.0, centre - half_width)
    high = min(60.0, centre + half_width)
    wording = (
        f"a {low:.0f}-{high:.0f} % relative reduction in transepidermal water loss would be "
        f"consistent with this film's continuity and adsorption, ranked against the other "
        f"formulations in this run. This is a modelled band for prioritisation, not a "
        f"Tewameter reading; confirm by instrument on human volunteers."
    )
    return low, high, wording


@dataclass(slots=True)
class FilmProfile:
    """The film model's output for one formulation."""

    name: str
    charge_density_meq_g: float
    protonated_fraction: float
    adsorption_index: float
    continuity_index: float
    occlusivity: OcclusivityTier
    tewl_band_low_pct: float
    tewl_band_high_pct: float
    tewl_statement: str
    pdi: float
    flags: list[str] = field(default_factory=list)
    calibrated: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "formulation": self.name,
            "charge_density_meq_per_g": round(self.charge_density_meq_g, 3),
            "amine_protonated_fraction": round(self.protonated_fraction, 3),
            "sc_adsorption_index": round(self.adsorption_index, 3),
            "film_continuity_index": round(self.continuity_index, 3),
            "occlusivity_tier": self.occlusivity,
            "tewl_reduction_band_low_pct": round(self.tewl_band_low_pct, 1),
            "tewl_reduction_band_high_pct": round(self.tewl_band_high_pct, 1),
            "tewl_statement": self.tewl_statement,
            "polydispersity_index": round(self.pdi, 2),
            "formulation_flags": "; ".join(self.flags) or "none",
            "provenance": (
                "CALIBRATED_ON_MEASURED_DATA" if self.calibrated else "PREDICTED_FILM_MODEL"
            ),
        }


def _flags(formulation: FilmFormulation, charge_density: float) -> list[str]:
    """Co-formulation and risk flags that a formulator needs to see."""
    out: list[str] = []
    counter = formulation.counter_ion.strip().lower()
    note = ACTIVE_COUNTER_IONS.get(counter)
    if note:
        out.append(f"counter-ion: {note}")
    else:
        out.append(
            f"counter-ion '{formulation.counter_ion}' is not in the reference list; its own "
            f"activity has not been considered"
        )
    if formulation.formulation_ph > 6.5:
        out.append(
            f"at pH {formulation.formulation_ph:g} most chain amines are neutral and chitosan "
            f"salts lose water solubility; the film may not form from solution at all"
        )
    if charge_density > 4.0 and formulation.cationic_surfactant_present:
        out.append(
            "high cationic charge density together with a cationic surfactant: additive "
            "positive charge raises the risk of membrane interaction and stinging, and is not "
            "covered by substructure-based irritation alerts"
        )
    elif charge_density > 4.0:
        out.append(
            "high cationic charge density: polycation-driven membrane interaction is a known "
            "irritation mechanism that structural alerts cannot detect; confirm with OECD "
            "TG 439"
        )
    if formulation.uv_filter_present:
        out.append(
            f"UV filter {formulation.uv_filter_name or '(unnamed)'} is co-formulated: a "
            f"cationic film can alter filter deposition and photostability, so photoprotection "
            f"and phototoxicity must be re-assessed on the finished product"
        )
    if formulation.pdi > 3.0:
        out.append(
            f"polydispersity index {formulation.pdi:.1f} is broad; the low-MW fraction will "
            f"not entangle and batch-to-batch film behaviour is likely to vary"
        )
    return out


def film_profile(formulation: FilmFormulation) -> FilmProfile:
    """Run the film model for one formulation."""
    sigma = charge_density_meq_per_g(formulation)
    adsorption = adsorption_index(formulation)
    continuity = continuity_index(formulation)
    low, high, statement = tewl_hypothesis_band(continuity, adsorption)
    return FilmProfile(
        name=formulation.name,
        charge_density_meq_g=sigma,
        protonated_fraction=protonated_fraction(formulation.formulation_ph),
        adsorption_index=adsorption,
        continuity_index=continuity,
        occlusivity=occlusivity_tier(continuity),
        tewl_band_low_pct=low,
        tewl_band_high_pct=high,
        tewl_statement=statement,
        pdi=formulation.pdi,
        flags=_flags(formulation, sigma),
    )


def film_frame(formulations: Iterable[FilmFormulation]) -> pd.DataFrame:
    """The ``surface_film_scorecard`` table."""
    rows = [film_profile(f).as_dict() for f in formulations]
    return pd.DataFrame(rows)


def calibrate_film(
    predictions: pd.DataFrame,
    measured_csv: str | Path | pd.DataFrame,
    *,
    measured_column: str = "tewl_reduction_pct",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit the film model's continuity index against measured TEWL or Corneometer data.

    Expects a CSV with a ``formulation`` column and a measured column. Returns the merged
    frame and a one-row fit summary. With fewer than three paired observations no fit is
    attempted and the verdict says so, because a two-point "calibration" is a straight line
    through two points and nothing more.
    """
    measured = (
        measured_csv if isinstance(measured_csv, pd.DataFrame) else pd.read_csv(measured_csv)
    )
    lowered = {c.lower().strip(): c for c in measured.columns}
    key = lowered.get("formulation") or lowered.get("name") or lowered.get("ingredient")
    value = lowered.get(measured_column.lower()) or lowered.get("tewl") or lowered.get("value")
    if key is None or value is None:
        raise ValueError(
            "the calibration CSV needs a 'formulation' column and a measured column such as "
            "'tewl_reduction_pct'"
        )
    merged = predictions.merge(
        measured[[key, value]].rename(
            columns={key: "formulation", value: "measured_value"}
        ),
        on="formulation", how="inner",
    )
    paired = merged.dropna(subset=["measured_value", "film_continuity_index"])
    if len(paired) < 3:
        summary = pd.DataFrame(
            [
                {
                    "n_paired": len(paired),
                    "fitted": False,
                    "verdict": (
                        f"only {len(paired)} paired observation(s); at least three are needed "
                        f"before a calibration means anything. The model output remains "
                        f"PREDICTED_FILM_MODEL."
                    ),
                    "provenance": "NOT_APPLICABLE",
                }
            ]
        )
        return merged, summary

    import numpy as np

    x = paired["film_continuity_index"].to_numpy(dtype=float)
    y = paired["measured_value"].to_numpy(dtype=float)
    slope, intercept = np.polyfit(x, y, 1)
    predicted = slope * x + intercept
    ss_res = float(((y - predicted) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    merged.loc[paired.index, "calibrated_value"] = predicted
    merged["provenance"] = "CALIBRATED_ON_MEASURED_DATA"
    summary = pd.DataFrame(
        [
            {
                "n_paired": len(paired),
                "fitted": True,
                "slope": round(float(slope), 4),
                "intercept": round(float(intercept), 4),
                "r_squared": None if r2 != r2 else round(r2, 4),
                "verdict": (
                    f"calibrated on {len(paired)} paired observations; the continuity index "
                    f"explains {0.0 if r2 != r2 else r2 * 100:.0f} % of the variance in the "
                    f"measured response"
                ),
                "provenance": "CALIBRATED_ON_MEASURED_DATA",
            }
        ]
    )
    return merged, summary


def formulations_from_frame(frame: pd.DataFrame) -> list[FilmFormulation]:
    """Build formulations from a CSV table, filling defaults for absent columns."""
    out: list[FilmFormulation] = []
    lowered = {c.lower().strip(): c for c in frame.columns}

    def pick(row: pd.Series, *names: str, default: Any = None) -> Any:
        for name in names:
            column = lowered.get(name)
            if column is not None and pd.notna(row.get(column)):
                return row[column]
        return default

    for _, row in frame.iterrows():
        name = pick(row, "formulation", "name", "ingredient", default="formulation")
        out.append(
            FilmFormulation(
                name=str(name),
                mn_kda=float(pick(row, "mn_kda", "mn", default=100.0)),
                mw_kda=float(pick(row, "mw_kda", "mw", default=200.0)),
                degree_of_deacetylation_pct=float(
                    pick(row, "degree_of_deacetylation_pct", "dda_pct", "dda", default=85.0)
                ),
                counter_ion=str(pick(row, "counter_ion", "counterion", default="lactate")),
                formulation_ph=float(pick(row, "formulation_ph", "ph", default=5.0)),
                solids_wt_pct=float(pick(row, "solids_wt_pct", "solids", default=1.0)),
                uv_filter_present=bool(pick(row, "uv_filter_present", default=False)),
                uv_filter_name=str(pick(row, "uv_filter_name", default="") or ""),
                cationic_surfactant_present=bool(
                    pick(row, "cationic_surfactant_present", default=False)
                ),
            )
        )
    return out


def film_warnings(profiles: Sequence[FilmProfile]) -> list[str]:
    """Report-ready sentences for the film stage."""
    out = [
        "Film and conditioning outputs are ranked hypothesis bands derived from formulation "
        "properties, not measurements. They order candidate formulations against one another "
        "and must be confirmed by Corneometer, Tewameter and in-use testing before any claim.",
    ]
    for profile in profiles:
        for flag in profile.flags:
            if flag.startswith("high cationic charge density") or "stinging" in flag:
                out.append(f"{profile.name}: {flag}")
    return out
