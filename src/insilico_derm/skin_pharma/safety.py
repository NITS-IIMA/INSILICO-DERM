"""In silico skin irritation, sensitisation and phototoxicity screening.

Everything in this module is an **R&D triage proxy**, tagged ``IN_SILICO_ALERT`` or
``PREDICTED_PROXY``. It is not a regulatory determination and does not replace
OECD TG 404/439/431 (irritation & corrosion), TG 442C (DPRA), TG 442D/E (KeratinoSens,
h-CLAT), TG 432 (3T3 NRU phototoxicity), ICH S10, or human patch testing.

Three screens are implemented:

1. **Irritation / corrosion** - structural alerts (with pKa-style activation guards) plus
   physicochemical exclusion rules, tiered ``LOW_CONCERN`` /
   ``MODERATE_IRRITATION_ALERT`` / ``HIGH_CORROSION_ALERT``. The exact triggering SMARTS
   or threshold is recorded for every call.
2. **Sensitisation (AOP key events)** - molecular initiating event screening over the four
   DPRA mechanistic domains (Michael acceptor, SN2/SNAr, Schiff base, acyl transfer),
   pre-/pro-hapten alerts, and an LLNA EC3 potency band from domain reactivity,
   lipophilicity and an electrophilicity proxy.
3. **Phototoxicity** - UV/visible chromophore alerts, a conjugation-length rule, optional
   experimental molar extinction coefficients with the ICH S10 / OECD TG 432 cut-off
   (epsilon >= 1000 L mol^-1 cm^-1 over 290-700 nm), and an optional HOMO-LUMO heuristic.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
from rdkit import Chem

from insilico_derm.chem.alerts import (
    AlertHit,
    SmartsLibrary,
    conjugation_length,
    max_fused_aromatic_rings,
)
from insilico_derm.chem.descriptors import compute_descriptors
from insilico_derm.chem.io import Ligand
from insilico_derm.config import load_yaml
from insilico_derm.logging_utils import get_logger
from insilico_derm.skin_pharma.quantum import quantum_descriptors

LOG = get_logger(__name__)

IRRITATION_TIERS = ("LOW_CONCERN", "MODERATE_IRRITATION_ALERT", "HIGH_CORROSION_ALERT")
_TIER_RANK = {tier: i for i, tier in enumerate(IRRITATION_TIERS)}
ALERT_TAG = "IN_SILICO_ALERT"
PROXY_TAG = "PREDICTED_PROXY"


@dataclass(slots=True)
class SafetyAssessment:
    """Complete cosmetic safety scorecard for one ingredient."""

    ingredient: str
    irritation_tier: str
    irritation_triggers: list[str]
    dpra_domains: list[str]
    dpra_alerts: list[AlertHit]
    pre_pro_hapten: list[AlertHit]
    llna_band: str
    llna_score: float
    phototoxicity_alert: str
    phototoxicity_triggers: list[str]
    uv_epsilon: float | None
    uv_epsilon_wavelength_nm: float | None
    electrophilicity_index_ev: float
    homo_lumo_gap_ev: float
    quantum_provenance: str
    overall_flag: str
    provenance: str = ALERT_TAG
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "ingredient": self.ingredient,
            "irritation_tier": self.irritation_tier,
            "irritation_triggers": " | ".join(self.irritation_triggers) or "none",
            "dpra_alert_domains": ";".join(self.dpra_domains) or "none",
            "dpra_alert_ids": ";".join(h.alert_id for h in self.dpra_alerts) or "none",
            "dpra_mechanisms": " | ".join(
                dict.fromkeys(h.mechanism for h in self.dpra_alerts)
            ) or "none",
            "dpra_smarts_triggers": ";".join(
                dict.fromkeys(h.smarts for h in self.dpra_alerts)
            ) or "none",
            "pre_pro_hapten_flag": bool(self.pre_pro_hapten),
            "pre_pro_hapten_alerts": ";".join(h.alert_id for h in self.pre_pro_hapten) or "none",
            "llna_potency_proxy": self.llna_band,
            "llna_proxy_score": round(self.llna_score, 3),
            "phototoxicity_alert": self.phototoxicity_alert,
            "phototoxicity_triggers": " | ".join(self.phototoxicity_triggers) or "none",
            "uv_epsilon_l_mol_cm": self.uv_epsilon,
            "uv_epsilon_wavelength_nm": self.uv_epsilon_wavelength_nm,
            "electrophilicity_index_ev": round(self.electrophilicity_index_ev, 3),
            "homo_lumo_gap_ev": round(self.homo_lumo_gap_ev, 3),
            "quantum_provenance": self.quantum_provenance,
            "overall_safety_flag": self.overall_flag,
            "provenance": self.provenance,
            "safety_notes": " | ".join(self.notes) or "none",
        }


class SafetyKnowledgeBase:
    """Compiled safety alert libraries loaded from ``configs/safety_alerts.yaml``."""

    def __init__(self, data: Mapping[str, Any]) -> None:
        self.raw = dict(data)
        irritation = data.get("irritation", {}) or {}
        self.irritation_library = SmartsLibrary(
            {"irritation": irritation.get("structural_alerts", []) or []}
        )
        self.irritation_rules: dict[str, Any] = irritation.get("physicochemical_rules", {}) or {}

        sens = data.get("sensitisation", {}) or {}
        domains = sens.get("dpra_domains", {}) or {}
        self.dpra_library = SmartsLibrary(
            {name: (block.get("alerts") or []) for name, block in domains.items()}
        )
        self.dpra_descriptions = {
            name: block.get("description", "") for name, block in domains.items()
        }
        pre_pro = sens.get("pre_pro_hapten_alerts", {}) or {}
        self.pre_pro_library = SmartsLibrary({"pre_pro_hapten": pre_pro.get("alerts") or []})
        self.llna = sens.get("llna_potency_proxy", {}) or {}

        photo = data.get("phototoxicity", {}) or {}
        self.photo_library = SmartsLibrary(
            {"phototoxicity": photo.get("chromophore_alerts") or []}
        )
        self.photo_conjugation: dict[str, Any] = photo.get("conjugation_rules", {}) or {}
        self.photo_uv: dict[str, Any] = photo.get("uv_epsilon", {}) or {}
        self.photo_gap: dict[str, Any] = photo.get("homo_lumo_gap", {}) or {}

    @classmethod
    def from_yaml(cls, path: str | Path) -> SafetyKnowledgeBase:
        return cls(load_yaml(path))

    def summary(self) -> dict[str, int]:
        return {
            "irritation_alerts": self.irritation_library.size(),
            "dpra_alerts": self.dpra_library.size(),
            "pre_pro_hapten_alerts": self.pre_pro_library.size(),
            "phototoxicity_alerts": self.photo_library.size(),
        }


def _guard_satisfied(
    guard: Mapping[str, Any], mol: Chem.Mol, desc: Mapping[str, Any]
) -> bool:
    """Evaluate an alert's activation guard.

    A guard can require an activating substructure (``activating_smarts``) and/or
    physicochemical bounds (``mw_max``, ``max_aromatic_rings``, ``clogp_min``). All stated
    conditions must hold for the alert to escalate; an empty guard never activates, so a
    misspelt ``requires:`` key suppresses the alert rather than firing it blindly.
    """
    if not guard:
        return False
    activating = guard.get("activating_smarts") or []
    if activating:
        matched = any(
            (patt := Chem.MolFromSmarts(str(smarts))) is not None
            and mol.HasSubstructMatch(patt)
            for smarts in activating
        )
        if not matched:
            return False
    if "mw_max" in guard and float(desc["mw"]) > float(guard["mw_max"]):
        return False
    if "max_aromatic_rings" in guard and int(desc["aromatic_rings"]) > int(
        guard["max_aromatic_rings"]
    ):
        return False
    return not ("clogp_min" in guard and float(desc["clogp"]) < float(guard["clogp_min"]))


def _escalate(current: str, candidate: str) -> str:
    return candidate if _TIER_RANK.get(candidate, 0) > _TIER_RANK.get(current, 0) else current


def _screen_irritation(
    mol: Chem.Mol, desc: dict[str, Any], kb: SafetyKnowledgeBase, metadata: Mapping[str, Any]
) -> tuple[str, list[str]]:
    tier = "LOW_CONCERN"
    triggers: list[str] = []
    guard_rules = kb.irritation_rules

    for hit in kb.irritation_library.screen(mol):
        requirement = None
        for entry, _ in kb.irritation_library._compiled["irritation"]:
            if entry.get("id") == hit.alert_id:
                requirement = entry.get("requires")
                break
        if requirement and not _guard_satisfied(
            guard_rules.get(requirement, {}), mol, desc
        ):
            continue
        candidate = hit.tier or "MODERATE_IRRITATION_ALERT"
        tier = _escalate(tier, candidate)
        triggers.append(f"{hit.alert_id} [SMARTS {hit.smarts}]: {hit.mechanism}")

    rule = guard_rules.get("membrane_disruption_surrogate", {})
    if rule and desc["clogp"] >= rule.get("clogp_min", 99) and desc["mw"] <= rule.get("mw_max", 0):
        tier = _escalate(tier, rule.get("tier", "MODERATE_IRRITATION_ALERT"))
        triggers.append(
            f"membrane_disruption_surrogate [cLogP {desc['clogp']:.2f} >= "
            f"{rule['clogp_min']} and MW {desc['mw']:.1f} <= {rule['mw_max']}]"
        )
    rule = guard_rules.get("high_lipophilicity", {})
    if rule and desc["clogp"] >= rule.get("clogp_min", 99):
        tier = _escalate(tier, rule.get("tier", "MODERATE_IRRITATION_ALERT"))
        triggers.append(
            f"high_lipophilicity [cLogP {desc['clogp']:.2f} >= {rule['clogp_min']}]"
        )
    rule = guard_rules.get("low_mw_penetrant", {})
    if rule and desc["mw"] <= rule.get("mw_max", 0):
        tier = _escalate(tier, rule.get("tier", "MODERATE_IRRITATION_ALERT"))
        triggers.append(f"low_mw_penetrant [MW {desc['mw']:.1f} <= {rule['mw_max']}]")
    rule = guard_rules.get("volatility_flag", {})
    boiling = metadata.get("boiling_point_c", metadata.get("meta_boiling_point_c"))
    if rule and boiling not in (None, ""):
        try:
            bp = float(boiling)
        except (TypeError, ValueError):
            bp = float("inf")
        if bp <= rule.get("boiling_point_max_c", -999):
            tier = _escalate(tier, rule.get("tier", "MODERATE_IRRITATION_ALERT"))
            triggers.append(
                f"volatility_flag [boiling point {bp:.0f} C <= {rule['boiling_point_max_c']} C]"
            )
    return tier, triggers


def _llna_band(
    domains: Iterable[str], clogp: float, omega_ev: float, kb: SafetyKnowledgeBase,
    pre_pro: bool,
) -> tuple[str, float]:
    """Combine mechanistic domain weight, lipophilicity and electrophilicity into an EC3 band."""
    weights = kb.llna.get("domain_weights", {}) or {}
    domain_list = list(domains)
    if pre_pro:
        domain_list = [*domain_list, "pre_pro_hapten"]
    if not domain_list:
        return str((kb.llna.get("bands") or [{}])[0].get("label", "Non-Sensitizer (Predicted)")), 0.0
    reactivity = max(float(weights.get(d, 0.4)) for d in domain_list)
    # Bioavailability term peaks near the optimum logP for skin penetration.
    optimum = float(kb.llna.get("clogp_optimum", 3.0))
    clogp_weight = float(kb.llna.get("clogp_weight", 0.25))
    bioavailability = max(0.0, 1.0 - abs(clogp - optimum) / 4.0)
    # Electrophilicity term: omega ~1 eV is unreactive, ~3 eV strongly electrophilic.
    omega_weight = float(kb.llna.get("electrophilicity_weight", 0.20))
    electrophilicity = max(0.0, min(1.0, (omega_ev - 0.8) / 2.6))
    score = (
        reactivity
        * (1.0 + clogp_weight * (bioavailability - 0.5) * 2.0)
        * (1.0 + omega_weight * (electrophilicity - 0.5) * 2.0)
    )
    # Multiple independent domains raise potency.
    if len(set(domain_list)) > 1:
        score *= 1.0 + 0.12 * (len(set(domain_list)) - 1)
    for band in kb.llna.get("bands", []) or []:
        if score <= float(band.get("max_score", 1e9)):
            return str(band.get("label", "unknown")), score
    return "Strong-Extreme (EC3 proxy <1%)", score


def _screen_phototoxicity(
    mol: Chem.Mol, kb: SafetyKnowledgeBase, *, uv_epsilon: float | None,
    uv_wavelength: float | None, epsilon_cutoff: float, gap_ev: float | None,
) -> tuple[str, list[str]]:
    triggers: list[str] = []
    level = "LOW_CONCERN"

    for hit in kb.photo_library.screen(mol):
        level = "HIGH"
        triggers.append(f"{hit.alert_id} [SMARTS {hit.smarts}]: {hit.mechanism}")

    rules = kb.photo_conjugation
    n_conj = conjugation_length(mol)
    min_conj = int(rules.get("min_conjugated_bonds", 8))
    if n_conj >= min_conj:
        level = "HIGH" if level == "HIGH" else str(rules.get("tier", "MODERATE"))
        triggers.append(
            f"extended_conjugation [{n_conj} conjugated bonds >= {min_conj}]: "
            "absorption expected in the UVA/visible window"
        )
    fused = max_fused_aromatic_rings(mol)
    min_fused = int(rules.get("min_aromatic_rings_fused", 3))
    if fused >= min_fused:
        level = "HIGH" if level == "HIGH" else "MODERATE"
        triggers.append(
            f"polycyclic_aromatic [{fused} fused aromatic rings >= {min_fused}]"
        )

    if uv_epsilon is not None:
        window = kb.photo_uv.get("wavelength_window_nm", [290, 700])
        in_window = (
            uv_wavelength is None
            or float(window[0]) <= float(uv_wavelength) <= float(window[1])
        )
        if uv_epsilon >= epsilon_cutoff and in_window:
            level = "HIGH"
            triggers.append(
                f"measured_uv_epsilon [{uv_epsilon:.0f} >= {epsilon_cutoff:.0f} "
                f"L mol^-1 cm^-1 at {uv_wavelength or '290-700'} nm]: exceeds the "
                "ICH S10 / OECD TG 432 triage threshold"
            )
        elif uv_epsilon < epsilon_cutoff and in_window and not triggers:
            level = "LOW_CONCERN"
            triggers.append(
                f"measured_uv_epsilon [{uv_epsilon:.0f} < {epsilon_cutoff:.0f}]: below the "
                "regulatory triage threshold - phototoxicity testing may be waived"
            )

    if gap_ev is not None and kb.photo_gap:
        gap_max = float(kb.photo_gap.get("gap_ev_max", 4.3))
        if gap_ev <= gap_max:
            level = "HIGH" if level == "HIGH" else str(kb.photo_gap.get("tier", "MODERATE"))
            triggers.append(
                f"narrow_homo_lumo_gap [{gap_ev:.2f} eV <= {gap_max} eV]: potential "
                "photoreactive species"
            )
    return level, triggers


def screen_safety(
    mol: Chem.Mol,
    kb: SafetyKnowledgeBase,
    *,
    name: str = "ingredient",
    uv_epsilon: float | None = None,
    uv_wavelength_nm: float | None = None,
    uv_epsilon_cutoff: float = 1000.0,
    enable_quantum: bool = False,
    metadata: Mapping[str, Any] | None = None,
) -> SafetyAssessment:
    """Run all three safety screens on one ingredient."""
    metadata = metadata or {}
    desc = compute_descriptors(mol)
    quantum = quantum_descriptors(mol, name=name, enable_external=enable_quantum)
    omega = float(quantum.get("electrophilicity_index_ev", 0.0))
    gap = float(quantum.get("homo_lumo_gap_ev", 0.0))

    irritation_tier, irritation_triggers = _screen_irritation(mol, desc, kb, metadata)
    dpra_hits = kb.dpra_library.screen(mol)
    pre_pro_hits = kb.pre_pro_library.screen(mol)
    domains = sorted({hit.domain for hit in dpra_hits})
    llna_band, llna_score = _llna_band(
        domains, desc["clogp"], omega, kb, bool(pre_pro_hits)
    )
    # The HOMO-LUMO rule only fires on genuine semi-empirical/QM energies; the RDKit proxy
    # gap is not precise enough to justify a hazard flag.
    real_quantum = str(quantum.get("quantum_provenance", "")) in ("SEMIEMPIRICAL_XTB", "QM_PSI4")
    photo_level, photo_triggers = _screen_phototoxicity(
        mol, kb, uv_epsilon=uv_epsilon, uv_wavelength=uv_wavelength_nm,
        epsilon_cutoff=uv_epsilon_cutoff,
        gap_ev=gap if real_quantum else None,
    )

    severity = 0
    severity += _TIER_RANK.get(irritation_tier, 0)
    severity += 2 if "Strong-Extreme" in llna_band else 1 if "Weak-Moderate" in llna_band else 0
    severity += 2 if photo_level == "HIGH" else 1 if photo_level == "MODERATE" else 0
    overall = "RED" if severity >= 4 else "AMBER" if severity >= 1 else "GREEN"

    notes = [
        "Screening proxy only: confirm with OECD TG 439 (irritation), TG 442C/D/E "
        "(sensitisation) and TG 432 (3T3 NRU phototoxicity) before any safety claim."
    ]
    if enable_quantum and quantum["quantum_provenance"].endswith("UNAVAILABLE"):
        notes.append("xtb/psi4 requested but unavailable - electronic terms are proxies.")
    if uv_epsilon is None:
        notes.append("No experimental UV-Vis epsilon supplied; chromophore rules only.")

    return SafetyAssessment(
        ingredient=name,
        irritation_tier=irritation_tier,
        irritation_triggers=irritation_triggers,
        dpra_domains=domains,
        dpra_alerts=dpra_hits,
        pre_pro_hapten=pre_pro_hits,
        llna_band=llna_band,
        llna_score=llna_score,
        phototoxicity_alert=photo_level,
        phototoxicity_triggers=photo_triggers,
        uv_epsilon=uv_epsilon,
        uv_epsilon_wavelength_nm=uv_wavelength_nm,
        electrophilicity_index_ev=omega,
        homo_lumo_gap_ev=gap,
        quantum_provenance=str(quantum["quantum_provenance"]),
        overall_flag=overall,
        notes=notes,
    )


def load_uv_epsilon_table(path: str | Path) -> dict[str, tuple[float, float | None]]:
    """Load experimental molar extinction coefficients.

    Expected columns: ``ingredient``, ``epsilon`` (L mol^-1 cm^-1) and optionally
    ``wavelength_nm``. When several wavelengths are given per ingredient, the maximum
    epsilon inside the 290-700 nm window is used, which is the regulatory convention.
    """
    path = Path(path)
    sep = "\t" if path.suffix.lower() in (".tsv", ".tab") else ","
    frame = pd.read_csv(path, sep=sep)
    frame.columns = [c.strip().lower() for c in frame.columns]
    if "ingredient" not in frame.columns or "epsilon" not in frame.columns:
        raise ValueError(f"{path} must have 'ingredient' and 'epsilon' columns")
    frame["epsilon"] = pd.to_numeric(frame["epsilon"], errors="coerce")
    if "wavelength_nm" in frame.columns:
        frame["wavelength_nm"] = pd.to_numeric(frame["wavelength_nm"], errors="coerce")
        frame = frame[(frame["wavelength_nm"].isna())
                      | ((frame["wavelength_nm"] >= 290) & (frame["wavelength_nm"] <= 700))]
    frame = frame.dropna(subset=["epsilon"])
    out: dict[str, tuple[float, float | None]] = {}
    for ingredient, block in frame.groupby("ingredient"):
        row = block.loc[block["epsilon"].idxmax()]
        wavelength = row.get("wavelength_nm")
        out[str(ingredient)] = (
            float(row["epsilon"]),
            float(wavelength) if pd.notna(wavelength) else None,
        )
    LOG.info("loaded UV epsilon for %d ingredient(s) from %s", len(out), path)
    return out


def safety_frame(
    ligands: Iterable[Ligand],
    kb: SafetyKnowledgeBase,
    *,
    uv_epsilon: Mapping[str, tuple[float, float | None]] | str | Path | None = None,
    uv_epsilon_cutoff: float = 1000.0,
    enable_quantum: bool = False,
) -> pd.DataFrame:
    """Cosmetic safety scorecard for a set of ingredients."""
    if isinstance(uv_epsilon, (str, Path)):
        uv_epsilon = load_uv_epsilon_table(uv_epsilon)
    uv_map: Mapping[str, tuple[float, float | None]] = uv_epsilon or {}
    rows: list[dict[str, Any]] = []
    for lig in ligands:
        epsilon, wavelength = uv_map.get(lig.name, (None, None))
        rows.append(
            screen_safety(
                lig.mol,
                kb,
                name=lig.name,
                uv_epsilon=epsilon,
                uv_wavelength_nm=wavelength,
                uv_epsilon_cutoff=uv_epsilon_cutoff,
                enable_quantum=enable_quantum,
                metadata=lig.metadata,
            ).as_dict()
        )
    return pd.DataFrame(rows)
