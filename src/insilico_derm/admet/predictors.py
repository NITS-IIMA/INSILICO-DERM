"""Local, fully offline ADME/T estimation from molecular descriptors.

Every endpoint here is a published rule-of-thumb or a descriptor model with an explicit
threshold - not a trained black box. Each returned value carries a ``*_basis`` entry naming
the rule so the report can state exactly why a compound was flagged. Rules implemented:

  Absorption    : Lipinski Ro5, Veber (TPSA <= 140, rotors <= 10), Egan egg, caco-2 proxy.
  Distribution  : BBB (Clark TPSA/cLogP rules), plasma-protein-binding proxy (cLogP, acids),
                  volume-of-distribution class.
  Metabolism    : CYP inhibition liability proxies from aromatic count/lipophilicity, plus
                  structural alerts for common metabolic soft spots.
  Excretion     : renal-clearance class from MW, charge and polarity.
  Toxicity      : Ames/mutagenicity structural alerts, carcinogenicity alerts, hERG proxy,
                  hepatotoxicity alerts, GHS acute-oral-toxicity class estimate.

Benchmark-grade predictions need a dedicated service (ADMETlab 3.0, pkCSM, ProTox-3.0,
Derek Nexus). Use :mod:`insilico_derm.admet.importers` to merge those exports; the
reporting layer keeps their provenance separate from these local rules.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import pandas as pd
from rdkit import Chem

from insilico_derm.chem.descriptors import compute_descriptors
from insilico_derm.chem.io import Ligand

# --- structural alert libraries (SMARTS, mechanism) ------------------------------------
AMES_ALERTS: tuple[tuple[str, str, str], ...] = (
    ("AMES_AROMATIC_NITRO", "[$([NX3](=O)=O),$([NX3+](=O)[O-])][c]",
     "Aromatic nitro - nitroreduction to mutagenic nitrenium/hydroxylamine"),
    ("AMES_AROMATIC_AMINE", "[NX3;H2,H1][c]",
     "Primary/secondary aromatic amine - N-hydroxylation to nitrenium ion"),
    ("AMES_AZO", "[c][NX2]=[NX2][c]", "Aromatic azo - reduction to mutagenic amines"),
    ("AMES_EPOXIDE", "C1OC1", "Epoxide - direct-acting DNA alkylator"),
    ("AMES_AZIRIDINE", "C1NC1", "Aziridine - direct-acting DNA alkylator"),
    ("AMES_NITROSAMINE", "[NX3][NX2]=O", "N-nitrosamine - cohort-of-concern mutagen"),
    ("AMES_ALKYL_HALIDE", "[CX4;H2,H3][Cl,Br,I]", "Alkyl halide - SN2 DNA alkylation"),
    ("AMES_HYDRAZINE", "[NX3][NX3]", "Hydrazine - radical/alkylating mutagen"),
    ("AMES_POLYCYCLIC", "c1ccc2cc3ccccc3cc2c1", "Polycyclic aromatic - diol-epoxide pathway"),
    # Both alkene carbons and the carbonyl carbon must be free of O/N substituents. A bare
    # "C=C-C=O" fires on every push-pull enol and conjugated acid in a cosmetic library:
    # ascorbic acid and its 3-O-ethyl ether (2,3-enediols, electron-rich and not electrophilic
    # at all) and ferulic acid (a cinnamate; the carboxyl makes it a far weaker acceptor than a
    # ketone and it is not an Ames mutagen). The guards keep genuine enones, enals and quinones
    # - acrolein, MVK, cinnamaldehyde, benzoquinone, chalcones, withanolides. Acrylate esters
    # drop out too, which is right here: they are skin sensitisers, caught by the DPRA domains
    # in safety.py, rather than bacterial mutagens.
    (
        "AMES_MICHAEL",
        "[CX3;!$([CX3][O,N])]=[CX3;!$([CX3][O,N])][CX3;!$([CX3][O,N])]=[OX1]",
        "Michael acceptor (enone/enal/quinone) - DNA/protein adduction",
    ),
)
CARCINOGEN_ALERTS: tuple[tuple[str, str, str], ...] = (
    ("CARC_NITROSAMINE", "[NX3][NX2]=O", "N-nitrosamine - IARC cohort of concern"),
    ("CARC_AROMATIC_AMINE", "[NX3;H2][c]1[c][c][c][c][c]1", "Aniline - bladder carcinogen class"),
    ("CARC_HYDRAZINE", "[NX3][NX3]", "Hydrazine derivative"),
    ("CARC_SAFROLE", "C=CCc1ccc2OCOc2c1", "Alkenylbenzene (safrole-type) - hepatocarcinogen"),
    ("CARC_QUINONE", "O=C1C=CC(=O)C=C1", "Quinone - redox cycling and adduction"),
    ("CARC_FURAN", "c1ccoc1", "Furan - oxidative ring opening to reactive enedial"),
    ("CARC_HALO_ALKENE", "[CX3]=[CX3][Cl,Br]", "Haloalkene - reactive epoxide metabolite"),
)
HERG_ALERTS: tuple[tuple[str, str, str], ...] = (
    ("HERG_BASIC_AMINE_LIPO", "[NX3;H0,H1;!$(NC=O)]([CX4])([CX4])",
     "Tertiary basic amine - canonical hERG pharmacophore when paired with high cLogP"),
    ("HERG_PIPERIDINE", "C1CCNCC1", "Piperidine/piperazine basic centre"),
)
HEPATOTOX_ALERTS: tuple[tuple[str, str, str], ...] = (
    ("HEP_THIOPHENE", "c1ccsc1", "Thiophene - S-oxidation to reactive metabolite"),
    ("HEP_ANILIDE", "[NX3][CX3](=O)[c]", "Anilide - quinone-imine formation (APAP-like)"),
    ("HEP_NITROAROMATIC", "[NX3](=O)=O", "Nitroaromatic - oxidative stress / reactive metabolite"),
    ("HEP_CARBOXYLIC_ACID", "[CX3](=O)[OX2H1,OX1-]", "Acyl glucuronide formation (reactive conjugate)"),
)
METABOLIC_SOFT_SPOTS: tuple[tuple[str, str, str], ...] = (
    ("SOFT_O_DEMETHYL", "[OX2][CH3]", "O-demethylation (CYP2D6/3A4)"),
    ("SOFT_N_DEALKYL", "[NX3]([CX4H3])[CX4]", "N-dealkylation (CYP3A4)"),
    ("SOFT_BENZYLIC", "[cX3][CX4;H1,H2]", "Benzylic hydroxylation"),
    ("SOFT_ESTER", "[CX3](=O)[OX2][#6]", "Esterase hydrolysis - short plasma half-life"),
    ("SOFT_PHENOL_GLUC", "[OX2H][c]", "Phase II glucuronidation/sulfation of phenol"),
)


def _hits(mol: Chem.Mol, library: Iterable[tuple[str, str, str]]) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for alert_id, smarts, mechanism in library:
        patt = Chem.MolFromSmarts(smarts)
        if patt is not None and mol.HasSubstructMatch(patt):
            out.append((alert_id, mechanism))
    return out


def _absorption(d: dict[str, Any]) -> dict[str, Any]:
    veber = d["tpsa"] <= 140.0 and d["rotatable_bonds"] <= 10
    egan = d["tpsa"] <= 131.6 and d["clogp"] <= 5.88
    if d["tpsa"] < 75 and 0.5 <= d["clogp"] <= 4.5:
        gi = "High"
    elif d["tpsa"] <= 140 and d["clogp"] <= 5.5:
        gi = "Moderate"
    else:
        gi = "Low"
    # Caco-2 log Papp (cm/s) regression on TPSA and cLogP (Hou-type descriptor model).
    log_papp = -4.75 + 0.19 * d["clogp"] - 0.0086 * d["tpsa"] - 0.0015 * d["mw"]
    return {
        "gi_absorption": gi,
        "veber_pass": veber,
        "egan_pass": egan,
        "caco2_log_papp_cm_s": round(log_papp, 3),
        "absorption_basis": "Veber (TPSA<=140, rotors<=10) + Egan egg + Hou-type Caco-2 model",
    }


def _distribution(d: dict[str, Any], mol: Chem.Mol) -> dict[str, Any]:
    # Clark's BBB rules: TPSA < 60-70 and cLogP 1-4 favour penetration.
    if d["tpsa"] < 60 and 1.0 <= d["clogp"] <= 4.0 and d["mw"] < 400 and d["hbd"] <= 2:
        bbb = "Likely permeant"
    elif d["tpsa"] < 90 and d["clogp"] <= 5.0:
        bbb = "Borderline"
    else:
        bbb = "Unlikely permeant"
    acid = mol.HasSubstructMatch(Chem.MolFromSmarts("[CX3](=O)[OX2H1,OX1-]"))
    ppb = min(99.5, 40.0 + 11.0 * max(0.0, d["clogp"]) + (18.0 if acid else 0.0))
    if d["clogp"] > 4 and d["formal_charge"] >= 0:
        vd = "High (>2 L/kg) - extensive tissue distribution"
    elif acid or d["formal_charge"] < 0:
        vd = "Low (<0.7 L/kg) - plasma restricted"
    else:
        vd = "Moderate (0.7-2 L/kg)"
    return {
        "bbb_permeation": bbb,
        "plasma_protein_binding_pct": round(ppb, 1),
        "volume_of_distribution_class": vd,
        "distribution_basis": "Clark BBB rules + cLogP/acidity PPB proxy",
    }


def _metabolism(d: dict[str, Any], mol: Chem.Mol) -> dict[str, Any]:
    soft = _hits(mol, METABOLIC_SOFT_SPOTS)
    # CYP inhibition liability rises with lipophilicity and aromatic ring count.
    risk_score = 0.42 * max(0.0, d["clogp"]) + 0.35 * d["aromatic_rings"] - 0.012 * d["tpsa"]
    cyp3a4 = risk_score >= 2.2 and d["mw"] >= 300
    cyp2d6 = bool(
        mol.HasSubstructMatch(Chem.MolFromSmarts("[NX3;H0,H1;!$(NC=O)]"))
    ) and d["clogp"] >= 2.5
    cyp1a2 = d["aromatic_rings"] >= 2 and d["fraction_csp3"] <= 0.25
    return {
        "cyp3a4_inhibition_risk": "Likely" if cyp3a4 else "Unlikely",
        "cyp2d6_inhibition_risk": "Likely" if cyp2d6 else "Unlikely",
        "cyp1a2_inhibition_risk": "Likely" if cyp1a2 else "Unlikely",
        "cyp_liability_score": round(risk_score, 2),
        "metabolic_soft_spots": ";".join(a for a, _ in soft) or "none",
        "metabolism_basis": "cLogP/aromaticity CYP liability score + soft-spot SMARTS",
    }


def _excretion(d: dict[str, Any]) -> dict[str, Any]:
    if d["mw"] < 300 and d["tpsa"] > 60:
        route = "Renal (predominant)"
    elif d["mw"] > 450 and d["clogp"] > 3:
        route = "Biliary/hepatic (predominant)"
    else:
        route = "Mixed renal/hepatic"
    # Log CL (mL/min/kg) descriptor proxy; coarse banding only.
    log_cl = 0.9 - 0.0016 * d["mw"] + 0.11 * max(0.0, d["clogp"])
    return {
        "primary_excretion_route": route,
        "predicted_log_clearance": round(log_cl, 3),
        "excretion_basis": "MW/TPSA/cLogP partition-of-routes heuristic",
    }


def _acute_oral_class(d: dict[str, Any], n_ames: int, n_carc: int) -> dict[str, Any]:
    """Coarse GHS acute-oral-toxicity banding (Categories 1-5 / unclassified)."""
    hazard = n_ames * 1.2 + n_carc * 1.0 + max(0.0, d["clogp"] - 4.0) * 0.4
    if d["mw"] < 150:
        hazard += 0.6                       # small, readily absorbed molecules
    if hazard >= 3.0:
        category, ld50 = "Category 2 (LD50 5-50 mg/kg, predicted)", 25.0
    elif hazard >= 2.0:
        category, ld50 = "Category 3 (LD50 50-300 mg/kg, predicted)", 150.0
    elif hazard >= 1.0:
        category, ld50 = "Category 4 (LD50 300-2000 mg/kg, predicted)", 900.0
    elif hazard > 0.0:
        category, ld50 = "Category 5 (LD50 2000-5000 mg/kg, predicted)", 3000.0
    else:
        category, ld50 = "Unclassified (LD50 >5000 mg/kg, predicted)", 6000.0
    return {
        "acute_oral_toxicity_class": category,
        "predicted_ld50_mg_kg": ld50,
        "acute_tox_hazard_score": round(hazard, 2),
        "acute_tox_basis": "Alert-count + lipophilicity banding (GHS category proxy)",
    }


def predict_admet(mol: Chem.Mol, *, name: str = "ligand") -> dict[str, Any]:
    """Compute the full local ADME/T scorecard for one molecule."""
    d = compute_descriptors(mol)
    ames = _hits(mol, AMES_ALERTS)
    carc = _hits(mol, CARCINOGEN_ALERTS)
    herg = _hits(mol, HERG_ALERTS)
    hep = _hits(mol, HEPATOTOX_ALERTS)
    herg_risk = bool(herg) and d["clogp"] >= 3.0 and d["mw"] >= 250

    row: dict[str, Any] = {
        "ligand": name,
        "mw": round(d["mw"], 2),
        "clogp": round(d["clogp"], 3),
        "tpsa": round(d["tpsa"], 2),
        **_absorption(d),
        **_distribution(d, mol),
        **_metabolism(d, mol),
        **_excretion(d),
        "ames_alert": bool(ames),
        "ames_alerts": ";".join(a for a, _ in ames) or "none",
        "ames_mechanisms": " | ".join(m for _, m in ames) or "none",
        "carcinogenicity_alert": bool(carc),
        "carcinogenicity_alerts": ";".join(a for a, _ in carc) or "none",
        "herg_risk": "Likely" if herg_risk else "Unlikely",
        "herg_alerts": ";".join(a for a, _ in herg) or "none",
        "hepatotoxicity_alerts": ";".join(a for a, _ in hep) or "none",
        **_acute_oral_class(d, len(ames), len(carc)),
        "provenance": "PREDICTED_RULE_BASED",
    }
    flags = sum(
        [
            row["ames_alert"],
            row["carcinogenicity_alert"],
            row["herg_risk"] == "Likely",
            bool(hep),
            row["gi_absorption"] == "Low",
        ]
    )
    row["admet_alert_count"] = flags
    row["admet_overall_flag"] = (
        "RED" if flags >= 3 else "AMBER" if flags >= 1 else "GREEN"
    )
    return row


def admet_frame(ligands: Iterable[Ligand]) -> pd.DataFrame:
    """ADME/T scorecard for a ligand set."""
    return pd.DataFrame([predict_admet(lig.mol, name=lig.name) for lig in ligands])
