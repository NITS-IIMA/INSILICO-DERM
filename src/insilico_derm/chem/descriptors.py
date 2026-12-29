"""Physicochemical descriptors, Lipinski Rule-of-Five and dermal-relevant properties."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import pandas as pd
from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, Lipinski, rdMolDescriptors

from insilico_derm.chem.io import Ligand
from insilico_derm.config import LipinskiThresholds

DESCRIPTOR_COLUMNS: tuple[str, ...] = (
    "mw",
    "exact_mw",
    "heavy_atoms",
    "clogp",
    "tpsa",
    "hbd",
    "hba",
    "rotatable_bonds",
    "rings",
    "aromatic_rings",
    "molar_refractivity",
    "fraction_csp3",
    "formal_charge",
    "heteroatoms",
    "qed",
    "num_stereocenters",
)


def _logd(clogp: float, mol: Chem.Mol, ph: float) -> float:
    """Approximate logD at ``ph`` from cLogP and ionisable-group pKa rules.

    logD = logP - log10(1 + 10^(pH - pKa)) for acids, and
    logD = logP - log10(1 + 10^(pKa - pH)) for bases, applied once per dominant group.
    """
    import math

    acid_patterns = {"[CX3](=O)[OX2H1,OX1-]": 4.2, "[SX4](=O)(=O)[OX2H1,OX1-]": 1.0}
    base_patterns = {
        "[NX3;H2,H1;!$(NC=[O,S,N]);!$(Nc);!$(N[SX4])]": 9.5,
        "[NX4+]": 10.5,
        "[NX3][CX3]=[NX2]": 11.5,
    }
    logd = clogp
    for smarts, pka in acid_patterns.items():
        patt = Chem.MolFromSmarts(smarts)
        if patt is not None and mol.HasSubstructMatch(patt):
            logd -= math.log10(1.0 + 10.0 ** (ph - pka))
            break
    for smarts, pka in base_patterns.items():
        patt = Chem.MolFromSmarts(smarts)
        if patt is not None and mol.HasSubstructMatch(patt):
            logd -= math.log10(1.0 + 10.0 ** (pka - ph))
            break
    return logd


def compute_descriptors(mol: Chem.Mol, *, ph_values: Iterable[float] = (5.5, 7.4)) -> dict[str, Any]:
    """Compute the descriptor block used by every downstream module."""
    heavy = mol.GetNumHeavyAtoms()
    clogp = float(Crippen.MolLogP(mol))
    values: dict[str, Any] = {
        "mw": float(Descriptors.MolWt(mol)),
        "exact_mw": float(Descriptors.ExactMolWt(mol)),
        "heavy_atoms": int(heavy),
        "clogp": clogp,
        "tpsa": float(rdMolDescriptors.CalcTPSA(mol)),
        "hbd": int(Lipinski.NumHDonors(mol)),
        "hba": int(Lipinski.NumHAcceptors(mol)),
        "rotatable_bonds": int(Lipinski.NumRotatableBonds(mol)),
        "rings": int(rdMolDescriptors.CalcNumRings(mol)),
        "aromatic_rings": int(rdMolDescriptors.CalcNumAromaticRings(mol)),
        "molar_refractivity": float(Crippen.MolMR(mol)),
        "fraction_csp3": float(rdMolDescriptors.CalcFractionCSP3(mol)),
        "formal_charge": int(Chem.GetFormalCharge(mol)),
        "heteroatoms": int(Lipinski.NumHeteroatoms(mol)),
        "qed": float(Descriptors.qed(mol)),
        "num_stereocenters": int(rdMolDescriptors.CalcNumAtomStereoCenters(mol)),
    }
    for ph in ph_values:
        values[f"logd_ph{ph:g}".replace(".", "_")] = _logd(clogp, mol, ph)
    return values


def lipinski_summary(
    desc: dict[str, Any], thresholds: LipinskiThresholds | None = None
) -> dict[str, Any]:
    """Evaluate Lipinski's Rule of Five plus the Ghose molar-refractivity window."""
    th = thresholds or LipinskiThresholds()
    checks = {
        "mw_ok": desc["mw"] <= th.mw_max,
        "hbd_ok": desc["hbd"] <= th.hbd_max,
        "hba_ok": desc["hba"] <= th.hba_max,
        "clogp_ok": desc["clogp"] <= th.clogp_max,
        "mr_ok": th.mr_min <= desc["molar_refractivity"] <= th.mr_max,
    }
    violated = [name.removesuffix("_ok") for name, ok in checks.items() if not ok]
    # The classical Ro5 counts the four Lipinski criteria; MR is reported as a Ghose extension.
    ro5_violations = sum(
        1 for key in ("mw_ok", "hbd_ok", "hba_ok", "clogp_ok") if not checks[key]
    )
    return {
        **checks,
        "lipinski_violations": ro5_violations,
        "violated_criteria": ";".join(violated) if violated else "none",
        "lipinski_pass": ro5_violations <= th.max_violations,
    }


def descriptor_frame(
    ligands: Iterable[Ligand],
    thresholds: LipinskiThresholds | None = None,
    *,
    ph_values: Iterable[float] = (5.5, 7.4),
) -> pd.DataFrame:
    """Build the descriptor + drug-likeness table for a ligand set."""
    ph_values = tuple(ph_values)
    rows: list[dict[str, Any]] = []
    for lig in ligands:
        desc = compute_descriptors(lig.mol, ph_values=ph_values)
        rows.append(
            {
                "ligand": lig.name,
                "smiles": lig.smiles,
                "inchikey": lig.inchikey,
                **desc,
                **lipinski_summary(desc, thresholds),
                **{f"meta_{k}": v for k, v in lig.metadata.items()},
            }
        )
    return pd.DataFrame(rows)
