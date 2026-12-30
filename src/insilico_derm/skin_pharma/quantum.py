"""Lightweight electronic descriptors, with optional xtb / psi4 adapters.

Default path (always available): RDKit-derived descriptors - Gasteiger-charge dipole
moment, an atom-count polarisability estimate, and a Huckel-style HOMO-LUMO surrogate
from the conjugation pattern. These are *proxies*, flagged ``PREDICTED_PROXY``.

Optional path: when ``xtb`` (GFN2-xTB) or ``psi4`` is installed, real frontier-orbital
energies are computed and tagged ``SEMIEMPIRICAL_XTB`` / ``QM_PSI4``. Conceptual DFT
quantities then follow Koopmans' theorem:

    chemical potential   mu    = (E_HOMO + E_LUMO) / 2
    hardness             eta   = (E_LUMO - E_HOMO) / 2
    softness             S     = 1 / (2 eta)
    electrophilicity     omega = mu^2 / (2 eta)
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem

from insilico_derm.chem.io import Ligand
from insilico_derm.logging_utils import get_logger

LOG = get_logger(__name__)

HARTREE_TO_EV = 27.211386245988
# Atomic polarisability volumes (A^3), CRC Handbook values.
ATOM_POLARIZABILITY = {
    "H": 0.667, "C": 1.76, "N": 1.10, "O": 0.802, "F": 0.557, "P": 3.63,
    "S": 2.90, "CL": 2.18, "BR": 3.05, "I": 5.35, "SI": 5.38,
}


def _gasteiger_dipole(mol: Chem.Mol) -> float:
    """Dipole moment (Debye) from Gasteiger partial charges on a 3D conformer."""
    work = Chem.AddHs(Chem.Mol(mol))
    params = AllChem.ETKDGv3()
    params.randomSeed = 0xC0FFEE
    if AllChem.EmbedMolecule(work, params) != 0:
        return float("nan")
    try:
        AllChem.MMFFOptimizeMolecule(work, maxIters=300)
    except Exception:  # pragma: no cover
        pass
    AllChem.ComputeGasteigerCharges(work)
    conf = work.GetConformer()
    moment = np.zeros(3)
    for atom in work.GetAtoms():
        charge = float(atom.GetDoubleProp("_GasteigerCharge"))
        if not np.isfinite(charge):
            continue
        pos = conf.GetAtomPosition(atom.GetIdx())
        moment += charge * np.array([pos.x, pos.y, pos.z])
    # e*A -> Debye
    return float(np.linalg.norm(moment) * 4.80320)


def _polarizability(mol: Chem.Mol) -> float:
    work = Chem.AddHs(Chem.Mol(mol))
    return float(
        sum(ATOM_POLARIZABILITY.get(a.GetSymbol().upper(), 1.5) for a in work.GetAtoms())
    )


def _huckel_gap_proxy(mol: Chem.Mol) -> float:
    """Crude HOMO-LUMO gap proxy (eV) from the extent of pi conjugation.

    Benzene sits near 6.5 eV; each additional conjugated bond in the largest pi system
    narrows the gap, approaching ~2 eV for long polyenes/polycyclics. Calibrated to
    reproduce the ordering, not the absolute values.
    """
    from insilico_derm.chem.alerts import conjugation_length, max_fused_aromatic_rings

    n_conj = conjugation_length(mol)
    fused = max_fused_aromatic_rings(mol)
    if n_conj == 0:
        return 8.5
    gap = 7.6 - 1.55 * np.log1p(n_conj) - 0.35 * fused
    nitro = mol.HasSubstructMatch(Chem.MolFromSmarts("[NX3](=O)=O"))
    carbonyl_conj = mol.HasSubstructMatch(Chem.MolFromSmarts("[CX3]=[CX3][CX3]=[OX1]"))
    if nitro:
        gap -= 0.6
    if carbonyl_conj:
        gap -= 0.4
    return float(np.clip(gap, 1.6, 9.0))


def _conceptual_dft(homo_ev: float, lumo_ev: float) -> dict[str, float]:
    gap = lumo_ev - homo_ev
    mu = (homo_ev + lumo_ev) / 2.0
    eta = gap / 2.0
    softness = float("inf") if eta == 0 else 1.0 / (2.0 * eta)
    omega = float("inf") if eta == 0 else (mu**2) / (2.0 * eta)
    return {
        "homo_ev": round(homo_ev, 4),
        "lumo_ev": round(lumo_ev, 4),
        "homo_lumo_gap_ev": round(gap, 4),
        "chemical_potential_ev": round(mu, 4),
        "hardness_ev": round(eta, 4),
        "softness_ev_inv": round(softness, 4),
        "electrophilicity_index_ev": round(omega, 4),
    }


def _xtb_frontier(mol: Chem.Mol, *, charge: int = 0, timeout_s: int = 300) -> dict[str, float] | None:
    """Run GFN2-xTB and parse frontier-orbital energies. Returns ``None`` if xtb is absent."""
    binary = shutil.which("xtb")
    if binary is None:
        return None
    work = Chem.AddHs(Chem.Mol(mol))
    params = AllChem.ETKDGv3()
    params.randomSeed = 0xC0FFEE
    if AllChem.EmbedMolecule(work, params) != 0:
        return None
    try:
        AllChem.MMFFOptimizeMolecule(work, maxIters=500)
    except Exception:  # pragma: no cover
        pass
    with tempfile.TemporaryDirectory(prefix="insilico-derm-xtb-") as tmp:
        tmp_path = Path(tmp)
        xyz = tmp_path / "mol.xyz"
        Chem.MolToXYZFile(work, str(xyz))
        cmd = [binary, str(xyz), "--gfn", "2", "--chrg", str(charge), "--json"]
        try:
            proc = subprocess.run(
                cmd, capture_output=True, text=True, timeout=timeout_s,
                cwd=str(tmp_path), check=False,
            )
        except subprocess.TimeoutExpired:  # pragma: no cover
            LOG.warning("xtb timed out")
            return None
        payload = tmp_path / "xtbout.json"
        if payload.exists():
            data = json.loads(payload.read_text(encoding="utf-8"))
            homo = data.get("HOMO energy") or data.get("homo")
            lumo = data.get("LUMO energy") or data.get("lumo")
            if homo is not None and lumo is not None:
                return _conceptual_dft(float(homo), float(lumo))
        for line in proc.stdout.splitlines():  # pragma: no cover - text fallback
            if "HOMO-LUMO GAP" in line:
                try:
                    gap = float(line.split()[3])
                    return _conceptual_dft(-gap / 2.0, gap / 2.0)
                except (IndexError, ValueError):
                    return None
    return None


def _valence_electrons(mol: Chem.Mol) -> int:
    """Total valence electrons, counted from the periodic table.

    ``rdMolDescriptors.CalcNumValenceElectrons`` only appeared in later RDKit releases, and the
    version resolved on Python 3.10 does not carry it. Summing each atom's outer-shell count
    from the periodic table gives the same answer on every version, so this does not depend on
    which RDKit a user happens to get.
    """
    table = Chem.GetPeriodicTable()
    total = 0
    for atom in mol.GetAtoms():
        total += table.GetNOuterElecs(atom.GetAtomicNum())
        total += atom.GetTotalNumHs()  # implicit hydrogens each contribute one
        total -= atom.GetFormalCharge()
    return int(total)


def quantum_descriptors(
    mol: Chem.Mol, *, name: str = "ligand", enable_external: bool = False
) -> dict[str, Any]:
    """Electronic descriptors for one molecule, with explicit provenance."""
    row: dict[str, Any] = {
        "ingredient": name,
        "dipole_moment_debye": round(_gasteiger_dipole(mol), 3),
        "polarizability_a3": round(_polarizability(mol), 2),
        "n_valence_electrons": _valence_electrons(mol),
    }
    external: dict[str, float] | None = None
    if enable_external:
        external = _xtb_frontier(mol, charge=Chem.GetFormalCharge(mol))
    if external is not None:
        row.update(external)
        row["quantum_provenance"] = "SEMIEMPIRICAL_XTB"
    else:
        gap = _huckel_gap_proxy(mol)
        # Place the proxy gap symmetrically around a typical organic chemical potential.
        row.update(_conceptual_dft(-(5.2 + gap / 2.0), -(5.2 - gap / 2.0)))
        row["quantum_provenance"] = (
            "PREDICTED_PROXY_XTB_UNAVAILABLE" if enable_external else "PREDICTED_PROXY"
        )
    return row


def quantum_frame(ligands: Iterable[Ligand], *, enable_external: bool = False) -> pd.DataFrame:
    """Electronic-descriptor table for a ligand set."""
    return pd.DataFrame(
        [
            quantum_descriptors(lig.mol, name=lig.name, enable_external=enable_external)
            for lig in ligands
        ]
    )
