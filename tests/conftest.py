"""Shared fixtures. Everything here is tiny and synthetic: CI never downloads a structure."""

from __future__ import annotations

from pathlib import Path

import pytest
from rdkit import Chem

from insilico_derm.chem.io import Ligand, LigandSet, standardize_mol
from insilico_derm.chem.receptor import prepare_receptor
from insilico_derm.skin_pharma.safety import SafetyKnowledgeBase
from insilico_derm.skin_pharma.targets import load_target_panel

REPO_ROOT = Path(__file__).resolve().parents[1]
DEMO_RECEPTORS = REPO_ROOT / "data" / "demo" / "receptors"
CONFIGS = REPO_ROOT / "configs"

# Small, well-characterised probes with known behaviour in each screen.
PROBE_SMILES: dict[str, str] = {
    "Niacinamide": "NC(=O)c1cccnc1",
    "Quercetin": "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",
    "Retinol": "CC1=C(/C=C/C(C)=C/C=C/C(C)=C/CO)C(C)(C)CCC1",
    "Glycerin": "OCC(O)CO",
    "Cinnamaldehyde": "O=C/C=C/c1ccccc1",
    "Methylisothiazolinone": "CN1SC=CC1=O",
    "Bergapten": "COc1c2ccoc2cc2oc(=O)ccc12",
    "DNCB": "Clc1ccc([N+](=O)[O-])cc1[N+](=O)[O-]",
}


def make_ligand(name: str, smiles: str, **metadata: object) -> Ligand:
    mol = standardize_mol(Chem.MolFromSmiles(smiles))
    mol.SetProp("_Name", name)
    return Ligand(name=name, smiles=Chem.MolToSmiles(mol), mol=mol, metadata=dict(metadata))


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def probe_ligands() -> LigandSet:
    ligands = LigandSet()
    for name, smiles in PROBE_SMILES.items():
        ligands.add(make_ligand(name, smiles))
    return ligands


@pytest.fixture(scope="session")
def small_ligands() -> LigandSet:
    ligands = LigandSet()
    for name in ("Niacinamide", "Quercetin", "Retinol", "Glycerin"):
        ligands.add(make_ligand(name, PROBE_SMILES[name], **{"class": "demo"}))
    return ligands


@pytest.fixture(scope="session")
def receptor_dir() -> Path:
    if not DEMO_RECEPTORS.is_dir():  # pragma: no cover - generated fixtures are committed
        pytest.skip("demo receptors are missing; run scripts/make_demo_receptors.py")
    return DEMO_RECEPTORS


@pytest.fixture(scope="session")
def tnf_receptor(receptor_dir: Path):
    return prepare_receptor(
        receptor_dir / "TNF_ALPHA.pdb", name="TNF_ALPHA",
        extract_ligand_resnames=["LIG"], keep_structural_waters=True,
    )


@pytest.fixture(scope="session")
def target_panel():
    return load_target_panel(CONFIGS / "skin_targets.yaml")


@pytest.fixture(scope="session")
def safety_kb() -> SafetyKnowledgeBase:
    return SafetyKnowledgeBase.from_yaml(CONFIGS / "safety_alerts.yaml")


@pytest.fixture(scope="session")
def demo_ingredients(repo_root: Path) -> Path:
    return repo_root / "data" / "demo" / "ingredients.csv"
