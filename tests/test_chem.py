"""Ligand I/O, standardisation, descriptors, alerts, receptor prep and grid boxes."""

from __future__ import annotations

import numpy as np
import pytest
from rdkit import Chem

from insilico_derm.chem.alerts import (
    SmartsLibrary,
    conjugation_length,
    max_fused_aromatic_rings,
    pains_hits,
)
from insilico_derm.chem.descriptors import compute_descriptors, descriptor_frame, lipinski_summary
from insilico_derm.chem.io import load_ligands, standardize_mol, write_sdf
from insilico_derm.chem.pocket import define_box, detect_pocket
from insilico_derm.config import LipinskiThresholds


def test_load_ligands_from_csv(demo_ingredients) -> None:
    ligands = load_ligands(demo_ingredients)
    assert len(ligands) >= 20
    assert "Retinol" in ligands.names
    assert ligands["Retinol"].metadata["class"] == "retinoid"


def test_load_ligands_rejects_empty_input() -> None:
    with pytest.raises(ValueError):
        load_ligands(["not-a-smiles"])


def test_duplicate_names_are_made_unique(tmp_path) -> None:
    path = tmp_path / "dupes.csv"
    path.write_text("name,smiles\nX,CCO\nX,CCC\n", encoding="utf-8")
    assert load_ligands(path).names == ["X", "X_2"]


def test_ph_protonation_changes_charge() -> None:
    acid = Chem.MolFromSmiles("OC(=O)CCc1ccccc1")
    at_skin_surface = standardize_mol(acid, ph=2.0)
    at_physiological = standardize_mol(acid, ph=7.4)
    assert Chem.GetFormalCharge(at_skin_surface) == 0
    assert Chem.GetFormalCharge(at_physiological) == -1


def test_tautomer_canonicalisation_is_opt_in() -> None:
    """Ascorbate must keep its enediol form unless canonicalisation is requested."""
    ascorbate = Chem.MolFromSmiles("CCOC1=C(O)C(=O)OC1[C@@H](O)CO")
    kept = standardize_mol(ascorbate, canonicalize_tautomer=False)
    diketone = Chem.MolFromSmarts("[CX3](=O)[CX3]=O")
    assert not kept.HasSubstructMatch(diketone)
    rewritten = standardize_mol(ascorbate, canonicalize_tautomer=True)
    assert rewritten.HasSubstructMatch(diketone)


def test_descriptor_values_are_sane(probe_ligands) -> None:
    desc = compute_descriptors(probe_ligands["Niacinamide"].mol)
    assert 120 < desc["mw"] < 125
    assert 0 <= desc["tpsa"] < 100
    assert desc["heavy_atoms"] == 9


def test_lipinski_summary_flags_violations() -> None:
    heavy = compute_descriptors(Chem.MolFromSmiles("C" * 60))
    summary = lipinski_summary(heavy, LipinskiThresholds())
    assert summary["lipinski_violations"] >= 2
    assert summary["lipinski_pass"] is False


def test_descriptor_frame_has_ph_columns(small_ligands) -> None:
    frame = descriptor_frame(small_ligands, ph_values=(5.5, 7.4))
    assert {"logd_ph5_5", "logd_ph7_4", "lipinski_pass"} <= set(frame.columns)
    assert len(frame) == len(small_ligands)


def test_pains_catches_catechol(probe_ligands) -> None:
    hits = pains_hits(probe_ligands["Quercetin"].mol)
    assert any("catechol" in h["description"] for h in hits)
    assert pains_hits(probe_ligands["Glycerin"].mol) == []


def test_conjugation_and_fused_ring_counts() -> None:
    assert conjugation_length(Chem.MolFromSmiles("c1ccccc1")) == 6
    assert conjugation_length(Chem.MolFromSmiles("c1ccc2ccccc2c1")) > 10
    assert max_fused_aromatic_rings(Chem.MolFromSmiles("c1ccc2ccccc2c1")) == 2
    assert max_fused_aromatic_rings(Chem.MolFromSmiles("CCO")) == 0


def test_smarts_library_reports_exact_trigger() -> None:
    library = SmartsLibrary(
        {"test": [{"id": "EPOXIDE", "smarts": "C1OC1", "mechanism": "alkylation",
                   "tier": "HIGH_CORROSION_ALERT"}]}
    )
    hits = library.screen(Chem.MolFromSmiles("C1OC1CCO"))
    assert len(hits) == 1
    assert hits[0].alert_id == "EPOXIDE"
    assert hits[0].smarts == "C1OC1"
    assert hits[0].tier == "HIGH_CORROSION_ALERT"
    assert library.screen(Chem.MolFromSmiles("CCO")) == []


def test_invalid_smarts_is_skipped_not_raised() -> None:
    library = SmartsLibrary({"test": [{"id": "BAD", "smarts": "[[[", "mechanism": ""}]})
    assert library.size() == 0


def test_receptor_prep_removes_waters_and_records_qc(tnf_receptor) -> None:
    qc = tnf_receptor.qc
    assert qc.n_atoms > 100
    assert qc.resolution_a == pytest.approx(2.0, abs=0.01)
    assert qc.r_free == pytest.approx(0.221, abs=0.001)
    assert qc.missing_residue_count > 0           # the fixture has a deliberate gap
    assert "LIG" in tnf_receptor.cocrystal_ligands


def test_structural_waters_can_be_retained(receptor_dir) -> None:
    from insilico_derm.chem.receptor import prepare_receptor

    stripped = prepare_receptor(receptor_dir / "TNF_ALPHA.pdb", keep_structural_waters=False)
    retained = prepare_receptor(receptor_dir / "TNF_ALPHA.pdb", keep_structural_waters=True)
    assert retained.qc.n_waters_removed < stripped.qc.n_waters_removed
    assert "HOH" in retained.qc.retained_heteroatoms


def test_cofactor_retention(receptor_dir) -> None:
    from insilico_derm.chem.receptor import prepare_receptor

    with_zinc = prepare_receptor(receptor_dir / "MMP1.pdb", keep_heteroatoms=["ZN"])
    without = prepare_receptor(receptor_dir / "MMP1.pdb")
    assert "ZN" in with_zinc.qc.retained_heteroatoms
    assert "ZN" not in without.qc.retained_heteroatoms


def test_box_from_ligand_centroid(tnf_receptor) -> None:
    box = define_box(tnf_receptor, mode="ligand_centroid", reference_ligand="LIG")
    assert box.mode == "ligand_centroid"
    assert np.allclose(box.center, (0.0, 0.0, 0.0), atol=0.6)
    assert "co-crystallised" in box.provenance


def test_box_explicit_requires_center(tnf_receptor) -> None:
    with pytest.raises(ValueError):
        define_box(tnf_receptor, mode="explicit")
    box = define_box(tnf_receptor, mode="explicit", center=(1.0, 2.0, 3.0))
    assert box.center == (1.0, 2.0, 3.0)


def test_auto_pocket_detects_the_synthetic_cavity(tnf_receptor) -> None:
    center, volume, points = detect_pocket(tnf_receptor)
    assert volume > 100.0
    assert points.size > 0
    assert np.linalg.norm(center) < 3.0       # the fixture cavity is centred on the origin


def test_write_sdf_embeds_3d(small_ligands, tmp_path) -> None:
    path = write_sdf(small_ligands, tmp_path / "ligands.sdf", embed_3d=True)
    supplier = Chem.SDMolSupplier(str(path), removeHs=False)
    mols = [m for m in supplier if m is not None]
    assert len(mols) == len(small_ligands)
    assert mols[0].GetNumConformers() == 1
