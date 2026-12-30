"""Docking adapters, pose parsing, affinity conversions, RMSD and interactions."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem

from insilico_derm.config import DockingConfig, PrepConfig
from insilico_derm.docking.affinity import (
    binding_affinity_table,
    delta_delta_g,
    dg_from_ki,
    format_ki,
    ki_from_dg,
    ligand_efficiency,
    lipophilic_ligand_efficiency,
)
from insilico_derm.docking.base import DockingError, poses_from_pdbqt, poses_from_sdf
from insilico_derm.docking.external import VinaEngine
from insilico_derm.docking.interactions import fingerprint_pose
from insilico_derm.docking.mock import MockEngine
from insilico_derm.docking.rmsd import pose_rmsd, redock_validation
from insilico_derm.docking.runner import DockingRunner, TargetSpec, affinity_records, get_engine

PDBQT = """MODEL 1
REMARK VINA RESULT:      -8.4      0.000      0.000
ATOM      1  C   LIG A   1       1.000   0.000   0.000  0.00  0.00    +0.000 C
ATOM      2  O   LIG A   1       2.000   0.000   0.000  0.00  0.00    -0.300 OA
ENDMDL
MODEL 2
REMARK VINA RESULT:      -7.1      1.230      2.450
ATOM      1  C   LIG A   1       1.500   0.000   0.000  0.00  0.00    +0.000 C
ATOM      2  O   LIG A   1       2.500   0.000   0.000  0.00  0.00    -0.300 OA
ENDMDL
"""

SDF = """ligand
  RDKit          3D

  2  1  0  0  0  0  0  0  0  0999 V2000
    1.0000    0.0000    0.0000 C   0  0
    2.0000    0.0000    0.0000 O   0  0
  1  2  1  0
M  END
> <minimizedAffinity>
-9.2

> <CNNaffinity>
6.31

$$$$
"""


def test_pdbqt_parsing() -> None:
    poses = poses_from_pdbqt(PDBQT)
    assert len(poses) == 2
    assert poses[0].score == pytest.approx(-8.4)
    assert poses[1].rmsd_ub == pytest.approx(2.45)
    assert poses[0].coordinates.shape == (2, 3)
    # "OA" is the AutoDock type for an acceptor oxygen, not an element. It is normalised at
    # parse time, because the interaction code matches on real element symbols.
    assert poses[0].elements == ["C", "O"]


def test_sdf_parsing() -> None:
    poses = poses_from_sdf(SDF)
    assert len(poses) == 1
    assert poses[0].score == pytest.approx(-9.2)
    assert poses[0].extra["CNNaffinity"] == pytest.approx(6.31)


def test_missing_binary_raises_actionable_error() -> None:
    engine = VinaEngine(binary="definitely-not-installed-vina")
    assert engine.available() is False
    with pytest.raises(DockingError, match="not found on PATH"):
        engine.resolve_binary()


def test_get_engine_rejects_unknown_name() -> None:
    with pytest.raises(DockingError, match="unknown docking engine"):
        get_engine("autodock9000")


def test_mock_engine_is_deterministic(small_ligands, tnf_receptor, tmp_path) -> None:
    from insilico_derm.chem.pocket import define_box

    box = define_box(tnf_receptor, mode="ligand_centroid", reference_ligand="LIG")
    engine = MockEngine()
    first = engine.dock(small_ligands["Quercetin"], tnf_receptor, box,
                        work_dir=tmp_path, seed=42)
    second = engine.dock(small_ligands["Quercetin"], tnf_receptor, box,
                         work_dir=tmp_path, seed=42)
    assert first.best_score == second.best_score
    assert np.allclose(first.best.coordinates, second.best.coordinates)
    third = engine.dock(small_ligands["Quercetin"], tnf_receptor, box,
                        work_dir=tmp_path, seed=43)
    assert third.best_score != first.best_score


def test_mock_results_are_tagged_as_mock(small_ligands, tnf_receptor, tmp_path) -> None:
    from insilico_derm.chem.pocket import define_box

    box = define_box(tnf_receptor, mode="ligand_centroid", reference_ligand="LIG")
    result = MockEngine().dock(small_ligands["Retinol"], tnf_receptor, box,
                               work_dir=tmp_path, seed=1)
    assert result.provenance == "MOCK_DRY_RUN"
    assert result.as_dict()["provenance"] == "MOCK_DRY_RUN"
    assert result.warnings


def test_mock_poses_stay_inside_the_box(small_ligands, tnf_receptor, tmp_path) -> None:
    from insilico_derm.chem.pocket import define_box

    box = define_box(tnf_receptor, mode="explicit", center=(0.0, 0.0, 0.0),
                     size=(16.0, 16.0, 16.0))
    result = MockEngine().dock(small_ligands["Retinol"], tnf_receptor, box,
                               work_dir=tmp_path, seed=3)
    half = np.asarray(box.size) / 2.0
    for pose in result.poses:
        assert np.all(np.abs(pose.coordinates - np.asarray(box.center)) <= half + 1e-6)


def test_mock_poses_are_rank_ordered(small_ligands, tnf_receptor, tmp_path) -> None:
    from insilico_derm.chem.pocket import define_box

    box = define_box(tnf_receptor, mode="ligand_centroid", reference_ligand="LIG")
    result = MockEngine().dock(small_ligands["Quercetin"], tnf_receptor, box,
                               work_dir=tmp_path, seed=5)
    scores = [p.score for p in result.poses]
    assert scores == sorted(scores)
    assert result.best_score == min(scores)


def test_ki_conversion_is_self_consistent() -> None:
    ki = ki_from_dg(-9.0)
    assert ki == pytest.approx(math.exp(-9.0 / (1.987204259e-3 * 298.15)))
    assert dg_from_ki(ki) == pytest.approx(-9.0, abs=1e-9)
    assert 1e-8 < ki < 1e-6                      # -9 kcal/mol is nanomolar-to-submicromolar


def test_format_ki_picks_units() -> None:
    assert format_ki(2.5e-9)[1] == "nM"
    assert format_ki(2.5e-6)[1] == "uM"
    assert format_ki(2.5e-3)[1] == "mM"


def test_ligand_efficiency_and_lle() -> None:
    assert ligand_efficiency(-8.0, 20) == pytest.approx(0.4)
    with pytest.raises(ValueError):
        ligand_efficiency(-8.0, 0)
    assert lipophilic_ligand_efficiency(None, 3.0) is None
    assert lipophilic_ligand_efficiency(7.0, 3.0) == pytest.approx(4.0)


def test_delta_delta_g() -> None:
    assert delta_delta_g(-9.0, -7.0) == pytest.approx(-2.0)
    assert delta_delta_g(-9.0, None) is None


def test_binding_affinity_table_columns() -> None:
    frame = binding_affinity_table(
        [{"ligand": "A", "target": "T", "dg_kcal_mol": -8.0, "heavy_atoms": 20, "clogp": 2.0}],
        reference_scores={"T": -7.0},
        potency_pic50={"A": 6.5},
    )
    row = frame.iloc[0]
    assert row["ddg_vs_control_kcal_mol"] == pytest.approx(-1.0)
    assert row["ligand_efficiency"] == pytest.approx(0.4)
    assert row["lle"] == pytest.approx(4.5)
    assert row["ki_unit"] in ("nM", "uM", "pM", "mM")


def test_rmsd_is_zero_for_identical_poses() -> None:
    coords = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    assert pose_rmsd(coords, coords, symmetry_corrected=False) == pytest.approx(0.0)


def test_rmsd_detects_translation() -> None:
    coords = np.zeros((4, 3))
    shifted = coords + np.array([3.0, 0.0, 0.0])
    assert pose_rmsd(coords, shifted, symmetry_corrected=False) == pytest.approx(3.0)


def test_rmsd_shape_mismatch_raises() -> None:
    with pytest.raises(ValueError, match="shape mismatch"):
        pose_rmsd(np.zeros((3, 3)), np.zeros((4, 3)), symmetry_corrected=False)


def test_symmetry_correction_reduces_rmsd() -> None:
    """A flipped benzene ring must give a near-zero symmetry-corrected RMSD."""
    mol = Chem.AddHs(Chem.MolFromSmiles("c1ccccc1"))
    from rdkit.Chem import AllChem

    params = AllChem.ETKDGv3()
    params.randomSeed = 7
    AllChem.EmbedMolecule(mol, params)
    heavy = Chem.RemoveHs(mol)
    coords = np.asarray(heavy.GetConformer().GetPositions())
    flipped = coords[[3, 4, 5, 0, 1, 2]]
    naive = pose_rmsd(coords, flipped, symmetry_corrected=False)
    corrected = pose_rmsd(coords, flipped, mol=heavy, symmetry_corrected=True)
    assert corrected < naive
    assert corrected == pytest.approx(0.0, abs=1e-6)


def test_redock_validation_reports_both_measures() -> None:
    from insilico_derm.docking.base import Pose

    reference = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [0.0, 1.5, 0.0]])
    poses = [
        Pose(rank=1, score=-9.0, coordinates=reference + 3.0,
             elements=["C", "C", "O"]),                      # best scored, far from crystal
        Pose(rank=2, score=-8.0, coordinates=reference + 0.1,
             elements=["C", "C", "O"]),                      # worse scored, near crystal
    ]
    result = redock_validation(poses, reference, target="T", ligand="L", threshold=2.0)
    assert result.passed is False                            # top pose misses the crystal pose
    assert result.rmsd_best_overall < 0.2                    # but sampling found it
    assert result.best_pose_rank == 2
    assert result.as_dict()["redock_pass"] is False


def test_interaction_fingerprint_finds_contacts(tnf_receptor, small_ligands, tmp_path) -> None:
    from insilico_derm.chem.pocket import define_box

    box = define_box(tnf_receptor, mode="ligand_centroid", reference_ligand="LIG")
    ligand = small_ligands["Retinol"]
    result = MockEngine().dock(ligand, tnf_receptor, box, work_dir=tmp_path, seed=11)
    fp = fingerprint_pose(result.best, tnf_receptor, ligand.mol, ligand_name=ligand.name)
    summary = fp.summary()
    assert summary["n_hydrophobic"] > 0
    assert summary["n_interacting_residues"] > 0
    assert summary["key_residues"] != "none"
    for row in fp.detail_rows():
        assert row["distance_a"] <= 4.0 + 1e-9


def test_interaction_fingerprint_is_empty_for_distant_pose(tnf_receptor, small_ligands) -> None:
    from insilico_derm.docking.base import Pose

    ligand = small_ligands["Niacinamide"]
    n_atoms = ligand.mol.GetNumAtoms()
    far = np.tile(np.array([500.0, 500.0, 500.0]), (n_atoms, 1))
    pose = Pose(rank=1, score=-5.0, coordinates=far,
                elements=[a.GetSymbol() for a in ligand.mol.GetAtoms()])
    fp = fingerprint_pose(pose, tnf_receptor, ligand.mol, ligand_name=ligand.name)
    assert fp.summary()["n_interacting_residues"] == 0


def test_runner_grid_campaign(small_ligands, receptor_dir, tmp_path) -> None:
    runner = DockingRunner(
        DockingConfig(engine="mock"), PrepConfig(), work_dir=tmp_path / "work"
    )
    specs = [
        TargetSpec("TNF_ALPHA", receptor_dir / "TNF_ALPHA.pdb", reference_ligand="LIG"),
        TargetSpec("KEAP1", receptor_dir / "KEAP1.pdb", reference_ligand="LIG"),
    ]
    campaign = runner.run(small_ligands, specs)
    assert len(campaign.results) == len(small_ligands) * 2
    assert not campaign.failures
    frame = campaign.docking_frame()
    assert set(frame["target"]) == {"TNF_ALPHA", "KEAP1"}
    assert frame["dg_kcal_mol"].notna().all()
    assert len(affinity_records(campaign, small_ligands)) == len(frame)
    qc = campaign.receptor_qc_frame()
    assert {"center_x", "size_x", "box_mode"} <= set(qc.columns)


def test_runner_records_failures_for_missing_file(small_ligands, tmp_path) -> None:
    runner = DockingRunner(DockingConfig(engine="mock"), PrepConfig(),
                           work_dir=tmp_path / "work")
    campaign = runner.run(small_ligands, [TargetSpec("GHOST", Path("/nonexistent/x.pdb"))])
    assert campaign.results == []
    assert campaign.failures and campaign.failures[0]["stage"] == "prep"
