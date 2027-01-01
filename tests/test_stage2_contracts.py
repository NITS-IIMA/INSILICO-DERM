"""Contracts for Stage 2: pose retention, orthogonal rescoring, pose checks and CNN scoring.

Each stage here asks a different question about a geometry that Stage 1 already scored, and
each one can fail in a way that produces a number rather than an error. The tests pin the
places where that would happen: a pose reconstructed by index instead of by Meeko's hydrogen
map, a scoring function reported as a drop-in when the binary refuses it, a value defaulted to
zero when the tool printed nothing, and a stand-in value presented as a computed one.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from insilico_derm.docking.gnina import (
    CNN_SCORING_MODES,
    GninaUnavailable,
    gnina_frame,
    gnina_warnings,
    parse_gnina_output,
    rescore_poses_cnn,
    resolve_gnina_binary,
)
from insilico_derm.docking.pose_quality import (
    BLOCKING_CHECKS,
    PoseCheckUnavailable,
    check_pose,
    check_poses,
    pose_quality_frame,
    pose_quality_warnings,
    posebusters_available,
)
from insilico_derm.docking.poses import (
    PoseExportError,
    pose_pdbqt_to_sdf,
    retain_poses,
    split_pose_pdbqt,
)
from insilico_derm.docking.rescoring import (
    RESCORING_FUNCTIONS,
    RescoringUnavailable,
    parse_score_only_output,
    rescore_poses_with,
    rescoring_frame,
    rescoring_warnings,
)
from insilico_derm.provenance import PROVENANCE_TAGS

FIXTURES = Path(__file__).parent / "fixtures" / "gnina"

ASPIRIN_ANION = "CC(=O)Oc1ccccc1C(=O)[O-]"


def _meeko_pdbqt(smiles: str, dst: Path, *, seed: int = 1) -> tuple[Path, Chem.Mol]:
    """Write a Meeko PDBQT for ``smiles`` and return it with the molecule it came from."""
    meeko = pytest.importorskip("meeko", reason="meeko is part of the docking extra")
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    assert AllChem.EmbedMolecule(mol, randomSeed=seed) == 0
    AllChem.MMFFOptimizeMolecule(mol)
    setups = meeko.MoleculePreparation().prepare(mol)
    written = meeko.PDBQTWriterLegacy.write_string(setups[0])
    text = written[0] if isinstance(written, tuple) else written
    dst.write_text(text, encoding="utf-8")
    return dst, mol


# ------------------------------------------------------------------- pose retention
def test_a_multi_model_output_is_split_into_one_file_per_pose(tmp_path: Path) -> None:
    source = tmp_path / "out.pdbqt"
    source.write_text(
        "MODEL 1\n"
        "REMARK VINA RESULT:    -7.1      0.000      0.000\n"
        "ATOM      1  C   UNL     1       1.000   1.000   1.000  1.00  0.00     0.000 C\n"
        "ENDMDL\n"
        "MODEL 2\n"
        "REMARK VINA RESULT:    -6.4      1.521      2.880\n"
        "ATOM      1  C   UNL     1       2.000   2.000   2.000  1.00  0.00     0.000 C\n"
        "ENDMDL\n",
        encoding="utf-8",
    )
    poses = split_pose_pdbqt(source, tmp_path / "poses", basename="lig__target")
    assert [p.name for p in poses] == ["lig__target_pose1.pdbqt", "lig__target_pose2.pdbqt"]
    assert "-7.1" in poses[0].read_text()
    assert "-6.4" in poses[1].read_text()
    assert "MODEL" not in poses[0].read_text()


def test_an_output_with_no_model_record_is_a_single_pose(tmp_path: Path) -> None:
    """A --score_only or --local_only run writes one pose with no MODEL wrapper."""
    source = tmp_path / "single.pdbqt"
    source.write_text(
        "ATOM      1  C   UNL     1       1.000   1.000   1.000  1.00  0.00     0.000 C\n",
        encoding="utf-8",
    )
    poses = split_pose_pdbqt(source, tmp_path / "poses", basename="lig__target")
    assert len(poses) == 1


def test_max_poses_limits_what_is_written(tmp_path: Path) -> None:
    source = tmp_path / "out.pdbqt"
    source.write_text(
        "".join(
            f"MODEL {i}\nATOM      1  C   UNL     1       {i}.000   1.000   1.000  1.00  0.00"
            f"     0.000 C\nENDMDL\n"
            for i in range(1, 6)
        ),
        encoding="utf-8",
    )
    assert len(split_pose_pdbqt(source, tmp_path / "p", basename="l__t", max_poses=2)) == 2


def test_an_empty_or_atomless_output_is_an_error_not_an_empty_list(tmp_path: Path) -> None:
    empty = tmp_path / "empty.pdbqt"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(PoseExportError, match="empty"):
        split_pose_pdbqt(empty, tmp_path / "p", basename="l__t")

    atomless = tmp_path / "atomless.pdbqt"
    atomless.write_text("MODEL 1\nREMARK nothing here\nENDMDL\n", encoding="utf-8")
    with pytest.raises(PoseExportError, match="atom record"):
        split_pose_pdbqt(atomless, tmp_path / "p2", basename="l__t")


def test_a_pose_is_rebuilt_through_meeko_not_by_atom_index(tmp_path: Path) -> None:
    """Meeko merges non-polar hydrogens, so index-matching would misplace coordinates.

    Aspirin reaches the engine as 13 atom records and must come back as the full molecule with
    its hydrogens and its formal charge. The atom counts differing is the whole point: a
    coordinate transplant by index would have put a hydrogen's position on a carbon for every
    ligand with a methyl group, silently, and the pose would still have looked like a molecule.
    """
    pdbqt, source_mol = _meeko_pdbqt(ASPIRIN_ANION, tmp_path / "lig.pdbqt")
    atom_records = sum(
        1 for line in pdbqt.read_text().splitlines() if line.startswith(("ATOM", "HETATM"))
    )
    assert atom_records < source_mol.GetNumAtoms(), (
        "this test is only meaningful while Meeko merges non-polar hydrogens"
    )

    sdf = pose_pdbqt_to_sdf(pdbqt, tmp_path / "pose.sdf")
    rebuilt = next(iter(Chem.SDMolSupplier(str(sdf), removeHs=False)))
    assert rebuilt is not None
    assert rebuilt.GetNumAtoms() == source_mol.GetNumAtoms()
    assert Chem.GetFormalCharge(rebuilt) == Chem.GetFormalCharge(source_mol)
    assert rebuilt.GetNumConformers() == 1


def test_a_pdbqt_without_a_meeko_record_is_refused_rather_than_guessed(tmp_path: Path) -> None:
    """Bond orders are not recoverable from PDBQT atom types, so they are not invented."""
    pytest.importorskip("meeko", reason="meeko is part of the docking extra")
    stranger = tmp_path / "obabel_style.pdbqt"
    stranger.write_text(
        "ATOM      1  C   UNL     1       1.000   1.000   1.000  1.00  0.00     0.000 C\n"
        "ATOM      2  O   UNL     1       2.200   1.000   1.000  1.00  0.00     0.000 OA\n",
        encoding="utf-8",
    )
    with pytest.raises(PoseExportError):
        pose_pdbqt_to_sdf(stranger, tmp_path / "pose.sdf")


def test_a_pose_without_an_sdf_keeps_its_pdbqt_and_the_reason(tmp_path: Path) -> None:
    """Losing the SDF narrows what Stage 2 can do for a pose; it does not remove the pose."""
    pytest.importorskip("meeko", reason="meeko is part of the docking extra")
    source = tmp_path / "out.pdbqt"
    source.write_text(
        "MODEL 1\n"
        "ATOM      1  C   UNL     1       1.000   1.000   1.000  1.00  0.00     0.000 C\n"
        "ENDMDL\n",
        encoding="utf-8",
    )
    retained = retain_poses(
        source, tmp_path / "poses", ligand="mystery", target="TARGET_A", write_sdf=True
    )
    assert len(retained) == 1
    assert retained[0].pose_pdbqt.exists()
    assert retained[0].pose_sdf is None
    assert retained[0].sdf_unavailable_reason


# -------------------------------------------------------------- orthogonal rescoring
def test_score_only_output_is_parsed_into_its_terms() -> None:
    text = (
        "Estimated Free Energy of Binding   : -7.123 (kcal/mol) [=(1)+(2)+(3)-(4)]\n"
        "(1) Final Intermolecular Energy    : -8.456 (kcal/mol)\n"
        "(2) Final Total Internal Energy    : 0.734 (kcal/mol)\n"
        "(3) Torsional Free Energy          : 1.333 (kcal/mol)\n"
        "(4) Unbound System's Energy        : 0.734 (kcal/mol)\n"
    )
    terms = parse_score_only_output(text)
    assert terms["rescored_dg_kcal_mol"] == pytest.approx(-7.123)
    assert terms["intermolecular_kcal_mol"] == pytest.approx(-8.456)
    assert terms["torsional_kcal_mol"] == pytest.approx(1.333)


def test_a_term_that_was_not_printed_is_absent_rather_than_zero() -> None:
    """Zero is a legitimate energy, so it must never stand in for a missing one."""
    terms = parse_score_only_output("Estimated Free Energy of Binding : -5.0 (kcal/mol)\n")
    assert terms == {"rescored_dg_kcal_mol": pytest.approx(-5.0)}
    assert "intermolecular_kcal_mol" not in terms


def test_output_with_no_affinity_yields_no_terms() -> None:
    assert parse_score_only_output("Vina runtime error: Grid box dimensions must be > 0") == {}


def test_ad4_is_refused_without_maps_rather_than_failing_per_pose(tmp_path: Path) -> None:
    """AutoDock Vina answers '--scoring ad4' with 'No receptor allowed'.

    AD4 scores against AutoGrid affinity maps, not against a receptor structure, and AutoGrid
    is not in the Vina distribution, not on PyPI and not installed here. Offering ad4 as a
    drop-in rescorer would produce one error per pose in a campaign, so the stage refuses once
    and says why.
    """
    results = rescore_poses_with(
        [
            {
                "ligand": "aspirin", "target": "TARGET_A", "pose_rank": 1,
                "docking_dg_kcal_mol": -7.1,
                "receptor_pdbqt": str(tmp_path / "receptor.pdbqt"),
                "pose_pdbqt": str(tmp_path / "pose.pdbqt"),
            }
        ],
        scoring_functions=("ad4",),
    )
    assert len(results) == 1
    row = results[0].as_dict()
    assert row["status"] == "skipped"
    assert row["rescored_dg_kcal_mol"] is None
    assert "AutoGrid" in row["reason"]
    assert row["provenance"] == "NOT_APPLICABLE"


def test_ad4_is_refused_the_same_way_on_a_machine_without_vina(tmp_path: Path) -> None:
    """The refusal is a fact about the request, so a missing binary must not mask it.

    Checked the other way round, a machine without Vina reports the missing binary for an
    ad4 call that could never have run even with it, and installing Vina turns a clear
    refusal into a second, different one. CI is exactly that machine.
    """
    results = rescore_poses_with(
        [
            {
                "ligand": "aspirin", "target": "TARGET_A", "pose_rank": 1,
                "docking_dg_kcal_mol": -7.1,
                "receptor_pdbqt": str(tmp_path / "receptor.pdbqt"),
                "pose_pdbqt": str(tmp_path / "pose.pdbqt"),
            }
        ],
        scoring_functions=("ad4",),
        binary=tmp_path / "no-vina-here",
    )
    assert results[0].status == "skipped"
    assert "AutoGrid" in results[0].reason
    assert "not found" not in results[0].reason


def test_an_unknown_scoring_function_is_refused_before_any_work() -> None:
    assert "vinardo" in RESCORING_FUNCTIONS
    with pytest.raises(ValueError, match="unknown scoring function"):
        rescore_poses_with([], scoring_functions=("made_up",))


def test_rescoring_unavailable_is_an_error_type_callers_can_catch() -> None:
    assert issubclass(RescoringUnavailable, RuntimeError)


def test_a_pose_without_files_keeps_its_row_with_the_reason() -> None:
    results = rescore_poses_with(
        [
            {
                "ligand": "chitosan repeat unit", "target": "MMP1", "pose_rank": 1,
                "docking_dg_kcal_mol": -5.5,
            }
        ],
        scoring_functions=("vinardo",),
    )
    assert len(results) == 1
    assert results[0].status == "skipped"
    assert results[0].rescored_dg_kcal_mol is None
    assert "not retained" in results[0].reason


def test_a_missing_binary_blocks_the_rest_without_re_running_it(tmp_path: Path) -> None:
    """One environmental failure is reported against every remaining pose, not retried."""
    entries = [
        {
            "ligand": f"ligand{i}", "target": "TARGET_A", "pose_rank": 1,
            "docking_dg_kcal_mol": -5.0,
            "receptor_pdbqt": str(tmp_path / "r.pdbqt"),
            "pose_pdbqt": str(tmp_path / "p.pdbqt"),
        }
        for i in range(3)
    ]
    results = rescore_poses_with(
        entries, scoring_functions=("vinardo",), binary=tmp_path / "not-a-binary"
    )
    assert len(results) == 3
    assert all(r.status == "skipped" for r in results)
    assert all("not found" in r.reason for r in results)


def test_disagreement_between_scoring_functions_is_reported_as_the_finding() -> None:
    from insilico_derm.docking.rescoring import RescoringResult

    agreeing = RescoringResult(
        ligand="a", target="T", pose_rank=1, docking_dg_kcal_mol=-7.0,
        scoring_function="vinardo", rescored_dg_kcal_mol=-7.4,
    )
    disagreeing = RescoringResult(
        ligand="b", target="T", pose_rank=1, docking_dg_kcal_mol=-7.0,
        scoring_function="vinardo", rescored_dg_kcal_mol=-2.1,
    )
    messages = rescoring_warnings([agreeing, disagreeing], disagreement_kcal_mol=2.0)
    assert len(messages) == 1
    assert "b at T" in messages[0]
    assert "property of the function" in messages[0]


def test_the_rescoring_table_reports_the_delta_against_the_docking_score() -> None:
    from insilico_derm.docking.rescoring import RescoringResult

    frame = rescoring_frame(
        [
            RescoringResult(
                ligand="a", target="T", pose_rank=1, docking_dg_kcal_mol=-7.0,
                scoring_function="vinardo", rescored_dg_kcal_mol=-6.0,
            )
        ]
    )
    assert frame.loc[0, "delta_vs_docking_kcal_mol"] == pytest.approx(1.0)
    assert frame.loc[0, "provenance"] == "VINA_DOCKING"


@pytest.mark.skipif(
    not Path(Path.home() / ".insilico-derm" / "bin" / "vina").exists(),
    reason="the Vina binary is not installed here; run 'insilico-derm install-deps'",
)
def test_vinardo_scores_a_real_pose_against_a_real_receptor(tmp_path: Path) -> None:
    """End-to-end against the binary, where it is present: the parse has to match the output."""
    import shutil
    import subprocess

    from insilico_derm.docking.rescoring import score_pose

    obabel = shutil.which("obabel")
    if obabel is None:
        pytest.skip("Open Babel is needed to write the receptor PDBQT")

    peptide = Chem.AddHs(Chem.MolFromSequence("AGAGA"))
    assert AllChem.EmbedMolecule(peptide, randomSeed=5) == 0
    AllChem.MMFFOptimizeMolecule(peptide)
    receptor_pdb = tmp_path / "receptor.pdb"
    Chem.MolToPDBFile(Chem.RemoveHs(peptide), str(receptor_pdb))
    receptor_pdbqt = tmp_path / "receptor.pdbqt"
    subprocess.run(
        [obabel, str(receptor_pdb), "-O", str(receptor_pdbqt), "-p", "7.4", "-xr"],
        capture_output=True, check=False, timeout=300,
    )
    if not receptor_pdbqt.exists() or receptor_pdbqt.stat().st_size == 0:
        pytest.skip("the receptor PDBQT could not be written")

    pose, _ = _meeko_pdbqt(ASPIRIN_ANION, tmp_path / "pose.pdbqt")
    terms = score_pose(receptor_pdbqt, pose, scoring="vinardo")
    assert "rescored_dg_kcal_mol" in terms
    assert isinstance(terms["rescored_dg_kcal_mol"], float)


# ------------------------------------------------------------------ pose plausibility
def test_the_dock_config_requires_a_receptor() -> None:
    with pytest.raises(ValueError, match="receptor structure is required"):
        check_pose("pose.sdf", receptor=None, config="dock")


def test_an_unknown_check_config_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown pose-check config"):
        check_pose("pose.sdf", config="whatever")


def test_a_pose_without_an_sdf_is_skipped_with_the_export_reason() -> None:
    results = check_poses(
        [
            {
                "ligand": "a", "target": "T", "pose_rank": 1,
                "sdf_unavailable_reason": "meeko could not rebuild a molecule",
            }
        ]
    )
    assert results[0].status == "skipped"
    assert "meeko could not rebuild" in results[0].reason
    assert results[0].as_dict()["pose_plausible"] is False


def test_receptor_relative_checks_are_skipped_without_the_receptor(tmp_path: Path) -> None:
    results = check_poses(
        [{"ligand": "a", "target": "T", "pose_rank": 1, "pose_sdf": str(tmp_path / "p.sdf")}],
        config="dock",
    )
    assert results[0].status == "skipped"
    assert "prepared receptor" in results[0].reason


def test_an_interpenetrating_pose_fails_and_keeps_its_score(tmp_path: Path) -> None:
    """The failure mode a score-driven funnel is most likely to promote.

    A ligand placed inside its receptor can score well *because* of the overlap, so the check
    has to catch it; and the pose keeps its row and its score, because hiding it would hide a
    defect in the box or the receptor preparation behind a shorter table.
    """
    if not posebusters_available():
        pytest.skip("posebusters is part of the docking extra")
    warnings.filterwarnings("ignore")
    import numpy as np

    peptide = Chem.AddHs(Chem.MolFromSequence("AGAGA"))
    assert AllChem.EmbedMolecule(peptide, randomSeed=5) == 0
    AllChem.MMFFOptimizeMolecule(peptide)
    peptide = Chem.RemoveHs(peptide)
    receptor_pdb = tmp_path / "receptor.pdb"
    Chem.MolToPDBFile(peptide, str(receptor_pdb))

    ligand = Chem.AddHs(Chem.MolFromSmiles("CC(=O)[O-]"))
    assert AllChem.EmbedMolecule(ligand, randomSeed=7) == 0
    AllChem.MMFFOptimizeMolecule(ligand)
    conformer = ligand.GetConformer()
    centre = np.asarray(peptide.GetConformer().GetPositions()).mean(axis=0)
    ligand_centre = np.asarray(conformer.GetPositions()).mean(axis=0)
    for index in range(ligand.GetNumAtoms()):
        moved = np.asarray(conformer.GetAtomPosition(index)) - ligand_centre + centre
        conformer.SetAtomPosition(index, moved.tolist())
    pose_sdf = tmp_path / "pose.sdf"
    writer = Chem.SDWriter(str(pose_sdf))
    writer.write(ligand)
    writer.close()

    passed, failed, _warnings, n_checks = check_pose(
        pose_sdf, receptor=receptor_pdb, config="dock"
    )
    assert n_checks > 10
    assert not passed, "a ligand sitting inside the receptor must not pass the dock checks"
    assert failed
    assert set(failed) <= BLOCKING_CHECKS

    results = check_poses(
        [
            {
                "ligand": "acetate", "target": "PEPTIDE", "pose_rank": 1,
                "pose_sdf": str(pose_sdf), "receptor_pdb": str(receptor_pdb),
            }
        ]
    )
    frame = pose_quality_frame(results)
    assert bool(frame.loc[0, "pose_plausible"]) is False
    assert frame.loc[0, "failed_checks"] != "none"
    message = pose_quality_warnings(results)[0]
    assert "should not be read as an affinity estimate" in message


def test_a_clean_ligand_passes_the_molecule_only_checks(tmp_path: Path) -> None:
    if not posebusters_available():
        pytest.skip("posebusters is part of the docking extra")
    warnings.filterwarnings("ignore")
    mol = Chem.AddHs(Chem.MolFromSmiles(ASPIRIN_ANION))
    assert AllChem.EmbedMolecule(mol, randomSeed=1) == 0
    AllChem.MMFFOptimizeMolecule(mol)
    pose_sdf = tmp_path / "clean.sdf"
    writer = Chem.SDWriter(str(pose_sdf))
    writer.write(mol)
    writer.close()
    passed, failed, _warn, _n = check_pose(pose_sdf, config="mol")
    assert passed, f"a minimised aspirin anion should pass the ligand checks; failed {failed}"


def test_pose_checks_report_when_nothing_was_checked() -> None:
    results = check_poses([{"ligand": "a", "target": "T", "pose_rank": 1}])
    messages = pose_quality_warnings(results)
    assert any("nothing here rules out a geometry that cannot exist" in m for m in messages)


def test_pose_check_unavailable_is_an_error_type_callers_can_catch() -> None:
    assert issubclass(PoseCheckUnavailable, RuntimeError)


# ------------------------------------------------------------------ CNN pose scoring
def test_gnina_output_is_parsed_into_per_pose_blocks() -> None:
    poses = parse_gnina_output(
        (FIXTURES / "two_blocks__TARGET_B.gnina.txt").read_text(encoding="utf-8")
    )
    assert len(poses) == 2
    assert poses[0]["cnn_score"] == pytest.approx(0.66315)
    assert poses[1]["cnn_score"] == pytest.approx(0.41208)
    assert poses[0]["cnn_affinity_pk"] > poses[1]["cnn_affinity_pk"]


def test_a_quantity_gnina_did_not_print_is_absent_rather_than_zero() -> None:
    """Zero is a legitimate CNNscore, CNNvariance and affinity, so it cannot be a default."""
    poses = parse_gnina_output(
        (FIXTURES / "partial__TARGET_B_pose1.gnina.txt").read_text(encoding="utf-8")
    )
    assert len(poses) == 1
    assert "cnn_score" in poses[0]
    assert "cnn_variance" not in poses[0]


def test_output_with_no_scores_parses_to_nothing() -> None:
    assert parse_gnina_output("gnina: command not found") == []


def test_a_fixture_result_is_marked_as_not_computed_here() -> None:
    """A stand-in value must never read as a prediction about the pose."""
    results = rescore_poses_cnn(
        [
            {
                "ligand": "high_confidence", "target": "TARGET_A", "pose_rank": 1,
                "docking_dg_kcal_mol": -7.1,
            }
        ],
        fixture_dir=FIXTURES,
    )
    assert len(results) == 1
    row = results[0].as_dict()
    assert row["result_source"] == "fixture"
    assert row["cnn_score"] == pytest.approx(0.7841, abs=1e-4)
    assert row["cnn_affinity_pk"] == pytest.approx(6.216, abs=1e-3)
    assert row["provenance"] == "GNINA_RESCORED"
    messages = gnina_warnings(results)
    assert any("not a prediction about these poses" in m for m in messages)


def test_a_low_cnn_pose_score_is_called_out_without_touching_the_docking_score() -> None:
    results = rescore_poses_cnn(
        [
            {
                "ligand": "low_confidence", "target": "TARGET_A", "pose_rank": 1,
                "docking_dg_kcal_mol": -6.0,
            }
        ],
        fixture_dir=FIXTURES,
    )
    frame = gnina_frame(results)
    assert frame.loc[0, "cnn_score"] == pytest.approx(0.2194, abs=1e-4)
    assert frame.loc[0, "docking_dg_kcal_mol"] == pytest.approx(-6.0)
    message = next(m for m in gnina_warnings(results) if "pose score" in m)
    assert "what is in question is the pose, not the arithmetic" in message


def test_a_missing_fixture_blocks_only_its_own_pose() -> None:
    """One absent stand-in must not take the rest of the campaign with it."""
    results = rescore_poses_cnn(
        [
            {
                "ligand": "high_confidence", "target": "TARGET_A", "pose_rank": 1,
                "docking_dg_kcal_mol": -7.1,
            },
            {
                "ligand": "nothing_here", "target": "TARGET_A", "pose_rank": 1,
                "docking_dg_kcal_mol": -4.0,
            },
            {
                "ligand": "low_confidence", "target": "TARGET_A", "pose_rank": 1,
                "docking_dg_kcal_mol": -6.0,
            },
        ],
        fixture_dir=FIXTURES,
    )
    assert [r.status for r in results] == ["ok", "skipped", "ok"]
    assert "no stand-in gnina output" in results[1].reason


def test_a_missing_binary_blocks_every_remaining_pose(tmp_path: Path) -> None:
    entries = [
        {"ligand": f"l{i}", "target": "T", "pose_rank": 1, "docking_dg_kcal_mol": -5.0,
         "pose_pdbqt": str(tmp_path / "p.pdbqt"), "receptor_pdbqt": str(tmp_path / "r.pdbqt")}
        for i in range(3)
    ]
    results = rescore_poses_cnn(entries, binary=tmp_path / "no-such-gnina")
    assert all(r.status == "skipped" for r in results)
    assert all(r.cnn_score is None for r in results)


def test_gnina_is_never_fetched_automatically() -> None:
    """It is a several-hundred-megabyte CUDA build; nothing here may download it."""
    with pytest.raises(GninaUnavailable, match="does not install it"):
        resolve_gnina_binary("definitely-not-installed-gnina")


def test_refinement_is_available_but_rescore_is_the_default() -> None:
    """Refinement moves the pose, which would make the result a different geometry."""
    assert "rescore" in CNN_SCORING_MODES
    assert "refinement" in CNN_SCORING_MODES
    import inspect

    assert inspect.signature(rescore_poses_cnn).parameters["cnn_scoring"].default == "rescore"


# --------------------------------------------------------------- provenance vocabulary
def test_the_cnn_and_solvated_tags_are_separate_claims() -> None:
    """A CNN pose score and an implicit-solvent energy must not share a provenance tag."""
    assert "GNINA_RESCORED" in PROVENANCE_TAGS
    assert "RESCORED_SOLVATED" in PROVENANCE_TAGS
    assert "GNINA_RESCORED" != "RESCORED_SOLVATED"


def test_confirmation_is_not_smuggled_into_the_provenance_vocabulary() -> None:
    """Provenance says where a number came from; how far it was confirmed is another axis.

    A triaged docking row needs both at once, which a single tag per row cannot express, so
    TRIAGE_ONLY belongs on its own column and never here.
    """
    for forbidden in ("TRIAGE_ONLY", "STAGE2_CONFIRMED", "STAGE3_CONFIRMED", "MEASURED"):
        assert forbidden not in PROVENANCE_TAGS


def test_no_vendor_name_is_baked_into_a_qsar_tag() -> None:
    """One QSAR_IMPORTED tag plus source columns, so another tool needs no new tag."""
    assert "QSAR_IMPORTED" in PROVENANCE_TAGS
    assert not [t for t in PROVENANCE_TAGS if "OPERA" in t or "VEGA" in t or "TOOLBOX" in t]


# ------------------------------------- implicit solvent, now that poses reach it
def test_solvation_is_reported_beside_the_docking_score_not_instead_of_it() -> None:
    """Both numbers stay in the table, because they answer the same question differently."""
    from insilico_derm.docking.solvation import SolvationResult, solvation_frame

    frame = solvation_frame(
        [
            SolvationResult(
                ligand="salicylate", target="XO", pose_rank=1, vina_dg_kcal_mol=-7.14,
                backend="openmm_gbsa", solvent_model="OBC2",
                rescored_dg_kcal_mol=-12.4, nonbonded_kcal_mol=-20.1,
                solvation_kcal_mol=7.7, valence_residual_kcal_mol=0.0,
                minimised=True, status="ok",
            )
        ]
    )
    assert frame.loc[0, "vina_dg_kcal_mol"] == pytest.approx(-7.14)
    assert frame.loc[0, "rescored_dg_kcal_mol"] == pytest.approx(-12.4)
    assert frame.loc[0, "provenance"] == "RESCORED_SOLVATED"


def test_a_pose_without_an_sdf_is_skipped_rather_than_rescored(tmp_path: Path) -> None:
    """Stage 2 writes the SDF; without it there is nothing to parameterise."""
    from insilico_derm.docking.solvation import rescore_poses

    results = rescore_poses(
        [
            {
                "ligand": "a", "target": "T", "pose_rank": 1, "dg_kcal_mol": -7.0,
                "receptor_pdb": str(tmp_path / "receptor.pdb"), "ligand_sdf": None,
            }
        ],
        backend="openmm_gbsa",
    )
    assert results[0].status == "skipped"
    assert results[0].rescored_dg_kcal_mol is None
    assert "pose" in results[0].reason


def test_a_charged_species_with_no_rescoring_says_what_the_score_omits() -> None:
    from insilico_derm.docking.solvation import SolvationResult, solvation_warnings

    disabled = SolvationResult(
        ligand="salicylate", target="XO", pose_rank=1, vina_dg_kcal_mol=-7.14,
        backend="none", status="disabled",
    )
    message = solvation_warnings([disabled], charged=["salicylate"])[0]
    assert "no explicit electrostatic or desolvation term" in message


def test_solvated_disagreement_is_reported_as_a_ranking_caveat() -> None:
    from insilico_derm.docking.solvation import SolvationResult, solvation_warnings

    result = SolvationResult(
        ligand="a", target="T", pose_rank=1, vina_dg_kcal_mol=-7.0,
        backend="openmm_gbsa", solvent_model="OBC2", rescored_dg_kcal_mol=-1.0,
        status="ok",
    )
    messages = solvation_warnings([result], charged=[])
    assert messages
    assert "not robust to the choice of scoring function" in messages[0]


def test_a_retained_pose_carries_through_to_an_implicit_solvent_number(
    tmp_path: Path,
) -> None:
    """The handoff Phase 0 could not make: split a pose, write its SDF, rescore it.

    Until the docking run kept the posed ligand on disk, this stage could never run from the
    pipeline, so it is exercised here over the same path the pipeline now takes - Meeko PDBQT
    to pose SDF to a three-point interaction energy, with the bonded terms cancelling exactly.
    """
    pytest.importorskip("openmm", reason="openmm is part of the solvation extra")
    warnings.filterwarnings("ignore")
    from insilico_derm.docking.solvation import rescore_poses

    peptide = Chem.AddHs(Chem.MolFromSequence("AGAGA"))
    assert AllChem.EmbedMolecule(peptide, randomSeed=5) == 0
    AllChem.MMFFOptimizeMolecule(peptide)
    receptor_pdb = tmp_path / "receptor.pdb"
    Chem.MolToPDBFile(Chem.RemoveHs(peptide), str(receptor_pdb))

    pdbqt, _ = _meeko_pdbqt("CC(=O)[O-]", tmp_path / "pose.pdbqt", seed=3)
    retained = retain_poses(
        pdbqt, tmp_path / "poses", ligand="acetate", target="PEPTIDE", write_sdf=True
    )
    assert retained[0].pose_sdf is not None, "Stage 2 must write the SDF solvation needs"

    results = rescore_poses(
        [
            {
                "ligand": "acetate", "target": "PEPTIDE", "pose_rank": 1,
                "dg_kcal_mol": -4.2,
                "receptor_pdb": str(receptor_pdb),
                "ligand_sdf": str(retained[0].pose_sdf),
            }
        ],
        backend="openmm_gbsa",
        work_dir=tmp_path / "solvation",
    )
    assert len(results) == 1
    result = results[0]
    if result.status != "ok":
        # Without a conda-installed openmmforcefields, Amber cannot type an arbitrary small
        # molecule. The handoff still has to be demonstrably intact: the stage must name that
        # cause rather than report the pose as the problem or invent a number.
        assert "openmmforcefields" in result.reason
        assert "Nothing is wrong with the pose" in result.reason
        assert result.rescored_dg_kcal_mol is None
        pytest.skip("openmmforcefields is conda-only; the ligand cannot be typed here")
    assert result.rescored_dg_kcal_mol is not None
    assert result.valence_residual_kcal_mol == pytest.approx(0.0, abs=1e-3), (
        "the bonded terms must cancel in the three-point difference, or the number is not "
        "an interaction energy"
    )
    assert result.vina_dg_kcal_mol == pytest.approx(-4.2), "the raw score must survive intact"
