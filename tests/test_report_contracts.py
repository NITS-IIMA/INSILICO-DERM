"""Contract tests for the report bundle, and regressions for the review findings.

These assert on physics and on schema, not on exact numbers: a pose whose atoms interpenetrate
the receptor, a table with ``_x``/``_y`` columns, or a caveat rendered with literal asterisks are
all defects that no amount of plausible-looking output makes acceptable.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem

from insilico_derm.chem.pocket import define_box
from insilico_derm.docking.interactions import (
    CLASH_MAX,
    HBOND_MAX,
    HBOND_MIN,
    HYDROPHOBIC_MIN,
    fingerprint_pose,
)
from insilico_derm.docking.mock import MIN_CONTACT_A, MockEngine, _relieve_clashes
from insilico_derm.reporting.report import _inline_markdown_to_html
from insilico_derm.reporting.tables import CAVEATS
from insilico_derm.stats.correlation import MIN_EF_CUTOFF_COMPOUNDS, classification_metrics

#: Grid-box geometry legitimately uses these names; they are not merge artefacts.
GEOMETRY_SUFFIX_COLUMNS = {
    "center_x", "center_y", "center_z", "size_x", "size_y", "size_z",
    "ligand_center_x", "ligand_center_y", "ligand_center_z",
}


# ------------------------------------------------------------------ pose physics


def test_relieve_clashes_separates_overlapping_atoms() -> None:
    """A ligand dropped on top of receptor atoms must be pushed out, not left interpenetrating."""
    rec = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    lig = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]])  # sitting directly on the receptor
    centre = np.zeros(3)
    half = np.full(3, 30.0)

    moved, remaining = _relieve_clashes(lig, rec, centre, half)
    assert remaining == 0
    dist = np.linalg.norm(moved[:, None, :] - rec[None, :, :], axis=2)
    assert dist.min() >= MIN_CONTACT_A - 1e-6


def test_relieve_clashes_is_a_rigid_body_move() -> None:
    """Internal geometry must be preserved: this relieves overlap, it does not minimise."""
    rng = np.random.default_rng(7)
    lig = rng.normal(size=(9, 3))
    rec = rng.normal(scale=0.5, size=(20, 3))
    before = np.linalg.norm(lig[:, None, :] - lig[None, :, :], axis=2)

    moved, _ = _relieve_clashes(lig, rec, np.zeros(3), np.full(3, 40.0))
    after = np.linalg.norm(moved[:, None, :] - moved[None, :, :], axis=2)
    assert np.allclose(before, after, atol=1e-9)


def test_mock_poses_are_physically_plausible(small_ligands, tnf_receptor) -> None:
    """The headline regression: no sub-angstrom contacts, no implausible H-bond counts."""
    engine = MockEngine()
    box = define_box(tnf_receptor, mode="auto_pocket")

    for ligand in small_ligands:
        result = engine.dock(
            ligand, tnf_receptor, box, work_dir=Path("/tmp"), seed=11, num_modes=3
        )
        for pose in result.poses:
            fp = fingerprint_pose(pose, tnf_receptor, ligand.mol, ligand_name=ligand.name)
            summary = fp.summary()

            assert summary["n_clashes"] == 0, (
                f"{ligand.name}: pose {pose.rank} still interpenetrates the receptor"
            )
            if summary["n_hbonds"]:
                assert summary["hbond_min_distance_a"] >= HBOND_MIN, (
                    f"{ligand.name}: {summary['hbond_min_distance_a']} A is a clash, "
                    f"not a hydrogen bond"
                )
                assert summary["hbond_min_distance_a"] <= HBOND_MAX
            # A drug-sized ligand cannot form dozens of hydrogen bonds at once; it has only so
            # many heteroatoms, each able to make a small number of contacts.
            heteroatoms = sum(
                1 for a in ligand.mol.GetAtoms() if a.GetSymbol() in ("N", "O", "S")
            )
            assert summary["n_hbonds"] <= max(6, 3 * heteroatoms), (
                f"{ligand.name}: {summary['n_hbonds']} hydrogen bonds for {heteroatoms} "
                f"heteroatoms is not physically possible"
            )


def test_fingerprint_records_a_clash_instead_of_a_fake_hbond(tnf_receptor) -> None:
    """A 0.2 A polar pair is interpenetration; it must never be counted as a hydrogen bond."""
    from insilico_derm.docking.base import Pose

    atom = tnf_receptor.atoms[0]
    overlapping = np.array([[atom.x + 0.2, atom.y, atom.z]])
    mol = Chem.AddHs(Chem.MolFromSmiles("O"))
    pose = Pose(rank=1, score=-5.0, coordinates=overlapping, elements=["O"])

    fp = fingerprint_pose(pose, tnf_receptor, mol, ligand_name="probe")
    summary = fp.summary()
    assert summary["n_clashes"] >= 1
    assert summary["pose_is_clashing"] is True
    assert summary["clash_min_distance_a"] < CLASH_MAX
    # The overlapping atom is recorded as a clash. Neighbouring receptor atoms at a normal
    # separation may still contribute real hydrogen bonds; what must never happen is one being
    # counted at an impossible distance.
    assert all(h["distance_a"] >= HBOND_MIN for h in fp.hbonds)
    assert all(c["ligand_atom_index"] == 0 for c in fp.clashes)


def test_interaction_lower_bounds_are_ordered() -> None:
    assert CLASH_MAX <= HBOND_MIN < HBOND_MAX
    assert HYDROPHOBIC_MIN > CLASH_MAX


# ------------------------------------------------------------------ grid box sanity


def test_explicit_centre_outside_the_structure_falls_back(tnf_receptor) -> None:
    """A site centre from a different crystal form points at empty space, not at a pocket.

    This is what produced a whole target's worth of zero-contact rows: the configured 2AZ5 site
    coordinates are ~80 A from the demo fixture, so every ligand was docked into vacuum.
    """
    box = define_box(tnf_receptor, mode="explicit", center=(-19.5, 74.5, 33.6))
    assert box.mode != "explicit", "an empty box must not be accepted silently"
    assert "fallback" in box.mode
    assert "outside this structure" in box.provenance
    assert box.lining_residues, "the fallback box must actually line up with the protein"


def test_explicit_centre_inside_the_structure_is_kept(tnf_receptor) -> None:
    box = define_box(tnf_receptor, mode="explicit", center=(0.0, 0.0, 0.0))
    assert box.mode == "explicit"
    assert box.center == (0.0, 0.0, 0.0)


# ------------------------------------------------------------------ HTML rendering


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("**bold** text", "<strong>bold</strong> text"),
        ("tagged `PREDICTED_MODEL` here", "tagged <code>PREDICTED_MODEL</code> here"),
        ("plain text", "plain text"),
        ("<script>x</script>", "&lt;script&gt;x&lt;/script&gt;"),
        ("**a** and **b**", "<strong>a</strong> and <strong>b</strong>"),
    ],
)
def test_inline_markdown_to_html(text, expected) -> None:
    assert _inline_markdown_to_html(text) == expected


def test_every_caveat_renders_without_literal_markup() -> None:
    for key, text in CAVEATS.items():
        rendered = _inline_markdown_to_html(text)
        assert "**" not in rendered, f"caveat {key!r} leaks literal asterisks into HTML"
        assert "`" not in rendered, f"caveat {key!r} leaks literal backticks into HTML"


# ------------------------------------------------------------------ bundle contracts


def test_report_html_is_a_single_document(pipeline_result) -> None:
    """One run must write exactly one HTML document, never two concatenated."""
    assert pipeline_result.report is not None
    text = Path(pipeline_result.report.html).read_text(encoding="utf-8")
    assert len(re.findall(r"<!doctype html", text, re.IGNORECASE)) == 1
    assert text.lower().count("</html>") == 1


def test_report_html_has_no_literal_markdown(pipeline_result) -> None:
    text = Path(pipeline_result.report.html).read_text(encoding="utf-8")
    body = text.split("<body>", 1)[-1]
    assert "**" not in body, "Markdown emphasis leaked into the rendered HTML"


def test_report_html_carries_the_mock_warning(pipeline_result) -> None:
    text = Path(pipeline_result.report.html).read_text(encoding="utf-8")
    assert "Mock engine" in text or "MOCK_DRY_RUN" in text


def test_no_table_has_merge_suffix_columns(pipeline_result) -> None:
    """``name_x``/``name_y`` means a silent merge collision and an ambiguous CSV."""
    offenders: dict[str, list[str]] = {}
    for name, frame in pipeline_result.tables.items():
        bad = [
            c for c in frame.columns
            if c.endswith(("_x", "_y")) and c not in GEOMETRY_SUFFIX_COLUMNS
        ]
        if bad:
            offenders[name] = bad
    assert not offenders, f"merge-suffixed columns: {offenders}"


def test_no_table_has_duplicate_columns(pipeline_result) -> None:
    for name, frame in pipeline_result.tables.items():
        duplicates = frame.columns[frame.columns.duplicated()].tolist()
        assert not duplicates, f"{name} has duplicate columns: {duplicates}"


def test_every_blank_reference_energy_is_explained(pipeline_result) -> None:
    """A blank ΔΔG must say which control was expected, never sit there unexplained."""
    matrix = pipeline_result.tables.get("docking_affinity_matrix")
    if matrix is None or matrix.empty:
        pytest.skip("no docking matrix in this run")
    missing = matrix[matrix["reference_dg_kcal_mol"].isna()]
    assert (missing["reference_status"] != "docked").all()
    assert missing["reference_status"].str.len().gt(0).all()
    present = matrix[matrix["reference_dg_kcal_mol"].notna()]
    assert (present["reference_status"] == "docked").all()


def test_interaction_table_reports_no_clashes(pipeline_result) -> None:
    """The whole demo run must be free of interpenetrating poses, not just a spot check."""
    fingerprints = pipeline_result.tables.get("interaction_fingerprints")
    if fingerprints is None or fingerprints.empty:
        pytest.skip("no fingerprints in this run")
    assert int(fingerprints["n_clashes"].sum()) == 0
    distances = fingerprints["hbond_min_distance_a"].dropna()
    if len(distances):
        assert distances.min() >= HBOND_MIN


def test_no_target_is_entirely_contact_free(pipeline_result) -> None:
    """A target where every ligand reports zero contacts means a misplaced box."""
    fingerprints = pipeline_result.tables.get("interaction_fingerprints")
    if fingerprints is None or fingerprints.empty:
        pytest.skip("no fingerprints in this run")
    per_target = fingerprints.groupby("target")["n_interacting_residues"].max()
    dead = per_target[per_target == 0].index.tolist()
    assert not dead, f"targets with no contacts for any ligand: {dead}"


# ------------------------------------------------------------------ statistics guards


def test_enrichment_is_withheld_on_a_panel_too_small_for_it() -> None:
    rng = np.random.default_rng(3)
    scores = rng.normal(-7, 1, size=24)
    labels = np.array([1] * 17 + [0] * 7)
    metrics = classification_metrics(scores, labels, bootstrap_iterations=50)

    assert metrics["ef_1pct"] is None, "EF on 0.24 of a compound is a step-function artefact"
    assert "ef_1pct not reported" in metrics["note"]
    assert metrics["auroc"] is not None, "AUROC is still computable and still reported"
    assert "class imbalance" in metrics["note"]


def test_enrichment_is_reported_when_the_panel_supports_it() -> None:
    rng = np.random.default_rng(5)
    n = 600
    scores = rng.normal(-7, 1, size=n)
    labels = (rng.random(n) < 0.3).astype(int)
    metrics = classification_metrics(scores, labels, bootstrap_iterations=50)

    assert metrics["ef_1pct"] is not None
    assert 0.01 * n >= MIN_EF_CUTOFF_COMPOUNDS


def test_small_sample_calibration_is_flagged_as_unreliable() -> None:
    from insilico_derm.skin_pharma.markers import CalibrationResult

    weak = CalibrationResult(
        marker="TNF_ALPHA", n=9, predictors=("a", "b", "c"),
        coefficients={"a": 1.0, "b": 1.0, "c": 1.0}, intercept=0.0,
        r2=0.92, r2_adjusted=0.87, rmse=3.0,
        spearman_rho=0.5, spearman_p=0.15, pearson_r=0.9,
    )
    assert weak.reliability == "UNRELIABLE"
    assert any("OVERFITTING RISK" in w for w in weak.warnings)
    assert any("not significant" in w for w in weak.warnings)
    assert "OVERFITTING" in weak.as_dict()["reliability_warnings"]

    strong = CalibrationResult(
        marker="ROS", n=60, predictors=("a", "b"),
        coefficients={"a": 1.0, "b": 1.0}, intercept=0.0,
        r2=0.80, r2_adjusted=0.79, rmse=3.0,
        spearman_rho=0.8, spearman_p=1e-6, pearson_r=0.9,
    )
    assert strong.reliability == "ADEQUATE"
    assert strong.warnings == []


# ------------------------------------------------------------------ alert regressions


@pytest.mark.parametrize(
    ("name", "smiles", "expected"),
    [
        # Electron-rich enediols and conjugated acids: not electrophiles, not Ames mutagens.
        ("Ascorbic acid", "OC[C@H](O)[C@H]1OC(=O)C(O)=C1O", False),
        ("3-O-ethyl ascorbic acid", "CCOC1=C(O)C(=O)O[C@@H]1[C@@H](O)CO", False),
        ("Ferulic acid", "COc1cc(/C=C/C(=O)O)ccc1O", False),
        # Genuine Michael acceptors must still fire.
        ("Acrolein", "C=CC=O", True),
        ("Methyl vinyl ketone", "CC(=O)C=C", True),
        ("Cinnamaldehyde", "O=C/C=C/c1ccccc1", True),
        ("Benzoquinone", "O=C1C=CC(=O)C=C1", True),
    ],
)
def test_ames_michael_alert_discriminates(name, smiles, expected) -> None:
    from insilico_derm.admet.predictors import predict_admet

    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None, name
    profile = predict_admet(mol, name=name)
    alerts = str(profile.get("ames_alerts", ""))
    assert ("AMES_MICHAEL" in alerts) is expected, f"{name}: {alerts}"


# --------------------------------------------------------------------------------------------
# Real-engine pose parsing. These two defects were invisible to the mock engine, which writes no
# explicit hydrogens and no AutoDock atom types, and both corrupted every real Vina run.
# --------------------------------------------------------------------------------------------

REAL_VINA_POSE = """MODEL 1
REMARK VINA RESULT:      -8.300      0.000      0.000
ATOM      1  C   UNL     1      10.000  10.000  10.000  0.00  0.00    +0.000 A
ATOM      2  O   UNL     1      11.400  10.000  10.000  0.00  0.00    -0.300 OA
ATOM      3  N   UNL     1      12.800  10.000  10.000  0.00  0.00    -0.200 NA
ATOM      4  H   UNL     1      13.800  10.000  10.000  0.00  0.00    +0.200 HD
ATOM      5  S   UNL     1      15.200  10.000  10.000  0.00  0.00    -0.100 SA
ENDMDL
"""


def test_autodock_types_are_normalised_to_elements() -> None:
    """A PDBQT types aromatic carbon "A" and acceptor oxygen "OA", not "C" and "O".

    Left unmapped, every oxygen in a real docked pose is invisible to hydrogen-bond detection
    and every aromatic carbon invisible to hydrophobic detection, because the element sets match
    on real symbols.
    """
    from insilico_derm.docking.base import autodock_type_to_element, poses_from_pdbqt

    poses = poses_from_pdbqt(REAL_VINA_POSE)
    assert len(poses) == 1
    assert poses[0].elements == ["C", "O", "N", "H", "S"]

    assert autodock_type_to_element("A") == "C"
    assert autodock_type_to_element("OA") == "O"
    assert autodock_type_to_element("NA") == "N"  # nitrogen acceptor, not sodium
    assert autodock_type_to_element("HD") == "H"
    assert autodock_type_to_element("SA") == "S"
    # A genuine element symbol must survive untouched, and so must an unknown token.
    assert autodock_type_to_element("ZN") == "ZN"
    assert autodock_type_to_element("Cl") == "CL"


def test_a_polar_hydrogen_near_an_acceptor_is_not_a_clash() -> None:
    """The distance a donated hydrogen sits at IS the hydrogen bond, not an overlap.

    Real engines write explicit polar hydrogens into their poses and the mock engine does not,
    so applying the 2.2 A heavy-atom clash cutoff to hydrogens reported a third of genuine Vina
    poses as clashing - every one of them because of a hydrogen bond behaving correctly.
    """
    import numpy as np
    from rdkit import Chem

    from insilico_derm.chem.receptor import Atom, Receptor
    from insilico_derm.docking.base import Pose
    from insilico_derm.docking.interactions import CLASH_MAX, fingerprint_pose

    # One receptor carbonyl oxygen, with the ligand hydrogen 2.0 A away: a textbook H-bond.
    receptor = Receptor(
        name="T",
        atoms=[
            Atom(serial=1, name="O", element="O", resname="SER", chain="A", resseq=60,
                 altloc="", icode="",
                 x=0.0, y=0.0, z=0.0, occupancy=1.0, bfactor=10.0, is_hetatm=False),
        ],
        qc=None,  # type: ignore[arg-type]
        cocrystal_ligands=[],
    )
    h_distance = 2.0
    assert h_distance < CLASH_MAX, "the test is meaningless unless the H is inside the cutoff"

    pose = Pose(
        rank=1,
        score=-7.0,
        coordinates=np.array([[h_distance, 0.0, 0.0]]),
        elements=["H"],
    )
    fp = fingerprint_pose(pose, receptor, Chem.MolFromSmiles("O"), ligand_name="L")
    assert fp.summary()["n_clashes"] == 0, "a donated hydrogen was reported as a steric clash"

    # The same geometry with a carbon in place of the hydrogen genuinely is interpenetration.
    heavy = Pose(rank=1, score=-7.0, coordinates=np.array([[h_distance, 0.0, 0.0]]),
                 elements=["C"])
    assert fingerprint_pose(heavy, receptor, Chem.MolFromSmiles("C"), ligand_name="L").summary()[
        "n_clashes"
    ] == 1
