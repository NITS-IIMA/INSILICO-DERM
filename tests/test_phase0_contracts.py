"""Contracts for the three modules that had no test coverage at all in 0.2.0.

Every test here pins a specific wrong behaviour that was found in the 0.2.0 tree rather than a
behaviour that was merely imagined. The speciation adapters reported themselves as available
while failing on every molecule; the solvation backend returned the absolute potential energy
of the complex where an interaction energy was documented; the dossier importers and the target
panel's redocking eligibility were never exercised at all.
"""

from __future__ import annotations

import csv
from pathlib import Path

import pytest
from rdkit import Chem

from insilico_derm.admet.dossiers import (
    import_derek,
    import_qsar_toolbox,
    import_sarah,
    load_dossiers,
    reconcile_with_local,
)
from insilico_derm.docking.solvation import (
    SOLVATION_BACKENDS,
    SolvationUnavailable,
    interaction_from_terms,
    rescore_poses,
)
from insilico_derm.prep_ion.adapters import (
    AdapterUnavailable,
    adapter_status,
    dimorphite_available,
    dimorphite_microstates,
    molscrub_available,
    molscrub_microstates,
)
from insilico_derm.prep_ion.runner import plan_speciation
from insilico_derm.skin_pharma.targets import load_target_panel

PROPIONIC_ACID = "CCC(=O)O"
PROPYLAMINE = "CCCN"


# --------------------------------------------------------------- speciation adapters
def _mol(smiles: str) -> Chem.Mol:
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None
    return mol


@pytest.mark.parametrize("backend", ["molscrub", "dimorphite_dl"])
def test_an_available_backend_can_actually_produce_a_state(backend: str) -> None:
    """Availability has to mean usability.

    Both backends previously passed an import check and then raised on every call, so the run
    fell back to the built-in estimator while ``doctor`` reported an external backend as ready.
    A backend that reports itself available must return at least one state for a molecule whose
    answer is not in question.
    """
    probe = {"molscrub": molscrub_available, "dimorphite_dl": dimorphite_available}[backend]
    produce = {
        "molscrub": molscrub_microstates, "dimorphite_dl": dimorphite_microstates
    }[backend]
    if not probe():
        pytest.skip(f"{backend} is not installed in this environment")
    states = produce(_mol(PROPIONIC_ACID), (7.4, 7.4))
    assert states, f"{backend} reported itself available but produced no microstate"


@pytest.mark.parametrize("backend", ["molscrub", "dimorphite_dl"])
def test_propionic_acid_is_deprotonated_at_ph_7_4(backend: str) -> None:
    """pKa 4.9 against pH 7.4 leaves one answer, so this is a backend smoke test with teeth."""
    probe = {"molscrub": molscrub_available, "dimorphite_dl": dimorphite_available}[backend]
    produce = {
        "molscrub": molscrub_microstates, "dimorphite_dl": dimorphite_microstates
    }[backend]
    if not probe():
        pytest.skip(f"{backend} is not installed in this environment")
    states = produce(_mol(PROPIONIC_ACID), (7.4, 7.4))
    charges = {state.formal_charge for state in states}
    assert charges == {-1}, (
        f"{backend} returned charges {sorted(charges)} for propionic acid at pH 7.4; the "
        f"carboxylate is the only state present at two pH units above the pKa"
    )
    assert all("[O-]" in state.smiles for state in states)


@pytest.mark.parametrize("backend", ["molscrub", "dimorphite_dl"])
def test_a_backend_state_carries_the_molecule_it_built(backend: str) -> None:
    """The writer takes the backend's own molecule, not a re-parse of its SMILES."""
    probe = {"molscrub": molscrub_available, "dimorphite_dl": dimorphite_available}[backend]
    produce = {
        "molscrub": molscrub_microstates, "dimorphite_dl": dimorphite_microstates
    }[backend]
    if not probe():
        pytest.skip(f"{backend} is not installed in this environment")
    states = produce(_mol(PROPYLAMINE), (7.4, 7.4))
    assert states
    for state in states:
        assert state.mol is not None
        assert Chem.GetFormalCharge(state.mol) == state.formal_charge


def test_a_microstate_molecule_is_not_written_into_a_table() -> None:
    """``mol`` is a handle for the writer, not a value for a report table."""
    from insilico_derm.prep_ion.speciation import Microstate

    state = Microstate(
        smiles="CCC(=O)[O-]", formal_charge=-1, population=1.0, ph=7.4,
        source="test", mol=_mol("CCC(=O)[O-]"),
    )
    assert "mol" not in state.as_dict()


def test_adapter_status_probes_rather_than_imports() -> None:
    """Whatever is installed, no backend may be reported ready without having produced a state."""
    by_name = {status.name: status for status in adapter_status()}
    for name, produce in (
        ("molscrub", molscrub_microstates), ("dimorphite_dl", dimorphite_microstates)
    ):
        if not by_name[name].available:
            continue
        assert produce(_mol(PROPIONIC_ACID), (7.4, 7.4))


def test_open_speciation_falls_through_to_the_builtin_and_says_so() -> None:
    """When no open backend answers, the fallback is recorded, not silent.

    The mode is asked for by name but the backend that answered is reported separately, which
    is the distinction that was missing: a run could claim ``dimorphite_enum`` while every
    number came from the internal estimator.
    """

    class _Ligand:
        name = "propionic acid"
        mol = _mol(PROPIONIC_ACID)

    plan = plan_speciation([_Ligand()], mode="open_speciation", ph=7.4, ph_window=(7.0, 7.6))
    assert plan.results["propionic acid"].dominant is not None
    answered = plan.backends_that_answered()
    assert answered, "the plan has to record which backend produced the dominant state"
    if "builtin_henderson_hasselbalch" in answered:
        assert any("built-in" in warning for warning in plan.warnings)


def test_an_uninstalled_backend_raises_rather_than_returning_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A missing backend is an :class:`AdapterUnavailable`, never an empty list.

    An empty list is indistinguishable from "this molecule has no ionisable group", so the run
    would record a speciation that never happened. The import is forced to fail here to
    exercise the path on a machine where the backend is installed.
    """
    import sys

    from insilico_derm.prep_ion import adapters

    monkeypatch.setitem(sys.modules, "molscrub", None)
    with pytest.raises(AdapterUnavailable, match="not installed"):
        molscrub_microstates(_mol(PROPIONIC_ACID), (7.4, 7.4))

    def refuse(name: str) -> object:
        raise ImportError(f"forced for the test: {name}")

    monkeypatch.setattr(adapters, "import_module", refuse)
    with pytest.raises(AdapterUnavailable, match="not installed"):
        dimorphite_microstates(_mol(PROPIONIC_ACID), (7.4, 7.4))


# ------------------------------------------------------------------ solvated rescoring
def _terms(total: float, nonbonded: float, solvation: float, valence: float) -> dict[str, float]:
    return {
        "total": total, "nonbonded": nonbonded, "solvation": solvation, "valence": valence
    }


def test_interaction_energy_is_a_three_point_difference() -> None:
    """The reported number is E(complex) - E(receptor) - E(ligand), not E(complex).

    0.2.0 returned the complex's absolute potential energy, of order 1e4 kcal/mol, which cannot
    be compared with a Vina score in magnitude or in sign even though the module documented the
    three-point formula and the report placed the two side by side.
    """
    energy = interaction_from_terms(
        _terms(-10.0, -25.0, 15.0, 38.1),
        _terms(-1.0, -5.0, 4.0, 25.4),
        _terms(-2.0, -4.0, 2.0, 12.7),
        minimised=True, receptor_atoms=1200, ligand_atoms=20,
    )
    assert energy.total == pytest.approx(-7.0)
    assert energy.nonbonded == pytest.approx(-16.0)
    assert energy.solvation == pytest.approx(9.0)
    assert energy.complex_energy == pytest.approx(-10.0)


def test_a_bonded_term_that_does_not_cancel_refuses_to_report_a_number() -> None:
    """Bonded terms cancel exactly when the complex is the receptor plus the ligand.

    A non-zero residual means the three single points were not taken over the same atoms, so
    their difference is not an interaction energy. Reporting it anyway is the failure this
    guard exists to prevent, and the tolerance is not one to loosen.
    """
    with pytest.raises(SolvationUnavailable, match="bonded terms did not cancel"):
        interaction_from_terms(
            _terms(-10.0, -25.0, 15.0, 38.1),
            _terms(-1.0, -5.0, 4.0, 25.4),
            _terms(-2.0, -4.0, 2.0, 9.0),
            minimised=True, receptor_atoms=1200, ligand_atoms=20,
        )


def test_the_valence_residual_is_reported_not_merely_checked() -> None:
    """The self-check travels with the number, so a reader can see it was made."""
    energy = interaction_from_terms(
        _terms(-10.0, -25.0, 15.0, 38.1),
        _terms(-1.0, -5.0, 4.0, 25.4),
        _terms(-2.0, -4.0, 2.0, 12.7),
        minimised=False, receptor_atoms=10, ligand_atoms=2,
    )
    row = energy.as_dict()
    assert "valence_residual_kcal_mol" in row
    assert row["minimised"] is False


def test_a_missing_term_is_refused_rather_than_defaulted() -> None:
    with pytest.raises(SolvationUnavailable, match="missing the solvation term"):
        interaction_from_terms(
            {"total": 1.0, "nonbonded": 1.0, "valence": 0.0},
            _terms(0.0, 0.0, 0.0, 0.0),
            _terms(0.0, 0.0, 0.0, 0.0),
            minimised=False, receptor_atoms=1, ligand_atoms=1,
        )


def test_the_removed_backend_is_not_offered_as_a_choice() -> None:
    """``amber_mmgbsa`` raised on every call in 0.2.0; it is gone, not left in the menu."""
    assert "amber_mmgbsa" not in SOLVATION_BACKENDS
    with pytest.raises(ValueError, match="unknown solvation backend"):
        rescore_poses([], backend="amber_mmgbsa")


def test_rescoring_switched_off_says_what_the_raw_score_omits() -> None:
    results = rescore_poses(
        [{"ligand": "chitosan lactate", "target": "MMP1", "pose_rank": 1, "dg_kcal_mol": -6.2}],
        backend="none",
    )
    assert len(results) == 1
    row = results[0].as_dict()
    assert row["status"] == "disabled"
    assert row["rescored_dg_kcal_mol"] is None
    assert "desolvation" in row["reason"]
    assert row["provenance"] == "NOT_APPLICABLE"


def test_a_pose_without_files_is_reported_with_its_reason_not_dropped() -> None:
    """A pose that cannot be rescored keeps its row. Dropping it would shorten the table
    silently and leave the reader to infer that every pose was rescored."""
    results = rescore_poses(
        [
            {"ligand": "salicylate", "target": "COX2", "pose_rank": 1, "dg_kcal_mol": -7.1},
            {"ligand": "lactate", "target": "COX2", "pose_rank": 1, "dg_kcal_mol": -4.0},
        ],
        backend="openmm_gbsa",
    )
    assert len(results) == 2
    for result in results:
        assert result.status == "skipped"
        assert result.rescored_dg_kcal_mol is None
        assert result.reason
        assert result.as_dict()["provenance"] == "NOT_APPLICABLE"


def test_an_unknown_solvent_model_is_refused_before_any_work() -> None:
    from insilico_derm.docking.solvation import _openmm_rescore, openmm_available

    if not openmm_available():
        pytest.skip("OpenMM is not installed in this environment")
    with pytest.raises(SolvationUnavailable, match="unknown implicit-solvent model"):
        _openmm_rescore(Path("receptor.pdb"), Path("ligand.sdf"), solvent_model="made_up")


def test_the_openmm_path_cancels_its_bonded_terms_on_a_real_force_field(
    tmp_path: Path,
) -> None:
    """End-to-end check of the force groups, the position split and the three single points.

    Two peptide chains are used rather than a protein and a small molecule, because the Amber
    force field can type both without a SMIRNOFF template generator - which is conda-only - so
    the geometry handling is exercised wherever the ``solvation`` extra is installed. The
    assertion is the one that cannot be satisfied by accident: bonded energy must cancel to
    numerical zero across the three systems, which is only true if the complex really was the
    two chains and the positions really were sliced at the right atom.
    """
    openmm_app = pytest.importorskip("openmm.app", reason="the solvation extra is not installed")
    from openmm import Vec3, unit

    from insilico_derm.docking.solvation import _single_point

    chains = []
    for sequence, seed, offset in (("AGAGA", 5, 0.0), ("GG", 11, 1.5)):
        mol = Chem.AddHs(Chem.MolFromSequence(sequence))
        from rdkit.Chem import AllChem

        assert AllChem.EmbedMolecule(mol, randomSeed=seed) == 0
        AllChem.MMFFOptimizeMolecule(mol)
        path = tmp_path / f"{sequence}.pdb"
        Chem.MolToPDBFile(Chem.RemoveHs(mol), str(path))
        chains.append((path, offset))

    forcefield = openmm_app.ForceField("amber14-all.xml", "implicit/obc2.xml")

    def prepared(path: Path, offset: float) -> tuple[object, object]:
        pdb = openmm_app.PDBFile(str(path))
        modeller = openmm_app.Modeller(pdb.topology, pdb.positions)
        hydrogens = [
            atom for atom in modeller.topology.atoms()
            if atom.element is not None and atom.element.symbol == "H"
        ]
        if hydrogens:
            modeller.delete(hydrogens)
        modeller.addHydrogens(forcefield)
        positions = modeller.positions
        if offset:
            shifted = [
                Vec3(v[0] + offset, v[1], v[2])
                for v in positions.value_in_unit(unit.nanometers)
            ]
            positions = unit.Quantity(shifted, unit.nanometers)
        return modeller.topology, positions

    receptor_topology, receptor_positions = prepared(*chains[0])
    ligand_topology, ligand_positions = prepared(*chains[1])
    n_receptor = receptor_topology.getNumAtoms()
    complex_modeller = openmm_app.Modeller(receptor_topology, receptor_positions)
    complex_modeller.add(ligand_topology, ligand_positions)
    positions = complex_modeller.positions

    def build(topology: object) -> object:
        return forcefield.createSystem(
            topology, nonbondedMethod=openmm_app.NoCutoff, constraints=None, rigidWater=False
        )

    energy = interaction_from_terms(
        _single_point(build(complex_modeller.topology), positions),
        _single_point(build(receptor_topology), positions[:n_receptor]),
        _single_point(build(ligand_topology), positions[n_receptor:]),
        minimised=False,
        receptor_atoms=n_receptor,
        ligand_atoms=ligand_topology.getNumAtoms(),
    )
    assert energy.valence_residual == pytest.approx(0.0, abs=1e-6)
    # The complex's absolute energy is orders of magnitude larger than the interaction, which
    # is precisely why returning it in place of the interaction was not a small error.
    assert abs(energy.complex_energy) > abs(energy.total)


# ----------------------------------------------------------------- dossier importers
def _write_csv(path: Path, rows: list[dict[str, str]]) -> Path:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_derek_and_sarah_exports_parse_into_the_same_shape(tmp_path: Path) -> None:
    derek = _write_csv(
        tmp_path / "derek.csv",
        [
            {
                "Name": "cinnamal", "Endpoint": "skin sensitisation",
                "Prediction": "PLAUSIBLE", "Alert": "alpha,beta-unsaturated aldehyde",
            }
        ],
    )
    sarah = _write_csv(
        tmp_path / "sarah.csv",
        [{"Name": "cinnamal", "Endpoint": "mutagenicity", "Prediction": "NEGATIVE"}],
    )
    derek_records = import_derek(derek)
    sarah_records = import_sarah(sarah)
    assert derek_records and sarah_records
    for record in (*derek_records, *sarah_records):
        row = record.as_dict()
        assert row["ligand"] == "cinnamal"
        assert row["endpoint"]
        assert row["external_source"]
        assert row["provenance"] == "IN_SILICO_ALERT"
    assert {record.source for record in derek_records} == {"derek_nexus"}
    assert {record.source for record in sarah_records} == {"sarah_nexus"}


def test_an_unreadable_dossier_is_an_error_not_an_empty_result(tmp_path: Path) -> None:
    """Silently returning nothing would read as "no alerts", which is the opposite claim."""
    missing = tmp_path / "absent.csv"
    with pytest.raises((OSError, ValueError)):
        import_qsar_toolbox(missing)


def test_reconciliation_without_comparable_columns_warns_rather_than_going_quiet(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """An empty reconciliation must not be mistaken for agreement between the two sources."""
    import logging

    import pandas as pd

    dossier = _write_csv(
        tmp_path / "derek.csv",
        [{"Name": "cinnamal", "Endpoint": "skin sensitisation", "Prediction": "PLAUSIBLE"}],
    )
    local = pd.DataFrame([{"something_else": "cinnamal"}])
    with caplog.at_level(logging.WARNING):
        reconciled = reconcile_with_local(load_dossiers({"derek_nexus": dossier}), local)
    assert reconciled.empty
    assert any("produced nothing" in record.message for record in caplog.records)


def test_load_dossiers_without_paths_is_empty_rather_than_invented() -> None:
    assert load_dossiers(None).empty


def test_reconciliation_reports_disagreement_in_both_directions(tmp_path: Path) -> None:
    """Neither source is preferred: an alert only the dossier raises and an alert only the
    local rule raises are both disagreements, and both have to appear."""
    import pandas as pd

    dossier = _write_csv(
        tmp_path / "derek.csv",
        [
            {
                "Name": "cinnamal", "Endpoint": "skin sensitisation",
                "Prediction": "PLAUSIBLE", "Alert": "enal",
            },
            {
                "Name": "glycerin", "Endpoint": "skin sensitisation",
                "Prediction": "IMPLAUSIBLE", "Alert": "",
            },
        ],
    )
    local = pd.DataFrame(
        [
            {"Ingredient": "cinnamal", "Overall Safety Flag": "pass"},
            {"Ingredient": "glycerin", "Overall Safety Flag": "alert"},
        ]
    )
    reconciled = reconcile_with_local(load_dossiers({"derek_nexus": dossier}), local)
    assert not reconciled.empty
    assert set(reconciled["ligand"]) == {"cinnamal", "glycerin"}
    # cinnamal: the expert system alerts where the local rules do not; glycerin: the reverse.
    # Both directions have to be present, because neither source is treated as the arbiter.
    assert reconciled["external_positive"].notna().any()
    assert reconciled["local_positive"].notna().any()


# -------------------------------------------------------------- redocking eligibility
def test_every_panel_target_states_whether_it_can_be_redocked() -> None:
    panel = load_target_panel("configs/skin_targets.yaml")
    for target in panel.targets:
        eligible, reason = target.redock_eligibility
        assert eligible is not None
        assert bool(reason) is not eligible, (
            f"{target.id} must carry a reason when it cannot be redocked, and none when it can"
        )


@pytest.mark.parametrize(
    ("target_id", "expected_ligand"),
    [
        ("COX2", "RCX"),
        ("IKKB", "KSA"),
        ("XO", "QUE"),
        ("TYROSINASE", "0TR"),
        ("RARA", "EQN"),
        ("MMP1", "RS2"),
        ("MMP3", "DPS"),
        ("MMP9", "L29"),
    ],
)
def test_reference_ligand_codes_match_the_deposited_structures(
    target_id: str, expected_ligand: str
) -> None:
    """These eight codes were wrong or absent in 0.2.0.

    A wrong code does not fail loudly: ``redock`` looks for a ligand the structure does not
    contain, finds nothing and withholds the benchmark, so the docking setup quietly loses the
    only internal validation it has. Each code below was checked against the deposited entry.
    """
    panel = load_target_panel("configs/skin_targets.yaml")
    target = next(t for t in panel.targets if t.id == target_id)
    assert target.reference_ligand == expected_ligand
    assert target.reference_ligand_note, "a corrected code carries the check that established it"


@pytest.mark.parametrize(
    ("target_id", "expected_status"),
    [
        ("IL6", "not_a_pocket"),
        ("IL1B", "not_a_pocket"),
        ("NOX4", "model_only"),
        ("ELASTASE", "no_deposited_ligand"),
        ("HYALURONIDASE", "no_deposited_ligand"),
    ],
)
def test_targets_that_cannot_be_redocked_say_which_kind_of_gap_it_is(
    target_id: str, expected_status: str
) -> None:
    panel = load_target_panel("configs/skin_targets.yaml")
    target = next(t for t in panel.targets if t.id == target_id)
    eligible, reason = target.redock_eligibility
    assert not eligible
    assert reason.startswith(expected_status)


def test_a_retained_cofactor_is_not_mistaken_for_a_redockable_ligand() -> None:
    """Xanthine oxidase carries a molybdopterin cofactor and a flavin as well as an inhibitor.

    The cofactors are what the site is made of, so they are retained through preparation; the
    inhibitor is what a redocking benchmark reproduces. Annotating a cofactor as the reference
    ligand would measure the preparation step rather than the docking setup.
    """
    panel = load_target_panel("configs/skin_targets.yaml")
    target = next(t for t in panel.targets if t.id == "XO")
    assert target.reference_ligand == "QUE"
    assert {"ZXF", "FAD", "FES"} <= set(target.required_cofactors)
    assert target.reference_ligand not in target.required_cofactors
