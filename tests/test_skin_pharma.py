"""Penetration modelling, target panel, marker engine and the cosmetic safety screens."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from rdkit import Chem

from insilico_derm.chem.io import standardize_mol
from insilico_derm.skin_pharma.markers import (
    calibrate_markers,
    effective_concentration_uM,
    hill_occupancy,
    load_assay_table,
    predict_marker_panel,
)
from insilico_derm.skin_pharma.penetration import (
    SKIN_COMPARTMENTS,
    lag_time_hours,
    penetration_frame,
    penetration_profile,
    potts_guy_log_kp,
    steady_state_flux,
)
from insilico_derm.skin_pharma.quantum import quantum_descriptors, quantum_frame
from insilico_derm.skin_pharma.safety import screen_safety

# --------------------------------------------------------------------- penetration


def test_potts_guy_matches_published_form() -> None:
    # log Kp = -2.7 + 0.71 logP - 0.0061 MW
    assert potts_guy_log_kp(0.0, 0.0) == pytest.approx(-2.7)
    assert potts_guy_log_kp(100.0, 2.0) == pytest.approx(-2.7 + 1.42 - 0.61)


def test_potts_guy_ordering_is_chemically_correct() -> None:
    """A small lipophile must permeate better than a large hydrophile."""
    testosterone = potts_guy_log_kp(288.4, 3.32)
    sucrose = potts_guy_log_kp(342.3, -3.70)
    assert testosterone > sucrose
    # Literature log Kp: testosterone ~ -2.1, sucrose ~ -7.4 (cm/h).
    assert -2.5 < testosterone < -1.8
    assert sucrose < -5.0


def test_flux_is_linear_in_concentration() -> None:
    assert steady_state_flux(1e-3, 100.0) == pytest.approx(0.1)
    assert steady_state_flux(0.0, 100.0) == 0.0


def test_lag_time_is_positive_and_finite() -> None:
    lag = lag_time_hours(10 ** potts_guy_log_kp(286.5, 5.5), 5.5)
    assert 0.0 < lag < 1000.0


def test_penetration_distribution_sums_to_100(probe_ligands) -> None:
    profile = penetration_profile(probe_ligands["Retinol"].mol, name="Retinol")
    assert sum(profile.distribution_percent.values()) == pytest.approx(100.0)
    assert set(profile.distribution_percent) == set(SKIN_COMPARTMENTS)


def test_500_dalton_rule_is_flagged() -> None:
    big = Chem.MolFromSmiles("C(=O)(O)" + "C" * 40 + "C(=O)O")
    profile = penetration_profile(big, name="big")
    assert profile.over_500_da is True
    assert profile.enhancer_required is True
    assert any("500 Dalton" in flag for flag in profile.flags)


def test_small_molecule_is_not_flagged(probe_ligands) -> None:
    profile = penetration_profile(probe_ligands["Niacinamide"].mol, name="Niacinamide")
    assert profile.over_500_da is False
    assert profile.enhancer_required is False


def test_hydrophilic_actives_reach_deeper_than_very_lipophilic_ones(probe_ligands) -> None:
    """Very lipophilic actives are retained in the stratum corneum reservoir."""
    niacinamide = penetration_profile(probe_ligands["Niacinamide"].mol, name="N")
    retinol = penetration_profile(probe_ligands["Retinol"].mol, name="R")
    assert (
        niacinamide.distribution_percent["Viable Epidermis"]
        > retinol.distribution_percent["Viable Epidermis"]
    )


def test_penetration_frame_columns(small_ligands) -> None:
    frame = penetration_frame(small_ligands)
    assert {"ingredient", "log_kp_cm_h", "primary_skin_layer", "pct_viable_epidermis",
            "provenance"} <= set(frame.columns)
    assert (frame["provenance"] == "PREDICTED_MODEL").all()


# ------------------------------------------------------------------------- panel


def test_target_panel_structure(target_panel) -> None:
    assert len(target_panel) >= 15
    tnf = target_panel["TNF_ALPHA"]
    assert tnf.marker == "TNF_ALPHA"
    assert tnf.layer == "viable_epidermis"
    assert "keratinocyte" in tnf.cell_types
    assert target_panel.by_marker("ROS")
    assert target_panel.controls()["TNF_ALPHA"] == "SPD-304"


def test_panel_excludes_homology_targets_by_default(target_panel) -> None:
    selected = {t.id for t in target_panel.select()}
    assert "NOX4" not in selected
    assert "NOX4" in {t.id for t in target_panel.select(exclude_homology=False)}


def test_layer_fraction_decreases_with_depth(target_panel) -> None:
    assert (
        target_panel.layer_fraction("stratum_corneum")
        > target_panel.layer_fraction("viable_epidermis")
        > target_panel.layer_fraction("dermis_papillary")
        > target_panel.layer_fraction("dermis_reticular")
    )


# ------------------------------------------------------------------------ markers


def test_hill_occupancy_at_ki_is_half() -> None:
    assert hill_occupancy(1e-6, 1e-6, 1.0) == pytest.approx(0.5)
    assert hill_occupancy(1e-3, 1e-9, 1.0) > 0.99
    assert hill_occupancy(0.0, 1e-9, 1.0) == 0.0


def test_hill_coefficient_sharpens_the_response() -> None:
    shallow = hill_occupancy(2e-6, 1e-6, 1.0)
    steep = hill_occupancy(2e-6, 1e-6, 3.0)
    assert steep > shallow


def test_effective_concentration_scales_with_dose_and_depth() -> None:
    assert effective_concentration_uM(100.0, 50.0, 0.25) == pytest.approx(12.5)
    assert effective_concentration_uM(100.0, 0.0, 0.25) == 0.0


def test_marker_prediction_is_bounded_and_tagged(small_ligands, target_panel) -> None:
    penetration = penetration_frame(small_ligands)
    docking = pd.DataFrame(
        [
            {"ligand": name, "target": "TNF_ALPHA", "dg_kcal_mol": dg}
            for name, dg in zip(small_ligands.names, (-11.0, -9.0, -7.0, -4.0))
        ]
    )
    markers = predict_marker_panel(docking, penetration, target_panel, n_monte_carlo=400,
                                   seed=0)
    assert not markers.empty
    assert (markers["provenance"] == "PREDICTED_MODEL").all()
    assert (markers["predicted_pct_change"] <= 0).all()            # inhibition is negative
    assert (markers["predicted_pct_change"] >= -100).all()
    assert (markers["pct_change_ci95_low"] <= markers["predicted_pct_change"] + 1e-6).all()
    assert (markers["pct_change_ci95_high"] >= markers["predicted_pct_change"] - 1e-6).all()


def test_stronger_binding_gives_more_modulation(small_ligands, target_panel) -> None:
    penetration = penetration_frame(small_ligands)
    name = small_ligands.names[0]
    weak = predict_marker_panel(
        pd.DataFrame([{"ligand": name, "target": "TNF_ALPHA", "dg_kcal_mol": -5.0}]),
        penetration, target_panel, n_monte_carlo=200, dg_uncertainty_kcal=0.0,
    )
    strong = predict_marker_panel(
        pd.DataFrame([{"ligand": name, "target": "TNF_ALPHA", "dg_kcal_mol": -12.0}]),
        penetration, target_panel, n_monte_carlo=200, dg_uncertainty_kcal=0.0,
    )
    assert strong["predicted_pct_change"].iloc[0] < weak["predicted_pct_change"].iloc[0]


def test_bliss_combination_exceeds_single_target(small_ligands, target_panel) -> None:
    penetration = penetration_frame(small_ligands)
    name = small_ligands.names[0]
    single = predict_marker_panel(
        pd.DataFrame([{"ligand": name, "target": "TNF_ALPHA", "dg_kcal_mol": -10.0}]),
        penetration, target_panel, n_monte_carlo=200, dg_uncertainty_kcal=0.0,
    )
    combined = predict_marker_panel(
        pd.DataFrame(
            [
                {"ligand": name, "target": "TNF_ALPHA", "dg_kcal_mol": -10.0},
                {"ligand": name, "target": "IKKB", "dg_kcal_mol": -10.0},
                {"ligand": name, "target": "COX2", "dg_kcal_mol": -10.0},
            ]
        ),
        penetration, target_panel, n_monte_carlo=200, dg_uncertainty_kcal=0.0,
    )
    tnf_single = single.loc[single["marker"] == "TNF_ALPHA", "predicted_pct_change"].iloc[0]
    tnf_combined = combined.loc[
        combined["marker"] == "TNF_ALPHA", "predicted_pct_change"
    ].iloc[0]
    assert tnf_combined <= tnf_single


def test_marker_requires_expected_columns(small_ligands, target_panel) -> None:
    with pytest.raises(ValueError, match="missing"):
        predict_marker_panel(pd.DataFrame({"ligand": ["x"]}),
                             penetration_frame(small_ligands), target_panel)


def test_assay_table_computes_percent_change(repo_root) -> None:
    frame = load_assay_table(repo_root / "data" / "demo" / "assays" / "hacat_elisa_demo.csv")
    assert "observed_pct_change" in frame.columns
    assert (frame["provenance"] == "MEASURED_IN_VITRO").all()
    row = frame[(frame["ingredient"] == "Glycerin") & (frame["marker"] == "TNF_ALPHA")]
    assert row["observed_pct_change"].iloc[0] == pytest.approx(
        100.0 * (965.0 - 980.0) / 980.0
    )


def test_calibration_drops_collinear_predictors(repo_root, small_ligands,
                                                target_panel) -> None:
    """log Ki is an exact transform of dG, so it must never enter the design matrix twice."""
    penetration = penetration_frame(small_ligands)
    docking = pd.DataFrame(
        [{"ligand": n, "target": "TNF_ALPHA", "dg_kcal_mol": dg}
         for n, dg in zip(small_ligands.names, (-9.5, -9.0, -8.0, -6.0))]
    )
    markers = predict_marker_panel(docking, penetration, target_panel, n_monte_carlo=200)
    assays = pd.DataFrame(
        {
            "ingredient": list(small_ligands.names) * 2,
            "marker": ["TNF_ALPHA"] * 8,
            "value": [400, 450, 600, 900, 410, 470, 610, 915],
            "control_value": [980] * 8,
            "observed_pct_change": [-59, -54, -39, -8, -58, -52, -38, -7],
        }
    )
    _, results = calibrate_markers(
        assays, markers, penetration,
        predictors=("best_dg_kcal_mol", "log_ki", "log_kp_cm_h"),
    )
    assert results
    result = results[0]
    assert "log_ki" not in result.predictors
    assert any("log_ki" in d for d in result.dropped_predictors)
    assert all(abs(v) < 1e4 for v in result.coefficients.values())
    assert -1.0 <= result.r2 <= 1.0


def test_calibration_needs_overlap(small_ligands, target_panel) -> None:
    penetration = penetration_frame(small_ligands)
    markers = predict_marker_panel(
        pd.DataFrame([{"ligand": small_ligands.names[0], "target": "TNF_ALPHA",
                       "dg_kcal_mol": -8.0}]),
        penetration, target_panel, n_monte_carlo=100,
    )
    assays = pd.DataFrame({"ingredient": ["Unknown"], "marker": ["TNF_ALPHA"],
                           "observed_pct_change": [-20.0]})
    with pytest.raises(ValueError, match="no overlap"):
        calibrate_markers(assays, markers, penetration)


# ------------------------------------------------------------------------- safety


def test_glycerin_is_clean(probe_ligands, safety_kb) -> None:
    assessment = screen_safety(probe_ligands["Glycerin"].mol, safety_kb, name="Glycerin")
    assert assessment.irritation_tier == "LOW_CONCERN"
    assert assessment.dpra_domains == []
    assert assessment.phototoxicity_alert == "LOW_CONCERN"
    assert assessment.overall_flag == "GREEN"


def test_niacinamide_is_clean(probe_ligands, safety_kb) -> None:
    """A benzamide must not be flagged as a chromophore: the rule is set above that level."""
    assessment = screen_safety(probe_ligands["Niacinamide"].mol, safety_kb, name="Niacinamide")
    assert assessment.phototoxicity_alert == "LOW_CONCERN"
    assert assessment.llna_band.startswith("Non-Sensitizer")


def test_cinnamaldehyde_is_a_michael_acceptor(probe_ligands, safety_kb) -> None:
    assessment = screen_safety(probe_ligands["Cinnamaldehyde"].mol, safety_kb, name="Cinnamal")
    assert "michael_acceptor" in assessment.dpra_domains
    assert "schiff_base_former" in assessment.dpra_domains
    assert "Non-Sensitizer" not in assessment.llna_band
    assert assessment.as_dict()["dpra_smarts_triggers"] != "none"


def test_isothiazolinone_is_detected(probe_ligands, safety_kb) -> None:
    assessment = screen_safety(probe_ligands["Methylisothiazolinone"].mol, safety_kb, name="MIT")
    assert "sn2_snar_electrophile" in assessment.dpra_domains
    assert "Strong-Extreme" in assessment.llna_band


def test_dncb_is_an_extreme_sensitiser(probe_ligands, safety_kb) -> None:
    assessment = screen_safety(probe_ligands["DNCB"].mol, safety_kb, name="DNCB")
    assert "sn2_snar_electrophile" in assessment.dpra_domains
    assert "Strong-Extreme" in assessment.llna_band
    assert assessment.overall_flag == "RED"


def test_furocoumarin_is_phototoxic(probe_ligands, safety_kb) -> None:
    assessment = screen_safety(probe_ligands["Bergapten"].mol, safety_kb, name="Bergapten")
    assert assessment.phototoxicity_alert == "HIGH"
    assert any("conjug" in t or "PHOTO" in t for t in assessment.phototoxicity_triggers)


@pytest.mark.parametrize(
    ("name", "smiles", "should_flag"),
    [
        # Below the 290-700 nm window the guidelines screen on: must stay clear.
        ("benzene", "c1ccccc1", False),
        ("benzamide", "NC(=O)c1ccccc1", False),
        ("naphthalene", "c1ccc2ccccc2c1", False),  # lambda-max 275 nm
        ("caffeine", "Cn1cnc2c1c(=O)n(C)c(=O)n2C", False),  # lambda-max 273 nm
        ("cinnamaldehyde", "O=C/C=C/c1ccccc1", False),  # sensitiser, not photosensitiser
        # Genuine in-window chromophores: must fire.
        ("stilbene", r"C(=C/c1ccccc1)\c1ccccc1", True),
        ("resveratrol", "Oc1ccc(/C=C/c2cc(O)cc(O)c2)cc1", True),
        ("anthracene", "c1ccc2cc3ccccc3cc2c1", True),
        ("benzophenone", "O=C(c1ccccc1)c1ccccc1", True),
        # 12 conjugated bonds - below the catch-all rule, caught by PHOTO_ARYL_ENONE.
        ("curcumin", "COc1cc(/C=C/C(=O)CC(=O)/C=C/c2ccc(O)c(OC)c2)ccc1O", True),
    ],
)
def test_phototoxicity_calibration_set(name, smiles, should_flag, safety_kb) -> None:
    """The conjugation threshold is tuned to the 290-700 nm absorption window, not ring count."""
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None, name
    assessment = screen_safety(mol, safety_kb, name=name)
    flagged = assessment.phototoxicity_alert != "LOW_CONCERN"
    assert flagged is should_flag, (
        f"{name}: alert={assessment.phototoxicity_alert} "
        f"triggers={assessment.phototoxicity_triggers}"
    )


def test_pro_hapten_detection(safety_kb) -> None:
    ppd = Chem.MolFromSmiles("Nc1ccc(N)cc1")
    assessment = screen_safety(ppd, safety_kb, name="PPD")
    assert assessment.pre_pro_hapten
    assert "PRO_PPD" in [h.alert_id for h in assessment.pre_pro_hapten]


def test_uv_epsilon_above_cutoff_forces_alert(probe_ligands, safety_kb) -> None:
    assessment = screen_safety(
        probe_ligands["Niacinamide"].mol, safety_kb, name="Niacinamide",
        uv_epsilon=5000.0, uv_wavelength_nm=320.0, uv_epsilon_cutoff=1000.0,
    )
    assert assessment.phototoxicity_alert == "HIGH"
    assert any("ICH S10" in t for t in assessment.phototoxicity_triggers)


def test_uv_epsilon_below_cutoff_is_recorded_as_waiver(probe_ligands, safety_kb) -> None:
    assessment = screen_safety(
        probe_ligands["Niacinamide"].mol, safety_kb, name="Niacinamide",
        uv_epsilon=120.0, uv_wavelength_nm=300.0, uv_epsilon_cutoff=1000.0,
    )
    assert assessment.phototoxicity_alert == "LOW_CONCERN"
    assert any("below the" in t for t in assessment.phototoxicity_triggers)


def test_safety_assessment_carries_regulatory_caveat(probe_ligands, safety_kb) -> None:
    assessment = screen_safety(probe_ligands["Quercetin"].mol, safety_kb, name="Quercetin")
    assert assessment.provenance == "IN_SILICO_ALERT"
    assert any("OECD" in note for note in assessment.notes)


@pytest.mark.parametrize("standardise", [False, True])
def test_acid_alert_needs_activation_guard(safety_kb, standardise: bool) -> None:
    """A plain fatty acid must not be called corrosive; a halogenated one must be.

    Checked on both the neutral acid and the pH-7.4 carboxylate, because standardisation
    deprotonates the acid and an alert that only matches -COOH would silently stop firing.
    """
    def prepare(smiles: str):
        mol = Chem.MolFromSmiles(smiles)
        return standardize_mol(mol) if standardise else mol

    plain = screen_safety(prepare("CCCCCCCC(=O)O"), safety_kb, name="octanoic")
    ferulic = screen_safety(prepare("COc1cc(/C=C/C(=O)O)ccc1O"), safety_kb, name="ferulic")
    activated = screen_safety(prepare("OC(=O)C(F)(F)F"), safety_kb, name="TFA")
    assert "IRR_STRONG_ACID" not in " ".join(plain.irritation_triggers)
    assert "IRR_STRONG_ACID" not in " ".join(ferulic.irritation_triggers)
    assert "IRR_STRONG_ACID" in " ".join(activated.irritation_triggers)


def test_polyphenol_actives_are_not_called_irritants(safety_kb) -> None:
    """Flavonoids and chromanols are the core of cosmetic antioxidants, not keratolytics."""
    for name, smiles in (
        ("Quercetin", "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"),
        ("Tocopherol",
         "CC1=C(C)C2=C(CCC(C)(CCCC(C)CCCC(C)CCCC(C)C)O2)C(C)=C1O"),
    ):
        assessment = screen_safety(standardize_mol(Chem.MolFromSmiles(smiles)), safety_kb,
                                   name=name)
        assert assessment.irritation_tier == "LOW_CONCERN", name
    # A simple single-ring phenol must still be flagged.
    phenol = screen_safety(Chem.MolFromSmiles("Oc1ccccc1"), safety_kb, name="phenol")
    assert phenol.irritation_tier == "MODERATE_IRRITATION_ALERT"


# ------------------------------------------------------------------------ quantum


def test_quantum_descriptors_are_proxy_tagged(probe_ligands) -> None:
    row = quantum_descriptors(probe_ligands["Quercetin"].mol, name="Quercetin")
    assert row["quantum_provenance"].startswith("PREDICTED_PROXY")
    assert row["homo_lumo_gap_ev"] > 0
    assert math.isfinite(row["electrophilicity_index_ev"])
    assert row["polarizability_a3"] > 0


def test_conjugated_systems_have_narrower_gaps() -> None:
    small = quantum_descriptors(Chem.MolFromSmiles("CCO"))["homo_lumo_gap_ev"]
    conjugated = quantum_descriptors(
        Chem.MolFromSmiles("c1ccc2ccccc2c1")
    )["homo_lumo_gap_ev"]
    assert conjugated < small


def test_quantum_frame_shape(small_ligands) -> None:
    frame = quantum_frame(small_ligands)
    assert len(frame) == len(small_ligands)
    assert np.isfinite(frame["dipole_moment_debye"]).all()


@pytest.mark.parametrize(
    ("smiles", "expected"),
    [
        ("O", 8),            # water
        ("CCO", 20),         # ethanol
        ("c1ccccc1", 30),    # benzene
        ("CC(=O)[O-]", 24),  # acetate: the extra electron must be counted
        ("C[NH3+]", 14),     # methylammonium: the missing electron must be counted
    ],
)
def test_valence_electron_count_is_rdkit_version_independent(smiles, expected) -> None:
    """RDKit only gained CalcNumValenceElectrons in later releases.

    The count is computed from the periodic table instead, so a user on an older RDKit - the one
    pip resolves on Python 3.10, for instance - gets the same answer rather than an AttributeError.
    """
    from insilico_derm.skin_pharma.quantum import _valence_electrons

    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None
    assert _valence_electrons(mol) == expected
