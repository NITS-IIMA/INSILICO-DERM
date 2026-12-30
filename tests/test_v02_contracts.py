"""Contract tests for the v0.2.0 stages.

Each test here pins a behaviour that, if it quietly broke, would let the pipeline publish a
number that does not mean what the report says it means. They are not coverage: they are the
specific failures that produced wrong output during development.
"""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import pytest
from rdkit import Chem

from insilico_derm.applicability import classify_species, filter_for_stage
from insilico_derm.prep_ion.audit import (
    ChargeCollapseError,
    PreparedInput,
    audit_prepared_inputs,
    hash_structure_text,
)
from insilico_derm.prep_ion.speciation import predicted_charge, speciate
from insilico_derm.provenance import PROVENANCE_LEGEND, validate_tag
from insilico_derm.seepage import SeepageInput, seepage_profile
from insilico_derm.stats.chi2 import (
    chi_square_goodness_of_fit,
    chi_square_independence,
    cochran_check,
    expected_counts,
)
from insilico_derm.surface_film import FilmFormulation, film_profile

# --------------------------------------------------------------------------- charge collapse


def _pdbqt(charge_marker: str) -> str:
    return (
        "REMARK  generated at a time that differs between runs\n"
        "ROOT\n"
        f"ATOM      1  C   LIG A   1       0.000   0.000   0.000  1.00  0.00    {charge_marker}\n"
        "ENDROOT\n"
        "TORSDOF 0\n"
    )


def test_hash_ignores_remarks_but_not_coordinates() -> None:
    """A timestamp in a REMARK must not make two identical structures look different.

    Without this, every prepared file is unique and the collapse audit can never fire.
    """
    a = hash_structure_text(_pdbqt("+0.000"))
    b = hash_structure_text(_pdbqt("+0.000").replace("differs between runs", "is different"))
    assert a == b
    assert a != hash_structure_text(_pdbqt("-0.500"))


def test_charge_collapse_is_detected_and_can_fail_the_run() -> None:
    """Two species declared with different formal charges must not share a docking input.

    This is the defect the whole prep_ion package exists for: ``obabel -p 7.4`` re-assigns
    protonation, so salicylic acid and salicylate came out byte-identical and their matching
    scores were an artefact rather than a finding.
    """
    shared = "a" * 64
    inputs = [
        PreparedInput("salicylic acid", Path("acid.pdbqt"), 0, shared, n_atoms=16),
        PreparedInput("salicylate", Path("anion.pdbqt"), -1, shared, n_atoms=16),
    ]
    audit = audit_prepared_inputs(inputs, policy="warn")
    assert not audit.clean
    collapse = audit.collapses[0]
    assert set(collapse.ligands) == {"salicylic acid", "salicylate"}
    assert sorted(collapse.charges) == [-1, 0]

    with pytest.raises(ChargeCollapseError, match="salicylate"):
        audit_prepared_inputs(inputs, policy="fail")


def test_identical_charges_sharing_a_hash_are_not_a_collapse() -> None:
    """Two tautomers of the same charge state legitimately converge; that is not an error."""
    shared = "b" * 64
    audit = audit_prepared_inputs(
        [
            PreparedInput("form A", Path("a.pdbqt"), 0, shared, n_atoms=20),
            PreparedInput("form B", Path("b.pdbqt"), 0, shared, n_atoms=20),
        ],
        policy="fail",
    )
    assert audit.clean


@pytest.mark.parametrize(
    ("name", "smiles", "ph", "expected"),
    [
        ("salicylic acid", "OC(=O)c1ccccc1O", 7.4, -1),
        ("salicylate anion", "[O-]C(=O)c1ccccc1O", 7.4, -1),
        ("lactic acid", "C[C@H](O)C(=O)O", 7.4, -1),
        ("glucosamine", "OC[C@H]1O[C@@H](O)[C@H](N)[C@@H](O)[C@@H]1O", 5.5, 1),
        ("glucosamine", "OC[C@H]1O[C@@H](O)[C@H](N)[C@@H](O)[C@@H]1O", 7.4, 0),
        ("glycerin", "OCC(O)CO", 7.4, 0),
    ],
)
def test_speciation_charges(name: str, smiles: str, ph: float, expected: int) -> None:
    """An already-ionised input must be recognised, and a centre counted exactly once.

    Both halves failed at first: charge-specific SMARTS missed the drawn anion, and the sugar
    amine pattern matched three times on glucosamine and tripled its charge.
    """
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None
    charge, reasoning = predicted_charge(mol, ph)
    assert charge == expected
    # The charge is never a bare assertion: each contributing group states its pKa and the
    # fraction ionised at this pH, which is what makes the number auditable.
    assert all("pKa" in line for line in reasoning)
    result = speciate(name, mol, mode="preserve_input", ph=ph, ph_window=(ph, ph))
    assert result.dominant is not None


# ------------------------------------------------------------------- surface film guards


def test_film_rejects_impossible_polydispersity() -> None:
    """Mw below Mn is physically impossible and must not be silently accepted."""
    with pytest.raises(ValueError, match="cannot be below"):
        FilmFormulation(name="bad", mn_kda=200.0, mw_kda=100.0)


def test_film_output_is_tagged_as_a_film_model_not_a_receptor_claim() -> None:
    """Film outputs must never be presented as target-mediated activity."""
    profile = film_profile(FilmFormulation(name="chitosan lactate", mn_kda=50, mw_kda=120))
    row = profile.as_dict()
    assert row["provenance"] == "PREDICTED_FILM_MODEL"
    assert 0.0 <= row["film_continuity_index"] <= 1.0
    assert 0.0 <= row["sc_adsorption_index"] <= 1.0
    assert row["charge_density_meq_per_g"] > 0


def test_film_flags_cationic_and_photoreactive_coformulation() -> None:
    """A polycation plus a UV filter is a known formulation risk and must be flagged."""
    profile = film_profile(
        FilmFormulation(
            name="risky", mn_kda=50, mw_kda=120, degree_of_deacetylation_pct=95,
            formulation_ph=4.5, uv_filter_present=True, uv_filter_name="avobenzone",
        )
    )
    flags = " ".join(profile.flags).lower()
    assert "cationic" in flags or "charge" in flags
    assert "uv" in flags or "photo" in flags


# ---------------------------------------------------------------- seepage mass balance


@pytest.mark.parametrize("clogp", [-2.0, 0.0, 2.5, 5.0])
def test_seepage_conserves_mass(clogp: float) -> None:
    """Every compartment percentage must sum to 100 and none may go negative.

    A compartment model that loses or creates dose produces retention percentages that look
    precise and mean nothing.
    """
    profile = seepage_profile(
        SeepageInput(
            name="probe", mw_da=180.0, clogp=clogp,
            logd_ph5_5=clogp, logd_ph7_4=clogp - 1.0, tpsa=60.0,
        )
    )
    row = profile.as_dict()
    fractions = [v for k, v in row.items() if k.startswith("pct_")]
    assert all(v >= -1e-9 for v in fractions)
    # The reported percentages are rounded for display; the tolerance here allows only
    # rounding, not a model that loses or creates dose.
    assert math.isclose(sum(fractions), 100.0, abs_tol=0.01)
    assert abs(row["mass_balance_error"]) < 1e-6


def test_seepage_refuses_a_polyelectrolyte_rather_than_extrapolating() -> None:
    """A polyelectrolyte gets NOT_APPLICABLE and no flux, not a number off a fitted line."""
    profile = seepage_profile(
        SeepageInput(
            name="chitosan salt", mw_da=120_000.0, clogp=-3.0,
            logd_ph5_5=-3.0, logd_ph7_4=-3.0, tpsa=400.0,
            formal_charge=200, entity_class="polyelectrolyte_salt",
        )
    )
    row = profile.as_dict()
    assert row["provenance"] == "NOT_APPLICABLE"
    assert row["log_kp_cm_h"] is None
    assert row["flux_ss_ug_cm2_h"] is None
    assert "stratum corneum" in row["exclusion_reason"].lower() or row["exclusion_reason"]


# ------------------------------------------------------------------- chi-square contract


def _tiny_table() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ligand_class": ["acid", "acid", "polymer", "polymer", "acid", "polymer"],
            "safety_flag": ["clean", "alert", "clean", "clean", "clean", "alert"],
        }
    )


def test_cochran_violation_triggers_an_exact_test() -> None:
    """Chi-square needs large EXPECTED counts; below that an exact test must be substituted.

    Reporting a chi-square p-value for a table whose expected counts are 1.5 is reporting a
    number whose reference distribution does not hold.
    """
    result = chi_square_independence(_tiny_table(), "ligand_class", "safety_flag")
    assert "exact" in result.test
    assert result.cochran_satisfied is False
    assert result.p_value is not None and 0.0 <= result.p_value <= 1.0
    assert result.min_expected < 5.0


def test_large_table_uses_pearson_and_reports_effect_size() -> None:
    """With adequate expected counts the chi-square statistic is used, with Cramer's V."""
    frame = pd.DataFrame(
        {
            "ligand_class": ["acid"] * 60 + ["polymer"] * 60,
            "safety_flag": (["clean"] * 50 + ["alert"] * 10) + (["clean"] * 15 + ["alert"] * 45),
        }
    )
    result = chi_square_independence(frame, "ligand_class", "safety_flag")
    assert result.test == "pearson_chi2"
    assert result.cochran_satisfied is True
    assert result.dof == 1
    # For a 2x2 table the effect size is phi, which coincides with Cramer's V there; the
    # metric is named in the output so the reader is never left guessing which was used.
    assert result.effect_size_metric in ("phi", "cramers_v")
    assert result.effect_size > 0.3
    assert result.odds_ratio is not None


def test_expected_counts_match_the_margins() -> None:
    """Expected counts are row total x column total / n; a wrong axis inverts every residual."""
    observed = pd.DataFrame([[10, 20], [30, 40]], index=["a", "b"], columns=["x", "y"])
    expected = expected_counts(observed)
    assert math.isclose(expected.iat[0, 0], 30 * 40 / 100)
    assert math.isclose(float(expected.to_numpy().sum()), 100.0)
    satisfied, minimum, fraction = cochran_check(expected)
    assert satisfied is True
    assert minimum >= 5.0
    assert fraction == 0.0


def test_goodness_of_fit_reports_cohens_w() -> None:
    observed = pd.Series([30, 20, 10, 40], index=["sc", "epidermis", "dermis", "systemic"])
    result = chi_square_goodness_of_fit(observed, name="compartment distribution")
    assert result.dof == 3
    assert result.effect_size_metric == "cohens_w"
    assert result.effect_size > 0


# -------------------------------------------------------------- applicability and provenance


def test_declared_polymer_is_not_reclassified_by_inference() -> None:
    """A declaration is authoritative: inference must never downgrade it to a small molecule.

    A chitosan salt is usually submitted as its repeat unit, which looks exactly like a small
    sugar. Only the declaration can tell the two apart.
    """
    mol = Chem.MolFromSmiles("OC[C@H]1O[C@@H](O)[C@H](N)[C@@H](O)[C@@H]1O")
    domain = classify_species("chitosan salt", mol, declared="polyelectrolyte_salt")
    assert domain.entity_class == "polyelectrolyte_salt"
    assert domain.basis == "declared"
    assert domain.is_polymeric
    for stage in ("docking", "penetration", "markers", "admet"):
        assert not domain.applicable(stage), stage
        assert domain.reason(stage)
    assert domain.applicable("film")


def test_out_of_domain_rows_are_blanked_not_dropped() -> None:
    """An out-of-domain species stays in the table, with NA and a stated reason.

    Dropping it would make it look as though it had never been submitted, which is how a
    polymer silently disappears from a screen that was commissioned to cover it.
    """
    mol = Chem.MolFromSmiles("OC[C@H]1O[C@@H](O)[C@H](N)[C@@H](O)[C@@H]1O")
    domains = {"polymer": classify_species("polymer", mol, declared="polyelectrolyte_salt")}
    frame = pd.DataFrame(
        {"ligand": ["polymer"], "dg_kcal_mol": [-7.6], "lipinski_pass": [True]}
    )
    out = filter_for_stage(frame, domains, "docking")
    assert len(out) == 1
    assert pd.isna(out.loc[0, "dg_kcal_mol"])
    assert pd.isna(out.loc[0, "lipinski_pass"])
    assert out.loc[0, "provenance"] == "NOT_APPLICABLE"
    assert out.loc[0, "not_applicable_reason"]


@pytest.mark.parametrize("tag", sorted(PROVENANCE_LEGEND))
def test_every_provenance_tag_has_a_legend_entry(tag: str) -> None:
    assert validate_tag(tag) == tag
    assert PROVENANCE_LEGEND[tag]


def test_unknown_provenance_tag_is_rejected() -> None:
    """An untagged or mistyped row would appear in the report with no stated basis."""
    with pytest.raises(ValueError, match="unknown provenance tag"):
        validate_tag("DEFINITELY_MEASURED")
