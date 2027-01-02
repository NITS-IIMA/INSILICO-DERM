"""Contract tests for the funnel: the confirmation axis, the claim gate and the matrices.

Each test here pins a specific wrong output. The funnel produces no prediction of its own - it
is the accounting over what the other stages produced - so almost everything worth testing is a
refusal, and a refusal is exactly the kind of behaviour that decays silently: a gate that has
quietly stopped blocking looks identical in CI to a gate that never fires because nothing
reaches it.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from insilico_derm.funnel import (
    CONFIRMATION_LEVELS,
    EXPORT_TARGETS,
    GATE_RULES,
    MINIMUM_PAIRED,
    Confirmation,
    FunnelError,
    at_least,
    build_funnel,
    calibration_summary,
    claim_gate_frame,
    classify_confirmation,
    confirmation_frame,
    evaluate_claims,
    export_species,
    funnel_matrix,
    funnel_summary,
    gate_rule_frame,
    join_confirmation,
    read_tables,
    strongest,
    write_tables,
)
from insilico_derm.provenance import PROVENANCE_TAGS

# --------------------------------------------------------------------------------------- data


def _docking() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"ligand": "Quercetin", "target": "XO", "dg_kcal_mol": -9.1},
            {"ligand": "Quercetin", "target": "IL6", "dg_kcal_mol": -6.2},
            {"ligand": "Chitosan salicylate", "target": "XO", "dg_kcal_mol": -7.1},
        ]
    )


def _orthogonal(delta: float = 0.8) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "ligand": "Quercetin", "target": "XO", "status": "ok",
                "scoring_function": "vinardo", "delta_vs_docking_kcal_mol": delta,
            }
        ]
    )


def _plausibility(passed: bool = True) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "ligand": "Quercetin", "target": "XO", "pose_plausible": passed,
                "failed_checks": "none" if passed else "volume_overlap_with_protein",
            }
        ]
    )


def _qsar(ad_flag: str = "in", usable: bool = True) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "ligand": "Quercetin", "qsar_source": "opera", "qsar_model": "LogP",
                "ad_flag": ad_flag, "reliability": "", "usable_for_claim": usable,
                "provenance": "QSAR_IMPORTED",
            }
        ]
    )


def _targets() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"target": "XO", "pocket_tractability": "cavity"},
            {"target": "IL6", "pocket_tractability": "ppi_surface_patch"},
        ]
    )


def _applicability() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"ingredient": "Quercetin", "entity_class": "small_molecule"},
            {"ingredient": "Chitosan salicylate", "entity_class": "polyelectrolyte_salt"},
        ]
    )


# ------------------------------------------------------------------- the axis is its own axis


def test_triage_only_is_not_a_provenance_tag() -> None:
    """The whole reason this axis exists: origin and confirmation are different questions."""
    for level in CONFIRMATION_LEVELS:
        assert level not in PROVENANCE_TAGS


def test_the_levels_are_ordered_and_measured_is_the_top() -> None:
    assert CONFIRMATION_LEVELS[0] == "TRIAGE_ONLY"
    assert CONFIRMATION_LEVELS[-1] == "MEASURED"
    assert at_least("STAGE3_CONFIRMED", "STAGE2_CONFIRMED") is True
    assert at_least("STAGE2_CONFIRMED", "STAGE3_CONFIRMED") is False
    assert at_least("MEASURED", "MEASURED") is True


def test_an_empty_set_of_levels_is_triage_not_an_error() -> None:
    """A pair nothing looked at is TRIAGE_ONLY. Raising here would drop it from the table."""
    assert strongest([]) == "TRIAGE_ONLY"


def test_an_unrecognised_level_is_ignored_rather_than_ranked() -> None:
    assert strongest(["TRIAGE_ONLY", "VERY_CONFIRMED"]) == "TRIAGE_ONLY"


# ------------------------------------------------------------------------- what earns a level


def test_every_docked_pair_gets_a_row_even_when_nothing_confirmed_it() -> None:
    """A pair that vanished would read as never screened."""
    confirmations = classify_confirmation(docking=_docking())
    assert len(confirmations) == 3
    assert {c.level for c in confirmations} == {"TRIAGE_ONLY"}


def test_agreement_alone_does_not_reach_stage_2() -> None:
    """Two functions can make the same mistake about an impossible geometry."""
    confirmations = classify_confirmation(docking=_docking(), orthogonal=_orthogonal())
    level = {(c.ligand, c.target): c.level for c in confirmations}
    assert level[("Quercetin", "XO")] == "TRIAGE_ONLY"
    blockers = next(
        c for c in confirmations if (c.ligand, c.target) == ("Quercetin", "XO")
    ).blockers
    assert any("plausibility" in b for b in blockers)


def test_a_plausible_pose_alone_does_not_reach_stage_2_either() -> None:
    confirmations = classify_confirmation(docking=_docking(), plausibility=_plausibility())
    level = {(c.ligand, c.target): c.level for c in confirmations}
    assert level[("Quercetin", "XO")] == "TRIAGE_ONLY"


def test_agreement_plus_a_plausible_pose_reaches_stage_2() -> None:
    confirmations = classify_confirmation(
        docking=_docking(), orthogonal=_orthogonal(), plausibility=_plausibility()
    )
    level = {(c.ligand, c.target): c.level for c in confirmations}
    assert level[("Quercetin", "XO")] == "STAGE2_CONFIRMED"
    assert level[("Quercetin", "IL6")] == "TRIAGE_ONLY"


def test_disagreement_blocks_stage_2_and_says_by_how_much() -> None:
    confirmations = classify_confirmation(
        docking=_docking(),
        orthogonal=_orthogonal(delta=4.5),
        plausibility=_plausibility(),
    )
    row = next(c for c in confirmations if (c.ligand, c.target) == ("Quercetin", "XO"))
    assert row.level == "TRIAGE_ONLY"
    assert any("+4.5" in b for b in row.blockers)


def test_a_failed_pose_check_blocks_and_names_the_check() -> None:
    confirmations = classify_confirmation(
        docking=_docking(),
        orthogonal=_orthogonal(),
        plausibility=_plausibility(passed=False),
    )
    row = next(c for c in confirmations if (c.ligand, c.target) == ("Quercetin", "XO"))
    assert row.level == "TRIAGE_ONLY"
    assert any("volume_overlap_with_protein" in b for b in row.blockers)


def test_stage_3_is_keyed_by_ligand_so_it_spreads_across_that_ligands_targets() -> None:
    """A QSAR prediction is about a structure and an endpoint, never about a receptor."""
    confirmations = classify_confirmation(docking=_docking(), qsar=_qsar())
    level = {(c.ligand, c.target): c.level for c in confirmations}
    assert level[("Quercetin", "XO")] == "STAGE3_CONFIRMED"
    assert level[("Quercetin", "IL6")] == "STAGE3_CONFIRMED"
    assert level[("Chitosan salicylate", "XO")] == "TRIAGE_ONLY"


def test_an_out_of_domain_prediction_confirms_nothing() -> None:
    confirmations = classify_confirmation(
        docking=_docking(), qsar=_qsar(ad_flag="out", usable=False)
    )
    row = next(c for c in confirmations if c.ligand == "Quercetin" and c.target == "XO")
    assert row.level == "TRIAGE_ONLY"
    assert any("applicability domain" in b for b in row.blockers)


def test_stage_3_does_not_require_stage_2_to_have_run() -> None:
    """Levels are what was earned, not a ladder each rung of which must be climbed."""
    confirmations = classify_confirmation(docking=_docking(), qsar=_qsar())
    row = next(c for c in confirmations if c.ligand == "Quercetin" and c.target == "XO")
    assert row.level == "STAGE3_CONFIRMED"
    assert not any("vinardo" in e for e in row.evidence)


def test_a_measurement_at_another_endpoint_does_not_reach_measured() -> None:
    """A measured TEWL reading says what the ingredient does, not that it binds this receptor.

    Found by the end-to-end run, not by a unit test: the demo assay file supplies measured
    marker data, which promoted 37.5 % of the docking rows to MEASURED - the one level that is
    meant to mean "a model is not what is being trusted here". It is kept as a cross-reference
    in the evidence instead.
    """
    confirmations = classify_confirmation(
        docking=_docking(),
        orthogonal=_orthogonal(),
        plausibility=_plausibility(),
        calibrations={
            "surface_film_calibration_detail": pd.DataFrame(
                [{"ingredient": "Quercetin", "measured_tewl_reduction_pct": 18.0}]
            )
        },
    )
    row = next(c for c in confirmations if c.ligand == "Quercetin" and c.target == "XO")
    assert row.level == "STAGE2_CONFIRMED"
    assert any("different endpoint" in e for e in row.evidence)


def test_nothing_the_package_computes_reaches_measured() -> None:
    """Every computable level tops out at Stage 3. MEASURED needs an imported measurement."""
    confirmations = classify_confirmation(
        docking=_docking(),
        orthogonal=_orthogonal(),
        plausibility=_plausibility(),
        qsar=_qsar(),
        calibrations={
            "marker_calibration_detail": pd.DataFrame(
                [{"ingredient": "Quercetin", "measured_pg_ml": 412.0}]
            )
        },
    )
    assert {c.level for c in confirmations} <= {"TRIAGE_ONLY", "STAGE3_CONFIRMED"}


def test_a_calibration_row_with_no_measurement_is_not_even_cross_referenced() -> None:
    confirmations = classify_confirmation(
        docking=_docking(),
        calibrations={
            "marker_calibration_detail": pd.DataFrame(
                [{"ingredient": "Quercetin", "measured_pg_ml": None}]
            )
        },
    )
    row = next(c for c in confirmations if c.ligand == "Quercetin" and c.target == "XO")
    assert row.level == "TRIAGE_ONLY"
    assert not any("measured" in e for e in row.evidence)


def test_the_frame_carries_evidence_and_blockers_as_columns() -> None:
    frame = confirmation_frame(
        classify_confirmation(
            docking=_docking(), orthogonal=_orthogonal(delta=4.5),
            plausibility=_plausibility(),
        )
    )
    for column in ("ligand", "target", "confirmation_level", "confirmation_blockers"):
        assert column in frame.columns
    assert len(frame) == 3


# ------------------------------------------------------------------------------ the claim gate


def _decisions(**kwargs: object) -> list:
    confirmations = classify_confirmation(
        docking=_docking(), orthogonal=_orthogonal(), plausibility=_plausibility(),
        qsar=_qsar(),
    )
    return evaluate_claims(
        confirmations,
        applicability=_applicability(),
        targets=_targets(),
        qsar=_qsar(),
        plausibility=_plausibility(),
        **kwargs,  # type: ignore[arg-type]
    )


def test_every_rule_has_its_requirement_written_out() -> None:
    assert set(GATE_RULES) == {"G1", "G2", "G3", "G4", "G5", "G6", "G7"}
    for rule, text in GATE_RULES.items():
        assert len(text) > 60, rule
    assert len(gate_rule_frame()) == len(GATE_RULES)


def test_a_confirmed_pair_in_a_real_pocket_is_promoted() -> None:
    by_pair = {(d.ligand, d.target): d for d in _decisions()}
    assert by_pair[("Quercetin", "XO")].promoted is True


def test_a_protein_protein_interface_blocks_on_g2_however_good_the_score() -> None:
    """IL6 has no small-molecule site; the score there is surface complementarity."""
    decision = {(d.ligand, d.target): d for d in _decisions()}[("Quercetin", "IL6")]
    assert decision.promoted is False
    assert "G2" in decision.blocking_rules


def test_a_polyelectrolyte_salt_blocks_on_g6_whatever_its_components_scored() -> None:
    decision = {
        (d.ligand, d.target): d for d in _decisions()
    }[("Chitosan salicylate", "XO")]
    assert decision.promoted is False
    assert "G6" in decision.blocking_rules


def test_every_rule_is_evaluated_rather_than_short_circuited() -> None:
    """A claim failing three rules must say so: fixing one of them will not promote it."""
    decision = {
        (d.ligand, d.target): d for d in _decisions()
    }[("Chitosan salicylate", "XO")]
    assert len(decision.blocking_rules) > 1
    assert "G1" in decision.blocking_rules


def test_raising_the_minimum_to_stage_3_blocks_a_stage_2_only_pair() -> None:
    confirmations = classify_confirmation(
        docking=_docking(), orthogonal=_orthogonal(), plausibility=_plausibility()
    )
    decisions = evaluate_claims(
        confirmations, minimum_confirmation="STAGE3_CONFIRMED", targets=_targets()
    )
    decision = {(d.ligand, d.target): d for d in decisions}[("Quercetin", "XO")]
    assert decision.confirmation_level == "STAGE2_CONFIRMED"
    assert decision.promoted is False
    assert "G1" in decision.blocking_rules


def test_a_fixture_backed_row_cannot_support_a_claim() -> None:
    confirmations = classify_confirmation(
        docking=_docking(), orthogonal=_orthogonal(), plausibility=_plausibility(),
        qsar=_qsar(),
    )
    decisions = evaluate_claims(
        confirmations,
        targets=_targets(),
        fixture_frames={
            "cnn_rescoring": pd.DataFrame(
                [{"ligand": "Quercetin", "result_source": "fixture", "CNNscore": 0.8}]
            )
        },
    )
    decision = {(d.ligand, d.target): d for d in decisions}[("Quercetin", "XO")]
    assert "G5" in decision.blocking_rules
    assert decision.promoted is False


def test_an_unknown_minimum_confirmation_is_refused_not_guessed() -> None:
    with pytest.raises(ValueError, match="unknown confirmation level"):
        evaluate_claims([], minimum_confirmation="PROBABLY_FINE")


def test_the_gate_table_names_the_blocking_rules_and_their_text() -> None:
    frame = claim_gate_frame(_decisions())
    assert {"ligand", "target", "promoted", "blocking_rules", "rule_text"} <= set(frame.columns)
    blocked = frame[~frame["promoted"].astype(bool)]
    assert not blocked.empty
    assert (blocked["blocking_rules"] != "none").all()


def test_a_blocked_row_is_kept_rather_than_dropped() -> None:
    """A shorter table reads as though everything in it passed."""
    frame = claim_gate_frame(_decisions())
    assert len(frame) == 3


# ----------------------------------------------------------------------------- the matrix


def test_a_disabled_stage_reads_not_run_rather_than_no_output() -> None:
    """"We did not ask" and "we asked and got nothing" are different facts."""
    matrix = funnel_matrix(
        ["Quercetin"],
        {"docking_affinity_matrix": _docking()},
        enabled_stages=["docking"],
    )
    row = matrix.iloc[0]
    assert row["docking"] == "reached"
    assert row["stage2_rescoring"] == "not_run"


def test_an_enabled_stage_that_wrote_nothing_reads_no_output() -> None:
    matrix = funnel_matrix(
        ["Quercetin"],
        {"docking_affinity_matrix": _docking(), "orthogonal_rescoring": pd.DataFrame()},
        enabled_stages=["docking", "stage2_rescoring"],
    )
    assert matrix.iloc[0]["stage2_rescoring"] == "no_output"


def test_a_stage_that_declined_this_species_reads_withheld_with_its_reason() -> None:
    matrix = funnel_matrix(
        ["Chitosan salicylate"],
        {
            "skin_penetration": pd.DataFrame(
                [
                    {
                        "ingredient": "Chitosan salicylate",
                        "provenance": "NOT_APPLICABLE",
                        "reason": "Potts-Guy does not apply to a polydisperse polymer",
                    }
                ]
            )
        },
        enabled_stages=["penetration"],
    )
    row = matrix.iloc[0]
    assert row["penetration"] == "withheld"
    assert "polydisperse" in row["penetration_reason"]


def test_the_summary_counts_every_level_present() -> None:
    summary = funnel_summary(
        [
            Confirmation("A", "X", "TRIAGE_ONLY"),
            Confirmation("B", "X", "STAGE2_CONFIRMED"),
            Confirmation("C", "X", "STAGE2_CONFIRMED"),
        ]
    )
    counts = dict(zip(summary["confirmation_level"], summary["rows"], strict=True))
    assert counts["STAGE2_CONFIRMED"] == 2
    assert counts["TRIAGE_ONLY"] == 1


# ------------------------------------------------------------------------- the calibration table


def test_an_uncalibrated_model_still_gets_a_row() -> None:
    """Omitting it reads as though the question was never asked."""
    summary = calibration_summary({})
    assert len(summary) == 3
    assert (summary["provenance"] == "NOT_APPLICABLE").all()
    assert (~summary["calibrated"].astype(bool)).all()


def test_a_supplied_fit_is_reported_with_its_n_and_what_it_was_compared_against() -> None:
    summary = calibration_summary(
        {
            "surface_film_calibration": pd.DataFrame(
                [{"r_squared": 0.82, "n_paired": 6, "rmse": 3.1}]
            )
        }
    )
    row = summary[summary["source_table"] == "surface_film_calibration"].iloc[0]
    assert bool(row["calibrated"]) is True
    assert int(row["n_paired"]) == 6
    assert "TEWL" in row["compared_against"]


def test_a_fit_on_too_few_points_is_not_called_a_calibration() -> None:
    summary = calibration_summary(
        {
            "seepage_calibration": pd.DataFrame(
                [{"r_squared": 0.99, "n_paired": MINIMUM_PAIRED - 1}]
            )
        }
    )
    row = summary[summary["source_table"] == "seepage_calibration"].iloc[0]
    assert bool(row["calibrated"]) is False


def test_the_table_reports_no_pooled_fit_across_stages() -> None:
    """The models predict different quantities; a combined R-squared has no referent."""
    summary = calibration_summary(
        {
            "surface_film_calibration": pd.DataFrame([{"r_squared": 0.82, "n_paired": 6}]),
            "seepage_calibration": pd.DataFrame([{"r_squared": 0.61, "n_paired": 9}]),
        }
    )
    assert len(summary) == 3
    assert "overall" not in {str(v).lower() for v in summary["model"]}


# --------------------------------------------------------------------------- export and import


def test_an_unknown_export_target_is_refused_with_the_known_ones(tmp_path: Path) -> None:
    with pytest.raises(FunnelError, match="unknown export target"):
        export_species({"A": {"smiles": "CCO"}}, tmp_path / "x.csv", target="schrodinger")


def test_exporting_nothing_is_refused_rather_than_writing_a_header(tmp_path: Path) -> None:
    with pytest.raises(FunnelError, match="no species"):
        export_species({}, tmp_path / "x.csv")


def test_a_field_the_run_does_not_have_is_written_empty_not_guessed(tmp_path: Path) -> None:
    """An invented CAS number returns somebody else's toxicology."""
    path, manifest = export_species(
        {"Quercetin": {"smiles": "c1cc(O)ccc1"}}, tmp_path / "q.csv", target="qsar_toolbox"
    )
    body = path.read_text(encoding="utf-8").splitlines()
    assert body[0].split(",") == list(EXPORT_TARGETS["qsar_toolbox"])
    assert body[1].endswith(",")
    assert json.loads(manifest.read_text())["species_count"] == 1


def test_each_target_gets_the_columns_that_tool_looks_a_structure_up_by(
    tmp_path: Path,
) -> None:
    for target, columns in EXPORT_TARGETS.items():
        path, _ = export_species(
            {"Quercetin": {"smiles": "c1cc(O)ccc1"}},
            tmp_path / f"{target}.csv",
            target=target,
        )
        assert path.read_text(encoding="utf-8").splitlines()[0].split(",") == list(columns)


# ------------------------------------------------------------------------------ end to end


def test_build_funnel_reads_a_run_and_writes_every_table(tmp_path: Path) -> None:
    tables = {
        "docking_affinity_matrix": _docking(),
        "orthogonal_rescoring": _orthogonal(),
        "pose_plausibility": _plausibility(),
        "qsar_predictions": _qsar(),
        "applicability_domain": _applicability(),
        "skin_targets": _targets(),
    }
    built, warnings = build_funnel(tables, enabled_stages=["docking", "stage2_rescoring"])
    for name in ("confirmation_levels", "claim_gate", "claim_gate_rules", "funnel_matrix"):
        assert name in built, name
    assert warnings

    written = write_tables(built, tmp_path)
    assert written
    reread = read_tables(tmp_path)
    assert set(reread) >= {"confirmation_levels", "claim_gate"}


def test_build_funnel_recomputes_nothing_it_was_not_given() -> None:
    """A table the run did not write is absent, which is what lets the matrix say 'not run'."""
    built, _ = build_funnel({"docking_affinity_matrix": _docking()})
    assert "cnn_rescoring" not in built
    assert set(built["confirmation_levels"]["confirmation_level"]) == {"TRIAGE_ONLY"}


def test_the_master_summary_join_keeps_every_row_and_blanks_nothing() -> None:
    summary = pd.DataFrame(
        [
            {"Ingredient": "Quercetin", "Target (PDB)": "XO (3NVY)"},
            {"Ingredient": "Never docked", "Target (PDB)": "XO (3NVY)"},
        ]
    )
    joined = join_confirmation(
        summary,
        classify_confirmation(
            docking=_docking(), orthogonal=_orthogonal(), plausibility=_plausibility()
        ),
    )
    assert len(joined) == 2
    levels = dict(zip(joined["Ingredient"], joined["confirmation_level"], strict=True))
    assert levels["Quercetin"] == "STAGE2_CONFIRMED"
    assert levels["Never docked"] == "TRIAGE_ONLY"


def test_the_join_reads_a_bracketed_target_header_rather_than_falling_through() -> None:
    """``itertuples`` renames "Target (PDB)" to a positional ``_2``.

    Fetching it as an attribute therefore misses, every row falls through to TRIAGE_ONLY, and
    the result reads as a cautious screen rather than as a join that never happened. This is
    the regression test for that, and it is why the join reads the columns directly.
    """
    summary = pd.DataFrame([{"Ingredient": "Quercetin", "Target (PDB)": "XO (3NVY)"}])
    joined = join_confirmation(
        summary,
        classify_confirmation(
            docking=_docking(), orthogonal=_orthogonal(), plausibility=_plausibility()
        ),
    )
    assert joined.loc[0, "confirmation_level"] == "STAGE2_CONFIRMED"
    assert "vinardo" in joined.loc[0, "confirmation_evidence"]


def test_a_summary_without_the_expected_columns_is_returned_untouched() -> None:
    summary = pd.DataFrame([{"Compound": "Quercetin", "Receptor": "XO"}])
    joined = join_confirmation(summary, classify_confirmation(docking=_docking()))
    assert list(joined.columns) == ["Compound", "Receptor"]
