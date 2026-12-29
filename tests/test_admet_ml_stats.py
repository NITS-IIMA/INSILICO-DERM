"""ADME/T predictors and importers, ML rescoring splits, and the statistics layer."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from rdkit import Chem

from insilico_derm.admet.importers import load_external_table, merge_external_admet
from insilico_derm.admet.predictors import admet_frame, predict_admet
from insilico_derm.ml.features import build_feature_matrix
from insilico_derm.ml.rescore import train_rescorer
from insilico_derm.ml.splits import leakage_report, murcko_scaffold, random_split, scaffold_split
from insilico_derm.stats.correlation import bootstrap_ci, classification_metrics, correlation_table
from insilico_derm.stats.descriptive import describe_series, descriptive_table
from insilico_derm.stats.tests import (
    compare_groups,
    comparison_table,
    correct_pvalues,
    posthoc_table,
)

# ------------------------------------------------------------------------ ADME/T


def test_admet_flags_nitroaromatic_mutagen() -> None:
    row = predict_admet(Chem.MolFromSmiles("Nc1ccc([N+](=O)[O-])cc1"), name="4-nitroaniline")
    assert row["ames_alert"] is True
    assert "AMES_AROMATIC_NITRO" in row["ames_alerts"]
    assert row["admet_overall_flag"] in ("AMBER", "RED")
    assert row["provenance"] == "PREDICTED_RULE_BASED"


def test_admet_passes_a_benign_humectant() -> None:
    row = predict_admet(Chem.MolFromSmiles("OCC(O)CO"), name="Glycerin")
    assert row["ames_alert"] is False
    assert row["carcinogenicity_alert"] is False
    assert row["admet_overall_flag"] == "GREEN"


def test_admet_absorption_classes_differ() -> None:
    lipophilic = predict_admet(Chem.MolFromSmiles("CCCCCCCCCCCCCCCCCCCC"), name="C20")
    balanced = predict_admet(Chem.MolFromSmiles("CC(=O)Nc1ccc(O)cc1"), name="paracetamol")
    assert lipophilic["gi_absorption"] == "Low"
    assert balanced["gi_absorption"] in ("High", "Moderate")


def test_admet_every_endpoint_states_its_basis() -> None:
    row = predict_admet(Chem.MolFromSmiles("CCO"), name="ethanol")
    for key in ("absorption_basis", "distribution_basis", "metabolism_basis",
                "excretion_basis", "acute_tox_basis"):
        assert row[key]


def test_admet_frame(small_ligands) -> None:
    frame = admet_frame(small_ligands)
    assert len(frame) == len(small_ligands)
    assert "acute_oral_toxicity_class" in frame.columns


def test_external_import_is_prefixed(tmp_path) -> None:
    path = tmp_path / "ext.csv"
    path.write_text("Name,Ames,LD50\nQuercetin,0,5000\nRetinol,0,1510\n", encoding="utf-8")
    frame = load_external_table(path, source="ADMETlab-demo")
    assert list(frame["ligand"]) == ["Quercetin", "Retinol"]
    assert "ext_ames" in frame.columns and "ext_ld50_mg_kg" in frame.columns
    assert (frame["ext_source"] == "ADMETlab-demo").all()


def test_merge_external_keeps_local_rows(tmp_path, small_ligands) -> None:
    local = admet_frame(small_ligands)
    path = tmp_path / "ext.csv"
    path.write_text("Name,Ames\nQuercetin,1\n", encoding="utf-8")
    merged = merge_external_admet(local, path)
    assert len(merged) == len(local)
    assert merged.loc[merged["ligand"] == "Quercetin", "ext_ames"].iloc[0] == 1
    assert merge_external_admet(local, None) is local


# ----------------------------------------------------------------------- splits


def test_murcko_scaffold() -> None:
    assert murcko_scaffold("c1ccccc1CCN") == "c1ccccc1"
    assert murcko_scaffold("CCCC") == "ACYCLIC"
    assert murcko_scaffold("not-a-smiles") == "INVALID"


def _toy_frame() -> pd.DataFrame:
    scaffolds = ["c1ccccc1", "c1ccncc1", "C1CCCCC1", "c1ccc2ccccc2c1"]
    rows = []
    for i, scaffold in enumerate(scaffolds):
        for j in range(5):
            rows.append(
                {
                    "ligand": f"L{i}_{j}",
                    "smiles": scaffold + "C" * (j + 1),
                    "inchikey": f"KEY{i}{j}",
                    "target": "T1",
                    "dg_kcal_mol": -6.0 - 0.3 * i - 0.1 * j,
                    "mw": 200 + 14 * j,
                    "clogp": 2.0 + 0.2 * j,
                    "tpsa": 40.0,
                    "hbd": 1, "hba": 2, "rotatable_bonds": j, "heavy_atoms": 10 + j,
                    "aromatic_rings": 1, "fraction_csp3": 0.3, "molar_refractivity": 60.0,
                    "formal_charge": 0, "n_hbonds": j, "n_hydrophobic": 5,
                    "n_pi_stacking": 0, "n_cation_pi": 0, "n_salt_bridges": 0,
                    "n_metal_contacts": 0, "n_interacting_residues": 4 + j,
                    "hbond_min_distance_a": 2.9, "ligand_efficiency": 0.4,
                    "score_mean_kcal_mol": -5.5, "score_spread_kcal_mol": 1.0, "n_poses": 9,
                }
            )
    return pd.DataFrame(rows)


def test_scaffold_split_keeps_scaffolds_together() -> None:
    frame = _toy_frame()
    train, val, test, report = scaffold_split(frame, test_size=0.25, val_size=0.25, seed=0)
    assert len(train) + len(val) + len(test) == len(frame)
    report = leakage_report(frame, train, val, test, report)
    assert report.leaked_scaffolds == []
    assert report.leaked_ligands == []
    assert report.clean is True


def test_random_split_grouped_by_ligand_has_no_row_leakage() -> None:
    frame = _toy_frame()
    train, val, test, report = random_split(frame, group_column="ligand", seed=1)
    report = leakage_report(frame, train, val, test, report)
    assert report.leaked_ligands == []
    assert report.n_groups == frame["ligand"].nunique()


def test_leakage_is_reported_when_present() -> None:
    frame = _toy_frame()
    indices = np.arange(len(frame))
    report = leakage_report(
        frame, indices, indices, indices,
        scaffold_split(frame, seed=0)[3],
    )
    assert report.clean is False
    assert report.leaked_ligands


def test_feature_matrix_shape_and_one_hot() -> None:
    frame = _toy_frame()
    X, names, used = build_feature_matrix(frame)
    assert X.shape[0] == len(frame)
    assert any(n.startswith("target_") for n in names)
    assert len(used) == len(frame)
    assert np.isfinite(X).all()


def test_feature_matrix_imputes_missing_values() -> None:
    frame = _toy_frame()
    frame.loc[0, "hbond_min_distance_a"] = np.nan
    X, _, _ = build_feature_matrix(frame)
    assert np.isfinite(X).all()


def test_rescorer_self_consistency_mode_is_flagged() -> None:
    model, report = train_rescorer(_toy_frame(), ensemble_size=3, n_estimators=10, seed=0)
    assert report.mode == "self_consistency"
    assert any("No experimental labels" in w for w in report.warnings)
    assert model is not None
    assert "rescore_pred" in report.predictions.columns
    assert (report.predictions["rescore_sigma"] >= 0).all()
    assert (
        report.predictions["rescore_ci95_high"] >= report.predictions["rescore_ci95_low"]
    ).all()


def test_rescorer_supervised_mode() -> None:
    frame = _toy_frame()
    frame["pic50"] = -frame["dg_kcal_mol"] * 0.9 + 0.2
    model, report = train_rescorer(frame, label_column="pic50", ensemble_size=4,
                                   n_estimators=15, seed=0)
    assert report.mode == "supervised"
    assert report.target_name == "pic50"
    assert model is not None
    assert not report.importance.empty


def test_rescorer_skips_tiny_datasets() -> None:
    tiny = _toy_frame().head(4)
    model, report = train_rescorer(tiny, ensemble_size=2, n_estimators=5)
    assert model is None
    assert any("usable row" in w for w in report.warnings)


# ------------------------------------------------------------------- statistics


def test_describe_series_handles_empty() -> None:
    result = describe_series([])
    assert all(np.isnan(v) for v in result.values())


def test_describe_series_values() -> None:
    result = describe_series([1.0, 2.0, 3.0, 4.0])
    assert result["n"] == 4
    assert result["mean"] == pytest.approx(2.5)
    assert result["median"] == pytest.approx(2.5)
    assert result["iqr"] == pytest.approx(1.5)


def test_descriptive_table_groups() -> None:
    frame = pd.DataFrame({"dg_kcal_mol": [-7, -6, -5, -4.0], "target": ["A", "A", "B", "B"]})
    table = descriptive_table(frame, "dg_kcal_mol", ["target"])
    assert set(table["group"]) == {"all", "A", "B"}


def test_normal_data_selects_parametric_test() -> None:
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(
        {
            "value": np.concatenate([rng.normal(0, 1, 30), rng.normal(2, 1, 30)]),
            "group": ["a"] * 30 + ["b"] * 30,
        }
    )
    result = compare_groups(frame, "value", "group")
    assert result.test == "Welch t-test"
    assert result.effect_size_name == "hedges_g"
    assert result.p_value < 0.01


def test_skewed_data_selects_nonparametric_test() -> None:
    rng = np.random.default_rng(1)
    frame = pd.DataFrame(
        {
            "value": np.concatenate([rng.exponential(1, 40), rng.exponential(4, 40)]),
            "group": ["a"] * 40 + ["b"] * 40,
        }
    )
    result = compare_groups(frame, "value", "group")
    assert result.test == "Mann-Whitney U"
    assert result.effect_size_name == "rank_biserial_r"


def test_three_groups_produce_posthoc() -> None:
    rng = np.random.default_rng(2)
    frame = pd.DataFrame(
        {
            "value": np.concatenate([rng.normal(m, 1, 20) for m in (0, 1, 2)]),
            "group": ["a"] * 20 + ["b"] * 20 + ["c"] * 20,
        }
    )
    result = compare_groups(frame, "value", "group")
    assert "ANOVA" in result.test
    assert not result.posthoc.empty
    table = posthoc_table([result], method="fdr_bh")
    assert {"p_value_adjusted", "significant"} <= set(table.columns)
    assert len(table) == 3


def test_single_group_does_not_crash() -> None:
    frame = pd.DataFrame({"value": [1.0, 2.0, 3.0], "group": ["a"] * 3})
    result = compare_groups(frame, "value", "group")
    assert result.test == "not_run"
    assert np.isnan(result.p_value)


def test_pvalue_correction_methods() -> None:
    raw = [0.001, 0.02, 0.04, 0.3]
    for method in ("fdr_bh", "bonferroni", "holm"):
        adjusted = correct_pvalues(raw, method=method)
        assert np.all(adjusted >= np.asarray(raw) - 1e-12)
        assert np.all(adjusted <= 1.0)
    assert np.allclose(correct_pvalues(raw, method="none"), raw)


def test_comparison_table_adds_adjusted_pvalues() -> None:
    rng = np.random.default_rng(3)
    frame = pd.DataFrame(
        {
            "value": np.concatenate([rng.normal(0, 1, 25), rng.normal(1.5, 1, 25)]),
            "group": ["a"] * 25 + ["b"] * 25,
        }
    )
    table = comparison_table([compare_groups(frame, "value", "group")], method="bonferroni")
    assert table["correction_method"].iloc[0] == "bonferroni"
    assert table["significant"].iloc[0] in (True, False)


def test_bootstrap_ci_brackets_the_estimate() -> None:
    rng = np.random.default_rng(4)
    x = rng.normal(0, 1, 60)
    y = 0.8 * x + rng.normal(0, 0.4, 60)
    low, high = bootstrap_ci(lambda a, b: np.corrcoef(a, b)[0, 1], x, y,
                             n_iterations=400, seed=0)
    r = np.corrcoef(x, y)[0, 1]
    assert low < r < high


def test_bootstrap_ci_needs_enough_data() -> None:
    low, high = bootstrap_ci(lambda a, b: np.corrcoef(a, b)[0, 1],
                             np.array([1.0]), np.array([2.0]))
    assert np.isnan(low) and np.isnan(high)


def test_correlation_table_reports_ccc() -> None:
    rng = np.random.default_rng(5)
    frame = pd.DataFrame({"a": rng.normal(0, 1, 40)})
    frame["b"] = frame["a"] + rng.normal(0, 0.2, 40)
    table = correlation_table(frame, [("a", "b")], bootstrap_iterations=200)
    assert table["pearson_r"].iloc[0] > 0.8
    assert "lin_ccc" in table.columns
    assert table["pearson_ci95_low"].iloc[0] < table["pearson_r"].iloc[0]


def test_correlation_table_handles_constant_columns() -> None:
    frame = pd.DataFrame({"a": [1.0] * 10, "b": range(10)})
    table = correlation_table(frame, [("a", "b")], bootstrap_iterations=50)
    assert table["note"].iloc[0] != ""


def test_classification_metrics_direction() -> None:
    scores = np.array([-9.0, -8.5, -8.0, -5.0, -4.5, -4.0])
    labels = np.array([1, 1, 1, 0, 0, 0])
    result = classification_metrics(scores, labels, bootstrap_iterations=200)
    assert result["auroc"] == pytest.approx(1.0)
    assert result["n_actives"] == 3


def test_classification_metrics_requires_two_classes() -> None:
    result = classification_metrics([1.0, 2.0, 3.0], [1, 1, 1])
    assert result["auroc"] is None
