"""Report bundle assembly, figure rendering, the end-to-end pipeline and the CLI."""

from __future__ import annotations

import json

import pandas as pd
import pytest
from typer.testing import CliRunner

from insilico_derm.cli import app
from insilico_derm.config import load_config
from insilico_derm.pipeline import run_pipeline
from insilico_derm.reporting.figures import render_figures
from insilico_derm.reporting.report import write_report
from insilico_derm.reporting.tables import (
    MASTER_SUMMARY_COLUMNS,
    SAFETY_SCORECARD_COLUMNS,
    dermo_cosmetic_master_summary,
    safety_scorecard,
    to_markdown,
    write_tables,
)

runner = CliRunner()


def test_to_markdown_escapes_pipes() -> None:
    frame = pd.DataFrame({"a": ["x|y"], "b": [1.5]})
    text = to_markdown(frame)
    assert "x\\|y" in text
    assert "| --- | --- |" in text


def test_to_markdown_truncates_and_says_so() -> None:
    frame = pd.DataFrame({"a": range(100)})
    text = to_markdown(frame, max_rows=5)
    assert "Showing 5 of 100 rows" in text


def test_to_markdown_handles_empty() -> None:
    assert "No rows" in to_markdown(pd.DataFrame())


def test_write_tables_formats(tmp_path) -> None:
    written = write_tables(
        {"demo": pd.DataFrame({"a": [1, 2]})}, tmp_path, formats=("csv", "json")
    )
    assert len(written["demo"]) == 2
    assert (tmp_path / "demo.csv").exists()
    assert json.loads((tmp_path / "demo.json").read_text())[0]["a"] == 1


def test_master_summary_column_order_is_fixed() -> None:
    affinity = pd.DataFrame(
        [{"ligand": "A", "target": "TNF_ALPHA", "dg_kcal_mol": -8.0, "ki_value": 1.2,
          "ki_unit": "uM", "ligand_efficiency": 0.4, "clogp": 2.0}]
    )
    docking = pd.DataFrame([{"ligand": "A", "target": "TNF_ALPHA", "provenance": "DOCKED",
                             "engine": "vina"}])
    penetration = pd.DataFrame([{"ingredient": "A", "mw_da": 300.0, "clogp": 2.0,
                                 "log_kp_cm_h": -2.1,
                                 "primary_skin_layer": "Viable Epidermis"}])
    interactions = pd.DataFrame([{"ligand": "A", "target": "TNF_ALPHA",
                                  "key_residues": "TYR59A;LEU57A", "n_hbonds": 2}])
    markers = pd.DataFrame([{"ingredient": "A", "marker": "TNF_ALPHA",
                             "predicted_pct_change": -35.0}])
    targets = pd.DataFrame([{"target": "TNF_ALPHA", "pdb_id": "2AZ5"}])
    summary = dermo_cosmetic_master_summary(
        docking, affinity, penetration, interactions, markers, target_meta=targets
    )
    assert list(summary.columns) == list(MASTER_SUMMARY_COLUMNS)
    row = summary.iloc[0]
    assert row["Target (PDB)"] == "TNF_ALPHA (2AZ5)"
    assert row["Ki"] == "1.2 uM"
    assert row["Predicted dTNF-a (%)"] == pytest.approx(-35.0)
    assert "PREDICTED_MODEL" in row["Provenance"]


def test_master_summary_is_empty_without_affinity() -> None:
    empty = dermo_cosmetic_master_summary(
        pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    )
    assert list(empty.columns) == list(MASTER_SUMMARY_COLUMNS)
    assert empty.empty


def test_safety_scorecard_column_order(probe_ligands, safety_kb) -> None:
    from insilico_derm.skin_pharma.safety import safety_frame

    detail = safety_frame(probe_ligands, safety_kb)
    card = safety_scorecard(detail)
    assert list(card.columns) == list(SAFETY_SCORECARD_COLUMNS)
    assert len(card) == len(probe_ligands)
    assert (card["Provenance"] == "IN_SILICO_ALERT").all()


def test_report_bundle_contents(tmp_path) -> None:
    tables = {
        "docking_affinity_matrix": pd.DataFrame(
            [{"ligand": "A", "target": "T", "dg_kcal_mol": -8.0, "provenance": "DOCKED"}]
        ),
        "safety_scorecard": pd.DataFrame(
            [{"Ingredient": "A", "Irritation Tier": "LOW_CONCERN",
              "Overall Safety Flag": "GREEN", "Provenance": "IN_SILICO_ALERT"}]
        ),
    }
    bundle = write_report(tables, tmp_path / "bundle", meta={"engine": "vina", "seed": 1},
                          figures=False, config_yaml="run:\n  seed: 1\n")
    assert bundle.markdown and bundle.markdown.exists()
    assert bundle.html and bundle.html.exists()
    assert (tmp_path / "bundle" / "tables" / "docking_affinity_matrix.csv").exists()
    assert (tmp_path / "bundle" / "resolved_config.yaml").exists()
    manifest = json.loads(bundle.manifest.read_text())
    assert "disclaimer" in manifest and "caveats" in manifest
    text = bundle.markdown.read_text()
    assert "DOCKED" in text                     # provenance legend
    assert "OECD TG 439" in text                # disclaimer is always present


def test_report_marks_mock_runs_loudly(tmp_path) -> None:
    tables = {"docking_affinity_matrix": pd.DataFrame(
        [{"ligand": "A", "target": "T", "dg_kcal_mol": -5.0, "provenance": "MOCK_DRY_RUN"}]
    )}
    bundle = write_report(tables, tmp_path / "mock", meta={"engine": "mock"}, figures=False)
    assert "mock" in bundle.markdown.read_text().lower()
    assert "no physical meaning" in bundle.html.read_text()


def test_safety_heatmap_reads_the_renamed_scorecard(tmp_path, probe_ligands,
                                                    safety_kb) -> None:
    """The heatmap must work from the display-renamed table too, not just the detail table."""
    from insilico_derm.reporting.figures import _safety_frame, safety_alerts_heatmap
    from insilico_derm.skin_pharma.safety import safety_frame as build_safety

    detail = build_safety(probe_ligands, safety_kb)
    card = safety_scorecard(detail)
    translated = _safety_frame({"safety_scorecard": card})
    assert "ingredient" in translated.columns
    assert set(translated["ingredient"]) == set(detail["ingredient"])
    assert translated["irritation_tier"].isin(
        {"LOW_CONCERN", "MODERATE_IRRITATION_ALERT", "HIGH_CORROSION_ALERT"}
    ).all()

    path = safety_alerts_heatmap({"safety_scorecard": card}, tmp_path / "heat.png", 72)
    assert path is not None and path.exists()
    # And the detail table must take priority when both are present.
    assert _safety_frame({"safety_detail": detail, "safety_scorecard": card}).equals(detail)


def test_figures_skip_missing_data(tmp_path) -> None:
    written = render_figures({}, tmp_path)
    assert written == {}


def test_figures_render_from_minimal_context(tmp_path) -> None:
    context = {
        "docking_affinity_matrix": pd.DataFrame(
            [
                {"ligand": f"L{i}", "target": t, "dg_kcal_mol": -6.0 - 0.3 * i,
                 "class": "demo"}
                for i in range(4) for t in ("T1", "T2")
            ]
        ),
        "skin_penetration": pd.DataFrame(
            [
                {"ingredient": f"L{i}", "pct_surface_occlusive": 10.0,
                 "pct_stratum_corneum": 50.0, "pct_viable_epidermis": 30.0,
                 "pct_papillary_reticular_dermis": 10.0}
                for i in range(4)
            ]
        ),
        "marker_predictions": pd.DataFrame(
            [
                {"ingredient": f"L{i}", "marker": "TNF_ALPHA", "marker_label": "TNF",
                 "predicted_pct_change": -20.0 - i, "pct_change_ci95_low": -40.0 - i,
                 "pct_change_ci95_high": -5.0 - i}
                for i in range(4)
            ]
        ),
        "safety_scorecard": pd.DataFrame(
            [
                {"ingredient": f"L{i}", "irritation_tier": "LOW_CONCERN",
                 "dpra_alert_domains": "none", "pre_pro_hapten_alerts": "none",
                 "llna_potency_proxy": "Non-Sensitizer (Predicted)",
                 "phototoxicity_alert": "LOW_CONCERN", "irritation_triggers": "none",
                 "dpra_mechanisms": "none", "phototoxicity_triggers": "none"}
                for i in range(4)
            ]
        ),
    }
    written = render_figures(context, tmp_path, dpi=72)
    assert {"ranked_affinity", "score_distributions", "skin_penetration_map",
            "binding_energy_matrix", "marker_modulation_panel",
            "safety_alerts_heatmap"} <= set(written)
    for path in written.values():
        assert path.exists() and path.stat().st_size > 1000


# ----------------------------------------------------------------- end to end


@pytest.fixture(scope="module")
def pipeline_result(tmp_path_factory, repo_root):
    out = tmp_path_factory.mktemp("pipeline")
    cfg = load_config(repo_root / "configs" / "default.yaml")
    cfg.run.out_dir = out / "run"
    cfg.run.name = "pytest-run"
    cfg.skin_pharma.targets_config = repo_root / "configs" / "skin_targets.yaml"
    cfg.safety.alerts_config = repo_root / "configs" / "safety_alerts.yaml"
    cfg.safety.uv_epsilon_csv = repo_root / "data" / "demo" / "uv_epsilon_demo.csv"
    cfg.skin_pharma.markers.n_monte_carlo = 200
    cfg.stats.bootstrap_iterations = 200
    cfg.reports.dpi = 72
    return run_pipeline(
        cfg,
        ligand_source=repo_root / "data" / "demo" / "ingredients.csv",
        receptor_dir=repo_root / "data" / "demo" / "receptors",
        target_ids=["TNF_ALPHA", "IL6", "KEAP1", "MMP1"],
        assay_csv=repo_root / "data" / "demo" / "assays" / "hacat_elisa_demo.csv",
    )


def test_pipeline_produces_every_core_table(pipeline_result) -> None:
    expected = {
        "ligand_descriptors", "structure_qc", "docking_affinity_matrix",
        "interaction_fingerprints", "admet_scorecard", "skin_penetration",
        "marker_predictions", "safety_scorecard", "dermo_cosmetic_master_summary",
        "descriptive_statistics", "statistical_comparisons", "correlation_analysis",
        "skin_targets", "quantum_descriptors",
    }
    assert expected <= set(pipeline_result.tables)
    for name in expected:
        assert not pipeline_result.table(name).empty, name


def test_pipeline_docking_covers_the_full_grid(pipeline_result) -> None:
    matrix = pipeline_result.table("docking_affinity_matrix")
    assert matrix["target"].nunique() == 4
    assert len(matrix) == matrix["ligand"].nunique() * 4
    assert matrix["dg_kcal_mol"].notna().all()
    assert (matrix["provenance"] == "MOCK_DRY_RUN").all()


def test_pipeline_marker_predictions_are_tagged(pipeline_result) -> None:
    markers = pipeline_result.table("marker_predictions")
    assert (markers["provenance"] == "PREDICTED_MODEL").all()
    assert markers["marker"].isin({"ROS", "TNF_ALPHA", "IL6", "IL1B", "MMP1"}).all()


def test_pipeline_calibration_ran(pipeline_result) -> None:
    calibration = pipeline_result.table("marker_calibration")
    assert not calibration.empty
    assert (calibration["provenance"] == "CALIBRATED_ON_MEASURED_DATA").all()
    assert calibration["r2"].between(-5, 1).all()


def test_pipeline_uv_epsilon_reached_the_scorecard(pipeline_result) -> None:
    card = pipeline_result.table("safety_scorecard")
    bergapten = card[card["Ingredient"] == "Bergapten"].iloc[0]
    assert bergapten["Phototoxicity Alert"] == "HIGH"
    assert float(bergapten["UV epsilon (if supplied)"]) >= 1000.0


def test_pipeline_report_bundle(pipeline_result) -> None:
    bundle = pipeline_result.report
    assert bundle is not None
    assert bundle.markdown.exists() and bundle.html.exists()
    assert len(bundle.figures) >= 6
    assert (bundle.out_dir / "manifest.json").exists()
    assert (bundle.out_dir / "resolved_config.yaml").exists()


def test_pipeline_is_reproducible(tmp_path, repo_root) -> None:
    """Two runs with the same seed must give identical docking scores."""
    def once(tag: str) -> pd.Series:
        cfg = load_config(repo_root / "configs" / "default.yaml")
        cfg.run.out_dir = tmp_path / tag
        cfg.reports.figures = False
        cfg.rescore.enabled = False
        cfg.skin_pharma.enabled = False
        cfg.safety.enabled = False
        cfg.admet.enabled = False
        cfg.skin_pharma.targets_config = repo_root / "configs" / "skin_targets.yaml"
        result = run_pipeline(
            cfg,
            ligand_source=repo_root / "data" / "demo" / "ingredients.csv",
            receptor_dir=repo_root / "data" / "demo" / "receptors",
            target_ids=["TNF_ALPHA"],
            write_reports=False,
        )
        return result.table("docking_affinity_matrix").set_index("ligand")["dg_kcal_mol"]

    pd.testing.assert_series_equal(once("a"), once("b"))


def test_pipeline_requires_ligands() -> None:
    with pytest.raises(ValueError, match="ligand_source is required"):
        run_pipeline(None)


# ------------------------------------------------------------------------- CLI


def test_cli_version() -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert "insilico-derm" in result.stdout
    assert "OECD" in result.stdout


def test_cli_safety(tmp_path, repo_root) -> None:
    result = runner.invoke(
        app,
        ["safety", "--ligands", str(repo_root / "data" / "demo" / "ingredients.csv"),
         "--config", str(repo_root / "configs" / "default.yaml"), "--out", str(tmp_path)],
    )
    assert result.exit_code == 0, result.stdout
    card = pd.read_csv(tmp_path / "tables" / "safety_scorecard.csv")
    assert len(card) >= 20
    assert "Alert libraries loaded" in result.stdout


def test_cli_admet(tmp_path, repo_root) -> None:
    result = runner.invoke(
        app,
        ["admet", "--ligands", str(repo_root / "data" / "demo" / "ingredients.csv"),
         "--out", str(tmp_path)],
    )
    assert result.exit_code == 0, result.stdout
    assert (tmp_path / "tables" / "admet_scorecard.csv").exists()


def test_cli_dock_then_report(tmp_path, repo_root) -> None:
    out = tmp_path / "run"
    dock = runner.invoke(
        app,
        ["dock", "--ligands", str(repo_root / "data" / "demo" / "ingredients.csv"),
         "--receptors", str(repo_root / "data" / "demo" / "receptors"),
         "--config", str(repo_root / "configs" / "default.yaml"),
         "--targets", "TNF_ALPHA", "--out", str(out), "--engine", "mock"],
    )
    assert dock.exit_code == 0, dock.stdout
    assert "engine=mock" in dock.stdout + str(dock.stderr)
    matrix = pd.read_csv(out / "tables" / "docking_affinity_matrix.csv")
    assert len(matrix) >= 20

    report = runner.invoke(app, ["report", "--from-dir", str(out), "--max-rows", "10"])
    assert report.exit_code == 0, report.stdout
    assert (out / "report.md").exists()


def test_cli_dock_requires_receptors(tmp_path, repo_root) -> None:
    result = runner.invoke(
        app, ["dock", "--ligands", str(repo_root / "data" / "demo" / "ingredients.csv")]
    )
    assert result.exit_code != 0


def test_cli_report_rejects_missing_tables(tmp_path) -> None:
    result = runner.invoke(app, ["report", "--from-dir", str(tmp_path)])
    assert result.exit_code != 0
