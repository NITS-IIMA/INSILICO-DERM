"""Contracts for the Phase 2 safety bridge: external QSAR, Toxtree and the QSAR Toolbox.

Every stage here turns someone else's file into a row in this package's tables, and each one
can fail by producing a confident-looking row instead of an error: a class label read as a
number, an out-of-domain extrapolation that lost its flag, a missing verdict reported as a
negative one, or a stand-in value presented as a measurement. The tests pin those places.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from insilico_derm.config import RunConfig
from insilico_derm.provenance import PROVENANCE_TAGS
from insilico_derm.safety_bridge.qsar import (
    AD_FLAGS,
    RELIABILITY_LEVELS,
    UNRELIABLE_LEVELS,
    QsarImportError,
    QsarPrediction,
    import_generic,
    import_opera,
    import_vega,
    load_qsar,
    normalise_vega_domain,
    normalise_vega_reliability,
    qsar_frame,
    qsar_warnings,
)
from insilico_derm.safety_bridge.toolbox_api import (
    BASE_URL_TEMPLATE,
    DEFAULT_ROUTES,
    VERIFIED_ROUTES,
    ToolboxClient,
    ToolboxRecord,
    ToolboxUnavailable,
    query_toolbox,
    toolbox_frame,
    toolbox_warnings,
)
from insilico_derm.safety_bridge.toxtree import (
    CRAMER_TTC_UG_PERSON_DAY,
    TOXTREE_MODULES,
    ToxtreeResult,
    ToxtreeUnavailable,
    assess_with_toxtree,
    normalise_cramer_class,
    parse_toxtree_output,
    resolve_toxtree_jar,
    run_toxtree,
    toxtree_frame,
    toxtree_warnings,
)

FIXTURES = Path(__file__).parent / "fixtures" / "safety_bridge"
OPERA = FIXTURES / "qsar" / "opera_sample.csv"
VEGA = FIXTURES / "qsar" / "vega_sample.csv"
GENERIC = FIXTURES / "qsar" / "generic_sample.csv"


# ------------------------------------------------------------------ OPERA
def test_opera_endpoints_are_discovered_from_the_header() -> None:
    """A file produced with a different endpoint selection imports without a code change."""
    predictions = import_opera(OPERA)
    endpoints = {p.endpoint for p in predictions}
    assert endpoints == {"LogP", "LD50", "GHS"}
    assert len(predictions) == 9


def test_opera_companion_columns_are_read_into_their_own_fields() -> None:
    logp = next(
        p for p in import_opera(OPERA) if p.ligand == "niacinamide" and p.endpoint == "LogP"
    )
    assert logp.value == pytest.approx(-0.37)
    assert logp.ad_flag == "in"
    assert logp.ad_score == pytest.approx(0.874)
    assert logp.prediction_range == "[-0.52:-0.21]"
    assert "0.78" in logp.reliability_note


def test_a_category_label_is_not_read_as_a_number() -> None:
    """GHS category 4 and 5 are names spelled with digits.

    Read as numbers they get averaged, ranked and interpolated, and a mean GHS category of 4.5
    means nothing at all. The quantitative endpoints beside them must still parse as floats, so
    the distinction cannot be made by refusing to parse anything.
    """
    predictions = import_opera(OPERA)
    ghs = [p for p in predictions if p.endpoint == "GHS" and p.value is not None]
    assert ghs, "the fixture must carry a GHS column for this test to mean anything"
    assert all(isinstance(p.value, str) for p in ghs)
    assert {p.value for p in ghs} == {"5", "4"}

    ld50 = [p for p in predictions if p.endpoint == "LD50" and p.value is not None]
    assert all(isinstance(p.value, float) for p in ld50)


def test_an_out_of_domain_prediction_keeps_its_value_and_its_flag() -> None:
    """The value is the model's honest extrapolation; the flag is how to read it."""
    quercetin = next(
        p for p in import_opera(OPERA) if p.ligand == "quercetin" and p.endpoint == "LD50"
    )
    assert quercetin.value == pytest.approx(3.45)
    assert quercetin.ad_flag == "out"
    assert quercetin.usable_for_claim is False


def test_a_structure_opera_declined_to_predict_keeps_its_domain_verdict() -> None:
    """An out-of-domain call is usually *why* there is no prediction.

    Reporting the domain as unknown on a row OPERA explicitly placed outside it would throw
    away the explanation and leave a blank that reads as "not assessed".
    """
    rows = [p for p in import_opera(OPERA) if p.ligand == "chitosan repeat unit"]
    assert len(rows) == 3
    assert all(p.value is None for p in rows)
    assert all(p.ad_flag == "out" for p in rows)
    assert all("no prediction" in p.reliability_note for p in rows)


def test_the_polymer_gets_no_number_from_any_endpoint() -> None:
    """The project's standing rule, enforced at the importer.

    A polyelectrolyte sits outside every one of these models. The row that says so is the
    finding; a number attached to it would be the defect.
    """
    for row in (p for p in import_opera(OPERA) if "chitosan" in p.ligand):
        assert row.value is None
        assert row.usable_for_claim is False


def test_opera_endpoints_can_be_restricted() -> None:
    predictions = import_opera(OPERA, models=["logp"])
    assert {p.endpoint for p in predictions} == {"LogP"}


def test_opera_identifiers_are_kept_for_matching_by_cas() -> None:
    """A row that cannot be matched to a ligand by name can often be matched by CAS."""
    logp = next(p for p in import_opera(OPERA) if p.ligand == "quercetin")
    assert logp.identifiers["CAS"] == "117-39-5"
    assert logp.identifiers["DTXSID"] == "DTXSID3021441"


def test_a_file_with_no_prediction_column_is_refused_with_what_it_found(
    tmp_path: Path,
) -> None:
    stranger = tmp_path / "not_opera.csv"
    stranger.write_text("name,logp\nniacinamide,-0.37\n", encoding="utf-8")
    with pytest.raises(QsarImportError, match="no OPERA prediction column"):
        import_opera(stranger)


# ------------------------------------------------------------------- VEGA
def test_vega_reliability_is_read_from_its_own_wording() -> None:
    for text, expected in (
        ("EXPERIMENTAL value found in the training set of the model", "experimental"),
        ("good reliability", "good"),
        ("moderate reliability", "moderate"),
        ("low reliability", "low"),
        ("", "unknown"),
    ):
        level, note = normalise_vega_reliability(text)
        assert level == expected
        assert note == text.strip()


def test_no_adi_threshold_is_invented() -> None:
    """The 0.85 / 0.75 cutoffs are the VEGAHUB authors' general experience, not VEGA output.

    They are published as varying by endpoint, with the model-specific values in each model's
    user guide, so deriving the verdict from the number here would sometimes contradict the
    tool's own. A high index with no assessment text must therefore stay unknown.
    """
    assert normalise_vega_reliability("Applicability Domain Index 0.95")[0] == "unknown"
    assert normalise_vega_domain("", "unknown") == "unknown"


def test_vega_domain_is_read_from_the_sentence_not_from_the_reliability_word() -> None:
    """"into the Applicability Domain. moderate reliability" is in domain, not unknown."""
    assert normalise_vega_domain(
        "Predicted substance is into the Applicability Domain. moderate reliability", "moderate"
    ) == "in"
    assert normalise_vega_domain(
        "Predicted substance could be out of the Applicability Domain. low reliability", "low"
    ) == "out"


def test_vega_rows_carry_the_index_and_the_verdict_separately() -> None:
    rows = {p.ligand: p for p in import_vega(VEGA)}
    assert rows["eugenol"].ad_flag == "in"
    assert rows["eugenol"].reliability == "moderate"
    assert rows["eugenol"].ad_score == pytest.approx(0.801)
    assert rows["glycerin"].ad_flag == "out"
    assert rows["glycerin"].reliability == "low"
    assert rows["glycerin"].usable_for_claim is False


def test_an_experimental_value_is_not_a_prediction() -> None:
    """VEGA returns a measured value from its training set for some structures."""
    cinnamaldehyde = next(p for p in import_vega(VEGA) if p.ligand == "cinnamaldehyde")
    assert cinnamaldehyde.reliability == "experimental"
    assert cinnamaldehyde.usable_for_claim is True
    message = next(m for m in qsar_warnings(import_vega(VEGA)) if "measured values" in m)
    assert "must not be pooled with predictions" in message


def test_a_vega_row_with_no_assessment_is_unknown_not_negative() -> None:
    """Silence is not a verdict. An unassessed row must not read as out of domain."""
    row = next(p for p in import_vega(VEGA) if "chitosan" in p.ligand)
    assert row.ad_flag == "unknown"
    assert row.reliability == "unknown"
    assert "no assessment" in row.reliability_note
    assert row.usable_for_claim is False


def test_a_file_that_is_not_a_vega_export_is_refused(tmp_path: Path) -> None:
    stranger = tmp_path / "not_vega.csv"
    stranger.write_text("compound,notes\nglycerin,nothing here\n", encoding="utf-8")
    with pytest.raises(QsarImportError, match="does not look like a VEGA export"):
        import_vega(stranger)


# ---------------------------------------------------------------- normalisation
def test_the_two_verdicts_fail_independently() -> None:
    """In domain and trusted are different questions, so both gate a claim."""
    confident_extrapolation = QsarPrediction(
        ligand="a", source="opera", model="LogP", endpoint="LogP", value=1.0,
        ad_flag="out", reliability="good",
    )
    doubted_interpolation = QsarPrediction(
        ligand="b", source="opera", model="LogP", endpoint="LogP", value=1.0,
        ad_flag="in", reliability="low",
    )
    assert confident_extrapolation.usable_for_claim is False
    assert doubted_interpolation.usable_for_claim is False


def test_an_unstated_reliability_is_not_a_veto() -> None:
    """OPERA never reports a reliability *word*, so its silence cannot block every claim.

    OPERA states trust as a numeric confidence index and states the domain separately. Reading
    the absent word as a refusal would mean no OPERA prediction could ever support anything - a
    gate that looks conservative and is simply broken, because it would be indistinguishable
    from the tool having declined.
    """
    in_domain_no_word = QsarPrediction(
        ligand="niacinamide", source="opera", model="LogP", endpoint="LogP", value=-0.37,
        ad_flag="in", reliability="unknown",
    )
    assert in_domain_no_word.usable_for_claim is True

    disowned = QsarPrediction(
        ligand="x", source="vega", model="m", endpoint="m", value=1.0,
        ad_flag="in", reliability="low",
    )
    assert disowned.usable_for_claim is False, (
        "an explicit low is the tool disowning its own answer and does block"
    )
    assert frozenset({"low"}) == UNRELIABLE_LEVELS


def test_an_unknown_domain_still_blocks_whatever_the_reliability_says() -> None:
    """Silence about the domain is not an in-domain verdict."""
    assert QsarPrediction(
        ligand="x", source="vega", model="m", endpoint="m", value=1.0,
        ad_flag="unknown", reliability="good",
    ).usable_for_claim is False


def test_an_unknown_verdict_in_a_generic_table_is_not_silently_accepted() -> None:
    """A hand-normalised table is the likeliest source of a vocabulary that does not exist."""
    predictions = import_generic(GENERIC)
    assert all(p.ad_flag in AD_FLAGS for p in predictions)
    assert all(p.reliability in RELIABILITY_LEVELS for p in predictions)


def test_generic_rows_are_labelled_as_hand_normalised() -> None:
    assert all(p.source == "generic" for p in import_generic(GENERIC))


def test_an_unknown_source_is_logged_and_skipped_without_losing_the_others(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """One bad key must not discard the exports beside it."""
    predictions = load_qsar({"opera": OPERA, "not_a_tool": VEGA})
    assert predictions
    assert {p.source for p in predictions} == {"opera"}
    assert any("unknown QSAR source" in record.message for record in caplog.records)


def test_a_malformed_export_does_not_end_the_run(tmp_path: Path) -> None:
    broken = tmp_path / "broken.csv"
    broken.write_text("nothing,useful\n1,2\n", encoding="utf-8")
    predictions = load_qsar({"opera": broken, "vega": VEGA})
    assert {p.source for p in predictions} == {"vega"}


def test_the_table_carries_the_source_and_one_provenance_tag() -> None:
    frame = qsar_frame(import_opera(OPERA) + import_vega(VEGA))
    assert set(frame["qsar_source"]) == {"opera", "vega"}
    assert set(frame["provenance"]) == {"QSAR_IMPORTED"}
    for column in ("qsar_model", "ad_flag", "ad_score", "reliability", "usable_for_claim"):
        assert column in frame.columns


def test_adding_a_tool_adds_rows_and_not_a_tag() -> None:
    """The whole point of one tag plus a source column."""
    assert "QSAR_IMPORTED" in PROVENANCE_TAGS
    assert not [t for t in PROVENANCE_TAGS if "OPERA" in t or "VEGA" in t or "TOXTREE" in t]


# ---------------------------------------------------------------------- Toxtree
def test_the_plugin_class_names_keep_toxtrees_own_capitalisation() -> None:
    """``toxTree`` for the original Cramer tree, ``toxtree`` for the later plugins.

    Not a typo and not normalisable: passed with the wrong case, Toxtree exits without a
    message that says what was wrong.
    """
    assert TOXTREE_MODULES["cramer"] == "toxTree.tree.cramer.CramerRules"
    assert TOXTREE_MODULES["cramer_revised"] == "toxtree.tree.cramer3.RevisedCramerDecisionTree"
    assert TOXTREE_MODULES["kroes_ttc"] == "toxtree.plugins.kroes.Kroes1Tree"


def test_a_cramer_class_is_matched_however_it_is_worded() -> None:
    for text, expected in (
        ("Class III (High)", "Class III"),
        ("High (Class III)", "Class III"),
        ("Low (Class I)", "Class I"),
        ("Intermediate", "Class II"),
        ("High", "Class III"),
        ("", ""),
    ):
        assert normalise_cramer_class(text) == expected


def test_a_bare_digit_is_not_read_as_a_cramer_class() -> None:
    """A count read as a class would put a structure in the wrong tier silently."""
    assert normalise_cramer_class("3") == ""
    assert normalise_cramer_class("1") == ""


def test_the_cramer_ttc_values_are_the_guidance_figures() -> None:
    assert CRAMER_TTC_UG_PERSON_DAY == {
        "Class I": 1800.0, "Class II": 540.0, "Class III": 90.0
    }


def test_the_class_column_is_found_by_content_not_by_name() -> None:
    """Toxtree names its result column after the tree, so it cannot be looked up."""
    results = parse_toxtree_output(FIXTURES / "toxtree" / "cramer.csv", module="cramer")
    placed = {r.ligand: r.cramer_class for r in results if r.status == "ok"}
    assert placed["niacinamide"] == "Class I"
    assert placed["cinnamaldehyde"] == "Class III"
    assert placed["quercetin"] == "Class II"


def test_a_row_toxtree_could_not_place_is_kept_with_the_reason() -> None:
    results = parse_toxtree_output(FIXTURES / "toxtree" / "cramer.csv", module="cramer")
    unplaceable = next(r for r in results if r.ligand == "unplaceable")
    assert unplaceable.status == "skipped"
    assert unplaceable.cramer_class == ""
    assert unplaceable.ttc_ug_person_day is None
    assert "not a Cramer class" in unplaceable.reason


def test_an_output_with_no_class_column_is_an_error_not_a_table_of_blanks(
    tmp_path: Path,
) -> None:
    """A blank class reads as "low concern" to anyone skimming, so it must not be produced."""
    nothing = tmp_path / "out.csv"
    nothing.write_text("Name,SMILES,Some other result\nglycerin,OCC(O)CO,42\n", encoding="utf-8")
    with pytest.raises(ToxtreeUnavailable, match="no column whose values look like Cramer"):
        parse_toxtree_output(nothing, module="cramer")


def test_a_ttc_accompanies_a_class_and_is_absent_without_one() -> None:
    assert ToxtreeResult(
        ligand="a", smiles="C", module="cramer", cramer_class="Class III"
    ).ttc_ug_person_day == pytest.approx(90.0)
    assert ToxtreeResult(ligand="a", smiles="C", module="cramer").ttc_ug_person_day is None


def test_toxtree_is_never_fetched_automatically() -> None:
    with pytest.raises(ToxtreeUnavailable, match="does not install it"):
        resolve_toxtree_jar(None)
    with pytest.raises(ToxtreeUnavailable, match="was not found"):
        resolve_toxtree_jar("/definitely/not/here/Toxtree.jar")


def test_an_unknown_module_is_refused_before_java_is_looked_for() -> None:
    with pytest.raises(ValueError, match="unknown Toxtree module"):
        run_toxtree({"a": "C"}, module="not_a_tree")  # type: ignore[arg-type]


def test_a_missing_jar_leaves_every_structure_with_a_reason() -> None:
    """The stage reports why it did not run rather than returning an empty table."""
    results = assess_with_toxtree({"a": "C", "b": "CC"}, module="cramer", jar=None)
    assert len(results) == 2
    assert all(r.status == "skipped" for r in results)
    assert all("does not install it" in r.reason for r in results)
    assert toxtree_frame(results).loc[0, "provenance"] == "NOT_APPLICABLE"


def test_a_stand_in_class_is_marked_as_not_computed_here() -> None:
    results = assess_with_toxtree(
        {"niacinamide": "c1cc(cnc1)C(=O)N"},
        module="cramer", fixture_dir=FIXTURES / "toxtree",
    )
    assert results[0].cramer_class == "Class I"
    assert results[0].as_dict()["result_source"] == "fixture"
    message = next(m for m in toxtree_warnings(results) if "stand-in" in m)
    assert "not a prediction about these structures" in message


def test_a_structure_absent_from_the_stand_in_is_skipped_not_invented() -> None:
    results = assess_with_toxtree(
        {"niacinamide": "c1cc(cnc1)C(=O)N", "nothing here": "CCCC"},
        module="cramer", fixture_dir=FIXTURES / "toxtree",
    )
    assert [r.status for r in results] == ["ok", "skipped"]
    assert results[1].cramer_class == ""


def test_a_missing_stand_in_file_blocks_only_that_module(tmp_path: Path) -> None:
    results = assess_with_toxtree(
        {"a": "C"}, module="kroes_ttc", fixture_dir=tmp_path
    )
    assert results[0].status == "skipped"
    assert "no stand-in Toxtree output for kroes_ttc" in results[0].reason


def test_the_class_and_the_threshold_are_reported_but_not_compared() -> None:
    """The comparison needs a systemic exposure estimate this run does not produce."""
    results = assess_with_toxtree(
        {"niacinamide": "c1cc(cnc1)C(=O)N"},
        module="cramer", fixture_dir=FIXTURES / "toxtree",
    )
    message = next(m for m in toxtree_warnings(results) if "exposure threshold" in m)
    assert "the comparison is not made" in message


def test_a_panel_that_is_all_class_three_is_called_out() -> None:
    """Class III is the tree's default for a structure it cannot place."""
    results = [
        ToxtreeResult(ligand=name, smiles="C", module="cramer", cramer_class="Class III")
        for name in ("a", "b", "c")
    ]
    message = next(m for m in toxtree_warnings(results) if "All 3 structures" in m)
    assert "outside the tree's scope" in message


# ------------------------------------------------------------------ QSAR Toolbox
def test_only_the_documented_route_is_treated_as_verified() -> None:
    """Every other path here is a default this package does not assert."""
    assert frozenset({"version"}) == VERIFIED_ROUTES
    assert DEFAULT_ROUTES["version"] == "/about/toolbox/version"
    assert BASE_URL_TEMPLATE == "http://{host}:{port}/api/v6"


def test_no_port_is_guessed() -> None:
    """The Toolbox WebSuite assigns the port at run time, so there is nothing to default to."""
    with pytest.raises(ToolboxUnavailable, match="no Toolbox port was configured"):
        _ = ToolboxClient().base_url
    assert ToolboxClient(port=62008).base_url == "http://127.0.0.1:62008/api/v6"


def test_an_unknown_route_is_refused_naming_what_is_configured() -> None:
    client = ToolboxClient(fixture_dir=FIXTURES / "toolbox")
    with pytest.raises(ToolboxUnavailable, match="unknown route"):
        client.get("not_a_route")


def test_a_stand_in_response_needs_no_port_and_makes_no_request() -> None:
    client = ToolboxClient(fixture_dir=FIXTURES / "toolbox")
    assert client.version() == "0.0.0-synthetic-stand-in"


def test_a_missing_stand_in_route_says_which_file_it_wanted(tmp_path: Path) -> None:
    client = ToolboxClient(fixture_dir=tmp_path)
    with pytest.raises(ToolboxUnavailable, match="no stand-in Toolbox response"):
        client.version()


def test_invalid_stand_in_json_is_an_error_not_an_empty_result(tmp_path: Path) -> None:
    (tmp_path / "version.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(ToolboxUnavailable, match="not valid JSON"):
        ToolboxClient(fixture_dir=tmp_path).version()


def test_the_domain_statement_is_kept_as_the_sentence_the_toolbox_gave() -> None:
    """Collapsing it to a boolean discards the half that says what to do next."""
    records = query_toolbox(
        {"cinnamaldehyde": "O=CC=Cc1ccccc1"},
        client=ToolboxClient(fixture_dir=FIXTURES / "toolbox"),
    )
    statement = records[0].as_dict()["in_domain_statement"]
    assert "structural domain" in statement
    assert "parametric range" in statement


def test_a_field_the_toolbox_renamed_is_kept_rather_than_dropped() -> None:
    """A build that renames a field then loses nothing, and the rename is visible."""
    records = query_toolbox(
        {"cinnamaldehyde": "O=CC=Cc1ccccc1"},
        client=ToolboxClient(fixture_dir=FIXTURES / "toolbox"),
    )
    assert "unmappedfield" in records[0].extra


def test_the_category_and_its_analogues_travel_together() -> None:
    """A read-across argument rests on them, and they carry more than the endpoint call."""
    records = query_toolbox(
        {"cinnamaldehyde": "O=CC=Cc1ccccc1"},
        client=ToolboxClient(fixture_dir=FIXTURES / "toolbox"),
    )
    row = records[0].as_dict()
    assert row["category"]
    assert row["analogues"]
    message = next(m for m in toolbox_warnings(records) if "read-across" in m)
    assert "so the argument can be checked" in message


def test_a_structure_the_toolbox_cannot_answer_for_keeps_its_row(tmp_path: Path) -> None:
    """For a polymeric species, no answer is the expected outcome, not a failure."""
    (tmp_path / "search_smiles.json").write_text("[]", encoding="utf-8")
    records = query_toolbox(
        {"chitosan repeat unit": "NA"}, client=ToolboxClient(fixture_dir=tmp_path)
    )
    assert len(records) == 1
    assert records[0].status == "skipped"
    assert "no record" in records[0].reason
    assert toolbox_frame(records).loc[0, "provenance"] == "NOT_APPLICABLE"


def test_one_unanswerable_structure_does_not_end_the_loop(tmp_path: Path) -> None:
    payload = [{"ChemId": "X", "Value": "Sensitiser"}]
    (tmp_path / "search_smiles.json").write_text(json.dumps(payload), encoding="utf-8")
    records = query_toolbox(
        {"a": "C", "b": "CC", "c": "CCC"}, client=ToolboxClient(fixture_dir=tmp_path)
    )
    assert len(records) == 3
    assert all(r.status == "ok" for r in records)


def test_stand_in_toolbox_rows_say_the_toolbox_was_not_consulted() -> None:
    records = query_toolbox(
        {"cinnamaldehyde": "O=CC=Cc1ccccc1"},
        client=ToolboxClient(fixture_dir=FIXTURES / "toolbox"),
    )
    message = next(m for m in toolbox_warnings(records) if "stand-in" in m)
    assert "not evidence about these structures" in message


def test_a_row_with_no_domain_statement_is_not_an_in_domain_verdict() -> None:
    records = [ToolboxRecord(ligand="a", value="Sensitiser", in_domain="")]
    message = next(m for m in toolbox_warnings(records) if "applicability-domain statement" in m)
    assert "absence is not an in-domain verdict" in message


# ----------------------------------------------------------------- configuration
def test_the_bridge_reaches_nothing_until_it_is_configured() -> None:
    """Every tool here is licensed, closed-source or local-only; none may start on its own."""
    bridge = RunConfig().safety_bridge
    assert bridge.qsar_exports == {}
    assert bridge.toxtree_jar is None
    assert bridge.toxtree_fixture_dir is None
    assert bridge.toolbox_port is None
    assert bridge.toolbox_fixture_dir is None
    assert bridge.require_in_domain is True


def test_the_shipped_config_carries_the_block_and_loads() -> None:
    import yaml

    from insilico_derm.resources import resolve_config

    payload = yaml.safe_load(Path(resolve_config("default.yaml")).read_text(encoding="utf-8"))
    assert "safety_bridge" in payload
    cfg = RunConfig.model_validate(payload)
    assert cfg.safety_bridge.toxtree_modules == ["cramer"]
    assert cfg.safety_bridge.toolbox_route == "search_smiles"


def test_the_in_domain_gate_changes_no_value() -> None:
    """Turning the gate off must widen what may support a claim and nothing else."""
    predictions = import_opera(OPERA)
    before = [(p.ligand, p.endpoint, p.value, p.ad_flag) for p in predictions]
    frame = qsar_frame(predictions)
    assert [
        (row.ligand, row.endpoint, row.value, row.ad_flag)
        for row in frame.itertuples()
    ] == before
