"""End-to-end pipeline: prep -> gate -> dock -> rescore -> admet -> skin-pharma -> safety -> report."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from insilico_derm import DISCLAIMER, __version__
from insilico_derm.admet.importers import merge_external_admet
from insilico_derm.admet.predictors import admet_frame
from insilico_derm.applicability import (
    applicability_frame,
    classify_ligands,
    filter_for_stage,
    scope_matrix,
)
from insilico_derm.chem.descriptors import descriptor_frame
from insilico_derm.chem.io import LigandSet, load_ligands
from insilico_derm.config import RunConfig, load_config
from insilico_derm.docking.affinity import binding_affinity_table
from insilico_derm.docking.rmsd import redock_validation
from insilico_derm.docking.runner import (
    CampaignOutput,
    DockingRunner,
    TargetSpec,
    affinity_records,
    control_scores,
)
from insilico_derm.logging_utils import get_logger
from insilico_derm.prep_ion import (
    audit_prepared_inputs,
    collapse_warnings,
    pairs_expected_distinct,
    plan_speciation,
    speciation_tables,
)
from insilico_derm.prep_ion.audit import PreparedInput, hash_prepared_structure
from insilico_derm.prep_ion.writers import pdbqt_atom_count
from insilico_derm.reporting.report import ReportBundle, write_report
from insilico_derm.reporting.tables import dermo_cosmetic_master_summary, safety_scorecard
from insilico_derm.seeds import set_global_seed
from insilico_derm.skin_pharma.markers import calibrate_markers, predict_marker_panel
from insilico_derm.skin_pharma.penetration import penetration_frame
from insilico_derm.skin_pharma.quantum import quantum_frame
from insilico_derm.skin_pharma.safety import (
    SafetyKnowledgeBase,
    load_uv_epsilon_table,
    safety_frame,
)
from insilico_derm.skin_pharma.targets import SkinTargetPanel, load_target_panel
from insilico_derm.stats.correlation import classification_metrics, correlation_table
from insilico_derm.stats.descriptive import descriptive_table
from insilico_derm.stats.tests import compare_groups, comparison_table, posthoc_table

LOG = get_logger(__name__)


@dataclass(slots=True)
class PipelineResult:
    """Every table the pipeline produced, plus the written report bundle."""

    config: RunConfig
    ligands: LigandSet
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    campaign: CampaignOutput | None = None
    report: ReportBundle | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def table(self, name: str) -> pd.DataFrame:
        return self.tables.get(name, pd.DataFrame())


def _merge_without_collisions(
    left: pd.DataFrame,
    right: pd.DataFrame,
    *,
    on: Sequence[str],
    how: Literal["left", "right", "outer", "inner"] = "left",
) -> pd.DataFrame:
    """Left-join ``right`` onto ``left``, keeping the left frame's value for shared columns.

    pandas resolves a column present in both frames by emitting ``name_x`` and ``name_y``. That
    is silent, it breaks any downstream code that asks for ``name``, and it leaves readers of the
    CSV guessing which copy is authoritative. Here the left frame is always the more specific
    one - the per-pose affinity block before the per-ligand descriptor block - so duplicated
    columns are dropped from the right rather than suffixed.
    """
    keys = list(on)
    overlap = [c for c in right.columns if c in left.columns and c not in keys]
    trimmed = right.drop(columns=overlap) if overlap else right
    if overlap:
        LOG.debug("merge on %s: dropped duplicate right-hand column(s) %s", keys, overlap)
    merged = left.merge(trimmed, on=keys, how=how)
    # Detect genuine artefacts only: a suffixed name counts as a collision when it did not
    # exist before the merge. Grid-box geometry legitimately ships `center_x` and `size_y`,
    # and a name-shape heuristic would flag those forever.
    before = set(left.columns) | set(trimmed.columns)
    collisions = [c for c in merged.columns if c.endswith(("_x", "_y")) and c not in before]
    if collisions:  # pragma: no cover - defensive; the drop above should prevent this
        raise ValueError(f"merge produced suffixed columns: {sorted(collisions)}")
    return merged


def _target_specs(
    panel: SkinTargetPanel,
    receptor_dir: Path,
    *,
    target_ids: Sequence[str] | None = None,
    keep_heteroatoms: Iterable[str] = (),
) -> list[TargetSpec]:
    """Map panel entries to on-disk receptor files, skipping targets with no structure."""
    specs: list[TargetSpec] = []
    for target in panel.select(target_ids):
        candidates = [
            receptor_dir / f"{target.id}.pdb",
            receptor_dir / f"{target.id}.cif",
            receptor_dir / f"{(target.pdb_id or '').lower()}.pdb",
            receptor_dir / f"{(target.pdb_id or '').upper()}.pdb",
        ]
        path = next((c for c in candidates if c.exists()), None)
        if path is None:
            LOG.warning(
                "no receptor file for target %s in %s (expected %s.pdb); skipped",
                target.id, receptor_dir, target.id,
            )
            continue
        metal = ("ZN", "CU", "MN", "FE", "MG", "CA")
        extra = tuple(
            m for m in metal
            if any(m in str(r).upper() for r in target.site_residues)
        )
        specs.append(
            TargetSpec(
                target_id=target.id,
                receptor_path=path,
                reference_ligand=target.reference_ligand or "LIG",
                site_center=target.site_center,
                site_residues=target.site_residues,
                keep_heteroatoms=tuple({*keep_heteroatoms, *extra}),
                metadata=target.as_dict(),
            )
        )
    return specs


def _chi2_source_frame(tables: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Assemble the per-ligand categorical columns the chi-square plan cross-tabulates.

    The tests span blocks that live in separate tables - docking, safety, ADME/T, film,
    seepage - so they are joined on ligand first. A one-row-per-ligand-and-target table is
    reduced to one row per ligand for the blocks that are ligand-level, which keeps a
    17-target panel from inflating every count seventeenfold and manufacturing significance.
    """
    base = tables.get("ligand_descriptors", pd.DataFrame())
    if base.empty or "ligand" not in base.columns:
        return pd.DataFrame()
    pooled = base.copy()
    for name in ("safety_scorecard", "admet_scorecard", "skin_penetration",
                 "seepage_depth_profile", "applicability_domain"):
        frame = tables.get(name, pd.DataFrame())
        if frame.empty:
            continue
        key = next(
            (c for c in ("ligand", "Ingredient", "ingredient", "species")
             if c in frame.columns),
            None,
        )
        if key is None:
            continue
        right = frame.rename(columns={key: "ligand"})
        right = right.loc[:, ~right.columns.duplicated()]
        right = right.drop_duplicates(subset=["ligand"])
        new_columns = [
            c for c in right.columns if c == "ligand" or c not in pooled.columns
        ]
        pooled = pooled.merge(right[new_columns], on="ligand", how="left")

    docking = tables.get("docking_affinity_matrix", pd.DataFrame())
    if not docking.empty and {"ligand", "target"} <= set(docking.columns):
        # H-bond presence is a per-pose property, so target stays in the table for the
        # `target x hbond_presence` test; it is not merged into the ligand-level block.
        columns = [
            c for c in ("ligand", "target", "n_hbonds", "hbond_presence", "class")
            if c in docking.columns
        ]
        pose_level = docking[columns].copy()
        if "hbond_presence" not in pose_level.columns and "n_hbonds" in pose_level.columns:
            pose_level["hbond_presence"] = pose_level["n_hbonds"].fillna(0).gt(0).map(
                {True: "hbond", False: "none"}
            )
        ligand_level = [c for c in pooled.columns if c != "ligand"]
        pooled = pose_level.merge(
            pooled[["ligand", *ligand_level]], on="ligand", how="left"
        )
    return pooled


def _parse_chi2_pairs(
    pairs: Sequence[str], frame: pd.DataFrame
) -> list[tuple[str, str, str]]:
    """Turn configured ``"column_a x column_b"`` strings into a test plan."""
    plan: list[tuple[str, str, str]] = []
    for entry in pairs:
        text = str(entry)
        for separator in (" x ", " X ", " vs ", "~"):
            if separator in text:
                left, right = (part.strip() for part in text.split(separator, 1))
                break
        else:
            LOG.warning(
                "chi-square pair %r has no separator; write it as 'column_a x column_b'", entry
            )
            continue
        missing = [c for c in (left, right) if c not in frame.columns]
        if missing:
            LOG.warning(
                "chi-square pair %r skipped: column(s) %s are not in this run's output",
                entry, ", ".join(missing),
            )
            continue
        plan.append((f"{left} vs {right}", left, right))
    return plan


def run_pipeline(
    config: RunConfig | str | Path | None = None,
    *,
    ligand_source: str | Path | Iterable[str] | None = None,
    receptor_dir: str | Path | None = None,
    target_ids: Sequence[str] | None = None,
    assay_csv: str | Path | None = None,
    write_reports: bool = True,
    extra_meta: Mapping[str, Any] | None = None,
) -> PipelineResult:
    """Run the complete analysis and write the report bundle.

    Args:
        config: ``RunConfig``, a path to a YAML config, or ``None`` for built-in defaults.
        ligand_source: Ligand CSV/SDF/SMI path or an iterable of SMILES.
        receptor_dir: Directory holding ``<TARGET_ID>.pdb`` receptor files.
        target_ids: Restrict the panel to these target ids.
        assay_csv: Optional measured assay table; switches the marker engine to calibrated mode.
    """
    cfg = config if isinstance(config, RunConfig) else load_config(config)
    set_global_seed(cfg.run.seed)
    out_dir = Path(cfg.run.out_dir)
    tables: dict[str, pd.DataFrame] = {}

    if ligand_source is None:
        raise ValueError("ligand_source is required")
    ligands = load_ligands(
        ligand_source,
        ph=cfg.prep.ph,
        standardize=cfg.prep.standardize_ligands,
        add_polar_hydrogens=cfg.prep.add_polar_hydrogens,
        canonicalize_tautomer=cfg.prep.canonicalize_tautomer,
    )

    # --- descriptors and the drug-likeness gate -----------------------------------
    descriptors = descriptor_frame(
        ligands, cfg.gate.lipinski, ph_values=(cfg.skin_pharma.surface_ph,
                                               cfg.skin_pharma.viable_ph)
    )
    if cfg.gate.pains or cfg.gate.brenk:
        from insilico_derm.chem.alerts import pains_hits

        pains_col, brenk_col = [], []
        for lig in ligands:
            pains = pains_hits(lig.mol, "pains") if cfg.gate.pains else []
            brenk = pains_hits(lig.mol, "brenk") if cfg.gate.brenk else []
            pains_col.append(";".join(h["description"] for h in pains) or "none")
            brenk_col.append(";".join(h["description"] for h in brenk) or "none")
        descriptors["pains_alerts"] = pains_col
        descriptors["brenk_alerts"] = brenk_col
    descriptors["provenance"] = "PREDICTED_RULE_BASED"
    tables["ligand_descriptors"] = descriptors
    # Keep a single unambiguous `provenance` column downstream: the descriptor block's own
    # provenance is renamed so it cannot collide with the docking provenance on merge.
    descriptors_for_merge = descriptors.rename(
        columns={"provenance": "descriptor_provenance"}
    )

    if cfg.gate.apply_lipinski_gate:
        keep = descriptors.loc[descriptors["lipinski_pass"], "ligand"].tolist()
        dropped = [n for n in ligands.names if n not in keep]
        if dropped:
            LOG.info("Lipinski gate removed %d ligand(s): %s", len(dropped), ", ".join(dropped))
        ligands = ligands.filter(keep)
        if len(ligands) == 0:
            raise ValueError("the Lipinski gate removed every ligand")

    # --- applicability domain ----------------------------------------------------
    # Which species each downstream stage may legitimately be applied to is settled here,
    # once, before any number is produced. A polydisperse polyelectrolyte salt gets no
    # receptor affinity, no Potts-Guy permeability and no marker modulation, whatever the
    # rest of the pipeline is capable of computing for it.
    domains = classify_ligands(ligands)
    tables["applicability_domain"] = applicability_frame(domains)
    tables["scope_matrix"] = scope_matrix(domains)
    run_warnings: list[str] = [
        f"{name} is classified as {domain.entity_class.replace('_', ' ')} "
        f"({domain.basis}): {domain.reason('docking')}"
        for name, domain in domains.items() if domain.is_polymeric
    ]

    # --- charge-aware preparation -------------------------------------------------
    speciation = None
    if cfg.prep_ion.enabled:
        speciation = plan_speciation(
            ligands,
            mode=cfg.prep_ion.charge_mode,
            ph=cfg.prep_ion.ph,
            ph_window=(
                cfg.prep_ion.ph - cfg.prep_ion.ph_tolerance,
                cfg.prep_ion.ph + cfg.prep_ion.ph_tolerance,
            ),
        )
        tables.update(speciation_tables(speciation))
        run_warnings.extend(speciation.warnings)

    # --- target panel and docking --------------------------------------------------
    panel = load_target_panel(cfg.skin_pharma.targets_config)
    tables["skin_targets"] = panel.frame()
    campaign: CampaignOutput | None = None
    affinity = pd.DataFrame()

    if receptor_dir is not None:
        specs = _target_specs(
            panel, Path(receptor_dir), target_ids=target_ids,
            keep_heteroatoms=cfg.prep.keep_heteroatoms,
        )
        if specs:
            tractability = {t.id: t.pocket_tractability for t in panel.select(None)}
            patches = [t for t in specs if tractability.get(t.target_id) == "ppi_surface_patch"]
            if patches:
                run_warnings.append(
                    f"{', '.join(sorted(t.target_id for t in patches))}: the grid box covers a "
                    f"protein-protein interface with no small-molecule pocket. Scores there "
                    f"report surface complementarity and must not be read as inhibition."
                )
            runner = DockingRunner(
                cfg.docking, cfg.prep, work_dir=out_dir / "work",
                charge_mode=cfg.prep_ion.charge_mode if cfg.prep_ion.enabled else "obabel_ph74",
                ligand_writer=cfg.prep_ion.writer,
                keep_pose_files=(
                    cfg.stage2.enabled or cfg.solvation.backend != "none"
                ),
            )
            campaign = runner.run(ligands, specs)

            # --- charge-collapse audit gate ------------------------------------
            # Every PDBQT the engine actually docked is hashed. When two species that were
            # declared with different formal charges produce byte-identical docking input,
            # the comparison the run was set up to make no longer exists, and any difference
            # between their scores would be noise reported as a finding.
            if cfg.docking.engine != "mock":
                prepared: list[PreparedInput] = []
                for pdbqt in sorted((out_dir / "work").rglob("*.pdbqt")):
                    name = pdbqt.stem
                    if name in campaign.receptors or name not in set(ligands.names):
                        continue
                    if any(item.ligand == name for item in prepared):
                        continue
                    prepared.append(
                        PreparedInput(
                            ligand=name, path=pdbqt,
                            formal_charge=int(
                                getattr(ligands[name], "formal_charge", 0)
                            ),
                            sha256=hash_prepared_structure(pdbqt),
                            n_atoms=pdbqt_atom_count(pdbqt),
                        )
                    )
                if prepared:
                    declared = {
                        item.ligand: item.formal_charge for item in prepared
                    }
                    audit = audit_prepared_inputs(
                        prepared, policy=cfg.prep_ion.collapse_policy
                    )
                    tables["charge_collapse_audit"] = audit.input_frame()
                    if not audit.clean:
                        tables["charge_collapse_groups"] = audit.frame()
                    run_warnings.extend(collapse_warnings(audit))
                    expected = pairs_expected_distinct(
                        [item.ligand for item in prepared], declared
                    )
                    LOG.info(
                        "charge-collapse audit: %d prepared input(s), %d pair(s) required to "
                        "stay distinct, %d collapse(s) found",
                        len(prepared), len(expected), len(audit.collapses),
                    )
            tables["structure_qc"] = campaign.receptor_qc_frame()
            tables["interaction_fingerprints"] = campaign.interaction_frame()
            tables["interaction_details"] = campaign.interaction_detail_frame()
            if campaign.failures:
                tables["run_failures"] = pd.DataFrame(campaign.failures)

            docking = campaign.docking_frame()
            controls = panel.controls()
            affinity = binding_affinity_table(
                affinity_records(campaign, ligands),
                temperature_k=panel.temperature_k,
                reference_scores=control_scores(campaign, controls),
                reference_controls=controls,
            )
            merged = _merge_without_collisions(
                affinity, docking, on=["ligand", "target"]
            )
            merged = _merge_without_collisions(
                merged, descriptors_for_merge, on=["ligand"]
            )
            if not tables.get("interaction_fingerprints", pd.DataFrame()).empty:
                merged = _merge_without_collisions(
                    merged, tables["interaction_fingerprints"], on=["ligand", "target"]
                )
            if "meta_class" in merged.columns:
                merged["class"] = merged["meta_class"]
            merged = filter_for_stage(merged, domains, "docking")
            tables["docking_affinity_matrix"] = merged

            # --- redocking validation -------------------------------------------
            if cfg.redock.enabled:
                redock_rows: list[dict[str, Any]] = []
                redock_skipped: list[dict[str, Any]] = []
                # Eligibility lives on the annotated target, not on the docking spec: it is a
                # property of what was deposited, which the panel knows and the runner does not.
                annotated = {target.id: target for target in panel.targets}
                for spec in specs:
                    target = annotated.get(spec.target_id)
                    eligible, ineligible_reason = (
                        target.redock_eligibility if target is not None
                        else (False, "unannotated: this target is not in the panel")
                    )
                    pdb_id = (target.pdb_id if target is not None else None) or "none"
                    if not eligible:
                        redock_skipped.append(
                            {
                                "target": spec.target_id,
                                "pdb_id": pdb_id,
                                "reference_ligand": spec.reference_ligand or "none",
                                "status": ineligible_reason.split(":", 1)[0],
                                "reason": ineligible_reason,
                            }
                        )
                        continue
                    receptor = campaign.receptors.get(spec.target_id)
                    if receptor is None:
                        redock_skipped.append(
                            {
                                "target": spec.target_id,
                                "pdb_id": pdb_id,
                                "reference_ligand": spec.reference_ligand or "none",
                                "status": "no_receptor",
                                "reason": "no prepared receptor file matched this target",
                            }
                        )
                        continue
                    reference = receptor.cocrystal_ligands.get(
                        (spec.reference_ligand or "LIG").upper()
                    )
                    docked = next(
                        (r for r in campaign.results if r.receptor == spec.target_id), None
                    )
                    if not reference or docked is None:
                        redock_skipped.append(
                            {
                                "target": spec.target_id,
                                "pdb_id": pdb_id,
                                "reference_ligand": spec.reference_ligand or "none",
                                "status": (
                                    "reference_not_retained" if not reference else "not_docked"
                                ),
                                "reason": (
                                    f"the annotated reference ligand "
                                    f"{spec.reference_ligand!r} is not among the co-crystal "
                                    f"ligands kept from this structure "
                                    f"({', '.join(sorted(receptor.cocrystal_ligands)) or 'none'})"
                                    if not reference else
                                    "no docking result was produced for this target"
                                ),
                            }
                        )
                        continue
                    import numpy as np

                    ref_coords = np.asarray(
                        [[a.x, a.y, a.z] for a in reference], dtype=float
                    )
                    poses = [p for p in docked.poses
                             if p.coordinates.shape[0] == ref_coords.shape[0]]
                    if not poses:
                        LOG.info(
                            "redocking for %s skipped: the docked ligand has %d atoms but the "
                            "co-crystal reference has %d - redock the native ligand instead",
                            spec.target_id, docked.poses[0].coordinates.shape[0],
                            ref_coords.shape[0],
                        )
                        continue
                    redock_rows.append(
                        redock_validation(
                            poses, ref_coords, target=spec.target_id, ligand=docked.ligand,
                            threshold=cfg.redock.rmsd_threshold,
                        ).as_dict()
                    )
                if redock_rows:
                    tables["redocking_validation"] = pd.DataFrame(redock_rows)
                if redock_skipped:
                    # Withheld, with the reason, rather than omitted: a target silently absent
                    # from the validation table reads as one that passed.
                    tables["redocking_withheld"] = pd.DataFrame(redock_skipped)
                    LOG.info(
                        "redocking withheld for %d of %d targets: %s",
                        len(redock_skipped), len(specs),
                        ", ".join(
                            f"{row['target']} ({row['status']})" for row in redock_skipped
                        ),
                    )

            # --- ML rescoring -----------------------------------------------------
            if cfg.rescore.enabled:
                try:
                    from insilico_derm.ml.rescore import train_rescorer

                    label = next(
                        (c for c in ("meta_pic50", "pic50", "exp_dg_kcal_mol")
                         if c in merged.columns), None
                    )
                    model, report = train_rescorer(
                        merged,
                        label_column=label,
                        model=cfg.rescore.model,
                        ensemble_size=cfg.rescore.ensemble_size,
                        n_estimators=cfg.rescore.n_estimators,
                        split=cfg.rescore.split,
                        test_size=cfg.rescore.test_size,
                        val_size=cfg.rescore.val_size,
                        seed=cfg.run.seed,
                        leakage_check=cfg.rescore.leakage_check,
                    )
                    tables["rescore_summary"] = pd.DataFrame([report.as_dict()])
                    if not report.predictions.empty:
                        tables["rescore_predictions"] = report.predictions
                        merged = merged.merge(
                            report.predictions[["ligand", "target", "rescore_pred",
                                                "rescore_sigma"]],
                            on=["ligand", "target"], how="left",
                        )
                        tables["docking_affinity_matrix"] = merged
                    if model is not None and not report.importance.empty:
                        tables["rescore_feature_importance"] = report.importance
                except ImportError as exc:
                    LOG.warning("rescoring skipped: %s", exc)
        else:
            LOG.warning("no receptor files matched the target panel; docking skipped")

    # --- Stage 2: a second opinion about the poses Stage 1 liked --------------------
    # Three different questions about the same geometry - does another scoring function agree,
    # is the pose a molecule at all, and does a network trained on observed complexes
    # recognise it - each answered beside the docking score, never in place of it. Retaining
    # the pose files is what makes any of it, and the implicit-solvent pass below, possible.
    stage2_poses: list[dict[str, Any]] = []
    if cfg.stage2.enabled and campaign is not None:
        from insilico_derm.docking.poses import PoseExportError, retain_poses

        pose_dir = out_dir / "work" / "poses"
        retained_rows: list[dict[str, Any]] = []
        for result in campaign.results:
            if result.poses_file is None:
                run_warnings.append(
                    f"{result.ligand} at {result.receptor}: the engine kept no pose file, so "
                    f"no Stage 2 check could be run on this pose. The mock engine does not "
                    f"write one; a real docking run does."
                )
                continue
            try:
                retained = retain_poses(
                    result.poses_file, pose_dir,
                    ligand=result.ligand, target=result.receptor,
                    max_poses=cfg.stage2.max_poses_per_target,
                    write_sdf=cfg.stage2.retain_pose_files,
                )
            except PoseExportError as exc:
                run_warnings.append(
                    f"{result.ligand} at {result.receptor}: the docked poses could not be "
                    f"split for Stage 2 ({exc})"
                )
                continue
            scores = sorted(result.poses, key=lambda pose: pose.score)
            for entry in retained:
                pose = (
                    scores[entry.pose_rank - 1]
                    if entry.pose_rank <= len(scores) else None
                )
                row = entry.as_dict()
                row.update(
                    {
                        "docking_dg_kcal_mol": (
                            float(pose.score) if pose is not None else float("nan")
                        ),
                        "receptor_pdb": (
                            str(result.receptor_pdb) if result.receptor_pdb else ""
                        ),
                        "receptor_pdbqt": (
                            str(result.receptor_pdbqt) if result.receptor_pdbqt else ""
                        ),
                    }
                )
                stage2_poses.append(row)
                retained_rows.append(row)
        if retained_rows:
            tables["retained_poses"] = pd.DataFrame(retained_rows)

    if stage2_poses and cfg.stage2.rescoring_functions:
        from insilico_derm.docking.rescoring import (
            rescore_poses_with,
            rescoring_frame,
            rescoring_warnings,
        )

        orthogonal = rescore_poses_with(
            stage2_poses,
            scoring_functions=tuple(cfg.stage2.rescoring_functions),
            binary=cfg.stage2.vina_binary,
            maps_prefix=cfg.stage2.ad4_maps_prefix,
        )
        if orthogonal:
            tables["orthogonal_rescoring"] = rescoring_frame(orthogonal)
            run_warnings.extend(
                rescoring_warnings(
                    orthogonal, disagreement_kcal_mol=cfg.stage2.disagreement_kcal_mol
                )
            )

    if stage2_poses and cfg.stage2.pose_checks:
        from insilico_derm.docking.pose_quality import (
            check_poses,
            pose_quality_frame,
            pose_quality_warnings,
        )

        quality = check_poses(stage2_poses, config=cfg.stage2.pose_check_config)
        if quality:
            tables["pose_plausibility"] = pose_quality_frame(quality)
            run_warnings.extend(pose_quality_warnings(quality))

    if stage2_poses and cfg.stage2.gnina:
        from insilico_derm.docking.gnina import gnina_frame, gnina_warnings, rescore_poses_cnn

        cnn = rescore_poses_cnn(
            stage2_poses,
            binary=cfg.stage2.gnina_binary,
            fixture_dir=cfg.stage2.gnina_fixture_dir,
            cnn_scoring=cfg.stage2.gnina_cnn_scoring,
        )
        if cnn:
            tables["cnn_rescoring"] = gnina_frame(cnn)
            run_warnings.extend(
                gnina_warnings(cnn, low_pose_confidence=cfg.stage2.gnina_low_confidence)
            )

    # --- implicit-solvent rescoring -------------------------------------------------
    # Vina's function has no electrostatic or desolvation term, which is the dominant
    # interaction for a charged species. Rescoring is reported beside the raw score, never
    # in place of it: where the two disagree the ranking is not robust to the choice of
    # scoring function, and that is itself the finding.
    if cfg.solvation.backend != "none" and campaign is not None:
        from insilico_derm.docking.solvation import (
            rescore_poses,
            solvation_frame,
            solvation_warnings,
        )

        # The backend assembles the complex itself from the prepared receptor and the ligand
        # in its docked pose, because a complex PDB carries no bond orders and a ligand
        # recovered from one cannot be parameterised. Stage 2 has already split the poses and
        # written each one as an SDF, so those are reused rather than split again. With
        # Stage 2 off there are no pose SDFs at all, which is a configuration that cannot
        # produce a single rescored number, so it is reported rather than attempted.
        if not cfg.stage2.enabled:
            run_warnings.append(
                "implicit-solvent rescoring needs the posed ligand as an SDF, which only "
                "Stage 2 writes, so every pose will be reported as skipped. Enable stage2 "
                "(--stage2) to rescore."
            )
        by_pose = {
            (row["ligand"], row["target"], row["pose_rank"]): row for row in stage2_poses
        }
        pose_entries: list[dict[str, Any]] = []
        for result in campaign.results:
            ranked = sorted(result.poses, key=lambda pose: pose.score)
            for rank, pose in enumerate(
                ranked[: cfg.solvation.max_poses_per_target], start=1
            ):
                stage2_row = by_pose.get((result.ligand, result.receptor, rank), {})
                pose_entries.append(
                    {
                        "ligand": result.ligand,
                        "target": result.receptor,
                        "pose_rank": rank,
                        "dg_kcal_mol": getattr(pose, "score", float("nan")),
                        "receptor_pdb": (
                            stage2_row.get("receptor_pdb")
                            or (str(result.receptor_pdb) if result.receptor_pdb else None)
                        ),
                        "ligand_sdf": stage2_row.get("pose_sdf") or None,
                    }
                )
        solvated = rescore_poses(
            pose_entries,
            backend=cfg.solvation.backend,
            solvent_model=cfg.solvation.solvent_model,
            work_dir=out_dir / "work" / "solvation",
            minimise=cfg.solvation.minimise_pose,
        )
        if solvated:
            tables["solvated_rescoring"] = solvation_frame(solvated)
            charged = [
                name for name, lig in zip(ligands.names, ligands)
                if getattr(lig, "formal_charge", 0) != 0
            ]
            run_warnings.extend(solvation_warnings(solvated, charged))

    # --- ADME/T ---------------------------------------------------------------------
    if cfg.admet.enabled:
        admet = admet_frame(ligands)
        admet = merge_external_admet(admet, cfg.admet.external_csv)
        tables["admet_scorecard"] = filter_for_stage(admet, domains, "admet")

    # --- skin pharmacology ------------------------------------------------------------
    penetration = pd.DataFrame()
    markers = pd.DataFrame()
    if cfg.skin_pharma.enabled:
        penetration = penetration_frame(
            ligands,
            surface_ph=cfg.skin_pharma.surface_ph,
            viable_ph=cfg.skin_pharma.viable_ph,
            applied_concentration_uM=cfg.skin_pharma.applied_concentration_uM,
        )
        penetration = filter_for_stage(penetration, domains, "penetration")
        tables["skin_penetration"] = penetration
        if not affinity.empty:
            markers = predict_marker_panel(
                affinity[["ligand", "target", "dg_kcal_mol"]],
                penetration,
                panel,
                applied_concentration_uM=cfg.skin_pharma.applied_concentration_uM,
                hill_coefficient=cfg.skin_pharma.markers.hill_coefficient,
                default_emax_percent=cfg.skin_pharma.markers.emax_percent,
                dg_uncertainty_kcal=cfg.skin_pharma.markers.dg_uncertainty_kcal,
                n_monte_carlo=cfg.skin_pharma.markers.n_monte_carlo,
                seed=cfg.run.seed,
            )
            markers = filter_for_stage(markers, domains, "markers")
            tables["marker_predictions"] = markers

            calibration_source = assay_csv or cfg.skin_pharma.markers.calibration_csv
            if calibration_source is not None and not markers.empty:
                try:
                    merged_assay, results = calibrate_markers(
                        calibration_source, markers, penetration
                    )
                    tables["marker_calibration"] = pd.DataFrame(
                        [r.as_dict() for r in results]
                    )
                    tables["marker_calibration_detail"] = merged_assay
                except (ValueError, ImportError) as exc:
                    LOG.warning("marker calibration skipped: %s", exc)

    # --- cosmetic safety ---------------------------------------------------------------
    safety = pd.DataFrame()
    if cfg.safety.enabled:
        kb = SafetyKnowledgeBase.from_yaml(cfg.safety.alerts_config)
        uv_map = (
            load_uv_epsilon_table(cfg.safety.uv_epsilon_csv)
            if cfg.safety.uv_epsilon_csv else {}
        )
        safety = safety_frame(
            ligands, kb, uv_epsilon=uv_map,
            uv_epsilon_cutoff=cfg.safety.uv_epsilon_cutoff,
            enable_quantum=cfg.safety.quantum,
        )
        safety = filter_for_stage(safety, domains, "safety")
        tables["safety_detail"] = safety
        scorecard = safety_scorecard(safety)
        tables["safety_scorecard"] = scorecard
        tables["quantum_descriptors"] = quantum_frame(
            ligands, enable_external=cfg.safety.quantum
        )

        # Expert-system dossiers are imported, not reimplemented: a Derek or Sarah
        # determination is what a safety assessor will accept, and the local SMARTS screen
        # is not. Where the two disagree, both are reported.
        dossier_paths = cfg.dossiers.as_mapping()
        if dossier_paths:
            from insilico_derm.admet.dossiers import (
                dossier_warnings,
                load_dossiers,
                reconcile_with_local,
            )

            external = load_dossiers(dossier_paths)
            if not external.empty:
                tables["external_dossiers"] = external
                reconciliation = reconcile_with_local(external, scorecard)
                if not reconciliation.empty:
                    tables["dossier_reconciliation"] = reconciliation
                    run_warnings.extend(dossier_warnings(reconciliation))

        # --- the safety bridge: external QSAR, Toxtree, the QSAR Toolbox ------------
        # Three ways in, one shape out. None of the three tools is reimplemented here and none
        # is called without being configured. Every row carries which tool produced it, how
        # far outside the training domain the structure sits and how much the tool trusts its
        # own answer, so the applicability-domain gate is a test on a column rather than a
        # branch per vendor.
        if cfg.safety_bridge.enabled:
            bridge = cfg.safety_bridge
            # Out-of-domain species are why this exists. A polyelectrolyte sits outside every
            # one of these models, and the row that says so is the finding.
            smiles_by_name = {lig.name: lig.smiles for lig in ligands}

            if bridge.qsar_exports:
                from insilico_derm.safety_bridge.qsar import (
                    import_opera,
                    load_qsar,
                    qsar_frame,
                    qsar_warnings,
                )

                if bridge.opera_endpoints and "opera" in bridge.qsar_exports:
                    predictions = [
                        *import_opera(
                            bridge.qsar_exports["opera"], models=bridge.opera_endpoints
                        ),
                        *load_qsar(
                            {
                                k: v for k, v in bridge.qsar_exports.items()
                                if k.lower() != "opera"
                            }
                        ),
                    ]
                else:
                    predictions = load_qsar(dict(bridge.qsar_exports))
                if predictions:
                    frame = qsar_frame(predictions)
                    if bridge.require_in_domain:
                        # The gate narrows what may support a claim; it removes no row and
                        # changes no value, so the extrapolations stay visible beside it.
                        frame["supports_claim"] = frame["usable_for_claim"]
                    else:
                        frame["supports_claim"] = frame["value"].notna()
                    tables["qsar_predictions"] = frame
                    run_warnings.extend(qsar_warnings(predictions))

            if bridge.toxtree_jar is not None or bridge.toxtree_fixture_dir is not None:
                from insilico_derm.safety_bridge.toxtree import (
                    assess_with_toxtree,
                    toxtree_frame,
                    toxtree_warnings,
                )

                assessed = []
                for module in bridge.toxtree_modules:
                    assessed.extend(
                        assess_with_toxtree(
                            smiles_by_name,
                            module=module,
                            jar=bridge.toxtree_jar,
                            fixture_dir=bridge.toxtree_fixture_dir,
                            work_dir=out_dir / "work" / "toxtree",
                        )
                    )
                if assessed:
                    tables["toxtree_cramer"] = toxtree_frame(assessed)
                    run_warnings.extend(toxtree_warnings(assessed))

            if bridge.toolbox_port is not None or bridge.toolbox_fixture_dir is not None:
                from insilico_derm.safety_bridge.toolbox_api import (
                    ToolboxClient,
                    query_toolbox,
                    toolbox_frame,
                    toolbox_warnings,
                )

                records = query_toolbox(
                    smiles_by_name,
                    client=ToolboxClient(
                        host=bridge.toolbox_host,
                        port=bridge.toolbox_port,
                        routes=bridge.toolbox_routes,
                        fixture_dir=bridge.toolbox_fixture_dir,
                    ),
                    route=bridge.toolbox_route,
                )
                if records:
                    tables["qsar_toolbox_records"] = toolbox_frame(records)
                    run_warnings.extend(toolbox_warnings(records))

    # --- surface film and conditioning -------------------------------------------
    # This is the one stage that applies to the polymer as supplied rather than to a repeat
    # unit, because film formation is a bulk colloidal property of the chain-length
    # distribution. It is a formulation-physics hypothesis, not a receptor claim, and the
    # provenance tag says so.
    if cfg.surface_film.enabled:
        from insilico_derm.surface_film import (
            FilmFormulation,
            film_frame,
            film_profile,
            film_warnings,
        )

        formulation = FilmFormulation(
            name=cfg.run.name,
            mn_kda=cfg.surface_film.mw_kda_distribution.mn_kda,
            mw_kda=cfg.surface_film.mw_kda_distribution.mw_kda,
            degree_of_deacetylation_pct=cfg.surface_film.degree_of_deacetylation_pct,
            counter_ion=cfg.surface_film.counter_ion,
            formulation_ph=cfg.surface_film.formulation_ph,
            solids_wt_pct=cfg.surface_film.solids_wt_pct,
            uv_filter_present=bool(cfg.surface_film.uv_filters),
            uv_filter_name=", ".join(cfg.surface_film.uv_filters),
        )
        profile = film_profile(formulation)
        tables["surface_film_scorecard"] = film_frame([formulation])
        run_warnings.extend(film_warnings([profile]))
        if cfg.surface_film.calibration_csv is not None:
            from insilico_derm.surface_film import calibrate_film

            try:
                merged_film, film_fit = calibrate_film(
                    tables["surface_film_scorecard"], cfg.surface_film.calibration_csv
                )
                tables["surface_film_calibration_detail"] = merged_film
                tables["surface_film_calibration"] = film_fit
            except (OSError, ValueError) as exc:
                LOG.warning("surface film calibration skipped: %s", exc)

    # --- seepage, layer retention and clearance -----------------------------------
    if cfg.seepage.enabled and not penetration.empty:
        from insilico_derm.seepage import (
            inputs_from_penetration,
            seepage_frame,
            seepage_warnings,
        )

        seepage_inputs = inputs_from_penetration(
            penetration,
            charges={name: int(getattr(lig, "formal_charge", 0))
                     for name, lig in zip(ligands.names, ligands)},
            entity_classes={name: domain.entity_class
                            for name, domain in domains.items()},
        )
        seepage = seepage_frame(
            seepage_inputs,
            exposure_hours=cfg.seepage.exposure_hours,
            applied_concentration_ug_ml=cfg.seepage.applied_concentration_ug_ml,
        )
        if not seepage.empty:
            seepage = filter_for_stage(seepage, domains, "seepage")
            tables["seepage_depth_profile"] = seepage
            run_warnings.extend(seepage_warnings(seepage))
        if cfg.seepage.calibration_csv is not None:
            from insilico_derm.seepage import calibrate_seepage

            try:
                measured, fit = calibrate_seepage(seepage, cfg.seepage.calibration_csv)
                tables["seepage_calibration_detail"] = measured
                tables["seepage_calibration"] = fit
            except (OSError, ValueError) as exc:
                LOG.warning("seepage calibration skipped: %s", exc)

    # --- dermo-cosmetic master summary ----------------------------------------------
    if not affinity.empty and not penetration.empty:
        tables["dermo_cosmetic_master_summary"] = dermo_cosmetic_master_summary(
            tables.get("docking_affinity_matrix", pd.DataFrame()),
            affinity,
            penetration,
            tables.get("interaction_fingerprints", pd.DataFrame()),
            markers,
            target_meta=tables.get("skin_targets"),
        )

    # --- statistics -------------------------------------------------------------------
    stats_frame = tables.get("docking_affinity_matrix", pd.DataFrame())
    if not stats_frame.empty:
        group_columns = [c for c in ("target", cfg.stats.group_by) if c in stats_frame.columns]
        tables["descriptive_statistics"] = descriptive_table(
            stats_frame, "dg_kcal_mol", group_columns
        )
        comparisons = []
        for column in group_columns:
            try:
                comparisons.append(
                    compare_groups(stats_frame, "dg_kcal_mol", column, alpha=cfg.stats.alpha)
                )
            except ImportError as exc:
                LOG.warning("statistics skipped: %s", exc)
                break
        if comparisons:
            tables["statistical_comparisons"] = comparison_table(
                comparisons, method=cfg.stats.correction, alpha=cfg.stats.alpha
            )
            posthoc = posthoc_table(
                comparisons, method=cfg.stats.correction, alpha=cfg.stats.alpha
            )
            if not posthoc.empty:
                tables["posthoc_comparisons"] = posthoc
        pairs = [("dg_kcal_mol", "rescore_pred"), ("dg_kcal_mol", "ligand_efficiency")]
        if "log_kp_cm_h" in penetration.columns and not penetration.empty:
            stats_frame = stats_frame.merge(
                penetration[["ingredient", "log_kp_cm_h"]].rename(
                    columns={"ingredient": "ligand"}
                ),
                on="ligand", how="left",
            )
            pairs.append(("dg_kcal_mol", "log_kp_cm_h"))
        try:
            tables["correlation_analysis"] = correlation_table(
                stats_frame, pairs,
                bootstrap_iterations=cfg.stats.bootstrap_iterations, seed=cfg.run.seed,
            )
        except ImportError as exc:
            LOG.warning("correlation analysis skipped: %s", exc)
        if "meta_activity" in stats_frame.columns:
            try:
                labelled = stats_frame.assign(
                    _label=stats_frame["meta_activity"].astype(str).str.lower()
                    .isin(("active", "1", "true", "yes")).astype(int)
                )
                auroc_rows: list[dict[str, Any]] = []
                # Per target: one score per ligand, so actives/decoys are not duplicated.
                for target, block in labelled.groupby("target", sort=True):
                    auroc_rows.append(
                        {
                            "scope": str(target),
                            **classification_metrics(
                                block["dg_kcal_mol"], block["_label"],
                                bootstrap_iterations=cfg.stats.bootstrap_iterations,
                                seed=cfg.run.seed,
                            ),
                        }
                    )
                # Consensus: each ligand's best score across the panel, counted once.
                best = (
                    labelled.sort_values("dg_kcal_mol")
                    .groupby("ligand", as_index=False)
                    .first()
                )
                auroc_rows.append(
                    {
                        "scope": "BEST_ACROSS_PANEL",
                        **classification_metrics(
                            best["dg_kcal_mol"], best["_label"],
                            bootstrap_iterations=cfg.stats.bootstrap_iterations,
                            seed=cfg.run.seed,
                        ),
                    }
                )
                tables["classification_performance"] = pd.DataFrame(auroc_rows)
            except ImportError as exc:
                LOG.warning("classification metrics skipped: %s", exc)

    # --- categorical association tests ----------------------------------------------
    # Chi-square needs expected counts, not observed ones, to be large enough. When
    # Cochran's rule fails the statistic's reference distribution does not hold, so an exact
    # test is substituted rather than a chi-square p-value being reported anyway.
    if cfg.stats.chi_square.enabled:
        from insilico_derm.stats.chi2 import run_test_plan

        pooled = _chi2_source_frame(tables)
        if not pooled.empty:
            plan = _parse_chi2_pairs(cfg.stats.chi_square.pairs, pooled)
            try:
                chi2_tests, chi2_residuals, chi2_results = run_test_plan(
                    pooled, plan or None,
                    method=cfg.stats.correction, alpha=cfg.stats.alpha,
                )
            except ImportError as exc:
                LOG.warning("chi-square tests skipped: %s", exc)
            else:
                if not chi2_tests.empty:
                    tables["chi2_tests"] = chi2_tests
                if not chi2_residuals.empty:
                    tables["chi2_residuals"] = chi2_residuals
                exact = [r for r in chi2_results if "exact" in r.test]
                if exact:
                    run_warnings.append(
                        f"{len(exact)} of {len(chi2_results)} categorical tests fell back to "
                        f"an exact test because expected cell counts were too small for the "
                        f"chi-square approximation: "
                        f"{', '.join(sorted(r.name for r in exact))}."
                    )

    # --- the funnel: how far each row got, and what that permits ---------------------
    # Last, because it reads what every stage wrote and recomputes none of it. The confirmation
    # axis is kept off `provenance` on purpose: a triaged docking row has to say both where its
    # number came from and that nothing has confirmed it, and one tag per row cannot.
    if cfg.funnel.enabled:
        from insilico_derm.funnel import build_funnel, join_confirmation
        from insilico_derm.funnel.confirmation import classify_confirmation

        enabled_stages = [
            stage for stage, enabled in (
                ("speciation", cfg.prep_ion.enabled),
                ("docking", campaign is not None),
                ("stage2_rescoring", cfg.stage2.enabled and bool(
                    cfg.stage2.rescoring_functions
                )),
                ("stage2_pose_checks", cfg.stage2.enabled and cfg.stage2.pose_checks),
                ("stage2_cnn", cfg.stage2.enabled and cfg.stage2.gnina),
                ("solvated_rescoring", cfg.solvation.backend != "none"),
                ("penetration", cfg.skin_pharma.enabled),
                ("markers", cfg.skin_pharma.enabled),
                ("safety_alerts", cfg.safety.enabled),
                ("qsar_import", bool(cfg.safety_bridge.qsar_exports)),
                ("toxtree", cfg.safety_bridge.toxtree_jar is not None
                 or cfg.safety_bridge.toxtree_fixture_dir is not None),
                ("qsar_toolbox", cfg.safety_bridge.toolbox_port is not None
                 or cfg.safety_bridge.toolbox_fixture_dir is not None),
                ("surface_film", cfg.surface_film.enabled),
                ("seepage", cfg.seepage.enabled),
            ) if enabled
        ]
        funnel_tables, funnel_notes = build_funnel(
            tables,
            species=ligands.names,
            enabled_stages=enabled_stages,
            claim=cfg.funnel.claim,
            minimum_confirmation=cfg.funnel.minimum_confirmation,
            agreement_kcal_mol=cfg.funnel.agreement_kcal_mol,
        )
        tables.update(funnel_tables)
        run_warnings.extend(funnel_notes)

        if cfg.funnel.annotate_master_summary:
            summary = tables.get("dermo_cosmetic_master_summary", pd.DataFrame())
            if not summary.empty:
                confirmations = classify_confirmation(
                    docking=tables.get("docking_affinity_matrix", pd.DataFrame()),
                    orthogonal=tables.get("orthogonal_rescoring"),
                    plausibility=tables.get("pose_plausibility"),
                    qsar=tables.get("qsar_predictions"),
                    dossiers=tables.get("external_dossiers"),
                    agreement_kcal_mol=cfg.funnel.agreement_kcal_mol,
                )
                # Left join: a summary row with no confirmation record still belongs in the
                # summary, and is labelled TRIAGE_ONLY rather than left blank - a blank in this
                # column is the one thing a reader would most readily misread as "fine".
                tables["dermo_cosmetic_master_summary"] = join_confirmation(
                    summary, confirmations
                )

    if run_warnings:
        tables["run_warnings"] = pd.DataFrame(
            {"warning": run_warnings, "provenance": "NOT_APPLICABLE"}
        )

    # --- report ---------------------------------------------------------------------
    engine_version = (
        campaign.results[0].engine_version if campaign and campaign.results else "n/a"
    )
    meta: dict[str, Any] = {
        "run_name": cfg.run.name,
        "seed": cfg.run.seed,
        "engine": cfg.docking.engine,
        "engine_version": engine_version,
        "n_ligands": len(ligands),
        "n_targets": len(campaign.receptors) if campaign else 0,
        "n_results": len(campaign.results) if campaign else 0,
        "n_failures": len(campaign.failures) if campaign else 0,
        "marker_mode": (
            "calibrated" if "marker_calibration" in tables else cfg.skin_pharma.markers.mode
        ),
        "charge_mode": cfg.prep_ion.charge_mode if cfg.prep_ion.enabled else "obabel_ph74",
        "solvation_backend": cfg.solvation.backend,
        "n_polymeric_species": sum(1 for d in domains.values() if d.is_polymeric),
        "n_warnings": len(run_warnings),
        "insilico_derm_version": __version__,
        "disclaimer": DISCLAIMER,
        **dict(extra_meta or {}),
    }
    pipeline_result = PipelineResult(
        config=cfg, ligands=ligands, tables=tables, campaign=campaign, meta=meta
    )
    if write_reports:
        pipeline_result.report = write_report(
            tables,
            out_dir,
            meta=meta,
            formats=cfg.reports.formats,
            figures=cfg.reports.figures,
            figure_format=cfg.reports.figure_format,
            dpi=cfg.reports.dpi,
            parquet=cfg.reports.parquet,
            config_yaml=cfg.to_yaml(),
            single_document=cfg.reports.single_document,
            figure_context={"control_ligands": list(panel.controls().values())},
        )
    return pipeline_result
