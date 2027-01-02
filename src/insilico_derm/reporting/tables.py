"""Report tables, including the two dermo-cosmetic summary tables.

Column order in the master summary and the safety scorecard is fixed by specification, so
downstream consumers (spreadsheets, LIMS imports, manuscript tables) can rely on it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from insilico_derm.logging_utils import get_logger

LOG = get_logger(__name__)

MASTER_SUMMARY_COLUMNS: tuple[str, ...] = (
    "Ingredient", "MW (Da)", "cLogP", "logKp", "Primary Skin Layer", "Target (PDB)",
    "dG (kcal/mol)", "Ki", "LE", "Key Residues", "Predicted dROS (%)",
    "Predicted dTNF-a (%)", "Predicted dIL-6 (%)", "Provenance",
)
SAFETY_SCORECARD_COLUMNS: tuple[str, ...] = (
    "Ingredient", "Irritation Tier", "DPRA Alert Domain", "Pre/Pro-Hapten Flag",
    "LLNA Potency Proxy", "Phototoxicity Alert", "Chromophore / SMARTS Trigger",
    "UV epsilon (if supplied)", "Overall Safety Flag", "Provenance",
)

CAVEATS: dict[str, str] = {
    "funnel": (
        "**The funnel recomputes nothing; it records how far each row got.** `provenance` says "
        "where a number came from and `confirmation_level` says what has since checked it, on "
        "a separate axis, because a triaged docking row has to state both at once. A claim the "
        "gate blocked is a statement this run's evidence does not reach, not a finding against "
        "the ingredient; the rule that blocked it is named in `claim_gate.csv` so the rule "
        "can be argued with rather than the verdict. Promotion means no rule objected to the "
        "wording, never that the claim is established."
    ),
    "in_silico": (
        "**In silico scores are hypotheses, not measurements.** Docking free energies carry "
        "roughly 1.5-2.5 kcal/mol of error, which is a 10-70x uncertainty on Ki. Ranking is "
        "more reliable than absolute values. Every result here requires confirmation by "
        "in vitro and, where relevant, in vivo experiments before it supports any claim."
    ),
    "markers": (
        "**Predicted marker modulation is a model output, not an assay result.** The "
        "percentages for ROS, TNF-alpha, IL-6, IL-1beta and MMP-1 come from a Hill occupancy "
        "surrogate driven by theoretical Ki and layer-adjusted effective concentration. They "
        "are tagged `PREDICTED_MODEL` and must never be presented as ELISA pg/mL or DCFDA RFU "
        "values. Use the calibration adapter with real HaCaT/fibroblast data before quoting "
        "any number."
    ),
    "safety": (
        "**Cosmetic safety alerts are R&D screening proxies.** They do not replace OECD TG 404 "
        "/ TG 439 / TG 431 (irritation and corrosion), TG 442C (DPRA), TG 442D (KeratinoSens) "
        "and TG 442E (h-CLAT) for sensitisation, TG 432 (3T3 NRU phototoxicity), ICH S10, or "
        "human patch testing, and they are not a regulatory clearance of any kind."
    ),
    "penetration": (
        "**Penetration parameters are theoretical.** log Kp comes from the Potts-Guy "
        "correlation, flux from Fick's first law and lag time from a diffusional estimate; the "
        "compartment distribution is a decision rule over MW, logD, TPSA and flexibility. "
        "Confirm with Franz-cell permeation, tape stripping or confocal Raman."
    ),
    "statistics": (
        "**Statistics describe the computed set, not biological reality.** With small ligand "
        "panels, confidence intervals are wide and a single compound can dominate a group "
        "comparison. Adjusted p-values are reported alongside raw ones; read the effect sizes. "
        "For the categorical tests, chi-square needs expected counts to be large enough, not "
        "observed ones: where Cochran's rule fails an exact test is substituted and the table "
        "says which test was used, so a chi-square p-value is never reported for a table that "
        "cannot support one."
    ),
    "film": (
        "**Film and conditioning outputs describe the formulation, not a receptor.** Charge "
        "density, adsorption and continuity are computed from the molecular-weight "
        "distribution, degree of deacetylation, counter-ion and pH, and the TEWL band is a "
        "ranking hypothesis tagged `PREDICTED_FILM_MODEL`. Nothing here supports a "
        "target-mediated claim, and nothing here substitutes for Tewameter or Corneometer "
        "measurement on the finished formulation."
    ),
    "seepage": (
        "**Seepage outputs are a compartment model.** They are driven by the same Potts-Guy "
        "permeability as the single-barrier stage, so they inherit its error, and the "
        "systemic-clearance figure is a mass-balance consequence of that model rather than a "
        "toxicokinetic prediction. Species above 500 Da and polyelectrolytes are excluded "
        "rather than extrapolated. Confirm with Franz-cell permeation, tape stripping or "
        "confocal Raman."
    ),
}


def _fmt_ki(row: Mapping[str, Any]) -> str:
    value, unit = row.get("ki_value"), row.get("ki_unit")
    if value is None or unit is None:
        return "n/a"
    return f"{value:g} {unit}"


def dermo_cosmetic_master_summary(
    docking: pd.DataFrame,
    affinity: pd.DataFrame,
    penetration: pd.DataFrame,
    interactions: pd.DataFrame,
    markers: pd.DataFrame,
    *,
    target_meta: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build the Dermo-Cosmetic Master Summary table (one row per ingredient x target)."""
    if affinity.empty:
        return pd.DataFrame(columns=MASTER_SUMMARY_COLUMNS)
    carry = [c for c in ("ligand", "target", "provenance", "engine") if c in docking.columns]
    frame = (
        affinity.merge(docking[carry].drop_duplicates(), on=["ligand", "target"], how="left")
        if {"ligand", "target"}.issubset(carry) else affinity.copy()
    )
    if not interactions.empty and "key_residues" in interactions.columns:
        frame = frame.merge(
            interactions[["ligand", "target", "key_residues", "n_hbonds"]],
            on=["ligand", "target"], how="left",
        )
    else:
        frame["key_residues"] = "n/a"
        frame["n_hbonds"] = None
    pen_cols = [c for c in ("ingredient", "mw_da", "clogp", "log_kp_cm_h",
                            "primary_skin_layer") if c in penetration.columns]
    frame = frame.merge(
        penetration[pen_cols].rename(columns={"ingredient": "ligand"}),
        on="ligand", how="left", suffixes=("", "_pen"),
    )
    pdb_lookup: dict[str, str] = {}
    if target_meta is not None and not target_meta.empty and "pdb_id" in target_meta.columns:
        pdb_lookup = dict(zip(target_meta["target"], target_meta["pdb_id"].fillna("n/a")))

    marker_wide = pd.DataFrame()
    if not markers.empty:
        marker_wide = markers.pivot_table(
            index="ingredient", columns="marker", values="predicted_pct_change",
            aggfunc="min",
        )

    rows: list[dict[str, Any]] = []
    for _, record in frame.iterrows():
        ligand = str(record["ligand"])
        target = str(record["target"])
        pdb = pdb_lookup.get(target)
        provenances = [str(record.get("provenance", "DOCKED")), "PREDICTED_MODEL"]
        rows.append(
            {
                "Ingredient": ligand,
                "MW (Da)": record.get("mw_da"),
                "cLogP": record.get("clogp"),
                "logKp": record.get("log_kp_cm_h"),
                "Primary Skin Layer": record.get("primary_skin_layer", "n/a"),
                "Target (PDB)": f"{target} ({pdb})" if pdb else target,
                "dG (kcal/mol)": record.get("dg_kcal_mol"),
                "Ki": _fmt_ki(record),
                "LE": record.get("ligand_efficiency"),
                "Key Residues": record.get("key_residues", "n/a"),
                "Predicted dROS (%)": (
                    marker_wide.at[ligand, "ROS"]
                    if not marker_wide.empty and ligand in marker_wide.index
                    and "ROS" in marker_wide.columns else None
                ),
                "Predicted dTNF-a (%)": (
                    marker_wide.at[ligand, "TNF_ALPHA"]
                    if not marker_wide.empty and ligand in marker_wide.index
                    and "TNF_ALPHA" in marker_wide.columns else None
                ),
                "Predicted dIL-6 (%)": (
                    marker_wide.at[ligand, "IL6"]
                    if not marker_wide.empty and ligand in marker_wide.index
                    and "IL6" in marker_wide.columns else None
                ),
                "Provenance": "+".join(dict.fromkeys(provenances)),
            }
        )
    out = pd.DataFrame(rows, columns=list(MASTER_SUMMARY_COLUMNS))
    return out.sort_values(["Ingredient", "dG (kcal/mol)"], ignore_index=True)


def safety_scorecard(safety: pd.DataFrame) -> pd.DataFrame:
    """Build the Cosmetic Safety Scorecard table with the specified column order."""
    if safety.empty:
        return pd.DataFrame(columns=SAFETY_SCORECARD_COLUMNS)
    rows: list[dict[str, Any]] = []
    for _, record in safety.iterrows():
        triggers = [
            str(record.get("dpra_smarts_triggers", "none")),
            str(record.get("phototoxicity_triggers", "none")),
            str(record.get("irritation_triggers", "none")),
        ]
        trigger_text = " || ".join(t for t in triggers if t and t != "none") or "none"
        rows.append(
            {
                "Ingredient": record.get("ingredient"),
                "Irritation Tier": record.get("irritation_tier"),
                "DPRA Alert Domain": record.get("dpra_alert_domains"),
                "Pre/Pro-Hapten Flag": record.get("pre_pro_hapten_alerts"),
                "LLNA Potency Proxy": record.get("llna_potency_proxy"),
                "Phototoxicity Alert": record.get("phototoxicity_alert"),
                "Chromophore / SMARTS Trigger": trigger_text,
                "UV epsilon (if supplied)": record.get("uv_epsilon_l_mol_cm"),
                "Overall Safety Flag": record.get("overall_safety_flag"),
                "Provenance": record.get("provenance", "IN_SILICO_ALERT"),
            }
        )
    return pd.DataFrame(rows, columns=list(SAFETY_SCORECARD_COLUMNS))


def to_markdown(frame: pd.DataFrame, *, max_rows: int = 60, float_fmt: str = "{:.3f}") -> str:
    """Render a DataFrame as a GitHub-flavoured Markdown table."""
    if frame is None or frame.empty:
        return "_No rows._\n"
    shown = frame.head(max_rows).copy()
    for column in shown.columns:
        if pd.api.types.is_float_dtype(shown[column]):
            shown[column] = shown[column].map(
                lambda v: "" if pd.isna(v) else float_fmt.format(v)
            )
        else:
            shown[column] = shown[column].astype(str).str.replace("|", "\\|", regex=False)
    header = "| " + " | ".join(str(c) for c in shown.columns) + " |"
    divider = "| " + " | ".join("---" for _ in shown.columns) + " |"
    body = "\n".join(
        "| " + " | ".join("" if pd.isna(cell) else str(cell) for cell in row) + " |"
        for row in shown.to_numpy(dtype=object)
    )
    note = ""
    if len(frame) > max_rows:
        note = f"\n\n_Showing {max_rows} of {len(frame)} rows; the full table is in the CSV._\n"
    return "\n".join([header, divider, body]) + "\n" + note


def write_tables(
    tables: Mapping[str, pd.DataFrame],
    out_dir: str | Path,
    *,
    formats: Sequence[str] = ("csv",),
    parquet: bool = False,
) -> dict[str, list[Path]]:
    """Write every table to the requested formats and return the written paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, list[Path]] = {}
    for name, frame in tables.items():
        if frame is None:
            continue
        paths: list[Path] = []
        if "csv" in formats:
            path = out_dir / f"{name}.csv"
            frame.to_csv(path, index=False)
            paths.append(path)
        if "json" in formats:
            path = out_dir / f"{name}.json"
            frame.to_json(path, orient="records", indent=2)
            paths.append(path)
        if parquet:
            try:
                path = out_dir / f"{name}.parquet"
                frame.to_parquet(path, index=False)
                paths.append(path)
            except (ImportError, ValueError) as exc:  # pragma: no cover - pyarrow missing
                LOG.warning("parquet export skipped for %s: %s", name, exc)
        written[name] = paths
    LOG.info("wrote %d table(s) to %s", len(written), out_dir)
    return written
