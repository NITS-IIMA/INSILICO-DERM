"""Assemble the deterministic ``reports/`` bundle (Markdown + HTML + tables + figures)."""

from __future__ import annotations

import base64
import html
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from insilico_derm import DISCLAIMER, __version__
from insilico_derm.logging_utils import get_logger
from insilico_derm.reporting.figures import render_figures
from insilico_derm.reporting.tables import CAVEATS, to_markdown, write_tables

LOG = get_logger(__name__)

# (table key, heading, caveat key) in report order.
TABLE_SECTIONS: tuple[tuple[str, str, str | None], ...] = (
    ("scope_matrix", "Combined executive scope matrix: what applies to which species", None),
    ("applicability_domain", "Applicability domain per species and stage", None),
    ("structure_qc", "Dataset and structure QC", None),
    ("speciation_summary", "Ionisation state actually docked", None),
    ("charge_collapse_audit", "Charge-collapse audit of prepared docking inputs", None),
    ("ligand_descriptors", "Physicochemical descriptors and drug-likeness gate", None),
    ("docking_affinity_matrix", "Docking and rescoring matrix", "in_silico"),
    ("interaction_fingerprints", "Interaction fingerprints", None),
    ("redocking_validation", "Redocking validation", None),
    (
        "redocking_withheld",
        "Redocking withheld, and why",
        None,
    ),
    ("rescore_summary", "Machine-learning rescoring: split, leakage and performance",
     "in_silico"),
    (
        "orthogonal_rescoring",
        "Stage 2: the same poses under a second scoring function",
        "in_silico",
    ),
    ("pose_plausibility", "Stage 2: pose-plausibility checks", "in_silico"),
    ("cnn_rescoring", "Stage 2: convolutional-network pose scoring", "in_silico"),
    ("retained_poses", "Pose files retained for Stage 2", None),
    ("solvated_rescoring", "Implicit-solvent rescoring beside the raw docking score",
     "in_silico"),
    ("redock_benchmark", "Redocking benchmark: can this setup reproduce a known pose?", None),
    ("enrichment_benchmark", "Decoy enrichment: can this setup rank actives above decoys?",
     None),
    ("admet_scorecard", "ADME/T and toxicity scorecard", "in_silico"),
    ("skin_penetration", "Skin-layer penetration parameters", "penetration"),
    ("skin_targets", "Skin target panel", None),
    ("marker_predictions", "Predicted marker modulation", "markers"),
    ("marker_calibration", "Marker calibration against measured assay data", "markers"),
    ("dermo_cosmetic_master_summary", "Dermo-cosmetic master summary", "markers"),
    ("safety_scorecard", "Cosmetic safety scorecard", "safety"),
    ("external_dossiers", "Imported expert-system determinations", "safety"),
    ("dossier_reconciliation", "External expert calls versus local structural alerts",
     "safety"),
    (
        "qsar_predictions",
        "Imported QSAR predictions, with applicability domain and reliability",
        "safety",
    ),
    ("toxtree_cramer", "Toxtree Cramer class and the threshold of toxicological concern",
     "safety"),
    ("qsar_toolbox_records", "OECD QSAR Toolbox categories, analogues and model calls",
     "safety"),
    ("confirmation_levels", "How far each ingredient-target row was confirmed", "funnel"),
    ("funnel_summary", "The funnel's shape: rows at each confirmation level", "funnel"),
    ("funnel_matrix", "Which stage reached which species, and what it produced", "funnel"),
    ("provenance_matrix", "Which provenance tags each table actually emitted", "funnel"),
    ("claim_gate", "Claim promotion, with the rule IDs that decided each row", "funnel"),
    ("claim_gate_rules", "What each claim-gate rule requires", "funnel"),
    (
        "cross_stage_calibration",
        "Every model in the run that met measured data, and on how many observations",
        "funnel",
    ),
    ("surface_film_scorecard", "Surface film and conditioning scorecard", "film"),
    ("surface_film_calibration", "Film model calibrated against measured TEWL data", "film"),
    ("seepage_depth_profile", "Seepage, layer retention and systemic clearance", "seepage"),
    ("seepage_calibration", "Seepage model calibrated against Franz-cell data", "seepage"),
    ("descriptive_statistics", "Descriptive statistics", "statistics"),
    ("statistical_comparisons", "Statistical comparisons", "statistics"),
    ("posthoc_comparisons", "Post-hoc pairwise comparisons", "statistics"),
    ("correlation_analysis", "Correlation and agreement analysis", "statistics"),
    ("classification_performance", "Actives/decoys classification performance", "statistics"),
    ("chi2_tests", "Categorical association tests (chi-square, exact fallback)", "statistics"),
    ("chi2_residuals", "Observed versus expected cell counts and residuals", "statistics"),
    ("quantum_descriptors", "Electronic / quantum descriptors", None),
    ("run_warnings", "Warnings raised by this run", None),
    ("run_failures", "Failures and skipped records", None),
)

FIGURE_CAPTIONS: dict[str, str] = {
    "ranked_affinity": "Ranked best docking score per ingredient, with reference controls highlighted.",
    "score_distributions": "Docking score distributions per target and chemical class (violin + box + strip).",
    "docking_vs_rescore": "Physics-based docking score versus ML rescore, with OLS fit and bootstrap 95% band.",
    "admet_profile": "Per-ingredient ADME/T radar profiles and the toxicity alert heatmap.",
    "redock_rmsd": "Redocking RMSD against the crystallographic pose, with the 2.0 A criterion.",
    "interaction_summary": "Interaction-type composition of the best-scored pose per complex.",
    "skin_penetration_map": "Predicted distribution of the applied dose across skin depth compartments.",
    "binding_energy_matrix": "Ingredient x target binding-energy matrix annotated with H-bond counts.",
    "marker_modulation_panel": "Predicted ROS/TNF-alpha/IL-6/IL-1beta/MMP-1 modulation with 95% intervals.",
    "safety_alerts_heatmap": "Cosmetic safety alerts per ingredient and hazard endpoint, with mechanistic labels.",
    "chi2_contingency_heatmap": (
        "Observed versus expected cell counts for each categorical association test, coloured "
        "by standardised residual. Hatched cells have an expected count below 5, where the "
        "chi-square approximation does not hold and an exact test was substituted."
    ),
    "surface_film_scorecard": (
        "Charge density, electrostatic adsorption proxy and film continuity per formulation, "
        "with the hypothesised TEWL reduction band. Ranking hypothesis, not a measurement."
    ),
    "seepage_depth_profile": (
        "Modelled distribution of the applied dose across the five compartments at the end of "
        "exposure, including the systemic/lymphatic clearance sink."
    ),
}


@dataclass(slots=True)
class ReportBundle:
    """Paths and metadata of a written report bundle."""

    out_dir: Path
    markdown: Path | None = None
    html: Path | None = None
    single_document: Path | None = None
    tables: dict[str, list[Path]] = field(default_factory=dict)
    figures: dict[str, Path] = field(default_factory=dict)
    manifest: Path | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "out_dir": str(self.out_dir),
            "markdown": str(self.markdown) if self.markdown else None,
            "html": str(self.html) if self.html else None,
            "single_document": str(self.single_document) if self.single_document else None,
            "n_tables": len(self.tables),
            "n_figures": len(self.figures),
            "figures": {k: str(v) for k, v in self.figures.items()},
        }


def _provenance_legend(tables: Mapping[str, pd.DataFrame]) -> list[str]:
    seen: set[str] = set()
    for frame in tables.values():
        if isinstance(frame, pd.DataFrame) and "provenance" in frame.columns:
            seen.update(str(v) for v in frame["provenance"].dropna().unique())
    legend = {
        "DOCKED": "produced by a physics-based docking engine",
        "MOCK_DRY_RUN": "produced by the deterministic mock engine - NOT a docking prediction",
        "PREDICTED_MODEL": "model output (Hill surrogate / penetration rules), not a measurement",
        "PREDICTED_RULE_BASED": "rule-based ADME/T estimate from descriptors",
        "PREDICTED_PROXY": "coarse proxy descriptor (no quantum calculation performed)",
        "SEMIEMPIRICAL_XTB": "GFN2-xTB semi-empirical calculation",
        "IN_SILICO_ALERT": "structural/physicochemical safety alert - screening proxy only",
        "MEASURED_IN_VITRO": "measured experimental assay value",
        "CALIBRATED_ON_MEASURED_DATA": "model fitted and validated against measured data",
        "VINA_DOCKING": "AutoDock Vina empirical score - no electrostatic or desolvation term",
        "RESCORED_SOLVATED": (
            "pose geometry from docking, energy recomputed in continuum solvent; reported "
            "beside the raw docking score, never in place of it"
        ),
        "PREDICTED_FILM_MODEL": (
            "bulk film/conditioning hypothesis from formulation properties - not a receptor "
            "claim and not a measurement"
        ),
        "PREDICTED_SEEPAGE_MODEL": (
            "multi-compartment permeation model - a hypothesis about distribution, not a "
            "Franz-cell result"
        ),
        "NOT_APPLICABLE": (
            "this stage does not apply to this species; no number is reported rather than a "
            "number that would not mean anything"
        ),
    }
    return [f"- `{tag}` - {legend.get(tag, 'see module documentation')}" for tag in sorted(seen)]


def _markdown_document(
    tables: Mapping[str, pd.DataFrame],
    figures: Mapping[str, Path],
    meta: Mapping[str, Any],
    *,
    config_yaml: str | None,
    max_rows: int,
) -> str:
    lines: list[str] = []
    lines.append(f"# insilico-derm report: {meta.get('run_name', 'run')}\n")
    lines.append(
        f"*Generated {meta.get('generated_at')} by insilico-derm v{__version__} "
        f"(seed {meta.get('seed')}, docking engine `{meta.get('engine')}`).*\n"
    )
    lines.append("> [!WARNING]")
    for line in DISCLAIMER.split(". "):
        if line.strip():
            lines.append(f"> {line.strip().rstrip('.')}.")
    lines.append("")

    lines.append("## Run summary\n")
    summary_rows = [
        ("Run name", meta.get("run_name")),
        ("Generated", meta.get("generated_at")),
        ("insilico-derm version", __version__),
        ("Random seed", meta.get("seed")),
        ("Docking engine", f"{meta.get('engine')} ({meta.get('engine_version', 'n/a')})"),
        ("Ingredients", meta.get("n_ligands")),
        ("Targets", meta.get("n_targets")),
        ("Docking results", meta.get("n_results")),
        ("Failures", meta.get("n_failures")),
        ("Marker engine mode", meta.get("marker_mode")),
    ]
    lines.append("| Field | Value |")
    lines.append("| --- | --- |")
    for key, value in summary_rows:
        lines.append(f"| {key} | {value if value is not None else 'n/a'} |")
    lines.append("")

    if meta.get("engine") == "mock":
        lines.append(
            "> [!CAUTION]\n"
            "> This run used the **mock** docking engine. Scores come from a descriptor-based "
            "surrogate and carry no physical meaning. Re-run with `docking.engine: vina` "
            "(or `smina`/`gnina`) before interpreting any affinity.\n"
        )

    legend = _provenance_legend(tables)
    if legend:
        lines.append("## Provenance legend\n")
        lines.extend(legend)
        lines.append("")

    if figures:
        lines.append("## Figures\n")
        for name, path in figures.items():
            caption = FIGURE_CAPTIONS.get(name, name.replace("_", " "))
            lines.append(f"### {name.replace('_', ' ').title()}\n")
            lines.append(f"![{caption}](figures/{path.name})\n")
            lines.append(f"*{caption}*\n")

    lines.append("## Tables\n")
    for key, heading, caveat in TABLE_SECTIONS:
        frame = tables.get(key)
        if not isinstance(frame, pd.DataFrame) or frame.empty:
            continue
        lines.append(f"### {heading}\n")
        lines.append(f"`tables/{key}.csv` - {len(frame)} row(s), {len(frame.columns)} column(s)\n")
        lines.append(to_markdown(frame, max_rows=max_rows))
        if caveat and caveat in CAVEATS:
            lines.append(f"> {CAVEATS[caveat]}\n")

    lines.append("## Caveats and required confirmatory testing\n")
    for key, text in CAVEATS.items():
        lines.append(f"- **{key}**: {text}")
    lines.append("")

    if config_yaml:
        lines.append("## Resolved configuration\n")
        lines.append("```yaml")
        lines.append(config_yaml.rstrip())
        lines.append("```\n")
    return "\n".join(lines)


_HTML_STYLE = """
:root { color-scheme: light dark; }
body { font-family: -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
       margin: 0 auto; max-width: 1180px; padding: 2rem 1.25rem 4rem; line-height: 1.55;
       color: #1b2330; background: #fff; }
h1 { border-bottom: 3px solid #2c6fa6; padding-bottom: .4rem; }
h2 { margin-top: 2.4rem; border-bottom: 1px solid #d8dee6; padding-bottom: .25rem; }
h3 { margin-top: 1.6rem; color: #2c6fa6; }
table { border-collapse: collapse; width: 100%; font-size: .78rem; margin: .6rem 0 1.2rem;
        display: block; overflow-x: auto; }
th, td { border: 1px solid #d8dee6; padding: .3rem .45rem; text-align: left;
         white-space: nowrap; }
th { background: #eef3f8; position: sticky; top: 0; }
tr:nth-child(even) td { background: #fafbfc; }
code { background: #f1f4f8; padding: .1rem .3rem; border-radius: 3px; font-size: .85em; }
pre { background: #f1f4f8; padding: .8rem; overflow-x: auto; border-radius: 5px; }
img { max-width: 100%; height: auto; border: 1px solid #e3e8ee; border-radius: 5px;
      padding: .3rem; background: #fff; }
.warning { background: #fff4e5; border-left: 5px solid #e8a33d; padding: .8rem 1rem;
           margin: 1rem 0; border-radius: 0 5px 5px 0; }
.caution { background: #fdecea; border-left: 5px solid #c0392b; padding: .8rem 1rem;
           margin: 1rem 0; border-radius: 0 5px 5px 0; }
.caption { font-style: italic; color: #556; font-size: .85rem; }
@media print { body { max-width: none; } table { font-size: .62rem; } }
"""


def _inline_markdown_to_html(text: str) -> str:
    """Render the inline Markdown used in caveat strings as HTML.

    The caveats are authored once and emitted into both the Markdown and the HTML report, so
    they carry Markdown emphasis. Escaping them wholesale for HTML leaves literal asterisks and
    backticks on the page. Escaping happens first and conversion second, so the emphasis markup
    is honoured while any angle bracket in the text stays inert.
    """
    escaped = html.escape(text)
    escaped = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escaped, flags=re.DOTALL)
    escaped = re.sub(r"`([^`]+)`", r"<code>\1</code>", escaped)
    return escaped


def _figure_tag(path: Path, caption: str, *, inline: bool) -> str:
    """An ``<img>`` for a figure, embedded as a data URI when the report must be one file.

    Inlining is what makes the HTML self-contained: a report that references
    ``figures/foo.png`` loses every figure the moment it is mailed or archived on its own.
    A figure that cannot be read is skipped with a visible note rather than left as a broken
    image.
    """
    alt = html.escape(caption)
    if not inline:
        return f"<img src='figures/{html.escape(path.name)}' alt='{alt}'>"
    try:
        payload = base64.b64encode(path.read_bytes()).decode("ascii")
    except OSError as exc:
        LOG.warning("could not inline figure %s: %s", path, exc)
        return (
            f"<p class='caption'>[figure <code>{html.escape(path.name)}</code> could not be "
            f"embedded: {html.escape(str(exc))}]</p>"
        )
    mime = "image/svg+xml" if path.suffix.lower() == ".svg" else "image/png"
    return f"<img src='data:{mime};base64,{payload}' alt='{alt}'>"


def _html_document(
    tables: Mapping[str, pd.DataFrame],
    figures: Mapping[str, Path],
    meta: Mapping[str, Any],
    *,
    config_yaml: str | None,
    max_rows: int,
    single_document: bool = False,
) -> str:
    parts: list[str] = [
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width, initial-scale=1'>",
        f"<title>insilico-derm report: {html.escape(str(meta.get('run_name', 'run')))}</title>",
        f"<style>{_HTML_STYLE}</style></head><body>",
        f"<h1>insilico-derm report: {html.escape(str(meta.get('run_name', 'run')))}</h1>",
        f"<p class='caption'>Generated {html.escape(str(meta.get('generated_at')))} by "
        f"insilico-derm v{__version__}, seed {meta.get('seed')}, engine "
        f"<code>{html.escape(str(meta.get('engine')))}</code>.</p>",
        f"<div class='warning'><strong>Disclaimer.</strong> "
        f"{_inline_markdown_to_html(DISCLAIMER)}</div>",
    ]
    if meta.get("engine") == "mock":
        parts.append(
            "<div class='caution'><strong>Mock engine.</strong> Scores come from a "
            "descriptor-based surrogate and carry no physical meaning.</div>"
        )
    legend = _provenance_legend(tables)
    if legend:
        parts.append("<h2>How to read the provenance tags</h2><ul>")
        for line in legend:
            parts.append(f"<li>{_inline_markdown_to_html(line.lstrip('- '))}</li>")
        parts.append("</ul>")
    if figures:
        parts.append("<h2>Figures</h2>")
        for name, path in figures.items():
            caption = FIGURE_CAPTIONS.get(name, name.replace("_", " "))
            parts.append(f"<h3>{html.escape(name.replace('_', ' ').title())}</h3>")
            parts.append(_figure_tag(path, caption, inline=single_document))
            parts.append(f"<p class='caption'>{html.escape(caption)}</p>")

    parts.append("<h2>Tables</h2>")
    for key, heading, caveat in TABLE_SECTIONS:
        frame = tables.get(key)
        if not isinstance(frame, pd.DataFrame) or frame.empty:
            continue
        parts.append(f"<h3>{html.escape(heading)}</h3>")
        parts.append(
            f"<p class='caption'><code>tables/{key}.csv</code> &mdash; {len(frame)} rows</p>"
        )
        parts.append(frame.head(max_rows).to_html(index=False, escape=True, na_rep=""))
        if caveat and caveat in CAVEATS:
            parts.append(
                f"<div class='warning'>{_inline_markdown_to_html(CAVEATS[caveat])}</div>"
            )
    parts.append("<h2>Caveats and required confirmatory testing</h2><ul>")
    for key, text in CAVEATS.items():
        parts.append(
            f"<li><strong>{html.escape(key)}</strong>: "
            f"{_inline_markdown_to_html(text)}</li>"
        )
    parts.append("</ul>")
    if config_yaml:
        parts.append("<h2>Resolved configuration</h2>")
        parts.append(f"<pre>{html.escape(config_yaml)}</pre>")
    parts.append("</body></html>")
    return "\n".join(parts)


def write_report(
    tables: Mapping[str, pd.DataFrame],
    out_dir: str | Path,
    *,
    meta: Mapping[str, Any] | None = None,
    formats: Sequence[str] = ("markdown", "html", "csv", "json"),
    figures: bool = True,
    figure_format: str = "png",
    dpi: int = 200,
    parquet: bool = False,
    config_yaml: str | None = None,
    max_markdown_rows: int = 60,
    figure_context: Mapping[str, Any] | None = None,
    single_document: bool = True,
) -> ReportBundle:
    """Write the complete report bundle and return the paths it created."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = dict(meta or {})
    meta.setdefault("generated_at", datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"))
    meta.setdefault("run_name", out_dir.name)

    bundle = ReportBundle(out_dir=out_dir)
    table_formats = [f for f in formats if f in ("csv", "json")] or ["csv"]
    bundle.tables = write_tables(
        tables, out_dir / "tables", formats=table_formats, parquet=parquet
    )
    if figures:
        context = dict(figure_context or {})
        for key, frame in tables.items():
            context.setdefault(key, frame)
        bundle.figures = render_figures(
            context, out_dir / "figures", fmt=figure_format, dpi=dpi
        )
    if "markdown" in formats:
        bundle.markdown = out_dir / "report.md"
        bundle.markdown.write_text(
            _markdown_document(tables, bundle.figures, meta, config_yaml=config_yaml,
                               max_rows=max_markdown_rows),
            encoding="utf-8",
        )
    if "html" in formats:
        bundle.html = out_dir / "report.html"
        bundle.html.write_text(
            _html_document(tables, bundle.figures, meta, config_yaml=config_yaml,
                           max_rows=max_markdown_rows, single_document=False),
            encoding="utf-8",
        )
        if single_document:
            # One file that carries every figure with it. The linked version stays beside it,
            # because it is the one to open while iterating on a run; this one is the one to
            # send.
            bundle.single_document = out_dir / "report_standalone.html"
            bundle.single_document.write_text(
                _html_document(tables, bundle.figures, meta, config_yaml=config_yaml,
                               max_rows=max_markdown_rows, single_document=True),
                encoding="utf-8",
            )
    if config_yaml:
        (out_dir / "resolved_config.yaml").write_text(config_yaml, encoding="utf-8")

    manifest = {
        "insilico_derm_version": __version__,
        "meta": {k: (str(v) if isinstance(v, Path) else v) for k, v in meta.items()},
        "tables": {k: [str(p) for p in v] for k, v in bundle.tables.items()},
        "figures": {k: str(v) for k, v in bundle.figures.items()},
        "disclaimer": DISCLAIMER,
        "caveats": CAVEATS,
    }
    bundle.manifest = out_dir / "manifest.json"
    bundle.manifest.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    LOG.info("report bundle written to %s", out_dir)
    return bundle
