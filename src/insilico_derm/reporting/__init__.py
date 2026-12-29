"""Deterministic report bundle: tables, figures and a Markdown/HTML summary."""

from insilico_derm.reporting.figures import FIGURE_BUILDERS, render_figures
from insilico_derm.reporting.report import ReportBundle, write_report
from insilico_derm.reporting.tables import (
    CAVEATS,
    dermo_cosmetic_master_summary,
    safety_scorecard,
    write_tables,
)

__all__ = [
    "CAVEATS",
    "FIGURE_BUILDERS",
    "ReportBundle",
    "dermo_cosmetic_master_summary",
    "render_figures",
    "safety_scorecard",
    "write_report",
    "write_tables",
]
