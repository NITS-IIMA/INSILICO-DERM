"""The three-stage funnel: confirmation, the claim gate, the matrix and the calibration summary.

The funnel does not compute anything the stages did not already compute. What it adds is the
account of *how far* each row got and *what that permits*: a confirmation level on its own axis
(:mod:`.confirmation`), a claim-promotion gate whose rules are named in the table
(:mod:`.gate`), a matrix of which stage reached which species (:mod:`.matrix`), and one table
showing which models in the run ever met measured data (:mod:`.calibration`).

:mod:`.orchestrator` is the thin part: export a run's species for a tool that cannot be called
from here, import what it returned, and write the funnel tables beside the run's own.
"""

from insilico_derm.funnel.calibration import (
    CALIBRATION_SOURCES,
    MINIMUM_PAIRED,
    calibrated_subjects,
    calibration_summary,
    calibration_warnings,
)
from insilico_derm.funnel.confirmation import (
    CONFIRMATION_LEGEND,
    CONFIRMATION_LEVELS,
    Confirmation,
    ConfirmationLevel,
    at_least,
    classify_confirmation,
    confirmation_frame,
    confirmation_warnings,
    join_confirmation,
    strongest,
)
from insilico_derm.funnel.gate import (
    DEFAULT_MINIMUM_CONFIRMATION,
    GATE_RULES,
    NON_RECEPTOR_CLASSES,
    ClaimDecision,
    claim_gate_frame,
    evaluate_claims,
    gate_rule_frame,
    gate_warnings,
)
from insilico_derm.funnel.matrix import (
    CELL_STATES,
    FUNNEL_STAGES,
    funnel_matrix,
    funnel_summary,
    matrix_warnings,
    provenance_matrix,
)
from insilico_derm.funnel.orchestrator import (
    EXPORT_TARGETS,
    FUNNEL_TABLES,
    FunnelError,
    annotate_master_summary,
    build_funnel,
    export_species,
    import_results,
    read_tables,
    write_tables,
)

__all__ = [
    "CALIBRATION_SOURCES",
    "CELL_STATES",
    "CONFIRMATION_LEGEND",
    "CONFIRMATION_LEVELS",
    "DEFAULT_MINIMUM_CONFIRMATION",
    "EXPORT_TARGETS",
    "FUNNEL_STAGES",
    "FUNNEL_TABLES",
    "GATE_RULES",
    "MINIMUM_PAIRED",
    "NON_RECEPTOR_CLASSES",
    "ClaimDecision",
    "Confirmation",
    "ConfirmationLevel",
    "FunnelError",
    "annotate_master_summary",
    "at_least",
    "build_funnel",
    "calibrated_subjects",
    "calibration_summary",
    "calibration_warnings",
    "claim_gate_frame",
    "classify_confirmation",
    "confirmation_frame",
    "confirmation_warnings",
    "evaluate_claims",
    "export_species",
    "funnel_matrix",
    "funnel_summary",
    "gate_rule_frame",
    "gate_warnings",
    "import_results",
    "join_confirmation",
    "matrix_warnings",
    "provenance_matrix",
    "read_tables",
    "strongest",
    "write_tables",
]
