"""The tox, applicability-domain and regulatory bridge.

Three ways in, one shape out. External QSAR predictions are normalised into a single table with
``qsar_source``, ``ad_flag`` and ``reliability`` columns (:mod:`.qsar`); Toxtree's Cramer and
Kroes decision trees are run rather than reimplemented (:mod:`.toxtree`); and a local OECD QSAR
Toolbox is queried through a thin client of our own (:mod:`.toolbox_api`).

None of the three is a dependency and none is fetched. Each has a stand-in mode so the parsing
and reporting path is exercised where the tool itself cannot run, and every row from a stand-in
says so in ``result_source``.
"""

from insilico_derm.safety_bridge.qsar import (
    AD_FLAGS,
    QSAR_SOURCES,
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
    CRAMER_CLASSES,
    CRAMER_TTC_UG_PERSON_DAY,
    TOXTREE_MODULES,
    ToxtreeResult,
    ToxtreeUnavailable,
    assess_with_toxtree,
    java_available,
    normalise_cramer_class,
    parse_toxtree_output,
    run_toxtree,
    toxtree_frame,
    toxtree_warnings,
)

__all__ = [
    "AD_FLAGS",
    "CRAMER_CLASSES",
    "CRAMER_TTC_UG_PERSON_DAY",
    "DEFAULT_ROUTES",
    "QSAR_SOURCES",
    "RELIABILITY_LEVELS",
    "TOXTREE_MODULES",
    "UNRELIABLE_LEVELS",
    "VERIFIED_ROUTES",
    "QsarImportError",
    "QsarPrediction",
    "ToolboxClient",
    "ToolboxRecord",
    "ToolboxUnavailable",
    "ToxtreeResult",
    "ToxtreeUnavailable",
    "assess_with_toxtree",
    "import_generic",
    "import_opera",
    "import_vega",
    "java_available",
    "load_qsar",
    "normalise_cramer_class",
    "normalise_vega_domain",
    "normalise_vega_reliability",
    "parse_toxtree_output",
    "qsar_frame",
    "qsar_warnings",
    "query_toolbox",
    "run_toxtree",
    "toolbox_frame",
    "toolbox_warnings",
    "toxtree_frame",
    "toxtree_warnings",
]
