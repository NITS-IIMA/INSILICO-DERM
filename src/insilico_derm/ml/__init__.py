"""Optional AI/ML layer: featurisation, leakage-aware splitting and pose rescoring.

This layer is strictly separated from the physics-based docking engines. A rescore is a
statistical prediction conditioned on docking output; it never replaces the docking score
in the reports, it is reported alongside it with its own uncertainty.
"""

from insilico_derm.ml.features import FEATURE_COLUMNS, build_feature_matrix
from insilico_derm.ml.rescore import RescoreModel, RescoreReport, train_rescorer
from insilico_derm.ml.splits import SplitReport, leakage_report, random_split, scaffold_split

__all__ = [
    "FEATURE_COLUMNS",
    "RescoreModel",
    "RescoreReport",
    "SplitReport",
    "build_feature_matrix",
    "leakage_report",
    "random_split",
    "scaffold_split",
    "train_rescorer",
]
