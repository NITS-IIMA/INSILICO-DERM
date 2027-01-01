"""The single vocabulary of provenance tags used across every table and report section.

Every row the pipeline emits carries a tag from :data:`PROVENANCE_TAGS`. The point is that a
reader can never mistake a model output for a measurement, and that a stage which does not
apply to a given chemical species says so rather than printing a number.

The tags, and what each one promises:

``VINA_DOCKING``
    A raw AutoDock Vina (or smina/gnina) score for a pose. An empirical scoring-function
    minimum, not a free energy, and with no electrostatic or desolvation term.
``GNINA_RESCORED``
    A convolutional-network pose score or predicted affinity from gnina. A model output
    trained on observed complexes, carrying its own sign convention and units: ``CNNscore``
    is a pose confidence in [0, 1] and ``CNNaffinity`` a predicted pK, neither comparable with
    a Vina score.
``QSAR_IMPORTED``
    An endpoint prediction imported from an external QSAR tool. The tool, the model, its
    applicability-domain flag and its reliability score travel in their own columns, so the
    tag does not have to name a vendor and does not change when another tool is added.
``RESCORED_SOLVATED``
    A docking pose re-scored as a single-trajectory MM-GBSA interaction energy through the
    OpenMM implicit-solvent backend. Adds the electrostatics and desolvation that the docking
    score omits. Reported beside the docking score, never in place of it.
``PREDICTED_MODEL``
    A quantitative model output derived from other model outputs - the Hill marker surrogate,
    the ADME/T rule set, the Potts-Guy penetration estimate.
``PREDICTED_FILM_MODEL``
    An output of the surface-film layer. These describe bulk polyelectrolyte behaviour on the
    stratum corneum and are hypothesis bands, not instrument readings.
``PREDICTED_SEEPAGE_MODEL``
    An output of the multi-compartment seepage layer.
``IN_SILICO_ALERT``
    A structural alert. A screening proxy; never a regulatory determination.
``CALIBRATED_ON_MEASURED_DATA``
    A model output that has been fitted to user-supplied experimental data (ELISA, DCFDA,
    Franz cell, Corneometer, Tewameter). The only tag in this list backed by measurement.
``NOT_APPLICABLE``
    The stage does not apply to this species and deliberately emits no number. Carries a
    reason string in the accompanying ``*_reason`` column.
"""

from __future__ import annotations

from typing import Final, Literal

ProvenanceTag = Literal[
    "VINA_DOCKING",
    "GNINA_RESCORED",
    "RESCORED_SOLVATED",
    "QSAR_IMPORTED",
    "PREDICTED_MODEL",
    "PREDICTED_FILM_MODEL",
    "PREDICTED_SEEPAGE_MODEL",
    "IN_SILICO_ALERT",
    "CALIBRATED_ON_MEASURED_DATA",
    "NOT_APPLICABLE",
]

PROVENANCE_TAGS: Final[tuple[str, ...]] = (
    "VINA_DOCKING",
    "GNINA_RESCORED",
    "RESCORED_SOLVATED",
    "QSAR_IMPORTED",
    "PREDICTED_MODEL",
    "PREDICTED_FILM_MODEL",
    "PREDICTED_SEEPAGE_MODEL",
    "IN_SILICO_ALERT",
    "CALIBRATED_ON_MEASURED_DATA",
    "NOT_APPLICABLE",
)

#: Human-readable gloss for each tag, rendered in the report's provenance legend.
PROVENANCE_LEGEND: Final[dict[str, str]] = {
    "VINA_DOCKING": (
        "Raw docking score from AutoDock Vina or a compatible engine. An empirical "
        "scoring-function minimum, not a measured free energy; carries no explicit "
        "electrostatic or desolvation term."
    ),
    "GNINA_RESCORED": (
        "Convolutional-network pose score or predicted affinity from gnina, trained on "
        "observed complexes. CNNscore is a pose confidence in [0, 1]; CNNaffinity is a "
        "predicted pK, so larger is tighter. Neither shares units or sign with a Vina score."
    ),
    "QSAR_IMPORTED": (
        "Endpoint prediction imported from an external QSAR tool, with its source, model, "
        "applicability-domain flag and reliability score in their own columns. A model "
        "output, and only usable where the applicability domain covers the species."
    ),
    "RESCORED_SOLVATED": (
        "Docking pose re-scored with an implicit-solvent method, adding the electrostatics "
        "and desolvation the raw docking score omits. Still a model output."
    ),
    "PREDICTED_MODEL": (
        "Quantitative model output derived from other model outputs. Not a measurement."
    ),
    "PREDICTED_FILM_MODEL": (
        "Surface-film layer output: bulk polyelectrolyte adsorption and film behaviour on the "
        "stratum corneum, expressed as a hypothesis band rather than an instrument reading."
    ),
    "PREDICTED_SEEPAGE_MODEL": (
        "Multi-compartment permeation and clearance model output. Confirm with Franz-cell "
        "permeation, tape stripping or confocal Raman."
    ),
    "IN_SILICO_ALERT": (
        "Structural alert from a SMARTS knowledge base. An R&D screening proxy, never a "
        "regulatory clearance."
    ),
    "CALIBRATED_ON_MEASURED_DATA": (
        "Model output fitted to user-supplied experimental data. The only tag here backed by "
        "measurement, and only as good as the data supplied."
    ),
    "NOT_APPLICABLE": (
        "The stage does not apply to this chemical species. No number is reported; the reason "
        "is given in the accompanying reason column."
    ),
}

#: Tags that must never be presented as experimental values.
MODEL_ONLY_TAGS: Final[frozenset[str]] = frozenset(
    {
        "VINA_DOCKING",
        "GNINA_RESCORED",
        "QSAR_IMPORTED",
        "RESCORED_SOLVATED",
        "PREDICTED_MODEL",
        "PREDICTED_FILM_MODEL",
        "PREDICTED_SEEPAGE_MODEL",
        "IN_SILICO_ALERT",
    }
)


def validate_tag(tag: str) -> str:
    """Return ``tag`` if it is part of the vocabulary, else raise.

    Called at the boundary of every stage so a typo in a provenance string fails the run
    rather than silently producing an untagged table.
    """
    if tag not in PROVENANCE_TAGS:
        raise ValueError(
            f"unknown provenance tag {tag!r}; expected one of {', '.join(PROVENANCE_TAGS)}"
        )
    return tag


def legend_rows() -> list[dict[str, str]]:
    """The provenance legend as table rows, for the report bundle."""
    return [{"tag": tag, "meaning": PROVENANCE_LEGEND[tag]} for tag in PROVENANCE_TAGS]
