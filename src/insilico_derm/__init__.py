"""insilico-derm: machine-learning-assisted in silico docking and dermo-cosmetic skin pharmacology."""

from __future__ import annotations

__version__ = "0.3.0"

DISCLAIMER = (
    "All outputs of insilico-derm are computational hypotheses for research and "
    "development triage only. Docking scores, marker modulation estimates and safety "
    "alerts are NOT measurements and NOT a regulatory determination. Confirm with "
    "OECD TG 439 (irritation), TG 442C/D/E (sensitisation), TG 432 (3T3 NRU "
    "phototoxicity), validated in vitro assays and human patch testing."
)

__all__ = ["DISCLAIMER", "__version__"]
