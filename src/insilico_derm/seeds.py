"""Deterministic seeding helpers shared by every stage of the pipeline."""

from __future__ import annotations

import os
import random

import numpy as np


def set_global_seed(seed: int) -> None:
    """Seed every RNG the pipeline touches, so a run is byte-reproducible."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))


def rng(seed: int) -> np.random.Generator:
    """Return an independent, explicitly seeded generator."""
    return np.random.default_rng(seed)


def derive_seed(base_seed: int, *parts: str) -> int:
    """Derive a stable child seed from a base seed and string parts (no hash randomness)."""
    acc = base_seed & 0xFFFFFFFF
    for part in parts:
        for ch in part:
            acc = (acc * 1_000_003 + ord(ch)) & 0xFFFFFFFF
    return acc
