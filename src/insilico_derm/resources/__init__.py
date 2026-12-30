"""Configuration files shipped inside the installed package.

A user who runs ``pip install insilico-derm`` has no repository checkout, so the top-level
``configs/`` directory does not exist for them. Without the files bundled here, every command
would fail on a missing ``configs/default.yaml`` and the package would be unusable from PyPI.

These copies are the ones the package falls back to when a configuration path is not present on
disk. They are byte-identical to the repository's ``configs/`` directory, and
``tests/test_packaging.py`` asserts that, so the two cannot drift apart.
"""

from __future__ import annotations

from importlib import resources
from pathlib import Path

#: Configuration files that ship inside the wheel.
BUNDLED_CONFIGS = (
    "default.yaml",
    "vina.yaml",
    "skin_targets.yaml",
    "safety_alerts.yaml",
)

#: Starter data shipped inside the wheel, so a `pip install` user has something to run on.
BUNDLED_DATA = ("ingredients.csv",)


def bundled_config_path(name: str) -> Path:
    """Absolute path to a bundled configuration file.

    Raises:
        FileNotFoundError: if ``name`` is not one of the bundled files.
    """
    filename = Path(name).name
    if filename not in BUNDLED_CONFIGS + BUNDLED_DATA:
        raise FileNotFoundError(
            f"{name!r} is not bundled with the package. Bundled files: "
            f"{', '.join(BUNDLED_CONFIGS + BUNDLED_DATA)}"
        )
    with resources.as_file(resources.files(__name__).joinpath(filename)) as path:
        return Path(path)


def resolve_config(path: str | Path) -> Path:
    """Resolve a configuration path, falling back to the copy inside the package.

    A path that exists on disk always wins, so a user's own edited config is never shadowed by
    the bundled one. Only when the file is absent - the normal case after ``pip install`` - does
    the bundled copy stand in.
    """
    candidate = Path(path)
    if candidate.exists():
        return candidate
    try:
        return bundled_config_path(candidate.name)
    except FileNotFoundError:
        raise FileNotFoundError(
            f"configuration file not found: {path}. It is not on disk, and no file of that name "
            f"ships with the package. Bundled files: {', '.join(BUNDLED_CONFIGS)}"
        ) from None
