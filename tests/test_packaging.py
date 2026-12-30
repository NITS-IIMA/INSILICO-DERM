"""Packaging contracts.

A user who runs ``pip install insilico-derm`` has no repository checkout. Everything the package
needs to run must therefore be inside the wheel, and the bundled copies must not drift away from
the ones in ``configs/``. Both failures are silent and only show up for people installing from
PyPI, which is exactly who cannot easily debug them.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest

from insilico_derm.config import load_config, load_yaml
from insilico_derm.resources import BUNDLED_CONFIGS, bundled_config_path, resolve_config


@pytest.mark.parametrize("name", BUNDLED_CONFIGS)
def test_bundled_config_matches_the_repository_copy(name: str, repo_root: Path) -> None:
    """The copy in the wheel and the copy in configs/ must be byte-identical.

    If they diverge, repository users and pip users silently get different science.
    """
    repo_copy = repo_root / "configs" / name
    assert repo_copy.exists(), f"configs/{name} is missing from the repository"
    assert bundled_config_path(name).read_bytes() == repo_copy.read_bytes(), (
        f"configs/{name} and the bundled copy have drifted apart. Copy the repository version "
        f"into src/insilico_derm/resources/ so installed users get the same file."
    )


def test_every_config_the_defaults_reference_is_bundled() -> None:
    """A default path pointing at a file that is not in the wheel breaks a pip install."""
    cfg = load_config()
    for path in (cfg.skin_pharma.targets_config, cfg.safety.alerts_config):
        assert Path(path).name in BUNDLED_CONFIGS, (
            f"{path} is referenced by the defaults but is not shipped inside the package"
        )


def test_configs_resolve_without_a_checkout() -> None:
    """The real failure mode: running from a directory that has no configs/ at all."""
    original = Path.cwd()
    with tempfile.TemporaryDirectory() as empty:
        os.chdir(empty)
        try:
            assert not Path("configs").exists()
            cfg = load_config("configs/default.yaml")
            assert cfg.docking.engine == "mock"

            panel = load_yaml(cfg.skin_pharma.targets_config)
            assert len(panel["targets"]) == 18

            alerts = load_yaml(cfg.safety.alerts_config)
            assert alerts["phototoxicity"]["chromophore_alerts"]
        finally:
            os.chdir(original)


def test_a_file_on_disk_is_never_shadowed_by_the_bundled_copy(tmp_path: Path) -> None:
    """A user's own edited config must win over the one inside the package."""
    local = tmp_path / "default.yaml"
    local.write_text("run:\n  name: mine\n", encoding="utf-8")
    assert resolve_config(local) == local
    assert load_config(local).run.name == "mine"


def test_unknown_config_raises_an_actionable_error() -> None:
    with pytest.raises(FileNotFoundError, match="Bundled files"):
        resolve_config("configs/does-not-exist.yaml")


def test_vina_config_selects_the_real_engine() -> None:
    """The whole point of the second config: it must not quietly stay on the mock engine."""
    cfg = load_config(bundled_config_path("vina.yaml"))
    assert cfg.docking.engine == "vina"
    assert cfg.docking.exhaustiveness >= 8
    assert cfg.run.out_dir != load_config(bundled_config_path("default.yaml")).run.out_dir


def test_default_config_keeps_the_mock_engine() -> None:
    """CI and the test suite must never require a binary."""
    assert load_config(bundled_config_path("default.yaml")).docking.engine == "mock"
