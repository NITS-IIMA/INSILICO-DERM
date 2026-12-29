"""Dependency discovery and bootstrapping, so a fresh machine can reach a working install.

``insilico-derm doctor`` reports what is present and what is missing, and for every gap gives the
exact command that closes it. ``insilico-derm install-deps`` runs the parts that can honestly be
automated.

What can and cannot be automated, plainly:

* **Open Babel** - fully automatic. ``pip install openbabel-wheel`` installs prebuilt binaries
  including the ``obabel`` command line tool, with no compiler and no conda.
* **Meeko** - fully automatic via pip. Meeko converts RDKit molecules straight to PDBQT, which
  removes Open Babel from the ligand path entirely; Open Babel remains useful for receptors and
  for formats Meeko does not read.
* **AutoDock Vina** - automatic on Linux and macOS x86-64, by downloading the official statically
  linked release binary published by the Scripps CCSB. It is *not* pip-installable: the ``vina``
  package on PyPI is a source distribution that needs Boost headers and a C++ toolchain. On
  Windows and on Apple Silicon the official static binary is not published for that platform, so
  conda-forge is the supported route and the doctor says so.
* **GNINA** - not automated. It is a large CUDA-capable binary distributed per-release; the
  doctor points at the project's own instructions rather than guessing.

**Licensing.** AutoDock Vina is Apache-2.0, Open Babel is GPL-2.0, Meeko is LGPL-2.1, RDKit is
BSD-3-Clause, GNINA is Apache-2.0. All are free and redistributable, but this package *downloads*
them at the user's request rather than vendoring them, so each stays under its own licence and
nothing is relicensed by being bundled. No commercial docking suite (Glide, GOLD, MOE, ICM) is
installed or wrapped: those require a paid licence that forbids this kind of redistribution.
"""

from __future__ import annotations

import logging
import os
import platform
import shutil
import stat
import subprocess
import sys
import urllib.error
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path

import pandas as pd

LOGGER = logging.getLogger(__name__)

#: Pinned so a run is reproducible. Bump deliberately, not automatically.
VINA_VERSION = "1.2.7"
VINA_RELEASE_URL = (
    "https://github.com/ccsb-scripps/AutoDock-Vina/releases/download/"
    "v{version}/vina_{version}_{platform}"
)

#: Platform tags for which the CCSB publishes a ready-to-run static binary.
VINA_PLATFORM_TAGS = {
    ("Linux", "x86_64"): "linux_x86_64",
    ("Darwin", "x86_64"): "mac_x86_64",
}

def _default_bin_dir() -> Path:
    """Where downloaded binaries live. Overridable, so a shared install can point elsewhere."""
    override = os.environ.get("INSILICO_DERM_BIN", "").strip()
    return Path(override) if override else Path.home() / ".insilico-derm" / "bin"


DEFAULT_BIN_DIR = _default_bin_dir()


@dataclass(slots=True)
class Dependency:
    """One checked dependency and how to obtain it."""

    name: str
    kind: str  # python | binary
    required: bool
    purpose: str
    found: bool
    version: str = ""
    location: str = ""
    install_hint: str = ""
    auto_installable: bool = False

    @property
    def status(self) -> str:
        if self.found:
            return "OK"
        return "MISSING" if self.required else "OPTIONAL-MISSING"

    def as_dict(self) -> dict[str, object]:
        return {
            "dependency": self.name,
            "kind": self.kind,
            "required": self.required,
            "status": self.status,
            "version": self.version,
            "location": self.location,
            "purpose": self.purpose,
            "auto_installable": self.auto_installable,
            "install_hint": self.install_hint if not self.found else "",
        }


def _binary_version(path: str, args: Sequence[str] = ("--version",)) -> str:
    try:
        out = subprocess.run(
            [path, *args], capture_output=True, text=True, timeout=20, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    text = (out.stdout or out.stderr or "").strip().splitlines()
    return text[0].strip() if text else ""


def _module_version(module: str) -> str:
    try:
        from importlib.metadata import PackageNotFoundError, version
    except ImportError:  # pragma: no cover - importlib.metadata is stdlib from 3.8
        return ""
    try:
        return version(module)
    except PackageNotFoundError:
        return ""


def _python_dep(
    name: str, module: str, *, required: bool, purpose: str, pip_name: str | None = None
) -> Dependency:
    spec = None
    try:
        spec = find_spec(module)
    except (ImportError, ValueError):
        spec = None
    pip_name = pip_name or name
    return Dependency(
        name=name,
        kind="python",
        required=required,
        purpose=purpose,
        found=spec is not None,
        version=_module_version(pip_name) if spec is not None else "",
        location=(spec.origin or "") if spec is not None else "",
        install_hint=f"pip install {pip_name}",
        auto_installable=True,
    )


def vina_platform_tag() -> str | None:
    """The CCSB release tag for this machine, or None when no static binary is published."""
    machine = platform.machine()
    if machine in ("amd64", "AMD64"):
        machine = "x86_64"
    return VINA_PLATFORM_TAGS.get((platform.system(), machine))


def _vina_hint() -> tuple[str, bool]:
    tag = vina_platform_tag()
    if tag:
        return ("insilico-derm install-deps  (downloads the official static binary)", True)
    if platform.system() == "Darwin":
        return (
            "conda install -c conda-forge vina   "
            "(no static arm64 release is published; conda-forge builds one)",
            False,
        )
    if platform.system() == "Windows":
        return (
            "conda install -c conda-forge vina   "
            "(or install the Windows build from the AutoDock Vina releases page)",
            False,
        )
    return ("conda install -c conda-forge vina", False)


def check_dependencies() -> list[Dependency]:
    """Inspect every dependency the pipeline can use and report its state."""
    deps: list[Dependency] = [
        _python_dep("rdkit", "rdkit", required=True, purpose="cheminformatics core", pip_name="rdkit"),
        _python_dep("numpy", "numpy", required=True, purpose="numerics"),
        _python_dep("pandas", "pandas", required=True, purpose="tables"),
        _python_dep("scipy", "scipy", required=True, purpose="statistical tests"),
        _python_dep("statsmodels", "statsmodels", required=False, purpose="multiple-testing correction, post-hoc tests"),
        _python_dep("scikit-learn", "sklearn", required=False, purpose="ML rescoring", pip_name="scikit-learn"),
        _python_dep("matplotlib", "matplotlib", required=False, purpose="figures"),
        _python_dep("meeko", "meeko", required=False, purpose="RDKit to PDBQT ligand preparation (no Open Babel needed)"),
        _python_dep("openbabel-wheel", "openbabel", required=False, purpose="Open Babel Python bindings and the obabel binary", pip_name="openbabel-wheel"),
    ]

    vina_hint, vina_auto = _vina_hint()
    binaries = [
        ("vina", True, "physics-based docking engine", vina_hint, vina_auto),
        (
            "obabel",
            False,
            "format conversion for receptors and non-RDKit inputs",
            "pip install openbabel-wheel   (ships the obabel binary; no compiler needed)",
            True,
        ),
        (
            "smina",
            False,
            "Vina fork with custom scoring functions",
            "conda install -c conda-forge smina",
            False,
        ),
        (
            "gnina",
            False,
            "CNN-rescoring docking engine",
            "see https://github.com/gnina/gnina - a large per-release binary, installed manually",
            False,
        ),
    ]
    for name, required, purpose, hint, auto in binaries:
        path = shutil.which(name) or _which_in_bin_dir(name)
        deps.append(
            Dependency(
                name=name,
                kind="binary",
                required=required,
                purpose=purpose,
                found=path is not None,
                version=_binary_version(path) if path else "",
                location=path or "",
                install_hint=hint,
                auto_installable=auto,
            )
        )
    return deps


def _which_in_bin_dir(name: str) -> str | None:
    candidate = DEFAULT_BIN_DIR / name
    if candidate.exists() and os.access(candidate, os.X_OK):
        return str(candidate)
    return None


def dependency_frame(deps: Sequence[Dependency]) -> pd.DataFrame:
    """Tabulate a dependency check."""
    return pd.DataFrame([d.as_dict() for d in deps])


def install_vina(bin_dir: str | Path = DEFAULT_BIN_DIR, *, version: str = VINA_VERSION,
                 overwrite: bool = False, timeout: float = 300.0) -> Path:
    """Download the official statically linked AutoDock Vina binary for this platform.

    Raises :class:`RuntimeError` on a platform for which no static release exists, rather than
    downloading a binary that cannot run.
    """
    tag = vina_platform_tag()
    if tag is None:
        hint, _ = _vina_hint()
        raise RuntimeError(
            f"no official static AutoDock Vina binary is published for "
            f"{platform.system()}/{platform.machine()}. Install it with: {hint}"
        )

    bin_dir = Path(bin_dir)
    bin_dir.mkdir(parents=True, exist_ok=True)
    target = bin_dir / "vina"
    if target.exists() and not overwrite:
        LOGGER.info("vina already present at %s", target)
        return target

    url = VINA_RELEASE_URL.format(version=version, platform=tag)
    LOGGER.info("downloading AutoDock Vina %s from %s", version, url)
    request = urllib.request.Request(url, headers={"User-Agent": f"insilico-derm/{version}"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = response.read()
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"could not download AutoDock Vina from {url}: {exc}. "
            f"Install it manually, or with: conda install -c conda-forge vina"
        ) from exc

    if len(payload) < 500_000:
        raise RuntimeError(
            f"downloaded file from {url} is only {len(payload)} bytes - that is not the Vina "
            f"binary. Check the URL and the pinned version."
        )
    target.write_bytes(payload)
    target.chmod(target.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    reported = _binary_version(str(target))
    if "Vina" not in reported:
        raise RuntimeError(
            f"the downloaded binary at {target} did not report a Vina version "
            f"(got {reported!r}); it may be corrupt or built for another platform."
        )
    LOGGER.info("installed %s at %s", reported, target)
    return target


def install_python_extras(packages: Sequence[str] = ("openbabel-wheel", "meeko", "gemmi"),
                          *, timeout: float = 900.0) -> list[str]:
    """pip-install the docking helper packages into the running interpreter's environment."""
    installed: list[str] = []
    for package in packages:
        LOGGER.info("pip install %s", package)
        result = subprocess.run(
            [sys.executable, "-m", "pip", "install", "--quiet", package],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        if result.returncode == 0:
            installed.append(package)
        else:
            tail = (result.stderr or result.stdout or "").strip().splitlines()[-3:]
            LOGGER.warning("pip install %s failed: %s", package, " | ".join(tail))
    return installed


def path_export_hint(bin_dir: str | Path = DEFAULT_BIN_DIR) -> str:
    """The line a user adds to their shell profile so the installed binaries are on PATH."""
    return f'export PATH="{Path(bin_dir)}:$PATH"'
