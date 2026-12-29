"""Tests for structure retrieval and dependency bootstrapping.

Every test here runs offline. Network calls are replaced with fixtures, because CI must not
depend on the RCSB PDB or on GitHub releases being reachable, and because hammering a free
public service from a test suite is not acceptable behaviour.
"""

from __future__ import annotations

import platform
from pathlib import Path

import pytest

from insilico_derm.chem import fetch as fetch_mod
from insilico_derm.chem.fetch import (
    FetchRecord,
    StructureFetchError,
    download_structure,
    entry_metadata,
    fetch_frame,
    fetch_target_structure,
    looks_like_pdb_id,
    primary_cocrystal_ligand,
)
from insilico_derm.chem.receptor import prepare_receptor
from insilico_derm.deps import (
    Dependency,
    check_dependencies,
    dependency_frame,
    install_vina,
    path_export_hint,
    vina_platform_tag,
)

# A minimal but genuine-shaped PDB entry: two residues, a bound ligand of eight heavy atoms,
# one water and one zinc. Enough to exercise cleaning, ligand detection and the centroid.
MINI_PDB = """\
HEADER    TEST STRUCTURE
EXPDTA    X-RAY DIFFRACTION
REMARK   2 RESOLUTION.    1.80 ANGSTROMS.
ATOM      1  N   ALA A   1      10.000  10.000  10.000  1.00 20.00           N
ATOM      2  CA  ALA A   1      11.000  10.000  10.000  1.00 20.00           C
ATOM      3  C   ALA A   1      12.000  10.000  10.000  1.00 20.00           C
ATOM      4  O   ALA A   1      13.000  10.000  10.000  1.00 20.00           O
ATOM      5  N   GLY A   2      11.000  12.000  10.000  1.00 20.00           N
ATOM      6  CA  GLY A   2      12.000  12.000  10.000  1.00 20.00           C
ATOM      7  C   GLY A   2      13.000  12.000  10.000  1.00 20.00           C
ATOM      8  O   GLY A   2      14.000  12.000  10.000  1.00 20.00           O
HETATM    9  C1  LIG A 100       0.000   0.000   0.000  1.00 25.00           C
HETATM   10  C2  LIG A 100       2.000   0.000   0.000  1.00 25.00           C
HETATM   11  C3  LIG A 100       0.000   2.000   0.000  1.00 25.00           C
HETATM   12  C4  LIG A 100       0.000   0.000   2.000  1.00 25.00           C
HETATM   13  N1  LIG A 100       2.000   2.000   0.000  1.00 25.00           N
HETATM   14  O1  LIG A 100       2.000   0.000   2.000  1.00 25.00           O
HETATM   15  O2  LIG A 100       0.000   2.000   2.000  1.00 25.00           O
HETATM   16  C5  LIG A 100       2.000   2.000   2.000  1.00 25.00           C
HETATM   17 ZN    ZN A 200       5.000   5.000   5.000  1.00 15.00          ZN
HETATM   18  O   HOH A 300      20.000  20.000  20.000  1.00 45.00           O
END
"""


@pytest.fixture
def mini_structure(tmp_path: Path) -> Path:
    path = tmp_path / "TEST.pdb"
    path.write_text(MINI_PDB, encoding="utf-8")
    return path


# --------------------------------------------------------------------------- identifiers


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("2AZ5", True),
        ("966C", True),
        ("1p9m", True),
        ("O94832", False),  # UniProt accession, not a PDB entry
        ("", False),
        (None, False),
        ("2AZ", False),
        ("ABCD", False),  # a PDB id always starts with a digit
    ],
)
def test_looks_like_pdb_id(value, expected) -> None:
    assert looks_like_pdb_id(value) is expected


# --------------------------------------------------------------------------- downloading


def test_download_prefers_pdb_then_falls_back_to_cif(tmp_path, monkeypatch) -> None:
    """Entries too large for the legacy PDB format only exist as mmCIF, so the fallback matters."""
    calls: list[str] = []

    def fake_get(url: str, *, timeout: float = 60.0) -> bytes:
        calls.append(url)
        if url.endswith(".pdb"):
            import urllib.error

            raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)  # type: ignore[arg-type]
        return b"data_TEST\n#\n"

    monkeypatch.setattr(fetch_mod, "_http_get", fake_get)
    path, fmt, cached = download_structure("9XXX", tmp_path)
    assert fmt == "cif"
    assert cached is False
    assert path.read_bytes().startswith(b"data_TEST")
    assert len(calls) == 2


def test_download_uses_the_cache_on_a_second_call(tmp_path, monkeypatch) -> None:
    calls: list[str] = []

    def fake_get(url: str, *, timeout: float = 60.0) -> bytes:
        calls.append(url)
        return MINI_PDB.encode()

    monkeypatch.setattr(fetch_mod, "_http_get", fake_get)
    first = download_structure("2AZ5", tmp_path)
    second = download_structure("2AZ5", tmp_path)
    assert first[0] == second[0]
    assert first[2] is False and second[2] is True
    assert len(calls) == 1, "a cached entry must not be downloaded again"


def test_download_raises_when_no_format_exists(tmp_path, monkeypatch) -> None:
    import urllib.error

    def fake_get(url: str, *, timeout: float = 60.0) -> bytes:
        raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)  # type: ignore[arg-type]

    monkeypatch.setattr(fetch_mod, "_http_get", fake_get)
    with pytest.raises(StructureFetchError, match="no structure file available"):
        download_structure("0ZZZ", tmp_path)


def test_metadata_failure_is_swallowed(monkeypatch) -> None:
    """Metadata is a nice-to-have; losing it must not stop a structure being prepared."""
    import urllib.error

    def fake_get(url: str, *, timeout: float = 30.0) -> bytes:
        raise urllib.error.URLError("offline")

    monkeypatch.setattr(fetch_mod, "_http_get", fake_get)
    assert entry_metadata("2AZ5") == {}


def test_metadata_is_parsed(monkeypatch) -> None:
    payload = (
        b'{"exptl": [{"type": "X-RAY DIFFRACTION"}],'
        b' "rcsb_entry_info": {"resolution_combined": [2.1]},'
        b' "refine": [{"ls_rfactor_rfree": 0.24}],'
        b' "struct": {"title": "Test entry"}}'
    )
    monkeypatch.setattr(fetch_mod, "_http_get", lambda url, timeout=30.0: payload)
    meta = entry_metadata("2AZ5")
    assert meta["method"] == "X-RAY DIFFRACTION"
    assert meta["resolution_a"] == pytest.approx(2.1)
    assert meta["r_free"] == pytest.approx(0.24)


# --------------------------------------------------------------------------- ligand detection


def test_cocrystal_ligand_is_found_and_centred(mini_structure) -> None:
    receptor = prepare_receptor(mini_structure, name="TEST", keep_heteroatoms=["ZN"])
    name, centroid = primary_cocrystal_ligand(receptor)
    assert name == "LIG"
    assert centroid == pytest.approx((1.0, 1.0, 1.0))


def test_cofactors_and_buffer_are_not_mistaken_for_the_ligand(mini_structure) -> None:
    """A zinc is machinery, not the ligand whose pocket we want; a water is neither."""
    receptor = prepare_receptor(mini_structure, name="TEST", keep_heteroatoms=["ZN"])
    name, _ = primary_cocrystal_ligand(receptor)
    assert name not in ("ZN", "HOH")


# --------------------------------------------------------------------------- per-target fetch


def test_homology_targets_are_skipped_not_invented(tmp_path) -> None:
    record = fetch_target_structure(
        "NOX4", "O94832", raw_dir=tmp_path, prepared_dir=tmp_path,
        requires_homology_model=True,
    )
    assert record.status == "skipped"
    assert "homology model" in record.reason
    assert record.prepared_path is None
    assert record.as_dict()["provenance"] == "NOT_RETRIEVED"


def test_non_pdb_identifier_is_skipped_without_a_request(tmp_path, monkeypatch) -> None:
    def explode(*args, **kwargs):  # pragma: no cover - must never run
        raise AssertionError("no request may be made for a non-PDB identifier")

    monkeypatch.setattr(fetch_mod, "_http_get", explode)
    record = fetch_target_structure("NOX4", "O94832", raw_dir=tmp_path, prepared_dir=tmp_path)
    assert record.status == "skipped"


def test_fetch_prepares_writes_and_reports(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(fetch_mod, "_http_get", lambda url, timeout=60.0: MINI_PDB.encode())
    record = fetch_target_structure(
        "TEST_TARGET", "2AZ5",
        raw_dir=tmp_path / "raw", prepared_dir=tmp_path / "prepared",
        keep_heteroatoms=["ZN"], with_metadata=False,
    )
    assert record.ok
    assert record.prepared_path is not None and record.prepared_path.exists()
    assert record.cocrystal_ligand == "LIG"
    assert record.ligand_centroid == pytest.approx((1.0, 1.0, 1.0))
    assert "ZN" in record.retained_heteroatoms

    row = record.as_dict()
    assert row["provenance"] == "RCSB_PDB"
    assert row["ligand_center_x"] == pytest.approx(1.0)


def test_a_failed_download_is_a_record_not_an_exception(tmp_path, monkeypatch) -> None:
    """One unreachable entry must not abort a whole panel fetch."""
    import urllib.error

    def fake_get(url: str, *, timeout: float = 60.0) -> bytes:
        raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)  # type: ignore[arg-type]

    monkeypatch.setattr(fetch_mod, "_http_get", fake_get)
    record = fetch_target_structure("T", "0ZZZ", raw_dir=tmp_path, prepared_dir=tmp_path)
    assert record.status == "failed"
    assert not record.ok


def test_fetch_frame_tabulates_records() -> None:
    frame = fetch_frame(
        [
            FetchRecord(target_id="A", pdb_id="2AZ5", status="fetched"),
            FetchRecord(target_id="B", pdb_id=None, status="skipped", reason="no structure"),
        ]
    )
    assert len(frame) == 2
    assert set(frame["status"]) == {"fetched", "skipped"}
    assert frame.loc[frame["target_id"] == "B", "provenance"].item() == "NOT_RETRIEVED"


def test_panel_fetch_keeps_catalytic_metals(tmp_path, monkeypatch) -> None:
    """A zinc metalloproteinase docked without its zinc gives meaningless geometry."""
    monkeypatch.setattr(fetch_mod, "_http_get", lambda url, timeout=60.0: MINI_PDB.encode())
    monkeypatch.setattr(fetch_mod.time, "sleep", lambda _s: None)

    class _Target:
        id = "MMP_LIKE"
        pdb_id = "1CIZ"
        site_residues = ("HIS218", "ZN", "GLU219")
        requires_homology_model = False

    class _Panel:
        def __iter__(self):
            return iter([_Target()])

        def select(self, ids=None):
            return [_Target()]

    records = fetch_mod.fetch_panel_structures(
        _Panel(), raw_dir=tmp_path / "raw", prepared_dir=tmp_path / "prep", with_metadata=False
    )
    assert len(records) == 1
    assert "ZN" in records[0].retained_heteroatoms


# --------------------------------------------------------------------------- dependencies


def test_dependency_check_covers_engines_and_python_stack() -> None:
    deps = check_dependencies()
    names = {d.name for d in deps}
    assert {"rdkit", "vina", "obabel", "gnina", "meeko"} <= names
    rdkit = next(d for d in deps if d.name == "rdkit")
    assert rdkit.found and rdkit.required
    gnina = next(d for d in deps if d.name == "gnina")
    assert not gnina.required, "an optional engine must never be reported as required"


def test_every_missing_dependency_carries_an_install_hint() -> None:
    for dep in check_dependencies():
        if not dep.found:
            assert dep.install_hint, f"{dep.name} is missing but offers no way to install it"


def test_dependency_frame_hides_hints_for_what_is_installed() -> None:
    frame = dependency_frame(
        [
            Dependency("x", "python", True, "p", found=True, install_hint="pip install x"),
            Dependency("y", "binary", False, "p", found=False, install_hint="get y"),
        ]
    )
    assert frame.loc[frame["dependency"] == "x", "install_hint"].item() == ""
    assert frame.loc[frame["dependency"] == "y", "install_hint"].item() == "get y"


def test_vina_platform_tag_matches_this_machine() -> None:
    tag = vina_platform_tag()
    if platform.system() == "Linux" and platform.machine() in ("x86_64", "amd64", "AMD64"):
        assert tag == "linux_x86_64"
    else:
        assert tag is None or tag.startswith(("linux", "mac"))


def test_install_vina_refuses_an_unsupported_platform(tmp_path, monkeypatch) -> None:
    """Better an explicit error naming conda-forge than a binary that cannot run."""
    monkeypatch.setattr("insilico_derm.deps.vina_platform_tag", lambda: None)
    with pytest.raises(RuntimeError, match=r"conda|no official static"):
        install_vina(tmp_path)


def test_install_vina_rejects_a_truncated_download(tmp_path, monkeypatch) -> None:
    """A proxy error page is a few hundred bytes; it must not be chmod +x and called Vina."""
    monkeypatch.setattr("insilico_derm.deps.vina_platform_tag", lambda: "linux_x86_64")

    class _Response:
        def read(self) -> bytes:
            return b"<html>403 Forbidden</html>"

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: _Response())
    with pytest.raises(RuntimeError, match="not the Vina binary"):
        install_vina(tmp_path)
    assert not (tmp_path / "vina").exists()


def test_path_export_hint_names_the_bin_dir(tmp_path) -> None:
    assert str(tmp_path) in path_export_hint(tmp_path)


# --------------------------------------------------------------------------- CLI


def test_cli_doctor_lists_every_dependency() -> None:
    from typer.testing import CliRunner

    from insilico_derm.cli import app

    result = CliRunner().invoke(app, ["doctor"])
    assert result.exit_code == 0
    for name in ("rdkit", "vina", "obabel", "gnina"):
        assert name in result.stdout


def test_cli_fetch_receptors_writes_provenance(tmp_path, monkeypatch) -> None:
    """The command must run offline-safe and record a row per target, skips included."""
    from typer.testing import CliRunner

    from insilico_derm.cli import app

    monkeypatch.setattr(fetch_mod, "_http_get", lambda url, timeout=60.0: MINI_PDB.encode())
    monkeypatch.setattr(fetch_mod.time, "sleep", lambda _s: None)

    out = tmp_path / "receptors"
    result = CliRunner().invoke(
        app, ["fetch-receptors", "--out", str(out), "--targets", "TNF_ALPHA,NOX4"]
    )
    assert result.exit_code == 0, result.stdout
    provenance = out / "structure_provenance.csv"
    assert provenance.exists()
    text = provenance.read_text(encoding="utf-8")
    assert "TNF_ALPHA" in text
    assert "NOX4" in text and "homology model" in text
    assert (out / "TNF_ALPHA.pdb").exists()
    assert not (out / "NOX4.pdb").exists(), "a skipped target must not get a fabricated file"
