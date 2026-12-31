"""Automatic receptor structure retrieval from the RCSB Protein Data Bank.

The panel in ``configs/skin_targets.yaml`` names a PDB entry for every target that has an
experimental structure. This module turns those identifiers into prepared, validated receptor
files on disk, so a user never has to download and clean 18 structures by hand.

What it does per target:

1. Download the entry from ``files.rcsb.org``, preferring the PDB format and falling back to
   mmCIF for entries too large for the legacy PDB format (RCSB stopped issuing PDB files for
   those). Downloads are cached: an entry already on disk is not fetched again.
2. Pull the entry's experimental metadata from the RCSB data API - method, resolution, R-free -
   so the QC table carries real provenance rather than an assumption.
3. Clean it through :func:`insilico_derm.chem.receptor.prepare_receptor`, which strips
   crystallisation junk, optionally retains ordered structural waters, and keeps the metal and
   cofactor residues the target needs to be catalytically competent.
4. Identify the co-crystallised ligand - the largest non-junk, non-cofactor HETATM residue -
   and record its centroid, so ``box.mode: ligand_centroid`` has a real binding site to use.

**Network and licensing.** RCSB PDB data is in the public domain (CC0) and the download service
is free and unauthenticated, but it is a shared public resource: requests are made one at a time
with a delay between them, and the entry cache means repeat runs make no requests at all. No
personal information is sent; the User-Agent names the package only.

Targets marked ``requires_homology_model: true`` in the panel have no experimental structure for
the human protein. They are reported as skipped with the reason, never silently fabricated.
"""

from __future__ import annotations

import json
import logging
import time
import urllib.error
import urllib.request
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from .receptor import JUNK_HETATMS, STRUCTURAL_COFACTORS, Receptor, prepare_receptor

LOGGER = logging.getLogger(__name__)

RCSB_FILE_URL = "https://files.rcsb.org/download/{pdb_id}.{ext}"
RCSB_DATA_URL = "https://data.rcsb.org/rest/v1/core/entry/{pdb_id}"

#: Named so the service sees a package, never the user. Do not put personal details here.
USER_AGENT = "insilico-derm/0.1 (structure retrieval; +https://github.com/)"

#: Politeness delay between requests to a shared public service, in seconds.
REQUEST_DELAY_S = 0.34

#: A four-character PDB identifier starts with a digit; anything else is a UniProt accession or
#: a placeholder, and there is no structure to download for it.
_PDB_ID_LENGTH = 4


class StructureFetchError(RuntimeError):
    """Raised when a structure cannot be retrieved or parsed."""


def looks_like_pdb_id(value: str | None) -> bool:
    """True when ``value`` is a well-formed PDB entry identifier.

    The panel stores a UniProt accession (``O94832``) for targets awaiting a homology model, so
    this check keeps those out of the download queue instead of issuing a request that 404s.
    """
    if not value:
        return False
    text = value.strip()
    if len(text) != _PDB_ID_LENGTH:
        return False
    return text[0].isdigit() and text.isalnum()


@dataclass(slots=True)
class FetchRecord:
    """The outcome of retrieving and preparing one target's structure."""

    target_id: str
    pdb_id: str | None
    status: str  # fetched | cached | skipped | failed
    reason: str = ""
    source_path: Path | None = None
    prepared_path: Path | None = None
    format: str = ""
    method: str | None = None
    resolution_a: float | None = None
    r_free: float | None = None
    n_atoms: int = 0
    n_chains: int = 0
    cocrystal_ligand: str | None = None
    ligand_centroid: tuple[float, float, float] | None = None
    retained_heteroatoms: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.status in ("fetched", "cached")

    def as_dict(self) -> dict[str, Any]:
        centroid = self.ligand_centroid
        return {
            "target_id": self.target_id,
            "pdb_id": self.pdb_id or "",
            "status": self.status,
            "reason": self.reason,
            "format": self.format,
            "source_path": str(self.source_path) if self.source_path else "",
            "prepared_path": str(self.prepared_path) if self.prepared_path else "",
            "method": self.method or "",
            "resolution_a": self.resolution_a,
            "r_free": self.r_free,
            "n_atoms": self.n_atoms,
            "n_chains": self.n_chains,
            "cocrystal_ligand": self.cocrystal_ligand or "",
            "ligand_center_x": centroid[0] if centroid else None,
            "ligand_center_y": centroid[1] if centroid else None,
            "ligand_center_z": centroid[2] if centroid else None,
            "retained_heteroatoms": ";".join(self.retained_heteroatoms) or "none",
            "warnings": ";".join(self.warnings) or "none",
            "provenance": "RCSB_PDB" if self.ok else "NOT_RETRIEVED",
        }


def _http_get(url: str, *, timeout: float = 60.0) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload: bytes = response.read()
    return payload


def download_structure(
    pdb_id: str,
    dest_dir: str | Path,
    *,
    overwrite: bool = False,
    timeout: float = 60.0,
) -> tuple[Path, str, bool]:
    """Download one PDB entry, preferring ``.pdb`` and falling back to ``.cif``.

    Returns ``(path, format, from_cache)``. Large entries - ribosomes, big complexes - have no
    legacy PDB file at all, which is why the mmCIF fallback is not optional.
    """
    pdb_id = pdb_id.strip().upper()
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    for ext in ("pdb", "cif"):
        target = dest_dir / f"{pdb_id}.{ext}"
        if target.exists() and target.stat().st_size > 0 and not overwrite:
            return target, ext, True

    errors: list[str] = []
    for ext in ("pdb", "cif"):
        url = RCSB_FILE_URL.format(pdb_id=pdb_id, ext=ext)
        try:
            payload = _http_get(url, timeout=timeout)
        except urllib.error.HTTPError as exc:
            errors.append(f"{ext}: HTTP {exc.code}")
            continue
        except urllib.error.URLError as exc:
            raise StructureFetchError(
                f"could not reach {url}: {exc.reason}. The RCSB PDB must be reachable to "
                f"fetch structures; check network access or supply the file yourself."
            ) from exc
        if not payload.strip():
            errors.append(f"{ext}: empty response")
            continue
        target = dest_dir / f"{pdb_id}.{ext}"
        target.write_bytes(payload)
        return target, ext, False

    raise StructureFetchError(f"no structure file available for {pdb_id} ({'; '.join(errors)})")


def entry_metadata(pdb_id: str, *, timeout: float = 30.0) -> dict[str, Any]:
    """Experimental metadata for one entry, or an empty dict when the API is unreachable.

    Metadata is a nice-to-have: a failure here must not stop a structure being prepared, so the
    error is logged and swallowed rather than raised.
    """
    url = RCSB_DATA_URL.format(pdb_id=pdb_id.strip().upper())
    try:
        payload = json.loads(_http_get(url, timeout=timeout).decode("utf-8"))
    except (urllib.error.URLError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        LOGGER.debug("metadata lookup failed for %s: %s", pdb_id, exc)
        return {}

    methods = [m.get("type") for m in payload.get("exptl", []) if m.get("type")]
    info = payload.get("rcsb_entry_info", {}) or {}
    refine = payload.get("refine") or []
    r_free = None
    for block in refine:
        value = block.get("ls_rfactor_rfree")
        if value is not None:
            r_free = float(value)
            break

    resolutions = info.get("resolution_combined") or []
    return {
        "method": "; ".join(methods) or None,
        "resolution_a": float(resolutions[0]) if resolutions else None,
        "r_free": r_free,
        "title": (payload.get("struct") or {}).get("title"),
    }


def primary_cocrystal_ligand(receptor: Receptor) -> tuple[str | None, tuple[float, float, float] | None]:
    """The largest genuine co-crystal ligand and its centroid.

    Buffer components and ions are excluded by ``JUNK_HETATMS``, cofactors by
    ``STRUCTURAL_COFACTORS`` - a haem or NADPH is part of the protein's machinery, not the
    ligand whose site we want to dock into. Residues of fewer than six heavy atoms are ignored
    too, since those are almost always leftover fragments rather than a bound inhibitor.
    """
    best_name: str | None = None
    best_atoms: Sequence[Any] = ()
    for resname, atoms in receptor.cocrystal_ligands.items():
        upper = resname.upper()
        if upper in JUNK_HETATMS or upper in STRUCTURAL_COFACTORS:
            continue
        heavy = [a for a in atoms if a.element.upper() != "H"]
        if len(heavy) < 6:
            continue
        if len(heavy) > len(best_atoms):
            best_name, best_atoms = resname, heavy

    if best_name is None or not best_atoms:
        return None, None
    n = len(best_atoms)
    centroid = (
        round(sum(a.x for a in best_atoms) / n, 3),
        round(sum(a.y for a in best_atoms) / n, 3),
        round(sum(a.z for a in best_atoms) / n, 3),
    )
    return best_name, centroid


def fetch_target_structure(
    target_id: str,
    pdb_id: str | None,
    *,
    raw_dir: str | Path,
    prepared_dir: str | Path,
    keep_heteroatoms: Iterable[str] = (),
    keep_structural_waters: bool = False,
    chains: Iterable[str] | None = None,
    overwrite: bool = False,
    with_metadata: bool = True,
    requires_homology_model: bool = False,
) -> FetchRecord:
    """Fetch, clean and write one target's receptor, returning a record of what happened."""
    if requires_homology_model:
        return FetchRecord(
            target_id=target_id,
            pdb_id=pdb_id,
            status="skipped",
            reason=(
                "no experimental structure for the human protein; the panel marks this target "
                "as requiring a homology model, which must be built and supplied separately"
            ),
        )
    if not looks_like_pdb_id(pdb_id):
        return FetchRecord(
            target_id=target_id,
            pdb_id=pdb_id,
            status="skipped",
            reason=f"{pdb_id!r} is not a PDB entry identifier (likely a UniProt accession)",
        )

    assert pdb_id is not None  # narrowed by looks_like_pdb_id
    try:
        source, fmt, cached = download_structure(pdb_id, raw_dir, overwrite=overwrite)
    except StructureFetchError as exc:
        return FetchRecord(target_id=target_id, pdb_id=pdb_id, status="failed", reason=str(exc))

    meta: dict[str, Any] = {}
    if with_metadata and not cached:
        time.sleep(REQUEST_DELAY_S)
        meta = entry_metadata(pdb_id)

    try:
        receptor = prepare_receptor(
            source,
            name=target_id,
            keep_heteroatoms=keep_heteroatoms,
            keep_structural_waters=keep_structural_waters,
            chains=chains,
        )
    except (ValueError, OSError) as exc:
        return FetchRecord(
            target_id=target_id,
            pdb_id=pdb_id,
            status="failed",
            reason=f"structure parsed from {source.name} could not be prepared: {exc}",
            source_path=source,
            format=fmt,
        )

    prepared_dir = Path(prepared_dir)
    prepared_path = receptor.write_pdb(prepared_dir / f"{target_id}.pdb")
    ligand_name, centroid = primary_cocrystal_ligand(receptor)

    warnings = list(receptor.qc.warnings)
    if ligand_name is None:
        warnings.append(
            "no co-crystal ligand found: box.mode 'ligand_centroid' cannot be used for this "
            "target, so configure site_residues or auto_pocket instead"
        )
    if receptor.qc.missing_residue_count:
        warnings.append(
            f"{receptor.qc.missing_residue_count} unresolved residue(s) "
            f"({'; '.join(receptor.qc.missing_residue_ranges[:3])})"
        )

    return FetchRecord(
        target_id=target_id,
        pdb_id=pdb_id,
        status="cached" if cached else "fetched",
        source_path=source,
        prepared_path=prepared_path,
        format=fmt,
        method=meta.get("method") or receptor.qc.method,
        resolution_a=meta.get("resolution_a") or receptor.qc.resolution_a,
        r_free=meta.get("r_free") or receptor.qc.r_free,
        n_atoms=receptor.qc.n_atoms,
        n_chains=receptor.qc.n_chains,
        cocrystal_ligand=ligand_name,
        ligand_centroid=centroid,
        retained_heteroatoms=list(receptor.qc.retained_heteroatoms),
        warnings=warnings,
    )


def fetch_panel_structures(
    panel: Any,
    *,
    raw_dir: str | Path,
    prepared_dir: str | Path,
    target_ids: Iterable[str] | None = None,
    keep_structural_waters: bool = False,
    overwrite: bool = False,
    with_metadata: bool = True,
) -> list[FetchRecord]:
    """Fetch every structure the panel needs.

    Metal cofactors named in a target's ``site_residues`` are retained automatically: a zinc
    metalloproteinase docked without its catalytic zinc gives meaningless geometry.
    """
    # exclude_homology=False on purpose: a target with no experimental structure must appear in
    # the provenance table as an explicit, reasoned skip, not vanish from it silently.
    selected = panel.select(target_ids, exclude_homology=False) if target_ids else list(panel)
    records: list[FetchRecord] = []
    for target in selected:
        site_residues = [str(r).upper() for r in (getattr(target, "site_residues", None) or ())]
        # A cofactor is retained when the panel names it in site_residues OR declares it in
        # required_cofactors. The second route exists because the catalytic zinc of a
        # metalloproteinase is part of its active site whether or not someone remembered to
        # list it among the residues: MMP-3 and MMP-9 shipped without it, so preparation
        # stripped the metal that defines the site and every pose was docked into an apo
        # pocket.
        declared = [
            str(c).upper() for c in (getattr(target, "required_cofactors", None) or ())
        ]
        cofactors = sorted(
            {r for r in site_residues if r in STRUCTURAL_COFACTORS} | set(declared)
        )
        missing = [c for c in declared if c not in STRUCTURAL_COFACTORS]
        if missing:
            LOGGER.debug(
                "%s: retaining declared cofactor(s) %s that are not in the standard list",
                target.id, ", ".join(missing),
            )
        record = fetch_target_structure(
            target.id,
            getattr(target, "pdb_id", None),
            raw_dir=raw_dir,
            prepared_dir=prepared_dir,
            keep_heteroatoms=cofactors,
            keep_structural_waters=keep_structural_waters,
            overwrite=overwrite,
            with_metadata=with_metadata,
            requires_homology_model=bool(getattr(target, "requires_homology_model", False)),
        )
        if record.status == "fetched":
            time.sleep(REQUEST_DELAY_S)
        LOGGER.info(
            "%s (%s): %s%s",
            record.target_id,
            record.pdb_id or "no entry",
            record.status,
            f" - {record.reason}" if record.reason else "",
        )
        records.append(record)
    return records


def fetch_frame(records: Sequence[FetchRecord]) -> pd.DataFrame:
    """Tabulate fetch records for the report's structure-provenance section."""
    if not records:
        return pd.DataFrame(columns=["target_id", "pdb_id", "status"])
    return pd.DataFrame([r.as_dict() for r in records])
