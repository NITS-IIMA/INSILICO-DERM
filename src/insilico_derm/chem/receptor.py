"""Receptor acquisition, cleaning and QC.

A dependency-light PDB/mmCIF reader is used deliberately: Biopython is optional, and the
operations we need (water/heteroatom stripping, altloc resolution, chain selection,
co-crystal ligand extraction, polar-hydrogen bookkeeping) are well defined on raw records.
"""

from __future__ import annotations

import gzip
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import Any

from insilico_derm.logging_utils import get_logger

LOG = get_logger(__name__)

# Residue names that are solvent/cryoprotectant rather than biologically meaningful.
JUNK_HETATMS = frozenset(
    {
        "HOH", "DOD", "WAT", "SO4", "PO4", "GOL", "EDO", "PEG", "MPD", "DMS", "ACT",
        "ACY", "TRS", "MES", "EPE", "FMT", "CL", "NA", "K", "BR", "IOD", "NO3", "CIT",
        "IMD", "BME", "PG4", "1PE", "P6G", "SIN", "TLA", "AZI",
    }
)
# Metals and cofactors commonly required for catalytic competence.
STRUCTURAL_COFACTORS = frozenset(
    {"ZN", "MG", "MN", "FE", "FE2", "CU", "CU1", "CA", "CO", "NI", "HEM", "NAP", "NAD",
     "FAD", "FMN", "SAM", "PLP", "MO", "MOS", "CUA"}
)
POLAR_ELEMENTS = frozenset({"N", "O", "S"})

_AA3 = frozenset(
    ["ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE", "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL", "MSE", "SEC", "PYL", "HID", "HIE", "HIP", "CYX", "ASH", "GLH"]
)


@dataclass(slots=True)
class Atom:
    """One parsed structural atom."""

    serial: int
    name: str
    altloc: str
    resname: str
    chain: str
    resseq: int
    icode: str
    x: float
    y: float
    z: float
    occupancy: float
    bfactor: float
    element: str
    is_hetatm: bool

    @property
    def residue_key(self) -> tuple[str, int, str, str]:
        return (self.chain, self.resseq, self.icode, self.resname)

    @property
    def residue_label(self) -> str:
        return f"{self.resname}{self.resseq}{self.chain}".strip()

    @property
    def is_polar(self) -> bool:
        return self.element in POLAR_ELEMENTS

    def to_pdb_line(self) -> str:
        record = "HETATM" if self.is_hetatm else "ATOM  "
        name = self.name if len(self.name) >= 4 else f" {self.name:<3s}"
        return (
            f"{record}{self.serial:>5d} {name:<4s}{self.altloc:1s}{self.resname:>3s} "
            f"{self.chain:1s}{self.resseq:>4d}{self.icode:1s}   "
            f"{self.x:>8.3f}{self.y:>8.3f}{self.z:>8.3f}"
            f"{self.occupancy:>6.2f}{self.bfactor:>6.2f}          {self.element:>2s}"
        )


@dataclass(slots=True)
class ReceptorQC:
    """Structure quality-control summary written to the dataset QC table."""

    pdb_id: str | None
    method: str | None
    resolution_a: float | None
    r_free: float | None
    n_chains: int
    n_residues: int
    n_atoms: int
    n_waters_removed: int
    n_heteroatoms_removed: int
    retained_heteroatoms: list[str]
    missing_residue_count: int
    missing_residue_ranges: list[str]
    altloc_resolved: bool
    polar_hydrogens_present: bool
    hydrogens_present: bool
    warnings: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "pdb_id": self.pdb_id,
            "method": self.method,
            "resolution_a": self.resolution_a,
            "r_free": self.r_free,
            "n_chains": self.n_chains,
            "n_residues": self.n_residues,
            "n_atoms": self.n_atoms,
            "n_waters_removed": self.n_waters_removed,
            "n_heteroatoms_removed": self.n_heteroatoms_removed,
            "retained_heteroatoms": ";".join(self.retained_heteroatoms) or "none",
            "missing_residue_count": self.missing_residue_count,
            "missing_residue_ranges": ";".join(self.missing_residue_ranges) or "none",
            "altloc_resolved": self.altloc_resolved,
            "hydrogens_present": self.hydrogens_present,
            "polar_hydrogens_present": self.polar_hydrogens_present,
            "qc_warnings": ";".join(self.warnings) or "none",
        }


@dataclass(slots=True)
class Receptor:
    """A cleaned receptor: protein atoms, retained cofactors and extracted co-crystal ligands."""

    name: str
    atoms: list[Atom]
    cocrystal_ligands: dict[str, list[Atom]]
    qc: ReceptorQC
    path: Path | None = None

    @property
    def coordinates(self) -> list[tuple[float, float, float]]:
        return [(a.x, a.y, a.z) for a in self.atoms]

    def residue_labels(self) -> list[str]:
        seen: list[str] = []
        known: set[tuple[str, int, str, str]] = set()
        for atom in self.atoms:
            if atom.residue_key not in known:
                known.add(atom.residue_key)
                seen.append(atom.residue_label)
        return seen

    def write_pdb(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = [f"REMARK   1 PREPARED BY insilico-derm FOR {self.name}"]
        lines += [atom.to_pdb_line() for atom in self.atoms]
        lines.append("END")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path


def _open_text(path: Path) -> str:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
            return fh.read()
    return path.read_text(encoding="utf-8", errors="replace")


def _parse_pdb(text: str) -> tuple[list[Atom], dict[str, Any], list[str]]:
    atoms: list[Atom] = []
    header: dict[str, Any] = {
        "pdb_id": None, "method": None, "resolution_a": None, "r_free": None
    }
    missing: list[str] = []
    for line in text.splitlines():
        rec = line[:6]
        if rec in ("ATOM  ", "HETATM"):
            try:
                element = (line[76:78].strip() or line[12:16].strip()[:1]).upper()
                atoms.append(
                    Atom(
                        serial=int(line[6:11]),
                        name=line[12:16].strip(),
                        altloc=line[16].strip(),
                        resname=line[17:20].strip().upper(),
                        chain=(line[21].strip() or "A"),
                        resseq=int(line[22:26]),
                        icode=line[26].strip(),
                        x=float(line[30:38]),
                        y=float(line[38:46]),
                        z=float(line[46:54]),
                        occupancy=float(line[54:60] or 1.0),
                        bfactor=float(line[60:66] or 0.0),
                        element=element,
                        is_hetatm=(rec == "HETATM"),
                    )
                )
            except (ValueError, IndexError):
                continue
        elif line.startswith("HEADER"):
            header["pdb_id"] = line[62:66].strip() or None
        elif line.startswith("EXPDTA"):
            header["method"] = line[10:].strip() or None
        elif "RESOLUTION." in line:
            match = re.search(r"RESOLUTION\.\s*([0-9.]+)", line)
            if match:
                try:
                    header["resolution_a"] = float(match.group(1))
                except ValueError:
                    pass
        elif "FREE R VALUE" in line and ":" in line:
            match = re.search(r"([0-9]*\.[0-9]+)", line.split(":")[-1])
            if match and header["r_free"] is None:
                header["r_free"] = float(match.group(1))
        elif line.startswith("REMARK 465") and len(line) > 20:
            payload = line[15:].strip()
            if payload and payload[:3] in _AA3:
                missing.append(payload)
    return atoms, header, missing


def _parse_cif(text: str) -> tuple[list[Atom], dict[str, Any], list[str]]:
    """Minimal mmCIF atom_site loop reader (sufficient for RCSB-format files)."""
    atoms: list[Atom] = []
    header: dict[str, Any] = {
        "pdb_id": None, "method": None, "resolution_a": None, "r_free": None
    }
    lines = text.splitlines()
    columns: list[str] = []
    in_loop = False
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("_entry.id"):
            header["pdb_id"] = stripped.split()[-1].strip("'\"")
        elif stripped.startswith("_exptl.method"):
            header["method"] = stripped.split(maxsplit=1)[-1].strip("'\"") or None
        elif stripped.startswith("_refine.ls_d_res_high"):
            try:
                header["resolution_a"] = float(stripped.split()[-1])
            except ValueError:
                pass
        elif stripped.startswith("_refine.ls_R_factor_R_free"):
            try:
                header["r_free"] = float(stripped.split()[-1])
            except ValueError:
                pass
        elif stripped.startswith("_atom_site."):
            columns.append(stripped.split(".", 1)[1])
            in_loop = True
        elif in_loop:
            if stripped.startswith("#") or not stripped:
                in_loop = False
                continue
            parts = stripped.split()
            if len(parts) < len(columns):
                continue
            row = dict(zip(columns, parts))
            try:
                atoms.append(
                    Atom(
                        serial=int(row.get("id", "0")),
                        name=row.get("label_atom_id", "").strip('"'),
                        altloc="" if row.get("label_alt_id", ".") == "." else row["label_alt_id"],
                        resname=row.get("label_comp_id", "").upper(),
                        chain=row.get("auth_asym_id", row.get("label_asym_id", "A")),
                        resseq=int(float(row.get("auth_seq_id", row.get("label_seq_id", "0")))),
                        icode="" if row.get("pdbx_PDB_ins_code", "?") in ("?", ".") else row["pdbx_PDB_ins_code"],
                        x=float(row["Cartn_x"]),
                        y=float(row["Cartn_y"]),
                        z=float(row["Cartn_z"]),
                        occupancy=float(row.get("occupancy", 1.0)),
                        bfactor=float(row.get("B_iso_or_equiv", 0.0)),
                        element=row.get("type_symbol", "C").upper(),
                        is_hetatm=row.get("group_PDB", "ATOM") == "HETATM",
                    )
                )
            except (KeyError, ValueError):
                continue
    return atoms, header, []


def _missing_ranges(atoms: Sequence[Atom]) -> tuple[int, list[str]]:
    """Detect residue-numbering gaps per chain (a proxy for unmodelled loops)."""
    per_chain: dict[str, list[int]] = {}
    for atom in atoms:
        if atom.is_hetatm or atom.resname not in _AA3:
            continue
        per_chain.setdefault(atom.chain, []).append(atom.resseq)
    total = 0
    ranges: list[str] = []
    for chain, numbers in per_chain.items():
        ordered = sorted(set(numbers))
        for prev, nxt in pairwise(ordered):
            if nxt - prev > 1:
                gap = nxt - prev - 1
                total += gap
                ranges.append(f"{chain}:{prev + 1}-{nxt - 1}({gap})")
    return total, ranges


def prepare_receptor(
    path: str | Path,
    *,
    name: str | None = None,
    remove_waters: bool = True,
    keep_structural_waters: bool = False,
    keep_heteroatoms: Iterable[str] = (),
    remove_altloc: bool = True,
    chains: Iterable[str] | None = None,
    structural_water_bfactor_max: float = 30.0,
    extract_ligand_resnames: Iterable[str] | None = None,
) -> Receptor:
    """Clean a receptor structure and return it with a QC record.

    Structural waters are kept when ``keep_structural_waters`` is set and the water has a
    B-factor below ``structural_water_bfactor_max`` and full occupancy - the usual
    crystallographic proxy for an ordered, buried water.
    """
    path = Path(path)
    text = _open_text(path)
    suffix = path.suffix.lower()
    if suffix in (".cif", ".mmcif") or (suffix == ".gz" and path.stem.endswith(".cif")):
        atoms, header, missing_records = _parse_cif(text)
    else:
        atoms, header, missing_records = _parse_pdb(text)
    if not atoms:
        raise ValueError(f"no ATOM/HETATM records parsed from {path}")

    keep_het = {h.upper() for h in keep_heteroatoms}
    wanted_chains = {c.upper() for c in chains} if chains else None
    extract_names = {r.upper() for r in (extract_ligand_resnames or ())}

    kept: list[Atom] = []
    cocrystal: dict[str, list[Atom]] = {}
    waters_removed = 0
    hets_removed = 0
    retained_hets: set[str] = set()
    altloc_seen = False
    hydrogens = False
    polar_h = False

    for atom in atoms:
        if wanted_chains is not None and atom.chain.upper() not in wanted_chains:
            continue
        if atom.altloc:
            altloc_seen = True
            if remove_altloc and atom.altloc not in ("A", "1"):
                continue
        if atom.element == "H":
            hydrogens = True
        resname = atom.resname

        if resname in ("HOH", "DOD", "WAT"):
            structural = (
                keep_structural_waters
                and atom.bfactor <= structural_water_bfactor_max
                and atom.occupancy >= 0.99
            )
            if remove_waters and not structural:
                waters_removed += 1
                continue
            retained_hets.add("HOH")
            kept.append(atom)
            continue

        if atom.is_hetatm and resname not in _AA3:
            if resname in extract_names:
                cocrystal.setdefault(resname, []).append(atom)
                continue
            if resname in keep_het or (resname in STRUCTURAL_COFACTORS and resname in keep_het):
                retained_hets.add(resname)
                kept.append(atom)
                continue
            if resname in JUNK_HETATMS or resname not in keep_het:
                hets_removed += 1
                # Unrecognised HETATMs that are not requested are treated as co-crystal
                # ligands so a grid box can still be derived from them.
                if resname not in JUNK_HETATMS:
                    cocrystal.setdefault(resname, []).append(atom)
                continue
        kept.append(atom)

    for atom in kept:
        if atom.element == "H":
            # A hydrogen bonded to a polar heavy atom is detected by proximity (<1.3 A).
            for other in kept:
                if other.is_polar and abs(other.x - atom.x) < 1.3 and abs(other.y - atom.y) < 1.3:
                    polar_h = True
                    break
        if polar_h:
            break

    n_residues = len({a.residue_key for a in kept})
    gap_count, gap_ranges = _missing_ranges(kept)
    if missing_records:
        gap_count = max(gap_count, len(missing_records))

    warnings: list[str] = []
    res = header.get("resolution_a")
    if res is not None and res > 2.5:
        warnings.append(f"resolution {res:.2f} A exceeds 2.5 A - side-chain placement uncertain")
    if gap_count:
        warnings.append(f"{gap_count} unmodelled residue(s) - consider loop modelling")
    if not hydrogens:
        warnings.append("no hydrogens in input; polar H must be added by the docking engine")
    if not kept:
        raise ValueError("receptor preparation removed every atom - check chain/hetatm filters")

    qc = ReceptorQC(
        pdb_id=header.get("pdb_id") or (name or path.stem).upper()[:4],
        method=header.get("method"),
        resolution_a=res,
        r_free=header.get("r_free"),
        n_chains=len({a.chain for a in kept}),
        n_residues=n_residues,
        n_atoms=len(kept),
        n_waters_removed=waters_removed,
        n_heteroatoms_removed=hets_removed,
        retained_heteroatoms=sorted(retained_hets),
        missing_residue_count=gap_count,
        missing_residue_ranges=gap_ranges,
        altloc_resolved=bool(remove_altloc and altloc_seen),
        polar_hydrogens_present=polar_h,
        hydrogens_present=hydrogens,
        warnings=warnings,
    )
    LOG.info(
        "prepared receptor %s: %d atoms, %d residues, %d waters removed, %d het removed",
        name or path.stem, len(kept), n_residues, waters_removed, hets_removed,
    )
    return Receptor(
        name=name or path.stem,
        atoms=kept,
        cocrystal_ligands=cocrystal,
        qc=qc,
        path=path,
    )
