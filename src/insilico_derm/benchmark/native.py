"""Recover the native co-crystallised ligand from a deposited structure.

Redocking is the standard acceptance test for a docking setup: take the ligand the
crystallographer saw, dock it back into its own receptor, and measure how far the top-ranked
pose lands from the experimental one. Under 2 A is the usual bar.

v0.1.0 could not run that test honestly. Receptor preparation strips heteroatoms, so by the
time the pipeline looked for a reference pose there was none, and the check silently produced
nothing. The fix is to go back to the *deposited* file, which still has the ligand, and to
recover it as a chemically correct molecule rather than a bag of atoms.

A PDB record carries coordinates and element symbols but no bond orders. Docking a molecule
reconstructed by distance alone would misassign aromaticity and formal charges, so the
geometry is paired with a reference definition from the RCSB Chemical Component Dictionary
and :func:`AssignBondOrdersFromTemplate` transfers the correct bonding onto the crystal
coordinates. When no definition can be obtained the target is skipped with a stated reason;
nothing is guessed.
"""

from __future__ import annotations

import urllib.error
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

from insilico_derm.logging_utils import get_logger

LOG = get_logger(__name__)

RCSB_LIGAND_SDF = "https://files.rcsb.org/ligands/download/{code}_ideal.sdf"
USER_AGENT = "insilico-derm/0.2 (benchmark ligand retrieval)"

#: Residues that are solvent, cryoprotectant or buffer rather than a ligand worth redocking.
NON_LIGAND_RESIDUES: frozenset[str] = frozenset(
    {
        "HOH", "WAT", "DOD", "SO4", "PO4", "GOL", "EDO", "PEG", "MPD", "ACT", "FMT", "CL",
        "NA", "K", "MG", "CA", "ZN", "CU", "MN", "FE", "NI", "CD", "IOD", "BR", "TRS",
        "DMS", "IMD", "NO3", "AZI", "CO3", "ACY", "BME", "MES", "EPE", "PG4", "1PE",
    }
)


@dataclass(slots=True)
class NativeLigand:
    """A co-crystallised ligand recovered from a deposited structure."""

    code: str
    chain: str
    resseq: int
    pdb_id: str
    coords: np.ndarray
    elements: tuple[str, ...]
    mol: Chem.Mol | None
    template_source: str
    n_heavy_atoms: int

    @property
    def centroid(self) -> tuple[float, float, float]:
        c = self.coords.mean(axis=0)
        return float(c[0]), float(c[1]), float(c[2])

    @property
    def usable(self) -> bool:
        """True when a chemically correct molecule was recovered, i.e. redocking is possible."""
        return self.mol is not None

    def as_dict(self) -> dict[str, Any]:
        cx, cy, cz = self.centroid
        return {
            "pdb_id": self.pdb_id,
            "ligand_code": self.code,
            "chain": self.chain,
            "resseq": self.resseq,
            "n_heavy_atoms": self.n_heavy_atoms,
            "centroid_x": round(cx, 3),
            "centroid_y": round(cy, 3),
            "centroid_z": round(cz, 3),
            "template_source": self.template_source,
            "redockable": self.usable,
        }


def _http_get(url: str, *, timeout: float = 60.0) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload: bytes = response.read()
    return payload


def fetch_component_template(
    code: str,
    *,
    cache_dir: Path | None = None,
    timeout: float = 60.0,
) -> Chem.Mol | None:
    """Fetch the idealised definition of a chemical component from the RCSB.

    The Chemical Component Dictionary is public-domain (CC0). Results are cached on disk, so
    a repeated benchmark run touches the network once per ligand code.
    """
    code = code.strip().upper()
    if not code:
        return None
    cached: Path | None = None
    if cache_dir is not None:
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        cached = cache_dir / f"{code}_ideal.sdf"
        if cached.exists():
            mol = Chem.MolFromMolFile(str(cached), removeHs=False)
            if mol is not None:
                return mol
    try:
        payload = _http_get(RCSB_LIGAND_SDF.format(code=code), timeout=timeout)
    except (urllib.error.URLError, OSError) as exc:
        LOG.info("no component definition for %s: %s", code, exc)
        return None
    if cached is not None:
        cached.write_bytes(payload)
    mol = Chem.MolFromMolBlock(payload.decode("utf-8", errors="replace"), removeHs=False)
    if mol is None:
        LOG.info("component definition for %s could not be parsed", code)
    return mol


def extract_ligand_instances(
    structure_path: str | Path,
    code: str,
    *,
    chain: str | None = None,
) -> list[tuple[str, int, np.ndarray, tuple[str, ...]]]:
    """Every copy of ``code`` in a deposited structure, as (chain, resseq, coords, elements)."""
    import gemmi

    structure = gemmi.read_structure(str(structure_path))
    structure.setup_entities()
    wanted = code.strip().upper()
    out: list[tuple[str, int, np.ndarray, tuple[str, ...]]] = []
    for model_chain in structure[0]:
        if chain is not None and model_chain.name != chain:
            continue
        for residue in model_chain:
            if residue.name.strip().upper() != wanted:
                continue
            atoms = [a for a in residue if a.element.name != "H"]
            if not atoms:
                continue
            coords = np.asarray([a.pos.tolist() for a in atoms], dtype=float)
            elements = tuple(a.element.name for a in atoms)
            out.append(
                (model_chain.name, int(residue.seqid.num or 0), coords, elements)
            )
    return out


def _mol_from_instance(
    coords: np.ndarray,
    elements: Sequence[str],
    template: Chem.Mol | None,
) -> tuple[Chem.Mol | None, str]:
    """Build an RDKit molecule at the crystal coordinates, bonded like ``template``."""
    if template is None:
        return None, "no component definition available"
    heavy_template = Chem.RemoveHs(Chem.Mol(template))
    if heavy_template.GetNumAtoms() != len(elements):
        return None, (
            f"the deposited copy has {len(elements)} heavy atoms but the component "
            f"definition has {heavy_template.GetNumAtoms()} (alternate conformation or "
            f"partial occupancy)"
        )
    # Build a bare molecule holding the crystal geometry, then transfer bond orders.
    builder = Chem.RWMol()
    for symbol in elements:
        builder.AddAtom(Chem.Atom(symbol.capitalize()))
    conformer = Chem.Conformer(len(elements))
    for index, (x, y, z) in enumerate(coords):
        conformer.SetAtomPosition(index, (float(x), float(y), float(z)))
    raw = builder.GetMol()
    raw.AddConformer(conformer, assignId=True)
    Chem.SanitizeMol(raw, Chem.SanitizeFlags.SANITIZE_NONE)
    try:
        Chem.rdDetermineBonds.DetermineConnectivity(raw)
    except (AttributeError, ValueError, RuntimeError) as exc:
        return None, f"connectivity could not be determined from coordinates: {exc}"
    try:
        assigned = AllChem.AssignBondOrdersFromTemplate(heavy_template, raw)
    except (ValueError, RuntimeError) as exc:
        return None, f"bond orders could not be transferred from the template: {exc}"
    try:
        Chem.SanitizeMol(assigned)
    except (Chem.AtomValenceException, Chem.KekulizeException, ValueError) as exc:
        return None, f"the reconstructed ligand does not sanitise: {exc}"
    return assigned, "rcsb_chemical_component_dictionary"


def recover_native_ligand(
    structure_path: str | Path,
    code: str,
    pdb_id: str,
    *,
    chain: str | None = None,
    cache_dir: Path | None = None,
    template: Chem.Mol | None = None,
) -> tuple[NativeLigand | None, str]:
    """Recover one copy of the native ligand, ready for redocking.

    Returns the ligand and an empty reason, or ``None`` and the reason it was skipped.
    """
    code = code.strip().upper()
    if not code:
        return None, "the entry records no co-crystallised ligand"
    if code in NON_LIGAND_RESIDUES:
        return None, f"{code} is solvent, buffer or an ion, not a ligand worth redocking"
    instances = extract_ligand_instances(structure_path, code, chain=chain)
    if not instances:
        return None, f"no copy of {code} was found in {Path(structure_path).name}"

    if template is None:
        template = fetch_component_template(code, cache_dir=cache_dir)
    chain_name, resseq, coords, elements = max(instances, key=lambda item: len(item[3]))
    if len(elements) < 6:
        return None, (
            f"{code} has only {len(elements)} heavy atoms; too small for a meaningful "
            f"redocking criterion"
        )
    mol, source = _mol_from_instance(coords, elements, template)
    native = NativeLigand(
        code=code, chain=chain_name, resseq=resseq, pdb_id=pdb_id, coords=coords,
        elements=elements, mol=mol, template_source=source, n_heavy_atoms=len(elements),
    )
    if mol is None:
        return native, source
    return native, ""
