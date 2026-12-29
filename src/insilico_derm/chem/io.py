"""Ligand input/output, standardisation and protonation at a chosen pH.

Supported inputs: CSV/TSV with a SMILES column, ``.smi``, ``.sdf``/``.mol``, or an
in-memory list of SMILES. PubChem/ZINC retrieval is provided as an explicit, opt-in
network helper so that CI and offline runs never touch the network.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem.MolStandardize import rdMolStandardize

from insilico_derm.logging_utils import get_logger

RDLogger.DisableLog("rdApp.*")
LOG = get_logger(__name__)

SMILES_COLUMNS = ("smiles", "canonical_smiles", "structure", "smi")
NAME_COLUMNS = ("name", "ingredient", "compound", "ligand", "id", "title")


@dataclass(slots=True)
class Ligand:
    """A single prepared ligand plus its provenance and free-form metadata."""

    name: str
    smiles: str
    mol: Chem.Mol
    source: str = "input"
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def inchikey(self) -> str:
        return Chem.MolToInchiKey(self.mol)

    @property
    def heavy_atoms(self) -> int:
        return self.mol.GetNumHeavyAtoms()

    @property
    def formal_charge(self) -> int:
        return Chem.GetFormalCharge(self.mol)

    def with_3d(self, seed: int = 0xF00D) -> Chem.Mol:
        """Return a 3D-embedded, MMFF-minimised copy (used for export to docking engines)."""
        mol = Chem.AddHs(Chem.Mol(self.mol))
        params = AllChem.ETKDGv3()
        params.randomSeed = seed
        if AllChem.EmbedMolecule(mol, params) != 0:
            params.useRandomCoords = True
            if AllChem.EmbedMolecule(mol, params) != 0:
                raise RuntimeError(f"3D embedding failed for ligand {self.name!r}")
        try:
            AllChem.MMFFOptimizeMolecule(mol, maxIters=500)
        except Exception:  # pragma: no cover - MMFF typing failure on exotic atoms
            LOG.debug("MMFF optimisation unavailable for %s; using ETKDG geometry", self.name)
        mol.SetProp("_Name", self.name)
        return mol


@dataclass(slots=True)
class LigandSet:
    """An ordered, name-unique collection of ligands."""

    ligands: list[Ligand] = field(default_factory=list)

    def __iter__(self) -> Iterator[Ligand]:
        return iter(self.ligands)

    def __len__(self) -> int:
        return len(self.ligands)

    def __getitem__(self, key: int | str) -> Ligand:
        if isinstance(key, int):
            return self.ligands[key]
        for lig in self.ligands:
            if lig.name == key:
                return lig
        raise KeyError(key)

    @property
    def names(self) -> list[str]:
        return [lig.name for lig in self.ligands]

    def add(self, ligand: Ligand) -> None:
        if any(existing.name == ligand.name for existing in self.ligands):
            raise ValueError(f"duplicate ligand name {ligand.name!r}")
        self.ligands.append(ligand)

    def filter(self, keep: Iterable[str]) -> LigandSet:
        keep_set = set(keep)
        return LigandSet([lig for lig in self.ligands if lig.name in keep_set])


def _neutralize(mol: Chem.Mol) -> Chem.Mol:
    """Neutralise trivially chargeable groups so protonation is applied deterministically."""
    pattern = Chem.MolFromSmarts(
        "[+1!h0!$([*]~[-1,-2,-3,-4]),-1!$([*]~[+1,+2,+3,+4])]"
    )
    at_matches = mol.GetSubstructMatches(pattern)
    if not at_matches:
        return mol
    rw = Chem.RWMol(mol)
    for (idx,) in at_matches:
        atom = rw.GetAtomWithIdx(idx)
        charge = atom.GetFormalCharge()
        hcount = atom.GetTotalNumHs()
        atom.SetFormalCharge(0)
        atom.SetNumExplicitHs(max(0, hcount - charge))
        atom.UpdatePropertyCache(strict=False)
    Chem.SanitizeMol(rw)
    return rw.GetMol()


def _apply_ph(mol: Chem.Mol, ph: float) -> Chem.Mol:
    """Assign a dominant microspecies with simple, documented pKa rules.

    This is a transparent rule set rather than a full pKa predictor: carboxylic acids and
    sulfonic/phosphonic acids deprotonate above their typical pKa, aliphatic amines and
    amidines protonate below theirs. Install a dedicated predictor (e.g. ``dimorphite-dl``)
    and pass the resulting SMILES in if you need microspecies ensembles.
    """
    rules: list[tuple[str, float, int]] = [
        ("[CX3](=O)[OX2H1]", 4.2, -1),  # carboxylic acid
        ("[SX4](=O)(=O)[OX2H1]", 1.0, -1),  # sulfonic acid
        ("[PX4](=O)([OX2H1])", 2.1, -1),  # phosphonic / phosphate
        ("[NX3;H2,H1;!$(NC=[O,S,N]);!$(Nc);!$(N[SX4])]", 9.5, +1),  # aliphatic amine
        ("[NX3][CX3]=[NX2]", 11.5, +1),  # amidine / guanidine
    ]
    rw = Chem.RWMol(mol)
    changed = False
    for smarts, pka, delta in rules:
        patt = Chem.MolFromSmarts(smarts)
        if patt is None:
            continue
        for match in rw.GetSubstructMatches(patt):
            if delta < 0 and ph <= pka:
                continue
            if delta > 0 and ph >= pka:
                continue
            idx = match[-1] if delta < 0 else match[0]
            atom = rw.GetAtomWithIdx(idx)
            if delta < 0 and atom.GetTotalNumHs() == 0:
                continue
            atom.SetFormalCharge(atom.GetFormalCharge() + delta)
            atom.SetNumExplicitHs(max(0, atom.GetTotalNumHs() + delta))
            atom.SetNoImplicit(True)
            changed = True
    if not changed:
        return mol
    out = rw.GetMol()
    try:
        Chem.SanitizeMol(out)
    except Exception:  # pragma: no cover - keep the neutral form if a rule breaks valence
        LOG.debug("pH adjustment rejected by sanitisation; keeping neutral species")
        return mol
    return out


def standardize_mol(
    mol: Chem.Mol,
    ph: float = 7.4,
    add_polar_hydrogens: bool = True,
    canonicalize_tautomer: bool = False,
) -> Chem.Mol:
    """Clean up, de-salt, neutralise, optionally canonicalise tautomer, protonate at ``ph``.

    ``canonicalize_tautomer`` is off by default on purpose. RDKit's canonical tautomer is
    excellent for deduplication, but it rewrites chemotypes that matter for cosmetic
    screening: 2,3-enediols such as ascorbic acid and its derivatives are converted to the
    1,2-diketone tautomer, which then fires Schiff-base and diketone structural alerts that
    the supplied ingredient does not actually carry. Formulators supply the tautomer they
    mean, so the input form is respected unless canonicalisation is asked for explicitly.
    """
    mol = rdMolStandardize.Cleanup(mol)
    mol = rdMolStandardize.FragmentParent(mol)
    mol = _neutralize(mol)
    if canonicalize_tautomer:
        enumerator = rdMolStandardize.TautomerEnumerator()
        mol = enumerator.Canonicalize(mol)
    mol = _apply_ph(mol, ph)
    if add_polar_hydrogens:
        # Explicit polar hydrogens are what docking engines and H-bond detection need.
        mol = Chem.AddHs(mol, onlyOnAtoms=[
            a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() in ("N", "O", "S")
        ])
    Chem.SanitizeMol(mol)
    return mol


def _rows_from_table(path: Path) -> list[dict[str, str]]:
    delimiter = "\t" if path.suffix.lower() in (".tsv", ".tab") else ","
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh, delimiter=delimiter))


def _pick(row: dict[str, str], candidates: tuple[str, ...]) -> str | None:
    lowered = {k.lower().strip(): k for k in row}
    for cand in candidates:
        if cand in lowered:
            return lowered[cand]
    return None


def load_ligands(
    source: str | Path | Iterable[str],
    *,
    ph: float = 7.4,
    standardize: bool = True,
    add_polar_hydrogens: bool = True,
    canonicalize_tautomer: bool = False,
) -> LigandSet:
    """Load ligands from CSV/TSV/SMI/SDF or an iterable of SMILES strings."""
    out = LigandSet()
    records: list[tuple[str, str, dict[str, Any], Chem.Mol | None]] = []

    if isinstance(source, (str, Path)) and Path(source).exists():
        path = Path(source)
        suffix = path.suffix.lower()
        if suffix in (".csv", ".tsv", ".tab"):
            rows = _rows_from_table(path)
            if not rows:
                raise ValueError(f"{path} contains no rows")
            smi_col = _pick(rows[0], SMILES_COLUMNS)
            if smi_col is None:
                raise ValueError(f"{path} has no SMILES column (looked for {SMILES_COLUMNS})")
            name_col = _pick(rows[0], NAME_COLUMNS)
            for i, row in enumerate(rows):
                smiles = (row.get(smi_col) or "").strip()
                if not smiles:
                    continue
                name = (row.get(name_col) or "").strip() if name_col else ""
                meta = {k: v for k, v in row.items() if k not in {smi_col, name_col}}
                records.append((name or f"LIG{i + 1:03d}", smiles, meta, None))
        elif suffix in (".smi", ".smiles", ".txt"):
            for i, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split()
                smiles = parts[0]
                name = parts[1] if len(parts) > 1 else f"LIG{i + 1:03d}"
                records.append((name, smiles, {}, None))
        elif suffix in (".sdf", ".mol"):
            supplier = Chem.SDMolSupplier(str(path), removeHs=False)
            for i, mol in enumerate(supplier):
                if mol is None:
                    LOG.warning("skipping unparseable record %d in %s", i, path)
                    continue
                name = mol.GetProp("_Name") if mol.HasProp("_Name") else f"LIG{i + 1:03d}"
                meta = {k: mol.GetProp(k) for k in mol.GetPropNames()}
                records.append((name or f"LIG{i + 1:03d}", Chem.MolToSmiles(mol), meta, mol))
        elif suffix == ".json":
            payload = json.loads(path.read_text(encoding="utf-8"))
            for i, item in enumerate(payload):
                records.append(
                    (str(item.get("name", f"LIG{i + 1:03d}")), str(item["smiles"]), dict(item), None)
                )
        else:
            raise ValueError(f"unsupported ligand file type: {path.suffix}")
    else:
        if isinstance(source, str):
            iterable: list[str] = [source]
        elif isinstance(source, Path):
            raise FileNotFoundError(f"ligand file not found: {source}")
        else:
            iterable = [str(s) for s in source]
        for i, smiles in enumerate(iterable):
            records.append((f"LIG{i + 1:03d}", str(smiles), {}, None))

    seen: dict[str, int] = {}
    for name, smiles, meta, premade in records:
        mol = premade if premade is not None else Chem.MolFromSmiles(smiles)
        if mol is None:
            LOG.warning("invalid SMILES for %s: %s (skipped)", name, smiles)
            continue
        if standardize:
            mol = standardize_mol(
                mol, ph=ph, add_polar_hydrogens=add_polar_hydrogens,
                canonicalize_tautomer=canonicalize_tautomer,
            )
        seen[name] = seen.get(name, 0) + 1
        unique = name if seen[name] == 1 else f"{name}_{seen[name]}"
        mol.SetProp("_Name", unique)
        out.add(
            Ligand(
                name=unique,
                smiles=Chem.MolToSmiles(mol),
                mol=mol,
                source=str(source) if isinstance(source, (str, Path)) else "inline",
                metadata=meta,
            )
        )
    if not out.ligands:
        raise ValueError("no valid ligands were loaded")
    LOG.info("loaded %d ligand(s) at pH %.2f", len(out), ph)
    return out


def write_sdf(ligands: Iterable[Ligand], path: str | Path, *, embed_3d: bool = True,
              seed: int = 0xF00D) -> Path:
    """Write ligands to SDF, optionally embedding 3D coordinates."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = Chem.SDWriter(str(path))
    try:
        for lig in ligands:
            mol = lig.with_3d(seed=seed) if embed_3d else lig.mol
            for key, value in lig.metadata.items():
                mol.SetProp(str(key), str(value))
            writer.write(mol)
    finally:
        writer.close()
    return path


def fetch_pubchem_smiles(cids: Iterable[int | str], timeout: float = 20.0) -> dict[str, str]:  # pragma: no cover - network
    """Opt-in PubChem PUG-REST lookup. Respect PubChem's usage policy (<=5 req/s).

    Not used anywhere in the default pipeline or in the test suite: the package never
    touches the network unless you call this helper yourself.
    """
    import urllib.request

    out: dict[str, str] = {}
    for cid in cids:
        url = (
            "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/"
            f"{cid}/property/CanonicalSMILES/TXT"
        )
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            out[str(cid)] = resp.read().decode("utf-8").strip()
    return out
