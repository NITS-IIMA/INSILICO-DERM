"""SMARTS alert engine plus RDKit FilterCatalog (PAINS / Brenk) screening."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from rdkit import Chem
from rdkit.Chem import FilterCatalog, rdMolDescriptors

from insilico_derm.logging_utils import get_logger

LOG = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class AlertHit:
    """A single structural-alert match with the exact trigger recorded."""

    alert_id: str
    domain: str
    smarts: str
    mechanism: str
    n_matches: int
    atom_indices: tuple[tuple[int, ...], ...]
    tier: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "alert_id": self.alert_id,
            "domain": self.domain,
            "smarts": self.smarts,
            "mechanism": self.mechanism,
            "n_matches": self.n_matches,
            "tier": self.tier,
            "atom_indices": ";".join(",".join(map(str, m)) for m in self.atom_indices),
        }


class SmartsLibrary:
    """Compiled, reusable SMARTS library grouped into mechanistic domains."""

    def __init__(self, domains: dict[str, Sequence[dict[str, Any]]]) -> None:
        self._compiled: dict[str, list[tuple[dict[str, Any], Chem.Mol]]] = {}
        for domain, entries in domains.items():
            compiled: list[tuple[dict[str, Any], Chem.Mol]] = []
            for entry in entries:
                smarts = entry.get("smarts")
                if not smarts:
                    continue
                patt = Chem.MolFromSmarts(smarts)
                if patt is None:
                    LOG.warning("invalid SMARTS skipped (%s): %s", entry.get("id"), smarts)
                    continue
                compiled.append((dict(entry), patt))
            self._compiled[domain] = compiled

    @property
    def domains(self) -> list[str]:
        return list(self._compiled)

    def size(self) -> int:
        return sum(len(v) for v in self._compiled.values())

    def screen(self, mol: Chem.Mol, domains: Iterable[str] | None = None) -> list[AlertHit]:
        """Return every alert match for ``mol`` within the requested domains."""
        wanted = list(domains) if domains is not None else list(self._compiled)
        hits: list[AlertHit] = []
        for domain in wanted:
            for entry, patt in self._compiled.get(domain, []):
                if entry.get("requires_aromatic_attachment"):
                    matches = tuple(
                        m
                        for m in mol.GetSubstructMatches(patt)
                        if any(
                            nb.GetIsAromatic()
                            for idx in m
                            for nb in mol.GetAtomWithIdx(idx).GetNeighbors()
                        )
                    )
                else:
                    matches = tuple(mol.GetSubstructMatches(patt))
                if not matches:
                    continue
                hits.append(
                    AlertHit(
                        alert_id=str(entry.get("id", "UNNAMED")),
                        domain=domain,
                        smarts=str(entry["smarts"]),
                        mechanism=str(entry.get("mechanism", "")),
                        n_matches=len(matches),
                        atom_indices=matches,
                        tier=entry.get("tier"),
                    )
                )
        return hits


_CATALOGS: dict[str, FilterCatalog.FilterCatalog] = {}


def _catalog(kind: str) -> FilterCatalog.FilterCatalog:
    if kind not in _CATALOGS:
        params = FilterCatalog.FilterCatalogParams()
        mapping = {
            "pains": FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS,
            "brenk": FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK,
            "nih": FilterCatalog.FilterCatalogParams.FilterCatalogs.NIH,
        }
        params.AddCatalog(mapping[kind])
        _CATALOGS[kind] = FilterCatalog.FilterCatalog(params)
    return _CATALOGS[kind]


def pains_hits(mol: Chem.Mol, kind: str = "pains") -> list[dict[str, str]]:
    """Return PAINS/Brenk/NIH filter matches as plain dictionaries."""
    catalog = _catalog(kind)
    hits: list[dict[str, str]] = []
    for entry in catalog.GetMatches(mol):
        props = set(entry.GetPropList())
        hits.append(
            {
                "catalog": kind.upper(),
                "description": entry.GetDescription(),
                "reference": entry.GetProp("Reference") if "Reference" in props else "",
                "scope": entry.GetProp("Scope") if "Scope" in props else "",
            }
        )
    return hits


def conjugation_length(mol: Chem.Mol) -> int:
    """Size (in bonds) of the largest conjugated pi system - a UV-absorption proxy."""
    conjugated = [b for b in mol.GetBonds() if b.GetIsConjugated()]
    if not conjugated:
        return 0
    adjacency: dict[int, set[int]] = {}
    for bond in conjugated:
        a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        adjacency.setdefault(a, set()).add(b)
        adjacency.setdefault(b, set()).add(a)
    seen: set[int] = set()
    best = 0
    for start in adjacency:
        if start in adjacency and start not in seen:
            stack, component = [start], set()
            while stack:
                node = stack.pop()
                if node in component:
                    continue
                component.add(node)
                stack.extend(adjacency[node] - component)
            seen |= component
            n_bonds = sum(
                1
                for bond in conjugated
                if bond.GetBeginAtomIdx() in component and bond.GetEndAtomIdx() in component
            )
            best = max(best, n_bonds)
    return best


def max_fused_aromatic_rings(mol: Chem.Mol) -> int:
    """Largest number of mutually fused aromatic rings (polycyclic chromophore proxy)."""
    ring_info = mol.GetRingInfo()
    aromatic_rings = [
        set(ring)
        for ring in ring_info.AtomRings()
        if all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in ring)
    ]
    if not aromatic_rings:
        return 0
    n = len(aromatic_rings)
    adjacency: dict[int, set[int]] = {i: set() for i in range(n)}
    for i in range(n):
        for j in range(i + 1, n):
            if len(aromatic_rings[i] & aromatic_rings[j]) >= 2:
                adjacency[i].add(j)
                adjacency[j].add(i)
    best, seen = 0, set()
    for start in range(n):
        if start in seen:
            continue
        stack, comp = [start], set()
        while stack:
            node = stack.pop()
            if node in comp:
                continue
            comp.add(node)
            stack.extend(adjacency[node] - comp)
        seen |= comp
        best = max(best, len(comp))
    return best


def ring_descriptors(mol: Chem.Mol) -> dict[str, int]:
    return {
        "conjugated_bonds": conjugation_length(mol),
        "fused_aromatic_rings": max_fused_aromatic_rings(mol),
        "num_aromatic_rings": int(rdMolDescriptors.CalcNumAromaticRings(mol)),
    }
