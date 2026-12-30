"""Protein-ligand interaction fingerprinting from docked coordinates.

Geometric criteria follow widely used cut-offs (PLIP-style):
  * Hydrogen bond      : donor/acceptor heavy-atom distance 2.2 - 3.5 A.
  * Hydrophobic contact: carbon/halogen pair distance 3.0 - 4.0 A.
  * pi-pi stacking     : aromatic-ring centroid distance <= 5.5 A.
  * cation-pi          : charged centre to ring centroid <= 6.0 A.
  * Salt bridge        : opposite formal charge centres <= 4.0 A.
  * Metal coordination : metal ion to N/O/S <= 2.8 A.
Hydrogens are not required: heavy-atom geometry is used, which is the standard approach
for docked poses that lack explicit hydrogens.

**Lower bounds are enforced, and this matters.** Two heavy atoms closer than ~2.2 A are
interpenetrating, not hydrogen bonded: the shortest O-H...O bonds known in small-molecule
crystals sit near 2.4 A between the heavy atoms, and anything shorter is a steric clash from a
badly placed pose. Counting those as contacts produces the classic nonsense of a 0.2 A "hydrogen
bond" and dozens of them per ligand. Such pairs are therefore recorded as ``clashes`` instead,
which both keeps the fingerprint physical and surfaces the bad pose rather than hiding it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from rdkit import Chem

from insilico_derm.chem.receptor import Atom, Receptor
from insilico_derm.docking.base import Pose

HBOND_MAX = 3.5
#: Below this, a polar pair is interpenetrating rather than hydrogen bonded. The shortest
#: known O-H...O heavy-atom separations are ~2.4 A, so 2.2 A is a generous floor.
HBOND_MIN = 2.2
HYDROPHOBIC_MAX = 4.0
#: Two carbons at less than ~3.0 A are closer than the sum of their van der Waals radii
#: allows for a favourable contact.
HYDROPHOBIC_MIN = 3.0
#: Any heavy-atom pair closer than this is counted as a steric clash.
CLASH_MAX = 2.2
PIPI_MAX = 5.5
CATION_PI_MAX = 6.0
SALT_BRIDGE_MAX = 4.0
METAL_MAX = 2.8

HYDROPHOBIC_ELEMENTS = frozenset({"C", "F", "CL", "BR", "I", "S"})
POLAR_ELEMENTS = frozenset({"N", "O", "S"})
METALS = frozenset({"ZN", "MG", "MN", "FE", "CU", "CA", "CO", "NI", "NA", "K"})

#: Hydrogens are excluded from the steric-clash test. A polar hydrogen sits 1.8-2.2 A from the
#: acceptor it donates to, which is the hydrogen bond itself, not an overlap - the 2.2 A cutoff
#: below describes heavy atoms only. Real engines write explicit polar hydrogens into their poses
#: while the mock engine does not, so without this a third of genuine Vina poses are reported as
#: clashing, every one of them because of a hydrogen bond doing exactly what it should.
HYDROGEN_ELEMENTS = frozenset({"H", "D"})

# Side-chain atoms that carry charge at physiological pH.
POS_RESIDUE_ATOMS = {("ARG", "NH1"), ("ARG", "NH2"), ("ARG", "NE"), ("LYS", "NZ"),
                     ("HIS", "ND1"), ("HIS", "NE2")}
NEG_RESIDUE_ATOMS = {("ASP", "OD1"), ("ASP", "OD2"), ("GLU", "OE1"), ("GLU", "OE2")}
AROMATIC_RESIDUES = frozenset({"PHE", "TYR", "TRP", "HIS"})


@dataclass(slots=True)
class InteractionFingerprint:
    """Per-pose interaction inventory with the exact interacting residues recorded."""

    ligand: str
    receptor: str
    hbonds: list[dict[str, Any]] = field(default_factory=list)
    hydrophobic: list[dict[str, Any]] = field(default_factory=list)
    pi_stacking: list[dict[str, Any]] = field(default_factory=list)
    cation_pi: list[dict[str, Any]] = field(default_factory=list)
    salt_bridges: list[dict[str, Any]] = field(default_factory=list)
    metal_contacts: list[dict[str, Any]] = field(default_factory=list)
    #: Heavy-atom pairs closer than CLASH_MAX. A pose with clashes is badly placed, and
    #: recording them keeps that visible instead of dressing them up as contacts.
    clashes: list[dict[str, Any]] = field(default_factory=list)

    @property
    def residues(self) -> list[str]:
        """Unique interacting residue labels, ordered by first appearance."""
        seen: list[str] = []
        for group in (self.hbonds, self.salt_bridges, self.metal_contacts,
                      self.pi_stacking, self.cation_pi, self.hydrophobic):
            for item in group:
                label = str(item["residue"])
                if label not in seen:
                    seen.append(label)
        return seen

    def summary(self) -> dict[str, Any]:
        hb_dists = [h["distance_a"] for h in self.hbonds]
        return {
            "ligand": self.ligand,
            "target": self.receptor,
            "n_hbonds": len(self.hbonds),
            "hbond_min_distance_a": round(min(hb_dists), 2) if hb_dists else None,
            "hbond_mean_distance_a": round(float(np.mean(hb_dists)), 2) if hb_dists else None,
            "n_hydrophobic": len(self.hydrophobic),
            "n_pi_stacking": len(self.pi_stacking),
            "n_cation_pi": len(self.cation_pi),
            "n_salt_bridges": len(self.salt_bridges),
            "n_metal_contacts": len(self.metal_contacts),
            "n_clashes": len(self.clashes),
            "clash_min_distance_a": (
                round(min(c["distance_a"] for c in self.clashes), 2) if self.clashes else None
            ),
            "pose_is_clashing": bool(self.clashes),
            "n_interacting_residues": len(self.residues),
            "key_residues": ";".join(self.residues[:12]) or "none",
            "hbond_residues": ";".join(
                sorted({str(h["residue"]) for h in self.hbonds})
            ) or "none",
        }

    def detail_rows(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for kind, group in (
            ("hydrogen_bond", self.hbonds),
            ("hydrophobic", self.hydrophobic),
            ("pi_pi_stacking", self.pi_stacking),
            ("cation_pi", self.cation_pi),
            ("salt_bridge", self.salt_bridges),
            ("metal_coordination", self.metal_contacts),
            ("steric_clash", self.clashes),
        ):
            for item in group:
                rows.append(
                    {"ligand": self.ligand, "target": self.receptor,
                     "interaction": kind, **item}
                )
        return rows


def _ring_centroids(mol: Chem.Mol, coords: np.ndarray) -> list[np.ndarray]:
    centroids: list[np.ndarray] = []
    for ring in mol.GetRingInfo().AtomRings():
        if all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in ring):
            idx = [i for i in ring if i < len(coords)]
            if idx:
                centroids.append(coords[idx].mean(axis=0))
    return centroids


def _receptor_ring_centroids(atoms: Sequence[Atom]) -> list[tuple[np.ndarray, str]]:
    """Approximate aromatic side-chain centroids from available ring atoms."""
    by_residue: dict[tuple[str, int, str, str], list[Atom]] = {}
    for atom in atoms:
        if atom.resname in AROMATIC_RESIDUES and atom.element == "C":
            by_residue.setdefault(atom.residue_key, []).append(atom)
    out: list[tuple[np.ndarray, str]] = []
    for group in by_residue.values():
        if len(group) >= 3:
            pts = np.asarray([[a.x, a.y, a.z] for a in group], dtype=float)
            out.append((pts.mean(axis=0), group[0].residue_label))
    return out


def fingerprint_pose(
    pose: Pose,
    receptor: Receptor,
    mol: Chem.Mol,
    *,
    ligand_name: str | None = None,
    max_contacts_per_type: int = 200,
) -> InteractionFingerprint:
    """Compute the interaction fingerprint for one pose."""
    fp = InteractionFingerprint(
        ligand=ligand_name or mol.GetProp("_Name") if mol.HasProp("_Name") else (ligand_name or "ligand"),
        receptor=receptor.name,
    )
    lig = pose.coordinates
    if lig.size == 0 or not receptor.atoms:
        return fp
    rec = np.asarray([[a.x, a.y, a.z] for a in receptor.atoms], dtype=float)
    diff = lig[:, None, :] - rec[None, :, :]
    dist = np.sqrt((diff**2).sum(axis=2))

    lig_elements = [e.upper() for e in pose.elements]
    n_lig = min(len(lig_elements), lig.shape[0])

    # Ligand charge centres (from the RDKit molecule, which carries formal charges).
    lig_pos: set[int] = set()
    lig_neg: set[int] = set()
    for lig_atom in mol.GetAtoms():
        if lig_atom.GetIdx() >= n_lig:
            continue
        charge = lig_atom.GetFormalCharge()
        if charge > 0:
            lig_pos.add(lig_atom.GetIdx())
        elif charge < 0:
            lig_neg.add(lig_atom.GetIdx())

    for i in range(n_lig):
        li = lig_elements[i]
        near = np.nonzero(dist[i] <= max(HBOND_MAX, HYDROPHOBIC_MAX, SALT_BRIDGE_MAX))[0]
        for j in near:
            atom = receptor.atoms[int(j)]
            d = float(dist[i, j])
            label = atom.residue_label
            # A heavy-atom pair this close is interpenetrating. Metals are exempt: genuine
            # coordination bonds are short (Zn-N near 2.0 A), which is why METAL_MAX is 2.8.
            # Hydrogens are exempt too, for the reason given at HYDROGEN_ELEMENTS.
            is_hydrogen_pair = (
                li in HYDROGEN_ELEMENTS or atom.element in HYDROGEN_ELEMENTS
            )
            if d < CLASH_MAX and atom.element not in METALS and not is_hydrogen_pair:
                if len(fp.clashes) < max_contacts_per_type:
                    fp.clashes.append(
                        {"residue": label, "receptor_atom": atom.name,
                         "ligand_atom_index": i, "ligand_element": li,
                         "distance_a": round(d, 2)}
                    )
                continue
            if atom.element in METALS and li in POLAR_ELEMENTS and d <= METAL_MAX:
                if len(fp.metal_contacts) < max_contacts_per_type:
                    fp.metal_contacts.append(
                        {"residue": label, "receptor_atom": atom.name,
                         "ligand_atom_index": i, "ligand_element": li,
                         "distance_a": round(d, 2)}
                    )
                continue
            if (
                li in POLAR_ELEMENTS
                and atom.element in POLAR_ELEMENTS
                and HBOND_MIN <= d <= HBOND_MAX
                and len(fp.hbonds) < max_contacts_per_type
            ):
                fp.hbonds.append(
                    {"residue": label, "receptor_atom": atom.name,
                     "ligand_atom_index": i, "ligand_element": li,
                     "distance_a": round(d, 2)}
                )
            if (
                li in HYDROPHOBIC_ELEMENTS
                and atom.element in HYDROPHOBIC_ELEMENTS
                and HYDROPHOBIC_MIN <= d <= HYDROPHOBIC_MAX
                and len(fp.hydrophobic) < max_contacts_per_type
            ):
                fp.hydrophobic.append(
                    {"residue": label, "receptor_atom": atom.name,
                     "ligand_atom_index": i, "ligand_element": li,
                     "distance_a": round(d, 2)}
                )
            if d <= SALT_BRIDGE_MAX:
                key = (atom.resname, atom.name)
                if (i in lig_neg and key in POS_RESIDUE_ATOMS) or (
                    i in lig_pos and key in NEG_RESIDUE_ATOMS
                ):
                    fp.salt_bridges.append(
                        {"residue": label, "receptor_atom": atom.name,
                         "ligand_atom_index": i, "ligand_element": li,
                         "distance_a": round(d, 2)}
                    )

    lig_rings = _ring_centroids(mol, lig)
    rec_rings = _receptor_ring_centroids(receptor.atoms)
    for centroid in lig_rings:
        for rec_centroid, label in rec_rings:
            d = float(np.linalg.norm(centroid - rec_centroid))
            if d <= PIPI_MAX:
                fp.pi_stacking.append(
                    {"residue": label, "receptor_atom": "ring_centroid",
                     "ligand_atom_index": -1, "ligand_element": "ring",
                     "distance_a": round(d, 2)}
                )
        for atom in receptor.atoms:
            if (atom.resname, atom.name) in POS_RESIDUE_ATOMS:
                d = float(np.linalg.norm(centroid - np.array([atom.x, atom.y, atom.z])))
                if d <= CATION_PI_MAX:
                    fp.cation_pi.append(
                        {"residue": atom.residue_label, "receptor_atom": atom.name,
                         "ligand_atom_index": -1, "ligand_element": "ring",
                         "distance_a": round(d, 2)}
                    )
    for idx in lig_pos:
        if idx >= n_lig:
            continue
        for rec_centroid, label in rec_rings:
            d = float(np.linalg.norm(lig[idx] - rec_centroid))
            if d <= CATION_PI_MAX:
                fp.cation_pi.append(
                    {"residue": label, "receptor_atom": "ring_centroid",
                     "ligand_atom_index": int(idx), "ligand_element": "cation",
                     "distance_a": round(d, 2)}
                )
    return fp
