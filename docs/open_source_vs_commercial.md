# Open-source equivalents, and where they stop

This package is often described as an open-source stand-in for a commercial modelling suite. That
is half true, and the half that is false is the expensive half. This document is the honest map:
what the bundle genuinely replaces, what it replaces only in form, and what it does not replace at
all. It is written to be read before a claim is made, not after.

The short version: **the geometry is comparable, the scoring is weaker, and the regulatory
standing is not transferable.** A commercial suite's value is concentrated in three things that
are not code — a curated training set, a documented validation dossier, and an assessor who has
seen that dossier before. None of the three is downloadable.

---

## 1. Stage by stage

### Ligand preparation

| | Commercial | Here |
|---|---|---|
| Typical tool | Schrödinger LigPrep + Epik, MOE wash | `molscrub`, Dimorphite-DL, Meeko |
| Tautomers | Enumerated and ranked with a trained penalty | Off by default, and deliberately |
| Ionisation | Epik pKa microstate penalties, parameterised against measured pKa sets | Rule-based; `preserve_input` keeps what you submitted |
| State energies | kcal/mol penalties that feed the docking score | None |

The real gap is the **state penalty**. Epik does not only say which species exist, it says what
each costs, and that cost enters the ranking. Nothing open-source here reproduces it. The
mitigation is an import path: Epik and MoKa exports are read in `admet/dossiers.py` and converted
to Boltzmann populations. If you have a licence for the thing that does this well, use it and
import the answer; do not ask this package to guess the number.

Tautomer canonicalisation is off for a reason specific to this field, not a limitation: RDKit's
canonicaliser rewrites 2,3-enediols — ascorbate and its esters — as 1,2-diketones, which then fire
false Michael-acceptor and Schiff-base alerts. On a cosmetic panel that is most of the antioxidant
list.

### Receptor preparation

PDBFixer plus `gemmi` plus `propka` covers what Protein Preparation Wizard covers for an ordinary
soluble target: missing atoms, caps, protonation, a tautomer decision on histidine. Where it does
not compare is in the **loop**: the Wizard's value is partly that it shows you what it changed and
lets you argue with it. A scripted preparation is reproducible and silent, which is better for a
pipeline and worse for a structure you have never looked at. Look at the structure.

### Docking

| | Commercial | Here |
|---|---|---|
| Typical tool | Glide SP / XP, GOLD, FlexX | AutoDock Vina 1.2.7 |
| Sampling | Comparable on drug-like ligands | Comparable |
| Scoring | XP's desolvation and pi-stacking terms are genuinely better | Empirical, no explicit electrostatics |
| Water | Explicit displaced-water handling (WaterMap is separate and very good) | None |

Published comparisons put Vina and Glide SP within noise of each other on *pose* recovery and
apart on *score* — which is the half that matters for ranking. Vina's function carries no formal
charge term at all: a carboxylate and its acid score the same. For a panel of polar cosmetic
actives and organic salts, that is not a footnote, it is the dominant uncertainty, and it is why
Stage 2 exists.

### Rescoring and pose quality — the part that is genuinely at parity

Vinardo is a different empirical function reachable through the Vina binary already installed, at
no extra dependency. PoseBusters' 22 checks are the same geometric and chemical sanity tests a
commercial pipeline applies, by the same authors' reasoning. gnina's CNN was trained on observed
complexes, which is the one place the open-source side has an asset of the same kind as the
commercial side: data, not just an algorithm.

The honest statement: **Stage 2 is where this bundle is closest to competitive**, and it is also
the part most users skip.

### Free-energy calculation — the largest gap, and it is not close

| | Commercial | Here |
|---|---|---|
| | FEP+ / Desmond, absolute and relative binding free energies | OpenMM implicit-solvent MM-GBSA |
| Accuracy | ~1 kcal/mol on congeneric series, validated across hundreds of systems | Sign and order of magnitude, on a good day |
| Cost | Hours of GPU per edge | Minutes of CPU |

MM-GBSA is not a cheap FEP. It is a different and much weaker claim: an interaction energy with no
entropy, no explicit water, no sampling of the unbound state. The three-point difference
implemented here (complex − receptor − ligand) is correct as far as it goes, and what it goes to is
"these two poses are not equally bad", not "this analogue binds 0.8 kcal/mol tighter". There is
open-source FEP — `openfe`, `BioSimSpace` — and it is real work with a real GPU budget, not a
pipeline stage. This package does not pretend to include it.

A second, practical gap: `openmmforcefields` has no installable PyPI release (its only one, 0.15.1,
is yanked), so SMIRNOFF typing of an arbitrary ligand is conda-only. On a pip install the backend
rescores what Amber can already type and names what is missing rather than substituting something.

### Toxicology and regulatory

| | Commercial | Here |
|---|---|---|
| Expert alerts | Derek Nexus (Lhasa) | Rule set in `ml/safety`, plus a Derek importer |
| Statistical QSAR | Sarah Nexus, Leadscope, ACD/Percepta | OPERA (free, open, compiled-MATLAB), VEGA (free, not open), importer-only |
| Decision trees | Toxtree | Toxtree, called directly — the same program |
| Regulatory harness | OECD QSAR Toolbox | The same Toolbox, via its local Web API |

This row is where "open-source equivalent" misleads most. Derek's value is not the alert list,
which is largely public; it is **Lhasa's curated, continuously-reviewed knowledge base with a
citation behind every alert**, plus a reasoning engine whose output assessors recognise. A rule
that fires on the same substructure is not the same evidence. The package says so on the output:
every alert is tagged `IN_SILICO_ALERT`, never a clearance.

Two specific limits worth knowing before you plan around them. OPERA has **no skin-sensitisation
endpoint** — the endpoint most cosmetic work actually needs. And VEGA's reliability words come
from the program itself; the widely-quoted applicability-domain cutoffs of 0.85 and 0.75 are the
VEGAHUB authors' stated general experience and vary by endpoint, with the real values in each
model's own user guide. Nothing here hard-codes them.

### Reporting

A commercial suite hands you a report format an assessor has read a hundred times. This package
hands you CSVs, a Markdown or HTML document, and figures. The format is not the valuable part; the
familiarity is. Expect to re-present this work in whatever template your assessor expects.

---

## 2. What is not a software gap at all

Three things a licence buys that no amount of open source substitutes for:

1. **Validation dossiers.** A commercial model ships with a documented training set, a
   characterised applicability domain and published performance on held-out data. That dossier is
   what a regulator reads. An open tool may be *better* and still have nothing to submit.
2. **Support and liability.** When a prediction is challenged, a vendor answers. Here, you answer.
3. **Recognition.** An assessor who has seen Derek output knows how to weigh it. The same finding
   from a script arrives with its credibility still to be established, which costs meeting time.

This is why the gate in this package is deliberately strict about where a number came from.
`confirmation_level` and `claim_gate.csv` are not bureaucracy — they are the substitute for the
dossier you do not have, and they work by withholding rather than by asserting.

---

## 3. Where open source is simply better

Not everything is a deficit.

- **Reproducibility.** Every version pinned, every seed recorded, every decision in a config file
  under version control. A licensed GUI run is hard to reproduce even for the person who ran it.
- **Inspection.** When a number looks wrong you can read the function that produced it. Two real
  defects in this package's own history — AutoDock atom types read as elements, and hydrogens
  clash-tested at H-bond distance — were found exactly that way, and both had passed CI.
- **Cost at scale.** Per-seat licensing makes "dock the whole INCI list and see" a budget
  conversation. Here it is a CPU-hours conversation.
- **Honest refusal.** Commercial tools are under commercial pressure to return a number. This
  package withholds: out-of-domain rows are blanked with a reason, benchmarks skip rather than
  estimate, and a polyelectrolyte gets no receptor score at all. A blank cell is a finding.

---

## 4. The decision, put plainly

Use this bundle to **triage**: to narrow a long ingredient list, to generate hypotheses, to see
which actives are worth a licensed run or an assay at all. It is good at that and it is cheap at
that.

Do not use it to **support a claim on a label**. For that you need a measurement, and nothing in
Stages 1 to 3 is a measurement. `MEASURED` is the only confirmation level this package cannot
reach by computing, and the gap between `STAGE3_CONFIRMED` and `MEASURED` is the whole of the
experimental work.

If the question is regulatory — a safety dossier, an SCCS submission, a claim substantiation file
— budget for the licence. You are not buying better mathematics. You are buying a dossier and a
shared vocabulary, and those are what the submission is made of.

---

## 5. Reading the evidence this package produces

| Output | What it is | What it is not |
|---|---|---|
| `docking_affinity_matrix.csv` | Stage 1 triage ranking | An affinity |
| `orthogonal_rescoring.csv` | Whether a second function agrees | A better affinity |
| `pose_plausibility.csv` | Whether the geometry could exist | Whether it does exist |
| `solvated_rescoring.csv` | A crude interaction energy | A binding free energy |
| `qsar_predictions.csv` | What an external tool said, in or out of its domain | An assessment |
| `toxtree_cramer.csv` | A structural tier and its TTC | A safety margin |
| `confirmation_levels.csv` | How far each row got through the funnel | A confidence score |
| `claim_gate.csv` | Which rule blocks which claim | Permission to make the ones it passes |

The last row carries the weight. A passed gate means no rule in this package blocked the claim.
It does not mean the claim is true.
