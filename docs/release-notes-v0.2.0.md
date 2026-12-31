# Release notes — v0.2.0

**Suggested tag:** `v0.2.0`
**Target:** `main`
**Release title:** `v0.2.0 — Unified pipeline: charge-aware preparation, film, seepage and benchmarks`

---

## ⚠️ Read this first

**The demo output is not a scientific result.** The shipped demo (`examples/run_demo.sh`, the CI
artifact, and anything produced with `--engine mock`) runs a descriptor-based surrogate against
eight *synthetic* receptor fixtures. It exists so the pipeline, statistics and figures can be
exercised offline with no binaries, and every row it produces is labelled `MOCK_DRY_RUN`. Those ΔG
values carry no physical meaning and must not appear in a report, a deck or a submission. For real
numbers run `insilico-derm install-deps`, then `insilico-derm fetch-receptors`, then the pipeline
with `--engine vina`.

Everything this package produces is an in silico hypothesis for R&D triage. It does not replace
OECD TG 404/439/431 (irritation and corrosion), TG 442C (DPRA), TG 442D/E (KeratinoSens, h-CLAT),
TG 432 (3T3 NRU phototoxicity), ICH S10, Franz-cell permeation, ELISA/DCFDA, or human patch
testing, and it is not a regulatory clearance of any kind.

---

## What this release is for

Screening **biopolymer salts** against real PDB structures — a polydisperse polyelectrolyte paired
with a small organic counter-ion — exposed four defects that the mock engine cannot reach, and one
deeper problem. A small-molecule pipeline will happily produce a binding energy, a permeability and
a percent marker modulation for a polymer, and those numbers look exactly like every other row in
the table. This release makes what each stage can support explicit, and refuses to report a
quantity that is not defined for the species in front of it.

This applies to any polydisperse polyelectrolyte paired with a counter-ion — chitosan,
hyaluronate, alginate, carrageenan, pectin and the cationic cellulose derivatives all have the
same problem — and to any ingredient supplied as a salt rather than as a single molecule.

---

## New modules

| Module | What it adds |
| --- | --- |
| `prep_ion/` | Charge-aware ligand preparation. Ionisation adapters selected with `--charge-mode {preserve_input,obabel_ph74,dimorphite_enum,epik_ligprep,moka_speciation}`, explicit pH windows for the skin surface (4.5–5.5) and the viable layers (7.4), and the charge-collapse audit gate |
| `applicability.py` | Entity classes (small molecule, counter-ion, repeat unit, oligomer, polyelectrolyte salt, polymer, reference) and one auditable per-stage policy table |
| `surface_film/` | Charge density, electrostatic adsorption proxy, film continuity and occlusivity tier, TEWL hypothesis band, and cationic/photoreactive co-formulation flags |
| `seepage/` | Five compartments — surface film, stratum corneum depot, viable epidermis, papillary and reticular dermis, systemic/lymphatic sink — with mass balance enforced |
| `benchmark/` | Redocking RMSD against the deposited pose, and property-matched decoy enrichment (AUROC, BEDROC α = 20, EF at 1/5/10 %) |
| `stats/chi2.py` | Pearson χ² tests of independence and goodness of fit, with Fisher and Freeman–Halton exact fallbacks, effect sizes, odds ratios and FDR adjustment |
| `docking/solvation.py` | Optional OpenMM/GBn2 and AmberTools MM-GBSA rescoring, reported beside the raw Vina score |
| `admet/dossiers.py` | Derek Nexus, Sarah Nexus and OECD QSAR Toolbox determinations imported, with two-way reconciliation against local structural alerts |
| `provenance.py` | The eight-tag vocabulary carried on every output row, with a legend rendered into the report |

### The charge-collapse gate

`obabel -p 7.4` re-assigns protonation and overrides the input SMILES. In v0.1.0 that made
salicylic acid and the salicylate anion come out as byte-identical PDBQT files, scoring identically
at −7.135 kcal/mol. The pairing of charge states is the entire point of screening an ionic complex,
so that was an artefact being reported as a finding.

Every prepared docking input is now content-hashed, with timestamps and other volatile remarks
excluded, and two species declared with different formal charges that collapse into the same file
stop the run by default (`prep_ion.collapse_policy: fail`).

### Applicability, and why a declaration wins

A polysaccharide repeat unit is indistinguishable from an ordinary small sugar by structure alone,
so nothing but the `entity_type` declaration in the ligand file can tell them apart. Inference never
downgrades a declared polymer. Rows the stage does not apply to are blanked and tagged
`NOT_APPLICABLE` with the reason rather than dropped, so a polymer cannot silently vanish from a
screen that was commissioned to cover it. `tables/scope_matrix.csv` states, per species and per
stage, what the run is and is not entitled to say.

### Statistics that choose the test from the data

χ² needs large *expected* counts, not observed ones. Where Cochran's rule fails, the module
substitutes Fisher's exact test, or the Freeman–Halton exact test for larger tables, and records
which test was used and why — rather than printing a p-value whose reference distribution does not
hold. `figures/chi2_contingency_heatmap.png` hatches exactly those cells.

---

## Fixed

All four were found by running against real PDB structures and the real Vina binary. The mock
engine exercises none of these paths, so continuous integration was green throughout.

1. **Audited single-chain grid centres for all 17 structural targets.** Leaving `site_center` null
   made the grid box fall back to the centroid of the annotated site residues taken across *every*
   chain of the deposit. For COX-2 (5KIR, a homodimer) that put the box in the dimer interface, and
   poses contacted Phe371 of both chains instead of the NSAID channel. Each centre is now derived
   from one chain and verified for enclosure of its annotated residues, retention of the catalytic
   cofactor, and proximity to the deposited active-site ligand.
2. **The catalytic zinc is no longer stripped from MMP-3 and MMP-9.** Receptor preparation retained
   a cofactor only when the panel named it among the site residues. MMP-1 named `ZN` and tyrosinase
   named `CU`; MMP-3 and MMP-9 did not, so the metal that defines the active site was removed and
   every pose was docked into an apo pocket. Cofactors are now declared in `required_cofactors` and
   honoured independently of the residue list.
3. **MMP-9's grid box no longer centres on a single distant residue.** The panel annotated the
   catalytic triad as His401/405/411, which does not exist in 4H82's catalytic-domain numbering
   (226/230/236), so nothing matched and the box centred on Leu188 alone. It now sits in the S1′
   pocket, 3.97 Å from the deposited inhibitor.
4. **A relative output path no longer breaks PDBQT conversion.** Open Babel runs with the ligand
   directory as its working directory, so a relative `--out` was written beneath that directory and
   the conversion failed.

IL-1β and IL-6 are now tagged `ppi_surface_patch`: their annotated residues sit 15–17 Å apart on a
protein–protein interface with no small-molecule pocket, so a score there is reported as surface
complementarity and never as inhibition. NOX4 remains a documented skip — no experimental structure
of the human protein exists — rather than a homology model.

---

## New commands

```bash
insilico-derm prep-ion doctor        # which speciation and rescoring paths exist on this machine
insilico-derm prep-ion run           # enumerate ionisation states and write the speciation tables
insilico-derm surface-film           # film formation and conditioning for a polymer as supplied
insilico-derm seepage                # five-compartment permeation, retention and clearance
insilico-derm benchmark redock       # symmetry-aware RMSD against the crystallographic pose
insilico-derm benchmark enrichment   # property-matched decoys: AUROC, BEDROC, EF

# Everything at once, charge state preserved, both polymer stages on:
insilico-derm pipeline -l ligands.csv -r receptors/ -c configs/vina.yaml \
  --charge-mode preserve_input --film --seepage --out reports/full-run
```

`pipeline` also gained `--charge-mode`, `--solvation`, `--film` and `--seepage`.

---

## Reports

The bundle now carries up to 40 tables and 13 figures, depending on which stages are enabled, plus
`report_standalone.html` — one self-contained file with every figure embedded, so the report
survives being mailed or archived on its own.

New report sections: the combined executive scope matrix, the applicability domain, the ionisation
state actually docked, the charge-collapse audit, solvated rescoring, both benchmarks, imported
external dossiers, the surface film scorecard, the seepage depth profile, the categorical
association tests with their residuals, and a single table collecting every warning the run raised.

---

## Upgrading from 0.1.0

```bash
pip install --upgrade insilico-derm
```

**One behaviour change.** `prep_ion.charge_mode` now defaults to `preserve_input` rather than
re-protonating everything at pH 7.4. This is the correct default — it is what keeps a deliberately
paired acid and conjugate base distinct — but it means a 0.1.0 run and a 0.2.0 run of the same
input will not give identical numbers for any ionisable species. To reproduce old output exactly,
set `prep_ion.charge_mode: obabel_ph74`.

Install `meeko` for the charge-preserving path to be exact; `insilico-derm prep-ion doctor` reports
whether it is present. Without it every PDBQT goes through Open Babel, which re-assigns
protonation.

No public API is broken. `configs/skin_targets.yaml` gains four fields per target, and
`configs/default.yaml` and `configs/vina.yaml` gain six sections, all with defaults that leave
existing behaviour unchanged.

---

## Commercial and open-source boundaries

The open-source path is complete and is what runs by default: RDKit, a curated SMARTS/pKa table
through Henderson–Hasselbalch, Meeko for charge-preserving PDBQT, AutoDock Vina, optional OpenMM or
AmberTools, scipy and statsmodels. Nothing in that path needs a licence.

Schrödinger Epik/LigPrep, Molecular Discovery MoKa, Lhasa Derek Nexus and Sarah Nexus, and the OECD
QSAR Toolbox are **imported, never reimplemented or called**. Epik and MoKa predict pKa with
trained models and report state penalties, where the built-in table is a triage rule and says so.
Derek and Sarah carry curated expert knowledge bases with citable reasoning, which is the form of
evidence a safety assessor accepts; a structural alert from this package is a screening proxy and
is tagged `IN_SILICO_ALERT` precisely so it is never mistaken for one. Reimplementing them would
produce something resembling the accepted answer without being it, which is worse than not having
it.

---

## Verification

```
pytest -q                                        264 passed
ruff check src tests scripts                     All checks passed
mypy                                             no issues found in 64 source files
python scripts/make_demo_receptors.py --check    all 8 fixtures match
python -m build --wheel                          insilico_derm-0.2.0, resources bundled
```

CI runs lint, types and tests on Python 3.10–3.12 plus a full end-to-end demo report whose
artefacts are asserted.

`tests/test_v02_contracts.py` adds 32 tests pinning the behaviours that would otherwise let the
pipeline publish a number meaning something other than what the report says: charge-collapse
detection and its failure policy, speciation of already-ionised inputs, the polydispersity guard,
seepage mass balance and polyelectrolyte exclusion, the χ² expected-count rule and its exact-test
fallback, declaration-over-inference, and the blanking of out-of-domain rows. Each corresponds to a
specific wrong output produced during development.

---

Full detail in [CHANGELOG.md](../CHANGELOG.md). Licensed MIT.
