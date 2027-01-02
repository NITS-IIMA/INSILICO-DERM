# insilico-derm

**Machine-learning-assisted *in silico* molecular docking, dermo-cosmetic skin-layer pharmacology,
ADME/T & cosmetic safety profiling, with automated statistical reporting.**

[![CI](https://github.com/NITS-IIMA/INSILICO-DERM/actions/workflows/ci.yml/badge.svg)](https://github.com/NITS-IIMA/INSILICO-DERM/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/tests-230%20passing-brightgreen.svg)](tests/)
[![Version](https://img.shields.io/badge/version-0.1.0-informational.svg)](CHANGELOG.md)
[![Code style: PEP 8](https://img.shields.io/badge/code%20style-PEP%208-333333.svg)](https://peps.python.org/pep-0008/)
[![PyPI](https://img.shields.io/pypi/v/insilico-derm.svg)](https://pypi.org/project/insilico-derm/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NITS-IIMA/INSILICO-DERM/blob/main/examples/insilico_derm_colab_demo.ipynb)

**Topics:** `molecular-docking` · `autodock-vina` · `cheminformatics` · `rdkit` ·
`skin-permeation` · `potts-guy` · `dermo-cosmetics` · `admet` · `skin-sensitisation` ·
`phototoxicity` · `oecd-test-guidelines` · `python`

A reproducible, config-driven Python package for screening natural products, small molecules and
cosmetic/dermatological actives against single or multiple targets — and, uniquely, for mapping
what those results mean across human skin layers, skin cell types and inflammatory/oxidative
markers.

> [!WARNING]
> **Everything this package produces is a computational hypothesis for R&D triage.** Docking
> scores, predicted marker modulation and safety alerts are **not measurements** and **not a
> regulatory determination**. Confirm with validated assays: OECD TG 404/439/431 (irritation and
> corrosion), TG 442C (DPRA), TG 442D/E (KeratinoSens, h-CLAT), TG 432 (3T3 NRU phototoxicity),
> ICH S10, Franz-cell permeation, ELISA/DCFDA, and human patch testing.

> [!CAUTION]
> **MOCK ENGINE — DO NOT CITE AS SCIENTIFIC RESULTS.** The shipped demo (`examples/run_demo.sh`,
> the CI artifact, and anything produced with `--engine mock`) runs a descriptor-based surrogate
> against eight *synthetic* receptor fixtures. It exists so the pipeline, statistics and figures
> can be exercised offline with no binaries, and it is labelled `MOCK_DRY_RUN` in every table.
> Those ΔG values carry **no physical meaning whatsoever** and must not appear in a report, a
> deck or a submission. For real numbers run `insilico-derm install-deps`, then
> `insilico-derm fetch-receptors`, then the pipeline with `--engine vina`.

---

## Repository tree

```
insilico-derm/
├── pyproject.toml                  # PEP 621 metadata; extras: docking, ml, reports, quantum, dev
├── README.md  CHANGELOG.md  CITATION.cff  CONTRIBUTING.md  LICENSE  MANIFEST.in  .gitignore
├── .github/workflows/
│   ├── ci.yml                      # ruff + mypy + pytest (3.10-3.12) + end-to-end demo report
│   └── release.yml                 # build, twine check, publish to PyPI via OIDC (no tokens)
├── configs/
│   ├── default.yaml                # the whole run, validated by pydantic
│   ├── vina.yaml                   # same, with the real AutoDock Vina engine selected
│   ├── skin_targets.yaml           # 18 targets: skin layer -> cell type -> process -> marker
│   └── safety_alerts.yaml          # irritation / DPRA / pre-pro-hapten / LLNA / phototox rules
├── data/demo/
│   ├── ingredients.csv             # 24 cosmetic actives, controls and benchmark sensitisers
│   ├── receptors/*.pdb             # tiny synthetic receptor fixtures (no network in CI)
│   ├── assays/hacat_elisa_demo.csv # HaCaT/HDF ELISA + DCFDA table for calibrated mode
│   └── uv_epsilon_demo.csv         # measured UV-Vis molar extinction coefficients
├── environment.yml                 # conda env incl. AutoDock Vina + Open Babel binaries
├── docs/
│   ├── protocol.md                 # the scientific protocol, equation by equation
│   └── figures/*.png               # figures from the committed real-Vina demo run
├── examples/
│   ├── run_demo.sh                 # one-command end-to-end demo
│   └── insilico_derm_colab_demo.ipynb  # runs the real pipeline in the browser
├── scripts/make_demo_receptors.py  # deterministic fixture generator (--check verifies)
├── src/insilico_derm/
│   ├── config.py                   # pydantic models for every stage
│   ├── resources/                  # configs + starter data shipped inside the wheel
│   ├── seeds.py  logging_utils.py  # deterministic seeding; stderr logging
│   ├── chem/
│   │   ├── io.py                   # SMILES/SDF/CSV loading, standardisation, pH protonation
│   │   ├── descriptors.py          # physchem block, logD(pH), Lipinski + Ghose MR
│   │   ├── alerts.py               # SMARTS engine + RDKit PAINS/Brenk, conjugation metrics
│   │   ├── receptor.py             # PDB/mmCIF parsing, water/cofactor policy, QC record
│   │   ├── fetch.py                # RCSB download, metadata, co-crystal ligand detection
│   │   └── pocket.py               # explicit / ligand-centroid / LIGSITE-style cavity grids
│   ├── docking/
│   │   ├── base.py                 # engine interface, Pose/DockingResult, PDBQT & SDF parsers
│   │   ├── external.py             # AutoDock Vina, smina, GNINA CLI adapters
│   │   ├── mock.py                 # deterministic dry-run engine (CI, tagged MOCK_DRY_RUN)
│   │   ├── interactions.py         # H-bond / hydrophobic / pi-pi / cation-pi / salt / metal
│   │   ├── affinity.py             # Ki, pKi, LE, LELP, LLE, ddG vs control
│   │   ├── rmsd.py                 # symmetry-corrected RMSD + redocking validation
│   │   ├── poses.py                # Stage 2: split retained poses, rebuild each as an SDF
│   │   ├── rescoring.py            # Stage 2: Vinardo / AD4 rescoring of a retained pose
│   │   ├── pose_quality.py         # Stage 2: PoseBusters plausibility, blocking vs warning
│   │   ├── gnina.py                # Stage 2: CNN pose score, opt-in binary or labelled stand-in
│   │   ├── solvation.py            # implicit-solvent interaction energy (OpenMM GB)
│   │   └── runner.py               # ligand x target campaign orchestration
│   ├── ml/                         # features, scaffold splits + leakage report, ensemble rescore
│   ├── admet/                      # offline rule-based ADME/T + third-party import adapters
│   ├── safety_bridge/
│   │   ├── qsar.py                 # OPERA / VEGA imports, normalised with AD flag + reliability
│   │   ├── toxtree.py              # Cramer class and Kroes TTC, run rather than reimplemented
│   │   └── toolbox_api.py          # thin client for a local OECD QSAR Toolbox Web API
│   ├── funnel/
│   │   ├── confirmation.py         # the confirmation axis, kept separate from provenance
│   │   ├── gate.py                 # the claim gate: rules G1-G7, every one evaluated
│   │   ├── matrix.py               # reached / withheld / not_run / no_output per species x stage
│   │   ├── calibration.py          # one cross-stage table of what was fitted against measurement
│   │   └── orchestrator.py         # export for an external tool, import its answer, report
│   ├── skin_pharma/
│   │   ├── penetration.py          # Potts-Guy log Kp, J_ss, lag time, compartment tiers
│   │   ├── targets.py              # the curated skin target panel
│   │   ├── markers.py              # Hill surrogate + experimental calibration adapter
│   │   ├── safety.py               # irritation, DPRA, LLNA, phototoxicity screens
│   │   └── quantum.py              # RDKit proxies + optional xtb/psi4 frontier orbitals
│   ├── prep_ion/
│   │   ├── speciation.py           # SMARTS/pKa table -> Henderson-Hasselbalch microstates
│   │   ├── adapters.py             # Dimorphite-DL, Epik/LigPrep and MoKa import adapters
│   │   ├── writers.py              # Meeko PDBQT (charge preserved) vs Open Babel
│   │   ├── audit.py                # content-hash gate: distinct charges must stay distinct
│   │   └── runner.py               # speciation plan + the tables it contributes
│   ├── benchmark/
│   │   ├── native.py               # recover the deposited ligand (CCD ideal SDF template)
│   │   ├── redock.py               # symmetry-aware RMSD against the crystallographic pose
│   │   ├── enrichment.py           # property-matched decoys, AUROC, BEDROC, EF@1/5/10%
│   │   └── campaign.py             # resolves both benchmarks against a receptor directory
│   ├── surface_film/model.py       # charge density, occlusivity tier, TEWL hypothesis band
│   ├── seepage/model.py            # 5-compartment permeation, retention, clearance sink
│   ├── applicability.py            # entity classes and the per-stage applicability policy
│   ├── provenance.py               # the 8-tag vocabulary and its legend
│   ├── stats/
│   │   ├── descriptive.py tests.py correlation.py
│   │   └── chi2.py                 # Pearson chi2, Fisher / Freeman-Halton, effect sizes, FDR
│   ├── reporting/                  # tables, 13 publication figures, Markdown/HTML bundle
│   ├── pipeline.py                 # prep -> speciate -> dock -> rescore -> admet -> skin ->
│   │                               # safety -> film -> seepage -> stats -> report
│   ├── deps.py                     # dependency discovery + Vina/Open Babel bootstrapping
│   └── cli.py                      # typer CLI: 18 subcommands
└── tests/                          # 264 tests, no network, no external binaries
```

### Design rationale

1. **Provenance is a first-class column, not a footnote.** Every row carries a tag —
   `VINA_DOCKING`, `RESCORED_SOLVATED`, `MOCK_DRY_RUN`, `PREDICTED_MODEL`,
   `PREDICTED_FILM_MODEL`, `PREDICTED_SEEPAGE_MODEL`, `PREDICTED_RULE_BASED`,
   `PREDICTED_PROXY`, `IN_SILICO_ALERT`, `MEASURED_IN_VITRO`, `CALIBRATED_ON_MEASURED_DATA`,
   `NOT_APPLICABLE` — and the report prints the legend. A reader can always tell a measurement
   from a model from a mock, and a refusal from a result.
2. **Physics and ML stay separated.** The docking engines are adapters behind one interface; the
   ML rescorer is a different module that consumes their output and reports its own uncertainty.
   A rescore never overwrites a docking score in the tables.
3. **The hard step is made explicit.** Docking yields ΔG; cytokine release is a cell assay.
   `skin_pharma/markers.py` writes out the chain ΔG → Ki → C_eff → occupancy → % modulation,
   with Monte-Carlo uncertainty, and refuses to emit pg/mL.
4. **Config is the experiment record.** One pydantic-validated YAML drives the run and is written
   verbatim into the report bundle, together with a seed that governs every RNG.
5. **CI runs the real pipeline.** A mock engine with a transparent, descriptor-based surrogate
   score lets the whole pipeline — geometry, interactions, statistics, figures — execute with no
   binaries, no licences and no downloads, while being impossible to mistake for a prediction.
6. **No stubs.** Every function in the core path is implemented; optional capabilities (xtb,
   external ADME/T services, commercial docking suites) degrade with a logged reason, never a
   silent fake value.
7. **A stage that does not apply reports nothing, not a number.** Each species is classified once
   — small molecule, counter-ion, repeat unit, oligomer, polyelectrolyte salt, polymer, reference
   — and every stage is allowed or refused against that class from a single policy table. A
   polydisperse polyelectrolyte salt never receives a receptor affinity, a Potts-Guy
   permeability or a marker modulation, because none of those quantities is defined for it.
   Refused rows are blanked and tagged `NOT_APPLICABLE` with the reason rather than dropped, so a
   polymer cannot silently vanish from a screen commissioned to cover it.
8. **The charge state that was docked is audited, not assumed.** Open Babel's `-p 7.4` re-assigns
   protonation and overrides the input, which makes an acid and its conjugate base
   byte-identical. Every prepared docking input is content-hashed; when two species declared with
   different formal charges collapse into the same file, the run stops by default. Pairing charge
   states is the whole point of screening an ionic complex, and losing the pairing silently turns
   an artefact into a finding.
9. **The test is chosen by the data, and the choice is reported.** Chi-square needs large
   *expected* counts, not observed ones. Where Cochran's rule fails, the statistics module
   substitutes Fisher's exact test or the Freeman-Halton exact test and records which test ran and
   why, instead of printing a p-value whose reference distribution does not hold.

---

## Installation

**Requirements:** Python 3.10 or newer, and about 500 MB of disk for the dependencies. A C++
compiler is *not* needed — every binary component is installed prebuilt. Linux, macOS and Windows
are all supported, with one caveat noted below.

### Step 1 — Install the package

From PyPI, which is all most users need:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install "insilico-derm[all]"
```

The wheel carries the configuration files and a starter ingredient list inside it, so there is
nothing to clone. Lay them out in a working directory with:

```bash
insilico-derm demo-data --out my-screen
cd my-screen
```

Or, to work on the code itself, from a checkout:

```bash
git clone https://github.com/NITS-IIMA/INSILICO-DERM.git
cd INSILICO-DERM
python -m venv .venv
source .venv/bin/activate
pip install -e ".[all]"
```

That installs the Python side: RDKit, the scientific stack, the reporting and machine-learning
extras, and the `insilico-derm` command. Extras can be selected individually — `docking`
(Open Babel, Meeko, structure helpers), `ml` (scikit-learn rescoring, AUROC and PR-AUC),
`reports` (SciPy, statsmodels, matplotlib, seaborn, Jinja2, PyArrow), `quantum`, `dev` — but
`[all]` is what the quickstart assumes. The core package alone needs only NumPy, pandas, pydantic,
PyYAML, Typer and RDKit.

### Step 2 — Install the docking binaries

```bash
insilico-derm install-deps
```

This pip-installs Open Babel and Meeko as prebuilt wheels, then downloads the official statically
linked AutoDock Vina binary into `~/.insilico-derm/bin` and verifies that it runs before keeping
it. The pipeline looks in that directory as well as on `PATH`, so nothing needs adding to your
shell profile. If you prefer it on `PATH` anyway, the command prints the line to add.

**On Windows or Apple Silicon, use conda instead for this step.** The Scripps CCSB publishes a
static Vina binary only for Linux and Intel macOS, and the `vina` package on PyPI is a source
distribution needing Boost and a C++ toolchain, so `pip install vina` fails on a clean machine.
conda-forge builds both Vina and Open Babel for every platform:

```bash
conda env create -f environment.yml
conda activate insilico-derm
pip install -e .
```

### Step 3 — Download the receptor structures

```bash
insilico-derm fetch-receptors --out data/receptors
```

This retrieves and prepares a real structure for every target in the skin panel from the RCSB
Protein Data Bank — 17 of the 18, since NOX4 has no experimental structure for the human protein
and is reported as an explicit skip. Downloads are cached, so running it again costs nothing.
Add `-t KEAP1,MMP9` to fetch only selected targets.

### Step 4 — Check the installation

```bash
insilico-derm doctor
```

Every dependency is listed with its version, what it is for, and — for anything missing — the
exact command that installs it. A clean result looks like this:

```
  [ok] rdkit            2026.9.3
  [ok] vina             AutoDock Vina v1.2.7
  [ok] obabel           Open Babel 3.1.0
  [--] gnina
       CNN-rescoring docking engine
       install: see https://github.com/gnina/gnina
```

`[ok]` is installed, `[!!]` is a missing requirement, `[--]` is a missing optional component.
GNINA is the one thing left manual: it is a large per-release CUDA-capable binary, and guessing a
build for your GPU would be worse than pointing you at the project's own instructions.

### Step 5 — Confirm it works

```bash
pytest -q                               # 264 tests, no network, no binaries needed
./examples/run_demo.sh                  # full demo bundle on the mock engine
```

### Troubleshooting

| Symptom | Cause and fix |
| --- | --- |
| `DockingError: vina binary not found` | Run `insilico-derm install-deps`, then `insilico-derm doctor` to confirm. |
| `pip install vina` fails on Boost headers | Expected — Vina is not pip-installable. Use `install-deps` or conda-forge. |
| `fetch-receptors` cannot reach the PDB | `files.rcsb.org` and `data.rcsb.org` must be reachable. Behind a firewall, download the entries manually and place them as `<TARGET_ID>.pdb`. |
| Scores look implausible and say `MOCK_DRY_RUN` | The mock engine is still selected. Pass `--engine vina`. |
| `ImportError: ... needs the 'ml' extra` | `pip install -e ".[ml]"`, or `".[all]"`. |

### What cannot be automated, and why

* **AutoDock Vina is downloaded, not pip-installed.** The `vina` package on PyPI is a source
  distribution that needs Boost headers and a C++ toolchain; on a clean machine `pip install vina`
  fails at the build step. The official release binary is statically linked and needs nothing.
* **Nothing is vendored into this package.** Vina (Apache-2.0), Open Babel (GPL-2.0) and Meeko
  (LGPL-2.1) are fetched from their own publishers at your request, so each stays under its own
  licence and none is relicensed by being bundled.
* **GNINA is not automated.** It is a large per-release CUDA-capable binary; `doctor` points at the
  project's own instructions instead of guessing a build for your GPU.
* **NOX4 has no experimental structure** for the human protein, so `fetch-receptors` reports it as
  a skip with the reason. A homology model has to be built and supplied separately — the package
  will not fabricate one.

Extras: `docking` (Open Babel, Meeko, structure helpers), `ml` (scikit-learn rescoring,
AUROC/PR-AUC), `reports` (scipy/statsmodels/matplotlib/seaborn/jinja2/pyarrow), `quantum`, `dev`.
The core package needs only numpy, pandas, pydantic, pyyaml, typer and RDKit.

---

## Receptor structures

```bash
insilico-derm fetch-receptors --out data/receptors              # the whole panel
insilico-derm fetch-receptors --out data/receptors -t KEAP1,MMP9  # selected targets
insilico-derm fetch-receptors --out data/receptors --keep-structural-waters
```

For each target this downloads the entry from the RCSB PDB (public domain, CC0), preferring the
PDB format and falling back to mmCIF for entries too large for it; pulls the real method,
resolution and R-free from the RCSB data API; cleans the structure, retaining any catalytic metal
named in the target's `site_residues`; locates the co-crystallised ligand so `box.mode:
ligand_centroid` has a genuine binding site; and writes `structure_provenance.csv` with a row per
target, skips and failures included.

Downloads are cached, so a repeat run makes no requests. On a first run the panel resolves like
this:

```
[ok] TNF_ALPHA      2AZ5    2.10 A  307      [ok] MMP1     966C   1.90 A  RS2
[ok] KEAP1          4L7B    2.41 A  1VV      [ok] MMP3     1CIZ   1.64 A  DPS
[ok] COX2           5KIR    2.70 A  COH      [ok] RARG     2LBD   2.06 A  REA
...
[sk] NOX4           no experimental structure for the human protein
17 prepared, 1 skipped, 0 failed
```

---

## Quickstart

```bash
# Everything, end to end, with the demo dataset and the mock engine (no binaries needed):
insilico-derm pipeline \
  --config configs/default.yaml \
  --ligands data/demo/ingredients.csv \
  --receptors data/demo/receptors \
  --assays data/demo/assays/hacat_elisa_demo.csv \
  --uv-epsilon data/demo/uv_epsilon_demo.csv \
  --out reports/demo-run

# Or stage by stage:
insilico-derm prep        --ligands data/demo/ingredients.csv --receptors data/demo/receptors --export-sdf
insilico-derm dock        --ligands data/demo/ingredients.csv --receptors data/demo/receptors --engine vina
insilico-derm rescore     --matrix reports/demo-run/tables/docking_affinity_matrix.csv
insilico-derm admet       --ligands data/demo/ingredients.csv
insilico-derm skin-pharma --ligands data/demo/ingredients.csv --receptors data/demo/receptors --concentration-um 50
insilico-derm safety      --ligands data/demo/ingredients.csv --uv-epsilon data/demo/uv_epsilon_demo.csv
insilico-derm report      --from-dir reports/demo-run

# The v0.2.0 stages:
insilico-derm prep-ion doctor                         # which speciation/rescoring paths exist here
insilico-derm prep-ion run    --ligands data/demo/ingredients.csv --charge-mode preserve_input
insilico-derm surface-film    --config configs/default.yaml       # film and conditioning
insilico-derm seepage         --ligands data/demo/ingredients.csv # 5-compartment permeation
insilico-derm benchmark redock     -r receptors/ -c configs/vina.yaml
insilico-derm benchmark enrichment --actives actives.csv --decoys library.csv -r receptors/

# Stage 2 - a second opinion about the poses Stage 1 liked (needs a real engine):
insilico-derm pipeline -l ligands.csv -r receptors/ -c configs/vina.yaml \
  --stage2 --rescoring vinardo --out reports/stage2-run

# Bring in external QSAR, Toxtree and the QSAR Toolbox (all off unless a path or port is given):
insilico-derm pipeline -l ligands.csv -r receptors/ -c configs/vina.yaml \
  --qsar opera=opera_out.csv,vega=vega_batch.csv \
  --toxtree-jar ~/tools/Toxtree-3.1.0.1851.jar --out reports/bridged-run

# Everything at once, with the charge state preserved and both polymer stages on:
insilico-derm pipeline -l ligands.csv -r receptors/ -c configs/vina.yaml \
  --charge-mode preserve_input --film --seepage --out reports/full-run

# The full three-stage funnel, every confirmation stage switched on:
insilico-derm pipeline -l ligands.csv -r receptors/ -c configs/v0_3_0_funnel.yaml \
  --out reports/funnel-run

# Hand a run's species to a tool that cannot be called from here, and read its answer back:
insilico-derm funnel export -l ligands.csv --target opera -o exports/for_opera.csv
insilico-derm funnel import -f opera_out.csv --source opera -o tables/qsar_predictions.csv

# Derive the confirmation axis, the claim gate and the matrices from a finished run:
insilico-derm funnel report -r reports/funnel-run/tables --minimum-confirmation STAGE3_CONFIRMED
```

`examples/run_demo.sh` runs the whole thing and prints the schema it produced.

### Using a real docking engine

```bash
insilico-derm install-deps                                     # once
insilico-derm fetch-receptors --out data/receptors             # once
insilico-derm pipeline --engine vina --ligands my_actives.csv --receptors data/receptors \
  --config configs/default.yaml --redock
```

A missing binary raises a `DockingError` that names the fix — it never silently falls back to the
mock engine. The engine looks on `PATH` first and then in `~/.insilico-derm/bin`, so a binary
installed by `install-deps` works without any shell configuration; set `docking.binary` in the
config to point somewhere else.

Real Vina output for three retinoids against two fetched structures, for comparison with the mock
scores the demo produces:

| Ingredient | Target | ΔG (kcal/mol) | Ki | LE | Key residues |
| --- | --- | --- | --- | --- | --- |
| Retinol | KEAP1 (4L7B) | −8.16 | 1.05 µM | 0.388 | Tyr334, Tyr572, Phe577, Ser363 |
| All-trans retinoic acid | KEAP1 (4L7B) | −8.01 | 1.34 µM | 0.364 | Tyr334, Tyr572, Phe577, Ser363 |
| All-trans retinoic acid | TNF-α (2AZ5) | −7.56 | 2.86 µM | 0.344 | Leu120, Gly121, Tyr59, Ser60 |
| Retinyl palmitate | KEAP1 (4L7B) | −6.78 | 10.81 µM | 0.178 | Arg415, Ala556, Tyr525, Ser555 |

Those are the real Kelch-domain and dimer-interface pockets, and ligand efficiency correctly
separates the retinoids from the much larger palmitate ester.

---

## What a run produces

Written under `--out`, deterministic for a given seed:

```
reports/demo-run/
├── report.md              # full narrative report, every table, every caveat
├── report.html            # same content, print/PDF-ready, sticky table headers
├── report_standalone.html # one self-contained file: every figure embedded, nothing to lose
├── manifest.json          # version, meta, artefact index, disclaimer, caveats
├── resolved_config.yaml   # the exact config the run used
├── tables/*.csv (+ .json, optional .parquet)
└── figures/*.png (or .svg)
```

### Tables (up to 40, depending on which stages are enabled)

| Table | What it answers |
| --- | --- |
| `structure_qc` | Resolution, R-free, chains, residues, waters/heteroatoms removed, retained cofactors, unmodelled-residue ranges, and the **exact grid box centre and dimensions** |
| `ligand_descriptors` | MW, cLogP, logD at pH 5.5 and 7.4, TPSA, HBD/HBA, rotors, MR, QED, Lipinski pass/fail with the violated criteria named, PAINS/Brenk hits |
| `docking_affinity_matrix` | ΔG, Ki (auto-scaled units), pKi, LE, LELP, LLE, ΔΔG vs positive control, pose spread, engine + version, box, interaction counts, ML rescore ± σ |
| `interaction_fingerprints` / `interaction_details` | Per-complex counts and every individual contact with distance and residue ID |
| `redocking_validation` | RMSD of the top-scored pose **and** of the best sampled pose vs the crystal pose, against the 2.0 Å criterion |
| `rescore_summary` | Split strategy, group counts, **leakage findings**, train/val/test RMSE, MAE, R², Spearman ρ and 95 % interval coverage |
| `admet_scorecard` | Absorption (Veber/Egan/Caco-2), distribution (BBB, PPB, Vd), metabolism (CYP liabilities, soft spots), excretion, Ames, carcinogenicity, hERG, hepatotoxicity, GHS acute-oral class — each with the rule that fired |
| `skin_penetration` | MW, cLogP, logD(5.5/7.4), TPSA, HBD/HBA, rotors, MR, **log Kp**, **J_ss**, **lag time**, SC/water partition, primary compartment, % per compartment, 500-Da flag |
| `marker_predictions` | Per ingredient × marker: C_eff, occupancy, **predicted % change with a 95 % interval**, contributing targets, best ΔG/Ki |
| `marker_calibration` | Fit of the surrogate against measured ELISA/DCFDA data: predictors used, predictors dropped for collinearity, R², adjusted R², RMSE, Spearman ρ, Pearson r |
| `dermo_cosmetic_master_summary` | `Ingredient │ MW │ cLogP │ logKp │ Primary Skin Layer │ Target (PDB) │ ΔG │ Ki │ LE │ Key Residues │ ΔROS % │ ΔTNF-α % │ ΔIL-6 % │ Provenance` |
| `safety_scorecard` | `Ingredient │ Irritation Tier │ DPRA Alert Domain │ Pre/Pro-Hapten Flag │ LLNA Potency Proxy │ Phototoxicity Alert │ Chromophore / SMARTS Trigger │ UV ε │ Overall Safety Flag │ Provenance` |
| `descriptive_statistics` | n, mean, SD, SEM, median, Q1/Q3, IQR, min/max, 95 % CI, CV % per target and per class |
| `statistical_comparisons` | Shapiro-Wilk p, Levene p, the test that was **chosen automatically**, statistic, raw and adjusted p, effect size |
| `posthoc_comparisons` | Tukey HSD with CIs, or pairwise Mann-Whitney with Holm, each corrected again across the family |
| `correlation_analysis` | Pearson r and Spearman ρ with bootstrap 95 % CIs, plus Lin's concordance coefficient |
| `classification_performance` | AUROC with bootstrap CI, PR-AUC and enrichment factors at 1/5/10 %, per target and for the best-across-panel consensus |
| `quantum_descriptors` | Dipole moment, polarisability, HOMO/LUMO, gap, chemical potential, hardness, softness, electrophilicity index ω |
| `scope_matrix` | Per species × stage: whether the stage applies, and if not, why not. The first table to read when a screen covers anything polymeric |
| `applicability_domain` | Entity class, whether it was declared or inferred, MW, formal charge, counted repeat units, and the per-stage verdict with its reason |
| `speciation_summary` / `ligand_speciation` | The ionisation state **actually docked**, the backend that decided it, the contributing groups with their pKa and fraction ionised, and whether the submitted state was overridden |
| `charge_collapse_audit` | Every prepared docking input with its content hash, declared formal charge and atom count. Two species with different declared charges sharing a hash is a failed run, not a result |
| `retained_poses` | Each pose carried into Stage 2 with the files kept for it, and the reason where an SDF could not be rebuilt |
| `orthogonal_rescoring` | The same pose scored by a second empirical function (Vinardo), the difference against the docking score, and the reason where a function could not be run |
| `pose_plausibility` | Per pose: the PoseBusters checks that ran, which failed, and whether any failure is disqualifying — a pose that interpenetrates its receptor can score well *because* of the overlap |
| `cnn_rescoring` | gnina `CNNscore` (pose confidence) and `CNNaffinity`, with `result_source` saying whether the value was computed here or came from a labelled stand-in |
| `solvated_rescoring` | Raw Vina ΔG beside the implicit-solvent recomputation, with the electrostatic and solvation terms separated and the difference between the two stated |
| `redock_benchmark` | Per target: the deposited ligand recovered, symmetry-aware RMSD of the top-scored and best pose, and a plain-language verdict — or the reason the target was skipped |
| `enrichment_benchmark` | AUROC, BEDROC (α = 20), EF@1/5/10 %, active and decoy counts, and the withholding reason where the set was too small to report |
| `external_dossiers` / `dossier_reconciliation` | Imported Derek, Sarah and QSAR Toolbox determinations, and where each agrees or disagrees with the local structural alert |
| `qsar_predictions` | Every imported external QSAR prediction with `qsar_source`, `qsar_model`, the value in the tool's own units, the applicability-domain flag and score, the reliability, and whether the two together let it support a claim. Out-of-domain rows are kept and flagged |
| `toxtree_cramer` | Cramer class per structure with the threshold of toxicological concern beside it, the rule text Toxtree gave, and whether the class came from running the jar or from a labelled stand-in |
| `qsar_toolbox_records` | OECD QSAR Toolbox categories, the analogues a read-across would rest on, the model call, and the domain answer kept as the sentence the Toolbox gave |
| `confirmation_levels` | Per ingredient-target row: `TRIAGE_ONLY`, `STAGE2_CONFIRMED`, `STAGE3_CONFIRMED` or `MEASURED`, with the evidence that earned it and the blockers that held it back. A separate axis from `PROVENANCE_TAGS`, which stays about origin |
| `funnel_summary` | How many rows reached each confirmation level, and what share of the run that is |
| `funnel_matrix` | Per species × stage: `reached`, `withheld`, `not_run` or `no_output`, with the reason. A stage whose tool was never installed, one that declined, and one that ran and produced nothing are three different facts |
| `provenance_matrix` | Which provenance tags each species actually carries, across every table the run wrote |
| `claim_gate` / `claim_gate_rules` | Per candidate claim: whether it is promoted, and **every** rule that blocks it with the rule's text — not just the first one found, because fixing one of three will not promote it |
| `cross_stage_calibration` | One row per calibratable model saying whether it was fitted against measured data, on how many paired observations, and against what. A model never calibrated gets a row too, marked `NOT_APPLICABLE` |
| `surface_film_scorecard` | Charge density (meq/g), amine protonated fraction, SC adsorption index, film continuity index, occlusivity tier, TEWL hypothesis band, PDI and co-formulation risk flags |
| `seepage_depth_profile` | log Kp, J_ss, lag time, percent of dose in each of the five compartments, seepage index, systemic clearance flag, mass-balance error, and the exclusion reason where the species is out of domain |
| `chi2_tests` | Per association: the contingency shape, n, the test that was used **and why**, statistic, dof, raw and FDR-adjusted p, effect size with its metric named, odds ratio with 95 % CI, minimum expected count and the fraction of cells below 5 |
| `chi2_residuals` | Observed and expected counts per cell with Pearson and standardised residuals — where the departure from independence actually sits |
| `run_warnings` | Every caution the run raised, in one place: surface-patch targets, out-of-domain species, charge collapses, systemic exposure flags, exact-test fallbacks |

### Figures

`ranked_affinity` · `score_distributions` · `docking_vs_rescore` · `admet_profile` ·
`redock_rmsd` · `interaction_summary` · **`skin_penetration_map`** ·
**`binding_energy_matrix`** · **`marker_modulation_panel`** · **`safety_alerts_heatmap`** ·
**`chi2_contingency_heatmap`** · **`surface_film_scorecard`** · **`seepage_depth_profile`**

`chi2_contingency_heatmap` shows observed against expected counts per cell, coloured by
standardised residual, with cells whose expected count falls below 5 hatched — those are the
cells where the chi-square approximation does not hold however large the residual looks.

Two of them, from the committed demo run described in
[Demo report](#demo-report) below:

**Ranked binding affinity** — each ingredient's best score across the whole target panel, sorted
by &Delta;G. Reference compounds carried in the library as controls are coloured separately, and
the dashed rule marks the strongest of them. All-*trans* retinoic acid tops the ranking at
&minus;11.55 kcal/mol, which is a useful sanity check rather than a discovery: it is the
endogenous ligand of RAR-&gamma;, one of the six targets, and the screen recovered it from a
24-compound library.

![Ranked binding affinity across the skin target panel](docs/figures/ranked_affinity.png)

**Skin-depth penetration map** — the predicted distribution of an applied dose across the four
compartments, from Potts&ndash;Guy log *K*p, logD at the pH of each layer and the 500 Dalton rule.
Reading it alongside the affinity plot is the point of the package. Palmitoyl tripeptide-1 and
retinyl palmitate are held almost entirely at the surface, and epigallocatechin gallate — the
strongest Keap1 binder in the run — is predicted to reach the dermis essentially not at all. A
compound can be the best binder in the panel and still never meet the cell type that expresses
its target.

![Predicted depth of penetration across skin compartments](docs/figures/skin_penetration_map.png)

---

## Demo report

The figures above are not illustrations. They come from a run committed to this repository, and
you can reproduce it exactly.

It screens the 24 demo ingredients — retinoids, ascorbates, tocopherol, niacinamide, panthenol,
polyphenols, withanolides, bakuchiol, a barrier peptide, and deliberately included reference
compounds such as dexamethasone, cinnamaldehyde, methylisothiazolinone and bergapten that the
safety screens are expected to flag — against experimentally
determined structures downloaded from the RCSB PDB, docked with **AutoDock Vina 1.2.7**. No mock
scores appear anywhere in it. Reproduce it with:

```bash
insilico-derm install-deps
insilico-derm fetch-receptors -t TNF_ALPHA,IL6,KEAP1,MMP1,TYROSINASE,RARG -o receptors
insilico-derm pipeline -c configs/vina.yaml -l data/demo/ingredients.csv \
  -r receptors -o reports/vina-demo -t TNF_ALPHA,IL6,KEAP1,MMP1,TYROSINASE,RARG
```

The 144 ligand&ndash;target dockings in that run produced no steric clashes, no pose without a
protein contact, and a shortest hydrogen bond of 2.43 Å. The strongest binder found for each
target was: RAR-&gamma; all-*trans* retinoic acid (&minus;11.55), Keap1 epigallocatechin gallate
(&minus;10.35) on the Tyr334/Tyr572 Kelch triad, MMP-1 quercetin (&minus;10.03) at the catalytic
His218, TNF-&alpha; withanolide A (&minus;9.34) at the Tyr59/Tyr119 dimer interface, IL-6
withanolide A (&minus;7.99), tyrosinase epigallocatechin gallate (&minus;7.29), all in
kcal&nbsp;mol⁻¹.

The run is deterministic given the same inputs, engine build and seed, and the report records the
engine version, the exact grid box for every target, and a provenance tag on every number.

**On runtime.** Expect roughly 15 to 20 minutes per target on four CPU cores. That figure is
dominated by one compound: Vina's search cost rises steeply with rotatable-bond count, so
Palmitoyl tripeptide-1, with 20 of them, takes about 14 minutes on its own while the other 23
ingredients finish in about 4 minutes between them. If you are iterating rather than producing a
final report, drop `exhaustiveness` to Vina's own default of 8 in `configs/vina.yaml`, which
roughly halves the time, or screen the large flexible compounds in a separate pass.

### Run it in the browser, with nothing installed

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NITS-IIMA/INSILICO-DERM/blob/main/examples/insilico_derm_colab_demo.ipynb)

[`examples/insilico_derm_colab_demo.ipynb`](examples/insilico_derm_colab_demo.ipynb) installs the
package, downloads the Vina binary and the receptor structures, runs the pipeline against real
structures, and displays the tables and every figure inline. There is a cell near the top for
pasting your own ingredient SMILES, and a cell at the end that zips the report bundle and
downloads it. A full pass takes roughly 15 minutes on a free Colab CPU runtime.

## The skin pharmacology module

### A. Penetration across skin depth

| Quantity | Relationship |
| --- | --- |
| Permeability coefficient | `log Kp [cm/h] = -2.7 + 0.71·logP - 0.0061·MW` (Potts & Guy, 1992) |
| Steady-state flux | `J_ss = Kp · C_vehicle` (Fick's first law) |
| Lag time | `t_lag = h²/(6D)`, `h = 20 µm`, `D` from `Kp = D·Km/h`, `log Km = 0.74·logP` |
| Size limit | **500 Dalton rule** (Bos & Meinardi, 2000) — above it the report states that an enhancer, encapsulation or fragmentation is required |
| logD | `logD = logP - log₁₀(1 + 10^(pH-pKa))` for acids, mirrored for bases, at pH 5.5 (surface) and 7.4 (viable layers) |

Compartments: `Surface/Occlusive` · `Stratum Corneum` · `Viable Epidermis` ·
`Papillary/Reticular Dermis`, with the cell types in each.

### B. Target panel

18 curated targets in `configs/skin_targets.yaml`, mapped **skin layer → cell type → process →
marker**, each with a PDB starting structure, annotated site residues and a positive control:

* Inflammation / cytokine — TNF-α (2AZ5), IL-6 (1P9M), IL-1β (2NVH), IKKβ (4KIK), NLRP3 (6NPY), COX-2 (5KIR)
* Oxidative stress / ROS — Keap1 (4L7B), xanthine oxidase (3NVY), NOX4 (homology-flagged)
* ECM & pigmentation — MMP-1 (966C), MMP-3 (1CIZ), MMP-9 (4H82), elastase (1HNE), hyaluronidase (1FCV), tyrosinase (2Y9X)
* Barrier & retinoid signalling — RAR-α (3KMR), RAR-γ (2LBD), PPAR-γ (2PRG)

### C. Marker modulation — two modes, never conflated

**Mode 1 — calibrated *in silico* surrogate (default).**

```
Ki = exp(ΔG/RT)                          T = 298.15 K, R = 1.987×10⁻³ kcal mol⁻¹ K⁻¹
C_eff = C_applied × (dose fraction in the compartment) × (compartment dilution factor)
θ = C_eff^n / (C_eff^n + Ki^n)           Hill occupancy
θ_total = 1 - Π(1 - θ_i)                 several targets per marker, independent action
Δmarker [%] = -E_max · θ_total           tagged PREDICTED_MODEL
```

Uncertainty comes from Monte Carlo over the docking score (σ = 1.5 kcal/mol by default, a
realistic Vina-family RMSE), reported as a 95 % interval. **No pg/mL or RFU is ever emitted.**

**Mode 2 — experimental calibration adapter.** Give it HaCaT/fibroblast ELISA (pg/mL) or DCFDA
(RFU) tables with their controls; it converts to % change, regresses the surrogate predictors on
the measurements, drops collinear predictors (log Ki is an exact transform of ΔG — passing both
is what makes naive fits return 10⁸-sized coefficients and a perfect R²), caps predictor count by
sample size, and reports R², adjusted R², RMSE and Spearman ρ.

### D. Cosmetic safety screens

* **Irritation / corrosion** — 10 structural alerts with activation guards (a plain fatty acid is
  not called corrosive; trifluoroacetic acid is) plus physicochemical rules, tiered
  `LOW_CONCERN` / `MODERATE_IRRITATION_ALERT` / `HIGH_CORROSION_ALERT` with the exact SMARTS or
  threshold recorded.
* **Sensitisation (AOP KE1 / DPRA proxy)** — 31 alerts across four mechanistic domains: Michael
  acceptors, SN2/SNAr electrophiles, Schiff-base formers, acyl-transfer agents; plus 8 pre-/
  pro-hapten alerts (catechols, aminophenols, PPD, allylic autoxidation, furans).
  **LLNA potency band** from domain reactivity × lipophilicity × electrophilicity proxy.
* **Phototoxicity** — 13 chromophore alerts (psoralens, benzophenones, anthraquinones,
  tetracyclines, fluoroquinolones, azo dyes, polyenes, stilbenes, phenothiazines, porphyrins),
  a conjugation-length rule set at the naphthalene level, measured UV ε against the
  **ICH S10 / OECD TG 432 cut-off (ε ≥ 1000 L mol⁻¹ cm⁻¹, 290–700 nm)**, and a HOMO–LUMO rule that
  fires **only** on genuine xtb/psi4 energies.

Behaviour against known benchmarks (covered by tests):

| Ingredient | Irritation | DPRA domain | LLNA proxy | Phototoxicity | Overall |
| --- | --- | --- | --- | --- | --- |
| Glycerin | LOW_CONCERN | none | Non-sensitiser | LOW_CONCERN | GREEN |
| Niacinamide | LOW_CONCERN | none | Non-sensitiser | LOW_CONCERN | GREEN |
| Cinnamaldehyde | MODERATE | Michael + Schiff | Strong | LOW_CONCERN | RED |
| Methylisothiazolinone | LOW_CONCERN | SN2/SNAr | Strong–Extreme | LOW_CONCERN | AMBER |
| DNCB | LOW_CONCERN | SN2/SNAr (×3) | Strong–Extreme | HIGH | RED |
| Bergapten | LOW_CONCERN | none (pre-hapten: furan) | Weak–Moderate | HIGH | AMBER |
| Retinol | MODERATE | none (pre-hapten: allylic) | Weak–Moderate | HIGH | RED |
| Quercetin, EGCG | LOW_CONCERN | none | Weak–Moderate | HIGH (measured ε) | AMBER |
| Tocopherol | LOW_CONCERN | none | Non-sensitiser | LOW_CONCERN | GREEN |
| Phenol, resorcinol | MODERATE | none | Non-sensitiser | LOW_CONCERN | AMBER |

Three guard rules keep that table honest, and each has a regression test:

* The **phenol** alert only escalates for small single-ring phenols (≤ 1 aromatic ring, MW ≤ 250),
  so phenol and resorcinol are flagged while quercetin, EGCG, hesperetin and tocopherol are not —
  polyphenols are the backbone of cosmetic antioxidants, and their real liabilities are caught by
  the pre-/pro-hapten screen instead.
* The **carboxylic acid** alert only escalates when the acid is activated to pKa ≲ 2 (α-halogen,
  α-sulfonyl, α-cyano), so trifluoroacetic acid is flagged while octanoic and ferulic acid are not by that rule (ferulic acid is still flagged as a simple phenol, which is structurally correct).
  The pattern matches the carboxylate as well as the acid, because standardisation at pH 7.4
  deprotonates it.
* **High lipophilicity** and **low molecular weight** are recorded as notes but do not escalate:
  tocopherol, squalane and plant oils are retained in the stratum corneum rather than irritant, and
  glycerin and urea are small rather than harmful.

---

## Ionic complexes, polyelectrolytes and what each stage can support

A biopolymer salt is a polydisperse polyelectrolyte paired with a small counter-ion. It has no
single structure, no single molecular weight, and no single protonation state. Screening it as
though it were one molecule produces numbers that look like everything else in the table and mean
nothing, so this package refuses to do that. Instead a salt is screened **component-resolved**.

The worked example below uses a cationic polysaccharide salt, since that is the hardest case — a
polycation whose charge is pH-dependent, paired with an acid that is itself ionisable — but the
same treatment applies to any polydisperse polyelectrolyte: chitosan, hyaluronate, alginate,
carrageenan, pectin, cationic cellulose derivatives, and any ingredient supplied as a salt rather
than as a single molecule.

| Species | What it stands for | What it supports |
| --- | --- | --- |
| Repeat unit, free base and ionised | one monomer unit of the chain | pocket occupancy of the monomer, nothing about the chain |
| Capped in-chain mimic | a unit with its linkages blocked, for a polysaccharide the anomeric position | chain context, still monomeric |
| Residual unmodified unit | the fraction the modification step left behind, e.g. undeacetylated *N*-acetyl units | the chemistry that survives incomplete substitution |
| DP2 dimer | the shortest real oligomer | a chain-length probe |
| Counter-ion, neutral and ionised | the counter-ion as supplied and as dissociated | the counter-ion's own target engagement |
| Reference anchors | known binders and a negative control | whether the setup recovers what it should |
| **The intact salt** | the ingredient as supplied | **film and conditioning only** |

Run them with an `entity_type` column in the ligand file (`small_molecule`, `counter_ion`,
`repeat_unit`, `oligomer`, `polyelectrolyte_salt`, `polymer`, `reference`). That declaration is
authoritative — a repeat unit is indistinguishable from an ordinary small molecule of the same
class by structure alone, so nothing but the declaration can tell them apart — and `tables/scope_matrix.csv` states,
per species and per stage, what the run is and is not entitled to say.

Both counter-ion forms are screened deliberately. AutoDock Vina's scoring function has no explicit
electrostatic or desolvation term and reads no partial charges, so docking the neutral and the
ionised form shows the size of that blind spot directly rather than leaving it implicit. Where the two scores
are identical, check `tables/charge_collapse_audit.csv` before reading anything into it: Open
Babel's `-p 7.4` re-assigns protonation and will have produced the same file twice.

```bash
# Keep the submitted ionisation state, and stop the run if two charge states collapse
insilico-derm pipeline -l ligands.csv -r receptors/ -c configs/vina.yaml \
    --charge-mode preserve_input

# What can actually be done in this environment
insilico-derm prep-ion doctor
```

---

## Surface film, conditioning and seepage

Two stages exist because a polymeric ingredient's declared function usually is not receptor
binding. Biopolymer salts are typically INCI-listed with purely physicochemical functions — film
forming, skin conditioning, antioxidant, hair fixing, humectancy — so a null receptor panel is not
evidence against them; it is evidence that the panel was the wrong instrument.

**`surface-film`** takes formulation inputs rather than molecular descriptors: the Mn/Mw
distribution and its PDI, degree of deacetylation, counter-ion chemistry, formulation pH, solids
loading and any UV-filter co-formulation. It returns charge density in meq/g, an electrostatic
adsorption proxy onto stratum-corneum lipids and keratin, a film-continuity index, an occlusivity
tier, a TEWL hypothesis band, and co-formulation risk flags for cationic and photoreactive
combinations. Everything is tagged `PREDICTED_FILM_MODEL`: it ranks candidate formulations against
one another and supports no target-mediated claim.

**`seepage`** models the applied dose across five compartments — surface/occlusive film, stratum
corneum depot, viable epidermis, papillary and reticular dermis, and a systemic/lymphatic sink —
and reports per-layer retention, a seepage index and a systemic clearance flag. Mass balance is
enforced to 1e-6 and the integration raises rather than returning a profile that has lost or
created dose. Species above 500 Da and polyelectrolytes are excluded with a stated reason, because
the Potts-Guy correlation is fitted on small neutral molecules and the intact barrier excludes
solutes far smaller than a polymer chain.

Both stages carry calibration hooks — Corneometer/Tewameter for the film, Franz-cell,
tape-stripping or confocal Raman for the seepage — and switch their provenance tag to
`CALIBRATED_ON_MEASURED_DATA` only once real pairs have been fitted.

---

## Validating the docking setup itself

A screen that has never been asked to reproduce a known answer has no error bar. Two benchmarks
are provided, and both withhold rather than estimate when the data cannot support a number.

```bash
# Can this grid box and this engine put the deposited ligand back where it was?
insilico-derm benchmark redock -r receptors/ -c configs/vina.yaml

# Does it rank known actives above property-matched decoys?
insilico-derm benchmark enrichment --actives actives.csv --decoys library.csv \
    -r receptors/ -c configs/vina.yaml
```

`benchmark redock` rebuilds each deposited ligand from the RCSB Chemical Component Dictionary
ideal SDF as a bond-order template — receptor preparation strips the co-crystal ligand, so there
is otherwise no reference pose to reproduce — re-docks it and reports symmetry-aware heavy-atom
RMSD for both the top-scored and the best retained pose. Apo structures and targets with no
deposited ligand are skipped with the reason, not scored.

`benchmark enrichment` matches decoys to actives on molecular weight, cLogP, rotatable bonds,
hydrogen-bond counts and formal charge, rejecting candidates too similar to an active, so that
enrichment cannot be won on size alone. It reports AUROC, BEDROC (α = 20) and EF at 1%, 5% and
10%, and withholds every metric below the minimum active count because those statistics on a
handful of actives are decided by which compounds happened to be included. Decoys must come from a
real compound library: generating them would measure the generator.

---

## External tools, licences and terms of use

| Tool | Licence | Notes |
| --- | --- | --- |
| **AutoDock Vina** | Apache-2.0 | Free for academic and commercial use. Adapter: `docking/external.py`. |
| **smina** | GPL-2.0 | Vina fork with custom scoring functions and SDF I/O. |
| **GNINA** | Apache-2.0 | Optional Stage 2 CNN pose scoring (`CNNscore`, `CNNaffinity`), adapter `docking/gnina.py`. Distributed as a GitHub release binary or a container image, not on PyPI or conda-forge, so this package neither installs nor fetches one: pass its path. A CUDA GPU is strongly recommended; `--no_gpu` works but is slow. |
| **Open Babel** | GPL-2.0 | Used only to convert PDB/SDF → PDBQT. Required by the Vina adapter. |
| **RDKit** | BSD-3-Clause | Core dependency. |
| **xtb (GFN2-xTB)** | LGPL-3.0 | Optional. Without it, electronic terms are explicitly tagged proxies. |
| **psi4** | LGPL-3.0 | Optional adapter hook. |
| **Glide, GOLD, MOE, ICM, CDOCKER** | Commercial | **Deliberately not wrapped.** Their licences restrict redistribution of embedded interfaces and they need a site licence. Run their own CLI and import the scores. |
| **ADMETlab 3.0, pkCSM, ProTox-3.0, SwissADME, Derek Nexus, VEGA** | Service / commercial terms | **Never called automatically.** Export a batch yourself, under that service's terms and rate limits, and merge it with `admet.importers.load_external_table` (columns are prefixed `ext_` and keep their source). |
| **PubChem / ZINC** | Public, with usage policies | `chem.io.fetch_pubchem_smiles` is opt-in and never used by the pipeline, CI or tests. Respect PubChem's ≤ 5 requests/second policy. |
| **PDB structures** | Public domain (CC0) | Downloaded on request by `fetch-receptors`, never redistributed here. `data/demo/receptors` contains synthetic fixtures only, generated by `scripts/make_demo_receptors.py`. |
| **Meeko** | LGPL-2.1 | Converts RDKit molecules straight to PDBQT, removing Open Babel from the ligand path, which is what preserves the submitted charge state. |
| **Dimorphite-DL** | Apache-2.0 | Optional protomer enumeration across a pH window. |
| **OpenMM, openff-toolkit** | MIT / Apache-2.0 | Optional implicit-solvent rescoring (GBn2). conda-forge. |
| **PoseBusters** | BSD-3-Clause | Optional Stage 2 pose plausibility: whether the pose is a molecule that could exist and whether it interpenetrates the receptor. Adapter `docking/pose_quality.py`. |
| **openmmforcefields** | MIT | Optional, and **not** a dependency of the `solvation` extra: its only PyPI release is a yanked source distribution, so it is conda-only. Without it, implicit-solvent rescoring runs for a ligand the Amber force field already types and names what is missing for any other. |
| **Schrödinger Epik / LigPrep** | Commercial (site licence) | **Not wrapped and not required.** Run them yourself and import the output with `prep_ion.adapters.import_epik_states`, which reads `r_epik_State_Penalty` and converts penalties to Boltzmann populations. Without a licence the built-in Henderson-Hasselbalch triage is used and the report says so. |
| **Molecular Discovery MoKa** | Commercial (site licence) | Same arrangement, via `import_moka_states`. |
| **Lhasa Derek Nexus / Sarah Nexus** | Commercial (site licence) | **Never called.** Their determinations are what an ICH M7 assessment rests on and this package's SMARTS screen is not; import an export with `admet.dossiers.import_derek` / `import_sarah` and the reconciliation table reports where the two disagree, in both directions. |
| **OPERA** | MIT / open data | **Importer only.** A compiled-MATLAB standalone needing the MATLAB Runtime, so it is run by the user and its prediction file imported by `safety_bridge.qsar.import_opera`, which reads `<E>_pred`, `AD_<E>`, `AD_index_<E>` and `Conf_index_<E>` as OPERA writes them. It has no skin-sensitisation endpoint. |
| **VEGA / VEGAHUB** | Free to use, **not open source** | **Importer only.** A Java application; its batch export is read by `safety_bridge.qsar.import_vega`, which takes VEGA's own assessment wording rather than re-deriving a verdict from the applicability-domain index. |
| **Toxtree** | GPL / open source | Run, not reimplemented, via `safety_bridge.toxtree`: `java -jar Toxtree-x.y.z.jar -n -i in.csv -o out.csv -m <plugin>`. Needs a JRE and the jar from https://toxtree.sourceforge.net/; nothing here downloads either. |
| **OECD QSAR Toolbox** | Free, registration required | Imported, not reimplemented: `admet.dossiers.import_qsar_toolbox` keeps the category and the analogues used for read-across, which carry more information than the endpoint call. A local Web API can also be queried directly with `safety_bridge.toolbox_api`, which ships only `/about/toolbox/version` as a verified route and treats the rest as configurable templates. |

### Where the open-source boundary falls

The open-source path is complete and is what runs by default: RDKit for cheminformatics, a curated
SMARTS/pKa table through Henderson-Hasselbalch for speciation, Meeko for charge-preserving PDBQT,
AutoDock Vina for docking and for Vinardo rescoring, PoseBusters for pose plausibility, optional
OpenMM for solvated rescoring, Toxtree for the Cramer class and the TTC tiering, OPERA for
physicochemical and acute-toxicity endpoints, scipy and statsmodels for the statistics. Nothing in that path needs a licence.

The commercial tools do two things the open-source path cannot. Epik and MoKa predict pKa with
trained models and report state penalties, where the built-in table is a triage rule over curated
functional groups and says so. Derek and Sarah carry curated expert knowledge bases with citable
reasoning, which is the form of evidence a safety assessor and a regulator accept; a structural
alert from this package is a screening proxy and is tagged `IN_SILICO_ALERT` precisely so it is
never mistaken for one. For both, this package imports rather than reimplements: reimplementing
them would produce something that resembles the accepted answer without being it, which is worse
than not having it. `insilico-derm prep-ion doctor` prints exactly which path is available here.

[`docs/open_source_vs_commercial.md`](docs/open_source_vs_commercial.md) sets this out stage by
stage: where the open-source path is at parity (pose geometry, orthogonal rescoring, plausibility
checks), where it is weaker (scoring functions, and free energy by a wide margin), and what a
licence buys that is not software at all — a validation dossier, somebody to answer for a
prediction, and a vocabulary an assessor already recognises. Read it before a claim, not after.

Network access happens in exactly three places, all of them explicit and user-initiated:
`install-deps` (PyPI and the AutoDock Vina release page), `fetch-receptors` (RCSB PDB, including
the Chemical Component Dictionary templates the redocking benchmark needs), and the
opt-in `chem.io.fetch_pubchem_smiles`. The pipeline, the test suite and CI make **no** network
requests — tests stub the HTTP layer, so CI never depends on a public service being up, and no
personal information is sent in any request.

---

## Reproducibility

* One `run.seed` seeds Python, NumPy and every stage; child seeds are derived deterministically
  from ligand and target names, so a single docking job reproduces outside the campaign.
* The resolved config and a manifest are written into every report bundle.
* Grid-box centres and dimensions are recorded for every target.
* `tests/test_reporting_pipeline.py::test_pipeline_is_reproducible` asserts that two runs with the
  same seed give identical scores.
* Demo receptor fixtures are regenerated and byte-compared in CI.

## Development

```bash
pip install -e ".[all]"
ruff check src tests scripts && mypy && pytest -q
```

264 tests, no network, no external binaries. CI runs lint, types, tests on Python 3.10–3.12, and a
full end-to-end demo report whose artefacts are asserted and uploaded.

`tests/test_v02_contracts.py` pins the behaviours that would let the pipeline publish a number
meaning something other than what the report says: charge-collapse detection and its failure
policy, speciation of already-ionised inputs, the `surface_film` polydispersity guard, seepage
mass balance and polyelectrolyte exclusion, the chi-square expected-count rule and its exact-test
fallback, declaration-over-inference in the applicability layer, and the blanking of out-of-domain
rows. Each one corresponds to a specific wrong output produced during development.

## How to cite

If this software contributes to work you publish, please cite it using the metadata in
[`CITATION.cff`](CITATION.cff):

```bibtex
@software{insilico_derm_2026,
  author  = {Nitin B.},
  title   = {insilico-derm: In Silico Molecular Docking, Dermo-Cosmetic Skin-Layer
             Pharmacology and Cosmetic Safety Profiling},
  version = {0.1.0},
  year    = {2026},
  url     = {https://github.com/NITS-IIMA/INSILICO-DERM},
  note    = {MIT License}
}
```

Please also cite the underlying methods you relied on. `CITATION.cff` carries the full structured
list with DOIs; the references below are grouped by the part of the pipeline that implements them.

### References

**Docking, scoring and interaction analysis**

1. Trott, O. & Olson, A. J. (2010). AutoDock Vina: improving the speed and accuracy of docking
   with a new scoring function, efficient optimization, and multithreading. *J. Comput. Chem.*
   **31**(2), 455–461. [doi:10.1002/jcc.21334](https://doi.org/10.1002/jcc.21334)
2. Eberhardt, J., Santos-Martins, D., Tillack, A. F. & Forli, S. (2021). AutoDock Vina 1.2.0: new
   docking methods, expanded force field, and Python bindings. *J. Chem. Inf. Model.* **61**(8),
   3891–3898. [doi:10.1021/acs.jcim.1c00203](https://doi.org/10.1021/acs.jcim.1c00203)
3. Koes, D. R., Baumgartner, M. P. & Camacho, C. J. (2013). Lessons learned in empirical scoring
   with smina from the CSAR 2011 benchmarking exercise. *J. Chem. Inf. Model.* **53**(8),
   1893–1904. [doi:10.1021/ci300604z](https://doi.org/10.1021/ci300604z)
4. McNutt, A. T. *et al.* (2021). GNINA 1.0: molecular docking with deep learning.
   *J. Cheminform.* **13**, 43.
   [doi:10.1186/s13321-021-00522-2](https://doi.org/10.1186/s13321-021-00522-2)
5. O'Boyle, N. M. *et al.* (2011). Open Babel: an open chemical toolbox. *J. Cheminform.* **3**,
   33. [doi:10.1186/1758-2946-3-33](https://doi.org/10.1186/1758-2946-3-33)
6. Salentin, S. *et al.* (2015). PLIP: fully automated protein–ligand interaction profiler.
   *Nucleic Acids Res.* **43**(W1), W443–W447.
   [doi:10.1093/nar/gkv315](https://doi.org/10.1093/nar/gkv315) — the geometric cut-offs used in
   `docking/interactions.py`.
7. Burley, S. K. *et al.* (2021). RCSB Protein Data Bank. *Nucleic Acids Res.* **49**(D1),
   D437–D451. [doi:10.1093/nar/gkaa1038](https://doi.org/10.1093/nar/gkaa1038) — the source used
   by `fetch-receptors`.

**Skin permeation and the dermo-cosmetic layer**

8. Potts, R. O. & Guy, R. H. (1992). Predicting skin permeability. *Pharm. Res.* **9**(5),
   663–669. [doi:10.1023/A:1015810312465](https://doi.org/10.1023/A:1015810312465) — the
   log K_p correlation in `skin_pharma/penetration.py`.
9. Cleek, R. L. & Bunge, A. L. (1993). A new method for estimating dermal absorption from chemical
   exposure. *Pharm. Res.* **10**(4), 497–506.
   [doi:10.1023/A:1018981515480](https://doi.org/10.1023/A:1018981515480) — the
   stratum-corneum partition coefficient used in the lag-time proxy.
10. Bos, J. D. & Meinardi, M. M. H. M. (2000). The 500 Dalton rule for the skin penetration of
    chemical compounds and drugs. *Exp. Dermatol.* **9**(3), 165–169.
    [doi:10.1034/j.1600-0625.2000.009003165.x](https://doi.org/10.1034/j.1600-0625.2000.009003165.x)
11. Mitragotri, S. (2003). Modeling skin permeability to hydrophilic and hydrophobic solutes based
    on four permeation pathways. *J. Control. Release* **86**(1), 69–92.
    [doi:10.1016/S0168-3659(02)00321-8](https://doi.org/10.1016/S0168-3659(02)00321-8)
12. Mitragotri, S. *et al.* (2011). Mathematical models of skin permeability: an overview.
    *Int. J. Pharm.* **418**(1), 115–129.
    [doi:10.1016/j.ijpharm.2011.02.023](https://doi.org/10.1016/j.ijpharm.2011.02.023)

**Pharmacodynamic surrogate and affinity metrics**

13. Hill, A. V. (1910). The possible effects of the aggregation of the molecules of haemoglobin on
    its dissociation curves. *J. Physiol.* **40**, iv–vii.
    [doi:10.1113/jphysiol.1910.sp001386](https://doi.org/10.1113/jphysiol.1910.sp001386) — the
    occupancy model in `skin_pharma/markers.py`.
14. Cheng, Y.-C. & Prusoff, W. H. (1973). Relationship between the inhibition constant and the
    concentration of inhibitor which causes 50 per cent inhibition. *Biochem. Pharmacol.*
    **22**(23), 3099–3108.
    [doi:10.1016/0006-2952(73)90196-2](https://doi.org/10.1016/0006-2952%2873%2990196-2)
15. Hopkins, A. L. *et al.* (2014). The role of ligand efficiency metrics in drug discovery.
    *Nat. Rev. Drug Discov.* **13**, 105–121.
    [doi:10.1038/nrd4163](https://doi.org/10.1038/nrd4163)
16. Bliss, C. I. (1939). The toxicity of poisons applied jointly. *Ann. Appl. Biol.* **26**(3),
    585–615. [doi:10.1111/j.1744-7348.1939.tb06990.x](https://doi.org/10.1111/j.1744-7348.1939.tb06990.x)
    — the independent-action combination rule for multi-target occupancy.

**Physicochemical gating and structural alerts**

17. Lipinski, C. A. *et al.* (1997). Experimental and computational approaches to estimate
    solubility and permeability. *Adv. Drug Deliv. Rev.* **23**(1–3), 3–25.
    [doi:10.1016/S0169-409X(96)00423-1](https://doi.org/10.1016/S0169-409X%2896%2900423-1)
18. Ghose, A. K., Viswanadhan, V. N. & Wendoloski, J. J. (1999). A knowledge-based approach in
    designing combinatorial or medicinal chemistry libraries. *J. Comb. Chem.* **1**(1), 55–68.
    [doi:10.1021/cc9800071](https://doi.org/10.1021/cc9800071) — the molar-refractivity window.
19. Baell, J. B. & Holloway, G. A. (2010). New substructure filters for removal of pan assay
    interference compounds (PAINS). *J. Med. Chem.* **53**(7), 2719–2740.
    [doi:10.1021/jm901137j](https://doi.org/10.1021/jm901137j)
20. Brenk, R. *et al.* (2008). Lessons learnt from assembling screening libraries for drug
    discovery for neglected diseases. *ChemMedChem* **3**(3), 435–444.
    [doi:10.1002/cmdc.200700139](https://doi.org/10.1002/cmdc.200700139)

**Skin sensitisation, irritation and phototoxicity**

21. Gerberick, G. F. *et al.* (2004). Development of a peptide reactivity assay for screening
    contact allergens. *Toxicol. Sci.* **81**(2), 332–343.
    [doi:10.1093/toxsci/kfh213](https://doi.org/10.1093/toxsci/kfh213) — the DPRA basis for the
    electrophilic domains in `configs/safety_alerts.yaml`.
22. Aptula, A. O. & Roberts, D. W. (2006). Mechanistic applicability domains for non-animal-based
    prediction of toxicological end points. *Chem. Res. Toxicol.* **19**(8), 1097–1105.
    [doi:10.1021/tx0601004](https://doi.org/10.1021/tx0601004) — the four mechanistic domains.
23. Gerberick, G. F. *et al.* (2005). Compilation of historical local lymph node data for
    evaluation of skin sensitization alternative methods. *Dermatitis* **16**(4), 157–202.
    [doi:10.2310/6620.2005.05040](https://doi.org/10.2310/6620.2005.05040) — the EC3 potency
    bands.
24. Henry, B., Foti, C. & Alsante, K. (2009). Can light absorption and photostability data be used
    to assess the photosafety risks in patients for a new drug molecule?
    *J. Photochem. Photobiol. B* **96**(1), 57–62.
    [doi:10.1016/j.jphotobiol.2009.04.005](https://doi.org/10.1016/j.jphotobiol.2009.04.005) —
    the ε ≥ 1000 L·mol⁻¹·cm⁻¹ triage threshold.
25. OECD (2024). *Test No. 442C: In Chemico Skin Sensitisation.* OECD Publishing.
    [doi:10.1787/9789264229709-en](https://doi.org/10.1787/9789264229709-en)
26. OECD (2021). *Test No. 439: In Vitro Skin Irritation — Reconstructed Human Epidermis Test
    Method.* OECD Publishing.
    [doi:10.1787/9789264242845-en](https://doi.org/10.1787/9789264242845-en)
27. OECD (2019). *Test No. 432: In Vitro 3T3 NRU Phototoxicity Test.* OECD Publishing.
    [doi:10.1787/9789264071162-en](https://doi.org/10.1787/9789264071162-en)

**Statistics and machine learning**

28. Benjamini, Y. & Hochberg, Y. (1995). Controlling the false discovery rate. *J. R. Stat. Soc. B*
    **57**(1), 289–300.
    [doi:10.1111/j.2517-6161.1995.tb02031.x](https://doi.org/10.1111/j.2517-6161.1995.tb02031.x)
29. Shapiro, S. S. & Wilk, M. B. (1965). An analysis of variance test for normality.
    *Biometrika* **52**(3–4), 591–611.
    [doi:10.1093/biomet/52.3-4.591](https://doi.org/10.1093/biomet/52.3-4.591) — the normality
    check that selects parametric or non-parametric tests.
30. Lin, L. I-K. (1989). A concordance correlation coefficient to evaluate reproducibility.
    *Biometrics* **45**(1), 255–268. [doi:10.2307/2532051](https://doi.org/10.2307/2532051)
31. Bemis, G. W. & Murcko, M. A. (1996). The properties of known drugs. 1. Molecular frameworks.
    *J. Med. Chem.* **39**(15), 2887–2893.
    [doi:10.1021/jm9602928](https://doi.org/10.1021/jm9602928) — the scaffold split used to
    prevent leakage in ML rescoring.
32. Lakshminarayanan, B., Pritzel, A. & Blundell, C. (2017). Simple and scalable predictive
    uncertainty estimation using deep ensembles. *NeurIPS* **30**. — the ensemble uncertainty
    approach in `ml/rescore.py`.
33. RDKit: open-source cheminformatics. <https://www.rdkit.org/>
34. Seabold, S. & Perktold, J. (2010). statsmodels: econometric and statistical modeling with
    Python. <https://www.statsmodels.org/>

## License

MIT — see [LICENSE](LICENSE). Copyright (c) 2026 Nitin B. (IIMA).
