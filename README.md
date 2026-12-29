# insilico-derm

**AI-assisted *in silico* molecular docking, dermo-cosmetic skin-layer pharmacology, ADME/T &
cosmetic safety profiling, with automated statistical reporting.**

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
├── README.md  CONTRIBUTING.md  LICENSE  .gitignore
├── .github/workflows/ci.yml        # ruff + mypy + pytest (3.10-3.12) + end-to-end demo report
├── configs/
│   ├── default.yaml                # the whole run, validated by pydantic
│   ├── skin_targets.yaml           # 18 targets: skin layer -> cell type -> process -> marker
│   └── safety_alerts.yaml          # irritation / DPRA / pre-pro-hapten / LLNA / phototox rules
├── data/demo/
│   ├── ingredients.csv             # 24 cosmetic actives, controls and benchmark sensitisers
│   ├── receptors/*.pdb             # tiny synthetic receptor fixtures (no network in CI)
│   ├── assays/hacat_elisa_demo.csv # HaCaT/HDF ELISA + DCFDA table for calibrated mode
│   └── uv_epsilon_demo.csv         # measured UV-Vis molar extinction coefficients
├── environment.yml                 # conda env incl. AutoDock Vina + Open Babel binaries
├── docs/protocol.md                # the scientific protocol, equation by equation
├── examples/run_demo.sh            # one-command end-to-end demo
├── scripts/make_demo_receptors.py  # deterministic fixture generator (--check verifies)
├── src/insilico_derm/
│   ├── config.py                   # pydantic models for every stage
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
│   │   └── runner.py               # ligand x target campaign orchestration
│   ├── ml/                         # features, scaffold splits + leakage report, ensemble rescore
│   ├── admet/                      # offline rule-based ADME/T + third-party import adapters
│   ├── skin_pharma/
│   │   ├── penetration.py          # Potts-Guy log Kp, J_ss, lag time, compartment tiers
│   │   ├── targets.py              # the curated skin target panel
│   │   ├── markers.py              # Hill surrogate + experimental calibration adapter
│   │   ├── safety.py               # irritation, DPRA, LLNA, phototoxicity screens
│   │   └── quantum.py              # RDKit proxies + optional xtb/psi4 frontier orbitals
│   ├── stats/                      # descriptives, assumption-driven tests, correlation/AUROC
│   ├── reporting/                  # tables, 10 publication figures, Markdown/HTML bundle
│   ├── pipeline.py                 # prep -> dock -> rescore -> admet -> skin -> safety -> report
│   ├── deps.py                     # dependency discovery + Vina/Open Babel bootstrapping
│   └── cli.py                      # typer CLI: 11 subcommands
└── tests/                          # 141 tests, no network, no external binaries
```

### Design rationale

1. **Provenance is a first-class column, not a footnote.** Every row carries a tag —
   `DOCKED`, `MOCK_DRY_RUN`, `PREDICTED_MODEL`, `PREDICTED_RULE_BASED`, `PREDICTED_PROXY`,
   `IN_SILICO_ALERT`, `MEASURED_IN_VITRO`, `CALIBRATED_ON_MEASURED_DATA` — and the report prints
   the legend. A reader can always tell a measurement from a model from a mock.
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

---

## Installation

### One command, everything included

```bash
git clone https://github.com/NITS-IIMA/insilico-derm.git
cd insilico-derm
python -m venv .venv && source .venv/bin/activate
pip install -e ".[all]"

insilico-derm install-deps     # AutoDock Vina + Open Babel + Meeko
insilico-derm fetch-receptors --out data/receptors   # 17 real PDB structures
insilico-derm doctor           # confirm everything is in place
```

That is the whole setup. `install-deps` pip-installs Open Babel and Meeko as prebuilt wheels and
downloads the official statically linked AutoDock Vina binary into `~/.insilico-derm/bin`, which
the pipeline finds without you touching `PATH`. `fetch-receptors` downloads and prepares a real
receptor for every target in the skin panel. `doctor` prints what is present, what is missing,
what each one is for, and the exact command that installs it.

### Alternative: conda, which covers every platform

```bash
conda env create -f environment.yml
conda activate insilico-derm
pip install -e .
```

Use this on Windows or Apple Silicon: `install-deps` downloads a static Vina binary, and the
Scripps CCSB publishes one only for Linux and Intel macOS. conda-forge builds Vina and Open Babel
for all platforms, so `environment.yml` is the universal route. `doctor` tells you which applies
to your machine rather than making you guess.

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
├── manifest.json          # version, meta, artefact index, disclaimer, caveats
├── resolved_config.yaml   # the exact config the run used
├── tables/*.csv (+ .json, optional .parquet)
└── figures/*.png (or .svg)
```

### Tables (23 in the demo run)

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

### Figures

`ranked_affinity` · `score_distributions` · `docking_vs_rescore` · `admet_profile` ·
`redock_rmsd` · `interaction_summary` · **`skin_penetration_map`** ·
**`binding_energy_matrix`** · **`marker_modulation_panel`** · **`safety_alerts_heatmap`**

---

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

## External tools, licences and terms of use

| Tool | Licence | Notes |
| --- | --- | --- |
| **AutoDock Vina** | Apache-2.0 | Free for academic and commercial use. Adapter: `docking/external.py`. |
| **smina** | GPL-2.0 | Vina fork with custom scoring functions and SDF I/O. |
| **GNINA** | Apache-2.0 | Adds CNN pose scoring; a CUDA GPU is strongly recommended. |
| **Open Babel** | GPL-2.0 | Used only to convert PDB/SDF → PDBQT. Required by the Vina adapter. |
| **RDKit** | BSD-3-Clause | Core dependency. |
| **xtb (GFN2-xTB)** | LGPL-3.0 | Optional. Without it, electronic terms are explicitly tagged proxies. |
| **psi4** | LGPL-3.0 | Optional adapter hook. |
| **Glide, GOLD, MOE, ICM, CDOCKER** | Commercial | **Deliberately not wrapped.** Their licences restrict redistribution of embedded interfaces and they need a site licence. Run their own CLI and import the scores. |
| **ADMETlab 3.0, pkCSM, ProTox-3.0, SwissADME, Derek Nexus, VEGA** | Service / commercial terms | **Never called automatically.** Export a batch yourself, under that service's terms and rate limits, and merge it with `admet.importers.load_external_table` (columns are prefixed `ext_` and keep their source). |
| **PubChem / ZINC** | Public, with usage policies | `chem.io.fetch_pubchem_smiles` is opt-in and never used by the pipeline, CI or tests. Respect PubChem's ≤ 5 requests/second policy. |
| **PDB structures** | Public domain (CC0) | Downloaded on request by `fetch-receptors`, never redistributed here. `data/demo/receptors` contains synthetic fixtures only, generated by `scripts/make_demo_receptors.py`. |
| **Meeko** | LGPL-2.1 | Converts RDKit molecules straight to PDBQT, removing Open Babel from the ligand path. |

Network access happens in exactly three places, all of them explicit and user-initiated:
`install-deps` (PyPI and the AutoDock Vina release page), `fetch-receptors` (RCSB PDB), and the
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

141 tests, no network, no external binaries. CI runs lint, types, tests on Python 3.10–3.12, and a
full end-to-end demo report whose artefacts are asserted and uploaded.

## Citation

```bibtex
@software{insilico_derm,
  title  = {insilico-derm: AI-assisted in silico docking and dermo-cosmetic skin-layer pharmacology},
  year   = {2026},
  url    = {https://github.com/NITS-IIMA/insilico-derm},
  note   = {MIT License}
}
```

Please also cite the methods you relied on: AutoDock Vina (Trott & Olson 2010; Eberhardt et al.
2021), GNINA (McNutt et al. 2021), RDKit, Potts & Guy (1992), Bos & Meinardi (2000),
Baell & Holloway (2010) for PAINS, and the relevant OECD test guidelines.

## License

MIT — see [LICENSE](LICENSE).
