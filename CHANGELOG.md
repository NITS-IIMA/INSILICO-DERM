# Changelog

All notable changes to `insilico-derm` are documented here. This project adheres to
[Semantic Versioning](https://semver.org/).

## [0.1.0] — 2026-12-30

First public release. Ships with the descriptor-based `mock` docking engine enabled by default so
that continuous integration, the test suite and the demo report run reproducibly without any
external binary. **Demo output is not a scientific result** — see the warning at the top of the
README.

### Fixed

Both of the following affected real docking engines only. The `mock` engine writes neither
AutoDock atom types nor explicit hydrogens, so the test suite and the demo report could not
expose them; they were found by auditing a real AutoDock Vina run against experimental
structures, and both now have regression tests.

- **AutoDock atom types are normalised to element symbols when parsing PDBQT.** A pose written by
  Vina or Meeko types an aromatic carbon `A`, an acceptor oxygen `OA`, a donor nitrogen `NA` and
  a polar hydrogen `HD`. Passing those tokens on as elements made every oxygen in a real docked
  pose invisible to hydrogen-bond detection and every aromatic carbon invisible to hydrophobic
  contact detection, since neither matches `O` or `C`.
- **Hydrogens are excluded from the steric-clash test.** The 2.2 Å cutoff describes heavy atoms.
  A donated hydrogen sits 1.8–2.2 Å from the acceptor it donates to, which is the hydrogen bond
  itself; applying the heavy-atom cutoff to it reported roughly a third of genuine Vina poses as
  clashing, every one of them because of a hydrogen bond behaving exactly as it should.

### Added

- **Structure acquisition and preparation.** PDB and mmCIF parsing with an explicit water and
  cofactor policy: crystallisation junk removed by a curated list, ordered structural waters
  retained on request (B-factor ≤ 30 Å², occupancy ≥ 0.99), catalytic metals kept by name,
  alternate locations resolved, and a QC record carrying method, resolution, R-free and
  unmodelled-residue ranges per chain.
- **Automatic receptor retrieval.** `insilico-derm fetch-receptors` downloads and prepares a real
  structure for every target in the skin panel from the RCSB PDB, reading method, resolution and
  R-free from the data API and locating each co-crystal ligand for grid-box placement. Downloads
  are cached. Targets without an experimental human structure are reported as explicit skips.
- **Installation from PyPI.** `pip install insilico-derm` is sufficient to run the package: the
  configuration files and a starter ingredient list are shipped inside the wheel, and
  `insilico-derm demo-data` writes them into a working directory, so no repository checkout is
  needed. Configuration paths resolve to the bundled copies when they are not present on disk, and
  a file that is present always takes precedence over the bundled one. Releases are published
  through PyPI Trusted Publishing, so no API token is stored anywhere.
- **Browser demo.** `examples/insilico_derm_colab_demo.ipynb` runs the whole pipeline on Google
  Colab against real RCSB structures with the real AutoDock Vina engine, and renders every table
  and figure inline.
- **Dependency bootstrap.** `insilico-derm install-deps` pip-installs Open Babel and Meeko as
  prebuilt wheels and downloads the official statically linked AutoDock Vina binary, validating it
  before use. `insilico-derm doctor` reports every dependency, what it is for, and the exact
  command that installs it. `environment.yml` covers Windows and Apple Silicon through conda-forge.
- **Physicochemical and drug-likeness gate.** Full descriptor block, QED, Crippen logP and molar
  refractivity, logD at skin-surface pH 5.5 and viable-layer pH 7.4 by Henderson–Hasselbalch,
  Lipinski Rule of Five with the Ghose molar-refractivity extension reported separately, and
  PAINS/Brenk/NIH structural alerts.
- **Grid definition.** Explicit coordinates, co-crystal ligand centroid, annotated site residues,
  or a LIGSITE-style automated cavity scan. The exact centre, dimensions, provenance and lining
  residues are recorded for every box so a run can be reproduced.
- **Modular docking.** One engine interface with AutoDock Vina, smina and GNINA adapters plus the
  deterministic `mock` engine. Pose parsing from PDBQT and SDF, PLIP-style interaction
  fingerprints with exact interacting residue identifiers, symmetry-corrected RMSD, and redocking
  validation against crystallographic poses.
- **Affinity metrics.** Theoretical Kᵢ from ΔG at 298.15 K, pKᵢ, ligand efficiency, LELP, ΔΔG
  against a per-target positive control, and LLE — the last emitted only when measured potency is
  supplied, never derived from a docking score.
- **Machine-learning rescoring.** Scaffold and ligand-grouped splits with an explicit leakage
  audit, bootstrap-ensemble regression reporting epistemic and residual uncertainty, and a
  self-consistency mode that warns loudly when no measured labels exist.
- **ADME/T layer.** Descriptor-based absorption, distribution, metabolism and excretion estimates,
  each with the basis it was derived from, plus Ames, carcinogenicity, hERG and hepatotoxicity
  structural alerts and an acute oral toxicity class. Importers merge external predictor output
  under an `ext_` prefix that keeps its source.
- **Dermo-cosmetic skin-layer pharmacology.** Potts–Guy log K_p, steady-state flux and a lag-time
  proxy, distribution across surface film, stratum corneum, viable epidermis and papillary or
  reticular dermis, and explicit flags for the 500 Dalton barrier and for high TPSA, HBD count and
  rotatable-bond count. An 18-target panel maps skin layer to cell type to biological process
  across the cytokine, oxidative-stress and barrier or retinoid axes.
- **Marker modulation engine.** A Hill occupancy surrogate turning theoretical Kᵢ and
  layer-adjusted effective concentration into predicted percentage change in ROS, TNF-α, IL-6,
  IL-1β and MMP-1, with Monte Carlo 95 % uncertainty intervals and a `PREDICTED_MODEL` tag. A
  second mode calibrates against measured HaCaT or fibroblast ELISA and DCFDA tables, reporting
  R², adjusted R², RMSE and Spearman ρ together with an automatic reliability verdict.
- **Cosmetic safety screens.** Tiered irritation and corrosion alerts informed by OECD TG
  404/439/431 read-across, DPRA key-event alerts across the four mechanistic domains with
  pre- and pro-hapten flags and an LLNA EC3 potency band, and phototoxicity chromophore rules with
  the ICH S10 and OECD TG 432 ε ≥ 1000 L·mol⁻¹·cm⁻¹ triage cutoff when measured UV-Vis data is
  supplied. Every output is tagged `IN_SILICO_ALERT` and never presented as a clearance.
- **Statistics.** Shapiro–Wilk and Levene checks selecting parametric or non-parametric tests
  automatically, Welch t-test and ANOVA with Tukey HSD, Mann–Whitney U and Kruskal–Wallis with
  Holm-corrected pairwise tests, Benjamini–Hochberg and Bonferroni correction, effect sizes with
  bootstrap confidence intervals, Pearson and Spearman correlation with Lin's concordance
  coefficient, and AUROC, PR-AUC and enrichment factors when actives and decoys are supplied.
- **Reporting.** A deterministic bundle per run: Markdown and single-document HTML reports, CSV,
  Parquet and JSON tables, nine publication-ready figures, a resolved configuration file and a
  manifest. The Dermo-Cosmetic Master Summary and the Cosmetic Safety Scorecard are emitted in
  both CSV and Markdown.
- **Command-line interface.** `prep`, `dock`, `rescore`, `admet`, `skin-pharma`, `safety`,
  `report`, `pipeline`, `doctor`, `install-deps` and `fetch-receptors`, all config-driven with
  deterministic seeding.
- **Testing and CI.** 215 tests, including 31 contract tests that assert pose physics and table
  schema. All network access is stubbed, so the suite touches no public service. GitHub Actions
  runs lint, type checking and tests on Python 3.10–3.12 and verifies the end-to-end demo report.

### Known limitations

- The demo runs on the mock engine against synthetic receptor fixtures. Its ΔG values have no
  physical meaning and are labelled `MOCK_DRY_RUN` throughout.
- Redocking validation requires a genuine crystallographic co-crystal ligand, so the demo logs an
  explanatory skip rather than reporting an RMSD.
- NOX4 has no experimental structure for the human protein; a homology model must be supplied.
- AutoDock Vina cannot be installed from PyPI, because the source distribution requires Boost and
  a C++ toolchain. On Windows and Apple Silicon, where no official static binary is published,
  install it from conda-forge.
