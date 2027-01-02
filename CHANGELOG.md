# Changelog

All notable changes to `insilico-derm` are documented here. This project adheres to
[Semantic Versioning](https://semver.org/).

## [0.3.0] — 2027-01-02

This release adds no new prediction. It adds the accounting that says which of the existing
predictions a claim is allowed to rest on, and it mostly works by refusing.

### Added

- **The confirmation axis (`tables/confirmation_levels.csv`).** Every ingredient-target row now
  carries a `confirmation_level` of `TRIAGE_ONLY`, `STAGE2_CONFIRMED`, `STAGE3_CONFIRMED` or
  `MEASURED`, alongside the evidence that earned it and the blockers that held it back. This is a
  **separate axis from `PROVENANCE_TAGS`**, which stays about origin only. A docked row needs to
  say both "this came from Vina" and "nothing has confirmed it", and one tag per row cannot say
  both; conflating them is how a triage number acquires the authority of a measurement.
  - `STAGE2_CONFIRMED` requires *both* a second scoring function agreeing within
    `funnel.agreement_kcal_mol` *and* a pose PoseBusters accepts. Agreement on an impossible
    geometry is two functions making the same mistake.
  - `STAGE3_CONFIRMED` is keyed by **ligand, not by pair**: a QSAR prediction is about a structure,
    not about a receptor, so it cannot confirm one target and not another.
  - `MEASURED` is unreachable by computing anything, and it is also endpoint-specific: it needs
    a measured affinity **for that pair**. A measured marker ELISA, TEWL reading or Franz-cell
    flux is recorded in the evidence column as a cross-reference and deliberately does not raise
    the level, because it measures what the ingredient does rather than whether it binds this
    receptor. On the demo run that distinction is the difference between 0 rows at `MEASURED`
    and 37.5 % of them.
- **The claim gate (`tables/claim_gate.csv`, `tables/claim_gate_rules.csv`).** Seven rules, G1 to
  G7, each with its requirement written out, evaluated against every row — and every rule is
  evaluated, not short-circuited, so the table names *all* the reasons a claim is blocked rather
  than the first one found. G6 is the one that matters most here: a polymer or a polyelectrolyte
  salt supports no receptor claim at all, whatever any component of it scored. G7 is a standing
  condition stated once, not a per-row verdict.
- **The funnel matrix (`tables/funnel_matrix.csv`) and the provenance matrix.** Fourteen stages by
  species, each cell one of `reached`, `withheld`, `not_run` or `no_output`. The difference between
  those four is the point of the table: a stage whose tool was never installed, a stage that
  declined because the species is out of its domain, and a stage that ran and produced nothing are
  three different facts, and an empty cell tells you none of them.
- **A unified cross-stage calibration table (`tables/cross_stage_calibration.csv`).** One row per
  calibratable model — marker prediction, surface film, seepage — saying whether it was fitted
  against measured data, on how many paired observations, and against what. **A model that has
  never been calibrated gets a row too**, marked `NOT_APPLICABLE`: omitting it reads as though the
  question was never asked. The table never pools fits across stages and never ranks them; the
  models predict different quantities against different references, so a combined R² would be a
  number with no referent.
- **`insilico-derm funnel export | import | report`.** `export` writes this run's species in the
  shape an external tool looks a structure up by, plus a manifest, leaving a field this run does
  not have empty rather than guessing it — an invented CAS number returns somebody else's
  toxicology. `import` reads a tool's output back through that tool's own reader. `report` derives
  the whole funnel from a finished run directory without redocking anything.
- **`configs/v0_3_0_funnel.yaml`**, the full-funnel profile with every confirmation stage switched
  on, and **`docs/open_source_vs_commercial.md`**, which sets out stage by stage what this bundle
  genuinely replaces, what it replaces only in form, and what a licence buys that is not software.

- **Stage 2: a second opinion about the poses Stage 1 liked.** A docking score ranks poses with one
  empirical function and nothing else. Stage 2 asks three further questions about the same geometry
  and reports each answer beside the docking score, never in place of it, so that disagreement is
  visible rather than resolved silently.
  - **Posed ligands are kept on disk.** `DockingResult` now carries `receptor_pdb`,
    `receptor_pdbqt` and `poses_file`, and `docking.poses` splits a multi-model PDBQT into one
    file per pose and rebuilds each as an SDF. The rebuild goes back through Meeko, not by
    transplanting coordinates by atom index: Meeko merges non-polar hydrogens, so a ligand
    arrives at the engine with fewer atoms than it left with, and an index-matched transplant
    would place a hydrogen's coordinates on a carbon for every molecule with a methyl group,
    producing a file that still looks like a molecule. A pose whose SDF cannot be rebuilt keeps
    its PDBQT and its score, with the reason recorded.
  - **Orthogonal rescoring (`tables/orthogonal_rescoring.csv`).** Vinardo is a different empirical
    function reachable through `--scoring` on the Vina binary the package already installs, so it
    costs no new dependency. A rescored value that differs from the docking score by more than
    `stage2.disagreement_kcal_mol` is reported as a caveat on the ranking. AD4 is offered but
    refused without `ad4_maps_prefix`: it scores against AutoGrid affinity maps rather than a
    receptor structure, AutoGrid is not in the Vina distribution, and Vina answers a receptor
    under `--scoring ad4` with "No receptor allowed". The refusal is made once, with that
    explanation, rather than once per pose.
  - **Pose plausibility (`tables/pose_plausibility.csv`).** PoseBusters checks whether the pose is
    a molecule that could exist and, with the receptor, whether it interpenetrates it. A ligand
    placed inside its receptor can score well *because* of the overlap, which is the failure a
    score-driven funnel is most likely to promote. Failing poses are marked, never dropped:
    removing them would hide a defect in the grid box or the receptor preparation behind a
    shorter table.
  - **CNN pose scoring (`tables/cnn_rescoring.csv`).** gnina reports `CNNscore`, a pose-confidence
    value from a network trained on observed complexes, and `CNNaffinity`. It is distributed as a
    GitHub release binary or a container image, not on PyPI or conda-forge, so it is opt-in and
    this package neither installs nor fetches one. `stage2.gnina_fixture_dir` supplies clearly
    labelled stand-in output so the parsing and reporting path is exercised in CI; every row from
    it is marked `result_source=fixture` and the report says the values were not computed for
    those poses.
- **`GNINA_RESCORED` and `QSAR_IMPORTED` provenance tags.** A CNN pose score and an
  implicit-solvent energy are different claims and do not share a tag. `QSAR_IMPORTED` carries no
  vendor name, so the source goes in a column and a further tool needs no new tag.
- **`stage2` configuration block and the `--stage2`, `--rescoring`, `--gnina-binary` and
  `--gnina-fixtures` options on `pipeline`.** Stage 2 is off by default; the latter three imply it.

- **A safety bridge for external QSAR, Toxtree and the OECD QSAR Toolbox**
  (`src/insilico_derm/safety_bridge/`). Three ways in, one shape out. None of the three tools is
  reimplemented, none is a dependency and none is fetched; each has a clearly-labelled stand-in
  mode so the parsing, gating and reporting path is exercised where the tool cannot run, which is
  every CI job here.
  - **A normalised QSAR importer (`tables/qsar_predictions.csv`).** OPERA, VEGA and anything
    after them answer the same shape of question — for this structure and this endpoint, a value,
    how far outside the training domain it sits, and how much the tool trusts its own answer — and
    differ about names, units and scales. So there is one table and one tag, `QSAR_IMPORTED`, with
    the tool in `qsar_source`, the model in `qsar_model`, and the verdicts in `ad_flag` and
    `reliability`. A third tool adds rows, not a tag, and the applicability-domain gate is a test
    on a column rather than a branch per vendor.
  - **The OPERA reader discovers endpoints from the header**, so a file produced with a different
    `-e` selection imports without a code change. The companion columns are read as OPERA writes
    them — `<E>_pred`, `<E>_predRange`, `AD_<E>`, `AD_index_<E>`, `Conf_index_<E>`, verified
    against `OPERA_Source_code/OPERA.m`. Categorical endpoints (GHS, EPA, CATMoS VT/NT, CERAPP,
    CoMPARA, biodegradation) are kept as labels: GHS category 4 is a name spelled with a digit,
    and read as a number it gets averaged and interpolated into a mean category of 4.5.
  - **The VEGA reader reads VEGA's own words.** No ADI threshold is invented: the familiar
    0.85 / 0.75 cutoffs are the VEGAHUB authors' general experience, published as varying by
    endpoint with the model-specific values in each model's user guide, so re-deriving the verdict
    here would sometimes contradict the tool's own. The domain verdict comes from the assessment
    sentence rather than from the reliability word beside it, because "into the Applicability
    Domain. moderate reliability" is in domain with a middling prediction, not an unknown domain.
  - **Out-of-domain rows are kept and flagged, never dropped.** Both tools return a number for a
    structure outside their domain; the number is the tool's honest extrapolation and the flag is
    what says how to read it. A shorter table would read as though every species had been
    assessed. This is what makes a polyelectrolyte's row the finding rather than a gap.
  - **A Toxtree bridge for the Cramer class and the Kroes TTC tiering** (`tables/toxtree_cramer.csv`).
    The decision tree is run, not rebuilt: a reimplementation would be a different tree with the
    same name, agreeing most of the time and disagreeing silently on the hard structures, which
    are the only ones worth asking about. The result column is found by content, because Toxtree
    names it after the tree; an output with no class column is an error rather than a table of
    blanks, since a blank class reads as "low concern" to anyone skimming. The class and its TTC
    are reported side by side and deliberately not compared — that needs a systemic exposure
    estimate this run does not produce.
  - **A thin QSAR Toolbox Web API client** (`tables/qsar_toolbox_records.csv`), in place of a
    dependency on `PyQSARToolbox`. Only `/about/toolbox/version` is a documented path and is
    marked as the one verified route; the rest are configurable templates this package does not
    assert, and `check_routes` reports which of them a given instance answers rather than letting
    a 404 surface later as an empty result. The domain answer is kept as the sentence the Toolbox
    gave: collapsing "in the structural domain; outside the parametric range" to `False` discards
    the half that says what to do next. A field a Toolbox build renames is kept rather than
    dropped, so the rename shows up in the table instead of as a blank column.
- **`safety_bridge` configuration block, a `[qsar]` extra (`httpx` alone) and the `--qsar`,
  `--toxtree-jar`, `--toxtree-fixtures`, `--toolbox-port` and `--toolbox-fixtures` options on
  `pipeline`.** Nothing in the bridge reaches anything until a path or a port is given.

### Changed

- **Implicit-solvent rescoring can now actually run from `pipeline`.** 0.2.1 corrected the backend
  to a three-point interaction energy, but no stage retained the posed ligand, so every pose was
  reported as skipped. Stage 2 now writes those SDFs and the solvation stage reuses them rather
  than splitting the poses again. With Stage 2 off, the run says that no pose can be rescored
  instead of leaving a table of skipped rows unexplained.
- **A ligand the Amber force field cannot type now names that as the cause.** The failure surfaced
  as `No template found for residue N (UNK)`, which reads as a defect in the pose or the receptor.
  It is the docked ligand, and typing an arbitrary small molecule needs a SMIRNOFF residue-template
  generator from `openmmforcefields`, whose only PyPI release is yanked. The message says so and
  says the pose is fine.

## [0.2.1] — 2026-12-31

A correctness release. Three parts of 0.2.0 were reachable only on paths that no test and no CI job
exercised, and all three were broken in ways that produced a plausible-looking result rather than an
error. Nothing published from 0.2.0 is wrong — every fallback was recorded in the run it happened in
— but the backends concerned did not do what their names said.

### Fixed

- **The Dimorphite-DL adapter had never run, and `prep-ion doctor` reported it as ready.** The
  adapter imported `protonate` from `dimorphite_dl` and called it; in the 2.x line that name is a
  *subpackage*, so the import succeeded and the call raised `TypeError` on every molecule. The
  failure was caught and converted into a silent fallback to the built-in Henderson–Hasselbalch
  estimator, so `--charge-mode dimorphite_enum` ran without Dimorphite-DL ever being consulted.
  Three things kept it hidden: the pin `dimorphite-dl>=1.3` could not resolve to any 1.x release
  (the last is 1.2.5), `dimorphite_available()` only tested that the module imported, and the `all`
  extra omitted `speciation`, so CI never installed the library. The adapter now calls
  `protonate_smiles`, the pin is `>=2.1`, `speciation` is part of `all`, and every `*_available()`
  probe runs a real molecule through the backend instead of importing it.
- **Implicit-solvent rescoring returned the wrong quantity.** `_openmm_rescore` reported the
  absolute potential energy of the complex — of order 10⁴ kcal/mol — where the module documented,
  and the report displayed, an interaction energy. It is now the three-point difference
  `E(complex) − E(receptor) − E(ligand)`, every term evaluated at the same geometry, with the
  bonded contribution carried through as `valence_residual_kcal_mol`: it must cancel to numerical
  zero, and a non-zero value refuses to report a number rather than reporting a wrong one. The
  complex is assembled from a prepared receptor and the posed ligand as an SDF, instead of being
  read back from a complex PDB, because a PDB carries no bond orders and a ligand recovered from
  one cannot be parameterised. An optional restrained minimisation relaxes hydrogen placement and
  the closest contacts without letting the pose move; on a clashing test geometry it takes the
  interaction energy from +3547 to +2.5 kcal/mol, which is the difference between a number that
  measures the pose and one that measures the clash.
- **Eight `reference_ligand` codes in the target panel did not match the deposited structures.**
  COX-2 named `ID8` where 5KIR holds rofecoxib (`RCX`), IKK-β named `1S9` where 4KIK holds K-252a
  (`KSA`), xanthine oxidase named `TEI` where 3NVY holds quercetin (`QUE`), tyrosinase named `TRO`
  where 2Y9X holds tropolone (`0TR`), and RAR-α named `REA` where 3KMR holds the synthetic retinoid
  `EQN`; MMP-1, MMP-3 and MMP-9 named no ligand at all though `RS2`, `DPS` and `L29` are deposited.
  A wrong code does not fail loudly — redocking looks for a ligand the structure does not contain
  and withholds the benchmark — so the docking setup silently lost the only internal validation it
  has. Each code was checked against the deposited entry and carries the check in
  `reference_ligand_note`. Fifteen of eighteen targets can now be redocked, against two before.

### Added

- **Molscrub as the primary open speciation backend** (`--charge-mode molscrub_states`), with
  Dimorphite-DL second and a new `open_speciation` mode that tries them in order and records which
  one answered. Molscrub is written alongside Meeko, so the state it produces reaches
  `MoleculePreparation` as a molecule rather than as a SMILES string to be re-parsed; a `Microstate`
  now carries that molecule, and the PDBQT writer uses it.
- **`SpeciationPlan.backends_that_answered()`**, which reports what actually ran as distinct from
  what was asked for. A run can no longer claim a backend that was never consulted.
- **`SkinTarget.redock_eligibility`**, derived from the annotation rather than declared beside it,
  and a `redocking_withheld` table giving every target that cannot be redocked and which kind of gap
  it is: `model_only` (NOX4, a homology model with no deposited structure), `not_a_pocket` (IL-6 and
  IL-1β, annotated protein–protein interfaces) or `no_deposited_ligand` (elastase and hyaluronidase,
  both apo). A target silently absent from the validation table reads as one that passed.
- **Xanthine oxidase's cofactors** (`ZXF`, `FAD`, `FES`) are now declared as `required_cofactors`,
  so receptor preparation keeps the molybdopterin and flavin centres the site is made of, while the
  inhibitor is what redocking reproduces.
- **39 contract tests** across the three modules that had no coverage at all: the speciation
  adapters, the solvation backend and the dossier importers, plus the panel's redocking
  eligibility. A dedicated CI job installs the `solvation` extra and runs the three-point energy
  against a real force field.

### Changed

- `[solvation]` is a real extra: OpenMM has shipped manylinux wheels since 8.2, so the note that pip
  could not install it no longer held. `openff-toolkit` is gated on Python 3.12, which it now
  requires. `openmmforcefields` is deliberately excluded — its only PyPI release is a yanked source
  distribution and its GAFF path pulls AmberTools from conda — so the backend rescores a ligand the
  Amber force field can type and names the missing generator when it cannot.
- `meeko` is pinned `>=0.6,<0.10`: 0.9 moved the PDBQT writer, and the fallback for that is a
  `try`/`except` rather than a tested path.
- Solvent models are named as the Amber force-field files are (`obc1`, `obc2`, `hct`, `gbn`,
  `gbn2`), and the default is now `obc2`.
- The rescoring table reports `nonbonded_kcal_mol` where it previously reported
  `electrostatic_kcal_mol`. OpenMM's `NonbondedForce` computes Lennard-Jones together with Coulomb,
  so the old name claimed a decomposition that had not been made.

### Removed

- The `amber_mmgbsa` backend. It raised on every call, because AmberTools' `MMPBSA.py` needs
  prepared topologies this package does not build. A backend that can never answer is worse than an
  absent one: it appears in `doctor` as a choice and spends a run arriving at a skip.

## [0.2.0] — 2026-12-30

Unifies receptor docking, charge-aware ligand preparation, bulk surface-film behaviour and
multi-compartment permeation into one reproducible pipeline, and adds the statistical and
provenance machinery needed to report all four side by side without blurring what each one can
support.

The release was driven by real screens of biopolymer salts — a polydisperse polyelectrolyte paired
with a small organic counter-ion — which is the chemistry that exposes every place where a
small-molecule pipeline quietly produces a number it cannot justify. It applies to chitosan,
hyaluronate, alginate, carrageenan, pectin and the cationic cellulose derivatives alike, and to
any ingredient supplied as a salt rather than as a single molecule.

### Added

- **`prep_ion`: charge-aware ligand preparation.** Pluggable ionisation adapters selected with
  `--charge-mode {preserve_input,obabel_ph74,dimorphite_enum,epik_ligprep,moka_speciation}`, with
  explicit pH windows for the skin surface (4.5–5.5) and the viable layers (7.4). Schrödinger
  Epik/LigPrep and MoKa are supported by importing their batch exports, including state penalties
  converted to Boltzmann populations; without a licence the run falls back and says so rather
  than failing. Meeko writes the PDBQT so the supplied protonation survives to the docking input.
- **Charge-collapse audit gate.** Every prepared docking input is content-hashed, with timestamps
  and other volatile remarks excluded. When two species declared with different formal charges
  produce byte-identical input, the comparison the run was set up to make no longer exists; the
  default policy is to stop the run (`prep_ion.collapse_policy: fail`). This is the defect that
  motivated the package: `obabel -p 7.4` re-assigns protonation, so salicylic acid and salicylate
  were docked as the same molecule and their matching scores were an artefact, not a finding.
- **Applicability-domain layer.** Every species is classified (small molecule, counter-ion,
  repeat unit, oligomer, polyelectrolyte salt, polymer, reference) and each stage is allowed or
  refused against it from one auditable policy table. A declaration is authoritative: inference
  never downgrades a declared polymer to the small sugar its repeat unit looks like. Refused rows
  are blanked and tagged `NOT_APPLICABLE` with the reason, never dropped, so a polymer cannot
  silently disappear from a screen commissioned to cover it.
- **`surface_film`: bulk film formation and conditioning.** Takes the molecular-weight
  distribution (Mn, Mw, PDI), degree of deacetylation, counter-ion chemistry, formulation pH and
  solids loading, and returns charge density, an electrostatic adsorption proxy, a film-continuity
  and occlusivity tier, and a TEWL hypothesis band with a Corneometer/Tewameter calibration hook.
  This is the one stage that applies to the polymer as supplied, because film formation is a bulk
  colloidal property; it is tagged `PREDICTED_FILM_MODEL` and supports no receptor claim.
- **`seepage`: multi-compartment permeation and clearance.** Surface film, stratum corneum depot,
  viable epidermis, papillary and reticular dermis, and a systemic/lymphatic sink, with mass
  balance enforced to 1e-6 and the integration refusing to proceed if it is violated. Reports
  `log_kp`, steady-state flux, lag time, per-layer retention, a seepage index and a systemic
  clearance flag, with Franz-cell, tape-stripping and confocal-Raman calibration hooks. Species
  above 500 Da and polyelectrolytes are excluded with a stated reason rather than extrapolated.
- **Categorical statistics with an honest test choice.** Pearson χ² tests of independence across
  `ligand_class × safety_flag`, `primary_skin_layer × lipinski_pass`, `dpra_domain ×
  admet_overall_flag` and `target × hbond_presence`, plus goodness-of-fit against expected alert
  and compartment distributions. Chi-square needs large *expected* counts, not observed ones, so
  where Cochran's rule fails the module substitutes Fisher's exact test, or the Freeman–Halton
  exact test for larger tables, and records which test was used and why. Effect sizes (Cramér's V,
  phi, Cohen's w), conditional-MLE odds ratios with 95% intervals, degrees of freedom,
  expected-count diagnostics and FDR adjustment are all reported, with
  `tables/chi2_tests.csv`, `tables/chi2_residuals.csv` and
  `figures/chi2_contingency_heatmap.png` showing observed against expected residuals.
- **Docking-setup benchmarks.** `insilico-derm benchmark redock` recovers each deposited ligand
  from its own structure using the RCSB Chemical Component Dictionary ideal SDF as a bond-order
  template, re-docks it and reports symmetry-aware heavy-atom RMSD; apo structures and targets
  with no deposited ligand are skipped with a reason. `insilico-derm benchmark enrichment` builds
  property-matched decoys and reports AUROC, BEDROC (α = 20), and EF at 1/5/10%, withholding every
  metric below a minimum active count rather than computing statistics a single compound decides.
- **Implicit-solvent rescoring.** Optional OpenMM/GBn2 and AmberTools MM-GBSA backends recompute
  the interaction energy on the docked geometry and are reported *beside* the raw Vina score,
  tagged `RESCORED_SOLVATED`. Vina's function carries no electrostatic or desolvation term, which
  is the dominant interaction for a charged species; where the two disagree by more than
  2 kcal/mol the report says the ranking is not robust to the choice of scoring function.
- **External dossier importers.** Derek Nexus, Sarah Nexus and the OECD QSAR Toolbox are imported,
  never reimplemented or called. A reconciliation table reports where an external expert call and
  a local SMARTS alert disagree, in both directions, rather than preferring either silently.
- **Pocket tractability in the shipped target panel.** Each target now carries
  `pocket_tractability` (`cavity`, `metal_chelate`, `ppi_surface_patch`), the cofactors that must
  survive receptor preparation, and a note explaining the annotation. IL-1β and IL-6 are marked as
  protein-protein surface patches, so a score there is reported as surface complementarity and not
  as inhibition. NOX4 remains a documented skip: no experimental structure of the human protein
  exists, and the panel says so instead of supplying a homology model.
- Eight-tag provenance vocabulary (`VINA_DOCKING`, `RESCORED_SOLVATED`, `PREDICTED_MODEL`,
  `PREDICTED_FILM_MODEL`, `PREDICTED_SEEPAGE_MODEL`, `IN_SILICO_ALERT`,
  `CALIBRATED_ON_MEASURED_DATA`, `NOT_APPLICABLE`) on every output row, with a legend rendered
  into the report.
- A self-contained `report_standalone.html` with every figure embedded, so the report survives
  being mailed or archived on its own, alongside the linked version used while iterating.
- New CLI commands: `prep-ion run`, `prep-ion doctor`, `benchmark redock`,
  `benchmark enrichment`, `surface-film` and `seepage`, plus `--charge-mode`, `--solvation`,
  `--film` and `--seepage` on `pipeline`.

### Fixed

All four were found by running the package against real PDB structures and the real Vina binary.
The mock engine exercises none of these paths, so continuous integration was green throughout.

- **Audited single-chain grid centres for all 17 structural targets.** Leaving `site_center` null
  made the box fall back to the centroid of the annotated site residues taken across *every* chain
  of the deposit. For COX-2 (5KIR, a homodimer) that put the box in the dimer interface, and poses
  contacted Phe371 of both chains instead of the NSAID channel. Each centre is now derived from one
  chain and verified for enclosure of its annotated residues, retention of the catalytic cofactor,
  and proximity to the deposited active-site ligand.
- **The catalytic zinc is no longer stripped from MMP-3 and MMP-9.** Receptor preparation retained
  a cofactor only when the panel named it among the site residues. MMP-1 named `ZN` and tyrosinase
  named `CU`; MMP-3 and MMP-9 did not, so the metal that defines the active site was removed and
  every pose was docked into an apo pocket. Cofactors are now declared in `required_cofactors` and
  honoured independently of the residue list.
- **MMP-9's grid box no longer centres on a single distant residue.** The panel annotated the
  catalytic triad as His401/405/411, which does not exist in 4H82's catalytic-domain numbering
  (226/230/236), so nothing matched and the box centred on Leu188 alone. The box is now placed
  between the catalytic zinc and the deposited inhibitor, 3.97 Å from it.
- **A relative output path no longer breaks PDBQT conversion.** Open Babel runs with the ligand
  directory as its working directory, so a relative `--out` was written beneath that directory and
  the conversion failed. Both paths are resolved before the call.

### Changed

- `configs/skin_targets.yaml` gains `site_center`, `pocket_tractability`, `required_cofactors` and
  `tractability_note` for every target, and the file's header explains why a null centre is unsafe
  for a multimer.
- Open Babel's ligand conversion now adds hydrogens with `-h` outside `obabel_ph74` mode, instead
  of re-deciding the ionisation state with `-p 7.4`.
- Report sections for the scope matrix, applicability domain, speciation, charge-collapse audit,
  solvated rescoring, both benchmarks, external dossiers, film, seepage and the categorical tests,
  each with the caveat that belongs to it.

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
