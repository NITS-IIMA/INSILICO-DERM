# Scientific protocol

This document states exactly what `insilico-derm` computes, with every equation, threshold and
assumption, and what each result does and does not support. Read it before quoting any number.

---

## 0. Provenance tags

Every table row carries a provenance tag. Nothing in the report is unlabelled.

| Tag | Meaning |
| --- | --- |
| `DOCKED` | Produced by a physics-based docking engine (Vina/smina/GNINA). |
| `MOCK_DRY_RUN` | Produced by the deterministic mock engine. **Not a prediction of anything.** |
| `PREDICTED_MODEL` | Model output — penetration rules, Hill marker surrogate. Not a measurement. |
| `PREDICTED_RULE_BASED` | Rule/descriptor-based ADME/T estimate. |
| `PREDICTED_PROXY` | Coarse proxy descriptor (no quantum calculation was performed). |
| `SEMIEMPIRICAL_XTB` / `QM_PSI4` | Real frontier-orbital calculation. |
| `IN_SILICO_ALERT` | Structural/physicochemical safety alert — screening proxy only. |
| `MEASURED_IN_VITRO` | A measured experimental value the user supplied. |
| `CALIBRATED_ON_MEASURED_DATA` | A model fitted and validated against measured data. |

---

## 1. Structure acquisition and preparation

### 1.0 Automatic retrieval

`chem/fetch.py` turns the PDB identifiers in `configs/skin_targets.yaml` into prepared receptors:

```bash
insilico-derm fetch-receptors --out data/receptors
```

Per target: download from `files.rcsb.org`, preferring `.pdb` and falling back to `.cif` for
entries too large for the legacy format; read method, resolution and R-free from the RCSB data
API so the QC table carries real provenance rather than an assumption; clean the structure through
§1.1, automatically retaining any catalytic metal named in that target's `site_residues`; and
identify the co-crystallised ligand — the largest HETATM residue that is neither crystallisation
junk nor a cofactor, with at least six heavy atoms — so `box.mode: ligand_centroid` has a genuine
site to use.

Three rules make the output honest:

* Entries are **cached**; a repeat run issues no requests. Requests are serialised with a delay,
  because the RCSB is a free shared service.
* A target marked `requires_homology_model: true`, or carrying a UniProt accession rather than a
  PDB entry, is **skipped with its reason recorded** and no file written. NOX4 is the one such
  target in the shipped panel.
* A failed download becomes a **failure row, not an exception**, so one unreachable entry cannot
  abort a panel fetch.

Every outcome is written to `structure_provenance.csv`, tagged `RCSB_PDB` or `NOT_RETRIEVED`.

### 1.1 Receptors

`chem/receptor.py` parses PDB and mmCIF (gzip accepted) without a heavyweight dependency, then
applies an explicit policy:

* **Waters.** Removed by default. With `prep.keep_structural_waters: true`, a water is retained
  when its B-factor ≤ 30 Å² and occupancy ≥ 0.99 — the usual crystallographic proxy for an
  ordered, buried water that mediates binding.
* **Heteroatoms.** A curated solvent/cryoprotectant list (`HOH, SO4, GOL, EDO, PEG, MPD, DMS, …`)
  is removed. Anything in `prep.keep_heteroatoms` is retained — use it for catalytic metals and
  cofactors (`ZN` for MMPs, `CU` for tyrosinase, `HEM`, `NAP`, `FAD`). Unrecognised HETATMs that
  were not requested are moved to `cocrystal_ligands`, so a grid box can still be derived from
  them rather than being silently lost.
* **Alternate locations.** Resolved to conformer `A`/`1` by default.
* **Protonation.** Polar hydrogens are added to ligands at the configured pH; receptor
  protonation is delegated to the docking engine's own preparation step (Open Babel `-p 7.4` in
  the Vina adapter), which is where it belongs.

**QC record** (written to `structure_qc`): PDB ID, method, resolution, R-free, chains, residues,
atoms, waters removed, heteroatoms removed, retained heteroatoms, unmodelled-residue count and
ranges per chain, altloc resolution, hydrogen presence, and free-text warnings (resolution > 2.5 Å,
loop gaps, missing hydrogens).

### 1.2 Ligands

`chem/io.py` accepts CSV/TSV (SMILES column auto-detected), `.smi`, `.sdf`/`.mol`, `.json`, or an
iterable of SMILES. Standardisation: RDKit `Cleanup` → `FragmentParent` (de-salting) → charge
neutralisation → *optional* tautomer canonicalisation → pH protonation → polar hydrogens.

> **Tautomer canonicalisation is off by default, deliberately.** RDKit's canonical tautomer is
> excellent for deduplication but it rewrites chemotypes that matter here: 2,3-enediols such as
> ascorbic acid and 3-O-ethyl ascorbic acid become the 1,2-diketone tautomer, which then fires
> Schiff-base and diketone sensitisation alerts the supplied ingredient does not carry.
> Formulators supply the tautomer they mean. Set `prep.canonicalize_tautomer: true` if you want
> canonicalisation and accept that consequence.

**Protonation rules** (transparent, documented, not a pKa predictor). Carboxylic acids
(pKa ≈ 4.2), sulfonic (1.0) and phosphonic/phosphate (2.1) acids deprotonate above their pKa;
aliphatic amines (9.5) and amidines/guanidines (11.5) protonate below theirs. For microspecies
ensembles, run a dedicated predictor (e.g. `dimorphite-dl`) and feed the resulting SMILES in.

---

## 2. Physicochemical and drug-likeness gate

`chem/descriptors.py` computes MW, exact MW, heavy atoms, cLogP (Crippen), TPSA, HBD, HBA,
rotatable bonds, rings, aromatic rings, molar refractivity (Crippen), fraction Csp³, formal
charge, heteroatoms, QED, stereocentres, and **logD at each configured pH**:

```
acids:  logD = logP - log₁₀(1 + 10^(pH - pKa))
bases:  logD = logP - log₁₀(1 + 10^(pKa - pH))
```

**Lipinski Rule of Five** — MW ≤ 500, HBD ≤ 5, HBA ≤ 10, cLogP ≤ 5, with the Ghose molar
refractivity window 40–130 reported as an extension. The classical violation count uses the four
Lipinski criteria only; MR is reported separately so the count stays comparable to the literature.
`gate.apply_lipinski_gate: false` annotates without filtering (the right default for cosmetic
actives, many of which are legitimately outside Ro5).

**Alerts**: RDKit `FilterCatalog` PAINS (Baell & Holloway 2010), optionally Brenk and NIH.

---

## 3. Pocket and grid definition

Three modes, and the resolved box is always written to `structure_qc`:

1. **`explicit`** — a literature or user-supplied centre.
2. **`ligand_centroid`** — centroid of the co-crystallised ligand, with the box expanded to the
   ligand's extent plus `box.padding` (4 Å default). Falls back to the centroid of annotated site
   residues, then to `auto_pocket`, logging each fallback.
3. **`auto_pocket`** — a LIGSITE-style buriedness scan. Grid points outside the inflated van der
   Waals volume are scored by how many of seven scan axes are blocked by protein in both
   directions; points with buriedness ≥ 5 form the cavity mask, and the largest 6-connected
   component gives the centre and volume.

The box record includes centre, size, mode, a human-readable provenance string, detected pocket
volume, and the lining residues within 10 Å.

---

## 4. Docking

### 4.1 Engines

One interface, four back ends. Each returns the same `DockingResult` (poses with coordinates,
elements, scores, engine version, box, runtime, provenance, warnings).

| Engine | Inputs | Output parsed from |
| --- | --- | --- |
| `vina` | PDBQT (via Open Babel) | multi-model PDBQT `REMARK VINA RESULT` |
| `smina` | PDB + SDF | SDF `minimizedAffinity` tag |
| `gnina` | PDB + SDF | SDF `minimizedAffinity` / `CNNaffinity` tags |
| `mock` | none | descriptor surrogate, tagged `MOCK_DRY_RUN` |

A missing binary raises `DockingError` naming the remedy. There is no silent fallback.

Binaries are resolved on `PATH` first, then in `~/.insilico-derm/bin`, where
`insilico-derm install-deps` puts them — so an installed engine works without any shell
configuration. `deps.py` handles the bootstrap:

| Component | How it is obtained | Automatic? |
| --- | --- | --- |
| Open Babel | `pip install openbabel-wheel` (prebuilt, ships the `obabel` CLI) | yes |
| Meeko | `pip install meeko` — RDKit → PDBQT without Open Babel | yes |
| AutoDock Vina | official statically linked release binary, pinned version | yes, on Linux and Intel macOS |
| AutoDock Vina | `conda install -c conda-forge vina` | Windows and Apple Silicon |
| smina, GNINA | conda-forge / the project's own release | no, `doctor` says where |

Vina is downloaded rather than pip-installed because the `vina` package on PyPI is a source
distribution requiring Boost and a C++ toolchain; `pip install vina` fails on a clean machine. The
download is validated — size checked, then the binary is run and must report a Vina version — so a
proxy error page can never be chmod +x and called a docking engine. Nothing is vendored into this
package: each tool stays under its own licence.

### 4.2 The mock engine

A deterministic surrogate used for tests, CI and dry runs:

```
score = -1.2
      - 0.095·N_heavy                          size-dependent dispersion
      - 0.42·min(HBD+HBA, 8)·(0.45 + f_polar)  H-bond capacity vs pocket polarity
      - 0.26·(max(cLogP,0)·(1.35 - f_polar) + 0.6·N_aromatic)
      + 0.22·N_rotors                          entropic penalty
      + 0.012·TPSA·(1 - f_polar)               polar desolvation
      + 0.45·|charge|
      + N(0, 0.35)                             seeded per (ligand, receptor)
```

Poses are real 3D conformers placed inside the box with seeded rigid-body transforms, clamped to
the box, and returned in ascending score order like a real engine. The surrogate exists so the
geometric, statistical and reporting code paths are genuinely exercised. It predicts nothing.

### 4.3 Derived affinity quantities

| Quantity | Definition |
| --- | --- |
| Inhibition constant | `Ki = exp(ΔG / RT)`, R = 1.987204×10⁻³ kcal mol⁻¹ K⁻¹, T = 298.15 K |
| pKi | `-log₁₀ Ki[M]` |
| Ligand efficiency | `LE = -ΔG / N_heavy` |
| LELP | `cLogP / LE` |
| Lipophilic ligand efficiency | `LLE = pIC₅₀ - cLogP`, **only when measured potency is supplied** — otherwise `None`, never fabricated |
| Reference delta | `ΔΔG = ΔG(ligand) - ΔG(positive control)` for the same target |

> Scoring functions carry roughly 1.5–2.5 kcal/mol of error. Through `Ki = exp(ΔG/RT)` that is a
> 10–70× factor on Ki. Treat Ki as an order-of-magnitude indicator and rely on ranking.

### 4.4 Interaction fingerprints

Heavy-atom geometric criteria (PLIP-style), recording the residue ID and distance of every contact:

| Interaction | Criterion |
| --- | --- |
| Hydrogen bond | N/O/S ↔ N/O/S ≤ 3.5 Å |
| Hydrophobic | C/F/Cl/Br/I/S pair ≤ 4.0 Å |
| π–π stacking | aromatic ring centroids ≤ 5.5 Å |
| Cation–π | charged centre ↔ ring centroid ≤ 6.0 Å |
| Salt bridge | opposite formal charges ≤ 4.0 Å (Arg/Lys/His vs Asp/Glu side-chain atoms) |
| Metal coordination | metal ion ↔ N/O/S ≤ 2.8 Å |

### 4.5 Redocking validation

RMSD is computed **without superposition**, in the crystallographic frame — that is what makes the
2.0 Å criterion meaningful — and is symmetry-corrected by enumerating the ligand's graph
automorphisms (so a flipped phenyl or carboxylate does not inflate it). Two numbers are reported,
because they answer different questions:

* `best_scored_pose_rmsd_a` — did the **top-ranked** pose reproduce the crystal pose? (the honest
  test of the scoring function)
* `best_overall_pose_rmsd_a` — did the **search** find the crystal pose at all? (the test of
  sampling adequacy)

Redocking needs a real co-crystallised ligand. The synthetic demo fixtures cannot provide one, so
the demo run logs that it skipped the stage rather than inventing a result.

---

## 5. AI/ML rescoring

Strictly separated from the physics. Features combine ligand physicochemistry, pose geometry
(score, pose spread, pose count) and the interaction fingerprint, with target identity one-hot
encoded. Missing values are median-imputed.

**Splitting.** Random splits of a docking table leak badly — the same ligand appears against many
targets and analogues share a scaffold. Default is a **Bemis-Murcko scaffold split**: all records
of a scaffold go to one side. The alternative is a random split **grouped by ligand**. Either way,
`leakage_report` checks that no ligand name, InChIKey or scaffold crosses a boundary and the
finding is printed in `rescore_summary` — an optimistic metric is never reported silently.

**Uncertainty.** A bootstrap ensemble (gradient boosting or ridge). The reported σ is
`sqrt(epistemic² + residual²)`, where the epistemic term is the ensemble standard deviation and
the residual term is calibrated on the validation split. 95 % interval coverage is reported so the
calibration can be checked rather than assumed.

**No labels, no pretence.** Without experimental labels the module runs in `self_consistency` mode:
it re-estimates the docking score from the remaining features and says so in a warning. That is a
consensus/agreement statistic, not an affinity model.

---

## 6. ADME/T

Each endpoint is a published rule-of-thumb or descriptor model with an explicit threshold, and
each returns a `*_basis` string naming the rule that fired.

| Domain | Rules |
| --- | --- |
| Absorption | Lipinski Ro5, Veber (TPSA ≤ 140, rotors ≤ 10), Egan egg, Hou-type Caco-2 log Papp |
| Distribution | Clark BBB rules (TPSA < 60–70, cLogP 1–4), cLogP/acidity plasma-protein-binding proxy, volume-of-distribution class |
| Metabolism | CYP3A4/2D6/1A2 liability from lipophilicity and aromatic count; soft-spot SMARTS (O-demethylation, N-dealkylation, benzylic hydroxylation, ester hydrolysis, phenol conjugation) |
| Excretion | MW/TPSA/cLogP route partition; descriptor log-clearance proxy |
| Toxicity | 10 Ames alerts, 7 carcinogenicity alerts, hERG pharmacophore (basic amine + cLogP ≥ 3 + MW ≥ 250), 4 hepatotoxicity alerts, GHS acute-oral category proxy |

For benchmark-grade predictions use ADMETlab 3.0, pkCSM, ProTox-3.0 or Derek Nexus, export a
batch, and merge it with `admet.importers.load_external_table`. Imported columns are prefixed
`ext_` and keep an `ext_source` label, so a third-party prediction is never confused with a local
rule. **The package never calls those services itself** — they have their own terms of use and
rate limits, and silent network calls make a pipeline irreproducible.

---

## 7. Skin-layer pharmacology

### 7.1 Penetration

```
log Kp [cm/h] = -2.7 + 0.71·logP - 0.0061·MW        Potts & Guy (1992)
J_ss [µg cm⁻² h⁻¹] = Kp · C_vehicle                 Fick's first law
log Km = 0.74·logP                                  SC/water partition (Cleek & Bunge)
D = Kp·h / Km,   t_lag = h² / (6D),   h = 20 µm      diffusional lag time
```

Sanity checks in the test suite: testosterone log Kp ≈ −2.1, sucrose ≈ −7.4.

**Compartment distribution** is a soft, mass-conserving allocation. Each compartment gets an
affinity score from the properties that govern that step — lipid partitioning into the stratum
corneum, aqueous release into viable tissue, size- and H-bond-limited diffusion into dermis — and
the scores are normalised to 100 %. Size enters through a sigmoid centred on 500 Da, polarity
through a sigmoid on TPSA at 120 Å², flexibility through one on 10 rotatable bonds.

**Flags** are raised for MW > 500 Da (the Bos & Meinardi 500 Dalton rule, with the note that an
enhancer, liposome/niosome encapsulation, microneedling or fragmentation is required), MW > 1000 Da
(film-forming behaviour, e.g. high-MW hyaluronic acid), cLogP > 5 (SC reservoir), cLogP < 0,
TPSA > 120 Å², HBD > 5, rotors > 10, and a logD shift > 1 unit between pH 5.5 and 7.4 (the
formulation pH then controls penetration).

This is a theoretical profile. Confirm with Franz-cell permeation, tape stripping or confocal
Raman.

### 7.2 Marker modulation

Docking computes a binding free energy; cytokine secretion is a cell assay. The step between them
is made explicit rather than hidden.

**Mode 1 — surrogate (default).**

```
Ki      = exp(ΔG / RT)
C_eff   = C_applied × (compartment dose fraction) × (compartment dilution factor)
θ       = C_eff^n / (C_eff^n + Ki^n)
θ_total = 1 - Π_i (1 - θ_i)                 Bliss independent action over targets
Δmarker = -E_max · θ_total     [%]          tagged PREDICTED_MODEL
```

`E_max` per marker comes from `configs/skin_targets.yaml` (80 % ROS, 85 % TNF-α, 85 % IL-6,
80 % IL-1β, 75 % MMP-1). Compartment dilution factors are stated in the same file under
`layer_exposure` — they are transparent modelling assumptions, not measured partition coefficients.

Uncertainty is propagated by Monte Carlo over the docking score (normal, σ = 1.5 kcal/mol by
default), reported as a 95 % percentile interval. The intervals are wide; that is the honest
consequence of scoring-function error and should not be hidden.

Notes are attached automatically when < 1 % of the dose reaches the relevant layer (delivery-limited
rather than affinity-limited), when the predicted modulation is below 1 % (treat as no effect), and
when several targets were combined.

**Mode 2 — experimental calibration.** Supply ELISA (pg/mL) or DCFDA (RFU) tables with
`ingredient, marker, value, control_value` (plus optional `cell_line, assay, concentration_uM,
replicate`). Readouts become % change versus the stated control; the surrogate predictors are then
regressed on them. Three guards keep the fit honest:

1. **Collinearity.** log Ki is an exact affine transform of ΔG, so passing both makes the design
   matrix rank-deficient — least squares then returns coefficients of order 10⁸ and a perfect R².
   Predictors correlated |r| ≥ 0.98 with an earlier one are dropped and named in
   `dropped_predictors`.
2. **Degrees of freedom.** Predictor count is capped at `n - 3` so R² is not fit by construction.
3. **Minimum sample size.** Markers with fewer than 6 usable observations are skipped with a log
   line, not fitted.

Reported: predictors used and dropped, coefficients, intercept, R², **adjusted R²**, RMSE,
Spearman ρ with its p-value, and Pearson r.

### 7.3 Electronic descriptors

Default (always available): Gasteiger-charge dipole moment, atom-count polarisability, and a
Hückel-style HOMO–LUMO surrogate from the conjugation pattern — all tagged `PREDICTED_PROXY`.

Optional: with `xtb` installed and `safety.quantum: true`, real GFN2-xTB frontier energies are used
and tagged `SEMIEMPIRICAL_XTB`. Conceptual-DFT quantities follow Koopmans' theorem:

```
µ = (E_HOMO + E_LUMO)/2      η = (E_LUMO - E_HOMO)/2      S = 1/(2η)      ω = µ²/(2η)
```

---

## 8. Cosmetic safety screening

### 8.1 Irritation and corrosion (TG 404/439/431 read-across concepts)

Ten structural alerts — sulfonic acids, acyl halides, anhydrides, peroxides, phenols, reactive
aldehydes, aliphatic amines, cationic/anionic surfactant motifs, activated carboxylic acids — plus
physicochemical rules (membrane-disruption surrogate: cLogP ≥ 3.5 with MW ≤ 350; high
lipophilicity: cLogP ≥ 6; volatility, when a boiling point is supplied).

**Activation guards matter.** The carboxylic-acid alert only escalates when the acid is activated
(α-halogen or sulfonyl), so octanoic acid is not called corrosive while trifluoroacetic acid is.
The low-MW rule is informational and deliberately does **not** escalate — glycerin, urea and water
are small and benign.

Output tiers: `LOW_CONCERN` / `MODERATE_IRRITATION_ALERT` / `HIGH_CORROSION_ALERT`, each with the
exact triggering SMARTS or threshold recorded.

### 8.2 Sensitisation (AOP key events)

**MIE / KE1 — covalent protein binding, DPRA (TG 442C) read-across.** 31 alerts in four mechanistic
domains:

* *Michael acceptors* — enones, acrylates, acrylamides, quinones, vinyl sulfones, nitroalkenes,
  α,β-unsaturated lactones and nitriles. The alkene carbons must be free of O/N substituents: a
  push-pull enol or enol ether (ascorbates, vinylogous acids, enamines) is deactivated towards
  conjugate addition and is not a reactive Michael acceptor.
* *SN2 / SNAr electrophiles* — epoxides, aziridines, alkyl and benzylic halides, sulfonate esters,
  nitro-activated aryl halides (ortho, para and 2,4-dinitro/DNCB-type), triazinyl halides,
  isothiazolinones (MIT/MCI/BIT, written to match both the Kekulé and aromatic perceptions).
* *Schiff-base formers* — aldehydes, formaldehyde fragments, 1,2-diketones, α-keto esters, glyoxal.
* *Acyl-transfer agents* — acid halides, anhydrides, isocyanates, isothiocyanates, activated aryl
  and NHS esters, β-lactones.

**Pre-/pro-haptens** — catechols, hydroquinones, aminophenols, PPD, allylic autoxidation positions
(linalool, limonene), tertiary carbinols, primary aromatic amines, furans.

**LLNA potency band.** Domain reactivity weight (acyl transfer 1.00 > SN2/SNAr 0.95 > Michael 0.85
> Schiff base 0.60 > pre/pro-hapten 0.45) modulated by skin bioavailability (distance of cLogP from
an optimum of 3) and an electrophilicity proxy, with a multi-domain bonus. Bands:
`Non-Sensitizer (Predicted)` ≤ 0.25, `Weak-Moderate (EC3 proxy ~1-100%)` ≤ 0.92,
`Strong-Extreme (EC3 proxy <1%)` above. Thresholds reproduce the coarse bands, not individual EC3
values.

**What a structural alert does and does not mean.** These alerts score *intrinsic electrophilic
reactivity* — the chemistry of the isolated molecule towards a peptide nucleophile. They are
deliberately blind to everything that decides whether a real formulation sensitises anyone:

* **Dose and concentration.** EC3 is a dose metric. A potent haptenating group at 0.001 % behaves
  very differently from the same group at 5 %, and nothing in the structure says which you used.
* **Formulation.** Encapsulation, esterification, pH, chelation and the vehicle all change how much
  reactive species ever reaches viable epidermis.
* **Bioavailability and metabolism.** A molecule that cannot cross the stratum corneum, or that is
  hydrolysed or conjugated before it gets there, cannot sensitise however reactive it looks on
  paper. The cLogP term is a crude proxy for this and no more.
* **Established clinical use.** The alerts carry no knowledge of exposure history.

Two consequences visible in the shipped demo, both of which are the screen behaving correctly
rather than failing:

* **Dexamethasone** scores `Strong-Extreme` on its α,β-unsaturated ketone and lactone-like motifs.
  It is a widely used topical anti-inflammatory and is not a clinically important sensitiser. The
  alert is reporting a genuine reactive motif on a molecule whose real-world behaviour is governed
  by dose and decades of clinical use.
* **Withaferin A and Withanolide A** score `Strong-Extreme` on their enone and epoxide groups.
  Those groups are real, and are exactly why withanolides are electrophilic Nrf2 activators — the
  mechanism that makes them interesting is the mechanism that fires the alert.

Read the output as *"this molecule carries a reactive motif, so a TG 442C/442D/442E package should
confirm it at your use concentration"*, never as *"this ingredient is a sensitiser"*. A molecule
with **no** alert is the more informative result, because the absence of an electrophilic
mechanism is harder to argue away than its presence.

### 8.3 Phototoxicity (ICH S10 / OECD TG 432 triage)

14 chromophore alerts: psoralens/furocoumarins, coumarins, benzophenones, anthraquinones,
tetracyclines, fluoroquinolones, nitroaromatics, halogenated aromatics, azo dyes, polyenes,
stilbenes, aryl enones (chalcones/curcuminoids), phenothiazines, porphyrins. Nitro groups are
written to match both the neutral and the charge-separated RDKit form.

The conjugation rule is a catch-all for chromophores no named alert covers, so its threshold is set
by the **absorption window the guidelines care about, 290–700 nm**, not by ring count. It is
**14 bonds**. Below it sit benzene (6), benzamide and chromanol (8–9), naphthalene (11, λmax
275 nm) and caffeine (12, λmax 273 nm) — all of which absorb outside the window and must not fire.
Above it sit stilbene (15), anthracene (16), psoralen (16) and tetracycline (18). An earlier
threshold of 8 flagged niacinamide and tocopherol, and 11 flagged naphthalene and caffeine; none of
those are phototoxic. Curcuminoids and chalcones reach only 12 conjugated bonds but do absorb
in-window, and conjugation length cannot separate them from caffeine, so they are caught by the
named `PHOTO_ARYL_ENONE` alert. That alert requires a ketone, so cinnamaldehyde — an aryl enal,
a sensitiser rather than a photosensitiser — stays clear of it.

With measured UV-Vis molar extinction coefficients, the regulatory triage threshold applies
directly: **ε ≥ 1000 L mol⁻¹ cm⁻¹ anywhere in 290–700 nm** forces a HIGH alert and cites the
guideline; a value below the cut-off is recorded as supporting a testing waiver.

The HOMO–LUMO rule (gap ≤ 4.3 eV) fires **only** on genuine xtb/psi4 energies. The RDKit proxy gap
is too coarse to justify a hazard flag and is never used for it.

### 8.4 What these screens are not

They are R&D triage proxies. They do not replace OECD TG 404/439/431, TG 442C (DPRA), TG 442D
(KeratinoSens), TG 442E (h-CLAT), TG 432 (3T3 NRU phototoxicity), ICH S10, or human patch testing,
and they are not a regulatory clearance of any kind.

---

## 9. Statistics

**Descriptives** per target and per chemical class: n, mean, SD, SEM, median, Q1/Q3, IQR, min, max,
95 % CI of the mean, CV %.

**Assumption-driven test selection**, recorded in the output table:

1. Shapiro-Wilk per group (n ≥ 3); Levene for variance homogeneity.
2. Two groups → Welch's t-test if all groups pass normality, else Mann-Whitney U.
   Three or more → Welch ANOVA (Alexander-Govern) if normal, else Kruskal-Wallis H.
3. Post-hoc → Tukey HSD with confidence intervals (parametric) or pairwise Mann-Whitney with Holm
   correction (the Dunn-equivalent rank comparison).
4. Family-wise correction across all reported p-values: Benjamini-Hochberg FDR (default),
   Bonferroni or Holm.

**Effect sizes are always reported**: Hedges' g (two groups, parametric), rank-biserial r (two
groups, non-parametric), η² (parametric omnibus), ε² (Kruskal-Wallis).

**Correlation and agreement**: Pearson r and Spearman ρ with percentile-bootstrap 95 % CIs, plus
Lin's concordance correlation coefficient — association and agreement are not the same thing, and
a rescore that correlates perfectly but sits on a different scale should be visible as such.

**Classification** (when actives/decoys are supplied): AUROC with bootstrap CI, PR-AUC, and
enrichment factors at 1 %, 5 % and 10 %. Computed **per target**, plus a best-across-panel
consensus row — pooling a ligand × target matrix would count each ligand once per target and
inflate the sample.

**Caveat blocks** are printed in every report: *in silico* scores are hypotheses; predicted marker
modulation is a model output and not an assay result; safety alerts are screening proxies;
penetration parameters are theoretical; and with small ligand panels, confidence intervals are wide
and one compound can dominate a group comparison.

---

## 10. Reproducibility checklist

* [x] One seed governs Python, NumPy and every stage; child seeds derive deterministically from
      ligand and target names.
* [x] The resolved configuration is written into the report bundle.
* [x] Grid-box centre, dimensions, mode and provenance are recorded per target.
* [x] Engine name and version are recorded per docking result.
* [x] A manifest indexes every artefact and repeats the disclaimer and caveats.
* [x] Identical-seed runs are asserted to give identical scores in the test suite.
* [x] Demo fixtures are regenerated and byte-compared in CI.
* [x] No default code path touches the network.
