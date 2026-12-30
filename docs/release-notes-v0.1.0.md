# v0.1.0 — Initial Dermo-Cosmetic In Silico Pipeline (Mock-Engine Demo)

**Suggested tag:** `v0.1.0-mock-demo` (or `v0.1.0` with *Set as a pre-release* ticked on GitHub)

> **⚠ MOCK ENGINE — DO NOT CITE AS SCIENTIFIC RESULTS**
> This release ships with the descriptor-based `mock` docking engine enabled by default so CI,
> unit tests and the demo report run reproducibly without external binaries. All docking scores
> (ΔG), inhibition constants (K<sub>i</sub>), marker-modulation percentages (`ROS`, `TNF-α`,
> `IL-6`, `IL-1β`, `MMP-1`) and cosmetic safety alerts in the demo output are **synthetic
> computational hypotheses for R&D triage only** — not physical measurements and not regulatory
> determinations. For real affinities run `insilico-derm install-deps`, then
> `insilico-derm fetch-receptors`, then the pipeline with `--engine vina`.

## Overview

`insilico-derm` v0.1.0 is an open-source, config-driven Python pipeline for machine-learning-assisted *in
silico* molecular docking, dermo-cosmetic skin-layer penetration modelling, ADME/T and cosmetic
safety alert screening, and automated statistical reporting.

## Key capabilities

- **Structure preparation and physicochemical gate.** Receptor and ligand standardisation,
  Lipinski's Rule of Five, QED, LogD at the skin surface (pH 5.5) and in the viable layers
  (pH 7.4), and PAINS/Brenk alert flags.
- **One-command dependency bootstrap.** `insilico-derm install-deps` pip-installs Open Babel and
  Meeko as prebuilt wheels and downloads the official statically linked AutoDock Vina binary;
  `insilico-derm doctor` reports what is present, what is missing and the exact command that
  installs it; `environment.yml` covers Windows and Apple Silicon via conda-forge.
- **Automatic receptor retrieval.** `insilico-derm fetch-receptors` downloads and prepares a real
  structure for every panel target from the RCSB PDB (17 of 18; NOX4 has no experimental human
  structure and is reported as an explicit skip), locating each co-crystal ligand for grid-box
  placement and recording method, resolution and R-free per entry.
- **Modular docking and AI/ML rescoring.** Pluggable engine interface (AutoDock Vina, smina,
  GNINA, plus a deterministic `mock` engine for CI and demos), scaffold-split gradient-boosted
  ensemble rescoring with explicit leakage audits (`leakage_clean=True`), and pose/interaction
  fingerprinting.
- **Dermo-cosmetic skin-layer pharmacology (`skin_pharma`).** Potts–Guy log K<sub>p</sub>,
  steady-state flux and lag-time proxies, 500 Da barrier flags, and an 18-target skin panel
  mapped across stratum corneum, viable epidermis and papillary/reticular dermis.
- **Quantitative marker and calibration engine.** Two-mode surrogate (Hill occupancy with Monte
  Carlo 95 % uncertainty intervals) plus an experimental CSV calibration adapter with automatic
  reliability verdicts (`UNRELIABLE` on underpowered fits).
- **Cosmetic safety and alert layer (`safety`).** Tiered *in silico* screening proxies for skin
  irritation and corrosion, sensitisation (DPRA electrophilic domains, pre-/pro-haptens, LLNA
  potency proxy) and phototoxicity (UV chromophores plus the optional experimental UV-Vis
  ε ≥ 1000 L·mol⁻¹·cm⁻¹ cutoff).
- **Deterministic reporting bundle.** Markdown, single-document HTML, CSV/JSON tables and nine
  publication-ready figures, alongside automatic normality-checked hypothesis tests (Welch ANOVA
  / Kruskal-Wallis with FDR correction) and correlation and classification tables.

## Key fixes and integrity hardening in v0.1.0

- **Pose seating and steric clash prevention.** Unguarded rigid placement in the mock engine is
  replaced by in-place reorientation plus a bisection nudge-out; polar pairs under 2.2 Å are now
  recorded as clashes rather than hydrogen bonds. The demo reports **0 clashes, a 2.4 Å minimum
  hydrogen-bond distance and at most 18 hydrogen bonds** per pose.
- **Misplaced binding-box safeguard.** An explicit `site_center` with no receptor atom within
  10 Å now falls back to a derived box with a loud warning. This fixed the empty `TNF_ALPHA`
  contacts: 18 of 24 ligands now report contacts there.
- **Schema, HTML and statistical guardrails.**
  - A single `<!doctype html>` per report, enforced by test; inline Markdown is converted
    properly inside `.warning` banners.
  - Merge-collision guard that blocks unintended `*_x`/`*_y` duplicates while preserving the
    legitimate `center_x`/`size_y` grid columns.
  - A blank `reference_dg` now names the control that was expected and why no value exists;
    `lle` stays blank unless a measured pIC<sub>50</sub> is supplied, because deriving one from a
    docking score would be a fabrication.
  - `AMES_MICHAEL` tightened so both alkene carbons and the carbonyl carbon must be free of O/N,
    clearing ascorbic acid, 3-O-ethyl ascorbic acid and ferulic acid while retaining acrolein,
    methyl vinyl ketone, cinnamaldehyde and benzoquinone.
  - Enrichment factors are withheld, with the reason stated, when the top N % holds fewer than
    five compounds; class imbalance is noted per row.
  - An explicit `UNRELIABLE` calibration verdict for underpowered fits (for example n = 9 with
    three predictors).
  - The phototoxicity conjugation threshold is set by the 290–700 nm window the guidelines screen
    on rather than by ring count, so naphthalene and caffeine no longer fire; curcuminoids and
    chalcones are caught by a named aryl-enone alert instead.
- **Documentation and testing.** Worked intrinsic-reactivity notes in `docs/protocol.md` for
  dexamethasone and the withanolides (enone and epoxide motifs), the `MOCK ENGINE — DO NOT CITE`
  badge at the top of `README.md`, and a suite expanded to **215 passing tests** including 31
  physics and schema contract tests, with `ruff` and `mypy` clean.

## Regulatory disclaimer

All outputs are *in silico* screening proxies for R&D prioritisation. They do not replace OECD
TG 404/439/431 (irritation and corrosion), TG 442C (DPRA), TG 442D (KeratinoSens), TG 442E
(h-CLAT), TG 432 (3T3 NRU phototoxicity), ICH S10, validated *in vitro* ELISA/DCFDA assays, or
human patch testing.

---

## Pre-push verification

Run before creating the repository and pushing. Results recorded on 2026-12-30:

| # | Check | Command | Result |
| --- | --- | --- | --- |
| 1 | Working tree clean | `git status --short` | clean, nothing staged |
| 1 | Commits on branch | `git log --oneline -n 5` | 3 commits |
| 1 | No secrets or artifacts tracked | `git ls-files \| grep -Ei '\.env\|credential\|secret\|\.key\|\.pem\|reports/'` | none; 77 files, largest 36 KB |
| 2 | Lint | `ruff check .` | All checks passed |
| 2 | Type check | `mypy src` | no issues in 43 source files |
| 2 | Tests | `pytest` | 215 passed |
| 3 | Mock badge | top of `README.md` | present (line 19) |
| 3 | Licence | `LICENSE` | MIT, committed |
| 3 | Protocol examples | `docs/protocol.md` | dexamethasone and withanolide notes committed |
| 4 | Demo fixtures reproducible | `python scripts/make_demo_receptors.py --check` | all 8 match the generator |

Remaining steps, once the empty repository exists at `NITS-IIMA/insilico-derm`:

```bash
git remote add origin https://github.com/NITS-IIMA/INSILICO-DERM.git
git branch -M main
git push -u origin main
```

Then confirm GitHub Actions passes on `main`, and tag as a pre-release so downstream users know
this ships with the mock engine rather than validated Vina or GNINA benchmarks.
