# Contributing to insilico-derm

Thanks for helping. This package makes claims about chemistry, skin biology and safety, so the bar
for a change is: **can a reader tell exactly what was computed and how much to trust it?**

## Getting set up

```bash
git clone https://github.com/NITS-IIMA/insilico-derm.git
cd insilico-derm
python -m venv .venv && source .venv/bin/activate
pip install -e ".[all]"
ruff check src tests scripts && mypy && pytest -q
```

## Ground rules

1. **No silent fakery.** If an optional tool, service or label is unavailable, log the reason and
   return `None` or an explicitly tagged proxy. Never substitute a plausible number.
2. **Tag the provenance.** Any new output column that is a model result, a proxy or a measurement
   must carry or inherit a provenance tag (see `docs/protocol.md` §0).
3. **Cite the rule.** A new descriptor, threshold or SMARTS needs a docstring or config comment
   naming the source — a paper, an OECD guideline, or the reasoning if it is a modelling choice.
4. **Tests run offline.** No network, no external binaries, no large downloads. Use the synthetic
   fixtures in `data/demo/` or add a new one to `scripts/make_demo_receptors.py` (and keep
   `python scripts/make_demo_receptors.py --check` passing).
5. **Keep physics and ML apart.** A statistical rescore must not overwrite a docking score.
6. **Determinism.** Seed every RNG from the run seed via `insilico_derm.seeds`.

## Adding a structural alert

Alerts live in `configs/safety_alerts.yaml`, never in Python. Each entry needs `id`, `smarts`,
`mechanism` and, for irritation, `tier`. Then:

* Add a **positive and a negative** test case to `tests/test_skin_pharma.py` using a chemical whose
  behaviour is documented (a known sensitiser, a known non-sensitiser).
* Check the SMARTS against both RDKit aromatic perception and the Kekulé form where the ring can be
  perceived either way (isothiazolinones are the cautionary example), and against the
  charge-separated nitro form `[N+](=O)[O-]`.
* Make sure a benign cosmetic ingredient does not start failing: glycerin, niacinamide, panthenol
  and hyaluronic acid fragments are the canaries.

## Adding a docking engine

Subclass `DockingEngine` in `docking/external.py`, implement `dock`, register it in
`docking.runner.ENGINES`, and state the licence in the README table. Do **not** wrap a commercial
suite whose licence restricts redistribution of embedded interfaces — add an importer for its
output instead.

## Adding a target

Append to `configs/skin_targets.yaml` with `id`, `name`, `pdb_id`, `layer`, `cell_types`,
`process`, `marker`, annotated `site_residues` and a `positive_control`. Set
`requires_homology_model: true` when no experimental structure exists; the panel then excludes it
by default. Confirm the resolution and the co-crystallised ligand before relying on a structure.

## Pull requests

* `ruff check src tests scripts`, `mypy` and `pytest -q` must pass.
* Describe what the change computes and what it does not support.
* If the change alters a reported number, say which table and column, and why the new value is
  better justified than the old one.
