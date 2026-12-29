#!/usr/bin/env bash
# End-to-end demo: 24 cosmetic actives x 8 skin targets, mock engine, no network, no binaries.
#
#   ./examples/run_demo.sh            # full pipeline into reports/demo-run
#   ENGINE=vina ./examples/run_demo.sh  # same run with AutoDock Vina, if installed
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

ENGINE="${ENGINE:-mock}"
OUT="${OUT:-reports/demo-run}"

echo "=== insilico-derm demo: engine=${ENGINE}, out=${OUT} ==="
insilico-derm pipeline \
  --config configs/default.yaml \
  --ligands data/demo/ingredients.csv \
  --receptors data/demo/receptors \
  --assays data/demo/assays/hacat_elisa_demo.csv \
  --uv-epsilon data/demo/uv_epsilon_demo.csv \
  --engine "${ENGINE}" \
  --out "${OUT}"

echo
echo "=== Dermo-cosmetic master summary (schema + first rows) ==="
python - "$OUT" <<'PY'
import sys, pandas as pd
out = sys.argv[1]
pd.set_option("display.width", 220)
pd.set_option("display.max_colwidth", 26)

master = pd.read_csv(f"{out}/tables/dermo_cosmetic_master_summary.csv")
print("columns:", list(master.columns))
print(master.head(5).to_string(index=False))

print("\n=== Cosmetic safety scorecard ===")
safety = pd.read_csv(f"{out}/tables/safety_scorecard.csv")
print(safety[["Ingredient", "Irritation Tier", "DPRA Alert Domain",
              "LLNA Potency Proxy", "Phototoxicity Alert",
              "Overall Safety Flag"]].head(10).to_string(index=False))

print("\n=== Predicted marker modulation (TNF-alpha, strongest first) ===")
markers = pd.read_csv(f"{out}/tables/marker_predictions.csv")
tnf = markers[markers["marker"] == "TNF_ALPHA"].nsmallest(5, "predicted_pct_change")
print(tnf[["ingredient", "c_eff_uM", "target_occupancy", "predicted_pct_change",
           "pct_change_ci95_low", "pct_change_ci95_high", "provenance"]].to_string(index=False))

print("\n=== Statistical comparisons ===")
stats = pd.read_csv(f"{out}/tables/statistical_comparisons.csv")
print(stats[["variable", "grouping", "test", "statistic", "p_value_raw",
             "p_value_adjusted", "effect_size", "effect_size_metric",
             "significant"]].to_string(index=False))
PY

echo
echo "Report: ${OUT}/report.md and ${OUT}/report.html"
echo "Figures: $(ls "${OUT}/figures" | tr '\n' ' ')"
