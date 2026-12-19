#!/usr/bin/env bash
# Reproduces all results, tables and figures.
# Usage: bash run_all.sh path/to/Outbreak_Timeliness_Metrics_Dataset.xlsx
# Full run takes about 30 minutes on a 2-core laptop.
set -euo pipefail
DATA="${1:?Give the path to Outbreak_Timeliness_Metrics_Dataset.xlsx}"
OUT=output
mkdir -p "$OUT"
python src/prep.py "$DATA" "$OUT"                  # cohort, outcome, predictors
python src/describe.py "$OUT"                      # Table 1, Figs 1-2
python src/models.py "$OUT" 20                     # 20 x 5-fold CV + temporal validation
python src/temporal_extra.py "$OUT"                # temporal calibration and top-20% metrics
python src/explain_sens.py "$OUT" "Random forest"  # SHAP, stability, sensitivity analyses
python src/figs_perf.py "$OUT"                     # Fig 3
python src/figs_shap.py "$OUT"                     # Figs 4-5
echo "Done. Results are in $OUT/"
