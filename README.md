# Explainable machine learning to predict delayed detection of infectious disease outbreaks in Uganda

Author: Charles Kiwalabye, Department of Computing, Faculty of Science and Technology, Victoria University, Kampala, Uganda (ORCID [0009-0000-9478-3509](https://orcid.org/0009-0000-9478-3509)).

Analysis code for: Kiwalabye C. *Explainable machine learning to predict delayed detection of infectious disease outbreaks in Uganda: a retrospective analysis of the national public health emergency compendium, 2000–2020.* (submitted to BMC Medical Informatics and Decision Making).

## Data

The data are not included in this repository. Download `Outbreak Timeliness Metrics Dataset.xlsx` from Figshare:
https://doi.org/10.6084/m9.figshare.21792668.v1

The analysis uses the sheet `CleanedWorksheet2000_2020`.

## How to run

Requires Python 3.11 or later.

```bash
pip install -r requirements.txt
bash run_all.sh "path/to/Outbreak Timeliness Metrics Dataset.xlsx"
```

On Windows without bash, run the seven `python` commands in `run_all.sh` one by one.

All random seeds are fixed (seed 2026), so the results should match the paper. Small differences can occur with other package versions.

## Scripts (in run order)

| Script | What it does | Outputs |
|---|---|---|
| `src/prep.py` | Selects the cohort, defines the outcome (>7 days start to detection) and builds predictors | `cohort.csv`, `flow.json` |
| `src/describe.py` | Descriptive statistics | Table 1, Figs 1–2 |
| `src/models.py` | Four models, 20 × 5-fold cross-validation with nested tuning, temporal validation (train ≤2018, test 2019–2020) | `cv_metrics_by_repeat.csv`, `temporal.json` |
| `src/temporal_extra.py` | Calibration and top-20% metrics for temporal validation | `temporal_extra.json` |
| `src/explain_sens.py` | SHAP for the random forest, stability across folds, sensitivity analyses | `explain_sens.json`, `shap_values.npy` |
| `src/figs_perf.py` | ROC, precision–recall and calibration plots | Fig 3 |
| `src/figs_shap.py` | SHAP summary, dependence and local explanation | Figs 4–5 |

## Licence

[Choose a licence, for example MIT, and add a LICENSE file.]
