# MLNN assignment

## Reproducing the report

Use Python 3.12.16 in a fresh environment. From this folder, run `python -m pip install -r requirements.txt` before running the analysis. This installs the library versions used to reproduce the report, including XGBoost 3.1.2.

Keep `eda_prep.py` and `train_compare.py` in the same directory. The default
workbook path is `../data/MLNN_assignment_data_2026A.xlsx` relative to the
scripts. The workbook must contain a sheet called `Data` with headers on Excel row 2.

## Setup and run

Use Python 3.10 or later. In a virtual environment, run:

```sh
python -m pip install -r requirements.txt
python eda_prep.py
python train_compare.py
```

Both scripts accept `--input /path/to/workbook.xlsx` and `--figures /path/to/figures`.
Training also accepts `--results /path/to/results_summary.json`.

## Cleaning and outputs

- The shared loader recognizes `Outcome / Target` and `glucose_level (mg/dL)`.
  It reads quoted numbers, decimal commas, unit suffixes, and `zero`. Numeric
  zero stays zero in EDA. Missing markers and the BP `-999` sentinel become
  missing values.
- The workbook audit expects 396 recovered feature strings, 326 recovered
  outcome strings, and 157 missing cells **before** deduplication. It checks for
  eight exact duplicate rows using the original cell values and reports the
  remaining missing count separately. A count mismatch emits a warning.
- EDA saves the outcome distribution, class histogram/KDE grid, lower Spearman
  triangle, and prevalence by pregnancy count and glucose tertile as four
  300 DPI PNGs in `figures/`.
- Training uses stratified 77/23 and 67/33 splits at seed 449. Preprocessing
  runs inside each model pipeline: mask zeros in glucose, BP, skin thickness,
  insulin, and BMI, and mask ages outside 18–100. Add missing flags, impute with
  distance-weighted 7-neighbor KNN, and robust-scale the numeric features.
  Rows without outcomes are excluded from training.
- `results_summary.json` records default and tuned RF/XGB scores, F1 and
  specificity first, plus confusion counts and errors. Tuning selects by mean
  seven-fold F1. Two additional 300 DPI PNGs in `figures/` show the RF tree-count
  and XGB boosting-round curves on fixed inner validation splits.