# MLNN diabetes coursework — EDA & model comparison

## Reproducing the report

Use Python 3.12.16 in a fresh environment. From this folder, run `python -m pip install -r requirements.txt` before running the analysis. This installs the library versions used to reproduce the report, including XGBoost 3.1.2.

Scripts for cleaning and modelling `MLNN_assignment_data_2026A.xlsx`
(sheet `Data`, headers on row 2) for the MLNN diabetes classification
assignment.

## Files

| File | Purpose |
|---|---|
| `eda_prep.py` | Loads and cleans the raw workbook, reports repair/missing/dedup counts, writes `MLNN_clean.csv`, saves EDA figures to `figures/`. |
| `train_compare.py` | Reuses `eda_prep`'s loader, adds biological missingness masking + flags, then compares plain vs. grid-tuned RandomForest/XGBoost on two stratified splits. Writes `results_summary.json` and saves learning-curve figures to `figures/`. |
| `requirements.txt` | Python dependencies for both scripts. |

## Setup

```bash
pip install -r requirements.txt
```

Expected layout:

```
project/
├── data/
│   └── MLNN_assignment_data_2026A.xlsx
└── src/                      (or wherever you run these from)
    ├── eda_prep.py
    ├── train_compare.py
    └── requirements.txt
```

`DATA_PATH` in `eda_prep.py` is `../data/MLNN_assignment_data_2026A.xlsx`
by default — relative to wherever you run the script from — so adjust it
if your folder structure differs.

## Running

```bash
python eda_prep.py        # cleans the data, writes MLNN_clean.csv + figures
python train_compare.py   # imports eda_prep, trains/compares models
```

## Header normalization

The raw sheet's headers aren't consistent (e.g. `Outcome / Target`,
`glucose_level (mg/dL)`, `Blood Pressure`, `SKIN_THICKNESS`,
`Insulin (mu U/ml)`, `Diabetes_Pedigree_Func`). `eda_prep.normalize_columns()`
reduces each header to a bare lowercase alphabetic key (stripping any
parenthetical unit, spaces, underscores and case) and matches it against a
small alias table to rename it to the canonical name used everywhere else
(`Pregnancies`, `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`,
`BMI`, `DiabetesPedigreeFunction`, `Age`, `Outcome`). If a header can't be
matched, it prints a warning naming the unmapped canonical column and the
raw headers seen, rather than failing with a `KeyError` further down the
pipeline. If your workbook introduces another header spelling, add it to
`CANONICAL_ALIASES` at the top of `eda_prep.py`.

## `eda_prep.py` — cleaning rules

1. **Feature cells** (`Pregnancies`, `Glucose`, `BloodPressure`,
   `SkinThickness`, `Insulin`, `BMI`, `DiabetesPedigreeFunction`, `Age`):
   strips quotes and unit suffixes (`mg/dL`, `mmHg`, `kg/m2`, `mu U/ml`,
   `years`, …), converts comma decimals (`72,5` → `72.5`) and written
   zero/one/two/… to digits. Each cell lands in one of three buckets:
   - `ok` — already numeric, no repair needed
   - `repaired` — a messy string was successfully parsed to a number
   - `missing` — blank, a recognised missing token (`?`, `n/a`, `None`,
     `missing`, …), or text that still doesn't parse
2. **Target cell** (`Outcome`): maps yes/no, true/false, pos/neg,
   positive/negative, and numeric/string 0/1 to `{0, 1}`.
3. **Biological masking is intentionally NOT done here.** Zero readings
   in Glucose/BloodPressure/SkinThickness/Insulin/BMI, the BloodPressure
   `-999` sentinel, and implausible Age are all valid-looking *data
   values* at this stage — treating them as missing is a modelling
   choice, and that's done in `train_compare.py` instead (see below). This
   script only flags genuine data-entry gaps (blanks/tokens/unparseable
   text), not physiologically implausible readings.
4. **Dedup**: exact-row duplicates are dropped with `drop_duplicates`.
   The repair/missing counts above are tallied *before* this step — dedup
   would otherwise silently undercount however many times a bad row was
   repeated.
5. **Report**: prints repaired/label-fixed/missing/post-dedup counts,
   checked against the brief's expected values where one exists (the
   missing count has none, since its definition no longer includes
   biological masking).

### Figures (`figures/`, PuBu palette, 300 DPI)

- `class_balance.png` — class counts and percentages, with a majority-class
  reference line.
- `feature_histograms_by_class.png` — histogram + KDE per feature, split by
  class.
- `spearman_lower_triangle.png` — Spearman correlation heatmap, lower
  triangle only.
- `prevalence_pregnancy_glucose.png` — diabetes prevalence by pregnancy
  count (8+ capped), with the three glucose-tertile bars grouped together
  within each pregnancy-count group (rather than as a separate panel).

## `train_compare.py` — modelling

- Calls `eda_prep.load_raw` / `clean_feature_columns` / `clean_target_column`
  / `drop_exact_duplicates` for the same cleaning as above, then **adds** the
  biological masking this script leaves out of `eda_prep.py`: implausible
  Age (<18 or >100), zero readings in Glucose/BloodPressure/SkinThickness
  /Insulin/BMI, and the BloodPressure `-999` sentinel are all set to
  missing, and a `<column>_was_missing` flag is added per feature.
- Two independent stratified train/test splits (test sizes 23% and 33%,
  seed 449); a fixed inner-validation subset is carved out of each
  training set for the learning-curve plots only.
- Pipeline: `KNNImputer(n_neighbors=7, weights="distance")` →
  `RobustScaler` → classifier, fit on the training set only.
- Compares a plain RandomForest/XGBoost against a 7-fold stratified
  grid-tuned RandomForest/XGBoost (`n_jobs=1`, XGBoost `nthread=1`,
  `eval_metric="logloss"`).
- `results_summary.json`: one entry per model per split, F1 and
  specificity first, then accuracy/precision/recall/balanced
  accuracy/ROC AUC/log-loss, confusion-matrix counts, best hyperparameters
  (tuned models only), and a short error note comparing missed vs. caught
  diabetics on Glucose/BMI.
- `figures/curves_test23.png` / `curves_test33.png`: RandomForest
  validation log-loss vs. number of trees, and XGBoost validation
  log-loss vs. boosting round, both read off the fixed inner-validation
  set for that split.