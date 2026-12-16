"""
train_compare.py
-----------------
Model comparison for the MLNN diabetes coursework workbook. Reuses the
eda_prep loader/cleaning helpers for text/unit/comma/word-number and label
repair, then:

    1. biological/implausible-value masking -- Age <18 or >100, zero
       readings in Glucose/BloodPressure/SkinThickness/Insulin/BMI, and the
       BloodPressure -999 sentinel -- plus the "<col>_was_missing" flags
       are all done by MissingMasker, a scikit-learn transformer that is
       the FIRST step of the modelling pipeline. Because it's a pipeline
       step rather than a one-off dataframe edit before splitting, it gets
       (re)applied inside every train/test split, every inner-validation
       split, and every GridSearchCV fold, on that fold's own data only.
    2. for two independent stratified splits (test_size = 0.23 and 0.33,
       seed 449):
         - carves a fixed inner validation subset out of the training set
           (used only for the tree/round curves below)
         - fits a pipeline of MissingMasker -> KNNImputer(n_neighbors=7,
           weights="distance") -> RobustScaler -> classifier, on the
           training set only
         - compares a plain RandomForest / XGBoost against a 7-fold
           stratified grid-tuned RandomForest / XGBoost
           (n_jobs=1, XGB nthread=1, eval_metric="logloss")
    3. writes results_summary.json (F1 and specificity first, then the rest
       of the metrics, confusion counts, and a short error note)
    4. saves 300 dpi "tree curve" (RF, validation log-loss vs. number of
       trees) and "round curve" (XGBoost, validation log-loss vs. boosting
       round) figures per split -- both curves are read off the fixed inner
       validation set, preprocessed through the SAME MissingMasker ->
       KNNImputer -> RobustScaler pipeline (fit on that split's inner
       training fold only)

Run:
    python train_compare.py
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import KNNImputer
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
    log_loss, precision_score, recall_score, roc_auc_score,
)
from xgboost import XGBClassifier

import eda_prep as prep  # reuse the loader + text/label cleaning

warnings.filterwarnings("ignore", category=UserWarning)

# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
TEST_SIZES = [0.23, 0.33]
SEED = 449
INNER_VAL_FRAC = 0.20          # carved out of each training set, fixed per split

AGE_COL = "Age"
AGE_MIN, AGE_MAX = 18, 100
ZERO_INVALID_COLS = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

N_NEIGHBORS = 7
TREE_STEPS = list(range(25, 325, 25))     # n_estimators checkpoints for the RF curve

FIG_DIR = Path("figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_PATH = Path("results_summary.json")

DPI = 300
CMAP = "PuBu"
sns.set_theme(style="whitegrid", palette=CMAP)

RF_GRID = {
    "clf__n_estimators": [100, 300],
    "clf__max_depth": [None, 8],
    "clf__min_samples_leaf": [1, 3],
}
XGB_GRID = {
    "clf__n_estimators": [100, 300],
    "clf__max_depth": [3, 6],
    "clf__learning_rate": [0.05, 0.1],
}


# --------------------------------------------------------------------------- #
# Load + clean (loader from eda_prep) -- NO missingness marking here anymore
# --------------------------------------------------------------------------- #
def build_dataset():
    """Load + text/label-clean + dedup only. Biological masking (implausible
    Age, zero readings, BP -999 sentinel) and the "_was_missing" flags are
    NOT applied here -- they live in MissingMasker, the first step of the
    modelling pipeline below, so they get fit fresh on every split/fold
    instead of once on the whole dataset up front.
    """
    raw = prep.load_raw()
    df, _, _ = prep.clean_feature_columns(raw)
    df, _ = prep.clean_target_column(df)
    df, n_dupes = prep.drop_exact_duplicates(df)
    df = df.dropna(subset=[prep.TARGET_COL]).reset_index(drop=True)

    feature_cols = [c for c in prep.FEATURE_COLS if c in df.columns]
    X = df[feature_cols].astype(float)
    y = df[prep.TARGET_COL].astype(int)
    return X, y, feature_cols


# --------------------------------------------------------------------------- #
# MissingMasker -- biological masking + "_was_missing" flags as a pipeline step
# --------------------------------------------------------------------------- #
class MissingMasker(BaseEstimator, TransformerMixin):
    """Marks implausible Age, zero clinical readings, and the BloodPressure
    -999 sentinel as missing, and appends a "<col>_was_missing" flag for
    every feature column. Stateless (rule-based, not fit from data), but
    implemented as a transformer so it is applied fresh within every
    train/test split, inner-validation split, and GridSearchCV fold --
    never once on the full dataset before splitting.
    """

    def __init__(self, feature_cols=tuple(prep.FEATURE_COLS),
                 zero_invalid_cols=tuple(ZERO_INVALID_COLS),
                 age_col=AGE_COL, age_min=AGE_MIN, age_max=AGE_MAX,
                 bp_col=prep.BP_COL, bp_sentinel=prep.BP_SENTINEL):
        self.feature_cols = feature_cols
        self.zero_invalid_cols = zero_invalid_cols
        self.age_col = age_col
        self.age_min = age_min
        self.age_max = age_max
        self.bp_col = bp_col
        self.bp_sentinel = bp_sentinel

    def fit(self, X, y=None):
        return self  # rule-based, nothing to learn from the data

    def transform(self, X):
        X = pd.DataFrame(X, columns=self.feature_cols).copy() \
            if not isinstance(X, pd.DataFrame) else X.copy()

        if self.age_col in X.columns:
            implausible = (X[self.age_col] < self.age_min) | (X[self.age_col] > self.age_max)
            X.loc[implausible, self.age_col] = np.nan

        for col in self.zero_invalid_cols:
            if col in X.columns:
                X.loc[X[col] == 0, col] = np.nan

        if self.bp_col in X.columns:
            X.loc[X[self.bp_col] == self.bp_sentinel, self.bp_col] = np.nan

        flags = pd.DataFrame(index=X.index)
        for col in self.feature_cols:
            if col in X.columns:
                flags[f"{col}_was_missing"] = X[col].isna().astype(int)

        return pd.concat([X, flags], axis=1)

    def get_feature_names_out(self, input_features=None):
        cols = list(self.feature_cols)
        return np.array(cols + [f"{c}_was_missing" for c in cols])


# --------------------------------------------------------------------------- #
# Pipeline / model builders
# --------------------------------------------------------------------------- #
def make_preprocessing() -> Pipeline:
    """MissingMasker -> KNNImputer -> RobustScaler, with no classifier.
    Shared by the full model pipelines and by the inner-validation curves,
    so every consumer masks/flags/imputes/scales identically.
    """
    return Pipeline(steps=[
        ("mask", MissingMasker()),
        ("impute", KNNImputer(n_neighbors=N_NEIGHBORS, weights="distance")),
        ("scale", RobustScaler()),
    ])


def make_pipeline(clf) -> Pipeline:
    pipe = make_preprocessing()
    pipe.steps.append(("clf", clf))
    return pipe


def plain_rf():
    return RandomForestClassifier(random_state=SEED, n_jobs=1)


def plain_xgb():
    return XGBClassifier(
        n_jobs=1, nthread=1, eval_metric="logloss",
        random_state=SEED,
    )


def grid_search(clf, grid, X_train, y_train):
    pipe = make_pipeline(clf)
    cv = StratifiedKFold(n_splits=7, shuffle=True, random_state=SEED)
    gs = GridSearchCV(pipe, grid, cv=cv, scoring="f1", n_jobs=1, refit=True)
    gs.fit(X_train, y_train)
    return gs.best_estimator_, gs.best_params_


# --------------------------------------------------------------------------- #
# Metrics / error notes
# --------------------------------------------------------------------------- #
def specificity_score(y_true, y_pred) -> float:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return tn / (tn + fp) if (tn + fp) else float("nan")


def evaluate(name, model, X_test, y_test, best_params=None) -> dict:
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()

    result = {
        "model": name,
        "f1": round(f1_score(y_test, y_pred), 4),
        "specificity": round(specificity_score(y_test, y_pred), 4),
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "recall_sensitivity": round(recall_score(y_test, y_pred), 4),
        "balanced_accuracy": round(balanced_accuracy_score(y_test, y_pred), 4),
        "roc_auc": round(roc_auc_score(y_test, y_proba), 4),
        "log_loss": round(log_loss(y_test, y_proba), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }
    if best_params:
        result["best_params"] = best_params

    # error note: how FN (missed positives) differ from correctly caught TP,
    # on two clinically meaningful features, if present
    note_bits = []
    for col in ["Glucose", "BMI"]:
        if col in X_test.columns:
            fn_mean = X_test.loc[(y_test == 1) & (y_pred == 0), col].mean()
            tp_mean = X_test.loc[(y_test == 1) & (y_pred == 1), col].mean()
            fp_mean = X_test.loc[(y_test == 0) & (y_pred == 1), col].mean()
            tn_mean = X_test.loc[(y_test == 0) & (y_pred == 0), col].mean()
            note_bits.append(
                f"{col}: missed-diabetic mean {fn_mean:.1f} vs caught-diabetic "
                f"mean {tp_mean:.1f}; false-alarm mean {fp_mean:.1f} vs "
                f"true-negative mean {tn_mean:.1f}"
            )
    result["error_notes"] = (
        f"{fn} false negatives, {fp} false positives out of {len(y_test)} test "
        f"cases. " + "; ".join(note_bits)
    )
    return result


# --------------------------------------------------------------------------- #
# Curves (fixed inner validation set, read off during/after training)
# --------------------------------------------------------------------------- #
def _preprocess_inner(X_tr, X_val):
    """Fit the shared MissingMasker -> KNNImputer -> RobustScaler
    preprocessing on the inner training fold only, transform both the
    inner training fold and the inner validation fold through it. This is
    the exact same preprocessing used inside the model pipelines, so the
    curves reflect what the models actually train on.
    """
    pre = make_preprocessing().fit(X_tr)
    return pre.transform(X_tr), pre.transform(X_val)


def rf_tree_curve(X_tr, y_tr, X_val, y_val):
    """Validation log-loss vs. number of trees, via warm_start."""
    steps, losses = [], []
    rf = RandomForestClassifier(
        n_estimators=0, warm_start=True, random_state=SEED, n_jobs=1,
    )
    X_tr_t, X_val_t = _preprocess_inner(X_tr, X_val)

    for n in TREE_STEPS:
        rf.n_estimators = n
        rf.fit(X_tr_t, y_tr)
        proba = rf.predict_proba(X_val_t)[:, 1]
        steps.append(n)
        losses.append(log_loss(y_val, proba, labels=[0, 1]))
    return steps, losses


def xgb_round_curve(X_tr, y_tr, X_val, y_val, n_rounds=300):
    """Validation log-loss vs. boosting round, via XGBoost's own eval history."""
    X_tr_t, X_val_t = _preprocess_inner(X_tr, X_val)

    model = XGBClassifier(
        n_estimators=n_rounds, n_jobs=1, nthread=1, eval_metric="logloss",
        random_state=SEED,
    )
    model.fit(X_tr_t, y_tr, eval_set=[(X_val_t, y_val)], verbose=False)
    history = model.evals_result()["validation_0"]["logloss"]
    rounds = list(range(1, len(history) + 1))
    return rounds, history


def plot_curves(test_size, rf_curve, xgb_curve):
    (rf_steps, rf_losses), (xgb_rounds, xgb_losses) = rf_curve, xgb_curve

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    colors = sns.color_palette(CMAP, n_colors=6)

    axes[0].plot(rf_steps, rf_losses, marker="o", color=colors[4])
    axes[0].set_title("Random Forest: inner-validation log-loss vs. trees")
    axes[0].set_xlabel("Number of trees")
    axes[0].set_ylabel("Log-loss")

    axes[1].plot(xgb_rounds, xgb_losses, color=colors[4])
    axes[1].set_title("XGBoost: inner-validation log-loss vs. round")
    axes[1].set_xlabel("Boosting round")
    axes[1].set_ylabel("Log-loss")

    fig.suptitle(f"Learning curves — test size {test_size:.0%} split")
    fig.tight_layout()
    fname = FIG_DIR / f"curves_test{int(round(test_size * 100))}.png"
    fig.savefig(fname, dpi=DPI)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    X, y, feature_cols = build_dataset()
    all_results = []

    for test_size in TEST_SIZES:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=SEED,
        )

        # fixed inner validation set, carved out of this split's training data
        X_tr, X_val, y_tr, y_val = train_test_split(
            X_train, y_train, test_size=INNER_VAL_FRAC,
            stratify=y_train, random_state=SEED,
        )

        print(f"\n=== test_size={test_size:.0%}  "
              f"train={len(X_train)}  test={len(X_test)}  "
              f"(inner val={len(X_val)} of train) ===")

        # ---- plain models -------------------------------------------------
        rf_plain = make_pipeline(plain_rf()).fit(X_train, y_train)
        xgb_plain = make_pipeline(plain_xgb()).fit(X_train, y_train)

        all_results.append(evaluate(
            f"random_forest_plain_test{int(test_size*100)}", rf_plain, X_test, y_test))
        all_results.append(evaluate(
            f"xgboost_plain_test{int(test_size*100)}", xgb_plain, X_test, y_test))

        # ---- 7-fold stratified grid-tuned models ---------------------------
        rf_tuned, rf_best = grid_search(plain_rf(), RF_GRID, X_train, y_train)
        xgb_tuned, xgb_best = grid_search(plain_xgb(), XGB_GRID, X_train, y_train)

        all_results.append(evaluate(
            f"random_forest_tuned_test{int(test_size*100)}", rf_tuned, X_test, y_test,
            best_params=rf_best))
        all_results.append(evaluate(
            f"xgboost_tuned_test{int(test_size*100)}", xgb_tuned, X_test, y_test,
            best_params=xgb_best))

        for r in all_results[-4:]:
            print(f"  {r['model']:<32} F1={r['f1']:.3f}  "
                  f"specificity={r['specificity']:.3f}  AUC={r['roc_auc']:.3f}")

        # ---- curves on the fixed inner validation set ----------------------
        rf_curve = rf_tree_curve(X_tr, y_tr, X_val, y_val)
        xgb_curve = xgb_round_curve(X_tr, y_tr, X_val, y_val)
        plot_curves(test_size, rf_curve, xgb_curve)

    with open(RESULTS_PATH, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nScores written to {RESULTS_PATH}")
    print(f"Curves saved to {FIG_DIR}/ at {DPI} DPI.")


if __name__ == "__main__":
    main()