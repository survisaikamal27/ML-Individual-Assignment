"""Compare default and tuned RF/XGB models using eda_prep.py's loader.

Dependencies: eda_prep.py's dependencies, scikit-learn >= 1.2, xgboost.
Run: python train_compare.py [--input PATH] [--results PATH] [--figures DIR]
"""

import argparse
import json
from pathlib import Path

# Import the loader first so its headless Matplotlib backend is set.
from eda_prep import HERE, SOURCE, find_column, load_data

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import KNNImputer, MissingIndicator
from sklearn.metrics import (
    average_precision_score, confusion_matrix, f1_score, log_loss,
    make_scorer, matthews_corrcoef, roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer, RobustScaler
from xgboost import XGBClassifier

SEED = 449
INNER_TEST_SIZE = 0.20
STEPS = (25, 50, 100, 150, 200, 300)
SPLITS = {"77/23": 0.23, "67/33": 0.33}
GRIDS = {
    "RF": {
        "model__n_estimators": (100, 300),
        "model__max_depth": (None, 8),
        "model__min_samples_leaf": (1, 4),
        "model__max_features": ("sqrt", 0.7),
    },
    "XGB": {
        "model__n_estimators": (100, 250),
        "model__max_depth": (2, 4),
        "model__learning_rate": (0.03, 0.10),
        "model__subsample": (0.8, 1.0),
    },
}


def mask_invalid(X, *, zero_columns, age_column):
    X = X.copy()
    X[zero_columns] = X[zero_columns].mask(X[zero_columns].eq(0))
    X[age_column] = X[age_column].where(X[age_column].between(18, 100))
    return X


def make_preprocessor(columns, glucose):
    bp = find_column(columns, "bloodpressure", "bp", "diastolicbp",
                     "diastolicbloodpressure", "bloodpressuremmhg")
    skin = find_column(columns, "skin", "skinthickness", "skinthicknessmm",
                       "skinfoldthickness", "tricepsskinfoldthickness")
    insulin = find_column(columns, "insulin", "seruminsulin", "2hourseruminsulin")
    bmi = find_column(columns, "bmi", "bodymassindex")
    age = find_column(columns, "age", "ageyears")
    return Pipeline([
        ("mask", FunctionTransformer(mask_invalid, kw_args={
            "zero_columns": [glucose, bp, skin, insulin, bmi],
            "age_column": age,
        })),
        ("combine", FeatureUnion([
            ("numeric", Pipeline([
                ("impute", KNNImputer(n_neighbors=7, weights="distance",
                                      keep_empty_features=True)),
                ("scale", RobustScaler()),
            ])),
            ("missing_flags", MissingIndicator(features="all")),
        ], n_jobs=1)),
    ])


def divide(numerator, denominator):
    return float(numerator / denominator) if denominator else 0.0


def specificity(y, pred):
    tn, fp, _, _ = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return divide(tn, tn + fp)


def evaluate(model, X, y):
    pred = model.predict(X)
    prob = model.predict_proba(X)[:, 1]
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y, pred, labels=[0, 1]).ravel())
    tnr = divide(tn, tn + fp)
    tpr = divide(tp, tp + fn)
    return {
        "scores": {
            "f1": float(f1_score(y, pred, zero_division=0)),
            "specificity": tnr,
            "accuracy": divide(tp + tn, len(y)),
            "balanced_accuracy": (tnr + tpr) / 2,
            "precision": divide(tp, tp + fp),
            "recall": tpr,
            "negative_predictive_value": divide(tn, tn + fn),
            "roc_auc": float(roc_auc_score(y, prob)),
            "average_precision": float(average_precision_score(y, prob)),
            "log_loss": float(log_loss(y, prob, labels=[0, 1])),
            "mcc": float(matthews_corrcoef(y, pred)),
        },
        "confusion_counts": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "errors": {
            "misclassified_count": fp + fn,
            "error_rate": divide(fp + fn, len(y)),
            "false_positive_rate": divide(fp, fp + tn),
            "false_negative_rate": divide(fn, fn + tp),
            "false_positive_rows": [int(i) for i in y.index[(y == 0) & (pred == 1)]],
            "false_negative_rows": [int(i) for i in y.index[(y == 1) & (pred == 0)]],
        },
    }


def fit_and_score(template, grid, cv, X_train, X_test, y_train, y_test):
    search = GridSearchCV(
        clone(template), grid,
        scoring={
            "f1": make_scorer(f1_score, zero_division=0),
            "specificity": make_scorer(specificity),
        },
        cv=cv, refit="f1", n_jobs=1, error_score="raise",
    )
    search.fit(X_train, y_train)
    i = search.best_index_
    results = search.cv_results_
    return {
        "selected_params": {k.removeprefix("model__"): v for k, v in search.best_params_.items()},
        "cv": {
            metric: {
                "mean": float(results[f"mean_test_{metric}"][i]),
                "std": float(results[f"std_test_{metric}"][i]),
                "fold_scores": [float(results[f"split{k}_test_{metric}"][i])
                                for k in range(cv.n_splits)],
            }
            for metric in ("f1", "specificity")
        },
        "test": evaluate(search.best_estimator_, X_test, y_test),
        "train": evaluate(search.best_estimator_, X_train, y_train),
    }


def curve_points(template, X_fit, X_val, y_fit, y_val):
    points = []
    for n in STEPS:
        # Keep all other model settings fixed so validation never chooses them.
        model = clone(template).set_params(model__n_estimators=n)
        model.fit(X_fit, y_fit)
        pred_val = model.predict(X_val)
        points.append({
            "n_estimators": n,
            "train_f1": float(f1_score(y_fit, model.predict(X_fit), zero_division=0)),
            "validation_f1": float(f1_score(y_val, pred_val, zero_division=0)),
            "validation_specificity": specificity(y_val, pred_val),
        })
    return points


def save_curve(summary, family, figures):
    xlabel, filename = {
        "RF": ("Number of trees", "rf_tree_count_curve.png"),
        "XGB": ("Boosting rounds", "xgb_boosting_round_curve.png"),
    }[family]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
    cmap = plt.get_cmap("PuBu")
    for ax, (split, result) in zip(axes, summary["splits"].items()):
        points = result["curves"][family]
        for key, label, color, style in (
            ("train_f1", "Inner train F1", cmap(0.49), "--"),
            ("validation_f1", "Validation F1", cmap(0.90), "-"),
            ("validation_specificity", "Validation specificity", cmap(0.67), ":"),
        ):
            ax.plot([p["n_estimators"] for p in points], [p[key] for p in points],
                    label=label, color=color, linestyle=style, marker="o", markersize=3)
        ax.set(title=f"{split} outer train/test", xlabel=xlabel, ylim=(0, 1.04))
        ax.grid(alpha=0.22)
    axes[0].set_ylabel("Score")
    axes[1].legend(loc="lower right", frameon=False)
    fig.suptitle(f"{family} · fixed inner validation split")
    fig.savefig(figures / filename, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def class_counts(y):
    return {str(label): int(y.eq(label).sum()) for label in (0, 1)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=SOURCE)
    parser.add_argument("--results", type=Path, default=HERE / "results_summary.json")
    parser.add_argument("--figures", type=Path, default=HERE / "figures")
    args = parser.parse_args()

    data, features, target, glucose, _ = load_data(args.input)
    labeled = data[target].notna()
    X, y = data.loc[labeled, features], data.loc[labeled, target].astype(int)
    prep = make_preprocessor(features, glucose)
    templates = {
        "RF": Pipeline([
            ("prep", clone(prep)),
            ("model", RandomForestClassifier(random_state=SEED, n_jobs=1)),
        ]),
        "XGB": Pipeline([
            ("prep", clone(prep)),
            ("model", XGBClassifier(objective="binary:logistic", eval_metric="logloss",
                                    random_state=SEED, n_jobs=1, nthread=1)),
        ]),
    }
    cv = StratifiedKFold(n_splits=7, shuffle=True, random_state=SEED)
    summary = {
        "seed": SEED,
        "cv_folds": cv.n_splits,
        "tuning_refit_metric": "f1",
        "inner_validation_fraction": INNER_TEST_SIZE,
        "missing_outcomes_excluded": int((~labeled).sum()),
        "error_row_index": "Zero-based index in the loader output after deduplication",
        "splits": {},
    }

    for split, test_size in SPLITS.items():
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=SEED
        )
        if min(class_counts(y_train).values()) < cv.n_splits:
            raise ValueError(f"{split} needs at least seven training examples per class.")
        X_fit, X_val, y_fit, y_val = train_test_split(
            X_train, y_train, test_size=INNER_TEST_SIZE,
            stratify=y_train, random_state=SEED,
        )
        result = {
            "class_counts": {
                "train": class_counts(y_train), "test": class_counts(y_test),
                "inner_train": class_counts(y_fit), "inner_validation": class_counts(y_val),
            },
            "models": {},
            "curves": {},
        }
        for family, template in templates.items():
            result["models"][family] = {}
            for variant, grid in (("default", {}), ("tuned", GRIDS[family])):
                comparison = fit_and_score(
                    template, grid, cv, X_train, X_test, y_train, y_test
                )
                result["models"][family][variant] = comparison
                scores = comparison["test"]["scores"]
                print(f"{split} {family} {variant}: "
                      f"F1={scores['f1']:.4f}, specificity={scores['specificity']:.4f}")
            result["curves"][family] = curve_points(template, X_fit, X_val, y_fit, y_val)
        summary["splits"][split] = result

    args.results.parent.mkdir(parents=True, exist_ok=True)
    args.figures.mkdir(parents=True, exist_ok=True)
    args.results.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n",
                            encoding="utf-8")
    for family in templates:
        save_curve(summary, family, args.figures)


if __name__ == "__main__":
    main()