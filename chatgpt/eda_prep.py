"""Clean the MLNN assignment workbook and save four EDA plots.

Dependencies: pandas, openpyxl, numpy, matplotlib, scipy, seaborn.
Run: python eda_prep.py [--input PATH] [--figures DIR]
"""

import argparse
import math
import re
from pathlib import Path
from warnings import warn

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import gaussian_kde

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "../data/MLNN_assignment_data_2026A.xlsx"
MISSING = {"", "?", "n/a", "none", "missing", "null"}
TARGET = {
    "0": 0, "zero": 0, "false": 0, "no": 0, "negative": 0, "neg": 0,
    "1": 1, "true": 1, "yes": 1, "positive": 1, "pos": 1,
}
QUOTES = (('"', '"'), ("'", "'"), ("“", "”"), ("‘", "’"))
NUMERIC = r"[+-]?(?:\d+(?:[.,]\d+)?|[.,]\d+)(?:[eE][+-]?\d+)?"
# One decimal separator, followed by an optional unit such as mg/dL or mm Hg.
NUMBER = re.compile(
    rf"({NUMERIC})\s*(?:\(?[A-Za-zµμ%°][\w\s%°µμ/²³^.*·−-]*\)?)?"
)
NAMES = ["Negative (0)", "Positive (1)"]


def normalize_text(value):
    token = value.strip().casefold()
    for left, right in QUOTES:
        if token.startswith(left):
            end = token.find(right, 1)
            if end != -1:
                # Accept quotes around the whole cell or just the number.
                token = f"{token[1:end].strip()} {token[end + 1:].strip()}".strip()
            elif left in ("'", "‘"):
                # Also accept an Excel-style leading apostrophe.
                token = token[1:].strip()
            break
    return token.replace("−", "-")


def parse(value, *, target=False, bp=False):
    if pd.isna(value):
        return np.nan
    if isinstance(value, str):
        token = normalize_text(value)
        if token in MISSING:
            return np.nan
        if target and token in TARGET:
            return float(TARGET[token])
        if target:
            if re.fullmatch(NUMERIC, token) is None:
                raise ValueError(f"Unrecognized outcome {value!r}")
        else:
            token = re.sub(r"^zero\b", "0", token)
            match = NUMBER.fullmatch(token)
            if match is None:
                raise ValueError(f"Unrecognized feature value {value!r}")
            token = match[1]
        value = token.replace(",", ".")
    number = float(value)
    if not np.isfinite(number) or (target and number not in (0, 1)):
        raise ValueError(f"Invalid value {value!r}")
    return np.nan if bp and number == -999 else number


def find_column(columns, *aliases):
    def key(name):
        name = re.split(r"[\[(]", str(name), maxsplit=1)[0]
        return re.sub(r"[^a-z0-9]", "", name.casefold())

    matches = [name for name in columns if key(name) in aliases]
    if len(matches) != 1:
        raise ValueError(f"Expected one column matching {aliases}; found {matches}. "
                         f"Available columns: {list(columns)}")
    return matches[0]


def load_data(path):
    raw = pd.read_excel(path, sheet_name="Data", header=1, dtype=object,
                        keep_default_na=False, engine="openpyxl")
    raw.columns = [str(name).strip() for name in raw.columns]
    if not raw.columns.is_unique:
        raise ValueError("Column names are not unique after trimming whitespace.")
    target = find_column(raw.columns, "outcome", "target", "outcometarget",
                         "targetoutcome", "class", "diabetes", "diabetesoutcome",
                         "diabetesstatus", "diabetespositive")
    bp = find_column(raw.columns, "bloodpressure", "bp", "diastolicbp",
                     "diastolicbloodpressure", "bloodpressuremmhg")
    glucose = find_column(raw.columns, "glucose", "glucoselevel", "plasmaglucose",
                          "glucosemgdl", "plasmaglucoseconcentration")
    pregnancies = find_column(raw.columns, "pregnancies", "pregnancy", "preg",
                              "numberofpregnancies", "numtimespregnant")
    features = [name for name in raw.columns if name != target]

    # Match all original cells, including their types, before normalization.
    exact = raw.apply(lambda s: s.map(lambda v: (type(v).__name__, v)))
    duplicate = exact.duplicated(keep="first")
    clean = pd.DataFrame(index=raw.index)
    recovered_features = recovered_target = 0
    for name in raw.columns:
        values = []
        for row, value in enumerate(raw[name], start=3):
            try:
                parsed = parse(value, target=name == target, bp=name == bp)
            except (ValueError, TypeError) as exc:
                raise ValueError(f"Data! row {row}, column {name!r}: {exc}") from exc
            values.append(parsed)
            if isinstance(value, str) and pd.notna(parsed):
                if name == target:
                    recovered_target += 1
                else:
                    recovered_features += 1
        clean[name] = values

    checks = {
        "Recovered feature strings": (recovered_features, 396),
        "Recovered target strings": (recovered_target, 326),
        "Missing cells before deduplication": (int(clean.isna().sum().sum()), 157),
        "Exact duplicate rows removed": (int(duplicate.sum()), 8),
    }
    for label, (actual, expected) in checks.items():
        print(f"{label}: {actual} (expected {expected})")
        if actual != expected:
            warn(f"{label}: got {actual}, expected {expected}.", stacklevel=2)
    retained = clean.loc[~duplicate].reset_index(drop=True)
    print(f"Missing cells after deduplication: {retained.isna().sum().sum()}")
    return retained, features, target, glucose, pregnancies


def save(fig, folder, filename):
    fig.savefig(folder / filename, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_outcomes(data, target, colors, folder):
    counts = data[target].value_counts().reindex([0, 1], fill_value=0)
    total = counts.sum()
    if not total:
        raise ValueError("No known outcomes to plot.")
    pct = counts * 100 / total
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), layout="constrained")
    for ax, values, label, fmt in zip(
        axes, (counts, pct), ("Count", "Percent of known outcomes"), ("{:,.0f}", "{:.1f}%")
    ):
        bars = ax.bar(NAMES, values, color=colors, width=0.62)
        ax.bar_label(bars, labels=[fmt.format(v) for v in values], padding=4)
        ax.axhline(values.max(), color=colors[1], linestyle="--", linewidth=1,
                   label="Majority class")
        ax.set(ylabel=label, ylim=(0, values.max() * 1.28))
        ax.legend(loc="upper right", frameon=False)
    fig.suptitle(f"Outcome distribution · {total:,} known outcomes")
    save(fig, folder, "01_outcome_distribution.png")


def plot_distributions(data, features, target, colors, folder):
    rows = math.ceil(len(features) / 3)
    fig, axes = plt.subplots(rows, 3, figsize=(12, 3.0 * rows), squeeze=False,
                             layout="constrained")
    for ax, feature in zip(axes.flat, features):
        groups = [data.loc[data[target].eq(c), feature].dropna().to_numpy()
                  for c in (0, 1)]
        pooled = np.concatenate(groups)
        ax.set(title=feature, ylabel="Density")
        if not pooled.size:
            ax.text(0.5, 0.5, "No observations", transform=ax.transAxes, ha="center")
            continue
        bins = np.histogram_bin_edges(pooled, bins="auto")
        grid = np.linspace(bins[0], bins[-1], 250)
        for values, color in zip(groups, colors):
            if not values.size:
                continue
            ax.hist(values, bins=bins, density=True, color=color, alpha=0.36,
                    edgecolor=color, linewidth=0.65)
            if np.unique(values).size >= 2:
                ax.plot(grid, gaussian_kde(values)(grid), color=color, linewidth=1.8)
    for ax in list(axes.flat)[len(features):]:
        ax.set_visible(False)
    from matplotlib.patches import Patch

    fig.legend([Patch(color=c) for c in colors], NAMES, ncol=2,
               loc="outside upper center", frameon=False)
    save(fig, folder, "02_class_histogram_kde.png")


def plot_spearman(data, features, folder):
    corr = data[features].corr(method="spearman", min_periods=2)
    mask = np.triu(np.ones(corr.shape, dtype=bool), k=1)
    size = max(7, 0.8 * len(features))
    fig, ax = plt.subplots(figsize=(size + 1, size), layout="constrained")
    sns.heatmap(corr, mask=mask, cmap="PuBu", vmin=-1, vmax=1, square=True,
                annot=True, fmt=".2f", linewidths=0.5, ax=ax,
                cbar_kws={"label": "Spearman ρ"})
    ax.set_title("Feature correlations · pairwise complete observations")
    plt.setp(ax.get_xticklabels(), rotation=40, ha="right")
    plt.setp(ax.get_yticklabels(), rotation=0)
    save(fig, folder, "03_spearman_lower_triangle.png")


def plot_prevalence(data, target, glucose, pregnancies, palette, folder):
    complete = data[[target, glucose, pregnancies]].dropna().copy()
    labels = ["Low", "Middle", "High"]
    if not len(complete):
        raise ValueError("No complete rows for the prevalence plot.")
    try:
        complete["tertile"], edges = pd.qcut(
            complete[glucose], 3, labels=labels, retbins=True
        )
    except ValueError as exc:
        raise ValueError("Glucose ties prevent three distinct quantile bins.") from exc

    grouped = complete.groupby([pregnancies, "tertile"], observed=True)[target]
    prevalence = (100 * grouped.mean()).unstack().reindex(columns=labels)
    sizes = grouped.size().unstack().reindex_like(prevalence)
    x = np.arange(len(prevalence))
    width = 0.26
    fig, ax = plt.subplots(figsize=(max(9, 0.96 * len(x)), 5), layout="constrained")
    for i, (label, color) in enumerate(zip(labels, palette)):
        observed = prevalence[label].notna().to_numpy()
        left = "[" if i == 0 else "("
        bars = ax.bar(x[observed] + (i - 1) * width, prevalence.loc[observed, label],
                      width=width, color=color, edgecolor=palette[-1], linewidth=0.6,
                      label=f"{label} {left}{edges[i]:.4g}, {edges[i + 1]:.4g}]")
        ax.bar_label(bars, labels=[f"n={int(n)}" for n in sizes.loc[observed, label]],
                     padding=2, fontsize=7, rotation=90)
    ax.set(xticks=x, xticklabels=[f"{v:g}" for v in prevalence.index],
           xlabel="Pregnancies", ylabel="Positive outcome (%)", ylim=(0, 116),
           yticks=np.arange(0, 101, 20))
    fig.suptitle("Positive outcome prevalence by pregnancies and glucose tertile")
    ax.legend(title="Glucose tertile", loc="lower center", bbox_to_anchor=(0.5, 1.02),
              ncol=3, frameon=False)
    save(fig, folder, "04_prevalence_pregnancies_glucose.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=SOURCE)
    parser.add_argument("--figures", type=Path, default=HERE / "figures")
    args = parser.parse_args()

    data, features, target, glucose, pregnancies = load_data(args.input)
    args.figures.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="PuBu")
    cmap = plt.get_cmap("PuBu")
    colors = [cmap(0.45), cmap(0.89)]
    palette = [cmap(level) for level in (0.32, 0.60, 0.88)]
    plot_outcomes(data, target, colors, args.figures)
    plot_distributions(data, features, target, colors, args.figures)
    plot_spearman(data, features, args.figures)
    plot_prevalence(data, target, glucose, pregnancies, palette, args.figures)


if __name__ == "__main__":
    main()