"""
eda_prep.py
-----------
EDA preprocessing for the MLNN diabetes coursework workbook
(MLNN_assignment_data_2026A.xlsx, sheet "Data", headers on row 2).

Column headers in the raw sheet are inconsistent (e.g. "Outcome / Target",
"glucose_level (mg/dL)", "Blood Pressure", "SKIN_THICKNESS",
"Insulin (mu U/ml)", "Diabetes_Pedigree_Func"); normalize_columns() maps
whatever variant shows up to the canonical names the rest of the script
(and train_compare.py) use.

Pipeline
    1. load the raw sheet, normalize headers to canonical names
    2. repair messy feature cells (unit strings, comma decimals, written
       zeros); separately tally successfully *repaired* strings vs. cells
       that turn out to be missing (blank, a recognised missing token, or
       unparseable) -- both tallies are taken before dedup, since dedup
       would otherwise undercount repeated bad rows
    3. repair messy target cells (yes/no, true/false, pos/neg,
       positive/negative, 0/1 -> {0,1}); every string cell that needed
       converting counts as a label fix, including plain text "0"/"1"
    4. count AND mask the BloodPressure -999 sentinel to NaN, adding it to
       the missing-cell tally. Unlike the other biological rules below,
       this one IS applied to the data here (not deferred to
       train_compare.py): -999 isn't a plausible reading under any
       interpretation, and leaving it in distorts the EDA figures directly
       (a bar near -1000 on the histogram, and it skews the Spearman
       correlations toward that outlier).
    5. NOTE: the REST of the biological/implausible-value masking (zero
       readings in Glucose/SkinThickness/Insulin/BMI, implausible Age) is
       intentionally NOT applied to the data here -- those remain
       ambiguous-looking valid data values at this stage, so masking them
       is left as a modelling decision inside train_compare.py's pipeline,
       fit per split/fold rather than once up front.
    6. drop exact duplicate rows
    7. print a cleaning report (checked against the expected counts where
       the brief gives one)
    8. save a set of PuBu, 300 dpi EDA figures to figures/

Run:
    python eda_prep.py
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
DATA_PATH = Path("../data/MLNN_assignment_data_2026A.xlsx")
SHEET_NAME = "Data"
HEADER_ROW = 1          # Excel row 2 -> pandas header index 1 (0-based)

FIG_DIR = Path("figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

OUT_CSV = Path("MLNN_clean.csv")

TARGET_COL = "Outcome"
BP_COL = "BloodPressure"
BP_SENTINEL = -999          # masked to NaN below (mask_bp_sentinel); also
                            # shared as a constant with train_compare.py

# canonical feature columns, in the order the rest of the project expects
FEATURE_COLS = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age",
]

# expected counts, used only to sanity-check the cleaning against the brief
EXPECTED = {
    "feature_fixes": 396,
    "label_fixes": 326,
    "missing": 157,
    "rows_after_dedup": 768,
}

DPI = 300
CMAP = "PuBu"
sns.set_theme(style="whitegrid", palette=CMAP)

MISSING_TOKENS = {
    "", "na", "n/a", "n.a.", "none", "null", "nan", "missing", "?", "-",
    "unknown", "nil",
}

WORD_NUMBERS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    "ten": "10",
}

TARGET_MAP = {
    "yes": 1, "no": 0,
    "true": 1, "false": 0,
    "pos": 1, "neg": 0,
    "positive": 1, "negative": 0,
    "1": 1, "0": 0,
    "1.0": 1, "0.0": 0,
}

UNIT_PATTERN = re.compile(
    r"(mg/dl|mmhg|mu u/ml|mu/ml|kg/m\^?2|kg/m2|kg|years old|years|yrs|yr|units|%)",
    flags=re.IGNORECASE,
)

# header-normalization aliases: canonical name -> alphabetic-only aliases
# that a raw header might reduce to (see _normalize_key)
CANONICAL_ALIASES = {
    "Pregnancies": ["pregnancies", "numpregnancies"],
    "Glucose": ["glucose", "glucoselevel", "plasmaglucose"],
    "BloodPressure": ["bloodpressure", "diastolicbp"],
    "SkinThickness": ["skinthickness", "tricepsskinfold"],
    "Insulin": ["insulin", "seruminsulin"],
    "BMI": ["bmi", "bodymassindex"],
    "DiabetesPedigreeFunction": [
        "diabetespedigreefunction", "diabetespedigreefunc", "pedigreefunction",
    ],
    "Age": ["age"],
    "Outcome": ["outcome", "outcometarget", "target", "class", "diagnosis", "label"],
}


# --------------------------------------------------------------------------- #
# 1. Load + header normalization
# --------------------------------------------------------------------------- #
def _normalize_key(col: str) -> str:
    """Reduce a raw header to a bare lowercase alphabetic key, dropping any
    parenthetical unit suffix, e.g. "glucose_level (mg/dL)" -> "glucoselevel".
    """
    base = re.sub(r"\(.*?\)", "", str(col))
    base = base.lower()
    base = re.sub(r"[^a-z]", "", base)
    return base


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename whatever header variant is in the sheet to the canonical
    names used throughout this project (FEATURE_COLS + TARGET_COL)."""
    df = df.copy()
    rename_map = {}
    used_canonical = set()

    for col in df.columns:
        key = _normalize_key(col)
        matched = None
        for canon, aliases in CANONICAL_ALIASES.items():
            if canon in used_canonical:
                continue
            for alias in aliases:
                # short aliases (e.g. "age") require an exact match to avoid
                # false positives against unrelated headers; longer aliases
                # may match as a substring
                if alias == key or (len(alias) >= 4 and alias in key):
                    matched = canon
                    break
            if matched:
                break
        if matched:
            rename_map[col] = matched
            used_canonical.add(matched)

    df = df.rename(columns=rename_map)

    missing_canon = (set(CANONICAL_ALIASES) - used_canonical)
    if missing_canon:
        warnings.warn(
            f"Could not map a column for: {sorted(missing_canon)}. "
            f"Raw headers were: {list(df.columns)}"
        )
    return df


def load_raw(path: Path = DATA_PATH, sheet: str = SHEET_NAME) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name=sheet, header=HEADER_ROW)
    df.columns = [str(c).strip() for c in df.columns]
    df = normalize_columns(df)
    return df


# --------------------------------------------------------------------------- #
# 2. Feature-cell repair (units, comma decimals, written zeros)
# --------------------------------------------------------------------------- #
def _clean_numeric_token(value) -> tuple[float, str]:
    """Return (cleaned_float, status) for one raw feature cell.

    status is one of:
        "ok"       - already numeric / parsed with no repair needed
        "repaired" - a messy string was successfully parsed to a number
        "missing"  - blank, a recognised missing token, or unparseable
    """
    if pd.isna(value):
        return np.nan, "missing"

    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value), "ok"

    raw = str(value).strip()
    if raw == "":
        return np.nan, "missing"

    low = raw.lower()
    if low in MISSING_TOKENS:
        return np.nan, "missing"
    if low in WORD_NUMBERS:
        return float(WORD_NUMBERS[low]), "repaired"

    fixed = False
    working = raw

    # strip surrounding quotes, e.g. '"33.6"'
    stripped = working.strip("'\" ")
    if stripped != working:
        working = stripped
        fixed = True

    # strip unit suffixes, e.g. "120 mg/dL", "72mmHg", "33.6 kg/m2"
    no_units = UNIT_PATTERN.sub("", working).strip()
    if no_units != working:
        working = no_units
        fixed = True

    # comma as decimal separator, e.g. "72,5" -> "72.5"
    if re.fullmatch(r"-?\d+,\d+", working):
        working = working.replace(",", ".")
        fixed = True
    elif re.fullmatch(r"-?\d{1,3}(,\d{3})+", working):
        # thousands-grouping commas (rare here, handled for safety)
        working = working.replace(",", "")
        fixed = True

    try:
        numeric = float(working)
    except ValueError:
        return np.nan, "missing"

    if fixed:
        return numeric, "repaired"
    # parsed cleanly with no repair needed (e.g. a plain numeral stored as text)
    return numeric, "repaired" if raw != working else "ok"


def clean_feature_columns(
    df: pd.DataFrame, cols=FEATURE_COLS
) -> tuple[pd.DataFrame, int, int]:
    """Repair feature cells; return (df, n_repaired, n_missing) -- both
    tallies are computed here, before any dedup happens.
    """
    df = df.copy()
    n_repaired = 0
    n_missing = 0
    for col in cols:
        if col not in df.columns:
            continue
        cleaned_vals, statuses = [], []
        for v in df[col]:
            cleaned, status = _clean_numeric_token(v)
            cleaned_vals.append(cleaned)
            statuses.append(status)
        df[col] = pd.Series(cleaned_vals, index=df.index)
        n_repaired += statuses.count("repaired")
        n_missing += statuses.count("missing")
    return df, n_repaired, n_missing


# --------------------------------------------------------------------------- #
# 3. Target-cell repair
# --------------------------------------------------------------------------- #
def clean_target_column(df: pd.DataFrame, col=TARGET_COL) -> tuple[pd.DataFrame, int]:
    df = df.copy()
    n_fixed = 0

    def _map(v):
        nonlocal n_fixed
        if pd.isna(v):
            return np.nan
        if isinstance(v, (int, float, np.integer, np.floating)):
            if float(v) in (0.0, 1.0):
                return int(v)
            return np.nan
        key = str(v).strip().lower()
        if key in TARGET_MAP:
            # any string cell needed converting -- including plain text
            # "0"/"1" -- so all of them count as a label fix
            n_fixed += 1
            return TARGET_MAP[key]
        return np.nan

    df[col] = df[col].apply(_map).astype("Int64")
    return df, n_fixed


def mask_bp_sentinel(
    df: pd.DataFrame, bp_col=BP_COL, bp_sentinel=BP_SENTINEL
) -> tuple[pd.DataFrame, int]:
    """Count AND mask the BloodPressure -999 sentinel to NaN.

    Unlike the rest of the biological masking (zero readings, implausible
    Age), the -999 sentinel is masked here rather than left for
    train_compare.py's pipeline: it's not a plausible value under any
    reading, and leaving -999 in MLNN_clean.csv distorts the EDA figures
    directly (a bar near -1000 on the histogram, and it drags the Spearman
    correlations toward that outlier). The other biological rules (zero
    readings, implausible Age) stay genuinely ambiguous-looking data values
    at this stage, so they're still left to train_compare.py's pipeline.
    """
    df = df.copy()
    if bp_col not in df.columns:
        return df, 0
    sentinel_mask = df[bp_col] == bp_sentinel
    n = int(sentinel_mask.sum())
    df.loc[sentinel_mask, bp_col] = np.nan
    return df, n


# --------------------------------------------------------------------------- #
# 4. Dedup
# --------------------------------------------------------------------------- #
def drop_exact_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    before = len(df)
    df = df.drop_duplicates(keep="first").reset_index(drop=True)
    return df, before - len(df)


# --------------------------------------------------------------------------- #
# 5. Report
# --------------------------------------------------------------------------- #
def report(counts: dict, expected: dict = EXPECTED) -> None:
    print("=" * 64)
    print("EDA PREP — cleaning report (feature/label/missing counted pre-dedup)")
    print("=" * 64)
    labels = {
        "feature_fixes": "Feature text/unit/comma/word-number repairs",
        "label_fixes": "Target label text fixes",
        "missing": "Missing cells flagged (blank/token/unparseable + BP -999)",
        "rows_after_dedup": "Rows remaining after exact dedup",
    }
    all_ok = True
    for key, label in labels.items():
        got = counts[key]
        exp = expected.get(key)
        if exp is None:
            print(f"  {label:<58} {got:>5}  (no fixed expectation)")
            continue
        ok = got == exp
        all_ok &= ok
        flag = "OK" if ok else "CHECK"
        print(f"  {label:<58} {got:>5}  (expected {exp:>4})  [{flag}]")
    print("-" * 64)
    print("All checked counts match the brief." if all_ok else
          "Some checked counts differ from the brief — inspect before modelling.")
    print("=" * 64)


# --------------------------------------------------------------------------- #
# 6. Figures
# --------------------------------------------------------------------------- #
def fig_class_balance(df: pd.DataFrame, target=TARGET_COL, path=FIG_DIR):
    counts = df[target].value_counts().sort_index()
    pct = counts / counts.sum() * 100
    majority_pct = pct.max()

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    colors = sns.color_palette(CMAP, n_colors=len(counts))

    axes[0].bar(counts.index.astype(str), counts.values, color=colors, edgecolor="black")
    axes[0].set_title("Class counts")
    axes[0].set_xlabel(target)
    axes[0].set_ylabel("Count")
    for i, v in enumerate(counts.values):
        axes[0].text(i, v, str(v), ha="center", va="bottom")

    axes[1].bar(pct.index.astype(str), pct.values, color=colors, edgecolor="black")
    axes[1].axhline(majority_pct, color="firebrick", linestyle="--", linewidth=1.5,
                     label=f"Majority class = {majority_pct:.1f}%")
    axes[1].set_title("Class percentage")
    axes[1].set_xlabel(target)
    axes[1].set_ylabel("Percent (%)")
    axes[1].legend(loc="upper right", frameon=True)
    for i, v in enumerate(pct.values):
        axes[1].text(i, v, f"{v:.1f}%", ha="center", va="bottom")

    fig.suptitle("Class balance")
    fig.tight_layout()
    fig.savefig(path / "class_balance.png", dpi=DPI)
    plt.close(fig)


def fig_feature_histograms(df: pd.DataFrame, target=TARGET_COL,
                            feature_cols=FEATURE_COLS, path=FIG_DIR):
    cols = [c for c in feature_cols if c in df.columns]
    n = len(cols)
    n_cols = 3
    n_rows = int(np.ceil(n / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 3.6 * n_rows))
    axes = np.atleast_1d(axes).ravel()

    classes = sorted(df[target].dropna().unique())
    class_colors = sns.color_palette(CMAP, n_colors=max(len(classes), 2))

    for i, col in enumerate(cols):
        ax = axes[i]
        for cls, color in zip(classes, class_colors):
            subset = df.loc[df[target] == cls, col].dropna()
            if subset.empty:
                continue
            sns.histplot(subset, kde=True, stat="density", ax=ax,
                         color=color, label=f"{target}={cls}", alpha=0.5,
                         edgecolor="black", linewidth=0.3)
        ax.set_title(col)
        ax.set_xlabel("")
        if i == 0:
            ax.legend(frameon=True)

    for j in range(len(cols), len(axes)):
        fig.delaxes(axes[j])

    fig.suptitle("Feature distributions by class (histogram + KDE)")
    fig.tight_layout()
    fig.savefig(path / "feature_histograms_by_class.png", dpi=DPI)
    plt.close(fig)


def fig_spearman_triangle(df: pd.DataFrame, feature_cols=FEATURE_COLS,
                           target=TARGET_COL, path=FIG_DIR):
    cols = [c for c in feature_cols if c in df.columns] + (
        [target] if target in df.columns else []
    )
    corr = df[cols].corr(method="spearman")
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)  # hide upper triangle

    fig, ax = plt.subplots(figsize=(0.9 * len(cols) + 2, 0.8 * len(cols) + 2))
    sns.heatmap(
        corr, mask=mask, cmap=CMAP, vmin=-1, vmax=1, annot=True, fmt=".2f",
        square=True, linewidths=0.5, cbar_kws={"shrink": 0.8, "label": "Spearman r"},
        ax=ax,
    )
    ax.set_title("Spearman correlation (lower triangle)")
    fig.tight_layout()
    fig.savefig(path / "spearman_lower_triangle.png", dpi=DPI)
    plt.close(fig)


def fig_prevalence_grouped(df: pd.DataFrame, target=TARGET_COL, path=FIG_DIR):
    """Diabetes prevalence per pregnancy-count group, with the three glucose
    tertile bars placed together within each pregnancy group."""
    if "Pregnancies" not in df.columns or "Glucose" not in df.columns:
        return

    d = df.copy()
    d["preg_bucket"] = d["Pregnancies"].clip(upper=8).astype("Int64")
    d["glucose_tertile"] = pd.qcut(
        d["Glucose"], q=3, labels=["Low (T1)", "Mid (T2)", "High (T3)"]
    )

    grouped = (
        d.groupby(["preg_bucket", "glucose_tertile"], observed=True)[target]
        .agg(prevalence=lambda s: s.mean() * 100, n="size")
        .reset_index()
    )

    preg_order = sorted(grouped["preg_bucket"].unique())
    preg_labels = [str(b) if b < 8 else "8+" for b in preg_order]
    tertiles = ["Low (T1)", "Mid (T2)", "High (T3)"]
    colors = dict(zip(tertiles, sns.color_palette(CMAP, n_colors=3)))

    bar_width = 0.25
    x = np.arange(len(preg_order))

    fig, ax = plt.subplots(figsize=(11, 5))
    for i, tertile in enumerate(tertiles):
        sub = grouped[grouped["glucose_tertile"] == tertile].set_index("preg_bucket")
        heights = [sub["prevalence"].get(b, np.nan) for b in preg_order]
        ns = [sub["n"].get(b, 0) for b in preg_order]
        offset = (i - 1) * bar_width
        bars = ax.bar(x + offset, heights, width=bar_width,
                       color=colors[tertile], edgecolor="black", label=tertile)
        for xi, h, n_i in zip(x + offset, heights, ns):
            if not np.isnan(h):
                ax.text(xi, h, f"{h:.0f}%\n(n={n_i})", ha="center", va="bottom", fontsize=7)

    ax.set_xticks(x)
    ax.set_xticklabels(preg_labels)
    ax.set_xlabel("Pregnancies (8+ capped)")
    ax.set_ylabel("Prevalence (%)")
    ax.margins(y=0.12)  # headroom so a tall bar's "n=" label isn't clipped
    ax.set_title("Diabetes prevalence by pregnancy count, grouped by glucose tertile")
    # legend placed fully outside the axes (to the right) so it never sits
    # on top of a bar or its "<pct>% (n=<n>)" label, whichever bar is tallest
    ax.legend(title="Glucose tertile", frameon=True,
              loc="upper left", bbox_to_anchor=(1.01, 1.0))

    fig.tight_layout()
    fig.savefig(path / "prevalence_pregnancy_glucose.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    raw = load_raw()

    # feature/label fixes and missing-cell counts are tallied here, before
    # dedup -- dedup would otherwise silently undercount repeated bad rows
    df, n_feature_fixes, n_missing_tokens = clean_feature_columns(raw)
    df, n_label_fixes = clean_target_column(df)
    df, n_bp_sentinel = mask_bp_sentinel(df)  # counted AND masked to NaN
    n_missing = n_missing_tokens + n_bp_sentinel

    df, n_dupes_dropped = drop_exact_duplicates(df)

    counts = {
        "feature_fixes": n_feature_fixes,
        "label_fixes": n_label_fixes,
        "missing": n_missing,
        "rows_after_dedup": len(df),
    }
    report(counts)

    df.to_csv(OUT_CSV, index=False)
    print(f"\nCleaned data written to {OUT_CSV} ({len(df)} rows, "
          f"{n_dupes_dropped} exact duplicates dropped).")

    fig_class_balance(df)
    fig_feature_histograms(df)
    fig_spearman_triangle(df)
    fig_prevalence_grouped(df)
    print(f"Figures saved to {FIG_DIR}/ at {DPI} DPI.")


if __name__ == "__main__":
    main()