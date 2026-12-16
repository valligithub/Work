"""
study_main.py - MLNN diabetes workbook study

Run:  python study_main.py
Put MLNN_assignment_data_2026A.xlsx in the same folder as this file.

Outputs (all beside this file):
  plots/                 greyscale PNGs, 300 dpi
  results/               CSV tables (scores, inner curves, mistakes per split)
  results_summary.json   split sizes, chosen settings, test scores, error-group medians
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import gaussian_kde

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import KNNImputer
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, log_loss, matthews_corrcoef,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

HERE = Path(__file__).resolve().parent
DATA_PATH = HERE.parent / "data" / "MLNN_assignment_data_2026A.xlsx"
PLOTS_DIR = HERE / "plots"
RESULTS_DIR = HERE / "results"
RESULTS_JSON = HERE / "results_summary.json"

SEED = 541
DPI = 300

# ---------------------------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------------------------
COLS = ["pregnancies", "glucose", "blood_pressure", "skin_thickness",
        "insulin", "bmi", "diabetes_pedigree", "age", "outcome"]
FEATURES = COLS[:-1]

# cleaning
MISSING_TEXT = {"", "?", "missing", "n/a", "na", "none", "null", "nan"}   # stay missing
WORD_NUMBERS = {"zero": 0.0}
SENTINELS = {-999.0}                                                      # "no reading" code
OUTCOME_MAP = {"0": 0, "false": 0, "no": 0, "neg": 0, "negative": 0,
               "1": 1, "true": 1, "yes": 1, "pos": 1, "positive": 1}
UNIT_SUFFIX = re.compile(r"\s*(mg/dl|mmhg|kg/m2|mu u/ml)$")

# pipeline masking
CLINICAL_ZERO_COLS = ["glucose", "blood_pressure", "skin_thickness", "insulin", "bmi"]
AGE_RANGE = (18, 100)

# splits (train/test), both stratified on the outcome
SPLIT_TEST_SIZES = {"77/23": 0.23, "65/35": 0.35}

# modelling
CURVE_SIZE = 0.20          # share of each training set kept apart for the inner curves
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
SCORING = {"balanced_accuracy": "balanced_accuracy", "recall": "recall"}
METRICS = ["balanced_accuracy", "recall", "specificity", "precision", "f1", "mcc",
           "roc_auc", "pr_auc", "log_loss", "accuracy"]   # score order in the files

# fixed class-weight choices, hard-coded (nothing is counted from the labels)
PLAIN_POS_WEIGHT = 2.0                  # weight on diabetes rows in the plain models
POS_WEIGHT_CHOICES = [1.5, 2.0, 3.0]    # options the tuned models pick from

RF_GRID = {"n_estimators": [150, 300], "max_depth": [4, 8, None],
           "min_samples_leaf": [1, 3, 5], "max_features": ["sqrt", 0.5],
           "class_weight": [{0: 1, 1: w} for w in POS_WEIGHT_CHOICES]}
XGB_GRID = {"n_estimators": [100, 300], "max_depth": [2, 3, 4], "learning_rate": [0.03, 0.1],
            "scale_pos_weight": POS_WEIGHT_CHOICES}
MODEL_ORDER = ["RF default", "RF tuned", "XGB default", "XGB tuned"]

# prediction groups for the mistake profiles (actual class, predicted class)
GROUP_ORDER = ["TN", "FP", "FN", "TP"]
GROUP_NAMES = {"TN": "Correctly cleared", "FP": "Wrongly flagged",
               "FN": "Missed diabetic", "TP": "Caught diabetic"}
MISTAKE_PLOT_MODELS = ["RF tuned", "XGB tuned"]   # add "RF default", "XGB default" for more

# glucose bands nested in pregnancy groups (edit the cut points here)
PREG_BINS = [-1, 0, 2, 5, 9, np.inf]
PREG_LABELS = ["0", "1–2", "3–5", "6–9", "10+"]
GLU_BINS = [0, 100, 140, np.inf]
GLU_LABELS = ["< 100", "100–139", "≥ 140"]
GLU_SHADES = ["#D9D9D9", "#8C8C8C", "#222222"]      # light -> dark = low -> high

# greyscale look
INK, MID, LIGHT = "#222222", "#777777", "#D9D9D9"
CLASS_NAMES = {0: "No diabetes", 1: "Diabetes"}
LABELS = {"pregnancies": "Pregnancies", "glucose": "Glucose (mg/dL)",
          "blood_pressure": "Blood pressure (mmHg)", "skin_thickness": "Skin thickness",
          "insulin": "Insulin (mu U/ml)", "bmi": "BMI (kg/m²)",
          "diabetes_pedigree": "Diabetes pedigree", "age": "Age (years)",
          "outcome": "Outcome"}

plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": INK,
    "axes.spines.top": False, "axes.spines.right": False,
})


# ---------------------------------------------------------------------------
# 1. DATA CLEANING
# ---------------------------------------------------------------------------
def to_number(value):
    """Turn one raw cell into a float, or NaN if it holds no value."""
    if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool):
        num = float(value)
    else:
        text = str(value).strip().strip("\"'").strip().lower()   # spaces and stray quotes
        if text in MISSING_TEXT:
            return np.nan
        if text in WORD_NUMBERS:
            return WORD_NUMBERS[text]
        text = UNIT_SUFFIX.sub("", text).replace(",", ".")         # "148 mg/dL", "0,627"
        try:
            num = float(text)
        except ValueError:
            raise ValueError(f"Unrecognised cell value: {value!r}")
    return np.nan if (np.isnan(num) or num in SENTINELS) else num


def load_clean_data(path=DATA_PATH):
    # keep_default_na=False so 'N/A', 'None', 'null' reach to_number as text
    # instead of being silently turned into NaN by pandas
    raw = pd.read_excel(path, header=1, dtype=object, keep_default_na=False)
    assert raw.shape[1] == len(COLS), f"Expected {len(COLS)} columns, got {raw.shape[1]}"
    raw.columns = COLS

    df = raw.copy()
    for col in FEATURES:
        df[col] = raw[col].map(to_number).astype("float64")

    outcome = raw["outcome"].astype(str).str.strip().str.lower().map(OUTCOME_MAP)
    unknown = raw.loc[outcome.isna(), "outcome"].unique()
    assert len(unknown) == 0, f"Unrecognised outcome spellings: {unknown}"
    df["outcome"] = outcome.astype(int)

    # exact copies are judged after cleaning, so '0,627' and 0.627 count as equal
    return df.drop_duplicates().reset_index(drop=True)


class MaskInvalid(BaseEstimator, TransformerMixin):
    """Clinical zeros and ages outside 18-100 become NaN (zero pregnancies stay valid)."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        X[CLINICAL_ZERO_COLS] = X[CLINICAL_ZERO_COLS].mask(X[CLINICAL_ZERO_COLS] == 0)
        X["age"] = X["age"].where(X["age"].between(*AGE_RANGE))
        return X


def make_preprocessor():
    """mask -> missing flags + fill from 5 equally weighted neighbours -> standardise.
    Fit it on a training set only; every statistic then comes from that set."""
    return Pipeline([
        ("mask", MaskInvalid()),
        ("impute", KNNImputer(n_neighbors=5, weights="uniform", add_indicator=True)),
        ("scale", StandardScaler()),
    ])


def processed_feature_names(fitted_preprocessor):
    """Output column names: the features, then one *_missing flag per column
    that had missing values in the training data."""
    flagged = fitted_preprocessor.named_steps["impute"].indicator_.features_
    return FEATURES + [f"{FEATURES[i]}_missing" for i in flagged]


def pretty_name(name):
    if name.endswith("_missing"):
        return LABELS[name[:-len("_missing")]].split(" (")[0] + " missing flag"
    return LABELS[name]


# ---------------------------------------------------------------------------
# 3. PLOT HELPERS AND EDA PLOTS
# ---------------------------------------------------------------------------
def save(fig, name):
    fig.savefig(PLOTS_DIR / name, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(name)


def save_csv(frame, name, **kwargs):
    frame.to_csv(RESULTS_DIR / name, **kwargs)
    print(name)


def plot_class_balance(data):
    counts = data["outcome"].value_counts().sort_index()
    total, biggest = counts.sum(), counts.idxmax()
    minor_pos = [i for i, c in enumerate(counts.index) if c != biggest][0]
    fig, ax = plt.subplots(figsize=(5.8, 5.4))
    for i, (cls, n) in enumerate(counts.items()):
        major = cls == biggest
        ax.bar(i, n, width=0.55, color=INK if major else MID, edgecolor=INK,
               linewidth=2 if major else 1)
        ax.text(i, n + total * 0.015, f"{n}\n({n / total:.1%})", ha="center", va="bottom",
                fontweight="bold" if major else "normal")
    # majority line: the size of the larger class, carried across so the gap is visible
    ax.axhline(counts.max(), color=INK, linestyle="--", linewidth=1)
    ax.text(minor_pos, counts.max() + total * 0.015,
            f"majority line: {counts.max()} rows ({counts.max() / total:.1%})",
            ha="center", va="bottom", fontsize=9)
    ax.set_xticks(range(len(counts)), [CLASS_NAMES[c] for c in counts.index])
    ax.set_xlim(-0.6, len(counts) - 0.4)
    ax.set_ylim(0, counts.max() * 1.28)
    ax.set_ylabel("Rows")
    ax.set_title(f"Class balance (n = {total})", loc="left", fontweight="bold")
    save(fig, "class_balance.png")


def split_violin(ax, neg, pos):
    lo, hi = min(neg.min(), pos.min()), max(neg.max(), pos.max())
    grid = np.linspace(lo, hi, 250)
    dens = [gaussian_kde(v)(grid) for v in (neg, pos)]
    scale = 0.42 / max(d.max() for d in dens)           # same scale on both halves
    halo = [pe.withStroke(linewidth=4.5, foreground="white")]
    for d, v, side, fill in zip(dens, (neg, pos), (-1, 1), (LIGHT, MID)):
        ax.fill_betweenx(grid, 0, side * d * scale, facecolor=fill, edgecolor=INK, linewidth=1)
        med = np.median(v)
        w = np.interp(med, grid, d) * scale
        ax.plot([0, side * w], [med, med], color=INK, linewidth=2, path_effects=halo)
        ax.text(side * (w + 0.03), med, f"{med:.3g}", fontsize=8, va="center",
                ha="left" if side > 0 else "right")
    ax.axvline(0, color=INK, linewidth=0.8)
    ax.set_xlim(-0.8, 0.8)
    ax.set_xticks([])


def plot_split_violins(data):
    fig, axes = plt.subplots(2, 4, figsize=(13, 7.5), constrained_layout=True)
    for ax, col in zip(axes.ravel(), FEATURES):
        neg = data.loc[data["outcome"] == 0, col].dropna()
        pos = data.loc[data["outcome"] == 1, col].dropna()
        split_violin(ax, neg, pos)
        ax.set_title(LABELS[col], fontsize=10)
        ax.spines["bottom"].set_visible(False)
    fig.legend(handles=[Patch(facecolor=LIGHT, edgecolor=INK, label="No diabetes (left half)"),
                        Patch(facecolor=MID, edgecolor=INK, label="Diabetes (right half)"),
                        Line2D([0], [0], color=INK, linewidth=2, label="Median (value printed)")],
               loc="outside lower center", ncol=3, frameon=False)
    fig.suptitle("Feature distributions by outcome (invalid zeros and ages masked)",
                 fontweight="bold")
    save(fig, "split_violins.png")


def plot_half_kendall(data):
    cols = FEATURES + ["outcome"]
    tau = data[cols].corr(method="kendall").iloc[1:, :-1]     # drop the all-1 diagonal and empty edge
    n = len(tau)
    shade = np.ma.array(tau.abs().values, mask=np.triu(np.ones(tau.shape, bool), k=1))
    fig, ax = plt.subplots(figsize=(8.5, 7))
    im = ax.imshow(shade, cmap="Greys", vmin=0, vmax=0.6)     # 0.6 ceiling keeps contrast readable
    for i in range(n):
        for j in range(i + 1):
            v = tau.iloc[i, j]
            ax.text(j, i, f"{round(v, 2) + 0.0:+.2f}", ha="center", va="center", fontsize=9,
                    color="white" if abs(v) > 0.35 else INK)
    ax.set_xticks(range(n), [LABELS[c] for c in tau.columns], rotation=40, ha="right")
    ax.set_yticks(range(n), [LABELS[c] for c in tau.index])
    ax.set_xticks(np.arange(-0.5, n), minor=True)
    ax.set_yticks(np.arange(-0.5, n), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)
    ax.tick_params(which="both", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, shrink=0.75)
    cb.set_label("|Kendall τ|  (scale tops out at 0.6; sign printed in each cell)")
    cb.outline.set_visible(False)
    ax.set_title("Kendall rank correlation (lower half, pairwise complete)",
                 loc="left", fontweight="bold")
    save(fig, "kendall_half.png")


def plot_glucose_in_pregnancy(data):
    """Diabetes rate inside every glucose band within every pregnancy group."""
    sub = data[["pregnancies", "glucose", "outcome"]].dropna()
    preg = pd.cut(sub["pregnancies"], PREG_BINS, labels=PREG_LABELS)
    glu = pd.cut(sub["glucose"], GLU_BINS, labels=GLU_LABELS, right=False)
    cells = sub.groupby([preg, glu], observed=False)["outcome"].agg(["sum", "count"])
    pos = cells["sum"].unstack()                       # diabetes rows per bar
    n = cells["count"].unstack()                       # all rows per bar
    rate = pos / n.where(n > 0) * 100                  # NaN where a bar is empty
    overall = sub["outcome"].mean() * 100

    width = 0.26
    fig, ax = plt.subplots(figsize=(11, 5.8))
    # overall rate: drawn over the bars with a white halo so it shows on light and dark fills
    ax.axhline(overall, color=INK, linestyle="--", linewidth=1, zorder=2,
               path_effects=[pe.withStroke(linewidth=3.2, foreground="white")])
    for k, band in enumerate(GLU_LABELS):
        for g, pg in enumerate(PREG_LABELS):
            r = rate.loc[pg, band]
            if pd.isna(r):
                continue
            x = g + (k - 1) * width
            ax.bar(x, r, width=width * 0.92, color=GLU_SHADES[k], edgecolor=INK, zorder=1)
            # white backing keeps the numbers readable wherever the dashed line passes
            ax.text(x, r + 1, f"{r:.0f}%\n({int(pos.loc[pg, band])}/{int(n.loc[pg, band])})",
                    ha="center", va="bottom", fontsize=7.5, zorder=4,
                    bbox=dict(boxstyle="square,pad=0.15", facecolor="white", edgecolor="none"))
    ax.set_xticks(range(len(PREG_LABELS)),
                  [f"{lab}\n(n={int(n.loc[lab].sum())})" for lab in PREG_LABELS])
    ax.set_xlabel("Pregnancy group")
    ax.set_ylabel("Diabetes rate within the bar (%)")
    ax.set_ylim(0, min(105, max(np.nanmax(rate.values), overall) * 1.28))
    ax.set_title("Diabetes rate by glucose band within each pregnancy group",
                 loc="left", fontweight="bold")

    # key below the axis labels, so it cannot touch the title
    handles = [Patch(facecolor=GLU_SHADES[k], edgecolor=INK, label=f"{band} mg/dL")
               for k, band in enumerate(GLU_LABELS)]
    handles.append(Line2D([0], [0], color=INK, linestyle="--", linewidth=1,
                          label=f"Overall rate {overall:.0f}%"))
    ax.legend(handles=handles, frameon=False, ncol=4, loc="upper center",
              bbox_to_anchor=(0.5, -0.22))
    ax.text(0, -0.34, f"{len(sub)} rows with pregnancies, glucose and outcome present; "
            "labels show diabetes rows / all rows in the bar.",
            transform=ax.transAxes, fontsize=8)
    save(fig, "diabetes_rate_glucose_in_pregnancy.png")

    # the numbers behind the bars
    rows = [{"pregnancy_group": pg, "glucose_band": band,
             "rows": int(n.loc[pg, band]), "diabetes_rows": int(pos.loc[pg, band]),
             "diabetes_rate_pct": rate.loc[pg, band]}
            for pg in PREG_LABELS for band in GLU_LABELS]
    save_csv(pd.DataFrame(rows), "diabetes_rate_glucose_in_pregnancy.csv", index=False)


# ---------------------------------------------------------------------------
# 4. MODELS, SCORES, CURVES, MISTAKES
# ---------------------------------------------------------------------------
def pick_best(cv_results):
    """Refit rule for GridSearchCV: highest mean balanced accuracy (ties within
    0.001) and, among those, the highest mean recall."""
    bal = np.round(cv_results["mean_test_balanced_accuracy"], 3)
    rec = cv_results["mean_test_recall"]
    return int(np.lexsort((rec, bal))[-1])


def make_rf():
    # plain model: hard-coded class weight; the tuned model swaps it via the grid; one worker
    return RandomForestClassifier(class_weight={0: 1, 1: PLAIN_POS_WEIGHT},
                                  random_state=SEED, n_jobs=1)


def make_xgb():
    # plain model: hard-coded weight on the positive class; the tuned model swaps it via the grid
    return XGBClassifier(scale_pos_weight=PLAIN_POS_WEIGHT, eval_metric="logloss",
                         random_state=SEED, n_jobs=1)


def as_pipeline(model):
    return Pipeline([("prep", make_preprocessor()), ("model", model)])


def tuned(model, grid):
    return GridSearchCV(as_pipeline(model), {f"model__{k}": v for k, v in grid.items()},
                        scoring=SCORING, refit=pick_best, cv=CV, n_jobs=1)


def test_scores(pipe, X, y):
    proba = pipe.predict_proba(X)[:, 1]
    pred = pipe.predict(X)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"balanced_accuracy": balanced_accuracy_score(y, pred),
            "recall": recall_score(y, pred),
            "specificity": tn / (tn + fp),
            "precision": precision_score(y, pred, zero_division=0),
            "f1": f1_score(y, pred),
            "mcc": matthews_corrcoef(y, pred),
            "roc_auc": roc_auc_score(y, proba),
            "pr_auc": average_precision_score(y, proba),      # area under precision-recall
            "log_loss": log_loss(y, proba, labels=[0, 1]),    # test log loss
            "accuracy": accuracy_score(y, pred),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def inner_curves(pipe, X_curve, y_curve):
    """Log loss, balanced accuracy and recall on the curve rows after 1, 2, ... n trees
    (random forest) or boosting rounds (XGBoost), counted from the first tree.
    These rows never touch tuning or fitting."""
    Z = pipe.named_steps["prep"].transform(X_curve)
    model = pipe.named_steps["model"]
    if isinstance(model, RandomForestClassifier):
        per_tree = np.array([t.predict_proba(Z)[:, 1] for t in model.estimators_])
        proba = np.cumsum(per_tree, axis=0) / np.arange(1, len(per_tree) + 1)[:, None]
    else:
        proba = np.array([model.predict_proba(Z, iteration_range=(0, k))[:, 1]
                          for k in range(1, model.get_booster().num_boosted_rounds() + 1)])
    pred = proba >= 0.5
    return {"step": np.arange(1, len(pred) + 1),
            "log_loss": np.array([log_loss(y_curve, p, labels=[0, 1]) for p in proba]),
            "balanced_accuracy": np.array([balanced_accuracy_score(y_curve, p) for p in pred]),
            "recall": np.array([recall_score(y_curve, p) for p in pred])}


def error_labels(y_true, pred):
    y_true, pred = np.asarray(y_true), np.asarray(pred)
    return np.select([(y_true == 1) & (pred == 1), (y_true == 1) & (pred == 0),
                      (y_true == 0) & (pred == 1)], ["TP", "FN", "FP"], default="TN")


def finite_or_none(x):
    return None if pd.isna(x) else float(x)


def plot_inner_curves(curves, split_name):
    panels = [("log_loss", "Log loss"), ("balanced_accuracy", "Balanced accuracy"),
              ("recall", "Recall")]
    fig, axes = plt.subplots(3, 2, figsize=(10, 9), sharex="col", constrained_layout=True)
    for col, family in enumerate(["RF", "XGB"]):
        for row, (metric, label) in enumerate(panels):
            ax = axes[row, col]
            for kind, colour in (("default", MID), ("tuned", INK)):
                c = curves[f"{family} {kind}"]
                ax.plot(c["step"], c[metric], color=colour, linewidth=1.6, label=kind)
            ax.set_ylabel(label)
            if metric == "log_loss":
                # the whole curve from the first tree, nothing cut off: a log axis keeps a
                # first-tree loss of ~12 and later losses of ~0.5 readable together
                ax.set_yscale("log")
                every = np.concatenate([curves[f"{family} {k}"][metric]
                                        for k in ("default", "tuned")])
                nice = np.array([0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1, 1.2, 1.5, 2, 3, 4,
                                 6, 8, 10, 15, 20])
                ticks = nice[(nice >= every.min() * 0.9) & (nice <= every.max() * 1.1)]
                ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
                ax.minorticks_off()
                ax.set_ylabel("Log loss (log scale)")
            if row == 0:
                ax.set_title("Random forest" if family == "RF" else "XGBoost", fontweight="bold")
            if row == len(panels) - 1:
                ax.set_xlabel("Trees (from the first)" if family == "RF"
                              else "Boosting rounds (from the first)")
    axes[0, 1].legend(frameon=False, title="Setting")
    fig.suptitle(f"Inner curve set, split {split_name} (rows kept out of tuning)",
                 fontweight="bold")
    save(fig, f"inner_curves_{split_name.replace('/', '_')}.png")


def plot_confusion_matrices(preds, y_true, split_name):
    fig, axes = plt.subplots(1, len(preds), figsize=(14, 3.9), constrained_layout=True)
    for ax, (name, pred) in zip(axes, preds.items()):
        cm = confusion_matrix(y_true, pred, labels=[0, 1])
        share = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(share, cmap="Greys", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]}\n({share[i, j]:.0%})", ha="center", va="center",
                        fontsize=11, color="white" if share[i, j] > 0.5 else INK)
        ax.set_xticks([0, 1], ["0", "1"])
        ax.set_yticks([0, 1], ["0", "1"])
        ax.set_xticks([-0.5, 0.5, 1.5], minor=True)
        ax.set_yticks([-0.5, 0.5, 1.5], minor=True)
        ax.grid(which="minor", color="white", linewidth=2)
        ax.tick_params(which="both", length=0)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(name, fontweight="bold")
        for s in ax.spines.values():
            s.set_visible(False)
    fig.suptitle(f"Test-set confusion matrices, split {split_name} "
                 "(counts; % of each actual class)", fontweight="bold")
    save(fig, f"confusion_matrices_{split_name.replace('/', '_')}.png")


def plot_feature_importance(importances, split_name):
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 9), constrained_layout=True)
    for ax, name in zip(axes.ravel(), MODEL_ORDER):
        names, values = importances[name]
        values = np.asarray(values) / np.sum(values) * 100
        order = np.argsort(values)
        ax.barh(range(len(order)), values[order], height=0.7, edgecolor=INK,
                color=INK if "tuned" in name else MID)
        for pos, idx in enumerate(order):
            ax.text(values[idx] + values.max() * 0.015, pos, f"{values[idx]:.1f}%",
                    va="center", fontsize=8)
        ax.set_yticks(range(len(order)), [pretty_name(names[i]) for i in order])
        ax.set_xlim(0, values.max() * 1.18)
        kind = "impurity" if name.startswith("RF") else "gain"
        ax.set_title(f"{name} ({kind})", fontweight="bold")
        ax.set_xlabel("Share of total importance (%)")
    fig.suptitle(f"Feature importance, split {split_name} (fitted on the fit rows)",
                 fontweight="bold")
    save(fig, f"feature_importance_{split_name.replace('/', '_')}.png")


def importance_row(names, values):
    """Importance as a share of the model's total, one column per feature and flag."""
    share = np.asarray(values, dtype=float) / np.sum(values)
    row = {f"importance_{n}": np.nan for n in FEATURES + [f"{f}_missing" for f in FEATURES]}
    row.update({f"importance_{n}": s for n, s in zip(names, share)})
    return row


def summarise_error_groups(test_masked, labels):
    """Median and quartiles of every cleaned feature in each prediction group."""
    rows = []
    for g in GROUP_ORDER:
        part = test_masked[labels == g]
        for feat in FEATURES:
            v = part[feat].dropna()
            rows.append({"group": g, "n_rows": int(len(part)), "feature": feat,
                         "n_valid": int(len(v)), "q1": v.quantile(0.25),
                         "median": v.median(), "q3": v.quantile(0.75)})
    return pd.DataFrame(rows)


def plot_mistake_profiles(summary, model_name, split_name):
    n_rows = summary.groupby("group")["n_rows"].first()
    fig, axes = plt.subplots(2, 4, figsize=(14, 6.8), sharey=True, constrained_layout=True)
    for ax, feat in zip(axes.ravel(), FEATURES):
        part = summary[summary["feature"] == feat].set_index("group")
        for k, g in enumerate(GROUP_ORDER):
            q1, med, q3 = part.loc[g, ["q1", "median", "q3"]]
            if pd.isna(med):
                continue
            mistake = g in ("FP", "FN")
            ax.barh(k, q3 - q1, left=q1, height=0.5, edgecolor=INK,
                    color=INK if mistake else LIGHT)
            ax.plot([med, med], [k - 0.25, k + 0.25], linewidth=2.5,
                    color="white" if mistake else INK)
            ax.annotate(f"{med:.3g}", (q3, k), xytext=(4, 0), textcoords="offset points",
                        va="center", fontsize=8)
        ax.set_yticks(range(len(GROUP_ORDER)),
                      [f"{GROUP_NAMES[g]} ({g}, n={n_rows[g]})" for g in GROUP_ORDER])
        ax.set_ylim(len(GROUP_ORDER) - 0.4, -0.6)
        ax.set_title(LABELS[feat], fontsize=10)
    fig.legend(handles=[Patch(facecolor=LIGHT, edgecolor=INK, label="Correct prediction"),
                        Patch(facecolor=INK, edgecolor=INK, label="Mistake")],
               loc="outside lower center", ncol=2, frameon=False)
    fig.suptitle(f"{model_name}, split {split_name}: cleaned feature summaries by prediction "
                 "group (median and interquartile range; invalid zeros and ages masked)",
                 fontweight="bold")
    save(fig, f"mistake_profiles_{split_name.replace('/', '_')}_"
              f"{model_name.replace(' ', '_')}.png")


def run_models(splits):
    results, score_rows, curve_frames, summary_frames = {}, [], [], []
    for split_name, s in splits.items():
        tag = split_name.replace("/", "_")
        # carve the curve rows out of the training rows first; tuning never sees them
        X_fit, X_curve, y_fit, y_curve = train_test_split(
            s["X_train"], s["y_train"], test_size=CURVE_SIZE, stratify=s["y_train"],
            random_state=SEED)

        models = {"RF default": as_pipeline(make_rf()),
                  "RF tuned": tuned(make_rf(), RF_GRID),
                  "XGB default": as_pipeline(make_xgb()),
                  "XGB tuned": tuned(make_xgb(), XGB_GRID)}

        X_test, y_test = s["X_test"], s["y_test"]
        test_masked = MaskInvalid().transform(X_test)          # for the mistake tables
        mistakes = test_masked.copy()
        mistakes["actual"] = y_test.to_numpy()

        curves, record, preds, importances = {}, {}, {}, {}
        for model_name in MODEL_ORDER:
            model = models[model_name]
            model.fit(X_fit, y_fit)
            fitted = model.best_estimator_ if isinstance(model, GridSearchCV) else model
            scores = test_scores(fitted, X_test, y_test)
            curves[model_name] = inner_curves(fitted, X_curve, y_curve)
            preds[model_name] = fitted.predict(X_test)
            names = processed_feature_names(fitted.named_steps["prep"])
            values = fitted.named_steps["model"].feature_importances_
            importances[model_name] = (names, values)
            share = np.asarray(values, dtype=float) / np.sum(values)
            importance_share = {n: float(v) for n, v in zip(names, share)}

            # mistake table, error-group summaries and medians (invalid zeros/ages masked)
            col = model_name.replace(" ", "_")
            labels = error_labels(y_test, preds[model_name])
            mistakes[f"{col}_prob"] = fitted.predict_proba(X_test)[:, 1]
            mistakes[f"{col}_pred"] = preds[model_name]
            mistakes[f"{col}_error"] = labels
            groups = {}
            for g in GROUP_ORDER:
                rows = test_masked[labels == g]
                groups[g] = {"n": int(len(rows)),
                             "median": {f: finite_or_none(rows[f].median()) for f in FEATURES}}
            record[model_name] = {"test": scores, "feature_importance": importance_share,
                                  "error_groups": groups}
            if isinstance(model, GridSearchCV):
                i = model.best_index_
                record[model_name]["best_params"] = {
                    k.replace("model__", ""): v for k, v in model.cv_results_["params"][i].items()}
                record[model_name]["cv_balanced_accuracy"] = model.cv_results_["mean_test_balanced_accuracy"][i]
                record[model_name]["cv_recall"] = model.cv_results_["mean_test_recall"][i]

            summary = summarise_error_groups(test_masked, labels)
            summary_frames.append(summary.assign(split=split_name, model=model_name))
            if model_name in MISTAKE_PLOT_MODELS:
                plot_mistake_profiles(summary, model_name, split_name)

            score_rows.append({"split": split_name, "model": model_name, **scores,
                               **importance_row(names, values)})
            curve_frames.append(pd.DataFrame({"split": split_name, "model": model_name,
                                              **curves[model_name]}))

        plot_inner_curves(curves, split_name)
        plot_confusion_matrices(preds, y_test, split_name)
        plot_feature_importance(importances, split_name)
        save_csv(mistakes, f"mistakes_{tag}.csv", index_label="row")

        results[split_name] = {"rows": {"fit": len(X_fit), "curve": len(X_curve),
                                        "test": len(X_test)},
                               "plain_pos_weight": PLAIN_POS_WEIGHT,
                               "pos_weight_choices": POS_WEIGHT_CHOICES, "models": record}

    save_csv(pd.DataFrame(score_rows), "test_scores.csv", index=False)
    save_csv(pd.concat(curve_frames), "inner_curves.csv", index=False)
    save_csv(pd.concat(summary_frames)[["split", "model", "group", "n_rows", "feature",
                                        "n_valid", "q1", "median", "q3"]],
             "mistake_feature_summaries.csv", index=False)
    RESULTS_JSON.write_text(json.dumps(
        results, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    print(RESULTS_JSON.name)


def main():
    PLOTS_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)

    df = load_clean_data()

    # plot-only copy: clinical zeros and ages outside 18-100 masked, same rule as the pipeline
    plot_df = df.copy()
    plot_df[FEATURES] = MaskInvalid().transform(df[FEATURES])
    plot_class_balance(df)
    plot_split_violins(plot_df)
    plot_half_kendall(plot_df)
    plot_glucose_in_pregnancy(plot_df)

    # two independent stratified outer splits of the full rows (partitions overlap)
    X, y = df[FEATURES], df["outcome"]
    splits = {}
    for name, test_size in SPLIT_TEST_SIZES.items():
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=SEED)
        splits[name] = {"X_train": X_train, "X_test": X_test,
                        "y_train": y_train, "y_test": y_test}

    run_models(splits)


if __name__ == "__main__":
    main()
