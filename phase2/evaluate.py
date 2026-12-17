"""
Shared evaluation protocol for phase 2.

Repeated stratified 5-fold CV on the full dataset. Every model is fit on the
training fold only, the decision threshold is picked on inner out-of-fold
predictions from the training fold, and the test fold is only used for scoring.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.metrics import f1_score, roc_auc_score, brier_score_loss, accuracy_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from student_project.student_project import (  # noqa: E402
    load_data, preprocess_data, train_gb_pipeline, RandomForest,
)

DATA_PATH = ROOT / "datasets" / "student-mat.csv"
RESULTS = ROOT / "results"
SEED = 42
N_SPLITS = 5
N_REPEATS = 3


# -------------------------
# Data
# -------------------------
def load_full():
    """The full 395 row dataset (not the mini one)."""
    return load_data(DATA_PATH)


def get_Xy(df=None):
    """
    Phase 1 preprocessing: at_risk = G3 < 10, drop G1-G3, one-hot, min-max.
    None of this looks at the label, so doing it once on all rows is fine.
    """
    if df is None:
        df = load_full()
    D = preprocess_data(df)
    y = D.pop("at_risk").values.astype(int)
    return D, y


def outer_folds(y, n_repeats=N_REPEATS):
    cv = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=n_repeats, random_state=SEED)
    return list(cv.split(np.zeros(len(y)), y))


# -------------------------
# Models
# A model is a function fit(X_train, y_train) -> predict_proba(X) (class 1 prob)
# -------------------------
def fit_dummy(X, y):
    p = float(np.mean(y))
    return lambda Z: np.full(len(Z), p)


def fit_rf(X, y, n_estimators=50, max_depth=6, seed=SEED):
    rf = RandomForest(n_estimators=n_estimators, max_depth=max_depth, random_state=seed)
    rf.fit(np.asarray(X), y)
    return lambda Z: rf.predict_proba(np.asarray(Z))[:, 1]


def fit_gb(X, y):
    model = train_gb_pipeline(pd.DataFrame(np.asarray(X)), y)
    return lambda Z: model.predict_proba(pd.DataFrame(np.asarray(Z)))[:, 1]


def fit_lr(X, y):
    from sklearn.linear_model import LogisticRegression
    lr = LogisticRegression(C=1.0, max_iter=2000)
    lr.fit(np.asarray(X), y)
    return lambda Z: lr.predict_proba(np.asarray(Z))[:, 1]


def average(*fits):
    """Equal weight average of several models' probabilities."""
    def fit(X, y):
        preds = [f(X, y) for f in fits]
        return lambda Z: np.mean([p(Z) for p in preds], axis=0)
    return fit


# -------------------------
# Threshold and metrics
# -------------------------
def best_threshold(y, p):
    """Threshold that maximizes F1 on (y, p)."""
    best_t, best_f = 0.5, -1.0
    for t in np.unique(np.round(p, 4)):
        f = f1_score(y, (p >= t).astype(int), zero_division=0)
        if f > best_f:
            best_t, best_f = float(t), f
    return best_t


def inner_oof(fit, X, y, n_splits=3, seed=SEED):
    """Out-of-fold probabilities on the training data, used to pick the threshold."""
    X = np.asarray(X)
    oof = np.zeros(len(y))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr, te in cv.split(X, y):
        oof[te] = fit(X[tr], y[tr])(X[te])
    return oof


def scores(y, p, t):
    yhat = (p >= t).astype(int)
    return {
        "f1": f1_score(y, yhat, zero_division=0),
        "auc": roc_auc_score(y, p),
        "brier": brier_score_loss(y, p),
        "acc": accuracy_score(y, yhat),
    }


def cross_validate(fit, X, y, folds, name="model", tune_threshold=True, probs=None):
    """
    Run fit on every outer fold. Returns one row of scores per fold.
    fit gets numpy arrays and returns a predict_proba function.
    If probs is a list, (fold, test rows, test probabilities) get appended to it.
    """
    X = np.asarray(X)
    rows = []
    for i, (tr, te) in enumerate(folds):
        pred = fit(X[tr], y[tr])
        p = pred(X[te])
        if probs is not None:
            probs.append((i, te, p))
        if tune_threshold:
            t = best_threshold(y[tr], inner_oof(fit, X[tr], y[tr]))
        else:
            t = 0.5
        r = scores(y[te], p, t)
        r.update({"model": name, "fold": i, "threshold": t})
        rows.append(r)
    return pd.DataFrame(rows)


def summarize(df, metrics=("f1", "auc", "brier", "acc")):
    """mean and sd of each metric per model, in the order models first appear."""
    order = list(dict.fromkeys(df["model"]))
    out = df.groupby("model")[list(metrics)].agg(["mean", "std"]).loc[order]
    return out


def wins(df, model, baseline, metric):
    """How many folds `model` beats `baseline` on `metric` (lower is better for brier)."""
    a = df[df.model == model].sort_values("fold")[metric].values
    b = df[df.model == baseline].sort_values("fold")[metric].values
    better = a < b if metric == "brier" else a > b
    return int(better.sum()), len(a)


def fmt_table(df, metrics=("f1", "auc", "brier", "acc")):
    s = summarize(df, metrics)
    lines = []
    for m in s.index:
        cells = [f"{s.loc[m, (k, 'mean')]:.3f} ± {s.loc[m, (k, 'std')]:.3f}" for k in metrics]
        lines.append(f"{m:<28}" + "  ".join(cells))
    return "\n".join(lines)


if __name__ == "__main__":
    X, y = get_Xy()
    print(X.shape, "at risk rate", round(y.mean(), 3))
    folds = outer_folds(y)
    res = pd.concat([
        cross_validate(fit_dummy, X, y, folds, "dummy"),
        cross_validate(fit_lr, X, y, folds, "logistic regression"),
        cross_validate(fit_gb, X, y, folds, "gradient boosting"),
        cross_validate(fit_rf, X, y, folds, "random forest (scratch)"),
    ])
    print(fmt_table(res))
