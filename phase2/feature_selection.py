"""
S1: feature selection by random forest Gini importance.

Rank the features by the scratch random forest's mean impurity decrease
(computed on the training fold only) and keep the useful ones. Two rules:

  top-k:  keep the k most important, with k picked by inner CV
  shadow: add a shuffled copy of every feature, refit, and keep the real
          features that beat the shuffled ones (q-th percentile of the
          shadow importances) in a majority of 3 refits

Both run on the training fold only and sit on top of the phase 1 models.
"""

import time

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

from phase2.evaluate import (
    SEED, RandomForest, get_Xy, outer_folds, cross_validate,
    fit_rf, fit_gb, fit_lr, fmt_table, wins,
)

K_GRID = [5, 8, 10, 15, 20, 25, 30, 40, 56]


def rank_features(X, y, seed=SEED):
    """Feature indices from most to least important."""
    rf = RandomForest(n_estimators=100, max_depth=6, random_state=seed)
    rf.fit(np.asarray(X), y)
    return np.argsort(-rf.feature_importances_, kind="mergesort"), rf.feature_importances_


def choose_k(fit, X, y, ks=K_GRID, seed=SEED):
    """Pick k by inner 3-fold CV AUC. The ranking is redone inside each inner fold."""
    X = np.asarray(X)
    ks = [k for k in ks if k <= X.shape[1]]
    auc = {k: [] for k in ks}
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    for tr, va in cv.split(X, y):
        order, _ = rank_features(X[tr], y[tr], seed)
        for k in ks:
            cols = order[:k]
            p = fit(X[tr][:, cols], y[tr])(X[va][:, cols])
            auc[k].append(roc_auc_score(y[va], p))
    means = {k: np.mean(v) for k, v in auc.items()}
    return max(ks, key=lambda k: (means[k], -k)), means


def with_selection(fit, ks=K_GRID, log=None):
    """Wrap a phase 1 model so it ranks features, picks k, then fits on the top k."""
    def fit_sel(X, y):
        X = np.asarray(X)
        k, _ = choose_k(fit, X, y, ks)
        order, _ = rank_features(X, y)
        cols = order[:k]
        if log is not None:
            log.append({"k": k, "cols": cols})
        pred = fit(X[:, cols], y)
        return lambda Z: pred(np.asarray(Z)[:, cols])
    return fit_sel


def shadow_select(X, y, q=100, reps=3, seed=SEED):
    """
    Indices of features whose importance beats the q-th percentile of the
    shadow (shuffled) features' importances in most of `reps` refits.
    A shuffled column has no link to y, so its importance is what pure noise
    gets from the impurity criterion.
    """
    X = np.asarray(X)
    rng = np.random.default_rng(seed)
    d = X.shape[1]
    hits = np.zeros(d)
    for r in range(reps):
        S = np.column_stack([rng.permutation(X[:, j]) for j in range(d)])
        rf = RandomForest(n_estimators=100, max_depth=6, random_state=seed + r)
        rf.fit(np.hstack([X, S]), y)
        imp = rf.feature_importances_
        hits += imp[:d] > np.percentile(imp[d:], q)
    keep = np.where(hits >= (reps + 1) // 2)[0]
    if len(keep) == 0:
        keep = np.argsort(-hits)[:1]
    return keep


def with_shadow(fit, q=100, log=None):
    def fit_sel(X, y):
        X = np.asarray(X)
        cols = shadow_select(X, y, q)
        if log is not None:
            log.append({"k": len(cols), "cols": cols})
        pred = fit(X[:, cols], y)
        return lambda Z: pred(np.asarray(Z)[:, cols])
    return fit_sel


def fixed_k(fit, k):
    """Top k features with a fixed k, ranking still done on the training data."""
    def fit_k(X, y):
        X = np.asarray(X)
        order, _ = rank_features(X, y)
        cols = order[:k]
        pred = fit(X[:, cols], y)
        return lambda Z: pred(np.asarray(Z)[:, cols])
    return fit_k


def k_curve(fit, X, y, folds, ks=K_GRID, name="model"):
    """Test AUC for each fixed k on each outer fold (no threshold needed)."""
    X = np.asarray(X)
    rows = []
    for i, (tr, te) in enumerate(folds):
        order, _ = rank_features(X[tr], y[tr])
        for k in ks:
            cols = order[:k]
            p = fit(X[tr][:, cols], y[tr])(X[te][:, cols])
            rows.append({"model": name, "fold": i, "k": k, "auc": roc_auc_score(y[te], p)})
    return pd.DataFrame(rows)


def importances(X, y, folds):
    """Mean Gini importance of each feature across the outer training folds."""
    X = np.asarray(X)
    imps = [rank_features(X[tr], y[tr])[1] for tr, _ in folds]
    return np.mean(imps, axis=0), np.std(imps, axis=0)


def run(folds=None):
    X, y = get_Xy()
    names = list(X.columns)
    if folds is None:
        folds = outer_folds(y)

    models = {"random forest": fit_rf, "gradient boosting": fit_gb,
              "logistic regression": fit_lr}
    results, picks, times = [], [], []
    for name, fit in models.items():
        variants = [("all 56", lambda log: fit),
                    ("top-k", lambda log: with_selection(fit, log=log)),
                    ("shadow q90", lambda log: with_shadow(fit, 90, log=log)),
                    ("shadow max", lambda log: with_shadow(fit, 100, log=log))]
        for vname, make in variants:
            log = []
            t0 = time.time()
            results.append(cross_validate(make(log), X, y, folds, f"{name} ({vname})"))
            times.append({"model": name, "variant": vname, "seconds": time.time() - t0})
            # the log also has the inner threshold fits; the outer fit is every 4th entry
            for i, entry in enumerate(log[::4]):
                picks.append({"model": name, "variant": vname, "fold": i, "k": entry["k"],
                              "features": ";".join(names[c] for c in entry["cols"])})
            print("done", name, vname, flush=True)

    res = pd.concat(results, ignore_index=True)
    curve = pd.concat([k_curve(f, X, y, folds, name=n) for n, f in models.items()],
                      ignore_index=True)
    mean_imp, sd_imp = importances(X, y, folds)
    imp = pd.DataFrame({"feature": names, "importance": mean_imp, "sd": sd_imp})
    imp = imp.sort_values("importance", ascending=False, ignore_index=True)
    return {"cv": res, "picks": pd.DataFrame(picks), "curve": curve,
            "importance": imp, "times": pd.DataFrame(times)}


if __name__ == "__main__":
    out = run()
    print(fmt_table(out["cv"]))
    for m in ["random forest", "gradient boosting", "logistic regression"]:
        for v in ["top-k", "shadow q90", "shadow max"]:
            print(m, v, [wins(out["cv"], f"{m} ({v})", f"{m} (all 56)", met)
                         for met in ["f1", "auc", "brier"]])
    print(out["picks"].groupby(["model", "variant"])["k"].describe())
    print(out["importance"].head(15))
    print(out["curve"].groupby(["model", "k"])["auc"].mean().unstack(0).round(3))
    print(out["times"])
