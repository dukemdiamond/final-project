"""
S2: learning Bayes net structure (AIMA 20.2.7).

Discretize the raw attributes, learn a DAG over them plus at_risk with
hill climbing on the BIC score (add / delete / reverse an edge, random
restarts), estimate the CPTs by counting with Laplace smoothing, and predict
P(at_risk | everything else) exactly from at_risk's Markov blanket.
"""

import numpy as np
import pandas as pd

from phase2.evaluate import SEED, load_full

TARGET = "at_risk"

# fixed bins, picked before looking at the label
AGE_LEVELS = [15, 16, 17, 18, 19]          # 19 means 19 or older
ABSENCE_BINS = [-1, 0, 4, 10, np.inf]      # 0, 1-4, 5-10, more than 10
ORDINAL = {
    "Medu": range(0, 5), "Fedu": range(0, 5), "traveltime": range(1, 5),
    "studytime": range(1, 5), "failures": range(0, 4), "famrel": range(1, 6),
    "freetime": range(1, 6), "goout": range(1, 6), "Dalc": range(1, 6),
    "Walc": range(1, 6), "health": range(1, 6),
}


# -------------------------
# Data
# -------------------------
def discretize(df):
    """Turn the raw dataframe into small integer codes. Returns (data, names, cards)."""
    out = {}
    for c in df.columns:
        if c in ("G1", "G2", "G3", TARGET):
            continue
        if c == "age":
            out[c] = np.clip(df[c].values, 15, 19) - 15
        elif c == "absences":
            out[c] = pd.cut(df[c], ABSENCE_BINS, labels=False).values
        elif c in ORDINAL:
            lo = min(ORDINAL[c])
            out[c] = np.clip(df[c].values, lo, max(ORDINAL[c])) - lo
        else:
            cats = sorted(df[c].astype(str).unique())
            out[c] = pd.Categorical(df[c].astype(str), categories=cats).codes
    out[TARGET] = (df["G3"].values < 10).astype(int)
    data = pd.DataFrame(out).astype(int)

    cards = []
    for c in data.columns:
        if c == "age":
            cards.append(len(AGE_LEVELS))
        elif c == "absences":
            cards.append(len(ABSENCE_BINS) - 1)
        elif c in ORDINAL:
            cards.append(len(ORDINAL[c]))
        elif c == TARGET:
            cards.append(2)
        else:
            cards.append(df[c].astype(str).nunique())
    return data.values, list(data.columns), np.array(cards)


# -------------------------
# Scoring
# -------------------------
def config_index(D, parents, cards):
    """Mixed radix index of each row's parent values."""
    idx = np.zeros(len(D), dtype=np.int64)
    for p in parents:
        idx = idx * cards[p] + D[:, p]
    return idx


def counts(D, i, parents, cards):
    q = int(np.prod([cards[p] for p in parents])) if parents else 1
    r = cards[i]
    cfg = config_index(D, parents, cards)
    return np.bincount(cfg * r + D[:, i], minlength=q * r).reshape(q, r)


class BIC:
    """
    BIC family score: log-likelihood at the MLE minus (log N / 2) * #params.
    It decomposes over families, so each (node, parents) score is cached.
    `penalty` scales the complexity term (1 is plain BIC).
    """

    def __init__(self, D, cards, penalty=1.0):
        self.D, self.cards, self.penalty = D, cards, penalty
        self.logN = np.log(len(D))
        self.cache = {}

    def family(self, i, parents):
        key = (i, tuple(sorted(parents)))
        if key not in self.cache:
            N = counts(self.D, i, key[1], self.cards)
            Nj = N.sum(axis=1, keepdims=True)
            nz = N > 0
            ll = float((N[nz] * np.log((N / np.maximum(Nj, 1))[nz])).sum())
            k = N.shape[0] * (self.cards[i] - 1)
            self.cache[key] = ll - self.penalty * 0.5 * self.logN * k
        return self.cache[key]

    def total(self, parents):
        return sum(self.family(i, parents[i]) for i in range(len(parents)))


# -------------------------
# Structure search
# -------------------------
def reaches(parents, start, goal):
    """True if there is a directed path start -> ... -> goal."""
    n = len(parents)
    children = [[] for _ in range(n)]
    for v in range(n):
        for u in parents[v]:
            children[u].append(v)
    stack, seen = [start], {start}
    while stack:
        u = stack.pop()
        if u == goal:
            return True
        for w in children[u]:
            if w not in seen:
                seen.add(w)
                stack.append(w)
    return False


def hill_climb(score, parents, max_parents=2, max_steps=500):
    """Greedy best improvement over add / delete / reverse moves until no move helps."""
    n = len(parents)
    parents = [set(p) for p in parents]
    for _ in range(max_steps):
        moves = []
        for v in range(n):
            base_v = score.family(v, parents[v])
            for u in range(n):
                if u == v:
                    continue
                if u in parents[v]:
                    # delete u -> v
                    d = score.family(v, parents[v] - {u}) - base_v
                    moves.append((d, "del", u, v))
                    # reverse u -> v into v -> u
                    if len(parents[u]) < max_parents:
                        d2 = d + score.family(u, parents[u] | {v}) - score.family(u, parents[u])
                        moves.append((d2, "rev", u, v))
                elif v not in parents[u] and len(parents[v]) < max_parents:
                    d = score.family(v, parents[v] | {u}) - base_v
                    moves.append((d, "add", u, v))
        moves.sort(key=lambda m: -m[0])
        done = True
        for d, kind, u, v in moves:
            if d <= 1e-9:
                break
            if kind == "add" and reaches(parents, v, u):
                continue
            if kind == "rev":
                parents[v].discard(u)
                cyclic = reaches(parents, u, v)
                parents[v].add(u)
                if cyclic:
                    continue
            if kind == "add":
                parents[v].add(u)
            elif kind == "del":
                parents[v].discard(u)
            else:
                parents[v].discard(u)
                parents[u].add(v)
            done = False
            break
        if done:
            break
    return parents


def random_dag(n, max_parents, rng, p_edge=0.05):
    order = rng.permutation(n)
    parents = [set() for _ in range(n)]
    for a in range(n):
        for b in range(a + 1, n):
            u, v = order[a], order[b]
            if len(parents[v]) < max_parents and rng.random() < p_edge:
                parents[v].add(u)
    return parents


def learn_structure(D, cards, max_parents=2, restarts=5, penalty=1.0, seed=SEED):
    """Random restart hill climbing; the first start is the empty graph."""
    rng = np.random.default_rng(seed)
    score = BIC(D, cards, penalty)
    n = D.shape[1]
    best, best_s = None, -np.inf
    for r in range(restarts + 1):
        start = [set() for _ in range(n)] if r == 0 else random_dag(n, max_parents, rng)
        g = hill_climb(score, start, max_parents)
        s = score.total(g)
        if s > best_s:
            best, best_s = g, s
    return best, best_s


# -------------------------
# Parameters and inference
# -------------------------
class BayesNet:
    def __init__(self, parents, cards, target, alpha=1.0):
        self.parents = [tuple(sorted(p)) for p in parents]
        self.cards, self.target, self.alpha = cards, target, alpha
        self.cpt = None

    def fit(self, D):
        # CPTs by counting with add-alpha (Laplace) smoothing
        self.cpt = []
        for i, pa in enumerate(self.parents):
            N = counts(D, i, pa, self.cards) + self.alpha
            self.cpt.append(N / N.sum(axis=1, keepdims=True))
        return self

    def children(self, i):
        return [c for c, pa in enumerate(self.parents) if i in pa]

    def markov_blanket(self, i):
        ch = self.children(i)
        mb = set(self.parents[i]) | set(ch)
        for c in ch:
            mb |= set(self.parents[c])
        mb.discard(i)
        return sorted(mb)

    def predict_proba(self, D):
        """
        P(target = 1 | all other variables). Only the target's own CPT and its
        children's CPTs depend on the target, so everything else cancels.
        """
        t = self.target
        logp = np.zeros((len(D), self.cards[t]))
        for a in range(self.cards[t]):
            Da = D.copy()
            Da[:, t] = a
            for i in [t] + self.children(t):
                cfg = config_index(Da, self.parents[i], self.cards)
                logp[:, a] += np.log(self.cpt[i][cfg, Da[:, i]])
        logp -= logp.max(axis=1, keepdims=True)
        p = np.exp(logp)
        return p[:, 1] / p.sum(axis=1)

    def edges(self, names):
        return [(names[u], names[v]) for v, pa in enumerate(self.parents) for u in pa]


def naive_bayes_parents(n, target):
    return [set() if i == target else {target} for i in range(n)]


PENALTY_GRID = [1.0, 0.5, 0.25]


def choose_penalty(D, cards, target, grid=PENALTY_GRID, seed=SEED, **kw):
    """
    Pick the BIC penalty scale by inner 3-fold CV on the training rows, using
    the log loss of P(at_risk | rest) on the held-out inner fold.
    """
    from sklearn.model_selection import StratifiedKFold
    y = D[:, target]
    loss = {c: 0.0 for c in grid}
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    for tr, va in cv.split(D, y):
        for c in grid:
            parents, _ = learn_structure(D[tr], cards, penalty=c, **kw)
            p = BayesNet(parents, cards, target).fit(D[tr]).predict_proba(D[va])
            p = np.clip(p, 1e-6, 1 - 1e-6)
            loss[c] -= np.sum(y[va] * np.log(p) + (1 - y[va]) * np.log(1 - p))
    return min(grid, key=lambda c: (loss[c], -c))


# -------------------------
# Fit functions that plug into evaluate.cross_validate
# They take row indices so the BN can use the discrete data and the
# phase 1 models can use the one-hot data for the same rows.
# -------------------------
def bn_fit(D, cards, target, structure="learned", log=None, **kw):
    def fit(rows, y):
        rows = np.asarray(rows).ravel()
        Dtr = D[rows]
        penalty = None
        if structure == "learned":
            penalty = kw.get("penalty", 1.0)
            opts = {k: v for k, v in kw.items() if k != "penalty"}
            if penalty == "cv":
                penalty = choose_penalty(Dtr, cards, target, **opts)
            parents, _ = learn_structure(Dtr, cards, penalty=penalty, **opts)
        elif structure == "naive":
            parents = naive_bayes_parents(D.shape[1], target)
        else:
            parents = [set() for _ in range(D.shape[1])]
        bn = BayesNet(parents, cards, target).fit(Dtr)
        bn.penalty = penalty
        if log is not None:
            log.append(bn)
        return lambda R: bn.predict_proba(D[np.asarray(R).ravel()])
    return fit


def on_rows(fit, X):
    """Adapt a fit function on a feature matrix to one that takes row indices."""
    X = np.asarray(X)

    def fit_rows(rows, y):
        pred = fit(X[np.asarray(rows).ravel()], y)
        return lambda R: pred(X[np.asarray(R).ravel()])
    return fit_rows


def discrete_full():
    return discretize(load_full())


# -------------------------
# Experiment
# -------------------------
def run(folds=None):
    from phase2.evaluate import (get_Xy, outer_folds, cross_validate, average,
                                 fit_rf, fit_gb)
    D, names, cards = discrete_full()
    T = names.index(TARGET)
    X, y = get_Xy()
    assert (D[:, T] == y).all()
    rows = np.arange(len(y)).reshape(-1, 1)
    if folds is None:
        folds = outer_folds(y)

    rf, gb = on_rows(fit_rf, X), on_rows(fit_gb, X)
    log_bic, log_cv = [], []
    probs = {}
    runs = [
        ("empty graph (prior)", bn_fit(D, cards, T, "empty")),
        ("naive Bayes structure", bn_fit(D, cards, T, "naive")),
        ("learned BN (BIC)", bn_fit(D, cards, T, log=log_bic)),
        ("learned BN (CV penalty)", bn_fit(D, cards, T, log=log_cv, penalty="cv")),
        ("random forest", rf),
        ("RF + GB", average(rf, gb)),
        ("RF + GB + BN", average(rf, gb, bn_fit(D, cards, T, penalty="cv"))),
    ]
    res = []
    for name, fit in runs:
        probs[name] = []
        res.append(cross_validate(fit, rows, y, folds, name, probs=probs[name]))
        print("done", name, flush=True)
    res = pd.concat(res, ignore_index=True)

    # structures from the outer fits only (each fold also does 3 inner fits)
    edges = []
    for kind, log in [("BIC", log_bic), ("CV penalty", log_cv)]:
        for i, bn in enumerate(log[::4]):
            mb = [names[j] for j in bn.markov_blanket(T)]
            edges.append({"score": kind, "fold": i, "penalty": bn.penalty,
                          "n_edges": len(bn.edges(names)),
                          "edges": ";".join(f"{u}->{v}" for u, v in bn.edges(names)),
                          "blanket": ";".join(mb)})
    edges = pd.DataFrame(edges)

    # one structure on all rows, for the figure
    parents, s = learn_structure(D, cards)
    full_bn = BayesNet(parents, cards, T).fit(D)
    parents_half, _ = learn_structure(D, cards, penalty=0.5)
    half_bn = BayesNet(parents_half, cards, T).fit(D)

    return {"cv": res, "structures": edges, "probs": probs, "y": y,
            "names": names, "full_bn": full_bn, "half_bn": half_bn, "T": T}


if __name__ == "__main__":
    from phase2.evaluate import fmt_table, wins
    out = run()
    print(fmt_table(out["cv"]))
    for m, b in [("learned BN (BIC)", "naive Bayes structure"),
                 ("learned BN (CV penalty)", "naive Bayes structure"),
                 ("learned BN (CV penalty)", "random forest"),
                 ("RF + GB + BN", "RF + GB"), ("RF + GB + BN", "random forest")]:
        print(m, "vs", b, [wins(out["cv"], m, b, k) for k in ["f1", "auc", "brier"]])
    print(out["structures"][["score", "fold", "penalty", "n_edges", "blanket"]])
    print(out["full_bn"].edges(out["names"]))
