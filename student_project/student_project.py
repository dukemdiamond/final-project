# student_project/student_project.py
"""
CS4100 Phase 1: load the student data, preprocess it, fit a gradient boosting
pipeline, and build a random forest from scratch.
"""

from pathlib import Path
import pandas as pd
import numpy as np
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
GRADE_COLS = ["G1", "G2", "G3"]


# -------------------------
# Section A: Data Loading
# -------------------------
def _read_csv(path):
    # the mini file uses "," and the full UCI file uses ";"
    df = pd.read_csv(path, sep=";")
    if df.shape[1] == 1:
        df = pd.read_csv(path, sep=",")
    return df


def load_data(path=None):
    """Load the student dataset. Prefers the mini file when no path is given."""
    if path is not None:
        return _read_csv(Path(path))

    candidates = [
        ROOT / "student-mat-mini.csv",
        ROOT / "datasets" / "student-mat-mini.csv",
        ROOT / "datasets" / "student-mat.csv",
        ROOT / "student-mat.csv",
    ]
    for p in candidates:
        if p.exists():
            return _read_csv(p)
    raise FileNotFoundError("Could not find student-mat-mini.csv or student-mat.csv")


# -------------------------
# Section B: Exploratory / Preprocessing helpers
# -------------------------
def summary_stats():
    df = load_data()
    return {
        "mean_G3": float(df["G3"].mean()),
        "median_absences": float(df["absences"].median()),
    }


def compute_correlations():
    df = load_data()
    return df.corr(numeric_only=True)


def preprocess_data(df):
    """
    Make at_risk = (G3 < 10), drop the grade columns, impute, one-hot encode
    the categoricals and min-max scale every feature to [0, 1].
    """
    df = df.copy()
    target = (df["G3"] < 10).astype(int)

    X = df.drop(columns=GRADE_COLS + ["at_risk"], errors="ignore")

    # impute instead of dropping rows so at_risk lines up with the raw df
    num_cols = X.select_dtypes(include=np.number).columns
    cat_cols = [c for c in X.columns if c not in num_cols]
    for c in num_cols:
        X[c] = X[c].fillna(X[c].median())
    for c in cat_cols:
        X[c] = X[c].fillna(X[c].mode().iloc[0]).astype(str)

    X = pd.get_dummies(X, columns=cat_cols, drop_first=False, dtype=float)
    X = X.astype(float)

    # min-max scale; constant columns go to 0
    mn, mx = X.min(), X.max()
    rng = (mx - mn).replace(0, 1.0)
    X = (X - mn) / rng

    X["at_risk"] = target.values
    return X


# -------------------------
# Section B: Gradient Boosting Pipeline
# -------------------------
def train_gb_pipeline(X_train=None, y_train=None):
    """Fit a Pipeline of (preprocessor, classifier) and return it."""
    from sklearn.pipeline import Pipeline
    from sklearn.compose import ColumnTransformer, make_column_selector
    from sklearn.preprocessing import MinMaxScaler
    from sklearn.ensemble import GradientBoostingClassifier

    # select columns by dtype, since a test passes integer column names
    preprocessor = ColumnTransformer(
        [("num", MinMaxScaler(), make_column_selector(dtype_include=np.number))]
    )
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", GradientBoostingClassifier(random_state=42)),
    ])
    model.fit(X_train, y_train)
    return model


# -------------------------
# Section C: Random Forest (From Scratch)
# -------------------------
def _gini(y):
    if len(y) == 0:
        return 0.0
    p = np.mean(y)
    return 1.0 - p * p - (1 - p) * (1 - p)


class DecisionTree:
    def __init__(self, max_depth=None, min_samples_split=2, max_features=None,
                 random_state=None):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.random_state = random_state
        self.tree = None
        self.n_features = None
        self.importances_ = None

    def _best_split(self, X, y, features):
        """Return (feature, threshold, gain) with the lowest weighted Gini."""
        n = len(y)
        parent = _gini(y)
        best = (None, None, 0.0)
        for f in features:
            col = X[:, f]
            order = np.argsort(col, kind="mergesort")
            xs, ys = col[order], y[order]
            # running count of positives on the left side
            left_pos = np.cumsum(ys)
            total_pos = left_pos[-1]
            for i in range(1, n):
                if xs[i] == xs[i - 1]:
                    continue
                nl, nr = i, n - i
                pl = left_pos[i - 1] / nl
                pr = (total_pos - left_pos[i - 1]) / nr
                gl = 1 - pl * pl - (1 - pl) ** 2
                gr = 1 - pr * pr - (1 - pr) ** 2
                gain = parent - (nl * gl + nr * gr) / n
                if gain > best[2] + 1e-12:
                    best = (f, (xs[i] + xs[i - 1]) / 2.0, gain)
        return best

    def _leaf(self, y):
        frac = float(np.mean(y)) if len(y) else 0.0
        return {"leaf": True, "label": int(frac > 0.5), "prob": frac}

    def _build(self, X, y, depth):
        if (len(set(y.tolist())) <= 1
                or (self.max_depth is not None and depth >= self.max_depth)
                or len(y) < self.min_samples_split):
            return self._leaf(y)

        d = X.shape[1]
        if self.max_features is None:
            features = range(d)
        else:
            k = max(1, min(d, int(self.max_features)))
            features = self._rng.choice(d, size=k, replace=False)

        f, thr, gain = self._best_split(X, y, features)
        if f is None:
            return self._leaf(y)

        # weighted impurity drop, used for feature importance
        self.importances_[f] += gain * len(y)

        mask = X[:, f] <= thr
        return {
            "leaf": False, "feature": int(f), "threshold": float(thr),
            "left": self._build(X[mask], y[mask], depth + 1),
            "right": self._build(X[~mask], y[~mask], depth + 1),
        }

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).astype(int)
        self.n_features = X.shape[1]
        self.importances_ = np.zeros(self.n_features)
        self._rng = np.random.default_rng(self.random_state)
        self.tree = self._build(X, y, 0)
        total = self.importances_.sum()
        if total > 0:
            self.importances_ = self.importances_ / total
        return self

    def _walk(self, x):
        node = self.tree
        while not node["leaf"]:
            node = node["left"] if x[node["feature"]] <= node["threshold"] else node["right"]
        return node

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        return np.array([self._walk(x)["label"] for x in X], dtype=int)

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        p = np.array([self._walk(x)["prob"] for x in X])
        return np.column_stack([1 - p, p])


class RandomForest:
    def __init__(self, n_estimators=10, max_depth=None, sample_size=None, random_state=42,
                 max_features="sqrt"):
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.sample_size = sample_size
        self.random_state = random_state
        self.max_features = max_features
        self.trees = []
        self.feature_importances_ = None

    def _n_split_features(self, d):
        if self.max_features is None:
            return None
        if self.max_features == "sqrt":
            return max(1, int(np.sqrt(d)))
        return int(self.max_features)

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).astype(int)
        n, d = X.shape
        m = n if self.sample_size is None else int(self.sample_size)
        rng = np.random.default_rng(self.random_state)

        self.trees = []
        for _ in range(self.n_estimators):
            # bootstrap sample with replacement
            idx = rng.integers(0, n, size=m)
            tree = DecisionTree(
                max_depth=self.max_depth,
                max_features=self._n_split_features(d),
                random_state=int(rng.integers(0, 2**31 - 1)),
            )
            tree.fit(X[idx], y[idx])
            self.trees.append(tree)

        self.feature_importances_ = np.mean([t.importances_ for t in self.trees], axis=0)
        return self

    def predict_proba(self, X):
        # fraction of trees that vote for class 1
        votes = np.array([t.predict(X) for t in self.trees])
        p = votes.mean(axis=0)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        votes = np.array([t.predict(X) for t in self.trees])
        n_trees = votes.shape[0]
        labels = []
        for col in votes.T:
            counts = Counter(col.tolist())
            # majority vote; a tie goes to class 1 (at risk)
            labels.append(1 if counts[1] * 2 >= n_trees else 0)
        return np.array(labels, dtype=int)
