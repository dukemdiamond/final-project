"""
Rebuild every table and figure used in the report into results/.

    python -m phase2.run_all

Takes a few minutes. Everything is seeded, so reruns give the same numbers.
"""

import json
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from phase2 import evaluate as ev  # noqa: E402
from phase2 import feature_selection as fs  # noqa: E402
from phase2 import bayes_net as bnm  # noqa: E402

OUT = ev.RESULTS
FIG = OUT / "figures"
S1_MODELS = ["random forest", "gradient boosting", "logistic regression"]
S1_VARIANTS = ["all 56", "top-k", "shadow q90", "shadow max"]


def tex_table(df, models, metrics=("f1", "auc", "brier", "acc"), base=None):
    """LaTeX rows: model & mean (sd) per metric [& folds beating base on F1/AUC/Brier]."""
    s = ev.summarize(df, metrics)
    lines = []
    for m in models:
        cells = [f"{s.loc[m, (k, 'mean')]:.3f} ({s.loc[m, (k, 'std')]:.3f})" for k in metrics]
        if base is not None:
            if m == base:
                cells.append("--")
            else:
                w = [ev.wins(df, m, base, k)[0] for k in ("f1", "auc", "brier")]
                cells.append("/".join(str(v) for v in w))
        lines.append(m + " & " + " & ".join(cells) + r" \\")
    return "\n".join(lines)


def phase1(X, y, folds):
    runs = [
        ("dummy (prior)", ev.fit_dummy, True),
        ("logistic regression", ev.fit_lr, True),
        ("gradient boosting, t=0.5", ev.fit_gb, False),
        ("gradient boosting, tuned t", ev.fit_gb, True),
        ("random forest, t=0.5", ev.fit_rf, False),
        ("random forest, tuned t", ev.fit_rf, True),
    ]
    return pd.concat([ev.cross_validate(f, X, y, folds, n, tune_threshold=t)
                      for n, f, t in runs], ignore_index=True)


def plot_importance(imp):
    top = imp.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.barh(top.feature, top.importance, xerr=top.sd, color="#4C72B0", ecolor="0.4")
    ax.set_xlabel("mean Gini importance (15 training folds)")
    fig.tight_layout()
    fig.savefig(FIG / "importance.pdf")
    plt.close(fig)


def plot_k_curve(curve):
    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    for m, g in curve.groupby("model", sort=False):
        mean = g.groupby("k")["auc"].mean()
        ax.plot(mean.index, mean.values, marker="o", label=m)
    ax.set_xlabel("number of features kept (k)")
    ax.set_ylabel("test AUC (mean of 15 folds)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "k_curve.pdf")
    plt.close(fig)


def plot_reliability(probs, y, models):
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    bins = np.linspace(0, 1, 6)
    for m in models:
        p = np.concatenate([pp for _, _, pp in probs[m]])
        t = np.concatenate([y[te] for _, te, _ in probs[m]])
        which = np.clip(np.digitize(p, bins) - 1, 0, len(bins) - 2)
        xs, ys = [], []
        for b in range(len(bins) - 1):
            if (which == b).sum() >= 10:
                xs.append(p[which == b].mean())
                ys.append(t[which == b].mean())
        ax.plot(xs, ys, marker="o", label=m)
    ax.set_xlabel("predicted P(at risk)")
    ax.set_ylabel("observed fraction at risk")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "reliability.pdf")
    plt.close(fig)


def plot_dag(bn, names, path, T):
    """Layered drawing: each node sits one row below its deepest parent."""
    n = len(names)
    depth = [0] * n
    for _ in range(n):
        for v in range(n):
            for u in bn.parents[v]:
                depth[v] = max(depth[v], depth[u] + 1)
    used = [i for i in range(n) if bn.parents[i] or bn.children(i)]
    layers = {}
    for i in used:
        layers.setdefault(depth[i], []).append(i)
    pos = {}
    for d, nodes in layers.items():
        for j, i in enumerate(nodes):
            pos[i] = (j - (len(nodes) - 1) / 2, -d)
    mb = set(bn.markov_blanket(T)) | {T}
    fig, ax = plt.subplots(figsize=(7.5, 0.75 * (len(layers) + 1)))
    boxes = {}
    for i in used:
        color = "#C44E52" if i == T else ("#F2B880" if i in mb else "#DDE6F0")
        boxes[i] = ax.text(*pos[i], names[i], ha="center", va="center", fontsize=10,
                           bbox=dict(boxstyle="round", fc=color, ec="0.3"))
    # clip each arrow to the two boxes so the arrowhead stays visible
    for v in used:
        for u in bn.parents[v]:
            ax.annotate("", xy=pos[v], xytext=pos[u],
                        arrowprops=dict(arrowstyle="-|>", color="0.35", lw=1,
                                        patchA=boxes[u].get_bbox_patch(),
                                        patchB=boxes[v].get_bbox_patch(),
                                        shrinkA=1, shrinkB=1))
    xs = [p[0] for p in pos.values()]
    ax.set_xlim(min(xs) - 1, max(xs) + 1)
    ax.set_ylim(-max(layers) - 0.6, 0.6)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def edge_frequency(struct):
    """Fraction of the 15 outer folds where each edge (either direction) shows up."""
    out = {}
    for kind, g in struct.groupby("score"):
        c = Counter()
        for e in g.edges:
            for pair in e.split(";"):
                if pair:
                    u, v = pair.split("->")
                    c[" - ".join(sorted([u, v]))] += 1
        out[kind] = {k: v / len(g) for k, v in c.most_common()}
    return out


def main():
    OUT.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    X, y = ev.get_Xy()
    folds = ev.outer_folds(y)
    tables = []

    # Phase 1 recap on the full data
    p1 = phase1(X, y, folds)
    p1.to_csv(OUT / "phase1_cv.csv", index=False)
    print(ev.fmt_table(p1), flush=True)
    tables.append("% phase 1 baselines\n" + tex_table(p1, list(dict.fromkeys(p1.model))))

    # S1 feature selection
    s1 = fs.run(folds)
    s1["cv"].to_csv(OUT / "s1_cv.csv", index=False)
    s1["picks"].to_csv(OUT / "s1_picks.csv", index=False)
    s1["curve"].to_csv(OUT / "s1_k_curve.csv", index=False)
    s1["importance"].to_csv(OUT / "s1_importance.csv", index=False)
    s1["times"].to_csv(OUT / "s1_times.csv", index=False)
    print(ev.fmt_table(s1["cv"]), flush=True)
    rows = []
    for m in S1_MODELS:
        rows.append(tex_table(s1["cv"], [f"{m} ({v})" for v in S1_VARIANTS],
                              base=f"{m} (all 56)"))
    tables.append("% S1 full vs selected\n" + "\n".join(rows))
    plot_importance(s1["importance"])
    plot_k_curve(s1["curve"])

    # S2 Bayes net structure learning
    s2 = bnm.run(folds)
    s2["cv"].to_csv(OUT / "s2_cv.csv", index=False)
    s2["structures"].to_csv(OUT / "s2_structures.csv", index=False)
    print(ev.fmt_table(s2["cv"]), flush=True)
    names = s2["names"]
    tables.append("% S2 BN vs baselines\n" + tex_table(
        s2["cv"], list(dict.fromkeys(s2["cv"].model)), base="random forest"))
    tables.append("% S2 ensemble vs RF + GB\n" + tex_table(
        s2["cv"], ["RF + GB", "RF + GB + BN"], base="RF + GB"))
    plot_reliability(s2["probs"], s2["y"],
                     ["learned BN (BIC)", "naive Bayes structure", "random forest",
                      "RF + GB + BN"])
    plot_dag(s2["full_bn"], names, FIG / "dag_bic.pdf", s2["T"])
    plot_dag(s2["half_bn"], names, FIG / "dag_half.pdf", s2["T"])

    # everything together: S1 on GB, S2 in the average
    rows_idx = np.arange(len(y)).reshape(-1, 1)
    D, _, cards = bnm.discrete_full()
    rf = bnm.on_rows(ev.fit_rf, X)
    gb = bnm.on_rows(ev.fit_gb, X)
    gb_sel = bnm.on_rows(fs.with_shadow(ev.fit_gb, 100), X)
    bn = bnm.bn_fit(D, cards, s2["T"], penalty="cv")
    comb = pd.concat([
        ev.cross_validate(rf, rows_idx, y, folds, "random forest"),
        ev.cross_validate(ev.average(rf, gb), rows_idx, y, folds, "RF + GB"),
        ev.cross_validate(ev.average(rf, gb, bn), rows_idx, y, folds, "RF + GB + BN"),
        ev.cross_validate(ev.average(rf, gb_sel, bn), rows_idx, y, folds,
                          "RF + GB(shadow) + BN"),
    ], ignore_index=True)
    comb.to_csv(OUT / "combined_cv.csv", index=False)
    print(ev.fmt_table(comb), flush=True)
    tables.append("% combined\n" + tex_table(comb, list(dict.fromkeys(comb.model)),
                                             base="RF + GB"))

    summary = {
        "n_rows": int(len(y)), "at_risk_rate": float(y.mean()),
        "n_features": int(X.shape[1]),
        "s1_k_picked": {f"{m} {v}": g["k"].tolist()
                        for (m, v), g in s1["picks"].groupby(["model", "variant"])},
        "s1_shadow_max_features": Counter(
            f for e in s1["picks"][(s1["picks"].model == "random forest")
                                  & (s1["picks"].variant == "shadow max")].features
            for f in e.split(";")).most_common(),
        "s1_times": s1["times"].to_dict("records"),
        "s1_top15": s1["importance"].head(15).feature.tolist(),
        "s2_penalties": s2["structures"][s2["structures"].score == "CV penalty"]
                        ["penalty"].tolist(),
        "s2_blankets": s2["structures"].groupby("score")["blanket"]
                       .apply(lambda b: Counter(b).most_common()).to_dict(),
        "s2_edges_per_fold": s2["structures"].groupby("score")["n_edges"]
                             .mean().to_dict(),
        "s2_edge_frequency": edge_frequency(s2["structures"]),
        "s2_full_edges_bic": s2["full_bn"].edges(names),
        "s2_full_blanket_bic": [names[i] for i in s2["full_bn"].markov_blanket(s2["T"])],
        "s2_full_edges_half": s2["half_bn"].edges(names),
        "s2_full_blanket_half": [names[i] for i in s2["half_bn"].markov_blanket(s2["T"])],
        "wins": {
            f"{a} vs {b}": {k: ev.wins(df, a, b, k)[0] for k in ("f1", "auc", "brier")}
            for df, a, b in [
                (s1["cv"], f"{m} ({v})", f"{m} (all 56)")
                for m in S1_MODELS for v in S1_VARIANTS[1:]
            ] + [
                (s2["cv"], "learned BN (BIC)", "naive Bayes structure"),
                (s2["cv"], "learned BN (CV penalty)", "naive Bayes structure"),
                (s2["cv"], "learned BN (CV penalty)", "random forest"),
                (s2["cv"], "RF + GB + BN", "RF + GB"),
                (s2["cv"], "RF + GB + BN", "random forest"),
                (comb, "RF + GB(shadow) + BN", "RF + GB"),
                (comb, "RF + GB(shadow) + BN", "RF + GB + BN"),
                (comb, "RF + GB(shadow) + BN", "random forest"),
            ]
        },
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    (OUT / "tables.tex").write_text("\n\n".join(tables) + "\n")
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
