# Final Project Plan

Assumes solo, so 3 scope points are required. Pair changes are at the bottom.

## Grading

- **Phase 1:** autograder, 18 tests (12 pts).
- **Phase 2:** Scope, Report and Reflection are 4 pts each. 4.5 is possible when scope is at least 1 point over the requirement and every item gets results.
- **Three Gradescope submissions:** Phase 1 code, the report PDF, and a zip of the git commit that matches the report. Anything the commit can't reproduce counts as not done.
- **Phase 2 must use the full dataset** (`datasets/student-mat.csv`, 395 rows, 32.9% at risk). Using the mini set costs scope points.

## Phase 1: `student_project/student_project.py`

1. **`load_data(path=None)`:** build paths from the repo root (`Path(__file__).resolve().parents[1]`), not from cwd. Try the root mini file, then `datasets/` mini, then `datasets/` full, then the root full file. The two files use different separators: mini uses `,` and full uses `;`. Use `sep=None, engine="python"` or try `;` first. The mini file already has an `at_risk` column.
2. **`summary_stats()`:** return `{"mean_G3": ..., "median_absences": ...}`.
3. **`compute_correlations()`:** return `df.corr(numeric_only=True)`.
4. **`preprocess_data(df)`:**
   - Work on a copy.
   - Set `at_risk = (df["G3"] < 10).astype(int)` from the raw grades, overwriting the existing column.
   - Drop `G1`, `G2` and `G3`.
   - Impute missing values instead of dropping rows. The test compares `at_risk` to the raw df row by row.
   - One-hot encode the categoricals.
   - Min-max scale every feature to [0,1]. Map constant columns to 0.
5. **`train_gb_pipeline(X, y)`:** fit `Pipeline([("preprocessor", ColumnTransformer([("num", MinMaxScaler(), make_column_selector(dtype_include=np.number))])), ("classifier", GradientBoostingClassifier(random_state=42))])`.
   - Select columns by dtype, not by name. One test passes `pd.DataFrame(Xtr)`, which has integer column names.
   - `classifier` must be the last step.
6. **`DecisionTree`:**
   - Split recursively on the feature and threshold with the lowest weighted Gini impurity.
   - Stop when the node is pure, `max_depth` is reached, or too few samples remain.
   - Each leaf stores its majority label and its class-1 fraction.
   - Add an optional `max_features` argument (default `None`).
7. **`RandomForest`:**
   - For each tree, bootstrap `sample_size` rows (default n) with replacement using `np.random.default_rng(random_state)`.
   - Draw a random subset of √d features at each split. The random features are what make it a random forest and not plain bagging.
   - Append every tree to `self.trees`.
   - `predict` returns the majority vote, with a fixed tie rule.
   - Add `predict_proba`, the fraction of trees voting 1. AUC and Phase 2 need it.
8. **Run the tests:**
   - Install pytest (the current Python doesn't have it): `pip install -r requirements.txt`.
   - Run `pytest tests/test_phase_1.py`. The README gives the wrong filename.
   - Target 18/18 in under 30 s.
   - Don't write the banned sklearn class names anywhere.
9. **Submit** Phase 1 to the autograder.

## Phase 2 setup

```
phase2/evaluate.py           shared CV protocol and metrics
phase2/feature_selection.py  S1
phase2/bayes_net.py          S2
phase2/run_all.py            rebuilds every table and figure into results/
report/report.tex, refs.bib
```

Leave `student_project.py` safe for the autograder. Phase 2 imports from it. Add `matplotlib` to `requirements.txt`.

**Protocol.** This follows model selection: estimate empirical loss on held-out data and treat hyperparameters as complexity knobs.

- Use repeated stratified 5-fold CV with `random_state=42`.
- Fit preprocessing, feature selection and structure learning inside the training fold only.
- Metrics are F1 (positive class = at risk) and ROC-AUC. Add the Brier score for S2.
- Pick the decision threshold on out-of-fold training predictions to maximize F1, never on the test fold.
- Report mean ± sd, plus how many folds beat the baseline. That count is the evidence of "recognizable positive impact".
- Baselines are dummy, GB and the scratch RF.

**Phase 1 upgrade (not a scope item).** Add the tuned threshold and tune `max_depth`/`n_estimators` with CV. In a quick check, the scratch RF's F1 went from 0.31 to 0.54 with the threshold alone.

## Scope: target 6 points (S1 + S2), 3 required

### S1: Feature selection (1 pt)

- **Method:** rank features by mean Gini importance from the scratch RF: the impurity drop at each split, weighted by the share of samples that reach it. Compute it on the training fold. Keep the top k, with k ∈ {5, 8, 10, 15, 20, 25, all} picked by inner CV.
- **Where it applies:** on top of the Phase 1 RF and GB. It also picks the variables for S2.
- **Report:** full vs selected CV table, importance bar chart, k vs AUC curve, training time.
- **Quick check** (3×5 CV, scratch RF with 50 trees at depth 6):
  - With a tuned threshold, the top 15 features (56 → 15) raised AUC from 0.693 to 0.701 for RF and from 0.671 to 0.688 for LR.
  - GB did not gain: 0.656 → 0.643.
  - Top features: failures, absences, age, goout, Fedu, Medu, studytime, higher.

### S2: Learning Bayes net structure (5 pts, AIMA 20.2.7)

- **Discretize:** categoricals become codes, ordinal 1–5 features stay as they are, and age and absences get bins (absences: 0, 1–4, 5–10, >10).
- **Parameters:** CPTs by counting with add-1 (Laplace) smoothing (20.2.1).
- **Structure:**
  - Hill climb over DAGs with add, delete and reverse edge moves.
  - Check for cycles, cap parents at 2–3, and use random restarts to get out of local maxima.
  - Score each graph with BIC = log-likelihood − (log N / 2) · #params. That is loss plus a complexity penalty, the same tradeoff as in model selection.
- **Inference:** exact P(at_risk | evidence) over the Markov blanket. Multiply at_risk's CPT by its children's CPTs, then normalize.
- **Baselines:** naive Bayes structure (at_risk → every feature) and the empty graph.
- **On top of Phase 1:** average the BN probability with RF, GB and LR, and show the gain.
- **Report:** learned DAG, at_risk's Markov blanket, CV table (F1, AUC, Brier), reliability plot, and how often each edge shows up across folds.
- **Quick check** (2×5 CV, BIC, at most 2 parents, add and delete moves only):
  - The blanket was failures → at_risk → absences.
  - AUC 0.647. Brier 0.198, vs 0.199 for RF, 0.208 for LR and 0.221 for GB.
  - Adding the BN to the RF+GB+LR average raised AUC from 0.693 to 0.700 and lowered Brier from 0.200 to 0.195.
  - It runs in about 4 s.

### Backup: Online learning (2 pts, AIMA 19.8.6). Use it if S2 stalls.

- **Setup:** 30% of the data is the base set and the rest arrives in 6 batches. The experts are RF, GB and LR, each retrained on everything seen so far.
- **Combination:** randomized weighted majority. Multiply a wrong expert's weight by β ∈ (0,1).
- **Scoring:** score each batch before learning from it.
- **Quick check:** batch F1 went from 0.433 (static GB) to 0.445 (online GB) to 0.456 (weighted majority), over 5 seeds.

### Skip

- **Stacking:** RF+GB+LR with a logistic meta-model gave F1 0.536 vs 0.541 and AUC 0.684 vs 0.693 for the scratch RF. No gain, so it would likely count as a partial.
- **RL:** only a stretch. It is scored on the leaderboard (5 submissions per track, 10 s limit, stdlib/numpy/pandas only), and the server's curves differ from the local env.
- **Neural nets:** we haven't covered them.

## Report: `report/report.tex`

1. Overview and data (395 students, 32.9% at risk, G1–G3 excluded to avoid leakage)
2. Phase 1 recap and baseline table
3. Evaluation protocol
4. S1 and S2. Each covers what the technique is, how it was applied here, results tables and figures, and how much the results mean.
5. Limitations (small n, large variance between folds)
6. Reflection: five required questions plus two optional ones, 1–2 paragraphs each, your own ideas only
7. Bibliography: Russell & Norvig, AIMA 4th ed. (2021); Cortez & Silva (2008), the dataset paper; Breiman (2001); Friedman (2001); Schwarz (1978), BIC; Heckerman, Geiger & Chickering (1995); Pedregosa et al. (2011), scikit-learn

## Order of work (commit after each step)

1. Phase 1, one function at a time, until the tests pass. Submit.
2. Evaluation protocol and Phase 1 baselines on the full data
3. S1
4. S2: CPTs, then BIC hill climbing, then inference, then the ensemble
5. `run_all.py` fills `results/`
6. Report and reflection
7. Final check, then `git archive -o final-project.zip HEAD` from the report commit

## Checklist

- [ ] 18/18 tests and Phase 1 submitted
- [ ] Every number in the report comes from `run_all.py` on the full dataset
- [ ] Report PDF submitted
- [ ] Zip of the report commit submitted

## If working as a pair

- 6 points are required, and S1 + S2 is exactly 6. Add Online learning (2) as a buffer, for 8.
- Submit jointly on Gradescope and write one shared report.
