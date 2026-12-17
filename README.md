## Start Here — Course Project

This repo contains the starter code and tests for the Foundations of AI project.

### Project Instructions

Please read the Phase 1 project guides before coding:

> /docs/Phase1_Instructions.md
>
> /docs/Phase1_Instructions_FAQs.md

### Install dependencies
We highly suggest using the same python verison/environment you used for pacman projects to avoid compatibility issues.

```bash
pip install -r requirements.txt
```

### To verify your work

```bash
pytest tests/test_phase_1.py
```

### Phase 2

The phase 2 code is in `phase2/` and the report is `report/report.pdf`.

```bash
python -m phase2.run_all          # rebuilds results/ (about 15 minutes)
cd report && tectonic report.tex  # rebuilds the report
```

- `phase2/evaluate.py`: repeated stratified 5-fold CV on the full dataset, threshold tuning, metrics
- `phase2/feature_selection.py`: S1, feature selection by random forest Gini importance
- `phase2/bayes_net.py`: S2, Bayes net structure learning with BIC hill climbing
- `phase2/run_all.py`: writes every table and figure into `results/`
