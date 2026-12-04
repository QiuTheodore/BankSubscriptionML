# BankSubscriptionML V3 — focused feature selection

Extract the files into the existing project root (V1 and V2 must be present). No existing source files or previous outputs are replaced. Uses existing requirements-v2.txt, including CatBoost.

```powershell
.\.venv\Scripts\python.exe v3.py train --jobs 4
```

Four training-only stratified folds, same original 80/20 split as V1/V2. Uses only the 11 raw features. Computes repeated cross-fold permutation importance in AP, retrains with each feature removed, tests top-k and predeclared feature subsets, evaluates global and history-specific models (including shrinkage toward pooled models), optimizes pooled F1 with global or two segment-specific thresholds, and tests weighted blends. Models and thresholds selected using training OOF only. A group-specific threshold or routing may still use poutcome even when that predictor is removed from the model: interpret drop-one results using the global nonsegmented comparison for clean ablation. Importance is model-specific, correlated features can mask one another, and neither importance nor group membership establishes causality. OOF scores reused for selection are optimistic; prior validation was already seen. No guaranteed F1 target. V1/V2 frozen references included when available. Real final independent test data must be independently collected, with verified outcomes. No synthetic results may be passed off as real.

Outputs: `models/focused/records.joblib`, `metadata.json`; `results/focused/feature_importance.csv`, `permutation_folds.csv`, `drop_one.csv`, `search.csv`, `selected_oof.csv`, `validation/metrics.csv`, `validation/group_metrics.csv`, `validation/bootstrap.csv`, `validation/predictions.csv`, `validation/pr_curve.png`. Bootstrap intervals unadjusted and assume independent rows. Scores are not guaranteed calibrated probabilities. The group threshold value 2 means no positive decisions for that group.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m streamlit run app_v3.py
.\.venv\Scripts\python.exe v3.py external --data data/external/independent_test.csv --provenance data/external/provenance.json
```

`--quick` smoke mode writes separate focused_smoke directories, never overwrites formal outputs; smoke results are not reportable evidence. Full training needs local data and installed dependencies; no new dataset required for development. External and synthetic evaluation use frozen full-training models. Source declarations alone do not verify independence.
