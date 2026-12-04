# Bank Customer Subscription Prediction By ML

**UIUC CS 441 — Applied Machine Learning, Fall 2026**  
**Author:** Xianyang Qiu (xq12)

## Overview

This research prototype predicts whether a bank customer will subscribe to a term deposit before a marketing call. It is intended to help marketing teams prioritize customers rather than contact everyone. The system returns a model score and a yes/no recommendation; the score is not necessarily a calibrated probability. The proposal's preliminary positive-class F1 target was 0.50. The overall development-validation result did not reach that target.

## Data and prediction task

- **Training and development:** [UCI Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing), `bank-full.csv`, 45,211 records. There are 5,289 positive labels (11.70%) and 39,922 negative labels. The original file has no exact duplicate rows or null values; categorical `unknown` values are retained.
- **Primary development split:** stratified 80/20 split with seed 42 (36,168 training records; 9,043 validation records). Validation is development-only, not independent final evaluation.
- **Inputs:** age, balance, pdays, previous, job, marital, education, default, housing, loan, and poutcome. The conservative pre-call design excludes duration, campaign, contact, day, and month. In particular, duration is not available before a call.
- **Output:** a subscription score and a threshold-based binary decision. The observed label is `y` (yes/no).
- **Metrics:** positive-class precision, recall, F1, average precision (AP), and trapezoidal PR-AUC where available. Accuracy alone is inadequate because the majority class represents 88.30% of the original records.

## Methods

| Experiment | Methods and design decisions |
| --- | --- |
| V1 | Dummy classifier, logistic regression, random forest, class weighting, random forest hyperparameter search, and threshold optimization. Selection used the development validation set. |
| V2 | Seven model families (logistic regression, random forest, extra trees, histogram gradient boosting, CatBoost, LightGBM, XGBoost); 32 candidates with four-fold training-only cross-validation; feature engineering, ensemble selection and threshold optimization. |
| V3 | Eleven original inputs only; cross-fold permutation importance (AP), drop-one ablations, feature subset selection, global and history-segmented models, weighted blends and group-specific thresholds selected using training out-of-fold (OOF) predictions. |
| SCF transfer | Separate four-feature logistic regression and random forest models, trained and selected on UCI only, evaluated on independently sourced household survey records for a related but different target. |

Preprocessing is performed in fitted pipelines. V2 and V3 use training OOF predictions for selection rather than optimizing thresholds on validation labels. OOF selection scores may still be optimistic, and repeated inspection of the same development validation set prevents treating it as an untouched final test.

## Development results

The following are observed positive-class metrics on the main UCI development validation set, rounded to six decimals.

| Model | Precision | Recall | F1 | AP |
| --- | ---: | ---: | ---: | ---: |
| Default logistic regression | 0.679537 | 0.166352 | 0.267274 | 0.346853 |
| V1 selected random forest | 0.464371 | 0.369565 | 0.411579 | 0.391084 |
| V2 selected blend | 0.429577 | 0.403592 | 0.416179 | 0.395450 |
| V3 selected blend | 0.425344 | 0.409263 | 0.417148 | 0.390639 |

V3 improves F1 by 0.149874 over the default logistic baseline (approximately 56.08% relative). Its selected model combines full-feature CatBoost (75%) and top-nine-feature CatBoost (25%), with group-specific thresholds. V3's training OOF F1 is 0.413719. Its validation F1 exceeds V2 by only 0.000969, and V2 has higher AP. A V2 single CatBoost candidate achieved validation F1 0.419039, but was not the training-OOF-selected V2 model. No model is reselected using that validation result.

The exploratory paired bootstrap comparisons for V3 are:

| Reference | F1 difference | 95% interval |
| --- | ---: | --- |
| Default logistic regression | +0.149874 | [0.121809, 0.179049] |
| Optimized logistic regression (V3 comparison) | +0.048330 | [0.030810, 0.064968] |
| Random forest (V3 comparison) | +0.133566 | [0.106177, 0.162817] |
| V1 selected | +0.005569 | [-0.008190, 0.018696] |
| V2 selected | +0.000969 | [-0.008878, 0.010215] |

The intervals are unadjusted for multiple comparisons, assume independent rows, and are based on the development set. They support exploratory improvements over simple baselines, not a statistically established improvement over V1/V2 or an independent final-test conclusion.

### Feature analysis and subgroup results

Cross-fold permutation importance ranks `poutcome` first (mean AP decrease 0.132085), followed by age (0.041115), housing (0.036914), and pdays (0.036414). The global drop-one experiment instead finds the largest F1 decreases when age, housing, and poutcome are removed. These methods measure different aspects of predictive usefulness and do not establish causality.

| V3 subgroup | Validation records | Positive rate | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Historical outcome unknown | 7,370 | 8.91% | 0.3091 | 0.2070 | 0.247949 |
| Historical outcome known | 1,673 | 23.97% | 0.5138 | 0.7406 | 0.606742 |

The known-history subgroup result exceeds 0.50, but the overall F1 does not. Feature removal and fully separate subgroup models did not produce a substantial overall improvement. These results suggest limitations in the information available for customers with unknown historical outcomes.

## Independent-source exploratory transfer evaluation

**Source:** Federal Reserve [2007–2009 Panel Survey of Consumer Finances](https://www.federalreserve.gov/econres/scf_2009p.htm), [official codebook](https://www.federalreserve.gov/econres/files/codebk2009p.txt). This is a public household finance survey, not an existing ML benchmark. The evaluation dataset is constructed by `scf_external.py`.

The raw file contains 19,285 records representing 3,857 households with five multiple-imputation implicates per household. Eligible records have no certificate of deposit (CD) in 2007 (`X3719=5`); the label indicates CD ownership in 2009 (`P3719=1` versus `5`). Only 2007 characteristics enter the model. The four harmonized features are age (`X14`), marital status (`X8023`), education (`X5901`) and housing-loan proxy (`X723`). Unmapped records are excluded; mappings are approximate. Missing marketing histories are not invented. The primary implicate contains 2,911 households, including 314 positives. The other four implicates are analyzed separately, not pooled as independent observations. Survey weights are not used.

| Model | UCI four-feature validation F1 | SCF primary F1 | SCF AP | SCF ROC-AUC |
| --- | ---: | ---: | ---: | ---: |
| Logistic regression | 0.269997 | 0.190415 | 0.114284 | 0.524379 |
| Random forest (selected on UCI OOF) | 0.300997 | 0.208596 | 0.132200 | 0.562531 |

The four-feature UCI validation set has 8,671 records after harmonization and a separate stratified split; it is not the identical 9,043-record main validation set. SCF thresholds are frozen before evaluation. Across the five implicates, random forest F1 ranges from 0.208119 to 0.210286. This range is imputation sensitivity, not a confidence interval.

**Limitation and status:** CD ownership transitions among US households are not verified responses to Portuguese bank marketing calls. The transfer experiment also uses only four shared features and does not directly test the deployed 11-input V3 model. Its low scores indicate weak transfer to this related task; the effects of target shift, population shift, and approximate feature mappings cannot be separated here. Acceptance of this alternative as the course's required final evaluation has not been confirmed. A same-task independent evaluation with verified marketing outcomes remains outstanding. No synthetic records are represented as real data.

## Reproduce the experiments (Windows / VSCode)

Open the repository root in VSCode and run the following in PowerShell. Python 3.13 was used for the reported local run; install a compatible Python environment if necessary.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-v2.txt
.\.venv\Scripts\python.exe main.py download
.\.venv\Scripts\python.exe main.py inspect
.\.venv\Scripts\python.exe main.py train --jobs 2
.\.venv\Scripts\python.exe v2.py train --jobs 4
.\.venv\Scripts\python.exe v3.py train --jobs 4
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

`requirements-v2.txt` includes the original requirements and advanced model libraries. Reduce the thread setting if necessary. Full training may be computationally intensive; `--quick` runs are smoke tests, not reported experiments. Rerunning training regenerates the corresponding outputs. The observed local run passed all 13 unit tests.

For the transfer experiment, download the full public Stata main survey data from the Federal Reserve page, extract `p09pi6.dta`, and put it under `data/external/scf/`. Then run:

```powershell
.\.venv\Scripts\python.exe scf_external.py
```

The script creates `data/external/scf/scf_external_test.csv` and writes audit, metrics, predictions and a fitted model artifact to `results/scf_external/`.

For prediction after training V3:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app_v3.py
```

Open the local URL shown by Streamlit. Two hypothetical input scenarios were manually tested successfully; these are functionality tests, not accuracy evidence.

For a future same-task independent test, provide actual independently collected records with verified outcomes and honest provenance, then run:

```powershell
.\.venv\Scripts\python.exe v3.py external --data data/external/independent_test.csv --provenance data/external/provenance.json
```

## Repository guide

| Path | Description |
| --- | --- |
| `main.py`, `v2.py`, `v3.py` | Training and evaluation entry points |
| `src/` | Preprocessing, models, feature selection, evaluation and statistics |
| `scf_external.py` | SCF harmonization and transfer evaluation |
| `app.py`, `app_v2.py`, `app_v3.py` | Streamlit demonstrations |
| `tests/` | Automated tests |
| `results/validation/metrics.csv` | V1 development results |
| `results/advanced/` | V2 search, feature experiments and validation results |
| `results/focused/` | V3 feature importance, ablations, search and validation statistics |
| `results/scf_external/` | External-source audit and aggregate transfer metrics |
| `models/` | Model metadata; fitted models are regenerated locally |
| `docs/`, `README_V2.md`, `README_V3.md` | Implementation and version-specific notes |

Raw data, generated fitted models, virtual environments and record-level predictions are excluded from Git. Obtain the original datasets from their linked official sources and regenerate derived artifacts locally. Aggregate experiment results and reproducibility code are retained. Older version-specific documentation should be interpreted in the context of the final evaluation status described above.

## Acknowledgements

Thanks to the UCI Machine Learning Repository and the Federal Reserve for making the source datasets available, and to the CS 441 course staff for the project specification. ChatGPT was used to assist with code development, debugging, experimental planning and documentation; the author ran the reported local experiments and checked the outputs. This README is repository documentation, not the required final report, presentation slides or video.
