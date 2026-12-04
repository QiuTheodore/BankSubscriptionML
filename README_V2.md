# BankSubscriptionML — V2 upgrade

Copy the **contents** of this ZIP into the existing `D:\Projects\BankSubscriptionML` folder (the folder with `main.py` and `.venv`). This is not a standalone project: it imports the existing V1 source files. No V1 files, downloaded data, or existing results are included/overwritten.

## Run in VSCode PowerShell

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-v2.txt
.\.venv\Scripts\python.exe v2.py train --jobs 4
```

The second command uses the existing UCI CSV at `data/raw/bank-full.csv` and runs the full 32-candidate × 4-fold search (128 fits), refits, ensemble selection, calibration, validation plots and 2,000 paired bootstrap resamples. No extra commands needed for training. `--jobs` is the per-model CPU thread limit (default 4); lower to 2 if RAM/CPU is constrained. No GPU is required. Training can be computationally intensive. If interrupted, rerun the command; it starts over. The `--quick` flag is strictly for smoke tests and is not for reported results. It overwrites only V2 outputs.

## Results

- `results/advanced/data_audit.json`: split counts, input features, overlap warning, source hash.
- `results/advanced/cv_search.csv`: all successful CV candidates, parameters, OOF F1, AP, threshold and runtime.
- `results/advanced/failed_candidates.json`: failures (empty if none).
- `results/advanced/feature_ablation.csv`: matched raw/engineered configurations where available.
- `results/advanced/family_winners.csv`, `ensemble_search.csv`, `selected_training_oof.csv`: selection evidence.
- `models/advanced/records.joblib`, `metadata.json`: frozen trained estimators, threshold, selection details.
- `results/advanced/validation/metrics.csv`, `predictions.csv`, `statistical_results.csv`, `marketing_lift.csv`, `model_comparison.png`, `precision_recall_curve.png`, confusion matrices: previously viewed UCI development validation (NOT final independent test).

See the selected model and scores:

```powershell
Get-Content models/advanced/metadata.json
Get-Content results/advanced/validation/metrics.csv
Get-Content results/advanced/validation/statistical_results.csv
```

## Test and predict

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe v2.py predict --data data/external/predict_example.csv --out v2_predictions.csv
.\.venv\Scripts\python.exe -m streamlit run app_v2.py
```

Run an independent final evaluation only after acquiring real, appropriately collected data with verified labels and completing the V1 provenance template honestly:

```powershell
.\.venv\Scripts\python.exe v2.py external --data data/external/independent_test.csv --provenance data/external/provenance.json
```

For explicitly simulated diagnostic data only:

```powershell
.\.venv\Scripts\python.exe v2.py synthetic --data data/external/synthetic_test.csv
```

The outputs are separate under `results/advanced/independent_test/` and `results/advanced/synthetic/`. Do not tune against either test set. The optional synthetic test does not fulfill the independent real-data requirement.

## Troubleshooting

Use the same existing virtual environment. If installation of an optional package fails, check the error and Python/OS compatibility; the search can run without missing optional packages (the log lists which are missing). Inspect `failed_candidates.json` and `metadata.json` to verify what actually ran. If Python reports a missing V1 import, copy the ZIP contents into the original project root rather than creating a nested project. Keep your old V1 `main.py`, `src/` files, `data/`, `models/` and `results/`.

See `docs/V2_EXPERIMENTS.md` for experimental methodology and limitations.
