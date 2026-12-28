# Reproducibility Guide

## Environment Requirements

- **Recommended Python:** `3.10` or `3.11` (see `requirements.txt` for pinned versions)
- **RAM:** 8 GB minimum; CPU-only execution (no GPU required)
- **Optional for prototype UI:** Node.js `>=18` + npm

> **Version note:** `requirements.txt` pins Python 3.10/3.11-era packages (`scikit-learn==1.5.1`, `numpy==1.26.4`, `pandas==2.2.2`, `xgboost==2.1.1`, `lightgbm==4.5.0`, `catboost==1.2.5`, `shap==0.45.1`, `optuna==3.6.1`). The manuscript narrative also notes a later revision run on Python `3.13.5` with newer library releases (`scikit-learn 1.9.0`, etc.). Minor numerical differences can occur across library major versions.

## Step-by-Step Reproduction

1. **Create and activate a virtual environment**
   ```bash
   python -m venv venv
   # Windows PowerShell
   .\venv\Scripts\Activate.ps1
   # Linux / macOS
   source venv/bin/activate
   ```

2. **Install pinned dependencies**
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

3. **Fetch the dataset from Dryad**
   - URL: https://doi.org/10.5061/dryad.54qt7
   - Save locally as `data/database_majorproj.csv` (automatically gitignored).

4. **Run the unified research pipeline**
   ```bash
   python reproduce_results.py
   ```
   Verify that `publication_results/baseline_lr_metrics.csv`, `baseline_lr_bootstrap_ci.csv`, `model_comparison.csv`, `optuna_sensitivity_metrics.csv`, `shap_global_importance.csv`, and `calibration_reliability_diagram.png` are generated cleanly.

5. **Run the prototype locally**
   ```bash
   # Backend
   cd clinical_screening_app/backend
   pip install -r requirements.txt
   # Optional local mock auth file:
   cp users.example.json users.json
   python -m uvicorn main:app --reload --host 127.0.0.1 --port 8000

   # Frontend (second terminal)
   cd clinical_screening_app/frontend
   npm install
   npm run dev
   ```

6. **Run backend tests**
   ```bash
   cd clinical_screening_app/backend
   python -m pytest -q
   ```

## Common Pitfalls

- **Dataset not found:** Ensure the filename is exact: `data/database_majorproj.csv`.
- **Joblib / scikit-learn version mismatch:** If loading `clinical_screening_app/artifacts/clinical_model.joblib` warns or fails under a different `scikit-learn` version, re-run `python clinical_screening_app/scripts/export_model.py` in your target environment after placing the dataset.
- **Git config & attribution:** Set your local identity before committing:
  ```bash
  git config --local user.name "Yash Devrukhakar14"
  git config --local user.email "yash.devrukhakar23@spit.ac.in"
  ```
