# SWIFT System Architecture

This document summarizes the implemented architecture of the SWIFT codebase as verified directly from repository source files.

## High-Level Layers

SWIFT consists of two loosely coupled subsystems sharing the same underlying dataset schema (`data/database_majorproj.csv`, downloaded separately from Dryad):

1. **Offline Research & Reproducibility Pipeline**
   - `reproduce_results.py` — Unified end-to-end experiment runner writing verified outputs to `publication_results/`.
   - `src/feature_engineering.py` — Shared `map_binary_target()`, `create_engineered_features()`, `prepare_xy()`, and `build_preprocessor()` (median imputation + `StandardScaler` for numeric columns; most-frequent imputation + `OneHotEncoder(handle_unknown="ignore")` for categorical columns).
   - `src/publication_grade_clinical_ai_pipeline.py` — Extended multi-model benchmark, ablation, and diagnostics pipeline (includes optional `QDA`, `LightGBM`, `CatBoost`, and `ExplainableBoostingClassifier` specs).
   - Standalone utilities: `src/model_training.py` (invoked by `scripts/run_pipeline.py`), `src/benchmark.py`, `src/calibration.py`, `src/explainability.py`, `src/swift_balanced_validation.py`, and `src/swift_corrected_validation.py`.

2. **Local Prototype Platform (`clinical_screening_app/`)**
   - `scripts/export_model.py` — Retrains the prototype Logistic Regression pipeline (`RobustScaler` + `OneHotEncoder`) on a reduced deployment feature set (excluding blood-pressure columns and redundant flags) and writes `artifacts/clinical_model.joblib` and `artifacts/model_metadata.json`.
   - `backend/main.py` — FastAPI server exposing:
     - `GET /api/health`
     - `GET /api/schema`
     - `POST /api/predict_clinical`
     - `POST /api/login` / `POST /api/signup` (local mock auth backed by gitignored `users.json`)
   - `backend/predictor.py` — Loads serialized `clinical_model.joblib` + `model_metadata.json`, computes derived ratios via `backend/feature_engineering.py`, returns predicted risk score, risk zone (`green < 45%`, `yellow 45–50%`, `red >= 50%`), top-12 log-odds feature contributions (`coef * x`), and bundled counterfactual scenarios across Lifestyle, Stress, and Substance Reduction domains.
   - `frontend/` — React 18 + Vite 5 UI (`LoginPage.jsx`, `SignupPage.jsx`, `DashboardPage.jsx`, `ReportPage.jsx`) communicating with FastAPI through Vite's `/api` proxy.

## Artifact Flow

```mermaid
flowchart LR
    RAW["data/database_majorproj.csv<br/>(Dryad, gitignored)"] --> R1["reproduce_results.py"]
    RAW --> R2["clinical_screening_app/scripts/export_model.py"]
    R1 --> PUB["publication_results/<br/>(CSVs + PNG figures)"]
    R2 --> JOB["clinical_model.joblib<br/>+ model_metadata.json"]
    JOB --> API["FastAPI Backend<br/>(predictor.py)"]
    API --> UI["React + Vite Frontend"]
```

## Key Differences Between Research & Prototype Pipelines

| Aspect | Research Pipeline (`reproduce_results.py`) | Prototype Pipeline (`export_model.py`) |
|---|---|---|
| Numeric scaler | `StandardScaler` | `RobustScaler` |
| Blood pressure columns | Retained (`sbp_dbp_ratio`, SBP, DBP) | Excluded in `DEPLOY_EXCLUDE_COLUMNS` |
| Feature count (raw + eng.) | All source predictors + 4 engineered features | 45 feature columns (`model_metadata.json`) |
| Decision threshold | Fixed `0.5` | `0.5` in `model_metadata.json` (`export_model.py` script retains legacy `optimize_threshold` helper) |
| Primary explanation | SHAP (`LinearExplainer`) + LIME (`LimeTabularExplainer`) | Exact linear log-odds contributions (`coef * x`) + bundled domain counterfactuals |

## Security Boundaries

- `clinical_screening_app/backend/users.json` is excluded from Git tracking and purged from repository history; use `users.example.json` as a placeholder template for local testing.
- `main.py` currently uses unsalted SHA-256 hashing and permissive CORS (`allow_origins=["*"]`) intended solely for local offline demos.
- `ReportPage.jsx` contains hardcoded fallback preview arrays when rendered without submitted form state; live predictions returned from `/api/predict_clinical` replace the score dynamically.
