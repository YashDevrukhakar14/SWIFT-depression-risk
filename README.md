# SWIFT — An Explainable Machine Learning Framework for Student Wellness-Based Depression Risk Estimation

[![Zenodo DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23510057.svg)](https://doi.org/10.5281/zenodo.23510057)
[![Dataset DOI](https://img.shields.io/badge/Dataset-Dryad%2010.5061%2Fdryad.54qt7-0B6B53.svg)](https://doi.org/10.5061/dryad.54qt7)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10 | 3.11](https://img.shields.io/badge/python-3.10%20%7C%203.11-blue.svg)](https://www.python.org/)
[![Backend: FastAPI](https://img.shields.io/badge/backend-FastAPI-009688.svg)](clinical_screening_app/backend/main.py)
[![Frontend: React + Vite](https://img.shields.io/badge/frontend-React%2018%20%2B%20Vite-61DAFB.svg)](clinical_screening_app/frontend/package.json)

**SWIFT** (**Student Wellness Intelligence Framework**) is a reproducible, explainable machine learning research framework and local full-stack decision-support prototype for estimating depression risk from routinely collected student wellness attributes.

Using a publicly available, anonymized cohort of **4,184 undergraduate students** from the University of Nice Sophia-Antipolis (France) with **12.6% positive prevalence** of DSM-IV depressive symptoms, SWIFT combines:
- Leakage-controlled preprocessing and deterministic feature engineering
- A multi-paradigm comparative benchmark across linear, kernel, tree, ensemble, boosting, probabilistic, and neural models
- 1,000-replication non-parametric bootstrap uncertainty quantification
- Training-only Optuna hyperparameter sensitivity analysis and empirical feature/VIF ablation
- Global and local explainability (**SHAP**, **LIME**, and intrinsic Logistic Regression log-odds contributions)
- A local **FastAPI + React/Vite** demonstration prototype

> **Important Non-Clinical Notice:** SWIFT is strictly an **exploratory academic research and human-supervised decision-support framework**. It is **not** a medical device, clinical diagnostic tool, or autonomous screening system. Outputs represent **uncalibrated statistical risk scores** (not reliable individual probabilities) and must never replace qualified clinical judgment.

---

## Table of Contents

- [Project Highlights](#project-highlights)
- [System Architecture](#system-architecture)
- [Research Methodology](#research-methodology)
- [Machine Learning Models](#machine-learning-models)
- [Explainable AI (XAI)](#explainable-ai-xai)
- [Results and Evaluation](#results-and-evaluation)
- [Prototype Platform](#prototype-platform)
- [Technology Stack](#technology-stack)
- [Repository Structure](#repository-structure)
- [Installation and Setup](#installation-and-setup)
- [Limitations and Ethical Considerations](#limitations-and-ethical-considerations)
- [Future Improvements](#future-improvements)
- [Authors and Acknowledgements](#authors-and-acknowledgements)
- [License and Citation](#license-and-citation)

---

## Project Highlights

**Implemented in this repository**
- Leakage-controlled **75/25 stratified split** ($N_{\text{train}} = 3{,}138$, $N_{\text{test}} = 1{,}046$, `random_state=42`) with imputation, scaling, and one-hot encoding fitted strictly inside training pipelines.
- **Primary Baseline Logistic Regression** (`C=1.0`, `class_weight="balanced"`, `solver="lbfgs"`, `max_iter=5000`) evaluated at a prespecified threshold of `0.5`.
- **1,000-replication non-parametric bootstrap** generating percentile 95% confidence intervals across 17 reported evaluation metrics (`publication_results/baseline_lr_bootstrap_ci.csv`).
- **Multi-model benchmark** saved in `publication_results/model_comparison.csv` (16 evaluated rows from `reproduce_results.py`, with optional specs for `QuadraticDiscriminantAnalysis`, `LightGBM`, `CatBoost`, and `ExplainableBoostingClassifier` in `src/publication_grade_clinical_ai_pipeline.py`).
- **Training-only Optuna sensitivity analysis** (`TPESampler(seed=42)`, 5-fold stratified CV on $X_{\text{train}}$ only).
- **Calibration diagnostics** (Brier score, Brier Skill Score vs. constant prevalence, calibration intercept & slope, and quantile reliability diagram).
- **Explainability layer**: global `shap.LinearExplainer` attributions, local `LimeTabularExplainer` surrogate rules, and intrinsic linear coefficient / log-odds contributions.
- **Local interactive prototype**: FastAPI inference service + React 18 / Vite dashboard displaying risk estimates and feature breakdowns.

**Explicitly out of scope / planned**
- External multi-institution validation, prospective clinical evaluation, post-hoc probability calibration deployment, subgroup fairness auditing, production authentication/encryption, and cloud deployment.

---

## System Architecture

### 1. Overall System Architecture

SWIFT separates its **offline research & reproducibility pipeline** from its **local prototype decision-support platform**.

```mermaid
flowchart TB
    subgraph Data["Data Source (External, Gitignored)"]
        DRYAD["Dryad Dataset<br/>data/database_majorproj.csv<br/>(N = 4,184 students)"]
    end

    subgraph Research["Offline Research & Reproducibility Pipeline"]
        FE["Feature Engineering<br/>src/feature_engineering.py"]
        SPLIT["Stratified 75/25 Split<br/>(seed=42, Train=3,138 / Test=1,046)"]
        BENCH["Comparative Benchmark<br/>reproduce_results.py &<br/>src/publication_grade_clinical_ai_pipeline.py"]
        OPT["Optuna Sensitivity Analysis<br/>5-Fold CV on Train Only"]
        BOOT["1,000x Bootstrap CIs<br/>& Calibration Diagnostics"]
        XAI["Explainability Layer<br/>SHAP LinearExplainer & LIME"]
        OUT["publication_results/<br/>CSVs & Figures"]
    end

    subgraph Export["Artifact Export"]
        EXP["clinical_screening_app/<br/>scripts/export_model.py"]
        ART["Packaged Artifacts<br/>clinical_model.joblib +<br/>model_metadata.json"]
    end

    subgraph App["Local Interactive Prototype"]
        UI["React 18 + Vite Dashboard<br/>clinical_screening_app/frontend/"]
        API["FastAPI Service<br/>clinical_screening_app/backend/main.py"]
        PRED["ClinicalPredictor<br/>predictor.py & feature_engineering.py"]
    end

    DRYAD --> FE --> SPLIT
    SPLIT --> BENCH --> OUT
    SPLIT --> OPT --> OUT
    BENCH --> BOOT --> OUT
    BENCH --> XAI --> OUT
    DRYAD --> EXP --> ART
    ART --> PRED
    UI -- "POST /api/predict_clinical" --> API --> PRED --> UI
```

*The research pipeline outputs verified CSVs and figures to `publication_results/`. The local prototype loads serialized artifacts (`clinical_model.joblib` and `model_metadata.json`) independently via FastAPI and exposes them to the React dashboard through Vite's `/api` proxy.*

### 2. Machine Learning Lifecycle (`reproduce_results.py`)

```mermaid
flowchart LR
    A["Load CSV<br/>(Dryad)"] --> B["Map Binary Target<br/>& Compute Ratios"]
    B --> C["Stratified Split<br/>75% Train / 25% Test"]
    C --> D["ColumnTransformer<br/>Median/StandardScaler +<br/>Mode/OneHotEncoder"]
    D --> E["Baseline LR<br/>(C=1.0, balanced)"]
    D --> F["Multi-Model Benchmark<br/>(16–17 Algorithms)"]
    D --> G["Optuna 5-Fold CV<br/>(Train Only)"]
    E --> H["1,000x Bootstrap<br/>95% Percentile CIs"]
    E --> I["Calibration Curve<br/>& Brier Skill Score"]
    E --> J["SHAP Global &<br/>LIME Local"]
    H & I & J & F & G --> K["Save to<br/>publication_results/"]
```

### 3. Prototype Inference & Explanation Workflow

```mermaid
sequenceDiagram
    participant U as Reviewer (Browser)
    participant FE as React / Vite UI
    participant API as FastAPI Backend
    participant P as ClinicalPredictor

    U->>FE: Enter structured wellness profile
    FE->>API: POST /api/predict_clinical
    API->>P: Validate schema & build feature row
    P->>P: Compute BMI, SBP/DBP, HR/BMI ratios
    P->>P: Pipeline.predict_proba(X)
    P->>P: Compute log-odds contributions (coef * x)
    P->>P: Evaluate bundled counterfactual deltas
    P-->>API: Risk score, zone, top-12 factors, counterfactuals
    API-->>FE: JSON response
    FE-->>U: Render report & explanation view
```

> Deeper component-level architecture notes are available in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## Research Methodology

- **Dataset:** Publicly available anonymized cohort of French university students (*University of Nice Sophia-Antipolis*, `N = 4,184`, CNIL Authorization `#1653896`) deposited in Dryad ([10.5061/dryad.54qt7](https://doi.org/10.5061/dryad.54qt7)).
- **Target Variable:** Binary `Depressive symptoms` mapped to `{0, 1}` via `map_binary_target()` (`12.62%` positive prevalence in the held-out test set: `132` positive, `914` negative).
- **Domains Covered:** Demographics, academic/cognitive indicators, housing/social conditions, financial status, dietary/lifestyle habits, physiological vitals, urinalysis indicators, substance use, and anxiety/panic symptoms.
- **Leakage-Controlled Preprocessing:**
  - *Research pipeline (`src/feature_engineering.py`):* numeric columns → median imputation + `StandardScaler`; categorical columns → most-frequent imputation + `OneHotEncoder(handle_unknown="ignore")`.
  - *Prototype export (`clinical_screening_app/scripts/export_model.py`):* numeric columns → median imputation + `RobustScaler`; categorical columns → most-frequent imputation + `OneHotEncoder(handle_unknown="ignore")`.
- **Feature Engineering:** Deterministic physiological indicators created prior to modeling: `height_m`, `bmi`, `sbp_dbp_ratio`, and `heart_rate_bmi_ratio`. In the prototype deployment subset (`export_model.py`), blood-pressure columns (`Systolic blood pressure (mmHg)`, `Diastolic blood pressure (mmHg)`, `Prehypertension or hypertension`, `sbp_dbp_ratio`, `bp_cat`) and redundant flags (`Abnormal heart rate`, `Overweight and obesity`) are excluded.
- **Feature Ablation & Multicollinearity:** Evaluated in `publication_results/feature_ablation_vif.csv` using centered VIF diagnostics. Combining raw height/weight/BP with derived ratios introduces exact/extreme collinearity (`Max VIF` > `10^15`) with no statistically distinguishable gain over raw features alone.
- **Primary Model Selection:** Baseline Logistic Regression (`C=1.0`, `class_weight="balanced"`) was designated as the primary model following review of the held-out benchmark results; the manuscript explicitly acknowledges potential post-hoc selection optimism.

> Full methodological details are documented in [docs/METHODOLOGY.md](docs/METHODOLOGY.md).

---

## Machine Learning Models

Models executed and saved in `publication_results/model_comparison.csv` (`reproduce_results.py`):

| Paradigm | Implemented Models | Role in Study |
|---|---|---|
| Linear | Logistic Regression, Ridge Classifier | Primary interpretable baseline (`Logistic Regression`) and regularized linear comparators |
| Kernel / Margin | Linear SVM, RBF SVM | Margin-based linear and nonlinear classifiers |
| Instance-Based | K-Nearest Neighbors (`n_neighbors=7`) | Non-parametric local baseline |
| Probabilistic | Gaussian Naive Bayes | Generative independence baseline |
| Tree / Bagging | Decision Tree (`max_depth=6`), Random Forest, Extra Trees | Non-linear tree and variance-reduced ensembles |
| Imbalance-Aware | Balanced Random Forest, Balanced Bagging | Sampling-adjusted ensemble baselines (`imbalanced-learn`) |
| Gradient Boosting | Gradient Boosting, Hist Gradient Boosting, AdaBoost, XGBoost | Sequential boosting baselines |
| Neural | MLP Classifier (`128, 64`) | Shallow feed-forward neural comparator |

> **Note:** `src/publication_grade_clinical_ai_pipeline.py` also defines optional specs for `QuadraticDiscriminantAnalysis`, `LightGBM`, `CatBoost`, and `ExplainableBoostingClassifier` (the full manuscript Table 5 evaluates 17 models including EBM via `interpret`).

---

## Explainable AI (XAI)

SWIFT uses three complementary interpretability mechanisms:

1. **Global SHAP Attributions (`shap.LinearExplainer`):** Fitted on a background sample drawn strictly from `X_train` (`min(250, n_train)` rows) and aggregated over `X_test` using mean absolute SHAP values (`publication_results/shap_global_importance.csv`).
2. **Local LIME Explanations (`LimeTabularExplainer`):** Fitted on training reference distributions (`num_samples=5000`, `num_features=10`) to generate local rule approximations around a representative test instance near the median predicted score.
3. **Intrinsic Linear Log-Odds Contributions:** Because the primary model is Logistic Regression, both the research analysis (`publication_results/lr_coefficients_all95.csv`, `figure12_lr_coefficients.png`) and the FastAPI prototype (`predictor.py`) compute exact transformed feature contributions ($\beta_j x_j$).

### Top 10 Global SHAP Features (Verified from `publication_results/shap_global_importance.csv`)

| Rank | Feature | Mean `\|SHAP\|` |
|---:|---|---:|
| 1 | `numeric__Weight (kg)` | 0.3071 |
| 2 | `numeric__bmi` | 0.2257 |
| 3 | `categorical__Irregular rhythm or unbalanced meals_yes` | 0.1953 |
| 4 | `numeric__sbp_dbp_ratio` | 0.1582 |
| 5 | `categorical__Eating junk food_yes` | 0.1440 |
| 6 | `categorical__Drinker (3 levels)_no` | 0.1312 |
| 7 | `categorical__Anxiety symptoms_yes` | 0.1238 |
| 8 | `categorical__Long commute_yes` | 0.1132 |
| 9 | `categorical__Parental home_no` | 0.1073 |
| 10 | `categorical__Irregular rhythm or unbalanced meals_no` | 0.1015 |

*Note: Global SHAP values measure predictive association inside the fitted model and must not be interpreted as causal effects. High collinearity among height/weight/BMI and one-hot levels affects individual feature attribution rankings.*

---

## Results and Evaluation

All metrics below are taken directly from verified CSV artifacts in `publication_results/` (held-out test partition, $N = 1{,}046$, `132` positive / `914` negative, decision threshold `0.5`).

### Primary Baseline: Logistic Regression (`C=1.0`, `class_weight="balanced"`)

Source: `publication_results/baseline_lr_metrics.csv` and `publication_results/baseline_lr_bootstrap_ci.csv` (1,000 non-parametric bootstrap replications).

| Metric | Point Estimate | 95% Bootstrap CI |
|---|---:|---:|
| **ROC-AUC** | **0.7500** | [0.7032, 0.7961] |
| **Average Precision (AP)** | **0.4123** | [0.3341, 0.4980] |
| **Balanced Accuracy** | **0.6785** | [0.6348, 0.7233] |
| **Accuracy** | 0.7610 | [0.7342, 0.7878] |
| **Recall (Sensitivity)** | 0.5682 | [0.4857, 0.6536] |
| **Specificity** | 0.7888 | [0.7624, 0.8161] |
| **Precision** | 0.2799 | [0.2261, 0.3321] |
| **F1-Score** | 0.3750 | [0.3144, 0.4344] |
| **Matthews Corr. Coeff. (MCC)** | 0.2716 | [0.2028, 0.3390] |
| **Brier Score** | 0.1828 | [0.1724, 0.1932] |
| **Brier Skill Score** | -0.6581 | [-0.9196, -0.4563] |
| **Calibration Intercept** | -1.8768 | [-2.0826, -1.6907] |
| **Calibration Slope** | 0.9757 | [0.8027, 1.1847] |
| **Confusion Matrix (TN / FP / FN / TP)** | `721 / 193 / 57 / 75` | — |

> **Calibration interpretation:** Because `class_weight="balanced"` shifts predicted log-odds upward toward 0.5, the Brier Score (`0.1828`) is worse than the constant-prevalence reference ($\approx 0.1103$, `BSS = -0.6581`) with calibration intercept `-1.8768`. Model outputs are therefore **uncalibrated risk scores**, not reliable individual probabilities.

### Multi-Model Benchmark Comparison (16 Models in `publication_results/model_comparison.csv`)

| Model | Accuracy | Balanced Acc. | Precision | Recall | Specificity | F1 | MCC | ROC-AUC | AP | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Logistic Regression** | 0.761 | 0.679 | 0.280 | 0.568 | 0.789 | 0.375 | 0.272 | **0.750** | **0.412** | 0.183 |
| Linear SVM | 0.769 | **0.683** | 0.288 | 0.568 | 0.798 | 0.383 | 0.281 | 0.749 | 0.401 | N/A |
| Ridge Classifier | 0.766 | 0.681 | 0.285 | 0.568 | 0.794 | 0.380 | 0.277 | 0.748 | 0.403 | N/A |
| RBF SVM | 0.790 | 0.682 | 0.309 | 0.538 | 0.826 | 0.392 | 0.292 | 0.736 | 0.367 | 0.097 |
| Naive Bayes | 0.834 | 0.636 | 0.350 | 0.371 | 0.900 | 0.360 | 0.265 | 0.735 | 0.320 | 0.158 |
| Balanced Random Forest | 0.839 | 0.668 | 0.382 | 0.439 | 0.897 | **0.408** | **0.317** | 0.732 | 0.371 | 0.150 |
| Extra Trees | 0.879 | 0.545 | 0.619 | 0.098 | 0.991 | 0.170 | 0.212 | 0.732 | 0.350 | 0.097 |
| Random Forest | 0.877 | 0.518 | 0.714 | 0.038 | 0.998 | 0.072 | 0.145 | 0.728 | 0.366 | 0.096 |
| AdaBoost | 0.878 | 0.531 | 0.643 | 0.068 | 0.995 | 0.123 | 0.181 | 0.715 | 0.367 | 0.155 |
| Balanced Bagging | 0.828 | 0.655 | 0.350 | 0.424 | 0.886 | 0.384 | 0.286 | 0.711 | 0.312 | 0.157 |
| XGBoost | **0.887** | 0.579 | **0.733** | 0.167 | 0.991 | 0.272 | 0.314 | 0.698 | 0.401 | **0.094** |
| Gradient Boosting | 0.881 | 0.572 | 0.618 | 0.159 | 0.986 | 0.253 | 0.271 | 0.691 | 0.357 | 0.097 |
| Hist Gradient Boosting | 0.885 | 0.578 | 0.688 | 0.167 | 0.989 | 0.268 | 0.300 | 0.688 | 0.352 | 0.099 |
| Decision Tree | 0.681 | 0.616 | 0.205 | 0.530 | 0.702 | 0.295 | 0.165 | 0.653 | 0.308 | 0.205 |
| MLP | 0.851 | 0.594 | 0.367 | 0.250 | 0.938 | 0.297 | 0.222 | 0.642 | 0.274 | 0.138 |
| KNN | 0.875 | 0.507 | 0.667 | 0.015 | **0.999** | 0.030 | 0.087 | 0.582 | 0.167 | 0.116 |

### Optuna Sensitivity Analysis (`publication_results/optuna_sensitivity_metrics.csv`)

15-trial training-only 5-fold CV selected `{"C": 0.0305, "solver": "lbfgs", "max_iter": 3403}`:
- **Test ROC-AUC:** `0.7389` | **Balanced Accuracy:** `0.6698` | **Recall:** `0.5606` | **MCC:** `0.2559` | **Brier:** `0.1918` (did not improve over fixed baseline `C=1.0`).

### Empirical Feature Ablation & VIF (`publication_results/feature_ablation_vif.csv`)

| Feature Set | ROC-AUC [95% CI] | Recall [95% CI] | Brier [95% CI] | Max VIF |
|---|---|---|---|---:|
| Raw features only | 0.7405 [0.6896, 0.7862] | 0.5758 [0.4917, 0.6533] | 0.1894 [0.1808, 0.1983] | 1.65 |
| Raw + engineered | 0.7423 [0.6903, 0.7860] | 0.5682 [0.4800, 0.6452] | 0.1894 [0.1810, 0.1986] | 1.00 × 10¹⁵ |
| Engineered replacing raw inputs | 0.7454 [0.6940, 0.7903] | 0.5758 [0.4928, 0.6512] | 0.1872 [0.1784, 0.1965] | 1.58 |

### Verified Result Figures

<p align="center">
  <img src="publication_results/calibration_reliability_diagram.png" alt="Calibration Reliability Diagram" width="48%" />
  <img src="publication_results/correlation_heatmap.png" alt="Feature Correlation Heatmap" width="48%" />
</p>
<p align="center">
  <img src="publication_results/figure12_lr_coefficients.png" alt="Baseline Logistic Regression Top Coefficients" width="85%" />
</p>

> Full experimental inventory and artifact mapping: [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

---

## Prototype Platform

The local research prototype under `clinical_screening_app/` demonstrates how student wellness inputs map to a risk score, risk zone (`green` / `yellow` / `red`), top-12 linear log-odds contributions, and bundled counterfactual scenarios via `POST /api/predict_clinical`.

- **Important note on UI preview charts:** In `clinical_screening_app/frontend/src/pages/ReportPage.jsx`, the fallback preview arrays shown when opening the report page directly (without submitting a live form) are **illustrative mock-up values** for layout demonstration—not derived from a single real student record. The actual experimental results are those in `publication_results/`.
- **Local auth note:** The prototype includes a local mock login backed by a gitignored `users.json` file (copy `clinical_screening_app/backend/users.example.json` for local testing). Do **not** expose the mock auth server to the public internet or commit real credentials.
- **UI language note:** The December 2026 updates (now merged into `main`) align prototype labels with non-clinical research-estimate language, enforce complete inference inputs without silent defaults, add runtime `scikit-learn` compatibility checks, and include shared evaluation helpers (`src/evaluation.py`) and pipeline unit tests (`tests/test_feature_pipeline.py`).

---

## Technology Stack

Verified from `requirements.txt`, `clinical_screening_app/backend/requirements.txt`, and `clinical_screening_app/frontend/package.json`:

- **Core Data & Stats:** Python `3.10` / `3.11`, NumPy `1.26.4`, Pandas `2.2.2`, SciPy `1.13.1`, Statsmodels `0.14.2`
- **Machine Learning & Optimization:** scikit-learn `1.8.0`, imbalanced-learn `0.12.3`, Optuna `3.6.1`, Joblib `1.4.2`
- **Testing:** pytest `9.2.0`
- **Gradient Boosting:** XGBoost `2.1.1`, LightGBM `4.5.0`, CatBoost `1.2.5`
- **Explainable AI:** SHAP `0.45.1`, LIME `0.2.0.1`
- **Visualization:** Matplotlib `3.9.1`, Seaborn `0.13.2`
- **Prototype Backend:** FastAPI `>=0.110.0`, Uvicorn `>=0.27.0`, Pydantic `>=2.0.0`
- **Prototype Frontend:** React `18.3.1`, React Router DOM `6.24.0`, Vite `5.4.2`, Recharts `2.12.7`

---

## Repository Structure

```text
SWIFT-depression-risk/
├── data/
│   ├── README.md                              # Dryad dataset provenance & placement guide
│   └── database_majorproj.csv                 # User-placed locally (gitignored)
├── docs/
│   ├── ARCHITECTURE.md                        # System architecture & artifact schema
│   ├── EXPERIMENTS.md                         # Verified experiment inventory & results
│   ├── METHODOLOGY.md                         # Preprocessing, modeling, XAI & ablation
│   └── REPRODUCIBILITY.md                     # Environment setup & verification checklist
├── configs/
│   └── README.md                              # Reserved for versioned experiment configs
├── src/
│   ├── evaluation.py                          # Shared classification metrics & validation
│   ├── feature_engineering.py                 # Shared target mapping, ratios & preprocessor
│   ├── model_training.py                      # Optuna-tuned LR training script
│   ├── benchmark.py                           # RF vs. XGBoost comparison script
│   ├── calibration.py                         # Reliability diagram script
│   ├── explainability.py                      # SHAP LinearExplainer script
│   ├── publication_grade_clinical_ai_pipeline.py  # Full multi-model benchmark & ablation
│   ├── swift_balanced_validation.py           # Balanced validation routine
│   └── swift_corrected_validation.py          # Corrected validation routine
├── tests/
│   └── test_feature_pipeline.py               # Target mapping, preprocessing & metrics tests
├── scripts/
│   └── run_pipeline.py                        # Entry wrapper for src/model_training.py
├── publication_results/                       # Verified outputs tracked for reproducibility
│   ├── model_comparison.csv
│   ├── baseline_lr_metrics.csv
│   ├── baseline_lr_bootstrap_ci.csv
│   ├── baseline_lr_bootstrap_raw.csv
│   ├── logistic_regression_bootstrap_1000_ci.csv
│   ├── logistic_regression_bootstrap_1000_raw.csv
│   ├── optuna_sensitivity_metrics.csv
│   ├── feature_ablation_vif.csv
│   ├── lr_coefficients_all95.csv
│   ├── shap_global_importance.csv
│   ├── calibration_reliability_diagram.png
│   ├── correlation_heatmap.png
│   └── figure12_lr_coefficients.png
├── clinical_screening_app/
│   ├── README.md                              # Prototype-specific run notes
│   ├── START_SPIT_SWIFT.bat                   # Windows local launcher
│   ├── artifacts/
│   │   ├── clinical_model.joblib              # Serialized inference pipeline
│   │   └── model_metadata.json                # Feature list, defaults & metrics
│   ├── backend/
│   │   ├── main.py                            # FastAPI endpoints
│   │   ├── predictor.py                       # Inference, explanations & counterfactuals
│   │   ├── feature_engineering.py             # API-side feature helpers
│   │   ├── requirements.txt                   # Backend dependencies
│   │   ├── users.example.json                 # Safe placeholder for local mock auth
│   │   └── tests/test_predictor.py            # Predictor unit test
│   ├── frontend/
│   │   ├── index.html
│   │   ├── package.json
│   │   ├── vite.config.js                     # Proxies /api -> localhost:8000
│   │   ├── public/assets/
│   │   └── src/
│   │       ├── components/                    # CollapsibleCard, DivergingBarChart, ToggleField
│   │       └── pages/                         # LoginPage, SignupPage, DashboardPage, ReportPage
│   └── scripts/export_model.py                # Retrains & exports prototype artifacts
├── reproduce_results.py                       # Master reproduction script
├── requirements.txt                           # Pinned research dependencies
├── .env.example                               # Placeholder local env config
├── .gitignore                                 # Excludes datasets, secrets, users.json, builds
├── CITATION.cff                               # Machine-readable citation metadata
├── LICENSE                                    # MIT License
└── README.md
```

---

## Installation and Setup

### 1. Clone and create a virtual environment

```bash
git clone https://github.com/YashDevrukhakar14/SWIFT-depression-risk.git
cd SWIFT-depression-risk

python -m venv venv
# Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# Linux / macOS:
source venv/bin/activate
```

### 2. Install research dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Download the dataset

Download the anonymized dataset from Dryad ([https://doi.org/10.5061/dryad.54qt7](https://doi.org/10.5061/dryad.54qt7)) and place it at:

```text
data/database_majorproj.csv
```

### 4. Reproduce the research pipeline

```bash
python reproduce_results.py
```

Outputs are written to `publication_results/`. Optional standalone scripts (`scripts/run_pipeline.py`, `src/benchmark.py`, `src/calibration.py`, `src/explainability.py`) write artifacts to `artifacts/`.

### 5. Run the local interactive prototype

```bash
# Terminal 1 — FastAPI backend
cd clinical_screening_app/backend
pip install -r requirements.txt
# Optional: copy users.example.json -> users.json for local mock login
python -m uvicorn main:app --reload --host 127.0.0.1 --port 8000

# Terminal 2 — React / Vite frontend
cd clinical_screening_app/frontend
npm install
npm run dev
```

Open `http://localhost:5173`. (On Windows, `clinical_screening_app/START_SPIT_SWIFT.bat` launches both servers.)

### 6. Run automated tests

```bash
# From the repository root (pipeline, evaluation & predictor tests):
python -m pytest -q
```

> Detailed setup, pinned-version notes, and verification steps: [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).

---

## Limitations and Ethical Considerations

- **Non-clinical scope:** SWIFT estimates statistical associations with self-reported DSM-IV depressive symptoms in a secondary dataset; it does **not** diagnose depression or prescribe interventions.
- **Population & temporal transferability:** Data originate from a single French university cohort (2012–2013). Generalization to other institutions, cultures, or post-pandemic student populations is untested.
- **Uncalibrated scores:** Balanced class weighting inflates predicted risk scores relative to the `12.6%` base rate (`Brier = 0.1828`, `BSS = -0.6581`).
- **Post-hoc selection optimism:** Baseline Logistic Regression was designated as primary after reviewing benchmark results on the held-out test set.
- **Prototype security boundaries:** The local mock authentication (`users.json`), wildcard CORS configuration in `main.py`, and unencrypted local HTTP server are strictly for offline research demonstration and are **not** production-ready.
- **Privacy & secondary use:** No new participant data were collected; all analyses use the publicly anonymized Dryad dataset.

---

## Future Improvements

*(Planned work — not yet implemented)*
- **Calibration & thresholding:** Evaluate Platt scaling / isotonic regression inside nested cross-validation before interpreting risk outputs as probabilities.
- **Fairness & subgroup auditing:** Assess error-rate parity across gender, socioeconomic status, and field of study.
- **Security hardening:** Replace mock SHA-256 JSON auth with proper password hashing (Argon2/bcrypt), restrict CORS via environment variables, and remove illustrative hardcoded fallback data from `ReportPage.jsx`.
- **External validation:** Validate on contemporary, multi-institutional cohorts under formal ethics governance.
- **CI/CD:** Add GitHub Actions workflows for pytest, linting, and dependency checks.

---

## Authors and Acknowledgements

- **Yash S. Devrukhakar** — Department of Computer Engineering, Sardar Patel Institute of Technology (S.P.I.T.), Mumbai, India (`yash.devrukhakar23@spit.ac.in`) — Study design, methodology, ML pipeline implementation, prototype development, analysis, and manuscript preparation.
- **Dr. Prashant V. Kasambe** — Department of Electronics & Telecommunication Engineering, Sardar Patel Institute of Technology (S.P.I.T.), Mumbai, India (`prashant_kasambe@spit.ac.in`) — Research problem formulation, technical supervision, methodology review, and manuscript revision.
- **Dataset Acknowledgement:** Tran et al. (2017, 2018), *PLOS ONE* / Dryad Digital Repository ([10.5061/dryad.54qt7](https://doi.org/10.5061/dryad.54qt7)), for making the anonymized student wellness cohort publicly available under CC0 1.0.

---

## License and Citation

This project is licensed under the **MIT License** — see [LICENSE](LICENSE).

If you use this codebase or reproducibility package, please cite the Zenodo archive (see also [CITATION.cff](CITATION.cff)):

```bibtex
@software{devrukhakar2026swift,
  title  = {SWIFT: An Explainable Machine Learning Framework for Student Wellness-Based Depression Risk Estimation},
  author = {Devrukhakar, Yash S. and Kasambe, Prashant V.},
  year   = {2026},
  url    = {https://github.com/YashDevrukhakar14/SWIFT-depression-risk},
  doi    = {10.5281/zenodo.23510057}
}
```
