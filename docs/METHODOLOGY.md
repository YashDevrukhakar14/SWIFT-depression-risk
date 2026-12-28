# Research Methodology

## 1. Data Source & Ethics

- **Source:** Tran et al. (2017), *PLOS ONE* 12(11): e0188187 ([10.1371/journal.pone.0188187](https://doi.org/10.1371/journal.pone.0188187)).
- **Archive:** Dryad Digital Repository ([10.5061/dryad.54qt7](https://doi.org/10.5061/dryad.54qt7)), CC0 1.0 Public Domain.
- **Cohort:** `N = 4,184` undergraduate students, University of Nice Sophia-Antipolis, France (Sept 2012 – June 2013; CNIL Authorization `#1653896`).
- **Secondary analysis:** No new human-subject data were collected; no re-identification was attempted.

## 2. Target Definition & Partitioning

- **Target column:** `Depressive symptoms`, mapped deterministically to binary `{0, 1}` via `map_binary_target()` (`yes/y/true/1` → `1`, `no/n/false/0` → `0`).
- **Split:** Stratified 75/25 train/test split (`random_state=42`):
  - Training set: `N = 3,138`
  - Held-out test set: `N = 1,046` (`132` positives, `914` negatives; `12.62%` prevalence)

## 3. Preprocessing (Leakage-Controlled)

All data-dependent steps live inside scikit-learn `Pipeline` / `ColumnTransformer` objects fitted strictly on `X_train`:

- **Numeric features:** `SimpleImputer(strategy="median")` → `StandardScaler()` (research pipeline) or `RobustScaler()` (prototype export).
- **Categorical features:** `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(handle_unknown="ignore")`.

## 4. Feature Engineering & Collinearity

Four deterministic physiological ratios are computed in `src/feature_engineering.py`:

- `height_m = Height (cm) / 100.0`
- `bmi = Weight (kg) / height_m ** 2`
- `sbp_dbp_ratio = Systolic blood pressure (mmHg) / Diastolic blood pressure (mmHg)`
- `heart_rate_bmi_ratio = Heart rate (bpm) / bmi`

Empirical feature ablation (`publication_results/feature_ablation_vif.csv`) demonstrated that combining raw inputs with derived ratios introduces severe multicollinearity (`Max VIF = 1.00e15`) without a statistically distinguishable gain in ROC-AUC over raw predictors alone.

## 5. Modeling & Hyperparameter Sensitivity

- **Primary Baseline:** `LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000, solver="lbfgs", random_state=42)` at threshold `0.5`.
- **Comparative Benchmark:** Fixed-configuration baseline evaluation across linear, kernel, instance-based, probabilistic, tree, bagging, imbalance-aware, boosting, and neural classifiers on the identical split.
- **Optuna Sensitivity Analysis:** 5-fold stratified CV restricted strictly to `X_train` using `TPESampler(seed=42)` maximizing CV ROC-AUC. `reproduce_results.py` runs 15 trials (`C ∈ [0.001, 10.0]`, `solver ∈ {liblinear, lbfgs}`, `max_iter ∈ [500, 5000]`).

## 6. Uncertainty Quantification & Calibration

- **Bootstrap CIs:** 1,000 non-parametric bootstrap resamples of the held-out test predictions (`np.random.default_rng(42)`) producing percentile 95% CIs (`2.5th`–`97.5th` percentiles).
- **Calibration diagnostics:** Quantile-binned reliability curve (`n_bins=10`), Brier Score, Brier Skill Score relative to test prevalence ($p(1-p) \approx 0.1103$), and logistic recalibration intercept/slope.

## 7. Explainability

- **Global SHAP:** `shap.LinearExplainer` using a background sample from `X_train` (`min(250, n_train)`), ranked by mean `|SHAP|` over `X_test`.
- **Local LIME:** `LimeTabularExplainer` fitted on `X_train`, explaining the test instance closest to the median predicted score (`num_features=10`, `num_samples=5000`).
- **Intrinsic coefficients:** Direct inspection of `model.coef_[0]` on the standardized / one-hot transformed feature space (`publication_results/lr_coefficients_all95.csv`).
