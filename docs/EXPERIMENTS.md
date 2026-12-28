# Experiments & Artifact Mapping

This file maps every tracked experimental artifact in `publication_results/` to the pipeline step that generates it.

## Tracked Artifacts

| File | Producer | Contents |
|---|---|---|
| `baseline_lr_metrics.csv` | `reproduce_results.py` step `[2/7]` | Point estimates + confusion matrix (`TN=721, FP=193, FN=57, TP=75`) for Baseline LR (`C=1.0`, balanced) |
| `baseline_lr_bootstrap_raw.csv` | `reproduce_results.py` step `[3/7]` | Raw metrics for all 1,000 bootstrap replications |
| `baseline_lr_bootstrap_ci.csv` | `reproduce_results.py` step `[3/7]` | Point estimates, 95% percentile CIs, SE, and bootstrap means (17 metrics) |
| `logistic_regression_bootstrap_1000_raw.csv` | Validation script | Archived 1,000-replication bootstrap draws |
| `logistic_regression_bootstrap_1000_ci.csv` | Validation script | Archived bootstrap CI summary |
| `model_comparison.csv` | `reproduce_results.py` step `[4/7]` | 16-model fixed-configuration benchmark on the held-out test set (`N = 1,046`) |
| `optuna_sensitivity_metrics.csv` | `reproduce_results.py` step `[5/7]` | 15-trial train-CV Optuna LR test evaluation (`C=0.0305`, `lbfgs`, `max_iter=3403`) |
| `feature_ablation_vif.csv` | Validation / ablation pipeline | Raw vs. Raw+Engineered vs. Engineered-only ROC-AUC, Recall, Brier & centered Max VIF |
| `shap_global_importance.csv` | `reproduce_results.py` step `[7/7]` | Global mean absolute SHAP attributions for 104 transformed features |
| `lr_coefficients_all95.csv` | Artifact extraction | All 95 fitted coefficients from `clinical_screening_app/artifacts/clinical_model.joblib` |
| `calibration_reliability_diagram.png` | `reproduce_results.py` step `[6/7]` | 10-quantile reliability diagram comparing baseline LR vs. Optuna-tuned LR |
| `correlation_heatmap.png` | Manuscript visualization | 8×8 correlation matrix including engineered HR–BMI ratio |
| `figure12_lr_coefficients.png` | Manuscript visualization | Top-40 fitted Logistic Regression coefficients |

## Note on 16 vs. 17 Models

- `publication_results/model_comparison.csv` contains **16 models** generated when optional `interpret` (EBM), `lightgbm`, `catboost`, or `QDA` are unavailable or skipped.
- `src/publication_grade_clinical_ai_pipeline.py` additionally includes specs for `QuadraticDiscriminantAnalysis`, `LightGBM`, `CatBoost`, and `ExplainableBoostingClassifier` (the full manuscript Table 5 reports 17 models including EBM).

## Key Verified Conclusions

1. **Primary Baseline (`Logistic Regression, C=1.0, balanced`):** Highest ROC-AUC (`0.7500`, 95% CI `[0.7032, 0.7961]`) and Average Precision (`0.4123`, 95% CI `[0.3341, 0.4980]`) among the 16 saved benchmark rows.
2. **Ensemble / Boosting Trade-off:** `XGBoost` achieved higher raw accuracy (`0.8872`) and lower Brier score (`0.0941`) but much lower minority-class recall (`0.1667`) at the default `0.5` threshold.
3. **Hyperparameter Sensitivity:** Training-only Optuna search (`C=0.0305`) produced lower test ROC-AUC (`0.7389`) and higher Brier score (`0.1918`) than the fixed `C=1.0` baseline.
4. **Calibration Gap:** Balanced class weighting shifts baseline probabilities upward (`intercept = -1.8768`, `BSS = -0.6581`); outputs should be treated as uncalibrated risk scores.
