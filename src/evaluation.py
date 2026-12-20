"""Shared held-out evaluation utilities for SWIFT."""

from __future__ import annotations

from typing import Iterable

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


def classification_metrics(
    y_true: Iterable[int],
    probabilities: Iterable[float],
    threshold: float = 0.5,
) -> dict[str, float | int]:
    """Compute threshold and probability metrics without changing the test set."""
    y_true_array = np.asarray(list(y_true), dtype=int)
    probability_array = np.asarray(list(probabilities), dtype=float)
    if y_true_array.shape != probability_array.shape:
        raise ValueError("y_true and probabilities must have the same shape")
    if not 0.0 < threshold < 1.0:
        raise ValueError("threshold must be strictly between 0 and 1")
    if np.any(~np.isfinite(probability_array)):
        raise ValueError("probabilities must be finite")

    predictions = (probability_array >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(
        y_true_array, predictions, labels=[0, 1]
    ).ravel()

    return {
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "accuracy": float(accuracy_score(y_true_array, predictions)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true_array, predictions)
        ),
        "precision": float(
            precision_score(y_true_array, predictions, zero_division=0)
        ),
        "recall": float(recall_score(y_true_array, predictions, zero_division=0)),
        "f1": float(f1_score(y_true_array, predictions, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true_array, predictions)),
        "roc_auc": float(roc_auc_score(y_true_array, probability_array)),
        "average_precision": float(
            average_precision_score(y_true_array, probability_array)
        ),
        "brier_score": float(
            brier_score_loss(y_true_array, probability_array)
        ),
    }
