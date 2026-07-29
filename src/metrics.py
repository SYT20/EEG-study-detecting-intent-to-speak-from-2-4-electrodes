"""Stage 10 metrics, defined here so Stage 8 baselines can already use
them. Keeping them in their own module lets Stage 11 ablation code import
the same definitions without dragging in evaluation/CV machinery.

All metrics operate on (y_true, y_score, y_pred) where:
    y_true  : binary {0, 1} labels
    y_score : continuous decision scores (higher = more likely class 1)
    y_pred  : binary predictions

Why these specific metrics (per Stage 10 directive):
- balanced_accuracy:   robust to class imbalance, the headline number
- roc_auc:             threshold-independent; tells us how separable the
                       distributions are regardless of operating point
- f1:                  harmonic mean of precision/recall; punishes both
                       false positives and false negatives
- false_positive_rate: critical for a BCI speech trigger — accidental
                       firing is worse than missed firing
- detection_latency_s: only valid in continuous-stream settings; we
                       expose a stub for Stage 12 reporting
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)


def balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(balanced_accuracy_score(y_true, y_pred))


def roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(f1_score(y_true, y_pred, zero_division=0))


def false_positive_rate(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """FP / (FP + TN). Returns NaN if there are no negative-class samples."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    neg = y_true == 0
    if not neg.any():
        return float("nan")
    fp = int(((y_pred == 1) & neg).sum())
    tn = int(((y_pred == 0) & neg).sum())
    return float(fp / max(1, fp + tn))


def summary(y_true: np.ndarray, y_score: np.ndarray, y_pred: np.ndarray) -> dict:
    """Bundle the headline metrics into a dict for the per-fold report."""
    return {
        "balanced_accuracy": balanced_accuracy(y_true, y_pred),
        "roc_auc":          roc_auc(y_true, y_score),
        "f1":               f1(y_true, y_pred),
        "false_positive_rate": false_positive_rate(y_true, y_pred),
        "n":                int(len(y_true)),
        "n_positive":       int(y_true.sum()),
    }
