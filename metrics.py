"""
metrics.py — evaluation metrics for depression detection.
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_all_metrics(y_true, y_pred_prob, threshold=0.5):
    """Compute a comprehensive set of classification metrics.

    Parameters
    ----------
    y_true : array-like
        Ground-truth binary labels.
    y_pred_prob : array-like
        Predicted probabilities for the positive class.
    threshold : float
        Decision threshold for converting probabilities to predictions.

    Returns
    -------
    dict
        Dictionary of metric names to values.
    """
    y_pred = (np.array(y_pred_prob) >= threshold).astype(int)
    y_true = np.array(y_true).astype(int)

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "auc": roc_auc_score(y_true, y_pred_prob) if len(set(y_true)) > 1 else 0.5,
        "confusion": confusion_matrix(y_true, y_pred).tolist(),
    }
    return metrics


def rmse(y_true, y_pred):
    """Root Mean Square Error — useful for PHQ-8 score regression."""
    return np.sqrt(np.mean((np.array(y_true) - np.array(y_pred)) ** 2))
