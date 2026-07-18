from __future__ import annotations

import numpy as np


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    err = y_pred - y_true
    return {
        "rul_rmse": float(np.sqrt(np.mean(err**2))),
        "rul_mae": float(np.mean(np.abs(err))),
    }


def classification_metrics(y_true: np.ndarray, y_score: np.ndarray) -> dict[str, float]:
    y_pred = (y_score >= 0.5).astype(float)
    tp = float(np.sum((y_true == 1) & (y_pred == 1)))
    tn = float(np.sum((y_true == 0) & (y_pred == 0)))
    fp = float(np.sum((y_true == 0) & (y_pred == 1)))
    fn = float(np.sum((y_true == 1) & (y_pred == 0)))

    precision = tp / max(tp + fp, 1.0)
    recall = tp / max(tp + fn, 1.0)
    f1 = 2.0 * precision * recall / max(precision + recall, 1e-12)
    accuracy = (tp + tn) / max(tp + tn + fp + fn, 1.0)

    return {
        "fault_accuracy": float(accuracy),
        "fault_precision": float(precision),
        "fault_recall": float(recall),
        "fault_f1": float(f1),
        "fault_auprc": float(average_precision(y_true, y_score)),
    }


def average_precision(y_true: np.ndarray, y_score: np.ndarray) -> float:
    positives = np.sum(y_true == 1)
    if positives == 0:
        return 0.0

    order = np.argsort(-y_score)
    sorted_true = y_true[order]
    tp = np.cumsum(sorted_true == 1)
    fp = np.cumsum(sorted_true == 0)
    precision = tp / np.maximum(tp + fp, 1)
    recall_delta = (sorted_true == 1) / positives
    return float(np.sum(precision * recall_delta))

