"""User-day risk metrics (report §7.3)."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_curve, roc_auc_score


def precision_at_recall(y: np.ndarray, p: np.ndarray, recall: float) -> float:
    prec, rec, _ = precision_recall_curve(y, p)
    ok = rec >= recall
    return float(prec[ok].max()) if ok.any() else 0.0


def false_positives_per_1k(y: np.ndarray, p: np.ndarray, threshold: float) -> float:
    return 1000.0 * float(((p >= threshold) & (y == 0)).sum()) / len(y)


def risk_report(y: np.ndarray, p: np.ndarray, threshold: float, recall: float = 0.8) -> dict[str, float]:
    """`threshold` must come from the strong-label calibration set, never from the test set."""
    y, p = np.asarray(y), np.asarray(p)
    return {
        "auprc": float(average_precision_score(y, p)),
        "auroc": float(roc_auc_score(y, p)),
        f"precision@recall{recall}": precision_at_recall(y, p, recall),
        "fp_per_1k": false_positives_per_1k(y, p, threshold),
        "brier": float(brier_score_loss(y, p)),
    }
