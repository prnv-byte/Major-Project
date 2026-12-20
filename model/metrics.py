"""Metrics and threshold selection. Convention: class 1 = high risk.

A record is predicted high risk when probability >= threshold, so the claim
"risk is below the threshold" holds when probability < threshold.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

THRESHOLD_GRID = np.round(np.arange(0.05, 0.9501, 0.01), 2)


def rates(y: np.ndarray, p: np.ndarray, t: float) -> dict:
    """Confusion counts and rate metrics at threshold t."""
    pred = p >= t
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    tn = int((~pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"threshold": float(t), "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "accuracy": (tp + tn) / len(y), "precision": precision, "recall": recall, "f1": f1}


def compute_metrics(y: np.ndarray, p: np.ndarray, t: float) -> dict:
    """rates() plus ROC AUC."""
    out = rates(y, p, t)
    out["auc"] = float(roc_auc_score(y, p))
    return out


def choose_threshold(y: np.ndarray, p: np.ndarray, policy: dict) -> float:
    """Pick a threshold on selection data (validation or out-of-fold), never on test.

    policy {"method": "max_f1"}                     -> highest F1
    policy {"method": "min_recall", "target": 0.8}  -> best precision among thresholds with recall >= target
    """
    rows = [rates(y, p, float(t)) for t in THRESHOLD_GRID]
    method = policy.get("method")
    if method == "max_f1":
        return max(rows, key=lambda r: r["f1"])["threshold"]
    if method == "min_recall":
        feasible = [r for r in rows if r["recall"] >= policy["target"]]
        if not feasible:
            raise ValueError(f"No threshold reaches recall >= {policy['target']} on the selection data")
        return max(feasible, key=lambda r: (r["precision"], r["threshold"]))["threshold"]
    raise ValueError(f"Unknown threshold policy: {policy!r}")
