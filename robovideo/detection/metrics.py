"""Detection metrics. Label 1 = generated (positive), 0 = real."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def tpr_at_fpr(y: np.ndarray, s: np.ndarray, fpr_target: float = 0.01) -> float:
    fpr, tpr, _ = roc_curve(y, s)
    ok = fpr <= fpr_target
    return float(tpr[ok].max()) if ok.any() else 0.0


def summarize(y: np.ndarray, s: np.ndarray, threshold: float = 0.5) -> dict:
    y, s = np.asarray(y), np.asarray(s)
    out = {"n": int(len(y)), "n_fake": int(y.sum()), "acc": float(((s >= threshold) == y).mean())}
    if 0 < y.sum() < len(y):
        out["auc"] = float(roc_auc_score(y, s))
        out["tpr@1%fpr"] = tpr_at_fpr(y, s, 0.01)
        out["tpr@5%fpr"] = tpr_at_fpr(y, s, 0.05)
    return out
