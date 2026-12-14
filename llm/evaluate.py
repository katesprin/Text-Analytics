"""Metrics and paired bootstrap comparisons on a shared test set."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

CLASS_ORDER = ["Negative", "Neutral", "Positive"]


def scores(y_true, y_pred) -> dict:
    per = f1_score(y_true, y_pred, labels=[0, 1, 2], average=None, zero_division=0)
    return {"macro_f1": float(per.mean()), "accuracy": float(accuracy_score(y_true, y_pred)),
            **{f"f1_{c}": float(v) for c, v in zip(CLASS_ORDER, per)}}


def confusion(y_true, y_pred) -> pd.DataFrame:
    m = confusion_matrix(y_true, y_pred, labels=[0, 1, 2], normalize="true")
    return pd.DataFrame(m, index=[f"true {c}" for c in CLASS_ORDER], columns=[f"pred {c}" for c in CLASS_ORDER])


def paired_bootstrap(y_true, pred_a, pred_b, n_boot: int = 2000, seed: int = 42) -> dict:
    """Difference in macro-F1 (b - a) with a 95% percentile interval, resampling reviews."""
    y_true, pred_a, pred_b = map(np.asarray, (y_true, pred_a, pred_b))
    rng = np.random.default_rng(seed)
    n = len(y_true)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        s = rng.integers(0, n, n)
        diffs[i] = (f1_score(y_true[s], pred_b[s], average="macro", labels=[0, 1, 2], zero_division=0)
                    - f1_score(y_true[s], pred_a[s], average="macro", labels=[0, 1, 2], zero_division=0))
    point = (f1_score(y_true, pred_b, average="macro", labels=[0, 1, 2], zero_division=0)
             - f1_score(y_true, pred_a, average="macro", labels=[0, 1, 2], zero_division=0))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"diff": float(point), "ci_low": float(lo), "ci_high": float(hi),
            "p_b_not_better": float((diffs <= 0).mean())}
