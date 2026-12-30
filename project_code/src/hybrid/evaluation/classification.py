"""Directional-classification metrics (up/down/neutral).

Use MACRO precision/recall/F1 and balanced accuracy, not raw accuracy — with a
neutral-heavy 3-class problem, a model that always predicts "neutral" would score high
on raw accuracy while being useless. Macro metrics expose that.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

LABELS = [-1, 0, 1]


def directional_metrics(y_true: pd.Series, y_pred: pd.Series) -> dict:
    """Macro P/R/F1 + balanced accuracy for {-1,0,1} labels (NaNs dropped)."""
    mask = ~pd.isna(y_true) & ~pd.isna(y_pred)
    yt = np.asarray(y_true[mask], dtype=int)
    yp = np.asarray(y_pred[mask], dtype=int)
    if len(yt) == 0:
        return {"precision_macro": 0.0, "recall_macro": 0.0, "f1_macro": 0.0,
                "balanced_acc": 0.0, "directional_acc": 0.0, "n": 0}
    p, r, f, _ = precision_recall_fscore_support(
        yt, yp, labels=LABELS, average="macro", zero_division=0
    )
    # directional accuracy on the decisive calls only (ignore true-neutral)
    decisive = yt != 0
    dir_acc = float((yp[decisive] == yt[decisive]).mean()) if decisive.any() else 0.0
    return {
        "precision_macro": float(p),
        "recall_macro": float(r),
        "f1_macro": float(f),
        "balanced_acc": float(balanced_accuracy_score(yt, yp)),
        "directional_acc": dir_acc,
        "n": int(len(yt)),
    }


def confusion(y_true: pd.Series, y_pred: pd.Series) -> pd.DataFrame:
    """Labelled confusion matrix (rows = true, cols = predicted)."""
    mask = ~pd.isna(y_true) & ~pd.isna(y_pred)
    cm = confusion_matrix(
        np.asarray(y_true[mask], dtype=int), np.asarray(y_pred[mask], dtype=int), labels=LABELS
    )
    names = ["down", "neutral", "up"]
    return pd.DataFrame(cm, index=[f"true_{n}" for n in names], columns=[f"pred_{n}" for n in names])
